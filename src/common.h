// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file common.h
 * @brief RAII deleters, version guards, and shared definitions.
 */

#ifndef VDR_VAAPIVIDEO_COMMON_H
#define VDR_VAAPIVIDEO_COMMON_H

// config.h includes no project header, so this stays acyclic; ModePictureAspect() falls back to its display default.
#include "config.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <format>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// DRM/KMS
#include <libdrm/drm_mode.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/codec_par.h>
#include <libavcodec/defs.h>
#include <libavcodec/packet.h>
#include <libavfilter/avfilter.h>
#include <libavformat/avformat.h>
#include <libavutil/buffer.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/mastering_display_metadata.h>
}
#pragma GCC diagnostic pop

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/config.h>
#include <vdr/thread.h>
#pragma GCC diagnostic pop

// ============================================================================
// === VERSION CHECKS ===
// ============================================================================

#if APIVERSNUM < 20606
#error "VDR 2.6.6+ required (APIVERSNUM >= 20606)"
#endif

// Before 7.1 a VAAPI filter has a fixed pool of 10 output surfaces, and the decoder's reserve holds far more.
#if LIBAVCODEC_VERSION_INT < AV_VERSION_INT(61, 19, 100)
#error "FFmpeg 7.1+ required (libavcodec 61.19.100+)"
#endif

// ============================================================================
// === CONSTANTS ===
// ============================================================================

/// libavformat rw_timeout of the mediaplayer's opens: a transfer that stalls this long fails, so an unattended playlist
/// moves on. Generous, as a slow server may take seconds to send its first byte.
inline constexpr int64_t NETWORK_IO_TIMEOUT_US = 30'000'000;
inline constexpr int SHUTDOWN_TIMEOUT_MS = 5000; ///< Bound on waiting for a worker thread to exit

// --- VDR trick-speed model ---
// From vdr/dvbplayer.c, with VDR's names. The mediaplayer reproduces the model and the decoder interprets the
// TrickSpeed() values, so both must agree with VDR: fast 12/speed = 6/3/1, slow forward the bare slowdown 2/4/8, slow
// reverse slowdown * 12 = 24/48/96, clamped to 63.
inline constexpr int VDR_MAX_SPEEDS = 3;            ///< Notches from normal to the extreme in either direction
inline constexpr int VDR_MAX_VIDEO_SLOWMOTION = 63; ///< Clamp on the TrickSpeed() value; only reverse /8 (96) hits it
inline constexpr int VDR_NORMAL_SPEED = 4;          ///< Index of the normal-speed '1' entry in VDR_SPEEDS
inline constexpr int VDR_SPEED_MULT = 12;           ///< TrickSpeed() numerator, except in slow forward
/// Notch table: >0 fast divisors, <0 slowdowns, the 0 sentinels saturate.
inline constexpr std::array<int, 9> VDR_SPEEDS{0, -2, -4, -8, 1, 2, 4, 12, 0};
static_assert(VDR_SPEEDS.at(VDR_NORMAL_SPEED) == 1);

// ============================================================================
// === PLUGIN METADATA ===
// ============================================================================

/// Shown by "vdr -h" and in VDR's plugin list.
inline constexpr const char *PLUGIN_DESCRIPTION = trNOOP("Hardware-accelerated video playback with VAAPI");
inline constexpr const char *PLUGIN_NAME = "vaapivideo"; ///< VDR plugin name; GetPlugin() / CallPlugin() key
inline constexpr const char *PLUGIN_VERSION = "1.14.0";  ///< Reported to VDR; Makefile and release CI parse this line

// ============================================================================
// === TRANSLATION ===
// ============================================================================

/// Translate a label: the plugin catalog first, then VDR's, which also covers languages the plugin does not ship.
[[nodiscard]] inline auto TranslateLabel(const char *label) -> const char * {
    const char *translated = tr(label);
    return translated != label ? translated : trVDR(label);
}

// ============================================================================
// === TEXT ===
// ============================================================================

/// std::tolower() for a char; the unsigned char cast keeps bytes >= 0x80 out of undefined behavior.
[[nodiscard]] inline auto AsciiToLower(char c) noexcept -> char {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
}

/// Case-insensitive ASCII comparison; does not case-fold UTF-8.
[[nodiscard]] inline auto IsEqualIgnoringCase(std::string_view a, std::string_view b) noexcept -> bool {
    return std::ranges::equal(a, b, [](char l, char r) noexcept -> bool { return AsciiToLower(l) == AsciiToLower(r); });
}

/// @p uri for logs, titles and other plugins. A URL keeps only protocol, host and file name, as its user info, path and
/// query may hold credentials (Xtream: "/movie/<user>/<password>/1.mkv"); a local path stays whole.
[[nodiscard]] inline auto RedactUri(std::string_view uri) -> std::string {
    const size_t scheme = uri.find("://");
    if (scheme == std::string_view::npos || uri.starts_with('/')) {
        return std::string{uri};
    }
    const size_t hostStart = scheme + 3;
    const std::string_view address = uri.substr(hostStart, uri.find_first_of("?#", hostStart) - hostStart);
    const size_t slash = address.find('/');
    std::string_view host = address.substr(0, slash);
    host.remove_prefix(host.find_last_of('@') + 1); // npos + 1 = 0: no user info
    std::string redacted = std::format("{}{}", uri.substr(0, hostStart), host);
    if (slash != std::string_view::npos) {
        const size_t name = address.find_last_of('/');
        redacted += std::format("{}{}", name == slash ? "" : "/...", address.substr(name));
    }
    return redacted;
}

// ============================================================================
// === LOGGING ===
// ============================================================================

/// Log text for a flag.
[[nodiscard]] constexpr auto YesNo(bool value) noexcept -> const char * { return value ? "yes" : "no"; }

/// Debug log line emitted only while tracing is on (`-t / --trace`, SVDRP TRACE). Otherwise its arguments stay
/// unevaluated, so the A/V-sync hot paths can carry per-frame narration (see AVSYNC.md "Tracing"); what a user needs
/// without -t stays on dsyslog/isyslog.
#define tsyslog(...) void(IsTraceEnabled() && (dsyslog(__VA_ARGS__), true)) // NOLINT(cppcoreguidelines-macro-usage)

// ============================================================================
// === HDR STREAM CLASSIFICATION ===
// ============================================================================

/// HDR classification of a video stream. The decoder derives it from the frame a filter graph is built on (BT.2020
/// primaries, PQ or HLG transfer, 10+ bits); the display picks its colorimetry and HDR metadata from it.
enum class StreamHdrKind : uint8_t {
    Sdr = 0,   ///< Not HDR: the SDR BT.709 pipeline
    Hdr10 = 1, ///< BT.2020 primaries + SMPTE ST 2084 (PQ) transfer, 10-bit
    Hlg = 2,   ///< BT.2020 primaries + ARIB STD-B67 (HLG) transfer, 10-bit
};

/// HDR metadata of a stream: the frame's side data, backfilled from the container. Meaningless with `kind == Sdr`.
/// Missing metadata (common for HLG) goes out as zeros, which HDMI 2.1 section 7.6.1 defines as "unknown".
struct HdrStreamInfo {
    AVContentLightMetadata contentLight{};  ///< MaxCLL / MaxFALL; valid iff hasContentLight
    bool hasContentLight{};                 ///< True iff AV_FRAME_DATA_CONTENT_LIGHT_LEVEL was present
    bool hasMastering{};                    ///< True iff AV_FRAME_DATA_MASTERING_DISPLAY_METADATA was present
    StreamHdrKind kind{StreamHdrKind::Sdr}; ///< Classification result
    AVMasteringDisplayMetadata mastering{}; ///< Display primaries + luminance; valid iff hasMastering
};

/// Log name for a StreamHdrKind.
[[nodiscard]] constexpr auto StreamHdrKindName(StreamHdrKind kind) noexcept -> const char * {
    switch (kind) {
        case StreamHdrKind::Sdr:
            return "SDR";
        case StreamHdrKind::Hdr10:
            return "HDR10";
        case StreamHdrKind::Hlg:
            return "HLG";
    }
    return "?";
}

// ============================================================================
// === STREAM-START TRACE ===
// ============================================================================

/// One-shot "time to first ..." trace for a stream start (see AVSYNC.md "Stream-start trace"). While tracing is on,
/// SetPlayMode() arms every component with one common epoch, and each reports its milestones once as "+N ms" after it,
/// so one journal excerpt shows where channel-switch latency went. Turning tracing off drops the ones still pending.
/// Lock-free for hot paths: once drained, Fire() is a single acquire load.
struct StreamStartTrace {
    std::atomic<uint64_t> epochMs{0}; ///< cTimeMs::Now() at the switch
    std::atomic<uint32_t> pending{0}; ///< Bit per milestone still to report; 0 = disarmed or drained

    /// Arm with the switch epoch and the component-defined bit mask of milestones to report.
    auto Arm(uint64_t epoch, uint32_t mask) noexcept -> void {
        epochMs.store(epoch, std::memory_order_relaxed);
        pending.store(mask, std::memory_order_release); // publishes epochMs to every Fire() that sees the mask
    }
    /// Drop every remaining milestone silently.
    auto Disarm() noexcept -> void { pending.store(0, std::memory_order_relaxed); }
    /// Report milestone @p bit: ms since the epoch on its first firing, otherwise -1 (already fired, disarmed, or
    /// another thread was first).
    [[nodiscard]] auto Fire(uint32_t bit) noexcept -> int64_t {
        if ((pending.load(std::memory_order_acquire) & bit) == 0) [[likely]] {
            return -1;
        }
        if ((pending.fetch_and(~bit, std::memory_order_acq_rel) & bit) == 0) [[unlikely]] {
            return -1;
        }
        return static_cast<int64_t>(cTimeMs::Now() - epochMs.load(std::memory_order_relaxed));
    }
    /// True while @p bit has not fired yet, for callers that must probe state before deciding to fire.
    [[nodiscard]] auto IsPending(uint32_t bit) const noexcept -> bool {
        return (pending.load(std::memory_order_acquire) & bit) != 0;
    }
};

// ============================================================================
// === HDMI AUDIO ===
// ============================================================================

/// Keeps ALSA prepares out of display modesets. While a modeset has the link's audio off, i915 reads the HDA pin
/// control back as 0, and an HBR prepare (TrueHD, DTS-HD MA) then writes it back without output enable: HDMI audio
/// stays silent until the codec re-initializes. A leaf lock, held by the display for a modeset commit and by audio for
/// a prepare.
[[nodiscard]] inline auto HdmiModesetMutex() -> cMutex & {
    static cMutex mutex;
    return mutex;
}

// ============================================================================
// === DRM/KMS MODE IDENTITY ===
// ============================================================================

/// Exact refresh rate of a KMS mode, in millihertz; 0 for a degenerate mode.
///
/// drmModeModeInfo::vrefresh is rounded to whole Hz, so 59.94 and 60 look alike there, and the wrong one costs a
/// duplicated frame every ~1000. Mirrors the kernel's drm_mode_vrefresh(), so the value rounds to what the driver
/// reports.
[[nodiscard]] inline auto ModeRefreshMilliHz(const drmModeModeInfo &mode) noexcept -> uint32_t {
    if (mode.htotal == 0 || mode.vtotal == 0 || mode.clock == 0) [[unlikely]] {
        return 0;
    }
    // Interlaced modes are quoted at their field rate; doublescan and vscan divide it.
    uint64_t num = static_cast<uint64_t>(mode.clock) * 1000000ULL;
    if ((mode.flags & DRM_MODE_FLAG_INTERLACE) != 0) {
        num *= 2;
    }
    uint64_t den = static_cast<uint64_t>(mode.htotal) * static_cast<uint64_t>(mode.vtotal);
    if ((mode.flags & DRM_MODE_FLAG_DBLSCAN) != 0) {
        den *= 2;
    }
    if (mode.vscan > 1) {
        den *= mode.vscan;
    }
    return static_cast<uint32_t>((num + (den / 2)) / den); // round to nearest
}

/// True iff size, exact rate and 3D layout agree; no other timing difference is worth a modeset's HDMI relink.
[[nodiscard]] inline auto IsSameOutputMode(const drmModeModeInfo &a, const drmModeModeInfo &b) noexcept -> bool {
    return a.hdisplay == b.hdisplay && a.vdisplay == b.vdisplay && ModeRefreshMilliHz(a) == ModeRefreshMilliHz(b) &&
           (a.flags & DRM_MODE_FLAG_3D_MASK) == (b.flags & DRM_MODE_FLAG_3D_MASK);
}

/// Log suffix naming a DRM_MODE_FLAG_3D_* layout; empty for 2D.
[[nodiscard]] inline auto Stereo3dLabel(uint32_t flags) noexcept -> const char * {
    switch (flags & DRM_MODE_FLAG_3D_MASK) {
        case 0:
            return "";
        case DRM_MODE_FLAG_3D_SIDE_BY_SIDE_HALF:
            return " (3D side-by-side)";
        case DRM_MODE_FLAG_3D_TOP_AND_BOTTOM:
            return " (3D top/bottom)";
        default:
            return " (3D)";
    }
}

// ============================================================================
// === DRM/KMS MODE ASPECT ===
// ============================================================================

/// An exact width:height ratio, so the VPP fit can cross-multiply in integers (see cVideoFilterChain::Build()).
struct AspectRatio {
    uint32_t den{1}; ///< Height side of the ratio
    uint32_t num{1}; ///< Width side of the ratio
};

/// Picture aspect a KMS mode is meant to be shown at, as an exact ratio.
///
/// Not hdisplay/vdisplay: the CEA SD timings (720x576, 720x480) are anamorphic and exist in a 4:3 and a 16:9 variant
/// that differ only in the picture-aspect flag. VESA/GTF timings carry none and are square-pixel, so the pixel ratio is
/// the fallback.
///
/// The kernel reports the flag only once DRM_CLIENT_CAP_ATOMIC (or DRM_CLIENT_CAP_ASPECT_RATIO) is taken on the fd. In
/// the mode blob it makes the driver emit the CEA VIC / AVI-InfoFrame aspect that tells the TV to stretch an anamorphic
/// raster back out.
[[nodiscard]] inline auto ModePictureAspectRatio(const drmModeModeInfo &mode) noexcept -> AspectRatio {
    switch (mode.flags & DRM_MODE_FLAG_PIC_AR_MASK) {
        case DRM_MODE_FLAG_PIC_AR_4_3:
            return {.den = 3, .num = 4};
        case DRM_MODE_FLAG_PIC_AR_16_9:
            return {.den = 9, .num = 16};
        case DRM_MODE_FLAG_PIC_AR_64_27:
            return {.den = 27, .num = 64};
        case DRM_MODE_FLAG_PIC_AR_256_135:
            return {.den = 135, .num = 256};
        default:
            break;
    }
    if (mode.hdisplay == 0 || mode.vdisplay == 0) [[unlikely]] {
        return {.den = 1, .num = 1};
    }
    return {.den = mode.vdisplay, .num = mode.hdisplay};
}

/// ModePictureAspectRatio() as a double, for the mode matcher's aspect tolerance test.
[[nodiscard]] inline auto ModePictureAspect(const drmModeModeInfo &mode) noexcept -> double {
    const AspectRatio aspect = ModePictureAspectRatio(mode);
    if (aspect.den == 0) [[unlikely]] {
        return CONFIG_DISPLAY_ASPECT_DEFAULT;
    }
    return static_cast<double>(aspect.num) / static_cast<double>(aspect.den);
}

/// Width:height of one framebuffer pixel on the panel: 1:1 on square-pixel timings, 64:45 / 32:27 on a 720x576 /
/// 720x480 flagged 16:9.
///
/// KMS scanout does not scale, so only the VPP fit can compensate the anamorphic stretch. Without that, a 16:9 source
/// is letterboxed into a 1.25:1 raster, which the TV stretches back out: ~30% short vertically.
[[nodiscard]] inline auto ModePixelAspectRatio(const drmModeModeInfo &mode) noexcept -> AspectRatio {
    const AspectRatio picture = ModePictureAspectRatio(mode);
    if (mode.hdisplay == 0 || mode.vdisplay == 0 || picture.num == 0 || picture.den == 0) [[unlikely]] {
        return {.den = 1, .num = 1};
    }
    // par = picture / (hdisplay/vdisplay), reduced so the filter's cross-multiply stays far from overflow and an
    // equality test against 1:1 is exact.
    uint32_t num = picture.num * mode.vdisplay;
    uint32_t den = picture.den * mode.hdisplay;
    if (const uint32_t divisor = std::gcd(num, den); divisor > 1) {
        num /= divisor;
        den /= divisor;
    }
    return {.den = den, .num = num};
}

// ============================================================================
// === BITSTREAM LOADS ===
// ============================================================================

// Big-endian loads for the PES/ES parsers, as FFmpeg's AV_RB16/AV_RB32 type-pun through a C cast; compilers fold these
// into a single load and byte swap.

/// Read an unaligned big-endian 16-bit stream field.
[[nodiscard]] constexpr auto ReadBe16(const uint8_t *p) noexcept -> uint16_t {
    return static_cast<uint16_t>((static_cast<unsigned>(p[0]) << 8U) | p[1]);
}

/// Read an unaligned big-endian 24-bit stream field.
[[nodiscard]] constexpr auto ReadBe24(const uint8_t *p) noexcept -> uint32_t {
    return (static_cast<uint32_t>(p[0]) << 16U) | (static_cast<uint32_t>(p[1]) << 8U) | p[2];
}

/// Read an unaligned big-endian 32-bit stream field.
[[nodiscard]] constexpr auto ReadBe32(const uint8_t *p) noexcept -> uint32_t {
    return (static_cast<uint32_t>(p[0]) << 24U) | (static_cast<uint32_t>(p[1]) << 16U) |
           (static_cast<uint32_t>(p[2]) << 8U) | p[3];
}

// ============================================================================
// === FFMPEG UTILITIES ===
// ============================================================================

/// Convert an FFmpeg AVERROR code to text. The returned temporary's .data() lives to the end of the full expression:
/// esyslog("failed: %s", AvErr(ret).data());
[[nodiscard]] inline auto AvErr(int errnum) noexcept -> std::array<char, AV_ERROR_MAX_STRING_SIZE> {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> text{};
    av_make_error_string(text.data(), text.size(), errnum);
    return text;
}

/// The AVHWFramesContext of a hw_frames_ctx; the one home of FFmpeg's documented cast of AVBufferRef::data.
[[nodiscard]] inline auto HwFramesContextOf(const AVBufferRef *reference) noexcept -> AVHWFramesContext * {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- FFmpeg ABI
    return reinterpret_cast<AVHWFramesContext *>(reference->data);
}

/// Copy @p data into @p staging followed by AV_INPUT_BUFFER_PADDING_SIZE zero bytes, as av_parser_parse2() requires. A
/// parser reads past the end of its input, and a PES payload may end where the player's heap block ends: the dvd plugin
/// allocates each PES separately. @p staging keeps its capacity across calls; the returned span excludes the padding.
[[nodiscard]] inline auto PadParserInput(std::vector<uint8_t> &staging, std::span<const uint8_t> data)
    -> std::span<const uint8_t> {
    staging.resize(data.size() + AV_INPUT_BUFFER_PADDING_SIZE);
    std::ranges::copy(data, staging.begin());
    std::ranges::fill(std::span{staging}.subspan(data.size()), uint8_t{0});
    return std::span{staging}.first(data.size());
}

/// Deinterlace verdict for a decoded frame; single source of truth.
///
/// @p streamInterlaced is a sequence/container hint (MPEG-2 progressive_sequence, or the container field_order) that
/// can only force deinterlacing on. FFmpeg clears AV_FRAME_FLAG_INTERLACED on a progressive-coded I-picture even inside
/// an interlaced MPEG-2 sequence, exactly the picture the lazy filter build samples. The PES path sets the hint for
/// MPEG-2 only, as the H.264/HEVC per-frame flag is reliable.
[[nodiscard]] inline auto WantsDeinterlace(const AVFrame *frame, bool streamInterlaced) noexcept -> bool {
    if (frame == nullptr) [[unlikely]] {
        return false;
    }
    return streamInterlaced || (frame->flags & AV_FRAME_FLAG_INTERLACED) != 0;
}

// ============================================================================
// === RAII DELETERS ===
// ============================================================================

// --- FFmpeg ---
// These take a double pointer and null it, hence the address-of below (av_parser_close() excepted).

/// Deleter for AVBufferRef (av_buffer_unref)
struct FreeAVBufferRef {
    /// Drops one reference; the buffer dies with the last one.
    auto operator()(AVBufferRef *reference) const noexcept -> void { av_buffer_unref(&reference); }
};

/// Deleter for AVCodecContext (avcodec_free_context)
struct FreeAVCodecContext {
    /// Closes the codec before freeing the context.
    auto operator()(AVCodecContext *ctx) const noexcept -> void { avcodec_free_context(&ctx); }
};

/// Deleter for AVCodecParameters (avcodec_parameters_free)
struct FreeAVCodecParameters {
    /// Frees the parameters and their extradata.
    auto operator()(AVCodecParameters *codecpar) const noexcept -> void { avcodec_parameters_free(&codecpar); }
};

/// Deleter for AVCodecParserContext (av_parser_close)
struct FreeAVCodecParserContext {
    /// The exception: av_parser_close() takes the pointer itself.
    auto operator()(AVCodecParserContext *ctx) const noexcept -> void { av_parser_close(ctx); }
};

/// Deleter for AVFilterGraph (avfilter_graph_free)
struct FreeAVFilterGraph {
    /// Frees the graph and every filter in it.
    auto operator()(AVFilterGraph *graph) const noexcept -> void { avfilter_graph_free(&graph); }
};

/// Deleter for AVFilterGraphSegment (avfilter_graph_segment_free)
struct FreeAVFilterGraphSegment {
    /// Frees the parsed description; the filters it created belong to the graph.
    auto operator()(AVFilterGraphSegment *segment) const noexcept -> void { avfilter_graph_segment_free(&segment); }
};

/// Deleter for AVFormatContext (avformat_close_input, the pairing for avformat_open_input)
struct FreeAVFormatContext {
    /// Closes the input before freeing the context.
    auto operator()(AVFormatContext *ctx) const noexcept -> void { avformat_close_input(&ctx); }
};

/// Deleter for AVFrame (av_frame_free)
struct FreeAVFrame {
    /// Releases the frame's buffer references, then frees it.
    auto operator()(AVFrame *frame) const noexcept -> void { av_frame_free(&frame); }
};

/// Deleter for AVIOContext (avio_closep, the pairing for avio_open2)
struct FreeAVIOContext {
    /// Closes the input; it was only read, so an error loses nothing.
    auto operator()(AVIOContext *ctx) const noexcept -> void { (void)avio_closep(&ctx); }
};

/// Deleter for AVPacket (av_packet_free)
struct FreeAVPacket {
    /// Releases the payload reference, then frees the packet.
    auto operator()(AVPacket *packet) const noexcept -> void { av_packet_free(&packet); }
};

// --- DRM/KMS ---
// Unlike FFmpeg's, these take the pointer itself (drmFreeDevice() excepted).

/// Deleter for drmModeConnector (drmModeFreeConnector)
struct FreeDrmConnector {
    /// Also frees its mode and property arrays; anything pointing into them dangles.
    auto operator()(drmModeConnector *connector) const noexcept -> void { drmModeFreeConnector(connector); }
};

/// Deleter for drmModeCrtc (drmModeFreeCrtc)
struct FreeDrmCrtc {
    /// Frees the snapshot from drmModeGetCrtc().
    auto operator()(drmModeCrtc *crtc) const noexcept -> void { drmModeFreeCrtc(crtc); }
};

/// Deleter for drmDevice (drmFreeDevice)
struct FreeDrmDevice {
    /// The exception: takes a double pointer.
    auto operator()(drmDevice *device) const noexcept -> void { drmFreeDevice(&device); }
};

/// Deleter for drmModeEncoder (drmModeFreeEncoder)
struct FreeDrmEncoder {
    /// Frees the snapshot from drmModeGetEncoder().
    auto operator()(drmModeEncoder *encoder) const noexcept -> void { drmModeFreeEncoder(encoder); }
};

/// Deleter for drmModeObjectProperties (drmModeFreeObjectProperties)
struct FreeDrmObjectProperties {
    /// Frees the id/value arrays from drmModeObjectGetProperties().
    auto operator()(drmModeObjectProperties *props) const noexcept -> void { drmModeFreeObjectProperties(props); }
};

/// Deleter for drmModePlaneRes (drmModeFreePlaneResources)
struct FreeDrmPlaneResources {
    /// Frees the plane id list from drmModeGetPlaneResources().
    auto operator()(drmModePlaneRes *resources) const noexcept -> void { drmModeFreePlaneResources(resources); }
};

/// Deleter for drmModePropertyRes (drmModeFreeProperty)
struct FreeDrmProperty {
    /// Frees one property descriptor, including its enum-name table.
    auto operator()(drmModePropertyRes *prop) const noexcept -> void { drmModeFreeProperty(prop); }
};

/// Deleter for drmModeRes (drmModeFreeResources)
struct FreeDrmResources {
    /// Frees the connector/encoder/CRTC id lists from drmModeGetResources().
    auto operator()(drmModeRes *resources) const noexcept -> void { drmModeFreeResources(resources); }
};

#endif // VDR_VAAPIVIDEO_COMMON_H
