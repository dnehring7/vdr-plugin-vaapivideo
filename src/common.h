// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file common.h
 * @brief RAII deleters, version guards, and shared definitions
 */

#ifndef VDR_VAAPIVIDEO_COMMON_H
#define VDR_VAAPIVIDEO_COMMON_H

// config.h includes nothing of ours, so this stays acyclic; the DRM helpers below fall back to its display defaults.
#include "config.h"

// ============================================================================
// === C++ STANDARD LIBRARY ===
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <numeric>
#include <span>
#include <vector>

// ============================================================================
// === DRM/KMS ===
// ============================================================================

#include <libdrm/drm_mode.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

// ============================================================================
// === FFMPEG HEADERS ===
// ============================================================================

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

// ============================================================================
// === VDR HEADERS ===
// ============================================================================

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/config.h>
#pragma GCC diagnostic pop
#include <vdr/thread.h>

// ============================================================================
// === VERSION CHECKS ===
// ============================================================================

#if APIVERSNUM < 20606
#error "VDR 2.6.6+ required (APIVERSNUM >= 20606)"
#endif

#if LIBAVCODEC_VERSION_INT < AV_VERSION_INT(61, 3, 100)
#error "FFmpeg 7.0+ required (libavcodec 61.3.100+)"
#endif

// ============================================================================
// === PLUGIN METADATA ===
// ============================================================================

/// Shown by "vdr -h" and in VDR's plugin list.
inline constexpr const char *PLUGIN_DESCRIPTION = trNOOP("Hardware-accelerated video playback with VAAPI");
inline constexpr const char *PLUGIN_NAME = "vaapivideo"; ///< VDR plugin name; GetPlugin() / CallPlugin() key
inline constexpr const char *PLUGIN_VERSION = "1.12.1";  ///< Reported to VDR; Makefile and release CI parse this line

// ============================================================================
// === TRANSLATION ===
// ============================================================================

/// Translate a label: the plugin catalog first, then VDR's. So "auto" (unmarked) comes from VDR, and a word the
/// plugin translates itself still falls back to VDR in languages the plugin does not ship.
[[nodiscard]] inline auto TrLabel(const char *label) -> const char * {
    const char *translated = tr(label);
    return translated != label ? translated : trVDR(label);
}

// ============================================================================
// === LOGGING ===
// ============================================================================

/// Log text for a flag.
[[nodiscard]] constexpr auto YesNo(bool value) noexcept -> const char * { return value ? "yes" : "no"; }

/// Debug log line emitted only while tracing is on (-t / --trace, SVDRP TRACE on|off). Like VDR's dsyslog it
/// leaves its arguments unevaluated while the gate is closed, so the A/V-sync hot paths can carry their per-frame
/// narration on it (see AVSYNC.md "Tracing"); what a user needs without -t stays on dsyslog/isyslog.
#define tsyslog(...) void(IsTraceEnabled() && (dsyslog(__VA_ARGS__), true)) // NOLINT(cppcoreguidelines-macro-usage)

// ============================================================================
// === CONSTANTS ===
// ============================================================================

/// libavformat rw_timeout of the mediaplayer's opens: a network transfer that stalls this long fails, so an
/// unattended playlist or slideshow moves on. Generous, as a slow server may take seconds to send its first byte.
inline constexpr int64_t NETWORK_IO_TIMEOUT_US = 30'000'000;
inline constexpr int SHUTDOWN_TIMEOUT_MS = 5000; ///< Bound on waiting for a worker thread to exit

// --- VDR trick-speed model (vdr/dvbplayer.c, VDR's names) ---
// The mediaplayer reproduces it and the decoder decodes the TrickSpeed() values it yields, so both must agree
// with VDR: fast 12/speed = 6/3/1, slow forward the bare slowdown 2/4/8, slow reverse slowdown * 12 = 24/48/96,
// clamped to 63.
inline constexpr int VDR_MAX_SPEEDS = 3;            ///< Notches from normal to the extreme in either direction
inline constexpr int VDR_MAX_VIDEO_SLOWMOTION = 63; ///< Clamp on the TrickSpeed() value; only reverse /8 (96) hits it
inline constexpr int VDR_NORMAL_SPEED = 4;          ///< Index of the normal-speed '1' entry in VDR_SPEEDS
inline constexpr int VDR_SPEED_MULT = 12;           ///< TrickSpeed() numerator; slow forward passes the bare slowdown
/// Notch table: >0 fast divisors, <0 slowdowns, the 0 sentinels saturate.
inline constexpr std::array<int, 9> VDR_SPEEDS{0, -2, -4, -8, 1, 2, 4, 12, 0};
static_assert(VDR_SPEEDS.at(VDR_NORMAL_SPEED) == 1);

// ============================================================================
// === HDR STREAM CLASSIFICATION ===
// ============================================================================

/// Coarse HDR classification of a video stream. The decoder derives it from the frame a filter graph is built
/// on (BT.2020 primaries, PQ or HLG transfer, 10+ bits); the display picks the DRM/KMS output path from it
/// (SDR BT.709 NV12 versus HDR10/HLG P010 BT.2020).
enum class StreamHdrKind : uint8_t {
    Sdr = 0,   ///< Not HDR: the SDR BT.709 pipeline
    Hdr10 = 1, ///< BT.2020 primaries + SMPTE ST 2084 (PQ) transfer, 10-bit
    Hlg = 2,   ///< BT.2020 primaries + ARIB STD-B67 (HLG) transfer, 10-bit
};

/// HDR metadata of a stream: the frame's side data, backfilled from the container. With `kind == Sdr` the
/// `mastering*` / `contentLight*` fields are meaningless. Missing metadata (common for HLG) is fine: the
/// infoframe then carries zeros, which HDMI 2.1 section 7.6.1 defines as "unknown".
struct HdrStreamInfo {
    AVContentLightMetadata contentLight{};  ///< MaxCLL / MaxFALL; valid iff hasContentLight
    bool hasContentLight{};                 ///< True iff AV_FRAME_DATA_CONTENT_LIGHT_LEVEL was present
    bool hasMasteringDisplay{};             ///< True iff AV_FRAME_DATA_MASTERING_DISPLAY_METADATA was present
    StreamHdrKind kind{StreamHdrKind::Sdr}; ///< Classification result
    AVMasteringDisplayMetadata mastering{}; ///< Display primaries + luminance; valid iff hasMasteringDisplay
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

/// One-shot "time to first ..." trace for a stream start. While tracing is on, SetPlayMode() arms every
/// component with one common epoch; each reports its first post-start milestones exactly once as
/// "+N ms" after it, so a single journal excerpt shows where channel-switch latency went (see AVSYNC.md
/// "Stream-start trace"). The milestones are emitted with tsyslog(), so turning tracing off mid-stream
/// drops the ones still pending.
/// Lock-free so it may sit on hot paths: once drained, Fire() is a single acquire load.
struct StreamStartTrace {
    std::atomic<uint64_t> epochMs{0}; ///< cTimeMs::Now() at the switch; read only when a milestone fires
    std::atomic<uint32_t> pending{0}; ///< Bit per milestone still to report; 0 = disarmed / drained

    /// Arm with the switch epoch and the set of milestones to report (component-defined bit mask).
    auto Arm(uint64_t epoch, uint32_t mask) noexcept -> void {
        epochMs.store(epoch, std::memory_order_relaxed);
        pending.store(mask, std::memory_order_release); // publishes epochMs to every Fire() that sees the mask
    }
    /// Disarm: every remaining milestone is dropped silently.
    auto Disarm() noexcept -> void { pending.store(0, std::memory_order_relaxed); }
    /// Report milestone @p bit: ms since the epoch on its first firing, -1 when it already fired,
    /// the trace is disarmed, or another thread won the race for the bit.
    [[nodiscard]] auto Fire(uint32_t bit) noexcept -> int64_t {
        if ((pending.load(std::memory_order_acquire) & bit) == 0) [[likely]] {
            return -1;
        }
        if ((pending.fetch_and(~bit, std::memory_order_acq_rel) & bit) == 0) [[unlikely]] {
            return -1;
        }
        return static_cast<int64_t>(cTimeMs::Now() - epochMs.load(std::memory_order_relaxed));
    }
    /// True while @p bit has not fired yet -- for callers that must probe state before deciding to fire.
    [[nodiscard]] auto IsPending(uint32_t bit) const noexcept -> bool {
        return (pending.load(std::memory_order_acquire) & bit) != 0;
    }
};

// ============================================================================
// === HDMI AUDIO ===
// ============================================================================

/// Keeps ALSA prepares out of display modesets. While a modeset has the link's audio off, i915 reads the HDA pin
/// control back as 0, and an HBR prepare (TrueHD, DTS-HD MA) in that window writes it back without output enable:
/// HDMI audio stays silent until the codec re-initializes, as Intel enables the pin only then. A leaf lock: the
/// display holds it for a modeset commit, audio for a prepare.
[[nodiscard]] inline auto HdmiModesetMutex() -> cMutex & {
    static cMutex mutex;
    return mutex;
}

// ============================================================================
// === DRM/KMS MODE IDENTITY ===
// ============================================================================

/// Exact refresh rate of a KMS mode, in millihertz; 0 for a degenerate mode.
///
/// drmModeModeInfo::vrefresh is rounded to whole Hz, so 59.94 and 60 (and 23.976 and 24) look alike there --
/// fatal for cadence matching, where the wrong one costs a duplicated frame every ~1000. Mirrors the kernel's
/// drm_mode_vrefresh(), so the value rounds to what the driver reports.
[[nodiscard]] inline auto ModeRefreshMilliHz(const drmModeModeInfo &mode) noexcept -> uint32_t {
    if (mode.htotal == 0 || mode.vtotal == 0 || mode.clock == 0) [[unlikely]] {
        return 0;
    }
    // Interlaced modes are quoted at their FIELD rate; doublescan and vscan divide it.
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

/// Two modes are "the same output" iff size, exact rate and 3D layout agree; drmModeModeInfo also carries
/// timing detail that is irrelevant to whether a modeset is worth its HDMI relink.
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

/// An exact width:height ratio. Rational rather than a double so the VPP fit can cross-multiply in
/// integers (see cVideoFilterChain::Build).
struct AspectRatio {
    uint32_t den{1}; ///< Height side of the ratio
    uint32_t num{1}; ///< Width side of the ratio
};

/// Picture aspect a KMS mode is meant to be shown at, as an exact ratio.
///
/// Not hdisplay/vdisplay: the CEA SD timings (720x576, 720x480) are anamorphic and exist in both a
/// 4:3 and a 16:9 variant differing only in the picture-aspect flag. Falls back to the pixel ratio
/// for VESA/GTF timings, which are square-pixel by construction.
///
/// The flag survives drm_mode_getconnector() only once DRM_CLIENT_CAP_ATOMIC (or
/// DRM_CLIENT_CAP_ASPECT_RATIO) is taken on the fd. It also round-trips into our mode blob, which
/// is what makes the driver emit the CEA VIC / AVI-InfoFrame aspect that tells the TV to stretch
/// an anamorphic raster back out.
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

/// Double form of ModePictureAspectRatio(), for the mode matcher's aspect tolerance test.
[[nodiscard]] inline auto ModePictureAspect(const drmModeModeInfo &mode) noexcept -> double {
    const AspectRatio aspect = ModePictureAspectRatio(mode);
    if (aspect.den == 0) [[unlikely]] {
        return CONFIG_DISPLAY_ASPECT_DEFAULT;
    }
    return static_cast<double>(aspect.num) / static_cast<double>(aspect.den);
}

/// Pixel aspect of a mode's scanout raster: how much wider than tall one framebuffer pixel lands on the panel.
/// 1:1 on every square-pixel timing, 64:45 / 32:27 on a 720x576 / 720x480 flagged 16:9.
///
/// KMS scanout is 1:1 (no plane scaler in the path), so the VPP-fitted framebuffer is the only place to
/// compensate the anamorphic stretch. Get it wrong and a 16:9 source is letterboxed into a 1.25:1 raster the
/// TV then stretches back out: ~30% short vertically.
[[nodiscard]] inline auto ModePixelAspectRatio(const drmModeModeInfo &mode) noexcept -> AspectRatio {
    const AspectRatio picture = ModePictureAspectRatio(mode);
    if (mode.hdisplay == 0 || mode.vdisplay == 0 || picture.num == 0 || picture.den == 0) [[unlikely]] {
        return {.den = 1, .num = 1};
    }
    // par = picture / (hdisplay/vdisplay). Reduced so the filter's cross-multiply stays far from
    // overflow and an equality test against 1:1 is exact.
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

// Big-endian loads for the PES/ES parsers. Spelled out because FFmpeg's AV_RB16/AV_RB32 type-pun through a
// C cast; compilers fold these into a single load + bswap.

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

/// Convert an FFmpeg AVERROR code to a human-readable error string. The returned temporary's .data() lives
/// to the end of the full expression: esyslog("failed: %s", AvErr(ret).data());
[[nodiscard]] inline auto AvErr(int errnum) noexcept -> std::array<char, AV_ERROR_MAX_STRING_SIZE> {
    std::array<char, AV_ERROR_MAX_STRING_SIZE> buf{};
    av_make_error_string(buf.data(), buf.size(), errnum);
    return buf;
}

/// The AVHWFramesContext a hw_frames_ctx carries. The one home of FFmpeg's documented cast of AVBufferRef::data.
[[nodiscard]] inline auto HwFramesContextOf(const AVBufferRef *ref) noexcept -> AVHWFramesContext * {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- FFmpeg ABI
    return reinterpret_cast<AVHWFramesContext *>(ref->data);
}

/// Copy @p data into @p staging followed by AV_INPUT_BUFFER_PADDING_SIZE zero bytes, as av_parser_parse2()
/// requires. A parser reads past the end of its input (ff_combine_frame() copies a frame's end plus the padding),
/// and a PES payload may end where the player's heap block ends: the dvd plugin allocates each PES separately.
/// @p staging keeps its capacity across calls; the returned span excludes the padding.
[[nodiscard]] inline auto PadParserInput(std::vector<uint8_t> &staging, std::span<const uint8_t> data)
    -> std::span<const uint8_t> {
    staging.resize(data.size() + AV_INPUT_BUFFER_PADDING_SIZE);
    std::ranges::copy(data, staging.begin());
    std::ranges::fill(std::span{staging}.subspan(data.size()), uint8_t{0});
    return std::span{staging}.first(data.size());
}

/// Deinterlace verdict for a decoded frame; single source of truth.
///
/// @p streamInterlaced is a positive sequence/container hint (MPEG-2 progressive_sequence, or the container
/// field_order) that forces deinterlace where the per-frame flag is unreliable: FFmpeg clears
/// AV_FRAME_FLAG_INTERLACED on a progressive-coded I-picture even inside an interlaced MPEG-2 sequence -- exactly
/// the picture the lazy first-frame filter build samples. It only ever forces deinterlace on; the PES path sets it
/// for MPEG-2 only, as the H.264/HEVC per-frame flag is reliable.
[[nodiscard]] inline auto ShouldDeinterlaceFrame(const AVFrame *frame, bool streamInterlaced) noexcept -> bool {
    if (frame == nullptr) [[unlikely]] {
        return false;
    }
    return streamInterlaced || (frame->flags & AV_FRAME_FLAG_INTERLACED) != 0;
}

// ============================================================================
// === RAII CUSTOM DELETERS ===
// ============================================================================

// --- FFmpeg Deleters ---
// These free functions take a double pointer and null it, hence the address-of below (av_parser_close excepted).

/// Deleter for AVBufferRef (av_buffer_unref)
struct FreeAVBufferRef {
    /// Drops one reference; the buffer dies with the last one.
    auto operator()(AVBufferRef *ref) const noexcept -> void { av_buffer_unref(&ref); }
};

/// Deleter for AVCodecContext (avcodec_free_context)
struct FreeAVCodecContext {
    /// Closes the codec before freeing the context.
    auto operator()(AVCodecContext *ctx) const noexcept -> void { avcodec_free_context(&ctx); }
};

/// Deleter for AVCodecParameters (avcodec_parameters_free)
struct FreeAVCodecParameters {
    /// Frees the parameters and their extradata.
    auto operator()(AVCodecParameters *par) const noexcept -> void { avcodec_parameters_free(&par); }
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

/// Deleter for AVPacket (av_packet_free)
struct FreeAVPacket {
    /// Releases the payload reference, then frees the packet.
    auto operator()(AVPacket *pkt) const noexcept -> void { av_packet_free(&pkt); }
};

// --- DRM Deleters ---
// Unlike FFmpeg's, these take the pointer itself -- drmFreeDevice() being the one exception.

/// Deleter for drmModeConnector (drmModeFreeConnector)
struct FreeDrmConnector {
    /// Also frees its mode and property arrays -- anything pointing into them dangles.
    auto operator()(drmModeConnector *conn) const noexcept -> void { drmModeFreeConnector(conn); }
};

/// Deleter for drmModeCrtc (drmModeFreeCrtc)
struct FreeDrmCrtc {
    /// Frees the snapshot from drmModeGetCrtc().
    auto operator()(drmModeCrtc *crtc) const noexcept -> void { drmModeFreeCrtc(crtc); }
};

/// Deleter for drmDevice (drmFreeDevice)
struct FreeDrmDevice {
    /// The exception: takes a double pointer.
    auto operator()(drmDevice *dev) const noexcept -> void { drmFreeDevice(&dev); }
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
    auto operator()(drmModePlaneRes *res) const noexcept -> void { drmModeFreePlaneResources(res); }
};

/// Deleter for drmModePropertyRes (drmModeFreeProperty)
struct FreeDrmProperty {
    /// Frees one property descriptor, including its enum-name table.
    auto operator()(drmModePropertyRes *prop) const noexcept -> void { drmModeFreeProperty(prop); }
};

/// Deleter for drmModeRes (drmModeFreeResources)
struct FreeDrmResources {
    /// Frees the connector/encoder/CRTC id lists from drmModeGetResources().
    auto operator()(drmModeRes *res) const noexcept -> void { drmModeFreeResources(res); }
};

#endif // VDR_VAAPIVIDEO_COMMON_H
