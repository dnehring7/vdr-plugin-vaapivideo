// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file caps.cpp
 * @brief Hardware capability derivation (GPU, display, audio sink); stateless
 *
 * One section per capability domain in caps.h order (GPU, display, audio), each with its
 * anonymous-namespace helpers next to the entry point that uses them, so a domain reads
 * top to bottom on its own. The live-handle I/O that feeds the EDID/ELD parsers stays with
 * its owner (see caps.h).
 */

#include "caps.h"

#include "common.h"
#include "config.h"

// C++ standard library
#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Platform
#include <fcntl.h>
#include <unistd.h>

// FFmpeg (codec ids for AudioSinkCaps::Supports, filter lookup for the VPP probe)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/codec_id.h>
#include <libavfilter/avfilter.h>
}
#pragma GCC diagnostic pop

// VAAPI
#include <va/va.h>
#include <va/va_drm.h>
#include <va/va_vpp.h>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// ============================================================================
// === GPU CAPABILITIES ===
// ============================================================================

namespace {

/// RAII guard for the probe's throwaway VADisplay + render fd: vaTerminate() before close(fd), as
/// libva requires.
class ProbeVaDisplay {
  public:
    /// Takes over @p vaDisplay and its render node @p renderFd.
    ProbeVaDisplay(VADisplay vaDisplay, int renderFd) noexcept : display{vaDisplay}, fd{renderFd} {}
    /// vaTerminate() first: the display still uses the fd.
    ~ProbeVaDisplay() noexcept {
        if (display) {
            vaTerminate(display);
        }
        if (fd >= 0) {
            close(fd);
        }
    }
    ///@{
    /// Sole owner of the display and its fd: no copies, no moves.
    ProbeVaDisplay(const ProbeVaDisplay &) = delete;
    ProbeVaDisplay(ProbeVaDisplay &&) = delete;
    auto operator=(const ProbeVaDisplay &) -> ProbeVaDisplay & = delete;
    auto operator=(ProbeVaDisplay &&) -> ProbeVaDisplay & = delete;
    ///@}

  private:
    VADisplay display; ///< Terminated first
    int fd;            ///< Render node; closed after vaTerminate()
};

/// True if the driver allocates a 64x64 surface with exactly @p fourcc. RT formats (YUV420,
/// YUV420_10) are classes a driver may satisfy with YV12/I010 instead of NV12/P010, while
/// scale_vaapi and the DRM plane need the exact FourCC.
[[nodiscard]] auto CanCreateSurfaceFourcc(VADisplay display, unsigned int rtFormat, uint32_t fourcc) noexcept -> bool {
    VASurfaceAttrib attrib{.type = VASurfaceAttribPixelFormat,
                           .flags = VA_SURFACE_ATTRIB_SETTABLE,
                           .value = {.type = VAGenericValueTypeInteger, .value = {.i = static_cast<int>(fourcc)}}};

    VASurfaceID surface = VA_INVALID_SURFACE;
    if (vaCreateSurfaces(display, rtFormat, 64, 64, &surface, 1, &attrib, 1) != VA_STATUS_SUCCESS) {
        return false;
    }
    vaDestroySurfaces(display, &surface, 1);
    return true;
}

/// True iff @p profile offers VLD (bitstream decode) with @p rtFormat, VA_RT_FORMAT_YUV420 (8-bit)
/// or VA_RT_FORMAT_YUV420_10 (10-bit / HDR). VLD without the RT format may decode into a surface
/// class the filter chain cannot take.
[[nodiscard]] auto HasVldDecode(VADisplay display, VAProfile profile, unsigned int rtFormat) noexcept -> bool {
    const int maxEp = vaMaxNumEntrypoints(display);
    if (maxEp <= 0) [[unlikely]] {
        return false;
    }

    std::vector<VAEntrypoint> entrypoints(static_cast<size_t>(maxEp));
    int epCount = 0;
    if (vaQueryConfigEntrypoints(display, profile, entrypoints.data(), &epCount) != VA_STATUS_SUCCESS) {
        return false;
    }

    // Driver bug guard: epCount > maxEp would walk past the allocated buffer.
    const size_t validCount = (epCount > 0) ? std::min(static_cast<size_t>(epCount), entrypoints.size()) : size_t{0};
    const std::span<const VAEntrypoint> valid{entrypoints.data(), validCount};
    if (std::ranges::find(valid, VAEntrypointVLD) == valid.end()) {
        return false;
    }

    VAConfigAttrib attrib{};
    attrib.type = VAConfigAttribRTFormat;
    if (vaGetConfigAttributes(display, profile, VAEntrypointVLD, &attrib, 1) != VA_STATUS_SUCCESS) {
        return false;
    }

    return (attrib.value & rtFormat) != 0U;
}

} // namespace

auto ProbeGpuCaps(std::string_view renderNode) noexcept -> std::optional<GpuCaps> {
    GpuCaps caps{};

    // Own fd and VADisplay, never FFmpeg's (see the header).
    const std::string renderPath{renderNode};
    const int renderFd = open(renderPath.c_str(), O_RDWR | O_CLOEXEC);
    if (renderFd < 0) [[unlikely]] {
        esyslog("vaapivideo/caps: failed to open '%s': %s", renderPath.c_str(), std::strerror(errno));
        return std::nullopt;
    }

    // fd-only guard until vaInitialize() succeeds, then handed to ProbeVaDisplay.
    struct FdGuard {
        int fd;
        explicit FdGuard(int f) noexcept : fd{f} {}
        ~FdGuard() noexcept {
            if (fd >= 0) {
                close(fd);
            }
        }
        FdGuard(const FdGuard &) = delete;
        FdGuard(FdGuard &&) = delete;
        auto operator=(const FdGuard &) -> FdGuard & = delete;
        auto operator=(FdGuard &&) -> FdGuard & = delete;
        [[nodiscard]] auto Release() noexcept -> int {
            const int r = fd;
            fd = -1;
            return r;
        }
    };
    FdGuard fdGuard{renderFd};

    // -Wanalyzer-fd-leak false positive on libva calls; FdGuard above is the real guard.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wanalyzer-fd-leak"
#endif
    VADisplay vaDisplay = vaGetDisplayDRM(renderFd);
    if (!vaDisplay) [[unlikely]] {
        esyslog("vaapivideo/caps: vaGetDisplayDRM failed on '%s'", renderPath.c_str());
        return std::nullopt;
    }

    int vaMajor = 0;
    int vaMinor = 0;
    if (const VAStatus status = vaInitialize(vaDisplay, &vaMajor, &vaMinor); status != VA_STATUS_SUCCESS) [[unlikely]] {
        esyslog("vaapivideo/caps: vaInitialize failed: %s", vaErrorStr(status));
        return std::nullopt;
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    // From here ProbeVaDisplay owns the fd (vaTerminate, then close).
    const ProbeVaDisplay vaRaii{vaDisplay, fdGuard.Release()};

    if (const char *vendorStr = vaQueryVendorString(vaDisplay); vendorStr != nullptr) {
        caps.vendorName = vendorStr;
    }
    isyslog("vaapivideo/caps: VA-API driver '%s'", caps.vendorName.empty() ? "(unknown)" : caps.vendorName.c_str());

    // Probe 8-bit and 10-bit independently per codec: a driver may list Main10 without Main, so
    // neither bit implies the other. Only the codecs the plugin decodes are probed.
    const int maxProfiles = vaMaxNumProfiles(vaDisplay);
    if (maxProfiles <= 0) [[unlikely]] {
        esyslog("vaapivideo/caps: vaMaxNumProfiles returned %d", maxProfiles);
        return std::nullopt;
    }
    std::vector<VAProfile> profiles(static_cast<size_t>(maxProfiles));
    int numProfiles = 0;
    if (vaQueryConfigProfiles(vaDisplay, profiles.data(), &numProfiles) == VA_STATUS_SUCCESS) {
        // Driver bug guard: numProfiles > maxProfiles would walk past the buffer.
        const size_t validProfiles =
            (numProfiles > 0) ? std::min(static_cast<size_t>(numProfiles), profiles.size()) : size_t{0};
        for (const VAProfile profile : std::span{profiles}.first(validProfiles)) {
            switch (profile) {
                case VAProfileMPEG2Simple:
                case VAProfileMPEG2Main:
                    if (!caps.hwMpeg2 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420)) {
                        caps.hwMpeg2 = true;
                    }
                    break;
                case VAProfileH264ConstrainedBaseline:
                case VAProfileH264Main:
                case VAProfileH264High:
                    if (!caps.hwH264 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420)) {
                        caps.hwH264 = true;
                    }
                    break;
                case VAProfileH264High10:
                    // High10 decoders can usually decode 8-bit streams too; probe both.
                    if (!caps.hwH264 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420)) {
                        caps.hwH264 = true;
                    }
                    if (!caps.hwH264High10 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420_10)) {
                        caps.hwH264High10 = true;
                    }
                    break;
                case VAProfileHEVCMain:
                    if (!caps.hwHevc && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420)) {
                        caps.hwHevc = true;
                    }
                    break;
                case VAProfileHEVCMain10:
                    // Main10 decoders handle 8-bit Main too, and a driver may list only Main10.
                    if (!caps.hwHevc && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420)) {
                        caps.hwHevc = true;
                    }
                    if (!caps.hwHevcMain10 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420_10)) {
                        caps.hwHevcMain10 = true;
                    }
                    break;
                case VAProfileAV1Profile0:
                    if (!caps.hwAv1 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420)) {
                        caps.hwAv1 = true;
                    }
                    if (!caps.hwAv1Main10 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420_10)) {
                        caps.hwAv1Main10 = true;
                    }
                    break;
                case VAProfileVP9Profile0:
                    if (!caps.hwVp9 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420)) {
                        caps.hwVp9 = true;
                    }
                    break;
                case VAProfileVP9Profile2:
                    // Profile 2 is the 10/12-bit YUV 4:2:0 profile (HDR-capable VP9).
                    if (!caps.hwVp9Profile2 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420_10)) {
                        caps.hwVp9Profile2 = true;
                    }
                    break;
                    // HEVC range extensions / SCC / 12-bit are out of scope: the pipeline is
                    // 4:2:0 only and the scanout path doesn't ingest 12-bit P012 surfaces.
                case VAProfileVVCMain10:
                    // H.266 Main 10 also decodes 8-bit streams, so both RT formats are probed
                    // (the AV1 split). Without vvc_vaapi in the lavc build the flags are harmless:
                    // avcodec_get_hw_config() offers no HW config and the decoder falls back to SW.
                    if (!caps.hwVvc && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420)) {
                        caps.hwVvc = true;
                    }
                    if (!caps.hwVvcMain10 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420_10)) {
                        caps.hwVvcMain10 = true;
                    }
                    break;
                default:
                    break;
            }
        }
    }

    isyslog("vaapivideo/caps: decode -- mpeg2=%s h264=%s/%s hevc=%s/%s av1=%s/%s vp9=%s/%s vvc=%s/%s",
            caps.hwMpeg2 ? "hw" : "sw", caps.hwH264 ? "hw" : "sw", caps.hwH264High10 ? "hw10" : "sw10",
            caps.hwHevc ? "hw" : "sw", caps.hwHevcMain10 ? "hw10" : "sw10", caps.hwAv1 ? "hw" : "sw",
            caps.hwAv1Main10 ? "hw10" : "sw10", caps.hwVp9 ? "hw" : "sw", caps.hwVp9Profile2 ? "hw10" : "sw10",
            caps.hwVvc ? "hw" : "sw", caps.hwVvcMain10 ? "hw10" : "sw10");

    // vaQueryVideoProcFilters() needs a live context (config + surface + context): a minimal 64x64
    // one, destroyed explicitly before vaRaii runs.
    VAConfigID configId = VA_INVALID_ID;
    if (const VAStatus status = vaCreateConfig(vaDisplay, VAProfileNone, VAEntrypointVideoProc, nullptr, 0, &configId);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        esyslog("vaapivideo/caps: vaCreateConfig(VAEntrypointVideoProc) failed: %s", vaErrorStr(status));
        return std::nullopt;
    }

    // 64x64: a zero-size probe can crash the driver, and some VPP entrypoints reject
    // sub-macroblock sizes. NV12 is mandatory: scale_vaapi outputs it on the SDR path and the DRM
    // video plane consumes it, with no fallback.
    if (!CanCreateSurfaceFourcc(vaDisplay, VA_RT_FORMAT_YUV420, VA_FOURCC_NV12)) [[unlikely]] {
        vaDestroyConfig(vaDisplay, configId);
        esyslog("vaapivideo/caps: cannot allocate an NV12 surface");
        return std::nullopt;
    }
    VASurfaceID surface = VA_INVALID_SURFACE;
    if (const VAStatus status = vaCreateSurfaces(vaDisplay, VA_RT_FORMAT_YUV420, 64, 64, &surface, 1, nullptr, 0);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        vaDestroyConfig(vaDisplay, configId);
        esyslog("vaapivideo/caps: vaCreateSurfaces failed: %s", vaErrorStr(status));
        return std::nullopt;
    }

    // P010 is optional: without it HDR passthrough is off, and 10-bit streams are converted to NV12
    // by scale_vaapi. The exact FourCC, since the YUV420_10 class may mean I010.
    caps.vppP010 = CanCreateSurfaceFourcc(vaDisplay, VA_RT_FORMAT_YUV420_10, VA_FOURCC_P010);

    VAContextID contextId = VA_INVALID_ID;
    if (const VAStatus status = vaCreateContext(vaDisplay, configId, 64, 64, 0, &surface, 1, &contextId);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        vaDestroySurfaces(vaDisplay, &surface, 1);
        vaDestroyConfig(vaDisplay, configId);
        esyslog("vaapivideo/caps: vaCreateContext failed: %s", vaErrorStr(status));
        return std::nullopt;
    }

    std::array<VAProcFilterType, VAProcFilterCount> filters{};
    auto numFilters = static_cast<unsigned int>(filters.size());
    if (vaQueryVideoProcFilters(vaDisplay, contextId, filters.data(), &numFilters) != VA_STATUS_SUCCESS) {
        numFilters = 0;
    }

    // Driver bug guard: same overflow risk as numProfiles / epCount above.
    const std::span<const VAProcFilterType> validFilters{filters.data(),
                                                         std::min(static_cast<size_t>(numFilters), filters.size())};
    // Driver support is not enough: a reduced FFmpeg build may lack the filter, and a graph naming it
    // fails to build.
    for (const auto filter : validFilters) {
        if (filter == VAProcFilterNoiseReduction) {
            caps.vppDenoise = avfilter_get_by_name("denoise_vaapi") != nullptr;
        } else if (filter == VAProcFilterSharpening) {
            caps.vppSharpness = avfilter_get_by_name("sharpness_vaapi") != nullptr;
        }
    }

    // Quality order motion_compensated > motion_adaptive > weave > bob. The best mode feeds
    // deinterlace_vaapi on the HW-decode path; empty means no HW deinterlacer (SW decode
    // deinterlaces in software anyway).
    std::array<VAProcFilterCapDeinterlacing, VAProcDeinterlacingCount> deintCaps{};
    auto numDeintCaps = static_cast<unsigned int>(deintCaps.size());
    if (vaQueryVideoProcFilterCaps(vaDisplay, contextId, VAProcFilterDeinterlacing, deintCaps.data(), &numDeintCaps) ==
        VA_STATUS_SUCCESS) {
        // Names from VppDeintModeArg() (config.h): the probe, ClampDeinterlaceMode() and the log share
        // one quality order.
        struct DeintModeRow {
            VAProcDeinterlacingType type;
            VppDeintMode mode;
        };
        static constexpr auto kDeintModes = std::to_array<DeintModeRow>({
            {.type = VAProcDeinterlacingMotionCompensated, .mode = VppDeintMode::MotionCompensated},
            {.type = VAProcDeinterlacingMotionAdaptive, .mode = VppDeintMode::MotionAdaptive},
            {.type = VAProcDeinterlacingWeave, .mode = VppDeintMode::Weave},
            {.type = VAProcDeinterlacingBob, .mode = VppDeintMode::Bob},
        });

        // Driver bug guard: same overflow risk as numFilters / numProfiles.
        const std::span<const VAProcFilterCapDeinterlacing> validDeintCaps{
            deintCaps.data(), std::min(static_cast<size_t>(numDeintCaps), deintCaps.size())};
        // Mask EVERY advertised mode, not just the best: ClampDeinterlaceMode() needs to know which
        // lower modes exist (a GPU may advertise only one). In descending order the first hit is the best.
        for (const auto &[type, mode] : kDeintModes) {
            if (std::ranges::any_of(validDeintCaps, [type](const auto &c) -> bool { return c.type == type; })) {
                caps.deinterlaceModeMask |= 1U << static_cast<unsigned>(mode);
                if (caps.deinterlaceMode.empty()) {
                    caps.deinterlaceMode = VppDeintModeArg(mode);
                }
            }
        }
    }

    vaDestroyContext(vaDisplay, contextId);
    vaDestroySurfaces(vaDisplay, &surface, 1);
    vaDestroyConfig(vaDisplay, configId);
    // vaRaii terminates the display and closes the fd on return.

    // The full advertised set, so ClampDeinterlaceMode()'s choice on limited drivers is explainable.
    std::string deintModes;
    for (int rank = 0; rank < CONFIG_VPP_DEINT_MODE_COUNT; ++rank) {
        if ((caps.deinterlaceModeMask & (1U << static_cast<unsigned>(rank))) != 0) {
            if (!deintModes.empty()) {
                deintModes += ',';
            }
            deintModes += VppDeintModeArg(static_cast<VppDeintMode>(rank));
        }
    }
    isyslog("vaapivideo/caps: VPP -- denoise=%s sharpen=%s deinterlace=%s (best=%s) p010=%s",
            caps.vppDenoise ? "yes" : "no", caps.vppSharpness ? "yes" : "no",
            deintModes.empty() ? "none" : deintModes.c_str(),
            caps.deinterlaceMode.empty() ? "none" : caps.deinterlaceMode.c_str(), caps.vppP010 ? "yes" : "no");
    return caps;
}

// ============================================================================
// === DISPLAY CAPABILITIES ===
// ============================================================================

auto DisplayCaps::CanDriveDeepPlane() const noexcept -> bool { return planeSupportsP010 && planeColorEncodingBt709; }

auto DisplayCaps::CanDriveHdrPlane() const noexcept -> bool {
    // Missing any one of these makes an HDR commit silently fall back or fail with EINVAL.
    return hasHdrOutputMetadata && hasColorspaceEnum && colorspaceBt2020Ycc && hasMaxBpc && maxBpcSupported >= 10 &&
           CanDriveDeepPlane() && planeColorEncodingBt2020;
}

auto DisplayCaps::SelectDeepLink(uint32_t modeClockKhz) const noexcept -> DeepLink {
    if (!CanDriveDeepPlane() || !hasMaxBpc || maxBpcSupported < 10) {
        return DeepLink::None;
    }
    // 10 bpc raise the TMDS clock by 10/8; 64-bit, as a bogus EDID clock times 10 may overflow.
    const uint64_t deepClockKhz = (static_cast<uint64_t>(modeClockKhz) * 10U) / 8U;
    if (sinkDeepColor30 && (sinkMaxTmdsKhz == 0 || deepClockKhz <= sinkMaxTmdsKhz)) {
        return DeepLink::Rgb;
    }
    if (hasYuv420Format && sinkDeepColor30Yuv420 && deepClockKhz / 2U <= sinkMaxTmdsKhz) {
        return DeepLink::Yuv420;
    }
    return DeepLink::None;
}

auto DisplayCaps::SupportsHdrKind(StreamHdrKind kind) const noexcept -> bool {
    if (!CanDriveHdrPlane()) {
        return false;
    }
    switch (kind) {
        case StreamHdrKind::Sdr:
            return true;
        case StreamHdrKind::Hdr10:
            return sinkHdr10Pq && (sinkBt2020Rgb || sinkBt2020Ycc);
        case StreamHdrKind::Hlg:
            return sinkHlg && (sinkBt2020Rgb || sinkBt2020Ycc);
    }
    return false;
}

namespace {

// CTA-861-G sec.7.5.13 HDR Static Metadata Data Block (extended tag 0x06):
//   byte 1 = supported EOTFs bitmap: bit 0=SDR, bit 1=HDR gamma, bit 2=PQ, bit 3=HLG.
// CTA-861-G sec.7.5.6 Colorimetry Data Block (extended tag 0x05):
//   byte 1 = colorimetry flags: bit 6=BT.2020 YCC, bit 7=BT.2020 RGB.
constexpr uint8_t EDID_EOTF_PQ = 1U << 2;                ///< EOTF bitmap: SMPTE ST 2084 (PQ)
constexpr uint8_t EDID_EOTF_HLG = 1U << 3;               ///< EOTF bitmap: HLG
constexpr uint8_t EDID_COLORIMETRY_BT2020_RGB = 1U << 7; ///< Colorimetry flags: BT.2020 RGB
constexpr uint8_t EDID_COLORIMETRY_BT2020_YCC = 1U << 6; ///< Colorimetry flags: BT.2020 YCC
constexpr size_t EDID_BLOCK_BYTES = 128;                 ///< Every EDID block is exactly 128 bytes
constexpr size_t EDID_CHECKSUM_OFFSET = 127;             ///< Byte 127 is the block checksum (not a data block)
constexpr size_t EDID_EXTENSION_COUNT_OFFSET = 126;      ///< Byte 126 of base block: number of extension blocks

// EDID 1.4 sec.3.6.1 Video Input Definition (base block byte 20), digital input (bit 7): bits 6..4 = color bit
// depth, 1 = 6, 2 = 8, 3 = 10 ... 6 = 16 bpc; 0 undefined, 7 reserved. Only from revision 4 on.
constexpr size_t EDID_REVISION_OFFSET = 19;  ///< Base block byte 19: EDID revision (4 for EDID 1.4)
constexpr size_t EDID_INPUT_OFFSET = 20;     ///< Base block byte 20: video input definition
constexpr uint8_t EDID_INPUT_DIGITAL = 0x80; ///< Video input definition: digital input
constexpr uint8_t EDID_DEPTH_10_BPC = 3;     ///< Color bit depth code for 10 bpc
constexpr uint8_t EDID_DEPTH_16_BPC = 6;     ///< Highest defined color bit depth code (16 bpc)

// HDMI 1.4b sec.8.3.2 HDMI Vendor-Specific Data Block (tag 3, OUI 00-0C-03, little-endian in the block); payload
// offsets count from the byte after the block header: [5] bit 4 = DC_30bit, [6] = Max_TMDS_Clock / 5 MHz.
// HDMI 2.1 sec.10.3.2 HF-VSDB (tag 3, OUI C4-5D-D8) and HF-SCDB (extended tag 0x79, two bytes after the tag
// where the HF-VSDB has its OUI): [4] = Max_TMDS_Character_Rate / 5 MHz, 0 = no rate above 340 MHz; [6] bit 0 =
// DC_30bit_420.
constexpr std::array<uint8_t, 3> CEA_OUI_HDMI{0x03, 0x0C, 0x00};       ///< HDMI Licensing OUI, block byte order
constexpr std::array<uint8_t, 3> CEA_OUI_HDMI_FORUM{0xD8, 0x5D, 0xC4}; ///< HDMI Forum OUI, block byte order
constexpr uint8_t CEA_EXT_TAG_HF_SCDB = 0x79;                          ///< HDMI Forum Sink Capability Data Block
constexpr uint8_t CEA_HDMI_DC_30BIT = 1U << 4;                         ///< HDMI VSDB byte 6: 10 bpc deep color
constexpr uint8_t CEA_HF_DC_30BIT_420 = 1U << 0;                       ///< HF-VSDB byte 7: 10 bpc in YCbCr 4:2:0
constexpr uint32_t CEA_TMDS_STEP_KHZ = 5000;                           ///< Unit of every Max_TMDS field

/// Parse one 128-byte CTA-861 extension block (tag 0x02) for HDR EOTF, BT.2020, deep color and the TMDS
/// limit. Per CTA-861-G sec.7.3 a DTD offset of 0 means "no DTDs"; data blocks then span [4, checksum).
/// Malformed blocks are ignored. Results are OR'd into @p caps, so several extension blocks accumulate.
auto ParseCtaExtension(std::span<const uint8_t> ext, DisplayCaps &caps) noexcept -> void {
    const auto raiseTmds = [&caps](uint8_t field) noexcept -> void {
        caps.sinkMaxTmdsKhz = std::max(caps.sinkMaxTmdsKhz, field * CEA_TMDS_STEP_KHZ);
    };
    // HF-VSDB and HF-SCDB share their fields.
    const auto addForum = [&caps, &raiseTmds](std::span<const uint8_t> payload) noexcept -> void {
        if (payload.size() >= 5) {
            raiseTmds(payload[4]);
        }
        if (payload.size() >= 7) {
            caps.sinkDeepColor30Yuv420 = caps.sinkDeepColor30Yuv420 || (payload[6] & CEA_HF_DC_30BIT_420) != 0;
        }
    };
    if (ext.size() < 4 || ext[0] != 0x02) {
        return;
    }
    const size_t dtdOffset = ext[2];
    const size_t dataBlockEnd = (dtdOffset == 0) ? EDID_CHECKSUM_OFFSET : dtdOffset;
    if (dataBlockEnd < 4 || dataBlockEnd > ext.size()) {
        return;
    }
    size_t offset = 4;
    while (offset < dataBlockEnd) {
        const uint8_t header = ext[offset];
        const uint8_t blockTag = header >> 5;
        const uint8_t payloadLen = header & 0x1F;
        if (offset + 1 + payloadLen > dataBlockEnd) {
            break;
        }
        const std::span<const uint8_t> payload = ext.subspan(offset + 1, payloadLen);
        // CTA-861-G sec.7.5: blockTag==7 = "Extended Tag" block; payload[0] is the extended tag.
        if (blockTag == 7 && !payload.empty()) {
            const uint8_t extTag = payload[0];
            if (extTag == 0x06 && payload.size() >= 3) {
                // HDR Static Metadata Data Block (sec.7.5.13): payload[1] = EOTF bitmap.
                caps.sinkHdr10Pq = caps.sinkHdr10Pq || (payload[1] & EDID_EOTF_PQ) != 0;
                caps.sinkHlg = caps.sinkHlg || (payload[1] & EDID_EOTF_HLG) != 0;
            } else if (extTag == 0x05 && payload.size() >= 2) {
                // Colorimetry Data Block (sec.7.5.6): payload[1] = colorimetry bitmap.
                caps.sinkBt2020Rgb = caps.sinkBt2020Rgb || (payload[1] & EDID_COLORIMETRY_BT2020_RGB) != 0;
                caps.sinkBt2020Ycc = caps.sinkBt2020Ycc || (payload[1] & EDID_COLORIMETRY_BT2020_YCC) != 0;
            } else if (extTag == CEA_EXT_TAG_HF_SCDB) {
                addForum(payload);
            }
        } else if (blockTag == 3 && payload.size() >= 3) {
            const auto oui = payload.first<3>();
            if (std::ranges::equal(oui, CEA_OUI_HDMI)) {
                caps.sinkHdmi = true;
                if (payload.size() >= 6) {
                    caps.sinkDeepColor30 = caps.sinkDeepColor30 || (payload[5] & CEA_HDMI_DC_30BIT) != 0;
                }
                if (payload.size() >= 7) {
                    raiseTmds(payload[6]);
                }
            } else if (std::ranges::equal(oui, CEA_OUI_HDMI_FORUM)) {
                addForum(payload);
            }
        }
        offset += 1 + payloadLen;
    }
}

} // namespace

auto ParseEdidSinkCaps(std::span<const uint8_t> edid, DisplayCaps &caps) noexcept -> void {
    if (edid.size() < EDID_BLOCK_BYTES) {
        return;
    }
    // In bounds: offset 126 < EDID_BLOCK_BYTES, the minimum size checked above.
    const size_t extCount = edid[EDID_EXTENSION_COUNT_OFFSET];
    for (size_t i = 0; i < extCount; ++i) {
        const size_t extOffset = EDID_BLOCK_BYTES * (i + 1);
        if (extOffset + EDID_BLOCK_BYTES > edid.size()) {
            break;
        }
        ParseCtaExtension(edid.subspan(extOffset, EDID_BLOCK_BYTES), caps);
    }
    // An HDMI sink states deep color in its VSDB alone (the kernel reads it there too); the EDID 1.4 depth is
    // the DisplayPort sink's statement.
    if (!caps.sinkHdmi && edid[EDID_REVISION_OFFSET] >= 4 && (edid[EDID_INPUT_OFFSET] & EDID_INPUT_DIGITAL) != 0) {
        const auto depth = static_cast<uint8_t>((edid[EDID_INPUT_OFFSET] >> 4U) & 0x07U);
        caps.sinkDeepColor30 = depth >= EDID_DEPTH_10_BPC && depth <= EDID_DEPTH_16_BPC;
    }
}

// ============================================================================
// === AUDIO SINK CAPABILITIES ===
// ============================================================================

auto AudioSinkCaps::Supports(AVCodecID codec) const noexcept -> bool {
    switch (codec) {
        case AV_CODEC_ID_AC3:
            return ac3;
        case AV_CODEC_ID_EAC3:
            return eac3;
        case AV_CODEC_ID_DTS:
            return dts || dtshd; // DTS-HD-capable sinks are valid for DTS core
        case AV_CODEC_ID_TRUEHD:
            return truehd;
        case AV_CODEC_ID_AC4:
            return ac4;
        case AV_CODEC_ID_MPEGH_3D_AUDIO:
            return mpegh;
        // AV_CODEC_ID_AAC / AV_CODEC_ID_AAC_LATM land here on purpose: `aac` is diagnostics only,
        // and both codecs stay on the PCM path.
        default:
            return false;
    }
}

auto FormatSpeakerAlloc(uint8_t alloc) noexcept -> std::string {
    // Bit order of the CEA-861 Speaker Allocation mask.
    static constexpr std::array<std::string_view, 7> kSpeakerNames{"FL/FR", "LFE",     "FC",     "RL/RR",
                                                                   "RC",    "FLC/FRC", "RLC/RRC"};
    std::string out;
    for (unsigned bit = 0; bit < kSpeakerNames.size(); ++bit) {
        if ((alloc & (1U << bit)) != 0U) {
            if (!out.empty()) {
                out += ' ';
            }
            out.append(kSpeakerNames.at(bit));
        }
    }
    return out.empty() ? std::string{"none"} : out;
}

namespace {

/// ELD fixed-header length (bytes 0-19); see kernel sound/hda/hda_eld.c.
constexpr unsigned ELD_HEADER_BYTES = 20;
constexpr unsigned CEA_SAD_BYTES = 3; ///< Each CEA-861 Short Audio Descriptor is 3 bytes.

// Audio Format Codes (AFC): CEA-861-D Table 37 / CTA-861-H Table 38. SAD byte 0 bits [6:3].
constexpr uint8_t CEA_LPCM = 0x01;     ///< Linear PCM (carries the sink's PCM channel/rate caps)
constexpr uint8_t CEA_AC3 = 0x02;      ///< Dolby Digital (AC-3)
constexpr uint8_t CEA_AAC = 0x06;      ///< AAC LC (not 0x05 MPEG-2 multichannel or 0x08 ATRAC)
constexpr uint8_t CEA_DTS = 0x07;      ///< DTS Coherent Acoustics
constexpr uint8_t CEA_EAC3 = 0x0A;     ///< Dolby Digital Plus (E-AC-3)
constexpr uint8_t CEA_DTSHD = 0x0B;    ///< DTS-HD (Master Audio / High Resolution)
constexpr uint8_t CEA_TRUEHD = 0x0C;   ///< Dolby TrueHD (Atmos is a metadata layer on top)
constexpr uint8_t CEA_EXTENDED = 0x0F; ///< Extended format escape: EAFC in byte 2 [7:3]

// EAFC codes (CTA-861 Audio Coding Extension Type). The AAC family maps to AudioSinkCaps::aac:
// 0x01/0x02 are the legacy CEA-861-E HE-AAC codes, 0x04-0x0A the MPEG-4 ones.
constexpr uint8_t CEA_EXT_HE_AAC = 0x01;        ///< HE-AAC (legacy)
constexpr uint8_t CEA_EXT_HE_AAC_V2 = 0x02;     ///< HE-AAC v2 (legacy)
constexpr uint8_t CEA_EXT_MP4_HE_AAC = 0x04;    ///< MPEG-4 HE-AAC
constexpr uint8_t CEA_EXT_MP4_HE_AAC_V2 = 0x05; ///< MPEG-4 HE-AAC v2
constexpr uint8_t CEA_EXT_MP4_AAC_LC = 0x06;    ///< MPEG-4 AAC LC
constexpr uint8_t CEA_EXT_MP4_HE_AAC_MS = 0x08; ///< MPEG-4 HE-AAC + MPEG Surround
constexpr uint8_t CEA_EXT_MP4_AAC_LC_MS = 0x0A; ///< MPEG-4 AAC LC + MPEG Surround
constexpr uint8_t CEA_EXT_MPEGH_3D = 0x0B;      ///< MPEG-H 3D Audio
constexpr uint8_t CEA_EXT_AC4 = 0x0C;           ///< Dolby AC-4

/// CEA-861 LPCM SAD byte 1: sample-rate support bitmap (bit -> Hz), ascending.
constexpr std::array<std::pair<uint8_t, int>, 7> CEA_LPCM_RATE_BITS{{
    {0x01, 32000},
    {0x02, 44100},
    {0x04, 48000},
    {0x08, 88200},
    {0x10, 96000},
    {0x20, 176400},
    {0x40, 192000},
}};
constexpr uint8_t CEA_LPCM_SIZE_MASK = 0x07; ///< CEA-861 LPCM SAD byte 2: bit0 16, bit1 20, bit2 24 bits
constexpr uint8_t CEA_LPCM_SIZE_WIDE = 0x06; ///< The 20- and 24-bit sizes

} // namespace

auto ParseEldSinkCaps(std::span<const uint8_t> eld) noexcept -> std::optional<AudioSinkCaps> {
    if (eld.size() < ELD_HEADER_BYTES) {
        return std::nullopt;
    }
    // An all-zero blob is a transient/disconnected ELD, not a PCM-only sink (a valid ELD has a
    // non-zero version/length header). Rejected so ProbeSinkCaps() keeps scanning other indices and
    // Multichannel mode isn't pinned to stereo by a bogus pcmMaxChannels=2.
    if (std::ranges::all_of(eld, [](uint8_t byte) noexcept -> bool { return byte == 0; })) {
        return std::nullopt;
    }

    AudioSinkCaps caps{};
    caps.hasEld = true;

    // Every eld[] index below is in bounds: the ELD_HEADER_BYTES gate covers bytes 4/5/7, the
    // sadOffset + sadCount*CEA_SAD_BYTES gate each SAD's 3 bytes.

    // ELD layout (kernel sound/hda/hda_eld.c):
    //   Byte 4 [4:0] = MNL (Monitor Name Length)
    //   Byte 5 [7:4] = SAD count
    //   Byte 7 [6:0] = CEA-861 Speaker Allocation
    //   Bytes 20 .. 20+MNL-1 = monitor name string
    //   Bytes 20+MNL .. = Short Audio Descriptors (3 bytes each)
    caps.speakerAlloc = static_cast<uint8_t>(eld[7] & 0x7FU);

    const unsigned mnl = eld[4] & 0x1FU;
    const unsigned sadCount = (eld[5] >> 4) & 0x0FU;
    const unsigned sadOffset = ELD_HEADER_BYTES + mnl;

    if (sadCount == 0) {
        return caps; // PCM-only sink: valid ELD, no compressed formats; baseline defaults stand.
    }
    if (sadOffset + (sadCount * CEA_SAD_BYTES) > eld.size()) {
        return std::nullopt; // truncated ELD; let the caller fall back to defaults
    }

    for (unsigned i = 0; i < sadCount; ++i) {
        const size_t sadAt = sadOffset + (i * CEA_SAD_BYTES);
        const uint8_t sadByte0 = eld[sadAt];     // [6:3] = format code (AFC), [2:0] = max channels - 1
        const uint8_t sadByte1 = eld[sadAt + 1]; // LPCM: sample-rate support bitmap
        const uint8_t formatCode = (sadByte0 >> 3) & 0x0FU;
        const unsigned channels = (sadByte0 & 0x07U) + 1U;

        switch (formatCode) {
            case CEA_LPCM: {
                // Stays within 2..8 without a clamp: the field starts at 2, and channels is at most 8.
                caps.pcmMaxChannels = static_cast<uint8_t>(std::max<unsigned>(caps.pcmMaxChannels, channels));
                for (const auto &[bit, hz] : CEA_LPCM_RATE_BITS) {
                    if ((sadByte1 & bit) != 0) {
                        caps.pcmRates.push_back(hz);
                    }
                }
                const auto sizes = static_cast<uint8_t>(eld[sadAt + 2] & CEA_LPCM_SIZE_MASK);
                caps.pcmSampleSizes |= sizes;
                if ((sizes & CEA_LPCM_SIZE_WIDE) != 0) {
                    caps.pcmWideChannels = static_cast<uint8_t>(std::max<unsigned>(caps.pcmWideChannels, channels));
                }
                break;
            }
            case CEA_AC3:
                caps.ac3 = true;
                break;
            case CEA_AAC:
                // Diagnostics only: never enables passthrough (AAC stays on the PCM path).
                caps.aac = true;
                break;
            case CEA_DTS:
                caps.dts = true;
                break;
            case CEA_EAC3:
                caps.eac3 = true;
                break;
            case CEA_DTSHD:
                caps.dtshd = true;
                break;
            case CEA_TRUEHD:
                caps.truehd = true;
                break;
            case CEA_EXTENDED: {
                const uint8_t extCode = (eld[sadAt + 2] >> 3) & 0x1FU; // SAD byte 2 [7:3] = EAFC
                switch (extCode) {
                    case CEA_EXT_HE_AAC:
                    case CEA_EXT_HE_AAC_V2:
                    case CEA_EXT_MP4_HE_AAC:
                    case CEA_EXT_MP4_HE_AAC_V2:
                    case CEA_EXT_MP4_AAC_LC:
                    case CEA_EXT_MP4_HE_AAC_MS:
                    case CEA_EXT_MP4_AAC_LC_MS:
                        caps.aac = true;
                        break;
                    case CEA_EXT_MPEGH_3D:
                        caps.mpegh = true;
                        break;
                    case CEA_EXT_AC4:
                        caps.ac4 = true;
                        break;
                    default:
                        break;
                }
                break;
            }
            default:
                break;
        }
    }

    // A sink may list several LPCM SADs (typically one per channel count) with repeated rates: keep
    // pcmRates sorted and duplicate-free so it logs cleanly and tests deterministically.
    std::ranges::sort(caps.pcmRates);
    const auto dup = std::ranges::unique(caps.pcmRates);
    caps.pcmRates.erase(dup.begin(), dup.end());

    return caps;
}
