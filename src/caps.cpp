// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file caps.cpp
 * @brief Hardware capability derivation (GPU, display, audio sink); stateless.
 *
 * One section per capability domain in caps.h order, each with its helpers next to the entry point that uses them.
 */

#include "caps.h"
#include "common.h"
#include "config.h"

// C++ Standard Library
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

// POSIX
#include <fcntl.h>
#include <unistd.h>

// FFmpeg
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

/// RAII guard for the probe's VADisplay and render fd.
class cProbeVaDisplay {
  public:
    /// Takes over @p vaDisplay and its render node @p renderFd.
    cProbeVaDisplay(VADisplay vaDisplay, int renderFd) noexcept : display{vaDisplay}, fd{renderFd} {}
    /// vaTerminate() before close(), as the display still uses the fd.
    ~cProbeVaDisplay() noexcept {
        if (display) {
            vaTerminate(display);
        }
        if (fd >= 0) {
            close(fd);
        }
    }
    ///@{
    cProbeVaDisplay(const cProbeVaDisplay &) = delete; ///< Sole owner of the display and its fd: no copies, no moves
    cProbeVaDisplay(cProbeVaDisplay &&) = delete;
    auto operator=(const cProbeVaDisplay &) -> cProbeVaDisplay & = delete;
    auto operator=(cProbeVaDisplay &&) -> cProbeVaDisplay & = delete;
    ///@}

  private:
    VADisplay display; ///< The probe's own display
    int fd;            ///< Render node
};

/// True if the driver allocates a surface with exactly @p fourcc, which scale_vaapi and the DRM plane need: an RT
/// format is a class, for which it may pick YV12 or I010 instead of NV12 or P010.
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

/// True if @p profile offers VLD (bitstream decode) with @p rtFormat, VA_RT_FORMAT_YUV420 (8-bit) or
/// VA_RT_FORMAT_YUV420_10 (10-bit).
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

    // Driver bug guard: more entrypoints than the maximum would walk past the buffer.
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

    const std::string renderPath{renderNode};
    const int renderFd = open(renderPath.c_str(), O_RDWR | O_CLOEXEC);
    if (renderFd < 0) [[unlikely]] {
        esyslog("vaapivideo/caps: failed to open '%s': %s", renderPath.c_str(), std::strerror(errno));
        return std::nullopt;
    }

    // Owns the fd until vaInitialize() has succeeded.
    struct FdGuard {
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
            const int released = fd;
            fd = -1;
            return released;
        }

        int fd;
    };
    FdGuard fdGuard{renderFd};

    // -Wanalyzer-fd-leak is a false positive on the libva calls, as FdGuard closes the fd.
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

    // From here cProbeVaDisplay owns the fd.
    const cProbeVaDisplay vaProbe{vaDisplay, fdGuard.Release()};

    if (const char *vendorString = vaQueryVendorString(vaDisplay); vendorString != nullptr) {
        caps.vendorName = vendorString;
        caps.mapsSurfaces = caps.vendorName.find("iHD") != std::string::npos;
    }
    isyslog("vaapivideo/caps: VA-API driver '%s'", caps.vendorName.empty() ? "(unknown)" : caps.vendorName.c_str());

    // 8-bit and 10-bit separately per codec: a driver may list Main10 without Main, so neither implies the other.
    const int maxProfiles = vaMaxNumProfiles(vaDisplay);
    if (maxProfiles <= 0) [[unlikely]] {
        esyslog("vaapivideo/caps: vaMaxNumProfiles returned %d", maxProfiles);
        return std::nullopt;
    }
    std::vector<VAProfile> profiles(static_cast<size_t>(maxProfiles));
    int profileCount = 0;
    if (vaQueryConfigProfiles(vaDisplay, profiles.data(), &profileCount) == VA_STATUS_SUCCESS) {
        // Driver bug guard as in HasVldDecode().
        const size_t validProfiles =
            (profileCount > 0) ? std::min(static_cast<size_t>(profileCount), profiles.size()) : size_t{0};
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
                    // High10 decoders can usually decode 8-bit streams too.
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
                    // The 10/12-bit 4:2:0 profile.
                    if (!caps.hwVp9Profile2 && HasVldDecode(vaDisplay, profile, VA_RT_FORMAT_YUV420_10)) {
                        caps.hwVp9Profile2 = true;
                    }
                    break;
                    // No HEVC range extensions, SCC or 12-bit: the pipeline is 4:2:0 only, and the scanout path takes
                    // no P012.
                case VAProfileVVCMain10:
                    // H.266 Main 10 also decodes 8-bit streams. Without vvc_vaapi in the lavc build the flags are
                    // harmless: avcodec_get_hw_config() offers no HW config and the decoder falls back to SW.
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

    // vaQueryVideoProcFilters() needs a live context (config + surface + context).
    VAConfigID vaConfig = VA_INVALID_ID;
    if (const VAStatus status = vaCreateConfig(vaDisplay, VAProfileNone, VAEntrypointVideoProc, nullptr, 0, &vaConfig);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        esyslog("vaapivideo/caps: vaCreateConfig(VAEntrypointVideoProc) failed: %s", vaErrorStr(status));
        return std::nullopt;
    }

    // 64x64: a zero size can crash the driver, and some VPP entrypoints reject sizes below a macroblock. NV12 has no
    // fallback: scale_vaapi outputs it on the SDR path and the DRM video plane takes it.
    if (!CanCreateSurfaceFourcc(vaDisplay, VA_RT_FORMAT_YUV420, VA_FOURCC_NV12)) [[unlikely]] {
        vaDestroyConfig(vaDisplay, vaConfig);
        esyslog("vaapivideo/caps: failed to allocate an NV12 surface");
        return std::nullopt;
    }
    VASurfaceID surface = VA_INVALID_SURFACE;
    if (const VAStatus status = vaCreateSurfaces(vaDisplay, VA_RT_FORMAT_YUV420, 64, 64, &surface, 1, nullptr, 0);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        vaDestroyConfig(vaDisplay, vaConfig);
        esyslog("vaapivideo/caps: vaCreateSurfaces failed: %s", vaErrorStr(status));
        return std::nullopt;
    }

    // Optional: without P010 there is no HDR passthrough, and scale_vaapi converts 10-bit streams to NV12.
    caps.vppP010 = CanCreateSurfaceFourcc(vaDisplay, VA_RT_FORMAT_YUV420_10, VA_FOURCC_P010);

    VAContextID vaContext = VA_INVALID_ID;
    if (const VAStatus status = vaCreateContext(vaDisplay, vaConfig, 64, 64, 0, &surface, 1, &vaContext);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        vaDestroySurfaces(vaDisplay, &surface, 1);
        vaDestroyConfig(vaDisplay, vaConfig);
        esyslog("vaapivideo/caps: vaCreateContext failed: %s", vaErrorStr(status));
        return std::nullopt;
    }

    std::array<VAProcFilterType, VAProcFilterCount> filters{};
    auto filterCount = static_cast<unsigned int>(filters.size());
    if (vaQueryVideoProcFilters(vaDisplay, vaContext, filters.data(), &filterCount) != VA_STATUS_SUCCESS) {
        filterCount = 0;
    }

    // Driver bug guard as in HasVldDecode().
    const std::span<const VAProcFilterType> validFilters{filters.data(),
                                                         std::min(static_cast<size_t>(filterCount), filters.size())};
    // A reduced FFmpeg build may lack the filter, and a graph naming it fails to build.
    for (const auto filter : validFilters) {
        if (filter == VAProcFilterNoiseReduction) {
            caps.vppDenoise = avfilter_get_by_name("denoise_vaapi") != nullptr;
        } else if (filter == VAProcFilterSharpening) {
            caps.vppSharpness = avfilter_get_by_name("sharpness_vaapi") != nullptr;
        }
    }

    // The best mode feeds deinterlace_vaapi on the HW-decode path; SW decode deinterlaces in software.
    std::array<VAProcFilterCapDeinterlacing, VAProcDeinterlacingCount> deintCaps{};
    auto deintCapCount = static_cast<unsigned int>(deintCaps.size());
    if (vaQueryVideoProcFilterCaps(vaDisplay, vaContext, VAProcFilterDeinterlacing, deintCaps.data(), &deintCapCount) ==
        VA_STATUS_SUCCESS) {
        // In quality order; the names come from VppDeintModeArg(), as for ClampDeintMode() and the log.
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

        // Driver bug guard as in HasVldDecode().
        const std::span<const VAProcFilterCapDeinterlacing> validDeintCaps{
            deintCaps.data(), std::min(static_cast<size_t>(deintCapCount), deintCaps.size())};
        // Every mode goes into the mask, as ClampDeintMode() must know which lower ones exist; the first hit is the
        // best.
        for (const auto &[type, mode] : kDeintModes) {
            if (std::ranges::any_of(validDeintCaps, [type](const auto &c) -> bool { return c.type == type; })) {
                caps.deintModeMask |= 1U << static_cast<unsigned>(mode);
                if (caps.deintMode.empty()) {
                    caps.deintMode = VppDeintModeArg(mode);
                }
            }
        }
    }

    vaDestroyContext(vaDisplay, vaContext);
    vaDestroySurfaces(vaDisplay, &surface, 1);
    vaDestroyConfig(vaDisplay, vaConfig);

    // All advertised modes, best first: they explain what ClampDeintMode() picks on limited drivers.
    std::string deintModes;
    for (int rank = 0; rank < CONFIG_VPP_DEINT_MODE_COUNT; ++rank) {
        if ((caps.deintModeMask & (1U << static_cast<unsigned>(rank))) != 0) {
            if (!deintModes.empty()) {
                deintModes += ',';
            }
            deintModes += VppDeintModeArg(static_cast<VppDeintMode>(rank));
        }
    }
    isyslog("vaapivideo/caps: VPP -- denoise=%s sharpen=%s deinterlace=%s p010=%s", YesNo(caps.vppDenoise),
            YesNo(caps.vppSharpness), deintModes.empty() ? "none" : deintModes.c_str(), YesNo(caps.vppP010));
    return caps;
}

// ============================================================================
// === DISPLAY CAPABILITIES ===
// ============================================================================

auto DisplayCaps::CanDriveDeepPlane() const noexcept -> bool {
    return (planeSupportsP010 && planeEncodingBt709) || planeSupportsRgb10;
}

auto DisplayCaps::CanDriveHdrPlane() const noexcept -> bool {
    // Without any one of these an HDR commit silently falls back or fails with EINVAL.
    return hasHdrOutputMetadata && hasColorspaceEnum && colorspaceBt2020Ycc && hasMaxBpc && maxBpcSupported >= 10 &&
           planeSupportsP010 && planeEncodingBt709 && planeEncodingBt2020;
}

auto DisplayCaps::HasHdrKind(StreamHdrKind kind) const noexcept -> bool {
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

// CTA-861-G sec.7.5.13 HDR Static Metadata Data Block (extended tag 0x06), payload[1] = supported EOTFs, and sec.7.5.6
// Colorimetry Data Block (extended tag 0x05), payload[1] = colorimetry flags.
constexpr uint8_t EDID_EOTF_PQ = 1U << 2;                ///< EOTF bitmap: SMPTE ST 2084 (PQ)
constexpr uint8_t EDID_EOTF_HLG = 1U << 3;               ///< EOTF bitmap: HLG
constexpr uint8_t EDID_COLORIMETRY_BT2020_RGB = 1U << 7; ///< Colorimetry flags: BT.2020 RGB
constexpr uint8_t EDID_COLORIMETRY_BT2020_YCC = 1U << 6; ///< Colorimetry flags: BT.2020 YCC
constexpr size_t EDID_BLOCK_BYTES = 128;                 ///< Size of every EDID block
constexpr size_t EDID_CHECKSUM_OFFSET = 127;             ///< Block checksum, behind the last data block
constexpr size_t EDID_EXTENSION_COUNT_OFFSET = 126;      ///< Base block: number of extension blocks

// EDID 1.4 sec.3.6.1 Video Input Definition, defined from revision 4 on: bit 7 = digital, then bits 6..4 = color bit
// depth, 1 = 6 bpc, 2 = 8 ... 6 = 16; 0 undefined, 7 reserved.
constexpr size_t EDID_REVISION_OFFSET = 19;  ///< Base block: EDID revision (4 for EDID 1.4)
constexpr size_t EDID_INPUT_OFFSET = 20;     ///< Base block: video input definition
constexpr uint8_t EDID_INPUT_DIGITAL = 0x80; ///< Digital input
constexpr uint8_t EDID_DEPTH_16_BPC = 6;     ///< Highest defined color bit depth code (16 bpc)

// HDMI 1.4b sec.8.3.2 HDMI VSDB (tag 3, OUI 00-0C-03): payload[5] bit 4 = DC_30bit, bit 5 = DC_36bit, payload[6] =
// Max_TMDS_Clock in 5 MHz. HDMI 2.1 sec.10.3.2 HF-VSDB (tag 3, OUI C4-5D-D8) and HF-SCDB (extended tag 0x79, padded to
// the same offsets): payload[4] = Max_TMDS_Character_Rate in 5 MHz, 0 = no rate above 340 MHz; payload[6] bit 0 =
// DC_30bit_420, bit 1 = DC_36bit_420.
constexpr std::array<uint8_t, 3> CEA_OUI_HDMI{0x03, 0x0C, 0x00};       ///< HDMI Licensing OUI, block byte order
constexpr std::array<uint8_t, 3> CEA_OUI_HDMI_FORUM{0xD8, 0x5D, 0xC4}; ///< HDMI Forum OUI, block byte order
constexpr uint8_t CEA_EXT_TAG_HF_SCDB = 0x79;                          ///< HDMI Forum Sink Capability Data Block
constexpr uint8_t CEA_HDMI_DC_30BIT = 1U << 4;                         ///< HDMI VSDB: 10 bpc deep color
constexpr uint8_t CEA_HDMI_DC_36BIT = 1U << 5;                         ///< HDMI VSDB: 12 bpc deep color
constexpr uint8_t CEA_HF_DC_30BIT_420 = 1U << 0;                       ///< HF-VSDB, HF-SCDB: 10 bpc in YCbCr 4:2:0
constexpr uint8_t CEA_HF_DC_36BIT_420 = 1U << 1;                       ///< HF-VSDB, HF-SCDB: 12 bpc in YCbCr 4:2:0
constexpr uint32_t CEA_TMDS_STEP_KHZ = 5000;                           ///< Unit of every Max_TMDS field

/// Adds the sink bits of one 128-byte CTA-861 extension block (tag 0x02) to @p caps, so that several blocks accumulate;
/// a malformed one is ignored. The data blocks span [4, DTD offset), or up to the checksum for offset 0 = "no DTDs"
/// (CTA-861-G sec.7.3).
auto ParseCtaExtension(std::span<const uint8_t> extension, DisplayCaps &caps) noexcept -> void {
    const auto raiseTmds = [&caps](uint8_t field) noexcept -> void {
        caps.sinkMaxTmdsKhz = std::max(caps.sinkMaxTmdsKhz, field * CEA_TMDS_STEP_KHZ);
    };
    // HF-VSDB and HF-SCDB share their fields.
    const auto addForum = [&caps, &raiseTmds](std::span<const uint8_t> payload) noexcept -> void {
        if (payload.size() >= 5) {
            raiseTmds(payload[4]);
        }
        if (payload.size() >= 7) {
            const uint8_t deepBit = caps.deepBpc > 10 ? CEA_HF_DC_36BIT_420 : CEA_HF_DC_30BIT_420;
            caps.sinkDeepYuv420 = caps.sinkDeepYuv420 || (payload[6] & deepBit) != 0;
        }
    };
    if (extension.size() < 4 || extension[0] != 0x02) {
        return;
    }
    const size_t dtdOffset = extension[2];
    const size_t dataBlockEnd = (dtdOffset == 0) ? EDID_CHECKSUM_OFFSET : dtdOffset;
    if (dataBlockEnd < 4 || dataBlockEnd > extension.size()) {
        return;
    }
    size_t offset = 4;
    while (offset < dataBlockEnd) {
        const uint8_t header = extension[offset];
        const uint8_t blockTag = header >> 5;
        const uint8_t payloadLength = header & 0x1F;
        if (offset + 1 + payloadLength > dataBlockEnd) {
            break;
        }
        const std::span<const uint8_t> payload = extension.subspan(offset + 1, payloadLength);
        // Extended tag block (CTA-861-G sec.7.5): payload[0] is the extended tag.
        if (blockTag == 7 && !payload.empty()) {
            const uint8_t extensionTag = payload[0];
            if (extensionTag == 0x06 && payload.size() >= 3) {
                // HDR Static Metadata Data Block.
                caps.sinkHdr10Pq = caps.sinkHdr10Pq || (payload[1] & EDID_EOTF_PQ) != 0;
                caps.sinkHlg = caps.sinkHlg || (payload[1] & EDID_EOTF_HLG) != 0;
            } else if (extensionTag == 0x05 && payload.size() >= 2) {
                // Colorimetry Data Block.
                caps.sinkBt2020Rgb = caps.sinkBt2020Rgb || (payload[1] & EDID_COLORIMETRY_BT2020_RGB) != 0;
                caps.sinkBt2020Ycc = caps.sinkBt2020Ycc || (payload[1] & EDID_COLORIMETRY_BT2020_YCC) != 0;
            } else if (extensionTag == 0x0E && payload.size() >= 2) {
                // YCbCr 4:2:0 Video Data Block: modes without RGB.
                caps.sinkYuv420Only = true;
            } else if (extensionTag == CEA_EXT_TAG_HF_SCDB) {
                addForum(payload);
            }
        } else if (blockTag == 3 && payload.size() >= 3) {
            const auto oui = payload.first<3>();
            if (std::ranges::equal(oui, CEA_OUI_HDMI)) {
                caps.sinkHdmi = true;
                if (payload.size() >= 6) {
                    const uint8_t deepBit = caps.deepBpc > 10 ? CEA_HDMI_DC_36BIT : CEA_HDMI_DC_30BIT;
                    caps.sinkDeepRgb = caps.sinkDeepRgb || (payload[5] & deepBit) != 0;
                }
                if (payload.size() >= 7) {
                    raiseTmds(payload[6]);
                }
            } else if (std::ranges::equal(oui, CEA_OUI_HDMI_FORUM)) {
                addForum(payload);
            }
        }
        offset += 1 + payloadLength;
    }
}

} // namespace

auto ParseEdidSinkCaps(std::span<const uint8_t> edid, DisplayCaps &caps) noexcept -> void {
    if (edid.size() < EDID_BLOCK_BYTES) {
        return;
    }
    const size_t extensionCount = edid[EDID_EXTENSION_COUNT_OFFSET];
    for (size_t i = 0; i < extensionCount; ++i) {
        const size_t extensionOffset = EDID_BLOCK_BYTES * (i + 1);
        if (extensionOffset + EDID_BLOCK_BYTES > edid.size()) {
            break;
        }
        ParseCtaExtension(edid.subspan(extensionOffset, EDID_BLOCK_BYTES), caps);
    }
    // An HDMI sink states deep color in its VSDB alone, where the kernel reads it too; the EDID 1.4 depth is for
    // DisplayPort.
    if (!caps.sinkHdmi && edid[EDID_REVISION_OFFSET] >= 4 && (edid[EDID_INPUT_OFFSET] & EDID_INPUT_DIGITAL) != 0) {
        const auto depth = static_cast<uint8_t>((edid[EDID_INPUT_OFFSET] >> 4U) & 0x07U);
        caps.sinkDeepRgb = depth <= EDID_DEPTH_16_BPC && 4 + (2 * depth) >= caps.deepBpc;
    }
}

auto DisplayCaps::SelectDeepLink(uint32_t modeClockKhz) const noexcept -> DeepLink {
    if (!CanDriveDeepPlane() || !hasMaxBpc || maxBpcSupported < deepBpc) {
        return DeepLink::None;
    }
    // The TMDS clock grows with the depth; 64-bit, as a bogus EDID clock times the depth may overflow.
    const uint64_t deepClockKhz = (static_cast<uint64_t>(modeClockKhz) * deepBpc) / 8U;
    if (sinkDeepRgb && (sinkMaxTmdsKhz == 0 || deepClockKhz <= sinkMaxTmdsKhz)) {
        return DeepLink::Rgb;
    }
    // Without the property the kernel picks 4:2:0 itself, but only where the sink takes not even 8-bit RGB: beyond its
    // limit, or in a mode listed as 4:2:0 only, which HDMI 2.0 allows for 4K 50/60 Hz alone (59.94 Hz: 593.4 MHz).
    const bool refusesRgb = modeClockKhz > sinkMaxTmdsKhz || (sinkYuv420Only && modeClockKhz > 593'000);
    const bool canSendYuv420 = hasYuv420Format || refusesRgb;
    if (canSendYuv420 && sinkDeepYuv420 && deepClockKhz / 2U <= sinkMaxTmdsKhz) {
        return DeepLink::Yuv420;
    }
    return DeepLink::None;
}

// ============================================================================
// === AUDIO SINK CAPABILITIES ===
// ============================================================================

auto AudioSinkCaps::CanDecode(AVCodecID codec) const noexcept -> bool {
    switch (codec) {
        case AV_CODEC_ID_AC3:
            return ac3;
        case AV_CODEC_ID_EAC3:
            return eac3;
        case AV_CODEC_ID_DTS:
            return dts || dtshd; // a DTS-HD sink takes the core too
        case AV_CODEC_ID_TRUEHD:
            return truehd;
        case AV_CODEC_ID_AC4:
            return ac4;
        case AV_CODEC_ID_MPEGH_3D_AUDIO:
            return mpegh;
        // AV_CODEC_ID_AAC and AV_CODEC_ID_AAC_LATM land here on purpose: both stay on the PCM path.
        default:
            return false;
    }
}

auto FormatSpeakers(uint8_t allocation) noexcept -> std::string {
    // Bit order of the CEA-861 Speaker Allocation mask.
    static constexpr std::array<std::string_view, 7> kSpeakerNames{"FL/FR", "LFE",     "FC",     "RL/RR",
                                                                   "RC",    "FLC/FRC", "RLC/RRC"};
    std::string out;
    for (unsigned bit = 0; bit < kSpeakerNames.size(); ++bit) {
        if ((allocation & (1U << bit)) != 0U) {
            if (!out.empty()) {
                out += ',';
            }
            out.append(kSpeakerNames.at(bit));
        }
    }
    return out.empty() ? std::string{"unspecified"} : out;
}

namespace {

/// ELD bytes ahead of the monitor name.
constexpr unsigned ELD_HEADER_BYTES = 20;
constexpr unsigned CEA_SAD_BYTES = 3; ///< Size of a CEA-861 Short Audio Descriptor

// Audio Format Codes (AFC): CEA-861-D Table 37 / CTA-861-H Table 38. SAD byte 0 bits [6:3].
constexpr uint8_t CEA_LPCM = 0x01;     ///< Linear PCM
constexpr uint8_t CEA_AC3 = 0x02;      ///< Dolby Digital (AC-3)
constexpr uint8_t CEA_AAC = 0x06;      ///< AAC LC (not 0x05 MPEG-2 multichannel or 0x08 ATRAC)
constexpr uint8_t CEA_DTS = 0x07;      ///< DTS Coherent Acoustics
constexpr uint8_t CEA_EAC3 = 0x0A;     ///< Dolby Digital Plus (E-AC-3)
constexpr uint8_t CEA_DTSHD = 0x0B;    ///< DTS-HD (Master Audio / High Resolution)
constexpr uint8_t CEA_TRUEHD = 0x0C;   ///< Dolby TrueHD, Atmos included
constexpr uint8_t CEA_EXTENDED = 0x0F; ///< Extended format escape: EAFC in byte 2 [7:3]

// EAFC codes (CTA-861 Audio Coding Extension Type).
constexpr uint8_t CEA_EXT_HE_AAC = 0x01;        ///< HE-AAC (legacy)
constexpr uint8_t CEA_EXT_HE_AAC_V2 = 0x02;     ///< HE-AAC v2 (legacy)
constexpr uint8_t CEA_EXT_MP4_HE_AAC = 0x04;    ///< MPEG-4 HE-AAC
constexpr uint8_t CEA_EXT_MP4_HE_AAC_V2 = 0x05; ///< MPEG-4 HE-AAC v2
constexpr uint8_t CEA_EXT_MP4_AAC_LC = 0x06;    ///< MPEG-4 AAC LC
constexpr uint8_t CEA_EXT_MP4_HE_AAC_MS = 0x08; ///< MPEG-4 HE-AAC + MPEG Surround
constexpr uint8_t CEA_EXT_MP4_AAC_LC_MS = 0x0A; ///< MPEG-4 AAC LC + MPEG Surround
constexpr uint8_t CEA_EXT_MPEGH_3D = 0x0B;      ///< MPEG-H 3D Audio
constexpr uint8_t CEA_EXT_AC4 = 0x0C;           ///< Dolby AC-4

/// CEA-861 LPCM SAD byte 1: sample rates in Hz by bit, ascending.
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
    // All zero means disconnected, not PCM only (a valid ELD has a version). Rejected, so that ProbeSinkCaps() scans on
    // and a bogus pcmMaxChannels does not pin Multichannel mode to stereo.
    if (std::ranges::all_of(eld, [](uint8_t byte) noexcept -> bool { return byte == 0; })) {
        return std::nullopt;
    }

    AudioSinkCaps caps{};
    caps.hasEld = true;

    // ELD layout (kernel include/drm/drm_eld.h):
    //   Byte 4 [4:0] = MNL (Monitor Name Length)
    //   Byte 5 [7:4] = SAD count
    //   Byte 7 [6:0] = CEA-861 Speaker Allocation
    //   Bytes 20 .. 20+MNL-1 = monitor name string
    //   Bytes 20+MNL .. = Short Audio Descriptors (3 bytes each)
    caps.speakerAllocation = static_cast<uint8_t>(eld[7] & 0x7FU);

    const unsigned monitorNameLength = eld[4] & 0x1FU;
    const unsigned sadCount = (eld[5] >> 4) & 0x0FU;
    const unsigned sadOffset = ELD_HEADER_BYTES + monitorNameLength;

    if (sadCount == 0) {
        return caps; // PCM-only sink: the defaults stand
    }
    if (sadOffset + (sadCount * CEA_SAD_BYTES) > eld.size()) {
        return std::nullopt; // truncated
    }

    for (unsigned i = 0; i < sadCount; ++i) {
        const size_t sadAt = sadOffset + (i * CEA_SAD_BYTES);
        const uint8_t sadByte0 = eld[sadAt];     // [6:3] = format code (AFC), [2:0] = channels - 1
        const uint8_t sadByte1 = eld[sadAt + 1]; // LPCM: sample rates
        const uint8_t formatCode = (sadByte0 >> 3) & 0x0FU;
        const unsigned channels = (sadByte0 & 0x07U) + 1U;

        switch (formatCode) {
            case CEA_LPCM: {
                // Within 2..8 without a clamp: the field starts at 2, and channels is at most 8.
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
                const uint8_t extensionCode = (eld[sadAt + 2] >> 3) & 0x1FU; // EAFC
                switch (extensionCode) {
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

    // Several LPCM SADs (typically one per channel count) repeat their rates.
    std::ranges::sort(caps.pcmRates);
    const auto duplicates = std::ranges::unique(caps.pcmRates);
    caps.pcmRates.erase(duplicates.begin(), duplicates.end());

    return caps;
}
