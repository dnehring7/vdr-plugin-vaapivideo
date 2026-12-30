// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file vaapivideo-probe.cpp
 * @brief Standalone VAAPI capability prober for vdr-plugin-vaapivideo.
 *
 * Mirrors the plugin's probe matrix (src/caps.cpp ProbeGpuCaps, src/stream.h STREAM_VIDEO_BACKEND_TABLE), so an
 * operator can predict which codec/profile/bit-depth combinations hardware-decode on a given GPU.
 *
 * - VAAPI: decode profiles with the surface format each needs, VPP filters, deinterlacers, HDR tone mapping, and one
 *   VPP job each way between P010 and NV12, as an allocation alone does not prove the conversion. The picture in
 *   picture is drawn and read back, as a driver can get it wrong without an error.
 * - DRM: driver, caps, planes and connectors. The EDID of each sink tells its HDR formats (Dolby Vision for information
 *   only, as VAAPI cannot decode it), VRR ranges, pixel formats, deep color and TMDS limits, from which the link format
 *   and depth of every mode follow. Root also gets the DisplayPort receiver's registers (DPCD) and, from debugfs, the
 *   depth the link runs at now.
 *
 * Usage: `./vaapivideo-probe [-c connector] [DRM node]`. Default: the card with that connector, else the one the plugin
 * picks. A render node: VAAPI only.
 *
 * Build: `make probe` (`make lint` covers it too), or standalone:
 * `g++ -std=c++20 vaapivideo-probe.cpp -o vaapivideo-probe $(pkg-config --cflags --libs libdrm libva-drm)`
 */

// C++ Standard Library
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

// POSIX
#include <fcntl.h>
#include <getopt.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <unistd.h>

// DRM/KMS
#include <libdrm/drm.h>
#include <libdrm/drm_fourcc.h>
#include <libdrm/drm_mode.h>
#include <libdrm/i915_drm.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

// VAAPI
#include <va/va.h>
#include <va/va_drm.h>
#include <va/va_vpp.h>

namespace {

// ============================================================================
// === RAII DELETERS ===
// ============================================================================

/// Deleter for drmModePropertyBlobRes (drmModeFreePropertyBlob)
struct FreeDrmBlob {
    /// Frees the blob and its data.
    auto operator()(drmModePropertyBlobRes *blob) const noexcept -> void { drmModeFreePropertyBlob(blob); }
};

/// Deleter for drmDevice (drmFreeDevice). The probe stays free of src/common.h, which pulls in FFmpeg and VDR.
struct FreeDrmDevice {
    /// drmFreeDevice() takes the pointer's address.
    auto operator()(drmDevice *device) const noexcept -> void { drmFreeDevice(&device); }
};

// ============================================================================
// === REPORT ROWS ===
// ============================================================================

/// "yes" or "no", colored only on a terminal without NO_COLOR.
[[nodiscard]] auto YesNo(bool supported) -> const char * {
    static const bool color = []() -> bool {
        const char *optOut = std::getenv("NO_COLOR");
        return isatty(STDOUT_FILENO) != 0 && (optOut == nullptr || *optOut == '\0');
    }();
    if (color) {
        return supported ? "\033[32myes\033[0m" : "\033[31mno\033[0m";
    }
    return supported ? "yes" : "no";
}

/// One report row: @p label, then yes or no.
auto PrintCapability(const char *label, bool supported) -> void {
    std::printf("  %-44s %s\n", label, YesNo(supported));
}

// ============================================================================
// === VAAPI DECODE PROFILES ===
// ============================================================================

/// One row of the decode matrix.
struct DecodeProbe {
    VAProfile profile;     ///< Profile asked for a VLD entrypoint
    unsigned int rtFormat; ///< VA_RT_FORMAT_* surface class the row needs
    const char *name;      ///< Report label
};

/// Every (profile, surface class) worth reporting: the 8-bit and 10-bit rows are the plugin's decode paths (GpuCaps in
/// src/caps.h). Non-4:2:0 profiles are left out, as the pipeline is 4:2:0 only. Rows of one profile stay adjacent, as
/// ProbeDecodeProfiles() reads its attributes once; the format column tells them apart.
constexpr auto PROBE_DECODE_PROFILES = std::to_array<DecodeProbe>({
    // MPEG-2
    {.profile = VAProfileMPEG2Simple, .rtFormat = VA_RT_FORMAT_YUV420, .name = "MPEG-2 Simple"},
    {.profile = VAProfileMPEG2Main, .rtFormat = VA_RT_FORMAT_YUV420, .name = "MPEG-2 Main"},
    // H.264
    {.profile = VAProfileH264ConstrainedBaseline,
     .rtFormat = VA_RT_FORMAT_YUV420,
     .name = "H.264 Constrained Baseline"},
    {.profile = VAProfileH264Main, .rtFormat = VA_RT_FORMAT_YUV420, .name = "H.264 Main"},
    {.profile = VAProfileH264High, .rtFormat = VA_RT_FORMAT_YUV420, .name = "H.264 High"},
    {.profile = VAProfileH264High10, .rtFormat = VA_RT_FORMAT_YUV420_10, .name = "H.264 High 10"},
    // HEVC (Main 12 for information only, as the pipeline has no 12-bit format)
    {.profile = VAProfileHEVCMain, .rtFormat = VA_RT_FORMAT_YUV420, .name = "HEVC Main"},
    {.profile = VAProfileHEVCMain10, .rtFormat = VA_RT_FORMAT_YUV420_10, .name = "HEVC Main 10"},
    {.profile = VAProfileHEVCMain12, .rtFormat = VA_RT_FORMAT_YUV420_12, .name = "HEVC Main 12"},
    // AV1
    {.profile = VAProfileAV1Profile0, .rtFormat = VA_RT_FORMAT_YUV420, .name = "AV1 Profile 0"},
    {.profile = VAProfileAV1Profile0, .rtFormat = VA_RT_FORMAT_YUV420_10, .name = "AV1 Profile 0"},
    // VP9
    {.profile = VAProfileVP9Profile0, .rtFormat = VA_RT_FORMAT_YUV420, .name = "VP9 Profile 0"},
    {.profile = VAProfileVP9Profile2, .rtFormat = VA_RT_FORMAT_YUV420_10, .name = "VP9 Profile 2"},
    // VVC / H.266 (Main 10 covers 8-bit and 10-bit)
    {.profile = VAProfileVVCMain10, .rtFormat = VA_RT_FORMAT_YUV420, .name = "VVC / H.266 Main 10"},
    {.profile = VAProfileVVCMain10, .rtFormat = VA_RT_FORMAT_YUV420_10, .name = "VVC / H.266 Main 10"},
});

/// What ProbeDecodeProfiles() found, for the conversion report.
struct DecodeSupport {
    bool eightBit{}; ///< Some plugin codec decodes 8-bit 4:2:0
    bool mpeg2{};    ///< MPEG-2 decodes (the BT.601 SD path)
    bool tenBit{};   ///< Some plugin codec decodes 10-bit 4:2:0
};

/// Report label for a VA_RT_FORMAT surface class.
[[nodiscard]] auto RtFormatLabel(unsigned int rtFormat) -> const char * {
    switch (rtFormat) {
        case VA_RT_FORMAT_YUV420:
            return "8-bit  4:2:0";
        case VA_RT_FORMAT_YUV420_10:
            return "10-bit 4:2:0";
        case VA_RT_FORMAT_YUV420_12:
            return "12-bit 4:2:0";
        default:
            return "?";
    }
}

/// Fixed-width label of one probe row, in a reused buffer: valid until the next call.
[[nodiscard]] auto FormatProbeLabel(const DecodeProbe &row) -> const char * {
    static thread_local std::array<char, 64> text{};
    (void)std::snprintf(text.data(), text.size(), "%-29s (%s)", row.name, RtFormatLabel(row.rtFormat));
    return text.data();
}

/// True if the driver offers full hardware decode (the VLD entrypoint) for @p profile.
[[nodiscard]] auto HasVldDecode(VADisplay display, VAProfile profile) -> bool {
    const int maxEntrypoints = vaMaxNumEntrypoints(display);
    if (maxEntrypoints <= 0) {
        return false;
    }

    std::vector<VAEntrypoint> entrypoints(static_cast<size_t>(maxEntrypoints));
    int entrypointCount = 0;
    if (vaQueryConfigEntrypoints(display, profile, entrypoints.data(), &entrypointCount) != VA_STATUS_SUCCESS) {
        return false;
    }

    // Some drivers report a count larger than the buffer.
    const auto validCount =
        (entrypointCount > 0) ? std::min(static_cast<size_t>(entrypointCount), entrypoints.size()) : size_t{0};
    const std::span<const VAEntrypoint> valid{entrypoints.data(), validCount};
    return std::ranges::find(valid, VAEntrypointVLD) != valid.end();
}

/// Print the decode matrix and return what the conversion report needs.
[[nodiscard]] auto ProbeDecodeProfiles(VADisplay display) -> DecodeSupport {
    std::printf("\n--- Hardware Decode (VLD + required RT format) ---\n");

    const int maxProfiles = vaMaxNumProfiles(display);
    if (maxProfiles <= 0) {
        for (const auto &row : PROBE_DECODE_PROFILES) {
            PrintCapability(FormatProbeLabel(row), false);
        }
        return {};
    }

    std::vector<VAProfile> profileBuffer(static_cast<size_t>(maxProfiles));
    int profileCount = 0;
    const bool queryOk = vaQueryConfigProfiles(display, profileBuffer.data(), &profileCount) == VA_STATUS_SUCCESS;
    const auto validCount =
        (queryOk && profileCount > 0) ? std::min(static_cast<size_t>(profileCount), profileBuffer.size()) : size_t{0};
    const std::span<const VAProfile> profiles{profileBuffer.data(), validCount};

    DecodeSupport result;
    VAProfile prev = VAProfileNone;
    bool hasProfile = false;
    bool hasVld = false;
    unsigned int formats = 0;
    std::string limits;
    for (const auto &row : PROBE_DECODE_PROFILES) {
        if (row.profile != prev) {
            prev = row.profile;
            hasProfile = std::ranges::find(profiles, row.profile) != profiles.end();
            hasVld = hasProfile && HasVldDecode(display, row.profile);
            formats = 0;
            limits.clear();
            std::array<VAConfigAttrib, 3> attributes{{{.type = VAConfigAttribRTFormat, .value = 0},
                                                      {.type = VAConfigAttribMaxPictureWidth, .value = 0},
                                                      {.type = VAConfigAttribMaxPictureHeight, .value = 0}}};
            if (hasVld && vaGetConfigAttributes(display, row.profile, VAEntrypointVLD, attributes.data(),
                                                static_cast<int>(attributes.size())) == VA_STATUS_SUCCESS) {
                const auto &[rt, width, height] = attributes;
                formats = rt.value == VA_ATTRIB_NOT_SUPPORTED ? 0U : rt.value;
                if (width.value != VA_ATTRIB_NOT_SUPPORTED && height.value != VA_ATTRIB_NOT_SUPPORTED &&
                    width.value != 0 && height.value != 0) {
                    limits = std::format("  max {}x{}", width.value, height.value);
                }
            }
        }
        const bool supported = (formats & row.rtFormat) != 0;
        const char *detail = supported ? limits.c_str() : "";
        if (hasProfile && !hasVld) {
            detail = " (no VLD entrypoint)";
        }
        std::printf("  %-44s %s%s\n", FormatProbeLabel(row), YesNo(supported), detail);
        if (supported) {
            result.mpeg2 = result.mpeg2 || row.profile == VAProfileMPEG2Simple || row.profile == VAProfileMPEG2Main;
            result.eightBit = result.eightBit || row.rtFormat == VA_RT_FORMAT_YUV420;
            result.tenBit = result.tenBit || row.rtFormat == VA_RT_FORMAT_YUV420_10;
        }
        // As in ProbeGpuCaps(): High 10 and Main 10 decoders count for 8-bit streams too.
        if (row.profile == VAProfileH264High10 || row.profile == VAProfileHEVCMain10) {
            result.eightBit = result.eightBit || (formats & VA_RT_FORMAT_YUV420) != 0;
        }
    }
    return result;
}

// ============================================================================
// === VAAPI SURFACES ===
// ============================================================================

/// Probe surface size in pixels: wastes no VRAM, yet is above every driver's minimum (typically 16 px).
///@{
constexpr int PROBE_SURFACE_HEIGHT = 64;
constexpr int PROBE_SURFACE_WIDTH = 64;
///@}

/// True if the driver allocates a surface of class @p rtFormat.
[[nodiscard]] auto CanCreateSurface(VADisplay display, unsigned int rtFormat) -> bool {
    VASurfaceID surface = VA_INVALID_SURFACE;
    if (vaCreateSurfaces(display, rtFormat, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, &surface, 1, nullptr, 0) !=
        VA_STATUS_SUCCESS) {
        return false;
    }
    vaDestroySurfaces(display, &surface, 1);
    return true;
}

/// Create a CPU image of the probe surfaces' size in layout @p fourcc.
[[nodiscard]] auto CreateImageFourcc(VADisplay display, uint32_t fourcc, VAImage &image) -> bool {
    std::vector<VAImageFormat> formats(static_cast<size_t>(std::max(vaMaxNumImageFormats(display), 0)));
    int count = 0;
    if (formats.empty() || vaQueryImageFormats(display, formats.data(), &count) != VA_STATUS_SUCCESS) {
        return false;
    }
    formats.resize(static_cast<size_t>(std::max(count, 0)));
    const auto format = std::ranges::find(formats, fourcc, &VAImageFormat::fourcc);
    return format != formats.end() &&
           vaCreateImage(display, &*format, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, &image) == VA_STATUS_SUCCESS;
}

/// Run one VPP job from @p input to @p output and wait for it.
[[nodiscard]] auto ConvertSurface(VADisplay display, VAContextID context, VASurfaceID input, VASurfaceID output)
    -> VAStatus {
    VAProcPipelineParameterBuffer params{};
    params.surface = input;
    VABufferID buffer = VA_INVALID_ID;
    VAStatus status =
        vaCreateBuffer(display, context, VAProcPipelineParameterBufferType, sizeof(params), 1, &params, &buffer);
    if (status != VA_STATUS_SUCCESS) {
        return status;
    }
    status = vaBeginPicture(display, context, output);
    if (status == VA_STATUS_SUCCESS) {
        status = vaRenderPicture(display, context, &buffer, 1);
        // A begun picture is ended even when rendering failed.
        const VAStatus end = vaEndPicture(display, context);
        if (status == VA_STATUS_SUCCESS) {
            status = end;
        }
        if (status == VA_STATUS_SUCCESS) {
            status = vaSyncSurface(display, output);
        }
    }
    vaDestroyBuffer(display, buffer);
    return status;
}

/// Allocate one surface of exactly @p fourcc. A class-only allocation may get another layout (YV12, I010), while
/// scale_vaapi and the DRM plane need NV12 / P010.
[[nodiscard]] auto CreateSurfaceFourcc(VADisplay display, unsigned int rtFormat, uint32_t fourcc, VASurfaceID &surface)
    -> VAStatus {
    VASurfaceAttrib attrib{.type = VASurfaceAttribPixelFormat,
                           .flags = VA_SURFACE_ATTRIB_SETTABLE,
                           .value = {.type = VAGenericValueTypeInteger, .value = {.i = static_cast<int>(fourcc)}}};
    return vaCreateSurfaces(display, rtFormat, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, &surface, 1, &attrib, 1);
}

/// Fill an NV12 or P010 @p surface with a gray of 8-bit luma @p luma.
[[nodiscard]] auto FillSurface(VADisplay display, VASurfaceID surface, uint32_t fourcc, uint8_t luma) -> bool {
    VAImage image{};
    if (!CreateImageFourcc(display, fourcc, image)) {
        return false;
    }
    void *mapped = nullptr;
    bool filled = vaMapBuffer(display, image.buf, &mapped) == VA_STATUS_SUCCESS;
    if (filled) {
        const std::span<uint8_t> bytes{static_cast<uint8_t *>(mapped), image.data_size};
        // Both bytes of a P010 sample alike: the high one is the 8-bit value, the low one adds less than one step.
        std::ranges::fill(bytes, uint8_t{128});
        std::ranges::fill(bytes.subspan(image.offsets[0], size_t{image.pitches[0]} * PROBE_SURFACE_HEIGHT), luma);
        filled = vaUnmapBuffer(display, image.buf) == VA_STATUS_SUCCESS &&
                 vaPutImage(display, surface, image.image_id, 0, 0, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, 0, 0,
                            PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT) == VA_STATUS_SUCCESS;
    }
    vaDestroyImage(display, image.image_id);
    return filled;
}

/// The 8-bit luma at the center of an NV12 or P010 @p surface, or nullopt.
[[nodiscard]] auto ReadCenterLuma(VADisplay display, VASurfaceID surface, uint32_t fourcc) -> std::optional<int> {
    VAImage image{};
    if (!CreateImageFourcc(display, fourcc, image)) {
        return std::nullopt;
    }
    std::optional<int> luma;
    void *mapped = nullptr;
    if (vaGetImage(display, surface, 0, 0, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, image.image_id) ==
            VA_STATUS_SUCCESS &&
        vaMapBuffer(display, image.buf, &mapped) == VA_STATUS_SUCCESS) {
        const std::span<const uint8_t> bytes{static_cast<const uint8_t *>(mapped), image.data_size};
        const size_t row = image.offsets[0] + (size_t{image.pitches[0]} * PROBE_SURFACE_HEIGHT / 2);
        // Little-endian: the high byte of a P010 sample comes second.
        luma = bytes[row + (fourcc == VA_FOURCC_P010 ? PROBE_SURFACE_WIDTH + 1 : PROBE_SURFACE_WIDTH / 2)];
        vaUnmapBuffer(display, image.buf);
    }
    vaDestroyImage(display, image.image_id);
    return luma;
}

// ============================================================================
// === VAAPI VIDEO PROCESSING ===
// ============================================================================

/// One row of the VPP filter report.
struct VppFilterRow {
    VAProcFilterType type; ///< Filter asked for
    const char *name;      ///< Report label
};

/// VPP filters that are a plain yes or no, unlike deinterlacing and HDR tone mapping, which have capability structs.
constexpr auto PROBE_VPP_FILTERS = std::to_array<VppFilterRow>({
    {.type = VAProcFilterNoiseReduction, .name = "Noise Reduction  (Denoise)"},
    {.type = VAProcFilterSharpening, .name = "Sharpening"},
    {.type = VAProcFilterColorBalance, .name = "Color Balance"},
    {.type = VAProcFilterSkinToneEnhancement, .name = "Skin Tone Enhancement"},
    {.type = VAProcFilterTotalColorCorrection, .name = "Total Color Correction"},
    {.type = VAProcFilterHVSNoiseReduction, .name = "HVS Noise Reduction"},
});

/// One row of the deinterlacer report.
struct DeintAlgorithmRow {
    VAProcDeinterlacingType type; ///< Algorithm asked for
    const char *name;             ///< Report label
};

/// Best quality first: the plugin prefers the first supported one.
constexpr auto PROBE_DEINT_ALGORITHMS = std::to_array<DeintAlgorithmRow>({
    {.type = VAProcDeinterlacingMotionCompensated, .name = "Motion Compensated"},
    {.type = VAProcDeinterlacingMotionAdaptive, .name = "Motion Adaptive"},
    {.type = VAProcDeinterlacingWeave, .name = "Weave"},
    {.type = VAProcDeinterlacingBob, .name = "Bob"},
});

/// Tone-mapping directions a broadcast pipeline uses; no broadcast needs SDR to HDR.
struct HdrToneMapCaps {
    bool toHdr10{}; ///< VA_TONE_MAPPING_HDR_TO_HDR: PQ or HLG re-mastered to HDR10
    bool toSdr{};   ///< VA_TONE_MAPPING_HDR_TO_SDR
};

/// Print the conversion paths the plugin can take. @p converted: the P010 to NV12 job ran, which 10-bit video on an SDR
/// output needs; @p widened: the NV12 to P010 job ran, which 10-bit output of 8-bit video needs.
auto PrintColorConversions(const DecodeSupport &support, bool hasP010, bool hasNV12, bool converted, bool widened,
                           const HdrToneMapCaps &toneMap) -> void {
    std::printf("\n--- Color Conversion Paths (GPU prerequisites) ---\n");

    PrintCapability("BT.601 -> BT.709   (MPEG-2 SD)", support.mpeg2 && hasNV12);
    PrintCapability("BT.709 passthrough  (8-bit HD)", support.eightBit && hasNV12);
    PrintCapability("BT.2020/P010      (HDR decode)", support.tenBit && hasP010);
    PrintCapability("P010 -> NV12       (10->8 bit)", support.tenBit && converted);
    PrintCapability("NV12 -> P010       (8->10 bit)", support.eightBit && widened);
    // HLG is SDR-compatible by design: no tone map.
    PrintCapability("HLG -> SDR    (no TM required)", support.tenBit && converted);
    PrintCapability("PQ/HDR10 -> SDR     (tone map)", support.tenBit && converted && toneMap.toSdr);
    // For PQ-only sinks; both sides are P010.
    PrintCapability("HLG -> HDR10    (H2H tone map)", support.tenBit && hasP010 && toneMap.toHdr10);
}

/// Print the deinterlacers the VPP advertises.
auto ProbeDeinterlacing(VADisplay display, VAContextID vppContext) -> void {
    std::printf("\n--- Deinterlacing Algorithms ---\n");

    std::array<VAProcFilterCapDeinterlacing, VAProcDeinterlacingCount> deintCaps{};
    auto deintCapCount = static_cast<unsigned int>(deintCaps.size());
    if (vaQueryVideoProcFilterCaps(display, vppContext, VAProcFilterDeinterlacing, deintCaps.data(), &deintCapCount) !=
        VA_STATUS_SUCCESS) {
        deintCapCount = 0;
    }

    const auto caps = std::span<const VAProcFilterCapDeinterlacing>{deintCaps}.first(
        std::min(static_cast<size_t>(deintCapCount), deintCaps.size()));
    for (const auto &[deintType, deintName] : PROBE_DEINT_ALGORITHMS) {
        const bool supported =
            std::ranges::any_of(caps, [deintType](const auto &c) -> bool { return c.type == deintType; });
        PrintCapability(deintName, supported);
    }
}

/// Tone-mapping directions the VPP offers for HDR10 metadata; all false without the filter in @p filters.
[[nodiscard]] auto ProbeHdrToneMapping(VADisplay display, VAContextID vppContext,
                                       std::span<const VAProcFilterType> filters) -> HdrToneMapCaps {
    HdrToneMapCaps result;
    if (std::ranges::find(filters, VAProcFilterHighDynamicRangeToneMapping) == filters.end()) {
        return result;
    }

    std::array<VAProcFilterCapHighDynamicRange, VAProcHighDynamicRangeMetadataTypeCount> hdrCaps{};
    auto hdrCapCount = static_cast<unsigned int>(hdrCaps.size());
    if (vaQueryVideoProcFilterCaps(display, vppContext, VAProcFilterHighDynamicRangeToneMapping, hdrCaps.data(),
                                   &hdrCapCount) != VA_STATUS_SUCCESS) {
        return result;
    }

    // Only HDR10 rows count: both directions need ST 2086 / CTA-861.3 metadata, on the input for SDR, on the output for
    // HDR10.
    for (const auto &cap : std::span{hdrCaps}.first(std::min(static_cast<size_t>(hdrCapCount), hdrCaps.size()))) {
        if (cap.metadata_type != VAProcHighDynamicRangeMetadataHDR10) {
            continue;
        }
        result.toHdr10 = result.toHdr10 || (cap.caps_flag & VA_TONE_MAPPING_HDR_TO_HDR) != 0;
        result.toSdr = result.toSdr || (cap.caps_flag & VA_TONE_MAPPING_HDR_TO_SDR) != 0;
    }
    return result;
}

// ============================================================================
// === PICTURE IN PICTURE ===
// ============================================================================

/// One picture format of the picture-in-picture report.
struct PipFormatRow {
    uint32_t fourcc;          ///< Surface layout
    unsigned int rtFormat;    ///< Surface class
    const char *windowLabel;  ///< Report label: an opaque window
    const char *opacityLabel; ///< Report label: a translucent window
};

/// The formats of the main picture. P010 is declared as HDR.
constexpr auto PROBE_PIP_FORMATS = std::to_array<PipFormatRow>({
    {.fourcc = VA_FOURCC_NV12,
     .rtFormat = VA_RT_FORMAT_YUV420,
     .windowLabel = "Window over 8-bit video",
     .opacityLabel = "Opacity over 8-bit video"},
    {.fourcc = VA_FOURCC_P010,
     .rtFormat = VA_RT_FORMAT_YUV420_10,
     .windowLabel = "Window over HDR video",
     .opacityLabel = "Opacity over HDR video"},
});

/// Draw @p window with opacity @p alpha into the middle of @p picture, declared as cVaapiDisplay::BlendPip() does, and
/// wait for it.
[[nodiscard]] auto BlendWindow(VADisplay display, VAContextID context, bool isHdr, VASurfaceID picture,
                               VASurfaceID window, VASurfaceID output, float alpha) -> VAStatus {
    // H.273 code points: BT.709 primaries and transfer, BT.2020 matrix.
    VAProcColorProperties colors{};
    colors.color_range = VA_SOURCE_RANGE_REDUCED;
    colors.colour_primaries = 1;
    colors.transfer_characteristics = 1;
    colors.matrix_coefficients = 9;
    const VARectangle whole{.x = 0, .y = 0, .width = PROBE_SURFACE_WIDTH, .height = PROBE_SURFACE_HEIGHT};
    const VARectangle part{.x = 0, .y = 0, .width = PROBE_SURFACE_WIDTH / 2, .height = PROBE_SURFACE_HEIGHT / 2};
    const VARectangle middle{.x = PROBE_SURFACE_WIDTH / 4,
                             .y = PROBE_SURFACE_HEIGHT / 4,
                             .width = PROBE_SURFACE_WIDTH / 2,
                             .height = PROBE_SURFACE_HEIGHT / 2};
    VABlendState blendState{};
    blendState.flags = VA_BLEND_GLOBAL_ALPHA;
    blendState.global_alpha = alpha;

    std::array<VAProcPipelineParameterBuffer, 2> layers{};
    for (auto &params : layers) {
        params.surface_color_standard = isHdr ? VAProcColorStandardExplicit : VAProcColorStandardBT709;
        params.output_color_standard = params.surface_color_standard;
        params.input_color_properties = colors;
        params.output_color_properties = colors;
    }
    auto &[pictureLayer, windowLayer] = layers;
    pictureLayer.surface = picture;
    pictureLayer.surface_region = &whole;
    pictureLayer.output_region = &whole;
    windowLayer.surface = window;
    windowLayer.surface_region = &part;
    windowLayer.output_region = &middle;
    windowLayer.blend_state = alpha < 1.0F ? &blendState : nullptr;

    std::array<VABufferID, 2> buffers{VA_INVALID_ID, VA_INVALID_ID};
    VAStatus status = vaBeginPicture(display, context, output);
    if (status != VA_STATUS_SUCCESS) {
        return status;
    }
    for (size_t i = 0; i < layers.size() && status == VA_STATUS_SUCCESS; ++i) {
        status = vaCreateBuffer(display, context, VAProcPipelineParameterBufferType, sizeof(layers.at(i)), 1,
                                &layers.at(i), &buffers.at(i));
        if (status == VA_STATUS_SUCCESS) {
            status = vaRenderPicture(display, context, &buffers.at(i), 1);
        }
    }
    const VAStatus end = vaEndPicture(display, context);
    status = status == VA_STATUS_SUCCESS ? end : status;
    if (status == VA_STATUS_SUCCESS) {
        status = vaSyncSurface(display, output);
    }
    for (const VABufferID buffer : buffers) {
        if (buffer != VA_INVALID_ID) {
            vaDestroyBuffer(display, buffer);
        }
    }
    return status;
}

/// Print whether the VPP draws a picture-in-picture window, and a translucent one. The plugin blends only if the driver
/// also reports a global alpha.
auto ProbePictureInPicture(VADisplay display, VAContextID vppContext) -> void {
    constexpr int kPictureLuma = 180;
    constexpr int kWindowLuma = 60;
    constexpr int kLumaTolerance = 3;
    std::printf("\n--- Picture in Picture (VPP jobs, read back) ---\n");

    VAProcPipelineCaps caps{};
    const bool reportsAlpha =
        vaQueryVideoProcPipelineCaps(display, vppContext, nullptr, 0, &caps) == VA_STATUS_SUCCESS &&
        (caps.blend_flags & VA_BLEND_GLOBAL_ALPHA) != 0;
    for (const PipFormatRow &row : PROBE_PIP_FORMATS) {
        std::array<VASurfaceID, 3> surfaces{VA_INVALID_SURFACE, VA_INVALID_SURFACE, VA_INVALID_SURFACE};
        auto &[picture, window, output] = surfaces;
        const bool ready = std::ranges::all_of(surfaces,
                                               [&](VASurfaceID &surface) -> bool {
                                                   return CreateSurfaceFourcc(display, row.rtFormat, row.fourcc,
                                                                              surface) == VA_STATUS_SUCCESS;
                                               }) &&
                           FillSurface(display, picture, row.fourcc, kPictureLuma) &&
                           FillSurface(display, window, row.fourcc, kWindowLuma);
        // The center of the result has to be @p expected.
        const auto draws = [&](float alpha, int expected) -> bool {
            if (!ready || BlendWindow(display, vppContext, row.fourcc == VA_FOURCC_P010, picture, window, output,
                                      alpha) != VA_STATUS_SUCCESS) {
                return false;
            }
            const auto luma = ReadCenterLuma(display, output, row.fourcc);
            return luma && std::abs(*luma - expected) <= kLumaTolerance;
        };
        PrintCapability(row.windowLabel, draws(1.0F, kWindowLuma));
        PrintCapability(row.opacityLabel, reportsAlpha && draws(0.5F, (kPictureLuma + kWindowLuma) / 2));
        for (VASurfaceID &surface : surfaces) {
            if (surface != VA_INVALID_SURFACE) {
                vaDestroySurfaces(display, &surface, 1);
            }
        }
    }
}

// ============================================================================
// === VAAPI REPORT ===
// ============================================================================

/// The VAAPI half of the report; returns the process exit status.
[[nodiscard]] auto ProbeVaapi(int renderFd) -> int {
    VADisplay vaDisplay = vaGetDisplayDRM(renderFd);
    if (!vaDisplay) [[unlikely]] {
        (void)std::fprintf(stderr, "ERROR: vaGetDisplayDRM failed\n");
        return EXIT_FAILURE;
    }

    int vaMajor = 0;
    int vaMinor = 0;
    if (const VAStatus st = vaInitialize(vaDisplay, &vaMajor, &vaMinor); st != VA_STATUS_SUCCESS) [[unlikely]] {
        (void)std::fprintf(stderr, "ERROR: vaInitialize failed: %s\n", vaErrorStr(st));
        return EXIT_FAILURE;
    }

    std::printf("VA-API:      %d.%d\n", vaMajor, vaMinor);

    const char *vendor = vaQueryVendorString(vaDisplay);
    std::printf("Driver:      %s\n", vendor ? vendor : "(unknown)");

    const auto decodeSupport = ProbeDecodeProfiles(vaDisplay);

    std::printf("\n--- Video Processing Pipeline (VPP) ---\n");

    VAConfigID vppConfig = VA_INVALID_ID;
    const bool vppAvailable =
        vaCreateConfig(vaDisplay, VAProfileNone, VAEntrypointVideoProc, nullptr, 0, &vppConfig) == VA_STATUS_SUCCESS;

    PrintCapability("General (VideoProc)", vppAvailable);
    PrintCapability("Scaling", vppAvailable); // implicit in any VPP context

    if (!vppAvailable) {
        std::printf("\n  VPP unavailable -- skipping VPP queries.\n");
        vaTerminate(vaDisplay);
        return EXIT_SUCCESS;
    }

    // Two surfaces answer the FourCC rows, the class rows and the conversion jobs; a class-only one is allocated only
    // when its FourCC failed.
    VASurfaceID probeSurface = VA_INVALID_SURFACE;
    const bool hasNV12 =
        CreateSurfaceFourcc(vaDisplay, VA_RT_FORMAT_YUV420, VA_FOURCC_NV12, probeSurface) == VA_STATUS_SUCCESS;
    VAStatus targetStatus = VA_STATUS_SUCCESS;
    if (!hasNV12) {
        // The filter queries need a context, for which any 8-bit surface does.
        targetStatus = vaCreateSurfaces(vaDisplay, VA_RT_FORMAT_YUV420, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT,
                                        &probeSurface, 1, nullptr, 0);
    }
    VASurfaceID source = VA_INVALID_SURFACE;
    const bool hasP010 =
        CreateSurfaceFourcc(vaDisplay, VA_RT_FORMAT_YUV420_10, VA_FOURCC_P010, source) == VA_STATUS_SUCCESS;
    PrintCapability("YUV420    class  (any 8-bit  4:2:0)", targetStatus == VA_STATUS_SUCCESS);
    PrintCapability("YUV420_10 class  (any 10-bit 4:2:0)",
                    hasP010 || CanCreateSurface(vaDisplay, VA_RT_FORMAT_YUV420_10));
    PrintCapability("NV12 FourCC      (plugin 8-bit path)", hasNV12);
    PrintCapability("P010 FourCC      (plugin 10-bit path)", hasP010);

    if (targetStatus != VA_STATUS_SUCCESS) [[unlikely]] {
        (void)std::fprintf(stderr, "  WARNING: vaCreateSurfaces failed (%s) -- cannot query filters\n",
                           vaErrorStr(targetStatus));
        if (hasP010) {
            vaDestroySurfaces(vaDisplay, &source, 1);
        }
        vaDestroyConfig(vaDisplay, vppConfig);
        vaTerminate(vaDisplay);
        return EXIT_FAILURE;
    }

    // Each surface is a job's output once, so both are the context's render targets.
    std::array<VASurfaceID, 2> targets{probeSurface, source};
    VAContextID vppContext = VA_INVALID_ID;
    if (const VAStatus st = vaCreateContext(vaDisplay, vppConfig, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, 0,
                                            targets.data(), hasP010 ? 2 : 1, &vppContext);
        st != VA_STATUS_SUCCESS) [[unlikely]] {
        (void)std::fprintf(stderr, "  WARNING: vaCreateContext failed (%s) -- cannot query filters\n", vaErrorStr(st));
        vaDestroySurfaces(vaDisplay, &probeSurface, 1);
        if (hasP010) {
            vaDestroySurfaces(vaDisplay, &source, 1);
        }
        vaDestroyConfig(vaDisplay, vppConfig);
        vaTerminate(vaDisplay);
        return EXIT_FAILURE;
    }

    // Allocating both surfaces does not prove that the driver converts between them.
    const auto runJob = [&](const char *label, VASurfaceID input, VASurfaceID output) -> bool {
        if (!hasP010 || !hasNV12) {
            std::printf("  %-44s skipped (no NV12 or P010 surface)\n", label);
            return false;
        }
        const VAStatus st = ConvertSurface(vaDisplay, vppContext, input, output);
        const bool ok = st == VA_STATUS_SUCCESS;
        std::printf("  %-44s %s%s%s\n", label, YesNo(ok), ok ? "" : "  ", ok ? "" : vaErrorStr(st));
        return ok;
    };
    const bool converted = runJob("P010 -> NV12     (VPP job, 64x64)", source, probeSurface);
    const bool widened = runJob("NV12 -> P010     (VPP job, 64x64)", probeSurface, source);

    std::array<VAProcFilterType, VAProcFilterCount> filterBuffer{};
    auto filterCount = static_cast<unsigned int>(filterBuffer.size());
    if (vaQueryVideoProcFilters(vaDisplay, vppContext, filterBuffer.data(), &filterCount) != VA_STATUS_SUCCESS) {
        filterCount = 0;
    }

    const auto filters = std::span<const VAProcFilterType>{filterBuffer}.first(
        std::min(static_cast<size_t>(filterCount), filterBuffer.size()));

    for (const auto &[filterType, filterName] : PROBE_VPP_FILTERS) {
        PrintCapability(filterName, std::ranges::find(filters, filterType) != filters.end());
    }

    const HdrToneMapCaps toneMap = ProbeHdrToneMapping(vaDisplay, vppContext, filters);

    PrintColorConversions(decodeSupport, hasP010, hasNV12, converted, widened, toneMap);
    ProbeDeinterlacing(vaDisplay, vppContext);
    ProbePictureInPicture(vaDisplay, vppContext);

    vaDestroyContext(vaDisplay, vppContext);
    if (hasP010) {
        vaDestroySurfaces(vaDisplay, &source, 1);
    }
    vaDestroySurfaces(vaDisplay, &probeSurface, 1);
    vaDestroyConfig(vaDisplay, vppConfig);
    vaTerminate(vaDisplay);
    return EXIT_SUCCESS;
}

// ============================================================================
// === GPU HARDWARE ===
// ============================================================================

/// Parse the four-digit hex id at @p first: the value and the pointer past it. nullopt for any other length, as a
/// pci.ids class line such as "C 00" would read as vendor 0x000c.
[[nodiscard]] auto ParseHexPrefix(const char *first, const char *last)
    -> std::optional<std::pair<unsigned, const char *>> {
    unsigned value = 0;
    const auto [ptr, ec] = std::from_chars(first, last, value, 16);
    if (ec != std::errc{} || ptr - first != 4) {
        return std::nullopt;
    }
    return std::make_pair(value, ptr);
}

/// Marketing name of a PCI device from the system's pci.ids, as lspci shows it; empty if unknown. Vendor lines start in
/// column 0, device lines after one tab, both "<hex-id>  <name>", sorted by id.
[[nodiscard]] auto FindPciDeviceName(uint16_t vendorId, uint16_t deviceId) -> std::string {
    static constexpr std::array<const char *, 3> kPciIdsPaths{"/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids",
                                                              "/usr/share/pci.ids"};

    for (const char *path : kPciIdsPaths) {
        std::ifstream file(path);
        if (!file) {
            continue;
        }
        bool inVendor = false;
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty() || line.starts_with('#')) {
                continue;
            }
            const char *const base = line.c_str();
            const char *const end = base + line.size();
            if (!line.starts_with('\t')) { // vendor (or class) line
                if (inVendor) {
                    break; // sorted file: past the vendor's block
                }
                const auto parsed = ParseHexPrefix(base, end);
                inVendor = parsed && parsed->first == vendorId;
            } else if (inVendor && !line.starts_with("\t\t")) { // device line (single tab)
                const auto parsed = ParseHexPrefix(base + 1, end);
                if (parsed && parsed->first == deviceId) {
                    const auto namePos = line.find_first_not_of(" \t", static_cast<size_t>(parsed->second - base));
                    return namePos == std::string::npos ? std::string{} : line.substr(namePos);
                }
            }
        }
        // This database may be stale or partial: try the next one.
    }
    return {};
}

/// Name of a common GPU vendor.
[[nodiscard]] auto PciVendorName(uint16_t vendorId) -> const char * {
    switch (vendorId) {
        case 0x8086:
            return "Intel";
        case 0x1002:
            return "AMD/ATI";
        case 0x10de:
            return "NVIDIA";
        case 0x1af4:
            return "Virtio";
        default:
            return "unknown vendor";
    }
}

/// amdgpu engine clock range as (min, max) in MHz, or nullopt. The lines of pp_dpm_sclk read "<idx>: <freq>Mhz [*]".
[[nodiscard]] auto ReadAmdgpuSclkRange(const std::string &cardDir) -> std::optional<std::pair<uint64_t, uint64_t>> {
    std::ifstream file(cardDir + "/device/pp_dpm_sclk");
    if (!file) {
        return std::nullopt;
    }
    uint64_t lo = std::numeric_limits<uint64_t>::max();
    uint64_t hi = 0;
    std::string line;
    while (std::getline(file, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }
        const auto firstDigit = line.find_first_of("0123456789", colon + 1);
        if (firstDigit == std::string::npos) {
            continue;
        }
        const char *const base = line.c_str();
        uint64_t mhz = 0;
        const auto parsed = std::from_chars(base + firstDigit, base + line.size(), mhz);
        if (parsed.ec == std::errc{} && mhz > 0) {
            lo = std::min(lo, mhz);
            hi = std::max(hi, mhz);
        }
    }
    if (hi == 0) {
        return std::nullopt;
    }
    return std::make_pair(lo, hi);
}

/// One i915 GETPARAM integer; nullopt on another driver or for an unsupported parameter.
[[nodiscard]] auto ReadI915Param(int fd, int param) -> std::optional<int> {
    int value = 0;
    drm_i915_getparam_t gp{};
    gp.param = param;
    gp.value = &value;
    if (drmIoctl(fd, DRM_IOCTL_I915_GETPARAM, &gp) != 0) {
        return std::nullopt;
    }
    return value;
}

/// First parsable unsigned value among @p paths, as kernels have moved the i915 frequency files.
[[nodiscard]] auto ReadSysfsUint(std::span<const std::string> paths) -> std::optional<uint64_t> {
    for (const auto &path : paths) {
        std::ifstream file(path);
        std::string line;
        if (!std::getline(file, line)) {
            continue;
        }
        const char *const base = line.c_str();
        uint64_t value = 0;
        if (const auto parsed = std::from_chars(base, base + line.size(), value);
            parsed.ec == std::errc{} && parsed.ptr != base) {
            return value;
        }
    }
    return std::nullopt;
}

/// The sysfs directory (/sys/class/drm/cardN) of a DRM device, from its primary node: unlike the minor number of the
/// opened fd, that also works for a render node. Empty without a primary node.
[[nodiscard]] auto ResolveSysfsCardDir(const ::drmDevice &device) -> std::string {
    if ((device.available_nodes & (1 << DRM_NODE_PRIMARY)) == 0 || device.nodes[DRM_NODE_PRIMARY] == nullptr) {
        return {};
    }
    const std::string nodePath{device.nodes[DRM_NODE_PRIMARY]};
    const size_t slashPos = nodePath.find_last_of('/');
    return "/sys/class/drm/" + nodePath.substr(slashPos == std::string::npos ? 0 : slashPos + 1);
}

/// Print PCI identity, execution units (i915) and GPU clock range (i915, amdgpu); what is absent is skipped.
auto ProbeGpuHardware(int fd, const char *driverName) -> void {
    std::printf("\n--- GPU Hardware ---\n");

    ::drmDevicePtr rawDevice = nullptr;
    std::string cardDir;
    // Without DRM_DEVICE_GET_PCI_REVISION, revision_id stays 0xff.
    if (drmGetDevice2(fd, DRM_DEVICE_GET_PCI_REVISION, &rawDevice) == 0 && rawDevice != nullptr) {
        std::unique_ptr<::drmDevice, FreeDrmDevice> device{rawDevice};
        cardDir = ResolveSysfsCardDir(*device);
        if (device->bustype == DRM_BUS_PCI) {
            // C unions keyed by bustype, which was checked above.
            const auto *pci = device->deviceinfo.pci; // NOLINT(cppcoreguidelines-pro-type-union-access)
            const auto *bus = device->businfo.pci;    // NOLINT(cppcoreguidelines-pro-type-union-access)
            if (pci != nullptr) {
                std::printf("  PCI ID:      %04x:%04x (rev 0x%02x)  %s\n", static_cast<unsigned>(pci->vendor_id),
                            static_cast<unsigned>(pci->device_id), static_cast<unsigned>(pci->revision_id),
                            PciVendorName(pci->vendor_id));
                if (const std::string name = FindPciDeviceName(pci->vendor_id, pci->device_id); !name.empty()) {
                    std::printf("  Device:      %s\n", name.c_str());
                }
                if (pci->subvendor_id != 0 || pci->subdevice_id != 0) {
                    std::printf("  Subsystem:   %04x:%04x\n", static_cast<unsigned>(pci->subvendor_id),
                                static_cast<unsigned>(pci->subdevice_id));
                }
            }
            if (bus != nullptr) {
                std::printf("  PCI bus:     %04x:%02x:%02x.%x\n", static_cast<unsigned>(bus->domain),
                            static_cast<unsigned>(bus->bus), static_cast<unsigned>(bus->dev),
                            static_cast<unsigned>(bus->func));
            }
        } else {
            std::printf("  Bus:         non-PCI DRM bus (%d)\n", device->bustype);
        }
    } else {
        std::printf("  PCI ID:      (drmGetDevice2 failed)\n");
    }

    if (driverName != nullptr && std::strcmp(driverName, "i915") == 0) {
        if (const auto euTotal = ReadI915Param(fd, I915_PARAM_EU_TOTAL); euTotal && *euTotal > 0) {
            if (const auto subslices = ReadI915Param(fd, I915_PARAM_SUBSLICE_TOTAL); subslices && *subslices > 0) {
                std::printf("  Render:      %d EUs across %d subslices\n", *euTotal, *subslices);
            } else {
                std::printf("  Render:      %d EUs\n", *euTotal);
            }
        }
    }

    // i915: RPn is the minimum, RP0 the maximum; the gt/gt0 paths are those of newer kernels.
    if (!cardDir.empty()) {
        const std::array<std::string, 2> minPaths{cardDir + "/gt_RPn_freq_mhz", cardDir + "/gt/gt0/rps_RPn_freq_mhz"};
        const std::array<std::string, 2> maxPaths{cardDir + "/gt_RP0_freq_mhz", cardDir + "/gt/gt0/rps_RP0_freq_mhz"};
        if (const auto minMhz = ReadSysfsUint(minPaths), maxMhz = ReadSysfsUint(maxPaths); minMhz && maxMhz) {
            std::printf("  GPU clock:   %llu - %llu MHz\n", static_cast<unsigned long long>(*minMhz),
                        static_cast<unsigned long long>(*maxMhz));
        } else if (const auto amdMhz = ReadAmdgpuSclkRange(cardDir); amdMhz) {
            std::printf("  GPU clock:   %llu - %llu MHz\n", static_cast<unsigned long long>(amdMhz->first),
                        static_cast<unsigned long long>(amdMhz->second));
        }
    }
}

// ============================================================================
// === DRM DRIVER CAPS ===
// ============================================================================

/// One row for a driver cap; PRIME gets one per direction.
auto PrintDrmCap(int fd, const char *name, uint64_t cap) -> void {
    uint64_t value = 0;
    if (drmGetCap(fd, cap, &value) != 0) {
        // A failed query is not a "no": an old kernel may not know the cap.
        std::printf("  %-44s unknown (%s)\n", name, std::strerror(errno));
        return;
    }
    if (cap == DRM_CAP_PRIME) {
        PrintCapability("PRIME import (DMA-BUF)", (value & DRM_PRIME_CAP_IMPORT) != 0);
        PrintCapability("PRIME export (DMA-BUF)", (value & DRM_PRIME_CAP_EXPORT) != 0);
    } else {
        PrintCapability(name, value != 0);
    }
}

/// One row for a client cap: whether the driver lets the plugin set it.
auto PrintDrmClientCap(int fd, const char *name, uint64_t cap) -> void {
    // Harmless: the caps last only for this fd.
    PrintCapability(name, drmSetClientCap(fd, cap, 1) == 0);
}

/// Print the driver, the GPU hardware and the caps the plugin relies on; returns the driver's name.
[[nodiscard]] auto ProbeDrmDeviceCaps(int fd) -> std::string {
    std::printf("\n--- DRM Driver ---\n");
    std::string driverName;
    if (drmVersionPtr v = drmGetVersion(fd); v != nullptr) {
        driverName.assign(v->name ? v->name : "", v->name ? static_cast<size_t>(v->name_len) : 0);
        std::printf("  Driver:      %.*s %d.%d.%d (%.*s)\n", v->name_len, v->name ? v->name : "?", v->version_major,
                    v->version_minor, v->version_patchlevel, v->desc_len, v->desc ? v->desc : "");
        drmFreeVersion(v);
    } else {
        std::printf("  Driver: (drmGetVersion failed)\n");
    }

    ProbeGpuHardware(fd, driverName.c_str());

    std::printf("\n--- DRM Device Caps ---\n");
    PrintDrmCap(fd, "DUMB_BUFFER          (OSD framebuffer)", DRM_CAP_DUMB_BUFFER);
    PrintDrmCap(fd, "PRIME (DMA-BUF)", DRM_CAP_PRIME);
    PrintDrmCap(fd, "ADDFB2_MODIFIERS (tiled framebuffers)", DRM_CAP_ADDFB2_MODIFIERS);
    PrintDrmCap(fd, "CRTC_IN_VBLANK_EVENT (atomic flip ev.)", DRM_CAP_CRTC_IN_VBLANK_EVENT);
    PrintDrmCap(fd, "ASYNC_PAGE_FLIP", DRM_CAP_ASYNC_PAGE_FLIP);
    PrintDrmCap(fd, "TIMESTAMP_MONOTONIC", DRM_CAP_TIMESTAMP_MONOTONIC);

    std::printf("\n--- DRM Client Caps ---\n");
    PrintDrmClientCap(fd, "UNIVERSAL_PLANES (overlay enumeration)", DRM_CLIENT_CAP_UNIVERSAL_PLANES);
    PrintDrmClientCap(fd, "ATOMIC           (atomic modeset)", DRM_CLIENT_CAP_ATOMIC);
    PrintDrmClientCap(fd, "ASPECT_RATIO     (mode aspect)", DRM_CLIENT_CAP_ASPECT_RATIO);
    return driverName;
}

// ============================================================================
// === KERNEL LINK STATE ===
// ============================================================================

/// What one CRTC drives now, from the driver's debugfs: "max bpc" is only a cap, below which the kernel goes when the
/// clock does not fit.
struct KernelLink {
    unsigned bpc{};          ///< Bits per component; 0 = not reported
    std::string colorspace;  ///< amdgpu: color space of the output signal; empty = not reported
    uint32_t crtcId{};       ///< DRM CRTC object ID
    bool dither{};           ///< Intel: the pipe dithers its output (i915 does so only at 6 bpc)
    unsigned lanes{};        ///< DP lane count; 0 = not reported
    unsigned pipeBpp{};      ///< Intel: pipe bits per pixel, 3x the bpc; 0 = not reported
    uint32_t portClockKhz{}; ///< HDMI: TMDS character rate; DP: link symbol rate per lane
};

/// The parsed debugfs report, or why it could not be read.
struct KernelLinks {
    std::vector<KernelLink> crtcs; ///< Every CRTC the report lists
    int error{};                   ///< errno of the failed read; 0 = read
    const char *source{};          ///< debugfs file(s) the driver reports in; nullptr = this driver has none
};

/// The number after @p key in @p line, or nullopt.
[[nodiscard]] auto ParseKeyedUint(const std::string &line, std::string_view key) -> std::optional<uint32_t> {
    const size_t pos = line.find(key);
    if (pos == std::string::npos) {
        return std::nullopt;
    }
    uint32_t value = 0;
    const char *const first = line.c_str() + pos + key.size();
    if (std::from_chars(first, line.c_str() + line.size(), value).ec != std::errc{}) {
        return std::nullopt;
    }
    return value;
}

/// Read amdgpu_current_bpc ("Current: <bpc>") and amdgpu_current_colorspace of every CRTC. Under Secure Boot the
/// kernel's lockdown refuses these files even to root.
[[nodiscard]] auto ReadAmdgpuLinks(int fd, const drmModeRes &resources) -> KernelLinks {
    KernelLinks links{.crtcs = {}, .error = 0, .source = "amdgpu_current_bpc"};
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        links.error = errno;
        return links;
    }
    for (int i = 0; i < resources.count_crtcs; ++i) {
        const std::string dir = std::format("/sys/kernel/debug/dri/{}/crtc-{}/", minor(st.st_rdev), i);
        // open(), not access(): lockdown refuses the open alone.
        const int probeFd = open((dir + "amdgpu_current_bpc").c_str(), O_RDONLY | O_CLOEXEC);
        if (probeFd < 0) {
            links.error = errno;
            return links;
        }
        close(probeFd);
        std::string line;
        std::ifstream bpcFile(dir + "amdgpu_current_bpc");
        std::getline(bpcFile, line);
        KernelLink link{
            .bpc = ParseKeyedUint(line, "Current: ").value_or(0), .colorspace = {}, .crtcId = resources.crtcs[i]};
        std::ifstream colorspaceFile(dir + "amdgpu_current_colorspace");
        std::getline(colorspaceFile, link.colorspace);
        links.crtcs.push_back(std::move(link));
    }
    return links;
}

/// Parse i915_display_info (i915 and xe), which only root can read. Blocks start with "[CRTC:<id>:<name>]:"; the pipe
/// line carries "dither=" and "bpp=", the next one "port_clock=" and "lane_count=".
[[nodiscard]] auto ReadIntelLinks(int fd) -> KernelLinks {
    KernelLinks links{.crtcs = {}, .error = 0, .source = "i915_display_info"};
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        links.error = errno;
        return links;
    }
    const std::string path = std::format("/sys/kernel/debug/dri/{}/i915_display_info", minor(st.st_rdev));
    // ifstream keeps no errno; access() names the cause (EACCES for a normal user, ENOENT without debugfs).
    if (access(path.c_str(), R_OK) != 0) {
        links.error = errno;
        return links;
    }
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
        if (line.starts_with("[CRTC:")) {
            links.crtcs.push_back({.bpc = 0, .colorspace = {}, .crtcId = ParseKeyedUint(line, "[CRTC:").value_or(0)});
            continue;
        }
        if (links.crtcs.empty()) {
            continue;
        }
        KernelLink &link = links.crtcs.back();
        if (const auto bpp = ParseKeyedUint(line, "bpp="); bpp && link.pipeBpp == 0) {
            link.bpc = *bpp / 3;
            link.pipeBpp = *bpp;
            link.dither = line.find("dither=yes") != std::string::npos;
        }
        if (const auto clock = ParseKeyedUint(line, "port_clock="); clock && link.portClockKhz == 0) {
            link.portClockKhz = *clock;
            link.lanes = ParseKeyedUint(line, "lane_count=").value_or(0);
        }
    }
    return links;
}

// ============================================================================
// === DISPLAYPORT RECEIVER ===
// ============================================================================

/// What a DisplayPort receiver takes and what the link was trained to, from its DPCD registers.
struct DpReceiver {
    bool dsc{};              ///< Decodes Display Stream Compression
    int error{};             ///< errno of the failed read; 0 = read
    unsigned laneCount{};    ///< Lanes in use; 0 = link off
    double laneGbps{};       ///< Rate per lane in use; 0 = link off or unknown
    unsigned maxLaneCount{}; ///< Lanes the receiver has
    double maxLaneGbps{};    ///< Highest rate per lane
};

/// Net Gbps after 8b/10b coding, or 128b/132b with FEC from 10 Gbps per lane up (DP 2.x UHBR).
[[nodiscard]] auto DpNetGbps(unsigned lanes, double laneGbps) -> double {
    return lanes * laneGbps * (laneGbps >= 10.0 ? 0.967 : 0.8);
}

/// Read the DPCD behind connector @p name through its AUX device (root only). nullopt without one: not DisplayPort, or
/// a kernel without CONFIG_DRM_DISPLAY_DP_AUX_CHARDEV.
[[nodiscard]] auto ReadDpReceiver(int fd, const std::string &name) -> std::optional<DpReceiver> {
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        return std::nullopt;
    }
    const std::string connectorDir = std::format("/sys/class/drm/card{}-{}", minor(st.st_rdev), name);
    std::error_code ec;
    std::string auxPath;
    for (const auto &entry : std::filesystem::directory_iterator(connectorDir, ec)) {
        if (const std::string file = entry.path().filename().string(); file.starts_with("drm_dp_aux")) {
            auxPath = "/dev/" + file;
        }
    }
    if (auxPath.empty()) {
        return std::nullopt;
    }
    DpReceiver receiver;
    const int auxFd = open(auxPath.c_str(), O_RDONLY | O_CLOEXEC);
    if (auxFd < 0) {
        receiver.error = errno;
        return receiver;
    }
    const auto read = [auxFd](off_t address, std::span<uint8_t> out) -> bool {
        return pread(auxFd, out.data(), out.size(), address) == static_cast<ssize_t>(out.size());
    };
    constexpr double kLinkRateGbps = 0.27;        // unit of MAX_LINK_RATE and LINK_BW_SET (DP 1.4 sec.2.9.3.1)
    constexpr double kEdpRateGbps = 200.0 / 1e6;  // unit of the eDP 1.4 SUPPORTED_LINK_RATES table: 200 kHz
    constexpr off_t kExtendedCapsOffset = 0x2200; // the same layout as 0x000, with the rates above HBR2
    std::array<uint8_t, 16> caps{};
    std::array<uint8_t, 16> extended{};
    if (!read(0x000, caps)) {
        receiver.error = errno != 0 ? errno : EIO;
        close(auxFd);
        return receiver;
    }
    if ((caps.at(0x0E) & 0x80U) != 0 && read(kExtendedCapsOffset, extended)) {
        caps = extended;
    }
    receiver.maxLaneCount = caps.at(2) & 0x1FU;
    receiver.maxLaneGbps = caps.at(1) * kLinkRateGbps;
    // eDP 1.4 panels list their rates here; other sinks leave the table at 0.
    std::array<double, 8> edpRates{};
    std::array<uint8_t, 16> table{};
    if (read(0x010, table)) {
        for (size_t i = 0; i < edpRates.size(); ++i) {
            edpRates.at(i) = (table.at(2 * i) | (table.at((2 * i) + 1) << 8U)) * kEdpRateGbps;
            receiver.maxLaneGbps = std::max(receiver.maxLaneGbps, edpRates.at(i));
        }
    }
    // DP 2.x: 128b/132b coding in caps.at(6) bit 1, its rates in 0x2215.
    if (std::array<uint8_t, 1> uhbr{}; (caps.at(6) & 0x02U) != 0 && read(0x2215, uhbr) && (uhbr.at(0) & 0x07U) != 0) {
        receiver.maxLaneGbps = 10.0;
        if ((uhbr.at(0) & 0x02U) != 0) {
            receiver.maxLaneGbps = 20.0;
        } else if ((uhbr.at(0) & 0x04U) != 0) {
            receiver.maxLaneGbps = 13.5;
        }
    }
    if (std::array<uint8_t, 1> dsc{}; read(0x060, dsc)) {
        receiver.dsc = (dsc.at(0) & 0x01U) != 0;
    }
    // LINK_BW_SET is a rate, a code of its own for UHBR, or 0 with an index into the eDP table.
    if (std::array<uint8_t, 2> set{}; read(0x100, set)) {
        receiver.laneCount = set.at(1) & 0x1FU;
        std::array<uint8_t, 1> rateSet{};
        switch (set.at(0)) {
            case 0:
                receiver.laneGbps = read(0x115, rateSet) ? edpRates.at(rateSet.at(0) & 0x07U) : 0.0;
                break;
            case 1:
                receiver.laneGbps = 10.0;
                break;
            case 2:
                receiver.laneGbps = 20.0;
                break;
            case 4:
                receiver.laneGbps = 13.5;
                break;
            default:
                receiver.laneGbps = set.at(0) * kLinkRateGbps;
        }
    }
    close(auxFd);
    return receiver;
}

// ============================================================================
// === DRM OBJECT PROPERTIES ===
// ============================================================================

/// One property of a DRM object.
struct PropEntry {
    std::string enumName;                               ///< Name of the current value; empty unless an enum
    std::vector<std::string> enumNames;                 ///< Every value the driver offers; empty unless an enum
    std::string name;                                   ///< Property name, as the kernel spells it
    std::optional<std::pair<uint64_t, uint64_t>> range; ///< Driver's bounds of a range property
    uint64_t value;                                     ///< Current value
};

/// The property called @p name, or nullptr.
[[nodiscard]] auto FindProp(const std::vector<PropEntry> &props, const char *name) -> const PropEntry * {
    for (const auto &p : props) {
        if (p.name == name) {
            return &p;
        }
    }
    return nullptr;
}

/// True if the driver offers value @p name for the enum @p prop; false without that property.
[[nodiscard]] auto HasPropValue(const PropEntry *prop, std::string_view name) -> bool {
    return prop != nullptr && std::ranges::find(prop->enumNames, name) != prop->enumNames.end();
}

/// All properties of a DRM object; empty when it has none or they cannot be read.
[[nodiscard]] auto LoadObjectProps(int fd, uint32_t objectId, uint32_t objectType) -> std::vector<PropEntry> {
    std::vector<PropEntry> out;
    drmModeObjectProperties *props = drmModeObjectGetProperties(fd, objectId, objectType);
    if (props == nullptr) {
        return out;
    }
    for (uint32_t i = 0; i < props->count_props; ++i) {
        drmModePropertyRes *p = drmModeGetProperty(fd, props->props[i]);
        if (p == nullptr) {
            continue;
        }
        PropEntry entry{
            .enumName = {}, .enumNames = {}, .name = p->name, .range = std::nullopt, .value = props->prop_values[i]};
        if ((p->flags & DRM_MODE_PROP_ENUM) != 0) {
            for (const auto &e : std::span{p->enums, static_cast<size_t>(std::max(p->count_enums, 0))}) {
                if (e.value == entry.value) {
                    entry.enumName = e.name;
                }
                entry.enumNames.emplace_back(e.name);
            }
        } else if ((p->flags & DRM_MODE_PROP_RANGE) != 0 && p->count_values == 2) {
            entry.range.emplace(p->values[0], p->values[1]);
        }
        out.push_back(std::move(entry));
        drmModeFreeProperty(p);
    }
    drmModeFreeObjectProperties(props);
    return out;
}

/// The driver's name for the current value of @p prop, or the number when it is not an enum.
[[nodiscard]] auto PropValueLabel(const PropEntry &prop) -> std::string {
    return prop.enumName.empty() ? std::to_string(prop.value) : prop.enumName;
}

// ============================================================================
// === SINK EDID ===
// ============================================================================

constexpr size_t EDID_BLOCK_BYTES = 128;            ///< One EDID block
constexpr size_t EDID_CHECKSUM_OFFSET = 127;        ///< Last byte of every block: its checksum
constexpr size_t EDID_EXTENSION_COUNT_OFFSET = 126; ///< Base-block byte: number of extension blocks
constexpr uint32_t CEA_TMDS_STEP_KHZ = 5000;        ///< Unit of every Max_TMDS field (HDMI VSDB, HF-VSDB, HF-SCDB)

/// HDMI 2.1 sec.10.3.2 Max_FRL_Rate codes 0..6 as (lanes, Gbps per lane); 0 = no FRL, 7+ reserved.
constexpr auto CEA_FRL_RATES =
    std::to_array<std::pair<unsigned, unsigned>>({{0, 0}, {3, 3}, {3, 6}, {4, 6}, {4, 8}, {4, 10}, {4, 12}});

/// A CTA-861 video format that HDMI 2.0 allows in YCbCr 4:2:0: only 4K at 50 and 60 Hz.
struct Yuv420Format {
    uint8_t vic;     ///< CTA-861 Video Identification Code
    uint16_t width;  ///< Active pixels per line
    uint16_t height; ///< Active lines
    unsigned hz;     ///< Nominal refresh; 60 covers 59.94 too
    uint16_t htotal; ///< Pixels per line with blanking; tells CTA from reduced-blanking timings
};

/// Every format above with its 64:27 twin, which has a code of its own.
constexpr auto CEA_YUV420_FORMATS = std::to_array<Yuv420Format>({
    {.vic = 96, .width = 3840, .height = 2160, .hz = 50, .htotal = 5280},
    {.vic = 97, .width = 3840, .height = 2160, .hz = 60, .htotal = 4400},
    {.vic = 101, .width = 4096, .height = 2160, .hz = 50, .htotal = 5280},
    {.vic = 102, .width = 4096, .height = 2160, .hz = 60, .htotal = 4400},
    {.vic = 106, .width = 3840, .height = 2160, .hz = 50, .htotal = 5280},
    {.vic = 107, .width = 3840, .height = 2160, .hz = 60, .htotal = 4400},
});

/// The refresh rates of one resolution, split by the link they get.
struct ResolutionDepths {
    std::vector<std::pair<double, std::string>> deep;    ///< Rates at 10 bpc RGB: (Hz, label)
    std::vector<std::pair<double, std::string>> deep420; ///< Rates at 10 bpc YCbCr 4:2:0 only: (Hz, label)
    uint16_t height{};                                   ///< Mode height
    std::vector<std::pair<double, std::string>> shallow; ///< Rates at 8 bpc: (Hz, label)
    uint32_t shallowClockKhz{};                          ///< Highest pixel clock among the 8 bpc rates
    uint16_t width{};                                    ///< Mode width
};

/// What the sink advertises in its EDID: the fields behind the plugin's HDR and 10-bit decisions (as in src/caps.cpp),
/// and others for the operator alone.
struct SinkHdrCaps {
    // --- HDR and color ---
    bool bt2020Rgb{};         ///< Colorimetry bit 7 (BT.2020 RGB)
    bool bt2020Ycc{};         ///< Colorimetry bit 6 (BT.2020 Y'CbCr)
    bool dolbyVision{};       ///< Dolby VSVDB present (OUI 00-D0-46)
    uint8_t dvBlockVersion{}; ///< Dolby VSVDB layout version 0..2, not the DV generation
    bool dynMetaType1{};      ///< HDR Dynamic Metadata type 1 (SMPTE ST 2094-10)
    bool eotfHdrGamma{};      ///< EOTF bit 1 (traditional gamma HDR)
    bool eotfSdr{};           ///< HDR Static Metadata EOTF bit 0 (traditional gamma SDR)
    bool hasLuminance{};      ///< The HDR Static Metadata block has the optional luminance bytes
    bool hdr10Plus{};         ///< HDR Dynamic Metadata type 4 or the HDR10+ VSVDB (SMPTE ST 2094-40)
    bool hdr10Pq{};           ///< EOTF bit 2 (SMPTE ST 2084 / PQ -> HDR10)
    bool hlg{};               ///< EOTF bit 3 (ARIB STD-B67 / HLG)
    uint8_t maxLumaCode{};    ///< Desired content max luminance (CTA code; nits = 50 * 2^(code/32))
    bool slHdr1{};            ///< SL-HDR1 (HDR Dynamic Metadata type 2, bit 4)
    bool slHdr2{};            ///< SL-HDR2 (HDR Dynamic Metadata type 2, bit 5)
    bool slHdr3{};            ///< SL-HDR3 (HDR Dynamic Metadata type 2, bit 6)
    // --- Refresh rate range ---
    bool continuousFrequency{}; ///< Base-block feature bit 0
    uint8_t freeSyncMaxHz{};    ///< AMD FreeSync VSDB maximum refresh in Hz
    uint8_t freeSyncMinHz{};    ///< AMD FreeSync VSDB minimum refresh in Hz; 0 = block absent
    uint16_t rangeMaxHz{};      ///< Base-block range limits: maximum vertical rate
    uint16_t rangeMinHz{};      ///< Base-block range limits: minimum vertical rate
    uint16_t vrrMaxHz{};        ///< HF-VSDB / HF-SCDB VRRmax in Hz (10-bit field)
    uint8_t vrrMinHz{};         ///< HF-VSDB / HF-SCDB VRRmin in Hz; 0 = HDMI game-VRR not advertised
    // --- Link: deep color and clock limits ---
    bool dc30{};                         ///< HDMI VSDB DC_30bit: 10 bpc RGB
    bool dc30Yuv420{};                   ///< HF-VSDB DC_30bit_420: 10 bpc in YCbCr 4:2:0
    bool dc36{};                         ///< HDMI VSDB DC_36bit: 12 bpc RGB
    bool dc36Yuv420{};                   ///< HF-VSDB DC_36bit_420: 12 bpc in YCbCr 4:2:0
    bool dc48{};                         ///< HDMI VSDB DC_48bit: 16 bpc RGB
    bool dc48Yuv420{};                   ///< HF-VSDB DC_48bit_420: 16 bpc in YCbCr 4:2:0
    bool dcY444{};                       ///< HDMI VSDB DC_Y444: the deep color depths in YCbCr 4:4:4 too
    uint8_t edidDepthBpc{};              ///< EDID 1.4 color depth in bpc, for a DisplayPort sink; 0 = undefined
    uint32_t forumTmdsKhz{};             ///< HF-VSDB / HF-SCDB Max_TMDS_Character_Rate; 0 = nothing above 340 MHz
    bool hdmiForum{};                    ///< HF-VSDB or HF-SCDB present (an HDMI 2.x sink)
    uint32_t hdmiTmdsKhz{};              ///< HDMI VSDB Max_TMDS_Clock; 0 = not declared
    bool hdmiVsdb{};                     ///< HDMI VSDB present: an HDMI sink
    uint8_t maxFrl{};                    ///< HF-VSDB Max_FRL_Rate code; 0 = TMDS only, no HDMI 2.1 FRL
    bool scdc{};                         ///< HF-VSDB SCDC_Present: scrambling, which rates above 340 MHz need
    std::vector<uint8_t> vics;           ///< Video Data Block formats, in order: the Capability Map indexes them
    std::vector<uint8_t> yuv420Map;      ///< Capability Map bits over vics; resolved once every block is read
    bool yuv420MapAll{};                 ///< A Capability Map without bits: every format of vics
    std::vector<uint8_t> yuv420OnlyVics; ///< Formats the sink takes in YCbCr 4:2:0 only
    std::vector<uint8_t> yuv420Vics;     ///< Formats the sink takes in YCbCr 4:2:0
    bool yuv422{};                       ///< Takes YCbCr 4:2:2
    bool yuv444{};                       ///< Takes YCbCr 4:4:4
};

/// The sink takes 10 bpc RGB: DC_30bit in its HDMI VSDB or, without one (DisplayPort), an EDID 1.4 depth of 10 bpc or
/// more. As DisplayCaps::sinkDeepColor30.
[[nodiscard]] auto CanTake10Bpc(const SinkHdrCaps &caps) -> bool {
    return caps.hdmiVsdb ? caps.dc30 : caps.edidDepthBpc >= 10;
}

/// "30 36 bit" for the deep color depths set, "none" without one.
[[nodiscard]] auto DeepColorDepths(bool bit30, bool bit36, bool bit48) -> std::string {
    std::string out;
    for (const auto &[set, label] :
         std::to_array<std::pair<bool, const char *>>({{bit30, "30"}, {bit36, "36"}, {bit48, "48"}})) {
        if (set) {
            out += out.empty() ? label : std::format(" {}", label);
        }
    }
    return out.empty() ? "none" : out + " bit";
}

/// "59.94" for 59.940 Hz, "50" for 50.000 Hz.
[[nodiscard]] auto FormatRefreshHz(double hz) -> std::string {
    std::string out = std::format("{:.3f}", hz);
    while (out.ends_with('0')) {
        out.pop_back();
    }
    if (out.ends_with('.')) {
        out.pop_back();
    }
    return out;
}

/// Refresh rate of @p mode in Hz, as the kernel's drm_mode_vrefresh() but unrounded (field rate when interlaced).
[[nodiscard]] auto ModeRefreshHz(const drmModeModeInfo &mode) -> double {
    if (mode.htotal == 0 || mode.vtotal == 0 || mode.clock == 0) {
        return mode.vrefresh;
    }
    double hz = (1000.0 * mode.clock) / (static_cast<double>(mode.htotal) * mode.vtotal);
    if ((mode.flags & DRM_MODE_FLAG_INTERLACE) != 0) {
        hz *= 2;
    }
    if ((mode.flags & DRM_MODE_FLAG_DBLSCAN) != 0) {
        hz /= 2;
    }
    return hz / std::max<uint16_t>(1, mode.vscan);
}

/// True if @p mode is one of the YCbCr 4:2:0 formats @p vics.
[[nodiscard]] auto IsYuv420Mode(std::span<const uint8_t> vics, const drmModeModeInfo &mode) -> bool {
    return std::ranges::any_of(CEA_YUV420_FORMATS, [&](const Yuv420Format &format) -> bool {
        return format.width == mode.hdisplay && format.height == mode.vdisplay && format.htotal == mode.htotal &&
               std::abs(ModeRefreshHz(mode) - format.hz) < 0.1 && std::ranges::find(vics, format.vic) != vics.end();
    });
}

/// Desired-content-luminance EDID code -> cd/m^2 (CTA-861-G sec.7.5.13).
[[nodiscard]] auto LuminanceCodeToNits(uint8_t code) -> double { return 50.0 * std::pow(2.0, code / 32.0); }

/// Parse one CTA-861 extension block (tag 0x02), ORing into @p caps, as a sink may have several. Mirrors
/// ParseCtaExtension() in src/caps.cpp, plus the fields for the operator.
auto ParseCtaExtension(std::span<const uint8_t> extension, SinkHdrCaps &caps) -> void {
    if (extension.size() != EDID_BLOCK_BYTES || extension[0] != 0x02) {
        return;
    }
    const size_t dtdOffset = extension[2];
    const size_t dataBlockEnd = (dtdOffset == 0) ? EDID_CHECKSUM_OFFSET : dtdOffset;
    // The checksum byte is not a block header.
    if (dataBlockEnd < 4 || dataBlockEnd > EDID_CHECKSUM_OFFSET) {
        return;
    }
    caps.yuv444 = caps.yuv444 || (extension[3] & 0x20U) != 0;
    caps.yuv422 = caps.yuv422 || (extension[3] & 0x10U) != 0;
    // SVD codes 129..192 are 1..64 with the "native" flag (CTA-861-G sec.7.5.1).
    const auto toVic = [](uint8_t svd) -> uint8_t { return svd >= 129 && svd <= 192 ? svd & 0x7FU : svd; };
    size_t offset = 4;
    while (offset < dataBlockEnd) {
        const uint8_t header = extension[offset];
        const uint8_t blockTag = header >> 5;
        const uint8_t payloadLength = header & 0x1F;
        // Payloads end at the checksum byte, not at the DTD offset, which some eDP panels declare inside the last data
        // block; amdgpu and edid-decode tolerate that too.
        if (offset + 1 + payloadLength > EDID_CHECKSUM_OFFSET) {
            break;
        }
        const std::span<const uint8_t> payload = extension.subspan(offset + 1, payloadLength);
        if (blockTag == 7 && !payload.empty()) { // Extended Tag block; payload[0] = extended tag
            const uint8_t extensionTag = payload[0];
            if (extensionTag == 0x06 && payload.size() >= 2) { // HDR Static Metadata (sec.7.5.13)
                caps.eotfSdr = caps.eotfSdr || (payload[1] & (1U << 0)) != 0;
                caps.eotfHdrGamma = caps.eotfHdrGamma || (payload[1] & (1U << 1)) != 0;
                caps.hdr10Pq = caps.hdr10Pq || (payload[1] & (1U << 2)) != 0;
                caps.hlg = caps.hlg || (payload[1] & (1U << 3)) != 0;
                if (payload.size() >= 4) { // optional: [2]=descriptor, [3]=max luminance
                    caps.hasLuminance = true;
                    caps.maxLumaCode = payload[3];
                }
            } else if (extensionTag == 0x05 && payload.size() >= 2) { // Colorimetry (sec.7.5.6)
                caps.bt2020Ycc = caps.bt2020Ycc || (payload[1] & (1U << 6)) != 0;
                caps.bt2020Rgb = caps.bt2020Rgb || (payload[1] & (1U << 7)) != 0;
            } else if (extensionTag == 0x07 && payload.size() >= 3) { // HDR Dynamic Metadata (sec.7.5.14)
                // Sub-blocks are (length, type-LSB, type-MSB, data...). Type 1 = SMPTE ST 2094-10, type 2 = ETSI
                // TS 103 433 (SL-HDR), type 4 = SMPTE ST 2094-40 (HDR10+).
                size_t p = 1;
                while (p + 2 < payload.size()) {
                    const uint8_t subLength = payload[p];
                    // Too short for its two type bytes, which would be read from the next sub-block.
                    if (subLength < 2 || p + 1 + subLength > payload.size()) {
                        break;
                    }
                    const uint16_t type =
                        static_cast<uint16_t>(payload[p + 1]) | (static_cast<uint16_t>(payload[p + 2]) << 8U);
                    caps.dynMetaType1 = caps.dynMetaType1 || type == 0x0001;
                    caps.hdr10Plus = caps.hdr10Plus || type == 0x0004;
                    if (type == 0x0002 && subLength > 2) {
                        // First data byte: low nibble = sub-block version, bits 4/5/6 = SL-HDR1/2/3 (version 1+).
                        const uint8_t flags = payload[p + 3];
                        if ((flags & 0x0FU) >= 1) {
                            caps.slHdr1 = caps.slHdr1 || (flags & (1U << 4)) != 0;
                            caps.slHdr2 = caps.slHdr2 || (flags & (1U << 5)) != 0;
                            caps.slHdr3 = caps.slHdr3 || (flags & (1U << 6)) != 0;
                        }
                    }
                    p += 1 + subLength;
                }
            } else if (extensionTag == 0x01 && payload.size() >= 5 && payload[1] == 0x8B && payload[2] == 0x84 &&
                       payload[3] == 0x90) {
                // HDR10+ VSVDB (OUI 90-84-8B LSB-first), used by sinks that list no dynamic metadata type 4.
                caps.hdr10Plus = true;
            } else if (extensionTag == 0x01 && payload.size() >= 4 && payload[1] == 0x46 && payload[2] == 0xD0 &&
                       payload[3] == 0x00) {
                // Dolby VSVDB (OUI 00-D0-46 LSB-first).
                caps.dolbyVision = true;
                if (payload.size() >= 5) { // first data byte: bits 7..5 = VSVDB layout version
                    caps.dvBlockVersion = static_cast<uint8_t>((payload[4] >> 5U) & 0x07U);
                }
            } else if (extensionTag == 0x0E) { // YCbCr 4:2:0 Video Data Block (sec.7.5.10)
                std::ranges::transform(payload.subspan(1), std::back_inserter(caps.yuv420OnlyVics), toVic);
            } else if (extensionTag == 0x0F) { // YCbCr 4:2:0 Capability Map (sec.7.5.11)
                caps.yuv420MapAll = caps.yuv420MapAll || payload.size() == 1;
                caps.yuv420Map.insert(caps.yuv420Map.end(), payload.begin() + 1, payload.end());
            }
        } else if (blockTag == 2) { // Video Data Block (sec.7.5.1)
            std::ranges::transform(payload, std::back_inserter(caps.vics), toVic);
        }
        // The HDMI Forum VSDB (OUI C4-5D-D8 LSB-first) and the Sink Capability Data Block (extended tag 0x79, two
        // reserved bytes) share their fields after a 3-byte prefix (HDMI 2.1 sec.10.3.2): [4] = Max_TMDS_Character_Rate
        // in units of 5 MHz, [5] bit 7 = SCDC_Present, [6] bits 7:4 = Max_FRL_Rate, bits 2:0 = DC_48/36/30bit_420, [8]
        // bits 5:0 = VRRmin, bits 7:6 = VRRmax[9:8], [9] = VRRmax[7:0]; both VRR fields zero = no VRR.
        const bool forumBlock =
            (blockTag == 3 && payload.size() >= 3 && payload[0] == 0xD8 && payload[1] == 0x5D && payload[2] == 0xC4) ||
            (blockTag == 7 && !payload.empty() && payload[0] == 0x79);
        if (forumBlock && payload.size() >= 5) {
            caps.hdmiForum = true;
            caps.forumTmdsKhz = std::max(caps.forumTmdsKhz, payload[4] * CEA_TMDS_STEP_KHZ);
        }
        if (forumBlock && payload.size() >= 7) {
            caps.scdc = caps.scdc || (payload[5] & 0x80U) != 0;
            caps.maxFrl = std::max(caps.maxFrl, static_cast<uint8_t>(payload[6] >> 4U));
            caps.dc30Yuv420 = caps.dc30Yuv420 || (payload[6] & 0x01U) != 0;
            caps.dc36Yuv420 = caps.dc36Yuv420 || (payload[6] & 0x02U) != 0;
            caps.dc48Yuv420 = caps.dc48Yuv420 || (payload[6] & 0x04U) != 0;
        }
        if (forumBlock && payload.size() >= 10) {
            caps.vrrMinHz = static_cast<uint8_t>(payload[8] & 0x3FU);
            caps.vrrMaxHz = static_cast<uint16_t>(((payload[8] & 0xC0U) << 2U) | payload[9]);
        } else if (blockTag == 3 && payload.size() >= 7 && payload[0] == 0x1A && payload[1] == 0 && payload[2] == 0) {
            // AMD FreeSync VSDB (OUI 00-00-1A LSB-first): [5] and [6] = minimum and maximum refresh in Hz.
            caps.freeSyncMinHz = payload[5];
            caps.freeSyncMaxHz = payload[6];
        } else if (blockTag == 3 && payload.size() >= 3 && payload[0] == 0x03 && payload[1] == 0x0C &&
                   payload[2] == 0x00) {
            // HDMI VSDB (OUI 00-0C-03 LSB-first, HDMI 1.4b sec.8.3.2): [5] bits 6..3 = DC_48bit, DC_36bit, DC_30bit,
            // DC_Y444, [6] = Max_TMDS_Clock in units of 5 MHz.
            caps.hdmiVsdb = true;
            if (payload.size() >= 6) {
                caps.dc48 = caps.dc48 || (payload[5] & 0x40U) != 0;
                caps.dc36 = caps.dc36 || (payload[5] & 0x20U) != 0;
                caps.dc30 = caps.dc30 || (payload[5] & 0x10U) != 0;
                caps.dcY444 = caps.dcY444 || (payload[5] & 0x08U) != 0;
            }
            if (payload.size() >= 7) {
                caps.hdmiTmdsKhz = std::max(caps.hdmiTmdsKhz, payload[6] * CEA_TMDS_STEP_KHZ);
            }
        }
        offset += 1 + payloadLength;
    }
}

/// Parse the EDID base block: the continuous-frequency flag and range limits (VESA EDID 1.4 sec.3.10.3.3), which the
/// kernel folds into vrr_capable on DP/eDP, the color depth (sec.3.6.1) and the pixel formats.
auto ParseEdidBaseBlock(std::span<const uint8_t> base, SinkHdrCaps &caps) -> void {
    if (base.size() < EDID_BLOCK_BYTES) {
        return;
    }
    constexpr size_t kRevisionOffset = 19;  // EDID revision; the color depth field exists from revision 4 on
    constexpr size_t kInputOffset = 20;     // video input definition; bit 7 = digital, bits 6..4 = color depth
    constexpr size_t kFeatureOffset = 24;   // feature support byte; bit 0 = continuous frequency
    constexpr size_t kDescriptorStart = 54; // four 18-byte descriptors at 54/72/90/108
    constexpr size_t kDescriptorEnd = 126;
    // Depth codes 1..6 = 6, 8, 10, 12, 14, 16 bpc; 0 = undefined, 7 = reserved.
    if (const auto depth = static_cast<uint8_t>((base[kInputOffset] >> 4U) & 0x07U);
        base[kRevisionOffset] >= 4 && (base[kInputOffset] & 0x80U) != 0 && depth >= 1 && depth <= 6) {
        caps.edidDepthBpc = static_cast<uint8_t>(4 + (2 * depth));
    }
    caps.continuousFrequency = (base[kFeatureOffset] & 0x01U) != 0;
    // EDID 1.4 digital input: feature bits 3 and 4 add YCbCr 4:4:4 and 4:2:2 to RGB.
    if (base[kRevisionOffset] >= 4 && (base[kInputOffset] & 0x80U) != 0) {
        caps.yuv444 = caps.yuv444 || (base[kFeatureOffset] & 0x08U) != 0;
        caps.yuv422 = caps.yuv422 || (base[kFeatureOffset] & 0x10U) != 0;
    }
    for (size_t off = kDescriptorStart; off + 18 <= kDescriptorEnd; off += 18) {
        // Display descriptor (not a timing): bytes 0-2 zero, byte 3 = tag 0xFD (range limits).
        if (base[off] != 0 || base[off + 1] != 0 || base[off + 2] != 0 || base[off + 3] != 0xFD) {
            continue;
        }
        // Byte 4 offset flags: bit 0 = min vfreq +255, bit 1 = max vfreq +255; bytes 5/6 = min/max.
        const uint8_t flags = base[off + 4];
        caps.rangeMinHz = static_cast<uint16_t>(base[off + 5] + (((flags & 0x01U) != 0) ? 255U : 0U));
        caps.rangeMaxHz = static_cast<uint16_t>(base[off + 6] + (((flags & 0x02U) != 0) ? 255U : 0U));
        break;
    }
}

/// Read and parse a connector's EDID blob into @p caps; false without a usable EDID.
[[nodiscard]] auto ParseConnectorEdid(int fd, const std::vector<PropEntry> &props, SinkHdrCaps &caps) -> bool {
    const PropEntry *edidProp = FindProp(props, "EDID");
    if (edidProp == nullptr || edidProp->value == 0) {
        return false;
    }
    const std::unique_ptr<drmModePropertyBlobRes, FreeDrmBlob> blob{
        drmModeGetPropertyBlob(fd, static_cast<uint32_t>(edidProp->value))};
    if (!blob || blob->data == nullptr || blob->length < EDID_BLOCK_BYTES) {
        return false;
    }
    const std::span<const uint8_t> edid{static_cast<const uint8_t *>(blob->data), blob->length};
    ParseEdidBaseBlock(edid.first(EDID_BLOCK_BYTES), caps);
    const size_t extensionCount = edid[EDID_EXTENSION_COUNT_OFFSET];
    for (size_t i = 0; i < extensionCount; ++i) {
        const size_t extensionOffset = EDID_BLOCK_BYTES * (i + 1);
        if (extensionOffset + EDID_BLOCK_BYTES > edid.size()) {
            break;
        }
        ParseCtaExtension(edid.subspan(extensionOffset, EDID_BLOCK_BYTES), caps);
    }
    caps.yuv420Vics = caps.yuv420OnlyVics;
    for (size_t i = 0; i < caps.vics.size(); ++i) {
        const bool mapped = i / 8 < caps.yuv420Map.size() && (caps.yuv420Map.at(i / 8) & (1U << (i % 8))) != 0;
        if (caps.yuv420MapAll || mapped) {
            caps.yuv420Vics.push_back(caps.vics.at(i));
        }
    }
    return true;
}

/// Highest TMDS clock any HDMI block declares; 0 = none (no limit known). As DisplayCaps::sinkMaxTmdsKhz.
[[nodiscard]] auto SinkTmdsLimitKhz(const SinkHdrCaps &caps) -> uint32_t {
    return std::max(caps.hdmiTmdsKhz, caps.forumTmdsKhz);
}

/// Print, per resolution, the link of each mode once HDR or 10-bit output asks for 10 bpc. @p dithers: the driver
/// dithers to 8 bpc instead of cutting the bits. Mirrors DisplayCaps::SelectDeepLink() in src/caps.cpp; a mode the sink
/// takes only in 4:2:0 gets it from any driver unasked. No driver exposes the source port's own limit. A DisplayPort
/// sink gets no table, as lanes and rate decide there.
auto PrintLinkDepthByMode(const drmModeConnector &c, const SinkHdrCaps &sink, const PropEntry *maxBpc,
                          const PropEntry *colorFormat, bool dithers) -> void {
    const uint32_t limitKhz = SinkTmdsLimitKhz(sink);
    const char *const shallowNote = dithers ? ", dithered" : "";
    if (maxBpc == nullptr) {
        std::printf(
            "    Link depth by mode:       up to the driver (no \"max bpc\" property); the plugin counts on 8 bpc\n");
        return;
    }
    const char *flat = nullptr;
    if (maxBpc->range && maxBpc->range->second < 10) {
        flat = "\"max bpc\" ends below 10";
    } else if (!CanTake10Bpc(sink) && !sink.dc30Yuv420) {
        flat = "the sink declares no 30-bit deep color";
    }
    if (flat != nullptr) {
        std::printf("    Link depth by mode:       8 bpc%s in every mode (%s)\n", shallowNote, flat);
        return;
    }
    if (!sink.hdmiVsdb) {
        std::printf("    Link depth by mode:       10 bpc RGB up to the pixel clock the DisplayPort link carries\n");
        return;
    }
    const bool canAsk420 = HasPropValue(colorFormat, "YUV 4:2:0");
    bool missed420 = false;
    std::vector<ResolutionDepths> rows;
    for (const auto &mode : std::span{c.modes, static_cast<size_t>(std::max(c.count_modes, 0))}) {
        if ((mode.flags & (DRM_MODE_FLAG_INTERLACE | DRM_MODE_FLAG_3D_MASK)) != 0) {
            continue; // the plugin never picks them
        }
        ResolutionDepths *row = nullptr;
        if (const auto it = std::ranges::find_if(rows,
                                                 [&mode](const ResolutionDepths &r) -> bool {
                                                     return r.width == mode.hdisplay && r.height == mode.vdisplay;
                                                 });
            it != rows.end()) {
            row = &*it;
        } else {
            row = &rows.emplace_back(ResolutionDepths{.deep = {},
                                                      .deep420 = {},
                                                      .height = mode.vdisplay,
                                                      .shallow = {},
                                                      .shallowClockKhz = 0,
                                                      .width = mode.hdisplay});
        }
        const uint64_t deepClockKhz = (static_cast<uint64_t>(mode.clock) * 10U) / 8U;
        const bool only420 = IsYuv420Mode(sink.yuv420OnlyVics, mode);
        const bool deep = !only420 && CanTake10Bpc(sink) && (limitKhz == 0 || deepClockKhz <= limitKhz);
        const bool fits420 =
            !deep && sink.dc30Yuv420 && deepClockKhz / 2U <= limitKhz && IsYuv420Mode(sink.yuv420Vics, mode);
        const bool deep420 = fits420 && (canAsk420 || only420);
        missed420 = missed420 || (fits420 && !deep420);
        auto &rgbRates = deep ? row->deep : row->shallow;
        auto &rates = deep420 ? row->deep420 : rgbRates;
        const double hz = ModeRefreshHz(mode);
        std::string label = FormatRefreshHz(hz);
        if (std::ranges::none_of(rates, [&label](const auto &r) -> bool { return r.second == label; })) {
            rates.emplace_back(hz, std::move(label));
        }
        if (!deep && !deep420 && !only420) {
            row->shallowClockKhz = std::max(row->shallowClockKhz, mode.clock);
        }
    }
    if (limitKhz != 0) {
        std::printf("    Link depth by mode (max bpc 10; the sink's TMDS limit is %u MHz):\n", limitKhz / 1000U);
    } else {
        std::printf("    Link depth by mode (max bpc 10; the sink declares no TMDS limit):\n");
    }
    const auto printRates = [](const ResolutionDepths &row, const char *link, auto &rates, bool shallow) -> void {
        if (rates.empty()) {
            return;
        }
        std::ranges::sort(rates);
        std::string list;
        for (const auto &rate : rates) {
            list += std::format(" {}", rate.second);
        }
        std::printf("      %-11s %s at%s Hz", std::format("{}x{}", row.width, row.height).c_str(), link, list.c_str());
        if (shallow && row.shallowClockKhz != 0) {
            std::printf("  (10 bpc RGB needs %.1f MHz)", row.shallowClockKhz * 10.0 / 8.0 / 1000.0);
        }
        std::putchar('\n');
    };
    const std::string shallowLink = std::format(" 8 bpc{}", shallowNote);
    for (auto &row : rows) {
        printRates(row, "10 bpc RGB", row.deep, false);
        printRates(row, "10 bpc YCbCr 4:2:0", row.deep420, false);
        printRates(row, shallowLink.c_str(), row.shallow, true);
    }
    if (missed420) {
        std::printf("      (the sink would take 4K at 50/60 Hz in 10 bpc YCbCr 4:2:0, but this driver has no\n"
                    "       \"color format\" property to ask for it)\n");
    }
}

/// Print the HDR and VRR half of the sink's EDID.
auto PrintSinkHdrCaps(const SinkHdrCaps &caps) -> void {
    const auto flagText = [](bool value) -> const char * { return value ? "yes" : "no"; };
    std::printf("    Sink HDR (EDID CTA-861):\n");
    std::printf("      HDR10 / PQ (ST 2084)    %s\n", flagText(caps.hdr10Pq));
    std::printf("      HLG (ARIB STD-B67)      %s\n", flagText(caps.hlg));
    std::printf("      BT.2020 Y'CbCr          %s\n", flagText(caps.bt2020Ycc));
    std::printf("      BT.2020 RGB             %s\n", flagText(caps.bt2020Rgb));
    std::printf("      HDR10+ (ST 2094-40)     %s\n", flagText(caps.hdr10Plus));
    std::printf("      SL-HDR1 (TS 103 433-1)  %s\n", flagText(caps.slHdr1));
    std::printf("      SL-HDR2 (TS 103 433-2)  %s\n", flagText(caps.slHdr2));
    std::printf("      SL-HDR3 (TS 103 433-3)  %s\n", flagText(caps.slHdr3));
    std::printf("      ST 2094-10 dyn. meta    %s\n", flagText(caps.dynMetaType1));
    if (caps.hasLuminance) {
        std::printf("      desired max luminance   ~%.0f cd/m^2 (code %u)\n", LuminanceCodeToNits(caps.maxLumaCode),
                    caps.maxLumaCode);
    }
    // The version is that of the block layout; "Dolby Vision 2" has no published EDID signaling.
    if (caps.dolbyVision) {
        std::printf("      Dolby Vision (sink)     yes (VSVDB v%u)\n", caps.dvBlockVersion);
    } else {
        std::printf("      Dolby Vision (sink)     no\n");
    }
    // VRR comes as HDMI 2.1 game-VRR (HF-VSDB), AMD FreeSync (TVs and DP/eDP panels), or VESA range limits with the
    // continuous-frequency flag (DP/eDP).
    std::printf("    Sink VRR (EDID):\n");
    const auto printRange = [](const char *label, unsigned int lo, unsigned int hi) -> void {
        if (lo != 0 && hi != 0) {
            std::printf("      %-24s%u-%u Hz\n", label, lo, hi);
        } else {
            std::printf("      %-24s(not advertised)\n", label);
        }
    };
    printRange("HDMI 2.1 game-VRR", caps.vrrMinHz, caps.vrrMaxHz);
    printRange("AMD FreeSync", caps.freeSyncMinHz, caps.freeSyncMaxHz);
    if (caps.rangeMinHz != 0 && caps.rangeMaxHz != 0) {
        std::printf("      %-24s%u-%u Hz (%s)\n", "VESA range limits", caps.rangeMinHz, caps.rangeMaxHz,
                    caps.continuousFrequency ? "continuous frequency" : "fixed modes only");
    } else {
        std::printf("      %-24s(no range descriptor)\n", "VESA range limits");
    }
}

/// Print the link half of the sink's EDID: deep color, clock limits and pixel formats.
auto PrintSinkLink(const SinkHdrCaps &caps) -> void {
    std::printf("    Sink link (EDID):\n");
    if (caps.hdmiVsdb) {
        std::printf("      %-24s%s", "deep color RGB", DeepColorDepths(caps.dc30, caps.dc36, caps.dc48).c_str());
        std::printf("%s\n", (caps.dcY444 && (caps.dc30 || caps.dc36 || caps.dc48)) ? ", also YCbCr 4:4:4" : "");
        if (caps.hdmiTmdsKhz != 0) {
            std::printf("      %-24s%u MHz\n", "HDMI max TMDS clock", caps.hdmiTmdsKhz / 1000U);
        } else {
            std::printf("      %-24s(not declared)\n", "HDMI max TMDS clock");
        }
    } else {
        std::printf("      %-24sno (not an HDMI sink)\n", "HDMI VSDB");
    }
    if (caps.hdmiForum) {
        // Without a rate above 340 MHz the Forum block still adds the 4:2:0 and FRL fields.
        if (caps.forumTmdsKhz != 0) {
            std::printf("      %-24s%u MHz (SCDC %s)\n", "HDMI 2.x TMDS rate", caps.forumTmdsKhz / 1000U,
                        caps.scdc ? "yes" : "no");
        } else {
            std::printf("      %-24snone above 340 MHz\n", "HDMI 2.x TMDS rate");
        }
        if (caps.maxFrl == 0 || caps.maxFrl >= CEA_FRL_RATES.size()) {
            std::printf("      %-24s%s\n", "HDMI 2.1 FRL", caps.maxFrl == 0 ? "no (TMDS only)" : "reserved code");
        } else {
            // FRL codes 16 bits as 18.
            const auto [lanes, gbps] = CEA_FRL_RATES.at(caps.maxFrl);
            std::printf("      %-24s%u lanes x %u Gbps = %.1f Gbps net, if GPU and driver speak it\n", "HDMI 2.1 FRL",
                        lanes, gbps, lanes * gbps * 16.0 / 18.0);
        }
        std::printf("      %-24s%s\n", "deep color 4:2:0",
                    DeepColorDepths(caps.dc30Yuv420, caps.dc36Yuv420, caps.dc48Yuv420).c_str());
    } else {
        std::printf("      %-24sno (HDMI 1.x or not HDMI)\n", "HDMI Forum block");
    }
    if (const uint32_t tmdsKhz = SinkTmdsLimitKhz(caps); tmdsKhz != 0) {
        // Three channels of 8 bits per clock.
        std::printf("      %-24s%.1f Gbps net (TMDS %u MHz): pixel clock up to %.1f MHz in 10 bpc RGB\n",
                    "max bandwidth", tmdsKhz * 24.0 / 1e6, tmdsKhz / 1000U, tmdsKhz * 0.8 / 1000.0);
    }
    std::printf("      %-24sRGB%s%s%s\n", "pixel formats", caps.yuv444 ? ", YCbCr 4:4:4" : "",
                caps.yuv422 ? ", YCbCr 4:2:2" : "", caps.yuv420Vics.empty() ? "" : ", YCbCr 4:2:0 (modes below)");
    std::string modes420;
    for (const uint8_t vic : caps.yuv420Vics) {
        const auto *const format = std::ranges::find(CEA_YUV420_FORMATS, vic, &Yuv420Format::vic);
        const std::string label = format != CEA_YUV420_FORMATS.end()
                                      ? std::format(" {}x{}@{}", format->width, format->height, format->hz)
                                      : std::format(" VIC-{}", vic);
        // The 64:27 twins of a format name the same mode.
        if (modes420.find(label) == std::string::npos) {
            modes420 += label;
            modes420 += std::ranges::find(caps.yuv420OnlyVics, vic) != caps.yuv420OnlyVics.end() ? "(only)" : "";
        }
    }
    std::printf("      %-24s%s\n", "YCbCr 4:2:0 modes", modes420.empty() ? "none" : modes420.c_str() + 1);
    if (caps.edidDepthBpc != 0) {
        std::printf("      %-24s%u bpc%s\n", "EDID 1.4 color depth", caps.edidDepthBpc,
                    caps.hdmiVsdb ? " (HDMI: the VSDB applies)" : "");
    } else {
        std::printf("      %-24s(undefined)\n", "EDID 1.4 color depth");
    }
}

// ============================================================================
// === DRM CONNECTORS ===
// ============================================================================

/// Kernel-style name of @p connector ("HDMI-A-1", "DP-2"), as the plugin's -c takes it.
[[nodiscard]] auto ConnectorName(const drmModeConnector &connector) -> std::string {
    const char *const typeName = drmModeGetConnectorTypeName(connector.connector_type);
    return std::format("{}-{}", typeName != nullptr ? typeName : "Unknown", connector.connector_type_id);
}

/// Every connected display of the system as (card node, connector name), sorted.
[[nodiscard]] auto ListConnectedDisplays() -> std::vector<std::pair<std::string, std::string>> {
    std::vector<std::pair<std::string, std::string>> displays;
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator("/sys/class/drm", ec)) {
        // "card1-HDMI-A-1"; the cards themselves have no dash.
        const std::string name = entry.path().filename().string();
        const size_t dash = name.find('-');
        std::ifstream file(entry.path() / "status");
        std::string status;
        if (dash != std::string::npos && std::getline(file, status) && status == "connected") {
            displays.emplace_back("/dev/dri/" + name.substr(0, dash), name.substr(dash + 1));
        }
    }
    std::ranges::sort(displays);
    return displays;
}

/// Print the color tables another program left on the CRTC. The plugin removes them, as a console's gamma table cuts
/// 10-bit output to 8 bits on Intel and turns video green on AMD.
auto PrintColorTables(int fd, const std::vector<PropEntry> &props) -> void {
    std::string tables;
    for (const char *const name : {"CTM", "DEGAMMA_LUT", "GAMMA_LUT"}) {
        const PropEntry *const prop = FindProp(props, name);
        if (prop == nullptr || prop->value == 0) {
            continue;
        }
        tables += std::format(" {}", name);
        drmModePropertyBlobRes *blob = drmModeGetPropertyBlob(fd, static_cast<uint32_t>(prop->value));
        if (blob != nullptr && std::string_view{name}.ends_with("LUT")) {
            tables += std::format(" ({} entries)", blob->length / sizeof(drm_color_lut));
        }
        drmModeFreePropertyBlob(blob);
    }
    std::printf("    color tables (crtc)      %s\n", tables.empty() ? " none" : tables.c_str());
}

/// Print the link @p crtcId drives now. @p connectorType: Intel's port clock is the TMDS rate on HDMI, but the rate per
/// lane on DP.
auto PrintKernelLink(const KernelLinks &links, uint32_t crtcId, uint32_t connectorType) -> void {
    if (links.source == nullptr) {
        return;
    }
    if (links.error != 0) {
        const char *hint = "";
        if (links.error == EACCES || links.error == EPERM) {
            hint = geteuid() != 0 ? " -- run as root" : " -- kernel lockdown, as under Secure Boot";
        }
        std::printf("    link now (kernel)         unknown (%s: %s%s)\n", links.source, std::strerror(links.error),
                    hint);
        return;
    }
    const auto it = std::ranges::find(links.crtcs, crtcId, &KernelLink::crtcId);
    if (it == links.crtcs.end() || it->bpc == 0) {
        return;
    }
    std::printf("    link now (kernel)         %u bpc", it->bpc);
    if (it->pipeBpp == 0) {
        std::printf(", signal %s\n", it->colorspace.empty() ? "?" : it->colorspace.c_str());
        return;
    }
    std::printf(" (pipe %u bpp), dither %s", it->pipeBpp, it->dither ? "on" : "off");
    if (it->portClockKhz == 0) {
        std::putchar('\n');
    } else if (connectorType == DRM_MODE_CONNECTOR_DisplayPort || connectorType == DRM_MODE_CONNECTOR_eDP) {
        // i915 keeps a DP port clock as a tenth of the per-lane link rate: 162000 is 1.62 Gbps.
        std::printf(", DP %.2f Gbps x %u lanes\n", it->portClockKhz / 100000.0, it->lanes);
    } else {
        std::printf(", TMDS %.2f MHz\n", it->portClockKhz / 1000.0);
    }
}

/// One mode as "WxH{p,i}@Hz" with its pixel clock, without a newline.
auto PrintMode(const char *label, const drmModeModeInfo &mode) -> void {
    const bool interlaced = (mode.flags & DRM_MODE_FLAG_INTERLACE) != 0;
    std::printf("    %-26s%ux%u%s", label, mode.hdisplay, mode.vdisplay, interlaced ? "i" : "p");
    if (mode.htotal != 0 && mode.vtotal != 0 && mode.clock != 0) {
        std::printf("@%.3f Hz, %.2f MHz", ModeRefreshHz(mode), mode.clock / 1000.0);
    } else if (mode.vrefresh != 0) {
        std::printf("@%u Hz", mode.vrefresh);
    }
}

/// Print the mode scanned out now: it is on the CRTC behind the active encoder, as the connector has only the mode
/// list.
auto PrintConnectorMode(int fd, const drmModeConnector *c, const KernelLinks &links) -> void {
    uint32_t crtcId = 0;
    if (c->encoder_id != 0) {
        if (drmModeEncoder *encoder = drmModeGetEncoder(fd, c->encoder_id); encoder != nullptr) {
            crtcId = encoder->crtc_id;
            drmModeFreeEncoder(encoder);
        }
    }
    if (crtcId == 0) {
        std::printf("    current mode:             (no CRTC active)\n");
        return;
    }
    drmModeCrtc *crtc = drmModeGetCrtc(fd, crtcId);
    if (crtc == nullptr) {
        return;
    }
    if (crtc->mode_valid != 0) {
        PrintMode("current mode:", crtc->mode);
        std::printf(" (crtc %u)\n", crtcId);
        PrintKernelLink(links, crtcId, c->connector_type);
    } else {
        std::printf("    current mode:             (crtc %u active, no mode programmed)\n", crtcId);
    }
    drmModeFreeCrtc(crtc);
    // Meaningful only where vrr_capable is set.
    const auto crtcProps = LoadObjectProps(fd, crtcId, DRM_MODE_OBJECT_CRTC);
    if (const auto *p = FindProp(crtcProps, "VRR_ENABLED"); p != nullptr) {
        std::printf("    VRR_ENABLED (crtc)        %s\n", p->value != 0 ? "on" : "off");
    }
    PrintColorTables(fd, crtcProps);
}

/// Print what the DisplayPort receiver of connector @p c takes and the link it was trained to.
auto PrintDpReceiver(int fd, const drmModeConnector &c) -> void {
    if (c.connector_type != DRM_MODE_CONNECTOR_DisplayPort && c.connector_type != DRM_MODE_CONNECTOR_eDP) {
        return;
    }
    const auto receiver = ReadDpReceiver(fd, ConnectorName(c));
    if (!receiver) {
        return;
    }
    std::printf("    Sink link (DisplayPort DPCD):\n");
    if (receiver->error != 0) {
        std::printf("      unknown (%s%s)\n", std::strerror(receiver->error),
                    (receiver->error == EACCES || receiver->error == EPERM) ? " -- run as root" : "");
        return;
    }
    const auto printLink = [](const char *label, unsigned lanes, double laneGbps) -> void {
        const double net = DpNetGbps(lanes, laneGbps);
        // 30 bits per pixel; the pixel clock covers the blanking already.
        std::printf("      %-24s%u lanes x %.2f Gbps = %.1f Gbps net: pixel clock up to %.1f MHz in 10 bpc RGB\n",
                    label, lanes, laneGbps, net, net * 1000.0 / 30.0);
    };
    printLink("max bandwidth", receiver->maxLaneCount, receiver->maxLaneGbps);
    if (receiver->laneCount != 0 && receiver->laneGbps > 0) {
        printLink("link now", receiver->laneCount, receiver->laneGbps);
    }
    std::printf("      %-24s%s\n", "DSC (compression)", receiver->dsc ? "yes" : "no");
}

/// Print the connected connectors, or only @p wanted: false if it is not connected here. @p links: what the CRTCs drive
/// now. @p dithers: see PrintLinkDepthByMode().
[[nodiscard]] auto ProbeDrmConnectors(int fd, const drmModeRes *resources, const KernelLinks &links, bool dithers,
                                      const std::string &wanted) -> bool {
    std::printf("\n--- DRM Connectors ---\n");
    uint32_t disconnected = 0;
    bool found = wanted.empty();
    for (int i = 0; i < resources->count_connectors; ++i) {
        drmModeConnector *c = drmModeGetConnector(fd, resources->connectors[i]);
        if (c == nullptr) {
            continue;
        }
        if (c->connection != DRM_MODE_CONNECTED) {
            ++disconnected;
            drmModeFreeConnector(c);
            continue;
        }
        const std::string name = ConnectorName(*c);
        if (!wanted.empty() && name != wanted) {
            drmModeFreeConnector(c);
            continue;
        }
        found = true;
        std::printf("  Connector %u: %s  connected  modes=%d\n", c->connector_id, name.c_str(), c->count_modes);
        // Only a flagged mode is preferred: without one, modes[0] is merely the largest.
        for (const auto &mode : std::span{c->modes, static_cast<size_t>(std::max(c->count_modes, 0))}) {
            if ((mode.type & DRM_MODE_TYPE_PREFERRED) != 0) {
                PrintMode("preferred mode:", mode);
                std::putchar('\n');
            }
        }
        PrintConnectorMode(fd, c, links);
        const auto props = LoadObjectProps(fd, c->connector_id, DRM_MODE_OBJECT_CONNECTOR);
        std::printf("    HDR_OUTPUT_METADATA       %s\n",
                    FindProp(props, "HDR_OUTPUT_METADATA") != nullptr ? "yes" : "no");
        // Only a cap: the link may run below it.
        const PropEntry *maxBpc = FindProp(props, "max bpc");
        if (maxBpc != nullptr) {
            std::printf("    max bpc (requested)       %llu", static_cast<unsigned long long>(maxBpc->value));
            if (maxBpc->range) {
                std::printf(" (driver range %llu-%llu)", static_cast<unsigned long long>(maxBpc->range->first),
                            static_cast<unsigned long long>(maxBpc->range->second));
            }
            std::putchar('\n');
        }
        if (const auto *p = FindProp(props, "Colorspace"); p != nullptr) {
            // The driver takes either BT.2020 value for either pixel format.
            std::printf("    Colorspace (current)      %s (BT.2020 offered: %s)\n", PropValueLabel(*p).c_str(),
                        YesNo(HasPropValue(p, "BT2020_YCC") || HasPropValue(p, "BT2020_RGB")));
        }
        const PropEntry *const colorFormat = FindProp(props, "color format");
        if (colorFormat != nullptr) {
            std::string offered;
            for (const auto &format : colorFormat->enumNames) {
                offered += (offered.empty() ? "" : ", ") + format;
            }
            std::printf("    color format (current)    %s (driver offers: %s)\n", PropValueLabel(*colorFormat).c_str(),
                        offered.c_str());
        } else {
            std::printf("    color format              no (property absent: the driver picks RGB where it can)\n");
        }
        // The driver's verdict from the sink's EDID and its own scanout support.
        if (const auto *p = FindProp(props, "vrr_capable"); p != nullptr) {
            std::printf("    vrr_capable               %s\n", p->value != 0 ? "yes" : "no");
        } else {
            std::printf("    vrr_capable               no (property absent)\n");
        }
        if (SinkHdrCaps sink; ParseConnectorEdid(fd, props, sink)) {
            PrintSinkHdrCaps(sink);
            PrintSinkLink(sink);
            PrintDpReceiver(fd, *c);
            PrintLinkDepthByMode(*c, sink, maxBpc, colorFormat, dithers);
        } else {
            std::printf("    Sink (EDID):              (no readable EDID)\n");
            PrintDpReceiver(fd, *c);
        }
        drmModeFreeConnector(c);
    }
    if (!found) {
        std::printf("  (no connected display on '%s')\n", wanted.c_str());
    } else if (wanted.empty() && disconnected != 0) {
        std::printf("  (+%u disconnected, not listed)\n", disconnected);
    }
    if (found && !wanted.empty()) {
        return true;
    }
    // The display may be on another card: laptops wire some sockets to a second GPU.
    struct stat st{};
    const std::string card = fstat(fd, &st) == 0 ? std::format("/dev/dri/card{}", minor(st.st_rdev)) : "";
    for (const auto &[otherCard, connector] : ListConnectedDisplays()) {
        if (otherCard != card) {
            std::printf("  On another card: %s on %s\n", connector.c_str(), otherCard.c_str());
        }
    }
    return found;
}

// ============================================================================
// === DRM PLANES ===
// ============================================================================

/// What decides the plugin's choice of video and OSD plane.
struct PlaneSummary {
    uint32_t activeCrtc;       ///< CRTC the plane is on; 0 = idle
    std::string colorEncoding; ///< Current COLOR_ENCODING name; empty without the property
    bool hasARGB8888;          ///< Accepts ARGB8888 (OSD candidate)
    bool hasBt2020;            ///< COLOR_ENCODING offers BT.2020 YCbCr, which HDR video needs
    bool hasNV12;              ///< Accepts NV12 (8-bit video scanout)
    bool hasP010;              ///< Accepts P010 (10-bit / HDR scanout)
    uint32_t id;               ///< DRM plane object ID
    uint32_t possibleCrtcs;    ///< CRTCs it can attach to: a bitmask of drmModeRes::crtcs indices
    uint64_t type;             ///< DRM_PLANE_TYPE_*; ~0 = unknown
};

/// Report label for a DRM plane type.
[[nodiscard]] auto PlaneTypeName(uint64_t t) -> const char * {
    switch (t) {
        case DRM_PLANE_TYPE_PRIMARY:
            return "PRIMARY";
        case DRM_PLANE_TYPE_OVERLAY:
            return "OVERLAY";
        case DRM_PLANE_TYPE_CURSOR:
            return "CURSOR";
        default:
            return "?";
    }
}

/// Collapse one plane's formats and properties to a few flags.
[[nodiscard]] auto SummarizePlane(int fd, const drmModePlane *plane, const std::vector<PropEntry> &props)
    -> PlaneSummary {
    PlaneSummary s{
        .activeCrtc = plane->crtc_id,
        .colorEncoding = {},
        .hasARGB8888 = false,
        .hasBt2020 = false,
        .hasNV12 = false,
        .hasP010 = false,
        .id = plane->plane_id,
        .possibleCrtcs = plane->possible_crtcs,
        .type = ~uint64_t{0},
    };
    if (const auto *p = FindProp(props, "type"); p != nullptr) {
        s.type = p->value;
    }
    if (const auto *p = FindProp(props, "COLOR_ENCODING"); p != nullptr) {
        s.colorEncoding = PropValueLabel(*p);
        s.hasBt2020 = HasPropValue(p, "ITU-R BT.2020 YCbCr");
    }

    // Prefer IN_FORMATS (modifier-aware) to the raw format list.
    const auto *inFormats = FindProp(props, "IN_FORMATS");
    drmModePropertyBlobRes *blob =
        (inFormats != nullptr) ? drmModeGetPropertyBlob(fd, static_cast<uint32_t>(inFormats->value)) : nullptr;
    std::span<const uint32_t> formats;
    // A malformed or future-ABI blob must not cause an out-of-bounds read.
    if (blob != nullptr && blob->data != nullptr && blob->length >= sizeof(drm_format_modifier_blob)) {
        const auto *formatsHeader = static_cast<const drm_format_modifier_blob *>(blob->data);
        const auto formatsOffset = static_cast<size_t>(formatsHeader->formats_offset);
        const auto formatsBytes = static_cast<size_t>(formatsHeader->count_formats) * sizeof(uint32_t);
        if (formatsOffset <= blob->length && formatsBytes <= blob->length - formatsOffset) {
            // formats_offset is a byte offset into the blob (DRM ABI).
            const void *formatsStart = static_cast<const uint8_t *>(blob->data) + formatsOffset;
            formats = {static_cast<const uint32_t *>(formatsStart), formatsHeader->count_formats};
        }
    }
    if (formats.empty()) {
        formats = {plane->formats, plane->count_formats};
    }
    for (const uint32_t fc : formats) {
        if (fc == DRM_FORMAT_NV12) {
            s.hasNV12 = true;
        } else if (fc == DRM_FORMAT_P010) {
            s.hasP010 = true;
        } else if (fc == DRM_FORMAT_ARGB8888) {
            s.hasARGB8888 = true;
        }
    }
    if (blob != nullptr) {
        drmModeFreePropertyBlob(blob);
    }
    return s;
}

/// Print the plane counts, then formats and CRTCs per plane.
auto ProbeDrmPlanes(int fd, const drmModeRes &resources) -> void {
    std::printf("\n--- DRM Planes ---\n");
    drmModePlaneRes *planeResources = drmModeGetPlaneResources(fd);
    if (planeResources == nullptr) {
        std::printf("  (drmModeGetPlaneResources failed -- ensure UNIVERSAL_PLANES is set)\n");
        return;
    }

    std::vector<PlaneSummary> all;
    all.reserve(planeResources->count_planes);
    for (uint32_t i = 0; i < planeResources->count_planes; ++i) {
        drmModePlane *plane = drmModeGetPlane(fd, planeResources->planes[i]);
        if (plane == nullptr) {
            continue;
        }
        const auto props = LoadObjectProps(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE);
        all.push_back(SummarizePlane(fd, plane, props));
        drmModeFreePlane(plane);
    }

    uint32_t primaryCount = 0;
    uint32_t overlayCount = 0;
    uint32_t cursorCount = 0;
    uint32_t nv12Count = 0;
    uint32_t p010Count = 0;
    uint32_t nOsd = 0;
    for (const auto &s : all) {
        if (s.type == DRM_PLANE_TYPE_PRIMARY) {
            ++primaryCount;
        } else if (s.type == DRM_PLANE_TYPE_OVERLAY) {
            ++overlayCount;
        } else if (s.type == DRM_PLANE_TYPE_CURSOR) {
            ++cursorCount;
        }
        if (s.hasNV12) {
            ++nv12Count;
        }
        if (s.hasP010) {
            ++p010Count;
        }
        if (s.hasARGB8888) {
            ++nOsd;
        }
    }
    std::printf("  Total: %u planes  (PRIMARY=%u OVERLAY=%u CURSOR=%u)\n", planeResources->count_planes, primaryCount,
                overlayCount, cursorCount);
    std::printf("  NV12     planes (8-bit video):  %u\n", nv12Count);
    std::printf("  P010     planes (10-bit / HDR): %u\n", p010Count);
    std::printf("  ARGB8888 planes (OSD):          %u\n", nOsd);

    // The counts do not say which CRTC a plane serves. COLOR_ENCODING is shown, not judged: the plugin sets BT.2020
    // itself for HDR, and its first frame overwrites what another client left.
    const auto crtcIds = std::span{resources.crtcs, static_cast<size_t>(std::clamp(resources.count_crtcs, 0, 32))};
    for (const auto &s : all) {
        std::printf("    plane %-3u %-7s  video/OSD formats:%s%s%s  compatible CRTCs:", s.id, PlaneTypeName(s.type),
                    s.hasNV12 ? " NV12" : "", s.hasP010 ? " P010" : "", s.hasARGB8888 ? " ARGB8888" : "");
        for (size_t i = 0; i < crtcIds.size(); ++i) {
            if ((s.possibleCrtcs & (1U << i)) != 0) {
                std::printf(" %u", crtcIds[i]);
            }
        }
        if (s.activeCrtc != 0) {
            std::printf("  active on %u", s.activeCrtc);
        }
        if (!s.colorEncoding.empty()) {
            std::printf("  COLOR_ENCODING=%s%s", s.colorEncoding.c_str(), s.hasBt2020 ? "" : " (no BT.2020)");
        }
        std::putchar('\n');
    }

    drmModeFreePlaneResources(planeResources);
}

// ============================================================================
// === DRM REPORT ===
// ============================================================================

/// The DRM half of the report, of all connectors or only @p connector. False when the node offers no KMS resources or
/// that connector has no display.
[[nodiscard]] auto ProbeDrm(int fd, const char *devicePath, const std::string &connector) -> bool {
    std::printf("\n================================================\n"
                "DRM Capability Trace (%s)\n"
                "================================================\n",
                devicePath);
    const std::string driver = ProbeDrmDeviceCaps(fd);
    const bool amdgpu = driver == "amdgpu";
    drmModeRes *resources = drmModeGetResources(fd);
    if (resources == nullptr) {
        std::printf("\n  (drmModeGetResources failed -- not a KMS device?)\n");
        return false;
    }
    std::printf("\n--- DRM Resources ---\n");
    std::printf("  CRTCs: %d  Connectors: %d  Encoders: %d\n", resources->count_crtcs, resources->count_connectors,
                resources->count_encoders);
    // amdgpu tries HDMI 2.1 FRL only on request; the other drivers do not say.
    const std::array<std::string, 1> featureMaskPath{"/sys/module/amdgpu/parameters/dcfeaturemask"};
    if (const auto mask = ReadSysfsUint(featureMaskPath); amdgpu && mask) {
        constexpr uint64_t kFrlMask = 0x400; // DC_FRL_MASK
        std::printf("  HDMI 2.1 FRL output: %s (bit 0x400 of amdgpu.dcfeaturemask, kernel 7.2+)\n",
                    (*mask & kFrlMask) != 0 ? "allowed, if the port's VBIOS entry has it" : "off");
    }
    KernelLinks links;
    if (amdgpu) {
        links = ReadAmdgpuLinks(fd, *resources);
    } else if (driver == "i915" || driver == "xe") {
        links = ReadIntelLinks(fd);
    }
    const bool found = ProbeDrmConnectors(fd, resources, links, amdgpu, connector);
    ProbeDrmPlanes(fd, *resources);
    drmModeFreeResources(resources);
    return found;
}

// ============================================================================
// === DEVICE NODES ===
// ============================================================================

/// The command line.
struct Arguments {
    std::string connector; ///< Report only this connector (kernel-style name); empty = all
    bool help{};           ///< -h given
    std::string node;      ///< Primary or render node; empty = pick one
};

/// Open @p path read-write; -1, with the reason printed, on failure.
[[nodiscard]] auto OpenNode(const std::string &path) -> int {
    const int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        const int error = errno;
        (void)std::fprintf(stderr, "ERROR: cannot open '%s': %s\n", path.c_str(), std::strerror(error));
        if (error == EACCES || error == EPERM) {
            (void)std::fprintf(stderr, "       Check the node's permissions and the video/render group membership.\n");
        }
    }
    return fd;
}

/// Parse the command line; nullopt when it is wrong.
[[nodiscard]] auto ParseArguments(int argc, char *const *argv) -> std::optional<Arguments> {
    static constexpr std::array<option, 3> kOptions{{
        {.name = "connector", .has_arg = required_argument, .flag = nullptr, .val = 'c'},
        {.name = "help", .has_arg = no_argument, .flag = nullptr, .val = 'h'},
        {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
    }};
    Arguments arguments;
    int option = 0;
    while ((option = getopt_long(argc, argv, "c:h", kOptions.data(), nullptr)) != -1) {
        if (option == 'c') {
            arguments.connector = optarg;
        } else if (option == 'h') {
            arguments.help = true;
        } else {
            return std::nullopt;
        }
    }
    const auto nodes = std::span{argv, static_cast<size_t>(argc)}.subspan(static_cast<size_t>(optind));
    if (nodes.size() > 1) {
        return std::nullopt;
    }
    if (!nodes.empty()) {
        arguments.node = nodes.front();
    }
    return arguments;
}

/// The card whose connector @p name has a display; empty, with the connected ones listed, if there is none. At most one
/// matches, as the kernel numbers each connector type across all cards.
[[nodiscard]] auto ResolveConnectorCard(const std::string &name) -> std::string {
    const auto displays = ListConnectedDisplays();
    if (const auto it = std::ranges::find(displays, name, &std::pair<std::string, std::string>::second);
        it != displays.end()) {
        return it->first;
    }
    (void)std::fprintf(stderr, "ERROR: no connected display on '%s'\n", name.c_str());
    for (const auto &[card, connector] : displays) {
        (void)std::fprintf(stderr, "       connected: %s on %s\n", connector.c_str(), card.c_str());
    }
    return {};
}

/// The card the plugin opens without -d (cVaapiVideoPlugin::ResolveDrmDevice): card0 when accessible, else the first
/// primary node libdrm lists, even an inaccessible one, whose permission error must show. Empty when there is none.
[[nodiscard]] auto ResolveDefaultCard() -> std::string {
    if (access("/dev/dri/card0", R_OK | W_OK) == 0) {
        return "/dev/dri/card0";
    }
    std::array<drmDevicePtr, 64> devices{};
    const int count = drmGetDevices2(0, devices.data(), static_cast<int>(devices.size()));
    if (count <= 0) {
        return {};
    }
    // The count may exceed the array.
    const auto filled = std::span{devices}.first(std::min(static_cast<size_t>(count), devices.size()));
    std::string path;
    for (const auto *device : filled) {
        if (device != nullptr && (device->available_nodes & (1 << DRM_NODE_PRIMARY)) != 0 &&
            device->nodes[DRM_NODE_PRIMARY] != nullptr) {
            path = device->nodes[DRM_NODE_PRIMARY];
            break;
        }
    }
    drmFreeDevices(filled.data(), static_cast<int>(filled.size()));
    return path;
}

/// Render node of the card behind @p drmFd, which the plugin opens for VAAPI; empty if there is none.
[[nodiscard]] auto ResolveRenderNode(int drmFd) -> std::string {
    ::drmDevicePtr rawDevice = nullptr;
    if (drmGetDevice2(drmFd, 0, &rawDevice) != 0 || !rawDevice) {
        return {};
    }
    std::unique_ptr<::drmDevice, FreeDrmDevice> device{rawDevice};

    if (!(device->available_nodes & (1 << DRM_NODE_RENDER)) || !device->nodes[DRM_NODE_RENDER]) {
        return {};
    }
    return device->nodes[DRM_NODE_RENDER];
}

} // namespace

/// The VAAPI and DRM report for a primary node, the VAAPI half for a render node.
auto main(int argc, char *argv[]) -> int {
    const auto arguments = ParseArguments(argc, argv);
    if (!arguments || arguments->help) {
        (void)std::fprintf(arguments ? stdout : stderr,
                           "Usage: %s [-c connector] [DRM node]\n"
                           "  -c, --connector=NAME  report only this output (e.g. HDMI-A-1), on whichever card it is\n"
                           "  DRM node              default: the card the plugin picks; a render node: VAAPI only\n",
                           argv[0]);
        return arguments ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    std::string path = arguments->node;
    if (path.empty() && !arguments->connector.empty()) {
        path = ResolveConnectorCard(arguments->connector);
        if (path.empty()) {
            return EXIT_FAILURE;
        }
    } else if (path.empty()) {
        path = ResolveDefaultCard();
    }
    if (path.empty()) {
        (void)std::fprintf(stderr, "ERROR: no DRM card found; give a primary or render node.\n");
        return EXIT_FAILURE;
    }
    const int fd = OpenNode(path);
    if (fd < 0) {
        return EXIT_FAILURE;
    }
    std::printf("VAAPI Capability Prober (vdr-plugin-vaapivideo)\n"
                "================================================\n");
    if (struct utsname uts{}; uname(&uts) == 0) {
        std::printf("Kernel:      %s %s (%s)\n", uts.sysname, uts.release, uts.machine);
    }
    const int nodeType = drmGetNodeTypeFromFd(fd);
    if (nodeType != DRM_NODE_PRIMARY && nodeType != DRM_NODE_RENDER) {
        (void)std::fprintf(stderr, "ERROR: '%s' is not a DRM primary or render node.\n", path.c_str());
        close(fd);
        return EXIT_FAILURE;
    }
    if (nodeType == DRM_NODE_RENDER && !arguments->connector.empty()) {
        (void)std::fprintf(stderr, "ERROR: '%s' is a render node, which has no connectors for -c.\n", path.c_str());
        close(fd);
        return EXIT_FAILURE;
    }
    if (nodeType == DRM_NODE_RENDER) {
        std::printf("Render node: %s (VAAPI only)\n", path.c_str());
        const int status = ProbeVaapi(fd);
        close(fd);
        return status;
    }
    std::printf("DRM device:  %s\n", path.c_str());
    // A VAAPI failure must not hide the KMS half, which explains many of them.
    int status = EXIT_FAILURE;
    if (const auto render = ResolveRenderNode(fd); render.empty()) {
        (void)std::fprintf(stderr, "ERROR: no render node found for '%s'\n", path.c_str());
    } else {
        std::printf("Render node: %s\n", render.c_str());
        if (const int renderFd = OpenNode(render); renderFd >= 0) {
            status = ProbeVaapi(renderFd);
            close(renderFd);
        }
    }
    const bool kms = ProbeDrm(fd, path.c_str(), arguments->connector);
    close(fd);
    return kms ? status : EXIT_FAILURE;
}
