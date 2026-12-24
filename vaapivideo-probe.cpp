// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file vaapivideo-probe.cpp
 * @brief Standalone VAAPI capability prober for vdr-plugin-vaapivideo.
 *
 * Mirrors the plugin's probe matrix (src/caps.cpp ProbeGpuCaps, src/stream.h STREAM_VIDEO_BACKEND_TABLE), so an
 * operator can predict which codec/profile/bit-depth combinations hardware-decode on a given GPU.
 *
 * Probed codecs:
 *   MPEG-2  (Simple, Main)                          -- SD broadcast
 *   H.264   (Constrained Baseline, Main, High, High 10) -- HD broadcast
 *   HEVC    (Main 8-bit, Main10 10-bit, Main 12 informational) -- UHD + HDR
 *   AV1     (Profile 0, 8-bit + 10-bit)             -- streaming / mediaplayer
 *   VP9     (Profile 0, Profile 2)                  -- streaming / mediaplayer
 *   VVC     (H.266 Main 10, 8-bit + 10-bit)         -- next-gen broadcast
 *
 * Each profile is tested against the surface format it requires (YUV420 for 8-bit, YUV420_10 for 10-bit, YUV420_12 for
 * Main 12), and one VPP job runs each way between P010 and NV12, as an allocation alone does not prove the conversion.
 * VPP filters, HDR tone mapping (HDR->SDR and the H2H path that re-masters HLG to HDR10) and deinterlacers are reported
 * too. Per connector, the sink EDID is parsed for HDR10 (PQ) / HLG / BT.2020 / HDR10+ and the Dolby Vision VSVDB -- the
 * display half of the HDR decision (DV for information only; VAAPI cannot decode it) --, for its VRR ranges (HDMI 2.1
 * game-VRR, AMD FreeSync, VESA range limits), next to the kernel's vrr_capable / VRR_ENABLED properties, and for its
 * pixel formats, deep color and TMDS limits, from which the link format and depth of every mode follow. Root also gets
 * the DisplayPort receiver's registers (DPCD) and, from debugfs, the depth the link runs at now.
 *
 * Usage:   ./vaapivideo-probe [-c connector] [DRM node]   (default: the card with that connector, else the one the
 *          plugin picks; a render node: VAAPI only)
 * Build:   make probe (make lint covers it too); standalone:
 *          g++ -std=c++20 vaapivideo-probe.cpp -o vaapivideo-probe $(pkg-config --cflags --libs libdrm libva-drm)
 */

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

#include <fcntl.h>
#include <getopt.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/types.h>
#include <sys/utsname.h>
#include <unistd.h>

#include <va/va.h>
#include <va/va_drm.h>
#include <va/va_vpp.h>

#include <libdrm/drm.h>
#include <libdrm/drm_fourcc.h>
#include <libdrm/drm_mode.h>
#include <libdrm/i915_drm.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

namespace {

// ============================================================================
// === RAII DELETERS ===
// ============================================================================

/// Deleter for drmModePropertyBlobRes (drmModeFreePropertyBlob)
struct DrmBlobDeleter {
    /// Frees the blob and its data.
    auto operator()(drmModePropertyBlobRes *blob) const noexcept -> void { drmModeFreePropertyBlob(blob); }
};

/// Deleter for drmDevice (drmFreeDevice). The probe stays free of src/common.h, which pulls in FFmpeg and VDR.
struct DrmDeviceDeleter {
    /// drmFreeDevice() takes the pointer's address.
    auto operator()(drmDevice *dev) const noexcept -> void { drmFreeDevice(&dev); }
};

// ============================================================================
// === REPORT ROWS ===
// ============================================================================

/// "yes" or "no", colored only on a terminal without NO_COLOR, so a redirected report stays plain text.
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

/// Every (profile, required RT surface format) combination worth reporting. The pipeline is 4:2:0 only, so
/// non-4:2:0 profiles (VP9 Profile 1/3, AV1 Profile 1/2, HEVC range extensions, JPEG) are left out. Every 8-bit and
/// 10-bit row is a plugin decode path (GpuCaps in src/caps.h, STREAM_VIDEO_BACKEND_TABLE in src/stream.h). Rows
/// sharing a profile stay adjacent, as ProbeDecodeProfiles() reads a profile's attributes once.
///
/// A VAProfile probed at two bit depths (AV1 Profile 0, VVC Main 10) keeps one name and the format column tells the
/// rows apart; a depth that is part of the official name (H.264 High 10, HEVC Main 10/12) stays in it.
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
    // HEVC -- Main 12 is informational only (12-bit not in NV12/P010 pipeline).
    {.profile = VAProfileHEVCMain, .rtFormat = VA_RT_FORMAT_YUV420, .name = "HEVC Main"},
    {.profile = VAProfileHEVCMain10, .rtFormat = VA_RT_FORMAT_YUV420_10, .name = "HEVC Main 10"},
    {.profile = VAProfileHEVCMain12, .rtFormat = VA_RT_FORMAT_YUV420_12, .name = "HEVC Main 12"},
    // AV1 -- Profile 1 / Profile 2 omitted: non-4:2:0 chroma.
    {.profile = VAProfileAV1Profile0, .rtFormat = VA_RT_FORMAT_YUV420, .name = "AV1 Profile 0"},
    {.profile = VAProfileAV1Profile0, .rtFormat = VA_RT_FORMAT_YUV420_10, .name = "AV1 Profile 0"},
    // VP9 -- Profile 1/3 are non-4:2:0 per spec; omitted.
    {.profile = VAProfileVP9Profile0, .rtFormat = VA_RT_FORMAT_YUV420, .name = "VP9 Profile 0"},
    {.profile = VAProfileVP9Profile2, .rtFormat = VA_RT_FORMAT_YUV420_10, .name = "VP9 Profile 2"},
    // VVC / H.266 -- Main 10 profile decodes both 8-bit and 10-bit per spec.
    {.profile = VAProfileVVCMain10, .rtFormat = VA_RT_FORMAT_YUV420, .name = "VVC / H.266 Main 10"},
    {.profile = VAProfileVVCMain10, .rtFormat = VA_RT_FORMAT_YUV420_10, .name = "VVC / H.266 Main 10"},
});

/// Decode prerequisites of the conversion report, collected by ProbeDecodeProfiles.
struct DecodeSupport {
    bool mpeg2{};    ///< MPEG-2 decodes (the BT.601 SD path)
    bool eightBit{}; ///< Some plugin codec decodes 8-bit 4:2:0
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

/// Fixed-width "Name  (N-bit 4:2:0)" label for one probe row, in a reused buffer: valid until the next call.
[[nodiscard]] auto FormatProbeLabel(const DecodeProbe &row) -> const char * {
    static thread_local std::array<char, 64> buf{};
    (void)std::snprintf(buf.data(), buf.size(), "%-29s (%s)", row.name, RtFormatLabel(row.rtFormat));
    return buf.data();
}

/// True if the driver offers full hardware decode (the VLD entrypoint) for @p profile.
[[nodiscard]] auto SupportsVldEntrypoint(VADisplay display, VAProfile profile) -> bool {
    const int maxEntrypoints = vaMaxNumEntrypoints(display);
    if (maxEntrypoints <= 0) {
        return false;
    }

    std::vector<VAEntrypoint> entrypoints(static_cast<size_t>(maxEntrypoints));
    int entrypointCount = 0;
    if (vaQueryConfigEntrypoints(display, profile, entrypoints.data(), &entrypointCount) != VA_STATUS_SUCCESS) {
        return false;
    }

    // Some drivers report a count larger than the allocated buffer; clamp defensively.
    const auto validCount =
        (entrypointCount > 0) ? std::min(static_cast<size_t>(entrypointCount), entrypoints.size()) : size_t{0};
    const std::span<const VAEntrypoint> valid{entrypoints.data(), validCount};
    return std::ranges::find(valid, VAEntrypointVLD) != valid.end();
}

/// Print the decode matrix (PROBE_DECODE_PROFILES) and return what the conversion report needs.
[[nodiscard]] auto ProbeDecodeProfiles(VADisplay display) -> DecodeSupport {
    std::printf("\n--- Hardware Decode (VLD + required RT format) ---\n");

    const int maxProfiles = vaMaxNumProfiles(display);
    if (maxProfiles <= 0) {
        for (const auto &row : PROBE_DECODE_PROFILES) {
            PrintCapability(FormatProbeLabel(row), false);
        }
        return {};
    }

    std::vector<VAProfile> profileBuf(static_cast<size_t>(maxProfiles));
    int profileCount = 0;
    const bool queryOk = vaQueryConfigProfiles(display, profileBuf.data(), &profileCount) == VA_STATUS_SUCCESS;
    // Some drivers report a count larger than the allocated buffer; clamp defensively.
    const auto validCount =
        (queryOk && profileCount > 0) ? std::min(static_cast<size_t>(profileCount), profileBuf.size()) : size_t{0};
    const std::span<const VAProfile> profiles{profileBuf.data(), validCount};

    DecodeSupport result;
    VAProfile previous = VAProfileNone;
    bool hasProfile = false;
    bool hasVld = false;
    unsigned int formats = 0;
    std::string limits;
    for (const auto &row : PROBE_DECODE_PROFILES) {
        if (row.profile != previous) {
            previous = row.profile;
            hasProfile = std::ranges::find(profiles, row.profile) != profiles.end();
            hasVld = hasProfile && SupportsVldEntrypoint(display, row.profile);
            formats = 0;
            limits.clear();
            std::array<VAConfigAttrib, 3> attrs{{{.type = VAConfigAttribRTFormat, .value = 0},
                                                 {.type = VAConfigAttribMaxPictureWidth, .value = 0},
                                                 {.type = VAConfigAttribMaxPictureHeight, .value = 0}}};
            if (hasVld && vaGetConfigAttributes(display, row.profile, VAEntrypointVLD, attrs.data(),
                                                static_cast<int>(attrs.size())) == VA_STATUS_SUCCESS) {
                const auto &[rt, width, height] = attrs;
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
        // As in ProbeGpuCaps: High 10 / Main 10 decoders count for 8-bit streams too, even without 10-bit surfaces.
        if (row.profile == VAProfileH264High10 || row.profile == VAProfileHEVCMain10) {
            result.eightBit = result.eightBit || (formats & VA_RT_FORMAT_YUV420) != 0;
        }
    }
    return result;
}

// ============================================================================
// === VAAPI SURFACES ===
// ============================================================================

///@{
/// Probe surface size in pixels: small enough to avoid wasting VRAM, large enough that no driver
/// rejects it as below its minimum surface alignment (typically 16 px).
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

/// Run one VPP job from @p input to @p output and wait for it to finish.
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

/// Allocate one surface of exactly @p fourcc into @p surface. A class-only allocation may get another layout
/// (YV12, I010); scale_vaapi and the DRM plane need NV12 / P010 themselves.
[[nodiscard]] auto CreateSurfaceFourcc(VADisplay display, unsigned int rtFormat, uint32_t fourcc, VASurfaceID &surface)
    -> VAStatus {
    VASurfaceAttrib attrib{.type = VASurfaceAttribPixelFormat,
                           .flags = VA_SURFACE_ATTRIB_SETTABLE,
                           .value = {.type = VAGenericValueTypeInteger, .value = {.i = static_cast<int>(fourcc)}}};
    return vaCreateSurfaces(display, rtFormat, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, &surface, 1, &attrib, 1);
}

// ============================================================================
// === VAAPI VIDEO PROCESSING ===
// ============================================================================

/// One row of the VPP filter report.
struct VppFilterRow {
    VAProcFilterType type; ///< Filter asked for
    const char *name;      ///< Report label
};

/// General VPP filter types. Deinterlacing and HDR tone mapping are probed
/// separately because they require capability structs beyond a simple yes/no.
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

/// Listed highest-quality first so the first supported entry is the preferred choice.
constexpr auto PROBE_DEINT_ALGORITHMS = std::to_array<DeintAlgorithmRow>({
    {.type = VAProcDeinterlacingMotionCompensated, .name = "Motion Compensated"},
    {.type = VAProcDeinterlacingMotionAdaptive, .name = "Motion Adaptive"},
    {.type = VAProcDeinterlacingWeave, .name = "Weave"},
    {.type = VAProcDeinterlacingBob, .name = "Bob"},
});

/// Tone-mapping support per direction a broadcast pipeline uses (no broadcast source needs SDR->HDR).
/// PrintColorConversions() reports it next to the decode and surface rows it depends on.
struct HdrToneMapCaps {
    bool toHdr10{}; ///< VA_TONE_MAPPING_HDR_TO_HDR: HDR input (PQ or HLG) re-mastered to HDR10 output
    bool toSdr{};   ///< VA_TONE_MAPPING_HDR_TO_SDR: HDR input rendered down to SDR
};

/// Print the conversion paths the plugin can take with what was probed (10 -> 8 bit, HDR -> SDR, ...).
/// @p converted: the P010 -> NV12 job ran, which every 10-bit path to an SDR output needs; @p widened: the
/// NV12 -> P010 job ran, which the 10-bit output setting needs for 8-bit sources.
auto PrintColorConversions(const DecodeSupport &dec, bool hasP010, bool hasNV12, bool converted, bool widened,
                           const HdrToneMapCaps &toneMap) -> void {
    std::printf("\n--- Color Conversion Paths (GPU prerequisites) ---\n");

    PrintCapability("BT.601 -> BT.709   (MPEG-2 SD)", dec.mpeg2 && hasNV12);
    PrintCapability("BT.709 passthrough  (8-bit HD)", dec.eightBit && hasNV12);
    PrintCapability("BT.2020/P010      (HDR decode)", dec.tenBit && hasP010);
    PrintCapability("P010 -> NV12       (10->8 bit)", dec.tenBit && converted);
    PrintCapability("NV12 -> P010       (8->10 bit)", dec.eightBit && widened);
    // HLG is SDR-compatible by design: an SDR display needs only the downconvert, no tone map.
    PrintCapability("HLG -> SDR    (no TM required)", dec.tenBit && converted);
    // PQ/HDR10: VAProcFilterHighDynamicRangeToneMapping with HDR->SDR, on the same P010 -> NV12 job.
    PrintCapability("PQ/HDR10 -> SDR     (tone map)", dec.tenBit && converted && toneMap.toSdr);
    // HLG for PQ-only sinks: VPP H2H re-masters ARIB STD-B67 input to ST 2084 output with HDR10 metadata attached.
    // Both sides ride P010 (decode surface in, HDR out).
    PrintCapability("HLG -> HDR10    (H2H tone map)", dec.tenBit && hasP010 && toneMap.toHdr10);
}

/// Print which deinterlacers the VPP advertises, best first.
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

/// HDR tone-mapping directions the VPP offers for HDR10 metadata; all false without the filter in @p filters.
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

    // Only HDR10-metadata rows count: both directions need the driver to understand ST 2086 / CTA-861.3 metadata
    // (mastering data on the input for HDR->SDR, metadata attach on the output for HDR->HDR10).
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
// === VAAPI REPORT ===
// ============================================================================

/// The VAAPI half of the report on the open render node @p renderFd; the process exit status.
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
    PrintCapability("Scaling", vppAvailable); // Implicit in any VPP context; no separate capability bit.

    if (!vppAvailable) {
        std::printf("\n  VPP unavailable -- skipping VPP queries.\n");
        vaTerminate(vaDisplay);
        return EXIT_SUCCESS;
    }

    // The NV12 surface is the context's render target and the job's output; the P010 one its input. Two
    // allocations answer the FourCC rows, the class rows and the conversion; a class-only allocation runs
    // only when its FourCC failed.
    VASurfaceID probeSurface = VA_INVALID_SURFACE;
    const bool hasNV12 =
        CreateSurfaceFourcc(vaDisplay, VA_RT_FORMAT_YUV420, VA_FOURCC_NV12, probeSurface) == VA_STATUS_SUCCESS;
    VAStatus targetStatus = VA_STATUS_SUCCESS;
    if (!hasNV12) {
        // The filter queries below need a context, which some 8-bit surface still provides.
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

    // Both surfaces allocating does not prove the driver converts between them, in either direction.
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

    std::array<VAProcFilterType, VAProcFilterCount> filterBuf{};
    auto filterCount = static_cast<unsigned int>(filterBuf.size());
    if (vaQueryVideoProcFilters(vaDisplay, vppContext, filterBuf.data(), &filterCount) != VA_STATUS_SUCCESS) {
        filterCount = 0;
    }

    const auto filters = std::span<const VAProcFilterType>{filterBuf}.first(
        std::min(static_cast<size_t>(filterCount), filterBuf.size()));

    for (const auto &[filterType, filterName] : PROBE_VPP_FILTERS) {
        PrintCapability(filterName, std::ranges::find(filters, filterType) != filters.end());
    }

    const HdrToneMapCaps toneMap = ProbeHdrToneMapping(vaDisplay, vppContext, filters);

    PrintColorConversions(decodeSupport, hasP010, hasNV12, converted, widened, toneMap);
    ProbeDeinterlacing(vaDisplay, vppContext);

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

/// Parse the four-digit hex id that starts [first, last): the value and the pointer past it, or nullopt for any
/// other length.
[[nodiscard]] auto ParseHexPrefix(const char *first, const char *last)
    -> std::optional<std::pair<unsigned, const char *>> {
    unsigned value = 0;
    const auto [ptr, ec] = std::from_chars(first, last, value, 16);
    // pci.ids vendor/device ids are exactly four hex digits; rejecting other lengths stops a class line like "C 00"
    // from being read as vendor 0x000c.
    if (ec != std::errc{} || ptr - first != 4) {
        return std::nullopt;
    }
    return std::make_pair(value, ptr);
}

/// Marketing name for a PCI vendor:device pair from the system pci.ids database (the source lspci uses), such as
/// 1002:1681 -> "Rembrandt [Radeon 680M]". Empty if the file or the entry is absent. Layout: vendor lines start in
/// column 0, device lines are indented one tab, both "<hex-id>  <name>"; entries are sorted by id.
[[nodiscard]] auto LookupPciDeviceName(uint16_t vendorId, uint16_t deviceId) -> std::string {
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
                    break; // sorted file: left our vendor's block without a match -- try the next database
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
        // No match in this database; it may be stale or partial, so fall through to the next path.
    }
    return {};
}

/// Friendly vendor name for the common GPU PCI vendor IDs.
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

/// amdgpu engine-clock (sclk) range from the DPM state table device/pp_dpm_sclk, whose lines read
/// "<idx>: <freq>Mhz [*]". Returns (min, max) in MHz, nullopt if unreadable.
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
        uint64_t mhz = 0; // from_chars stops at the 'M' of "Mhz", so the unit's case is irrelevant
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

/// One i915 GETPARAM integer (such as the EU / subslice topology). nullopt on a non-i915 driver or an unsupported
/// parameter.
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

/// First parsable unsigned value among candidate sysfs paths. Kernels moved the i915 frequency knobs from
/// card<N>/gt_*_freq_mhz to card<N>/gt/gt0/rps_*_freq_mhz, so both layouts are tried in order. from_chars keeps
/// the parse locale-independent.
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

/// Resolve the sysfs class directory (/sys/class/drm/cardN) from a DRM device's libdrm primary-node path --
/// robust across primary/render nodes and symlinks, unlike the opened fd's minor number. Empty if no primary node
/// is advertised.
[[nodiscard]] auto ResolveSysfsCardDir(const ::drmDevice &dev) -> std::string {
    if ((dev.available_nodes & (1 << DRM_NODE_PRIMARY)) == 0 || dev.nodes[DRM_NODE_PRIMARY] == nullptr) {
        return {};
    }
    const std::string nodePath{dev.nodes[DRM_NODE_PRIMARY]};
    const size_t slashPos = nodePath.find_last_of('/');
    return "/sys/class/drm/" + nodePath.substr(slashPos == std::string::npos ? 0 : slashPos + 1);
}

/// Print the PCI identity, execution-unit topology and GPU clock range. PCI fields come from libdrm and work on any
/// PCI GPU; EU/subslice counts need i915 GETPARAM, the clock range i915 or amdgpu sysfs; each is skipped where
/// absent.
auto ProbeGpuHardware(int fd, const char *driverName) -> void {
    std::printf("\n--- GPU Hardware ---\n");

    ::drmDevicePtr rawDev = nullptr;
    std::string cardDir;
    // DRM_DEVICE_GET_PCI_REVISION is required to populate revision_id (left 0xff otherwise).
    if (drmGetDevice2(fd, DRM_DEVICE_GET_PCI_REVISION, &rawDev) == 0 && rawDev != nullptr) {
        std::unique_ptr<::drmDevice, DrmDeviceDeleter> dev{rawDev};
        cardDir = ResolveSysfsCardDir(*dev);
        if (dev->bustype == DRM_BUS_PCI) {
            // libdrm exposes PCI identity/bus through C unions keyed by bustype (checked above).
            const auto *pci = dev->deviceinfo.pci; // NOLINT(cppcoreguidelines-pro-type-union-access)
            const auto *bus = dev->businfo.pci;    // NOLINT(cppcoreguidelines-pro-type-union-access)
            if (pci != nullptr) {
                std::printf("  PCI ID:      %04x:%04x (rev 0x%02x)  %s\n", static_cast<unsigned>(pci->vendor_id),
                            static_cast<unsigned>(pci->device_id), static_cast<unsigned>(pci->revision_id),
                            PciVendorName(pci->vendor_id));
                if (const std::string name = LookupPciDeviceName(pci->vendor_id, pci->device_id); !name.empty()) {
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
            std::printf("  Bus:         non-PCI DRM bus (%d)\n", dev->bustype);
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

    // i915 exposes RPn (min) / RP0 (max) under the card's sysfs node (the path moved across kernels); amdgpu lists
    // DPM states in device/pp_dpm_sclk.
    if (!cardDir.empty()) {
        const std::array<std::string, 2> minPaths{cardDir + "/gt_RPn_freq_mhz", cardDir + "/gt/gt0/rps_RPn_freq_mhz"};
        const std::array<std::string, 2> maxPaths{cardDir + "/gt_RP0_freq_mhz", cardDir + "/gt/gt0/rps_RP0_freq_mhz"};
        if (const auto freqMin = ReadSysfsUint(minPaths), freqMax = ReadSysfsUint(maxPaths); freqMin && freqMax) {
            std::printf("  GPU clock:   %llu - %llu MHz\n", static_cast<unsigned long long>(*freqMin),
                        static_cast<unsigned long long>(*freqMax));
        } else if (const auto amdClock = ReadAmdgpuSclkRange(cardDir); amdClock) {
            std::printf("  GPU clock:   %llu - %llu MHz\n", static_cast<unsigned long long>(amdClock->first),
                        static_cast<unsigned long long>(amdClock->second));
        }
    }
}

// ============================================================================
// === DRM DRIVER CAPS ===
// ============================================================================

/// One row for a driver cap; PRIME gets one row per direction, as import and export are separate bits.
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
    // Harmless: the caps last only for this process's fd, and the plugin sets the same ones.
    PrintCapability(name, drmSetClientCap(fd, cap, 1) == 0);
}

/// Print the driver, the GPU hardware and the device and client caps the plugin relies on; the driver's name.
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

/// What one CRTC drives now, from the driver's debugfs: "max bpc" is only a cap, the kernel lowers the depth on its
/// own when the clock does not fit.
struct KernelLink {
    unsigned bpc{};          ///< Bits per component; 0 = not reported
    std::string colorspace;  ///< amdgpu: color space of the output signal; empty = not reported
    uint32_t crtcId{};       ///< DRM CRTC object ID
    unsigned pipeBpp{};      ///< Intel: pipe bits per pixel, 3x the bpc; 0 = not reported
    bool dither{};           ///< Intel: the pipe dithers its output (i915 does so only at 6 bpc)
    uint32_t portClockKhz{}; ///< HDMI: TMDS character rate; DP: link symbol rate per lane
    unsigned lanes{};        ///< DP lane count; 0 = not reported
};

/// The parsed debugfs report: one entry per CRTC, or why it could not be read.
struct KernelLinks {
    const char *source{};          ///< debugfs file(s) the driver reports in; nullptr = this driver has none
    int error{};                   ///< errno of the failed read; 0 = read
    std::vector<KernelLink> crtcs; ///< Every CRTC the report lists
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

/// Parse i915_display_info (i915 and xe) for the card open on @p fd. debugfs is root-only, so a normal user gets
/// the error back. Blocks start with "[CRTC:<id>:<name>]:"; the pipe line carries "dither=" and "bpp=", the next
/// one "port_clock=" and "lane_count=".
[[nodiscard]] auto ReadIntelLinks(int fd) -> KernelLinks {
    KernelLinks links{.source = "i915_display_info", .error = 0, .crtcs = {}};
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

/// Read amdgpu_current_bpc ("Current: <bpc>") and amdgpu_current_colorspace of every CRTC in @p res. Under Secure
/// Boot the kernel's lockdown refuses these files even to root.
[[nodiscard]] auto ReadAmdgpuLinks(int fd, const drmModeRes &res) -> KernelLinks {
    KernelLinks links{.source = "amdgpu_current_bpc", .error = 0, .crtcs = {}};
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        links.error = errno;
        return links;
    }
    for (int i = 0; i < res.count_crtcs; ++i) {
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
        KernelLink link{.bpc = ParseKeyedUint(line, "Current: ").value_or(0), .colorspace = {}, .crtcId = res.crtcs[i]};
        std::ifstream colorspaceFile(dir + "amdgpu_current_colorspace");
        std::getline(colorspaceFile, link.colorspace);
        links.crtcs.push_back(std::move(link));
    }
    return links;
}

// ============================================================================
// === DISPLAYPORT RECEIVER ===
// ============================================================================

/// What a DisplayPort sink's receiver takes and what the link was trained to, from its DPCD registers.
struct DpReceiver {
    int error{};             ///< errno of the failed read; 0 = read
    bool dsc{};              ///< Decodes Display Stream Compression
    unsigned laneCount{};    ///< Lanes in use; 0 = link off
    double laneGbps{};       ///< Rate per lane in use; 0 = link off or unknown
    double maxLaneGbps{};    ///< Highest rate per lane
    unsigned maxLaneCount{}; ///< Lanes the receiver has
};

/// Net Gbps of @p lanes at @p laneGbps after 8b/10b coding, or 128b/132b with FEC from 10 Gbps up (DP 2.x UHBR).
[[nodiscard]] auto DpNetGbps(unsigned lanes, double laneGbps) -> double {
    return lanes * laneGbps * (laneGbps >= 10.0 ? 0.967 : 0.8);
}

/// Read the DPCD of the receiver behind connector @p name through its AUX device (root only). nullopt without one: not
/// DisplayPort, or a kernel without CONFIG_DRM_DISPLAY_DP_AUX_CHARDEV.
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
    // eDP 1.4 panels list their rates here, ascending and zero-terminated; other sinks leave the table at 0.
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
    // Trained link: LINK_BW_SET is a rate, 0 with an index into the eDP table, or a code of its own for UHBR.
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
    uint64_t value;                                     ///< Current value
    std::string name;                                   ///< Property name, as the kernel spells it
    std::string enumName;                               ///< Name of the current value; empty unless an enum
    std::vector<std::string> enumNames;                 ///< Every value the driver offers; empty unless an enum
    std::optional<std::pair<uint64_t, uint64_t>> range; ///< Driver's bounds of a range property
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
            .value = props->prop_values[i], .name = p->name, .enumName = {}, .enumNames = {}, .range = std::nullopt};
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

/// True if the driver offers value @p name for the enum @p prop; false without that property.
[[nodiscard]] auto OffersValue(const PropEntry *prop, std::string_view name) -> bool {
    return prop != nullptr && std::ranges::find(prop->enumNames, name) != prop->enumNames.end();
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

/// A CTA-861 video format that HDMI 2.0 allows in YCbCr 4:2:0: only 4K at 50 and 60 Hz exceeds its RGB clock.
struct Yuv420Format {
    uint8_t vic;     ///< CTA-861 Video Identification Code
    uint16_t width;  ///< Active pixels per line
    uint16_t height; ///< Active lines
    unsigned hz;     ///< Nominal refresh; 60 covers 59.94 too
    uint16_t htotal; ///< Pixels per line with blanking, which tells the CTA timing from a reduced-blanking one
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
    uint16_t width{};                                    ///< Mode width
    uint16_t height{};                                   ///< Mode height
    std::vector<std::pair<double, std::string>> deep;    ///< Rates at 10 bpc RGB: (Hz, label)
    std::vector<std::pair<double, std::string>> deep420; ///< Rates at 10 bpc YCbCr 4:2:0 only: (Hz, label)
    std::vector<std::pair<double, std::string>> shallow; ///< Rates at 8 bpc: (Hz, label)
    uint32_t shallowClockKhz{};                          ///< Highest pixel clock among the 8 bpc rates
};

/// What the sink advertises in its EDID: the fields behind the plugin's HDR and 10-bit decisions (mirrors
/// src/caps.cpp), and luminance, dynamic HDR, VRR and link fields for the operator alone.
struct SinkHdrCaps {
    bool eotfSdr{};        ///< HDR Static Metadata EOTF bit 0 (traditional gamma SDR)
    bool eotfHdrGamma{};   ///< EOTF bit 1 (traditional gamma HDR)
    bool hdr10Pq{};        ///< EOTF bit 2 (SMPTE ST 2084 / PQ -> HDR10)
    bool hlg{};            ///< EOTF bit 3 (ARIB STD-B67 / HLG)
    bool bt2020Ycc{};      ///< Colorimetry bit 6 (BT.2020 Y'CbCr)
    bool bt2020Rgb{};      ///< Colorimetry bit 7 (BT.2020 RGB)
    bool hdr10Plus{};      ///< HDR Dynamic Metadata type 4 or the HDR10+ VSVDB (SMPTE ST 2094-40)
    bool dynMetaType1{};   ///< HDR Dynamic Metadata type 1 (SMPTE ST 2094-10; Dolby Vision / SL-HDR2 carrier)
    bool slHdr1{};         ///< HDR Dynamic Metadata type 2, bit 4: SL-HDR1 (ETSI TS 103 433-1)
    bool slHdr2{};         ///< HDR Dynamic Metadata type 2, bit 5: SL-HDR2 (ETSI TS 103 433-2)
    bool slHdr3{};         ///< HDR Dynamic Metadata type 2, bit 6: SL-HDR3 (ETSI TS 103 433-3)
    bool dolbyVision{};    ///< Vendor-Specific Video Data Block carries the Dolby OUI (00-D0-46)
    uint8_t dvBlockVer{};  ///< Dolby VSVDB layout version 0..2 -- a block format, not the DV generation
    uint8_t vrrMin{};      ///< HF-VSDB / HF-SCDB VRRmin in Hz; 0 = HDMI game-VRR not advertised
    uint16_t vrrMax{};     ///< HF-VSDB / HF-SCDB VRRmax in Hz (10-bit field)
    uint8_t fsMin{};       ///< AMD FreeSync VSDB minimum refresh in Hz; 0 = block absent
    uint8_t fsMax{};       ///< AMD FreeSync VSDB maximum refresh in Hz
    uint16_t rangeMinHz{}; ///< Base-block range-limits descriptor min vertical rate (offset applied)
    uint16_t rangeMaxHz{}; ///< Base-block range-limits descriptor max vertical rate (offset applied)
    bool continuousFreq{}; ///< Base-block feature bit 0: display supports continuous frequencies
    bool hasLuminance{};   ///< The HDR Static Metadata block carried the optional luminance bytes
    uint8_t maxLumaCode{}; ///< Desired content max luminance (CTA code; nits = 50 * 2^(code/32))
    // --- link: deep color and clock limits ---
    bool hdmiVsdb{};                     ///< HDMI VSDB present: an HDMI sink, whose deep color its VSDB states
    bool dc30{};                         ///< HDMI VSDB DC_30bit: 10 bpc RGB
    bool dc36{};                         ///< HDMI VSDB DC_36bit: 12 bpc RGB
    bool dc48{};                         ///< HDMI VSDB DC_48bit: 16 bpc RGB
    bool dcY444{};                       ///< HDMI VSDB DC_Y444: the deep color depths in YCbCr 4:4:4 too
    uint32_t hdmiTmdsKhz{};              ///< HDMI VSDB Max_TMDS_Clock; 0 = not declared
    bool hdmiForum{};                    ///< HDMI Forum HF-VSDB or HF-SCDB present (an HDMI 2.x sink)
    uint32_t forumTmdsKhz{};             ///< HF-VSDB / HF-SCDB Max_TMDS_Character_Rate; 0 = nothing above 340 MHz
    bool scdc{};                         ///< HF-VSDB SCDC_Present: TMDS scrambling, which rates above 340 MHz need
    uint8_t maxFrl{};                    ///< HF-VSDB Max_FRL_Rate code; 0 = TMDS only, no HDMI 2.1 FRL
    bool dc30Yuv420{};                   ///< HF-VSDB DC_30bit_420: 10 bpc in YCbCr 4:2:0
    bool dc36Yuv420{};                   ///< HF-VSDB DC_36bit_420: 12 bpc in YCbCr 4:2:0
    bool dc48Yuv420{};                   ///< HF-VSDB DC_48bit_420: 16 bpc in YCbCr 4:2:0
    bool yuv422{};                       ///< Takes YCbCr 4:2:2 (CTA extension header or EDID 1.4 features)
    bool yuv444{};                       ///< Takes YCbCr 4:4:4 (CTA extension header or EDID 1.4 features)
    std::vector<uint8_t> vics;           ///< Video Data Block formats, in order: the Capability Map indexes them
    std::vector<uint8_t> yuv420Vics;     ///< Formats the sink takes in YCbCr 4:2:0
    std::vector<uint8_t> yuv420OnlyVics; ///< Those of them it takes in no other format
    std::vector<uint8_t> yuv420Map;      ///< Capability Map bits over vics; resolved once every block is read
    bool yuv420MapAll{};                 ///< A Capability Map without bits: every format of vics
    uint8_t edidDepthBpc{}; ///< EDID 1.4 digital color depth in bpc (the DP sink's statement); 0 = undefined
};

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

/// Desired-content-luminance EDID code -> cd/m^2 (CTA-861-G sec.7.5.13).
[[nodiscard]] auto LuminanceCodeToNits(uint8_t code) -> double { return 50.0 * std::pow(2.0, code / 32.0); }

/// Refresh rate of @p mode in Hz from its timings, as the kernel's drm_mode_vrefresh() (field rate when interlaced),
/// so 59.940 Hz does not read as 60.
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

/// Parse one 128-byte CTA-861 extension block (tag 0x02), ORing into @p caps so multiple extension blocks
/// accumulate. Mirrors src/caps.cpp ParseCtaExtension() plus the dynamic-HDR, VRR and luminance fields.
auto ParseCtaExtension(std::span<const uint8_t> ext, SinkHdrCaps &caps) -> void {
    if (ext.size() != EDID_BLOCK_BYTES || ext[0] != 0x02) {
        return;
    }
    const size_t dtdOffset = ext[2];
    const size_t dataBlockEnd = (dtdOffset == 0) ? EDID_CHECKSUM_OFFSET : dtdOffset;
    // Up to the checksum byte, which is not a block header.
    if (dataBlockEnd < 4 || dataBlockEnd > EDID_CHECKSUM_OFFSET) {
        return;
    }
    caps.yuv444 = caps.yuv444 || (ext[3] & 0x20U) != 0;
    caps.yuv422 = caps.yuv422 || (ext[3] & 0x10U) != 0;
    // SVD codes 129..192 are 1..64 with the "native" flag (CTA-861-G sec.7.5.1).
    const auto toVic = [](uint8_t svd) -> uint8_t { return svd >= 129 && svd <= 192 ? svd & 0x7FU : svd; };
    size_t offset = 4;
    while (offset < dataBlockEnd) {
        const uint8_t header = ext[offset];
        const uint8_t blockTag = header >> 5;
        const uint8_t payloadLen = header & 0x1F;
        // Bound payloads by the checksum byte, not the DTD offset: some panels declare a DTD offset inside the last
        // data block (an AUO eDP panel's FreeSync VSDB overruns it by 3 bytes; amdgpu and edid-decode tolerate the
        // same bug). Headers still stop at the DTD offset via the loop condition.
        if (offset + 1 + payloadLen > EDID_CHECKSUM_OFFSET) {
            break;
        }
        const std::span<const uint8_t> payload = ext.subspan(offset + 1, payloadLen);
        if (blockTag == 7 && !payload.empty()) { // Extended Tag block; payload[0] = extended tag
            const uint8_t extTag = payload[0];
            if (extTag == 0x06 && payload.size() >= 2) { // HDR Static Metadata (sec.7.5.13)
                caps.eotfSdr = caps.eotfSdr || (payload[1] & (1U << 0)) != 0;
                caps.eotfHdrGamma = caps.eotfHdrGamma || (payload[1] & (1U << 1)) != 0;
                caps.hdr10Pq = caps.hdr10Pq || (payload[1] & (1U << 2)) != 0;
                caps.hlg = caps.hlg || (payload[1] & (1U << 3)) != 0;
                if (payload.size() >= 4) { // optional: [2]=descriptor, [3]=max luminance
                    caps.hasLuminance = true;
                    caps.maxLumaCode = payload[3];
                }
            } else if (extTag == 0x05 && payload.size() >= 2) { // Colorimetry (sec.7.5.6)
                caps.bt2020Ycc = caps.bt2020Ycc || (payload[1] & (1U << 6)) != 0;
                caps.bt2020Rgb = caps.bt2020Rgb || (payload[1] & (1U << 7)) != 0;
            } else if (extTag == 0x07 && payload.size() >= 3) { // HDR Dynamic Metadata (sec.7.5.14)
                // Sub-blocks are (length, type-LSB, type-MSB, data...). Type 1 = SMPTE ST 2094-10, type 2 = ETSI
                // TS 103 433 (SL-HDR), type 4 = SMPTE ST 2094-40 (HDR10+).
                size_t p = 1;
                while (p + 2 < payload.size()) {
                    const uint8_t subLen = payload[p];
                    // Shorter than its two type bytes: the type would be read from the next sub-block.
                    if (subLen < 2 || p + 1 + subLen > payload.size()) {
                        break;
                    }
                    const uint16_t type =
                        static_cast<uint16_t>(payload[p + 1]) | (static_cast<uint16_t>(payload[p + 2]) << 8U);
                    caps.dynMetaType1 = caps.dynMetaType1 || type == 0x0001;
                    caps.hdr10Plus = caps.hdr10Plus || type == 0x0004;
                    if (type == 0x0002 && subLen > 2) {
                        // First data byte: low nibble = sub-block version, bits 4/5/6 = SL-HDR1/2/3 (version 1+).
                        const uint8_t flags = payload[p + 3];
                        if ((flags & 0x0FU) >= 1) {
                            caps.slHdr1 = caps.slHdr1 || (flags & (1U << 4)) != 0;
                            caps.slHdr2 = caps.slHdr2 || (flags & (1U << 5)) != 0;
                            caps.slHdr3 = caps.slHdr3 || (flags & (1U << 6)) != 0;
                        }
                    }
                    p += 1 + subLen;
                }
            } else if (extTag == 0x01 && payload.size() >= 5 && payload[1] == 0x8B && payload[2] == 0x84 &&
                       payload[3] == 0x90) {
                // HDR10+ Vendor-Specific Video Data Block (OUI 90-84-8B, then the application version byte):
                // how HDR10+ sinks that list no dynamic metadata type 4 advertise it.
                caps.hdr10Plus = true;
            } else if (extTag == 0x01 && payload.size() >= 4 && payload[1] == 0x46 && payload[2] == 0xD0 &&
                       payload[3] == 0x00) {
                // Vendor-Specific Video Data Block. IEEE OUI stored LSB-first; Dolby = 00-D0-46 -> bytes 46 D0 00.
                caps.dolbyVision = true;
                if (payload.size() >= 5) { // first data byte: bits 7..5 = VSVDB layout version
                    caps.dvBlockVer = static_cast<uint8_t>((payload[4] >> 5U) & 0x07U);
                }
            } else if (extTag == 0x0E) { // YCbCr 4:2:0 Video Data Block (sec.7.5.10)
                std::ranges::transform(payload.subspan(1), std::back_inserter(caps.yuv420OnlyVics), toVic);
            } else if (extTag == 0x0F) { // YCbCr 4:2:0 Capability Map (sec.7.5.11)
                caps.yuv420MapAll = caps.yuv420MapAll || payload.size() == 1;
                caps.yuv420Map.insert(caps.yuv420Map.end(), payload.begin() + 1, payload.end());
            }
        } else if (blockTag == 2) { // Video Data Block (sec.7.5.1)
            std::ranges::transform(payload, std::back_inserter(caps.vics), toVic);
        }
        // The HDMI Forum VSDB (OUI C4-5D-D8 LSB-first) and the Sink Capability Data Block (extended tag 0x79, two
        // reserved bytes) share their fields after a 3-byte prefix (HDMI 2.1 sec.10.3.2): [4] = Max_TMDS_Character
        // _Rate / 5 MHz, [5] bit 7 = SCDC_Present, [6] bits 7:4 = Max_FRL_Rate, bits 2:0 = DC_48/36/30bit_420,
        // [8] bits 5:0 = VRRmin, bits 7:6 = VRRmax[9:8], [9] = VRRmax[7:0]; both VRR fields zero = no VRR.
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
            caps.vrrMin = static_cast<uint8_t>(payload[8] & 0x3FU);
            caps.vrrMax = static_cast<uint16_t>(((payload[8] & 0xC0U) << 2U) | payload[9]);
        } else if (blockTag == 3 && payload.size() >= 7 && payload[0] == 0x1A && payload[1] == 0 && payload[2] == 0) {
            // AMD FreeSync VSDB (OUI 00-00-1A LSB-first): payload[3] = version, payload[5]/[6] = min/max refresh in
            // Hz -- how FreeSync TVs and DP/eDP panels advertise VRR.
            caps.fsMin = payload[5];
            caps.fsMax = payload[6];
        } else if (blockTag == 3 && payload.size() >= 3 && payload[0] == 0x03 && payload[1] == 0x0C &&
                   payload[2] == 0x00) {
            // HDMI VSDB (OUI 00-0C-03 LSB-first, HDMI 1.4b sec.8.3.2): [3..4] = physical address, [5] bits 6..3 =
            // DC_48bit / DC_36bit / DC_30bit / DC_Y444, [6] = Max_TMDS_Clock / 5 MHz.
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
        offset += 1 + payloadLen;
    }
}

/// Parse the EDID base block for the VRR-relevant bits -- the continuous-frequency feature flag and the range-limits
/// descriptor's vertical rate span (VESA EDID 1.4 sec.3.10.3.3); on DP/eDP the kernel folds exactly these into the
/// connector's vrr_capable property -- and for the EDID 1.4 color depth (sec.3.6.1).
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
    caps.continuousFreq = (base[kFeatureOffset] & 0x01U) != 0;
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

/// Read and parse a connector's EDID blob into @p caps. Returns false if no usable EDID was found.
[[nodiscard]] auto ParseConnectorEdid(int fd, const std::vector<PropEntry> &props, SinkHdrCaps &caps) -> bool {
    const PropEntry *edidProp = FindProp(props, "EDID");
    if (edidProp == nullptr || edidProp->value == 0) {
        return false;
    }
    const std::unique_ptr<drmModePropertyBlobRes, DrmBlobDeleter> blob{
        drmModeGetPropertyBlob(fd, static_cast<uint32_t>(edidProp->value))};
    if (!blob || blob->data == nullptr || blob->length < EDID_BLOCK_BYTES) {
        return false;
    }
    const std::span<const uint8_t> edid{static_cast<const uint8_t *>(blob->data), blob->length};
    ParseEdidBaseBlock(edid.first(EDID_BLOCK_BYTES), caps);
    const size_t extCount = edid[EDID_EXTENSION_COUNT_OFFSET];
    for (size_t i = 0; i < extCount; ++i) {
        const size_t extOffset = EDID_BLOCK_BYTES * (i + 1);
        if (extOffset + EDID_BLOCK_BYTES > edid.size()) {
            break;
        }
        ParseCtaExtension(edid.subspan(extOffset, EDID_BLOCK_BYTES), caps);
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

/// The sink takes 10 bpc RGB: its HDMI VSDB says DC_30bit, or a sink without one (DisplayPort) states an EDID 1.4
/// depth of 10 bpc or more. As DisplayCaps::sinkDeepColor30 in src/caps.cpp.
[[nodiscard]] auto SinkTakes10Bpc(const SinkHdrCaps &caps) -> bool {
    return caps.hdmiVsdb ? caps.dc30 : caps.edidDepthBpc >= 10;
}

/// Highest TMDS clock any HDMI block declares; 0 = none (no limit known). As DisplayCaps::sinkMaxTmdsKhz.
[[nodiscard]] auto SinkTmdsLimitKhz(const SinkHdrCaps &caps) -> uint32_t {
    return std::max(caps.hdmiTmdsKhz, caps.forumTmdsKhz);
}

/// True if @p mode is one of the YCbCr 4:2:0 formats @p vics.
[[nodiscard]] auto IsYuv420Mode(std::span<const uint8_t> vics, const drmModeModeInfo &mode) -> bool {
    return std::ranges::any_of(CEA_YUV420_FORMATS, [&](const Yuv420Format &format) -> bool {
        return format.width == mode.hdisplay && format.height == mode.vdisplay && format.htotal == mode.htotal &&
               std::abs(ModeRefreshHz(mode) - format.hz) < 0.1 && std::ranges::find(vics, format.vic) != vics.end();
    });
}

/// Print, per resolution, the link of each mode once HDR or 10-bit output asks for 10 bpc. Mirrors
/// DisplayCaps::SelectDeepLink() in src/caps.cpp; a mode the sink takes only in 4:2:0 gets it from any driver unasked.
/// The source port's own limit is missing, as no driver exposes it. No table for a DisplayPort sink, where lanes and
/// rate decide. @p dithers: the driver dithers to 8 bpc instead of cutting the bits.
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
    } else if (!SinkTakes10Bpc(sink) && !sink.dc30Yuv420) {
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
    const bool canAsk420 = OffersValue(colorFormat, "YUV 4:2:0");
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
            row = &rows.emplace_back(ResolutionDepths{.width = mode.hdisplay,
                                                      .height = mode.vdisplay,
                                                      .deep = {},
                                                      .deep420 = {},
                                                      .shallow = {},
                                                      .shallowClockKhz = 0});
        }
        const uint64_t deepClockKhz = (static_cast<uint64_t>(mode.clock) * 10U) / 8U;
        const bool only420 = IsYuv420Mode(sink.yuv420OnlyVics, mode);
        const bool deep = !only420 && SinkTakes10Bpc(sink) && (limitKhz == 0 || deepClockKhz <= limitKhz);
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

/// Print the HDR and VRR half of what the sink's EDID advertises (see SinkHdrCaps).
auto PrintSinkHdrCaps(const SinkHdrCaps &caps) -> void {
    const auto yn = [](bool b) -> const char * { return b ? "yes" : "no"; };
    std::printf("    Sink HDR (EDID CTA-861):\n");
    std::printf("      HDR10 / PQ (ST 2084)    %s\n", yn(caps.hdr10Pq));
    std::printf("      HLG (ARIB STD-B67)      %s\n", yn(caps.hlg));
    std::printf("      BT.2020 Y'CbCr          %s\n", yn(caps.bt2020Ycc));
    std::printf("      BT.2020 RGB             %s\n", yn(caps.bt2020Rgb));
    std::printf("      HDR10+ (ST 2094-40)     %s\n", yn(caps.hdr10Plus));
    std::printf("      SL-HDR1 (TS 103 433-1)  %s\n", yn(caps.slHdr1));
    std::printf("      SL-HDR2 (TS 103 433-2)  %s\n", yn(caps.slHdr2));
    std::printf("      SL-HDR3 (TS 103 433-3)  %s\n", yn(caps.slHdr3));
    std::printf("      ST 2094-10 dyn. meta    %s\n", yn(caps.dynMetaType1));
    if (caps.hasLuminance) {
        std::printf("      desired max luminance   ~%.0f cd/m^2 (code %u)\n", LuminanceCodeToNits(caps.maxLumaCode),
                    caps.maxLumaCode);
    }
    // DV is sink capability only. The version is the EDID block layout (0..2), not the Dolby Vision generation:
    // "Dolby Vision 2" has no published EDID signaling, so it cannot be detected here.
    if (caps.dolbyVision) {
        std::printf("      Dolby Vision (sink)     yes (VSVDB v%u)\n", caps.dvBlockVer);
    } else {
        std::printf("      Dolby Vision (sink)     no\n");
    }
    // Sinks signal VRR three ways: HDMI 2.1 game-VRR (HF-VSDB), AMD FreeSync (AMD VSDB; FreeSync TVs and DP/eDP
    // panels), and the VESA range-limits descriptor with the continuous-frequency flag (vrr_capable on DP/eDP).
    std::printf("    Sink VRR (EDID):\n");
    const auto printRange = [](const char *label, unsigned int lo, unsigned int hi) -> void {
        if (lo != 0 && hi != 0) {
            std::printf("      %-24s%u-%u Hz\n", label, lo, hi);
        } else {
            std::printf("      %-24s(not advertised)\n", label);
        }
    };
    printRange("HDMI 2.1 game-VRR", caps.vrrMin, caps.vrrMax);
    printRange("AMD FreeSync", caps.fsMin, caps.fsMax);
    if (caps.rangeMinHz != 0 && caps.rangeMaxHz != 0) {
        std::printf("      %-24s%u-%u Hz (%s)\n", "VESA range limits", caps.rangeMinHz, caps.rangeMaxHz,
                    caps.continuousFreq ? "continuous frequency" : "fixed modes only");
    } else {
        std::printf("      %-24s(no range descriptor)\n", "VESA range limits");
    }
}

/// Print the link half of the sink's EDID: the deep color depths it takes and the clock it can carry.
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

/// Kernel-style name of @p connector ("HDMI-A-1", "DP-2"), as the plugin's -c takes it.
[[nodiscard]] auto ConnectorName(const drmModeConnector &connector) -> std::string {
    const char *const typeName = drmModeGetConnectorTypeName(connector.connector_type);
    return std::format("{}-{}", typeName != nullptr ? typeName : "Unknown", connector.connector_type_id);
}

/// Print what @p links tells about the link @p crtcId drives now. @p connectorType: Intel's port clock is the TMDS rate
/// on HDMI, but the rate per lane on DP.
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

/// One mode as "WxH{p,i}@Hz", without a newline (rate: ModeRefreshHz()), and its pixel clock.
auto PrintMode(const char *label, const drmModeModeInfo &mode) -> void {
    const bool interlaced = (mode.flags & DRM_MODE_FLAG_INTERLACE) != 0;
    std::printf("    %-26s%ux%u%s", label, mode.hdisplay, mode.vdisplay, interlaced ? "i" : "p");
    if (mode.htotal != 0 && mode.vtotal != 0 && mode.clock != 0) {
        std::printf("@%.3f Hz, %.2f MHz", ModeRefreshHz(mode), mode.clock / 1000.0);
    } else if (mode.vrefresh != 0) {
        std::printf("@%u Hz", mode.vrefresh);
    }
}

/// Print the color tables another program left on the CRTC with properties @p props. The plugin removes them, as a
/// console's gamma table cuts 10-bit output to 8 bits on Intel and turns video green on AMD.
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

/// Print the mode the connector scans out now: the connector carries only its mode *list*, the live mode is on the
/// CRTC behind its active encoder.
auto PrintCurrentConnectorMode(int fd, const drmModeConnector *c, const KernelLinks &links) -> void {
    uint32_t crtcId = 0;
    if (c->encoder_id != 0) {
        if (drmModeEncoder *enc = drmModeGetEncoder(fd, c->encoder_id); enc != nullptr) {
            crtcId = enc->crtc_id;
            drmModeFreeEncoder(enc);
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
    // Live VRR state of that CRTC; meaningful only when vrr_capable says the sink and driver can do it.
    const auto crtcProps = LoadObjectProps(fd, crtcId, DRM_MODE_OBJECT_CRTC);
    if (const auto *p = FindProp(crtcProps, "VRR_ENABLED"); p != nullptr) {
        std::printf("    VRR_ENABLED (crtc)        %s\n", p->value != 0 ? "on" : "off");
    }
    PrintColorTables(fd, crtcProps);
}

/// Print what the DisplayPort receiver of connector @p c takes and the link it was trained to (see DpReceiver).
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

/// Print each connected connector and count the others; a non-empty @p wanted limits the report to the connector of
/// that name, false if it is not connected here. @p links: what the CRTCs drive now. @p dithers: see
/// PrintLinkDepthByMode().
[[nodiscard]] auto ProbeDrmConnectors(int fd, const drmModeRes *res, const KernelLinks &links, bool dithers,
                                      const std::string &wanted) -> bool {
    std::printf("\n--- DRM Connectors ---\n");
    uint32_t disconnected = 0;
    bool found = wanted.empty();
    for (int i = 0; i < res->count_connectors; ++i) {
        drmModeConnector *c = drmModeGetConnector(fd, res->connectors[i]);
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
        PrintCurrentConnectorMode(fd, c, links);
        const auto props = LoadObjectProps(fd, c->connector_id, DRM_MODE_OBJECT_CONNECTOR);
        std::printf("    HDR_OUTPUT_METADATA       %s\n",
                    FindProp(props, "HDR_OUTPUT_METADATA") != nullptr ? "yes" : "no");
        // The property is a cap the plugin requests; the link may still run below it.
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
                        YesNo(OffersValue(p, "BT2020_YCC") || OffersValue(p, "BT2020_RGB")));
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
        // Kernel-side VRR verdict: the driver folds the sink's EDID signaling (HDMI HF-VSDB game-VRR, DP
        // Adaptive-Sync range) and its own scanout support into this property.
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
    // Laptops wire some sockets to a second GPU, so the display may be missing here for that reason alone.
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

/// The facts about one plane that decide the plugin's video and OSD plane choice.
struct PlaneSummary {
    uint32_t id;               ///< DRM plane object ID
    uint64_t type;             ///< DRM_PLANE_TYPE_* or ~0 if absent
    uint32_t possibleCrtcs;    ///< Bitmask of CRTC indices (into drmModeRes::crtcs) the plane can attach to
    bool hasNV12;              ///< accepts NV12 (8-bit video scanout, Gen9.5+)
    bool hasP010;              ///< accepts P010 (10-bit / HDR scanout, Gen12+)
    bool hasARGB8888;          ///< accepts ARGB8888 (OSD candidate)
    bool hasBt2020;            ///< COLOR_ENCODING offers BT.2020 YCbCr, which HDR video needs
    uint32_t activeCrtc;       ///< CRTC ID the plane is bound to, 0 if idle
    std::string colorEncoding; ///< Current COLOR_ENCODING name, empty if the property is absent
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

/// Collapse one plane's IN_FORMATS / properties to a few yes/no flags.
[[nodiscard]] auto SummarizePlane(int fd, const drmModePlane *plane, const std::vector<PropEntry> &props)
    -> PlaneSummary {
    PlaneSummary s{
        .id = plane->plane_id,
        .type = ~uint64_t{0},
        .possibleCrtcs = plane->possible_crtcs,
        .hasNV12 = false,
        .hasP010 = false,
        .hasARGB8888 = false,
        .hasBt2020 = false,
        .activeCrtc = plane->crtc_id,
        .colorEncoding = {},
    };
    if (const auto *p = FindProp(props, "type"); p != nullptr) {
        s.type = p->value;
    }
    if (const auto *p = FindProp(props, "COLOR_ENCODING"); p != nullptr) {
        s.colorEncoding = PropValueLabel(*p);
        s.hasBt2020 = OffersValue(p, "ITU-R BT.2020 YCbCr");
    }

    // Prefer IN_FORMATS (modifier-aware), fall back to the raw format list.
    const auto *inFormats = FindProp(props, "IN_FORMATS");
    drmModePropertyBlobRes *blob =
        (inFormats != nullptr) ? drmModeGetPropertyBlob(fd, static_cast<uint32_t>(inFormats->value)) : nullptr;
    std::span<const uint32_t> formats;
    // Bounds-check the blob before spanning it, so a malformed or future-ABI blob cannot cause an out-of-bounds
    // read; any failure falls back to plane->formats.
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

/// Print plane counts, then per plane its video/OSD formats, the CRTCs it can use and the one it is on.
auto ProbeDrmPlanes(int fd, const drmModeRes &res) -> void {
    std::printf("\n--- DRM Planes ---\n");
    drmModePlaneRes *planeRes = drmModeGetPlaneResources(fd);
    if (planeRes == nullptr) {
        std::printf("  (drmModeGetPlaneResources failed -- ensure UNIVERSAL_PLANES is set)\n");
        return;
    }

    std::vector<PlaneSummary> all;
    all.reserve(planeRes->count_planes);
    for (uint32_t i = 0; i < planeRes->count_planes; ++i) {
        drmModePlane *plane = drmModeGetPlane(fd, planeRes->planes[i]);
        if (plane == nullptr) {
            continue;
        }
        const auto props = LoadObjectProps(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE);
        all.push_back(SummarizePlane(fd, plane, props));
        drmModeFreePlane(plane);
    }

    uint32_t nPrim = 0;
    uint32_t nOver = 0;
    uint32_t nCurs = 0;
    uint32_t nNV12 = 0;
    uint32_t nP010 = 0;
    uint32_t nOsd = 0;
    for (const auto &s : all) {
        if (s.type == DRM_PLANE_TYPE_PRIMARY) {
            ++nPrim;
        } else if (s.type == DRM_PLANE_TYPE_OVERLAY) {
            ++nOver;
        } else if (s.type == DRM_PLANE_TYPE_CURSOR) {
            ++nCurs;
        }
        if (s.hasNV12) {
            ++nNV12;
        }
        if (s.hasP010) {
            ++nP010;
        }
        if (s.hasARGB8888) {
            ++nOsd;
        }
    }
    std::printf("  Total: %u planes  (PRIMARY=%u OVERLAY=%u CURSOR=%u)\n", planeRes->count_planes, nPrim, nOver, nCurs);
    std::printf("  NV12     planes (8-bit video):  %u\n", nNV12);
    std::printf("  P010     planes (10-bit / HDR): %u\n", nP010);
    std::printf("  ARGB8888 planes (OSD):          %u\n", nOsd);

    // Per plane, as the counts above do not say which CRTC (output) a video-capable plane serves.
    // COLOR_ENCODING is shown, not judged: the plugin sets BT.2020 itself for HDR, and its first frame
    // overwrites whatever value another client left.
    const auto crtcIds = std::span{res.crtcs, static_cast<size_t>(std::clamp(res.count_crtcs, 0, 32))};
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

    drmModeFreePlaneResources(planeRes);
}

// ============================================================================
// === DRM REPORT ===
// ============================================================================

/// The DRM half of the report for @p fd (opened from @p devicePath): driver, resources, connectors (only @p connector
/// unless empty), planes. False when the node offers no KMS resources or that connector has no display.
[[nodiscard]] auto ProbeDrm(int fd, const char *devicePath, const std::string &connector) -> bool {
    std::printf("\n================================================\n"
                "DRM Capability Trace (%s)\n"
                "================================================\n",
                devicePath);
    const std::string driver = ProbeDrmDeviceCaps(fd);
    const bool amdgpu = driver == "amdgpu";
    drmModeRes *res = drmModeGetResources(fd);
    if (res == nullptr) {
        std::printf("\n  (drmModeGetResources failed -- not a KMS device?)\n");
        return false;
    }
    std::printf("\n--- DRM Resources ---\n");
    std::printf("  CRTCs: %d  Connectors: %d  Encoders: %d\n", res->count_crtcs, res->count_connectors,
                res->count_encoders);
    // amdgpu tries HDMI 2.1 FRL only on request; the other drivers do not say.
    const std::array<std::string, 1> featureMaskPath{"/sys/module/amdgpu/parameters/dcfeaturemask"};
    if (const auto mask = ReadSysfsUint(featureMaskPath); amdgpu && mask) {
        constexpr uint64_t kFrlMask = 0x400; // DC_FRL_MASK
        std::printf("  HDMI 2.1 FRL output: %s (bit 0x400 of amdgpu.dcfeaturemask, kernel 7.2+)\n",
                    (*mask & kFrlMask) != 0 ? "allowed, if the port's VBIOS entry has it" : "off");
    }
    KernelLinks links;
    if (amdgpu) {
        links = ReadAmdgpuLinks(fd, *res);
    } else if (driver == "i915" || driver == "xe") {
        links = ReadIntelLinks(fd);
    }
    const bool found = ProbeDrmConnectors(fd, res, links, amdgpu, connector);
    ProbeDrmPlanes(fd, *res);
    drmModeFreeResources(res);
    return found;
}

// ============================================================================
// === DEVICE NODES ===
// ============================================================================

/// Open @p path read-write; on failure report why, with the group hint only for a permission error.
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

/// The card the plugin opens without -d (cVaapiVideoPlugin::ResolveDrmDevice): card0 when accessible, else the
/// first primary node libdrm enumerates. Skipping an inaccessible one would probe a card the plugin never uses
/// and hide the permission error. Empty when there is none.
[[nodiscard]] auto ResolveDefaultCard() -> std::string {
    if (access("/dev/dri/card0", R_OK | W_OK) == 0) {
        return "/dev/dri/card0";
    }
    std::array<drmDevicePtr, 64> devices{};
    const int count = drmGetDevices2(0, devices.data(), static_cast<int>(devices.size()));
    if (count <= 0) {
        return {};
    }
    // Clamp defensively, as for the VA counts: the walk and the free must stay inside the array.
    const auto filled = std::span{devices}.first(std::min(static_cast<size_t>(count), devices.size()));
    std::string path;
    for (const auto *dev : filled) {
        if (dev != nullptr && (dev->available_nodes & (1 << DRM_NODE_PRIMARY)) != 0 &&
            dev->nodes[DRM_NODE_PRIMARY] != nullptr) {
            path = dev->nodes[DRM_NODE_PRIMARY];
            break;
        }
    }
    drmFreeDevices(filled.data(), static_cast<int>(filled.size()));
    return path;
}

/// Render node of the card behind @p drmFd, which VAAPI opens like the plugin does; empty if there is none.
[[nodiscard]] auto ResolveRenderNode(int drmFd) -> std::string {
    ::drmDevicePtr rawDev = nullptr;
    if (drmGetDevice2(drmFd, 0, &rawDev) != 0 || !rawDev) {
        return {};
    }
    std::unique_ptr<::drmDevice, DrmDeviceDeleter> dev{rawDev};

    if (!(dev->available_nodes & (1 << DRM_NODE_RENDER)) || !dev->nodes[DRM_NODE_RENDER]) {
        return {};
    }
    return dev->nodes[DRM_NODE_RENDER];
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

/// The command line.
struct Arguments {
    std::string connector; ///< Report only this connector (kernel-style name); empty = all
    bool help{};           ///< -h given
    std::string node;      ///< Primary or render node; empty = pick one
};

/// Parse the command line; nullopt when it is wrong.
[[nodiscard]] auto ParseArguments(int argc, char *const *argv) -> std::optional<Arguments> {
    static constexpr std::array<option, 3> kOptions{{
        {.name = "connector", .has_arg = required_argument, .flag = nullptr, .val = 'c'},
        {.name = "help", .has_arg = no_argument, .flag = nullptr, .val = 'h'},
        {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0},
    }};
    Arguments arguments;
    int opt = 0;
    while ((opt = getopt_long(argc, argv, "c:h", kOptions.data(), nullptr)) != -1) {
        if (opt == 'c') {
            arguments.connector = optarg;
        } else if (opt == 'h') {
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
    // The card stays open: a VAAPI failure must not hide the KMS half, which explains many of them.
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
