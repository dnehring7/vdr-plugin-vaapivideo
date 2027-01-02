// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file vaapivideo-probe.cpp
 * @brief Standalone VAAPI capability prober for vdr-plugin-vaapivideo.
 *
 * Mirrors the plugin's probe matrix (src/caps.cpp ProbeGpuCaps, src/stream.cpp STREAM_VIDEO_BACKEND_TABLE), so an
 * operator can predict which codec/profile/bit-depth combinations hardware-decode on a given GPU.
 *
 * - VAAPI: decode profiles with the surface format each needs, VPP filters, deinterlacers, HDR tone mapping, and one
 *   VPP job each way between P010 and NV12 and from both to 10-bit RGB, as an allocation alone does not prove the
 *   conversion. The picture in picture is drawn and read back, as a driver can get it wrong without an error.
 * - DRM: GPU, driver caps, connectors and planes. The EDID of each display tells its name and size, HDR formats (Dolby
 *   Vision for information only, as VAAPI cannot decode it), refresh rate ranges, audio formats, latency, pixel
 *   formats, deep color and TMDS limits, from which the link format and depth of every mode follow. Root also gets the
 *   DisplayPort receiver's registers (DPCD) and, from debugfs, the format and depth of the link now.
 *
 * Every line of the report is a section heading or a "label  value" row, see PrintRow().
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
#include <initializer_list>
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

/// Deleter for a libdrm object, by the function that frees it. The probe stays free of src/common.h, which pulls in
/// FFmpeg and VDR.
template <auto FreeFunction> struct FreeDrm {
    /// Frees @p object; libdrm takes nullptr too.
    template <typename Object> auto operator()(Object *object) const noexcept -> void { FreeFunction(object); }
};

/// Deleter for drmDevice.
struct FreeDrmDevice {
    /// drmFreeDevice() takes the pointer's address.
    auto operator()(drmDevice *device) const noexcept -> void { drmFreeDevice(&device); }
};

using DrmBlobPtr = std::unique_ptr<drmModePropertyBlobRes, FreeDrm<drmModeFreePropertyBlob>>; ///< Property blob
using DrmConnectorPtr = std::unique_ptr<drmModeConnector, FreeDrm<drmModeFreeConnector>>;     ///< Connector
using DrmCrtcPtr = std::unique_ptr<drmModeCrtc, FreeDrm<drmModeFreeCrtc>>;                    ///< CRTC
using DrmEncoderPtr = std::unique_ptr<drmModeEncoder, FreeDrm<drmModeFreeEncoder>>;           ///< Encoder
using DrmPlaneListPtr = std::unique_ptr<drmModePlaneRes, FreeDrm<drmModeFreePlaneResources>>; ///< Plane IDs
using DrmPlanePtr = std::unique_ptr<drmModePlane, FreeDrm<drmModeFreePlane>>;                 ///< Plane

// ============================================================================
// === REPORT ROWS ===
// ============================================================================

/// Append @p item to the comma-separated @p list.
auto AppendItem(std::string &list, std::string_view item) -> void {
    if (!list.empty()) {
        list += ", ";
    }
    list += item;
}

/// The names whose flag is set, comma-separated; "none" without one.
[[nodiscard]] auto JoinNames(std::initializer_list<std::pair<bool, const char *>> names) -> std::string {
    std::string list;
    for (const auto &[set, name] : names) {
        if (set) {
            AppendItem(list, name);
        }
    }
    return list.empty() ? "none" : list;
}

/// One report row: the values of all sections share a column. Words for what is missing: "no" for a capability, "none"
/// for an empty list, "not declared" for a field the display leaves out, "unknown" with the cause for a failed query.
auto PrintRow(const std::string &label, const std::string &value) -> void {
    constexpr int kLabelWidth = 34;
    std::printf("  %-*s %s\n", kLabelWidth, label.c_str(), value.c_str());
}

/// Start the report section @p title.
auto PrintSection(const std::string &title) -> void { std::printf("\n--- %s ---\n", title.c_str()); }

/// "yes" or "no", colored only on a terminal without NO_COLOR.
[[nodiscard]] auto YesNo(bool supported) -> std::string {
    static const bool color = []() -> bool {
        const char *optOut = std::getenv("NO_COLOR");
        return isatty(STDOUT_FILENO) != 0 && (optOut == nullptr || *optOut == '\0');
    }();
    if (color) {
        return supported ? "\033[32myes\033[0m" : "\033[31mno\033[0m";
    }
    return supported ? "yes" : "no";
}

/// One yes/no row, with @p detail in parentheses.
auto PrintYesNo(const std::string &label, bool supported, const std::string &detail = {}) -> void {
    PrintRow(label, detail.empty() ? YesNo(supported) : std::format("{} ({})", YesNo(supported), detail));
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
/// ProbeDecodeProfiles() reads its attributes once; the bit depth tells them apart.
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
    {.profile = VAProfileVVCMain10, .rtFormat = VA_RT_FORMAT_YUV420, .name = "VVC Main 10"},
    {.profile = VAProfileVVCMain10, .rtFormat = VA_RT_FORMAT_YUV420_10, .name = "VVC Main 10"},
});

/// True if the driver offers full hardware decode (the VLD entrypoint) for @p profile.
[[nodiscard]] auto HasVldDecode(VADisplay vaDisplay, VAProfile profile) -> bool {
    // Some drivers report a count larger than the buffer, or refuse a profile they do not know.
    std::vector<VAEntrypoint> entrypoints(static_cast<size_t>(std::max(vaMaxNumEntrypoints(vaDisplay), 0)));
    int count = 0;
    if (vaQueryConfigEntrypoints(vaDisplay, profile, entrypoints.data(), &count) != VA_STATUS_SUCCESS) {
        return false;
    }
    entrypoints.resize(std::min(static_cast<size_t>(std::max(count, 0)), entrypoints.size()));
    return std::ranges::find(entrypoints, VAEntrypointVLD) != entrypoints.end();
}

/// Bit depth of a VA_RT_FORMAT surface class, for the report label.
[[nodiscard]] auto RtFormatBits(unsigned int rtFormat) -> unsigned {
    switch (rtFormat) {
        case VA_RT_FORMAT_YUV420_10:
            return 10;
        case VA_RT_FORMAT_YUV420_12:
            return 12;
        default:
            return 8;
    }
}

/// Print the decode matrix.
auto ProbeDecodeProfiles(VADisplay vaDisplay) -> void {
    PrintSection("VAAPI: hardware decoding");
    VAProfile prev = VAProfileNone;
    unsigned int formats = 0;
    std::string limits;
    for (const auto &row : PROBE_DECODE_PROFILES) {
        if (row.profile != prev) {
            prev = row.profile;
            formats = 0;
            limits.clear();
            std::array<VAConfigAttrib, 3> attributes{{{.type = VAConfigAttribRTFormat, .value = 0},
                                                      {.type = VAConfigAttribMaxPictureWidth, .value = 0},
                                                      {.type = VAConfigAttribMaxPictureHeight, .value = 0}}};
            if (HasVldDecode(vaDisplay, row.profile) &&
                vaGetConfigAttributes(vaDisplay, row.profile, VAEntrypointVLD, attributes.data(),
                                      static_cast<int>(attributes.size())) == VA_STATUS_SUCCESS) {
                const auto &[rt, width, height] = attributes;
                formats = rt.value == VA_ATTRIB_NOT_SUPPORTED ? 0U : rt.value;
                if (width.value != VA_ATTRIB_NOT_SUPPORTED && height.value != VA_ATTRIB_NOT_SUPPORTED &&
                    width.value != 0 && height.value != 0) {
                    limits = std::format("up to {}x{}", width.value, height.value);
                }
            }
        }
        const bool supported = (formats & row.rtFormat) != 0;
        PrintYesNo(std::format("{}, {}-bit", row.name, RtFormatBits(row.rtFormat)), supported,
                   supported ? limits : std::string{});
    }
}

// ============================================================================
// === VAAPI SURFACES ===
// ============================================================================

/// Probe surface size in pixels: wastes no VRAM, yet is above every driver's minimum (typically 16 px).
///@{
constexpr int PROBE_SURFACE_HEIGHT = 64;
constexpr int PROBE_SURFACE_WIDTH = 64;
///@}

/// Create a CPU image of the probe surfaces' size in layout @p fourcc.
[[nodiscard]] auto CreateImageFourcc(VADisplay vaDisplay, uint32_t fourcc, VAImage &image) -> bool {
    std::vector<VAImageFormat> formats(static_cast<size_t>(std::max(vaMaxNumImageFormats(vaDisplay), 0)));
    int count = 0;
    if (formats.empty() || vaQueryImageFormats(vaDisplay, formats.data(), &count) != VA_STATUS_SUCCESS) {
        return false;
    }
    formats.resize(static_cast<size_t>(std::max(count, 0)));
    const auto format = std::ranges::find(formats, fourcc, &VAImageFormat::fourcc);
    return format != formats.end() &&
           vaCreateImage(vaDisplay, &*format, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, &image) == VA_STATUS_SUCCESS;
}

/// Allocate one NV12, P010 or X2R10G10B10 surface, as scale_vaapi and the DRM plane need it. A class-only allocation
/// may get another layout (YV12, I010).
[[nodiscard]] auto CreateSurfaceFourcc(VADisplay vaDisplay, uint32_t fourcc, VASurfaceID &surface) -> VAStatus {
    unsigned int rtFormat = VA_RT_FORMAT_YUV420;
    if (fourcc == VA_FOURCC_P010) {
        rtFormat = VA_RT_FORMAT_YUV420_10;
    } else if (fourcc == VA_FOURCC_X2R10G10B10) {
        rtFormat = VA_RT_FORMAT_RGB32_10;
    }
    VASurfaceAttrib attrib{.type = VASurfaceAttribPixelFormat,
                           .flags = VA_SURFACE_ATTRIB_SETTABLE,
                           .value = {.type = VAGenericValueTypeInteger, .value = {.i = static_cast<int>(fourcc)}}};
    return vaCreateSurfaces(vaDisplay, rtFormat, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, &surface, 1, &attrib, 1);
}

/// Fill an NV12 or P010 @p surface with a gray of 8-bit luma @p luma.
[[nodiscard]] auto FillSurface(VADisplay vaDisplay, VASurfaceID surface, uint32_t fourcc, uint8_t luma) -> bool {
    VAImage image{};
    if (!CreateImageFourcc(vaDisplay, fourcc, image)) {
        return false;
    }
    void *mapped = nullptr;
    bool filled = vaMapBuffer(vaDisplay, image.buf, &mapped) == VA_STATUS_SUCCESS;
    if (filled) {
        const std::span<uint8_t> bytes{static_cast<uint8_t *>(mapped), image.data_size};
        // Both bytes of a P010 sample alike: the high one is the 8-bit value, the low one adds less than one step.
        std::ranges::fill(bytes, uint8_t{128});
        std::ranges::fill(bytes.subspan(image.offsets[0], size_t{image.pitches[0]} * PROBE_SURFACE_HEIGHT), luma);
        filled = vaUnmapBuffer(vaDisplay, image.buf) == VA_STATUS_SUCCESS &&
                 vaPutImage(vaDisplay, surface, image.image_id, 0, 0, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, 0, 0,
                            PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT) == VA_STATUS_SUCCESS;
    }
    vaDestroyImage(vaDisplay, image.image_id);
    return filled;
}

/// The 8-bit luma of the pixel (@p pos, @p pos) of an NV12 or P010 @p surface, or nullopt.
[[nodiscard]] auto ReadLuma(VADisplay vaDisplay, VASurfaceID surface, uint32_t fourcc, size_t pos)
    -> std::optional<int> {
    VAImage image{};
    if (!CreateImageFourcc(vaDisplay, fourcc, image)) {
        return std::nullopt;
    }
    std::optional<int> luma;
    void *mapped = nullptr;
    if (vaGetImage(vaDisplay, surface, 0, 0, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, image.image_id) ==
            VA_STATUS_SUCCESS &&
        vaMapBuffer(vaDisplay, image.buf, &mapped) == VA_STATUS_SUCCESS) {
        const std::span<const uint8_t> bytes{static_cast<const uint8_t *>(mapped), image.data_size};
        // Little-endian: the high byte of a P010 sample comes second.
        luma = bytes[image.offsets[0] + (image.pitches[0] * pos) + (fourcc == VA_FOURCC_P010 ? (2 * pos) + 1 : pos)];
        vaUnmapBuffer(vaDisplay, image.buf);
    }
    vaDestroyImage(vaDisplay, image.image_id);
    return luma;
}

/// Draw @p layers, the lowest first, into @p output in one VPP job and wait for it.
[[nodiscard]] auto RunVppJob(VADisplay vaDisplay, VAContextID vaContext, VASurfaceID output,
                             std::span<VAProcPipelineParameterBuffer> layers) -> VAStatus {
    VAStatus status = vaBeginPicture(vaDisplay, vaContext, output);
    if (status != VA_STATUS_SUCCESS) {
        return status;
    }
    std::vector<VABufferID> buffers;
    for (VAProcPipelineParameterBuffer &layer : layers) {
        VABufferID buffer = VA_INVALID_ID;
        status =
            vaCreateBuffer(vaDisplay, vaContext, VAProcPipelineParameterBufferType, sizeof(layer), 1, &layer, &buffer);
        if (status == VA_STATUS_SUCCESS) {
            buffers.push_back(buffer);
            status = vaRenderPicture(vaDisplay, vaContext, &buffer, 1);
        }
        if (status != VA_STATUS_SUCCESS) {
            break;
        }
    }
    const VAStatus endStatus = vaEndPicture(vaDisplay, vaContext); // a begun picture is ended even after an error
    status = status == VA_STATUS_SUCCESS ? endStatus : status;
    if (status == VA_STATUS_SUCCESS) {
        status = vaSyncSurface(vaDisplay, output);
    }
    for (const VABufferID buffer : buffers) {
        vaDestroyBuffer(vaDisplay, buffer);
    }
    return status;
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
    {.type = VAProcFilterNoiseReduction, .name = "Noise reduction"},
    {.type = VAProcFilterSharpening, .name = "Sharpening"},
    {.type = VAProcFilterColorBalance, .name = "Color balance"},
    {.type = VAProcFilterSkinToneEnhancement, .name = "Skin tone enhancement"},
    {.type = VAProcFilterTotalColorCorrection, .name = "Total color correction"},
    {.type = VAProcFilterHVSNoiseReduction, .name = "HVS noise reduction"},
});

/// One row of the deinterlacer report.
struct DeintAlgorithmRow {
    VAProcDeinterlacingType type; ///< Algorithm asked for
    const char *name;             ///< Report label
};

/// Best quality first: the plugin prefers the first supported one.
constexpr auto PROBE_DEINT_ALGORITHMS = std::to_array<DeintAlgorithmRow>({
    {.type = VAProcDeinterlacingMotionCompensated, .name = "Motion compensated"},
    {.type = VAProcDeinterlacingMotionAdaptive, .name = "Motion adaptive"},
    {.type = VAProcDeinterlacingWeave, .name = "Weave"},
    {.type = VAProcDeinterlacingBob, .name = "Bob"},
});

/// Print one row for a conversion job: allocating both surfaces does not prove that the driver converts between them.
auto PrintConversion(VADisplay vaDisplay, VAContextID vaContext, const char *label, VASurfaceID input,
                     VASurfaceID output) -> void {
    std::array<VAProcPipelineParameterBuffer, 1> layers{};
    layers.front().surface = input;
    const VAStatus status = RunVppJob(vaDisplay, vaContext, output, layers);
    PrintYesNo(label, status == VA_STATUS_SUCCESS, status == VA_STATUS_SUCCESS ? "" : vaErrorStr(status));
}

/// Print the deinterlacers the VPP advertises.
auto ProbeDeinterlacing(VADisplay vaDisplay, VAContextID vaContext) -> void {
    PrintSection("VAAPI: deinterlacing");
    std::array<VAProcFilterCapDeinterlacing, VAProcDeinterlacingCount> buffer{};
    auto count = static_cast<unsigned int>(buffer.size());
    if (vaQueryVideoProcFilterCaps(vaDisplay, vaContext, VAProcFilterDeinterlacing, buffer.data(), &count) !=
        VA_STATUS_SUCCESS) {
        count = 0;
    }
    const auto caps = std::span{buffer}.first(std::min(static_cast<size_t>(count), buffer.size()));
    for (const auto &[type, name] : PROBE_DEINT_ALGORITHMS) {
        PrintYesNo(name, std::ranges::find(caps, type, &VAProcFilterCapDeinterlacing::type) != caps.end());
    }
}

/// Print the tone-mapping directions the VPP offers for HDR10 metadata, for information: the plugin uses neither.
auto ProbeHdrToneMapping(VADisplay vaDisplay, VAContextID vaContext) -> void {
    std::array<VAProcFilterCapHighDynamicRange, VAProcHighDynamicRangeMetadataTypeCount> buffer{};
    auto count = static_cast<unsigned int>(buffer.size());
    if (vaQueryVideoProcFilterCaps(vaDisplay, vaContext, VAProcFilterHighDynamicRangeToneMapping, buffer.data(),
                                   &count) != VA_STATUS_SUCCESS) {
        count = 0;
    }
    unsigned int directions = 0;
    for (const auto &cap : std::span{buffer}.first(std::min(static_cast<size_t>(count), buffer.size()))) {
        if (cap.metadata_type == VAProcHighDynamicRangeMetadataHDR10) {
            directions |= cap.caps_flag;
        }
    }
    PrintYesNo("Tone mapping, HDR to SDR", (directions & VA_TONE_MAPPING_HDR_TO_SDR) != 0);
    PrintYesNo("Tone mapping, HDR to HDR", (directions & VA_TONE_MAPPING_HDR_TO_HDR) != 0);
}

// ============================================================================
// === PICTURE IN PICTURE ===
// ============================================================================

/// One pair of pictures in the picture-in-picture report.
struct PipFormatRow {
    uint32_t pictureFourcc;   ///< Layout of the main picture and the result
    uint32_t windowFourcc;    ///< Layout of the window; P010 is declared as HDR
    const char *opacityLabel; ///< Report label: a translucent window
    const char *windowLabel;  ///< Report label: an opaque window
};

/// The pairs the plugin draws; with 10-bit output an SDR picture is P010 too.
constexpr auto PROBE_PIP_FORMATS = std::to_array<PipFormatRow>({
    {.pictureFourcc = VA_FOURCC_NV12,
     .windowFourcc = VA_FOURCC_NV12,
     .opacityLabel = "Opacity over 8-bit video",
     .windowLabel = "Window over 8-bit video"},
    {.pictureFourcc = VA_FOURCC_P010,
     .windowFourcc = VA_FOURCC_NV12,
     .opacityLabel = "Opacity over 10-bit SDR video",
     .windowLabel = "Window over 10-bit SDR video"},
    {.pictureFourcc = VA_FOURCC_P010,
     .windowFourcc = VA_FOURCC_P010,
     .opacityLabel = "Opacity over HDR video",
     .windowLabel = "Window over HDR video"},
});

/// Draw @p window with opacity @p alpha into the middle of @p picture, declared as cVaapiDisplay::BlendPip() does, and
/// wait for it.
[[nodiscard]] auto BlendWindow(VADisplay vaDisplay, VAContextID vaContext, bool isHdr, VASurfaceID picture,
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

    return RunVppJob(vaDisplay, vaContext, output, layers);
}

/// Print whether the VPP draws a picture-in-picture window, and a translucent one. The plugin blends only if the driver
/// also reports a global alpha.
auto ProbePictureInPicture(VADisplay vaDisplay, VAContextID vaContext) -> void {
    constexpr int kPictureLuma = 180;
    constexpr int kWindowLuma = 60;
    constexpr int kLumaTolerance = 3;
    PrintSection("VAAPI: picture in picture");

    VAProcPipelineCaps caps{};
    const bool reportsAlpha =
        vaQueryVideoProcPipelineCaps(vaDisplay, vaContext, nullptr, 0, &caps) == VA_STATUS_SUCCESS &&
        (caps.blend_flags & VA_BLEND_GLOBAL_ALPHA) != 0;
    for (const PipFormatRow &row : PROBE_PIP_FORMATS) {
        std::array<VASurfaceID, 3> surfaces{VA_INVALID_SURFACE, VA_INVALID_SURFACE, VA_INVALID_SURFACE};
        auto &[picture, window, output] = surfaces;
        const bool ready = CreateSurfaceFourcc(vaDisplay, row.pictureFourcc, picture) == VA_STATUS_SUCCESS &&
                           CreateSurfaceFourcc(vaDisplay, row.windowFourcc, window) == VA_STATUS_SUCCESS &&
                           CreateSurfaceFourcc(vaDisplay, row.pictureFourcc, output) == VA_STATUS_SUCCESS &&
                           FillSurface(vaDisplay, picture, row.pictureFourcc, kPictureLuma) &&
                           FillSurface(vaDisplay, window, row.windowFourcc, kWindowLuma);
        const auto hasLuma = [&](size_t pos, int expected) -> bool {
            const auto luma = ReadLuma(vaDisplay, output, row.pictureFourcc, pos);
            return luma && std::abs(*luma - expected) <= kLumaTolerance;
        };
        // The window has to come out as expected, the picture beside it unchanged.
        const auto draws = [&](float alpha, int expected) -> bool {
            return ready &&
                   BlendWindow(vaDisplay, vaContext, row.windowFourcc == VA_FOURCC_P010, picture, window, output,
                               alpha) == VA_STATUS_SUCCESS &&
                   hasLuma(PROBE_SURFACE_WIDTH / 2, expected) && hasLuma(PROBE_SURFACE_WIDTH / 8, kPictureLuma);
        };
        PrintYesNo(row.windowLabel, draws(1.0F, kWindowLuma));
        PrintYesNo(row.opacityLabel, reportsAlpha && draws(0.5F, (kPictureLuma + kWindowLuma) / 2));
        for (VASurfaceID &surface : surfaces) {
            if (surface != VA_INVALID_SURFACE) {
                vaDestroySurfaces(vaDisplay, &surface, 1);
            }
        }
    }
}

// ============================================================================
// === VAAPI REPORT ===
// ============================================================================

/// The VPP half of the VAAPI report; false when the plugin could not work with this driver.
[[nodiscard]] auto ProbeVideoProcessing(VADisplay vaDisplay) -> bool {
    PrintSection("VAAPI: video processing");
    VAConfigID vaConfig = VA_INVALID_ID;
    if (vaCreateConfig(vaDisplay, VAProfileNone, VAEntrypointVideoProc, nullptr, 0, &vaConfig) != VA_STATUS_SUCCESS) {
        PrintYesNo("Video processing (VPP)", false, "the plugin does not start without it");
        return false;
    }
    PrintYesNo("Video processing (VPP)", true);

    std::array<VASurfaceID, 3> surfaces{VA_INVALID_SURFACE, VA_INVALID_SURFACE, VA_INVALID_SURFACE};
    auto &[nv12, p010, rgb10] = surfaces;
    const VAStatus nv12Status = CreateSurfaceFourcc(vaDisplay, VA_FOURCC_NV12, nv12);
    const bool hasP010 = CreateSurfaceFourcc(vaDisplay, VA_FOURCC_P010, p010) == VA_STATUS_SUCCESS;
    const bool hasRgb10 = CreateSurfaceFourcc(vaDisplay, VA_FOURCC_X2R10G10B10, rgb10) == VA_STATUS_SUCCESS;
    PrintYesNo("NV12 surfaces, 8-bit", nv12Status == VA_STATUS_SUCCESS);
    PrintYesNo("P010 surfaces, 10-bit", hasP010);
    PrintYesNo("XRGB2101010 surfaces, 10-bit", hasRgb10);
    VAContextID vaContext = VA_INVALID_ID;
    VAStatus status = nv12Status;
    if (status == VA_STATUS_SUCCESS) {
        // One render target, as in the plugin: a driver that refuses a 10-bit one would fail every check below.
        status =
            vaCreateContext(vaDisplay, vaConfig, PROBE_SURFACE_WIDTH, PROBE_SURFACE_HEIGHT, 0, &nv12, 1, &vaContext);
    }
    if (status == VA_STATUS_SUCCESS) {
        if (hasP010) {
            PrintConversion(vaDisplay, vaContext, "P010 to NV12", p010, nv12);
            PrintConversion(vaDisplay, vaContext, "NV12 to P010", nv12, p010);
        }
        if (hasRgb10) {
            PrintConversion(vaDisplay, vaContext, "NV12 to XRGB2101010", nv12, rgb10);
        }
        if (hasP010 && hasRgb10) {
            PrintConversion(vaDisplay, vaContext, "P010 to XRGB2101010", p010, rgb10);
        }
        std::array<VAProcFilterType, VAProcFilterCount> buffer{};
        auto count = static_cast<unsigned int>(buffer.size());
        if (vaQueryVideoProcFilters(vaDisplay, vaContext, buffer.data(), &count) != VA_STATUS_SUCCESS) {
            count = 0;
        }
        const auto filters = std::span{buffer}.first(std::min(static_cast<size_t>(count), buffer.size()));
        for (const auto &[type, name] : PROBE_VPP_FILTERS) {
            PrintYesNo(name, std::ranges::find(filters, type) != filters.end());
        }
        ProbeHdrToneMapping(vaDisplay, vaContext);
        ProbeDeinterlacing(vaDisplay, vaContext);
        ProbePictureInPicture(vaDisplay, vaContext);
        vaDestroyContext(vaDisplay, vaContext);
    } else {
        PrintRow("Filters", std::format("unknown ({})", vaErrorStr(status)));
    }
    for (VASurfaceID &surface : surfaces) {
        if (surface != VA_INVALID_SURFACE) {
            vaDestroySurfaces(vaDisplay, &surface, 1);
        }
    }
    vaDestroyConfig(vaDisplay, vaConfig);
    return status == VA_STATUS_SUCCESS;
}

/// The VAAPI half of the report; false when the plugin could not work with this driver.
[[nodiscard]] auto ProbeVaapi(int renderFd) -> bool {
    PrintSection("VAAPI: driver");
    VADisplay vaDisplay = vaGetDisplayDRM(renderFd);
    int major = 0;
    int minor = 0;
    if (const VAStatus status =
            vaDisplay != nullptr ? vaInitialize(vaDisplay, &major, &minor) : VA_STATUS_ERROR_INVALID_DISPLAY;
        status != VA_STATUS_SUCCESS) {
        PrintRow("Driver", std::format("none (vaInitialize failed: {})", vaErrorStr(status)));
        return false;
    }
    const char *const vendor = vaQueryVendorString(vaDisplay);
    PrintRow("VA-API version", std::format("{}.{}", major, minor));
    PrintRow("Driver", vendor != nullptr ? vendor : "unknown");
    ProbeDecodeProfiles(vaDisplay);
    const bool usable = ProbeVideoProcessing(vaDisplay);
    vaTerminate(vaDisplay);
    return usable;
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
            return "AMD";
        case 0x10de:
            return "NVIDIA";
        case 0x1af4:
            return "Virtio";
        default:
            return "unknown vendor";
    }
}

/// A clock range as "200-2400 MHz" from one of amdgpu's pp_dpm files, whose lines read "<index>: <clock>Mhz [*]"; empty
/// if unknown.
[[nodiscard]] auto ReadAmdgpuClock(const std::string &path) -> std::string {
    std::ifstream file(path);
    unsigned lowest = std::numeric_limits<unsigned>::max();
    unsigned highest = 0;
    std::string line;
    while (std::getline(file, line)) {
        const size_t start = line.find(": ");
        unsigned mhz = 0;
        if (start != std::string::npos &&
            std::from_chars(line.c_str() + start + 2, line.c_str() + line.size(), mhz).ec == std::errc{}) {
            lowest = std::min(lowest, mhz);
            highest = std::max(highest, mhz);
        }
    }
    return highest == 0 ? std::string{} : std::format("{}-{} MHz", lowest, highest);
}

/// First parsable unsigned value in the file @p path, or nullopt.
[[nodiscard]] auto ReadSysfsUint(const std::string &path) -> std::optional<uint64_t> {
    std::ifstream file(path);
    std::string line;
    uint64_t value = 0;
    if (!std::getline(file, line) ||
        std::from_chars(line.c_str(), line.c_str() + line.size(), value).ec != std::errc{}) {
        return std::nullopt;
    }
    return value;
}

/// Versions of amdgpu's engines, which decide what it decodes and which display formats it has; empty if unknown.
[[nodiscard]] auto ReadAmdgpuEngines(const std::string &cardDir) -> std::string {
    std::string versions;
    for (const auto &[block, name] :
         std::to_array<std::pair<const char *, const char *>>({{"DMU", "display DCN"}, {"UVD", "video VCN"}})) {
        const std::string dir = std::format("{}/device/ip_discovery/die/0/{}/0/", cardDir, block);
        const auto major = ReadSysfsUint(dir + "major");
        const auto minor = ReadSysfsUint(dir + "minor");
        const auto revision = ReadSysfsUint(dir + "revision");
        if (major && minor && revision) {
            AppendItem(versions, std::format("{} {}.{}.{}", name, *major, *minor, *revision));
        }
    }
    return versions;
}

/// One i915 GETPARAM integer; nullopt on another driver or for an unsupported parameter.
[[nodiscard]] auto ReadI915Param(int fd, int param) -> std::optional<int> {
    int value = 0;
    drm_i915_getparam_t request{};
    request.param = param;
    request.value = &value;
    if (drmIoctl(fd, DRM_IOCTL_I915_GETPARAM, &request) != 0) {
        return std::nullopt;
    }
    return value;
}

/// Print the kernel driver, the PCI identity, the engines and the clocks of the GPU behind @p fd, a primary or a render
/// node; returns the driver's name. What the driver does not tell is left out.
[[nodiscard]] auto ProbeGpu(int fd) -> std::string {
    PrintSection("GPU");
    std::string driver;
    if (const std::unique_ptr<drmVersion, FreeDrm<drmFreeVersion>> version{drmGetVersion(fd)};
        version && version->name != nullptr) {
        driver.assign(version->name, static_cast<size_t>(std::max(version->name_len, 0)));
        PrintRow("Kernel driver", std::format("{} {}.{}.{}", driver, version->version_major, version->version_minor,
                                              version->version_patchlevel));
    } else {
        PrintRow("Kernel driver", std::format("unknown ({})", std::strerror(errno)));
    }

    ::drmDevicePtr rawDevice = nullptr;
    // Without DRM_DEVICE_GET_PCI_REVISION, revision_id stays 0xff.
    if (drmGetDevice2(fd, DRM_DEVICE_GET_PCI_REVISION, &rawDevice) != 0 || rawDevice == nullptr) {
        PrintRow("Device", "unknown (drmGetDevice2 failed)");
        return driver;
    }
    const std::unique_ptr<::drmDevice, FreeDrmDevice> device{rawDevice};
    if (device->bustype == DRM_BUS_PCI) {
        // C unions keyed by bustype, which was checked above.
        const auto *pci = device->deviceinfo.pci; // NOLINT(cppcoreguidelines-pro-type-union-access)
        const auto *bus = device->businfo.pci;    // NOLINT(cppcoreguidelines-pro-type-union-access)
        const std::string name = FindPciDeviceName(pci->vendor_id, pci->device_id);
        PrintRow("Device",
                 std::format("{} {}", PciVendorName(pci->vendor_id), name.empty() ? "(not in pci.ids)" : name));
        PrintRow("PCI ID", std::format("{:04x}:{:04x}, revision {:02x}, subsystem {:04x}:{:04x}", pci->vendor_id,
                                       pci->device_id, pci->revision_id, pci->subvendor_id, pci->subdevice_id));
        PrintRow("PCI address", std::format("{:04x}:{:02x}:{:02x}.{:x}", bus->domain, bus->bus, bus->dev, bus->func));
    } else {
        PrintRow("Device", std::format("not on the PCI bus (bus type {})", device->bustype));
    }

    // From the primary node, not the minor number of fd, which may be a render node.
    if ((device->available_nodes & (1 << DRM_NODE_PRIMARY)) == 0) {
        return driver;
    }
    const std::string cardDir =
        "/sys/class/drm/" + std::filesystem::path{device->nodes[DRM_NODE_PRIMARY]}.filename().string();
    if (driver == "i915") {
        if (const auto units = ReadI915Param(fd, I915_PARAM_EU_TOTAL); units && *units > 0) {
            PrintRow("Execution units", std::to_string(*units));
        }
        // RPn is the minimum, RP0 the maximum.
        const auto lowest = ReadSysfsUint(cardDir + "/gt_RPn_freq_mhz");
        const auto highest = ReadSysfsUint(cardDir + "/gt_RP0_freq_mhz");
        if (lowest && highest) {
            PrintRow("Graphics clock", std::format("{}-{} MHz", *lowest, *highest));
        }
    } else if (driver == "amdgpu") {
        for (const auto &[label, value] : std::to_array<std::pair<const char *, std::string>>(
                 {{"Engines", ReadAmdgpuEngines(cardDir)},
                  {"Graphics clock", ReadAmdgpuClock(cardDir + "/device/pp_dpm_sclk")},
                  {"Video clock", ReadAmdgpuClock(cardDir + "/device/pp_dpm_vclk")}})) {
            if (!value.empty()) {
                PrintRow(label, value);
            }
        }
    }
    return driver;
}

// ============================================================================
// === DRM DRIVER CAPS ===
// ============================================================================

/// Print the driver caps the plugin relies on, and set the client caps on @p fd: harmless, as they last only for this
/// fd, and needed for the planes and the 3D modes below.
auto ProbeDrmCaps(int fd) -> void {
    PrintSection("DRM: driver capabilities");
    const auto printCap = [fd](const char *label, uint64_t cap, uint64_t mask = ~uint64_t{0}) -> void {
        uint64_t value = 0;
        if (drmGetCap(fd, cap, &value) == 0) {
            PrintYesNo(label, (value & mask) != 0);
        } else {
            PrintRow(label, std::format("unknown ({})", std::strerror(errno))); // an old kernel may not know the cap
        }
    };
    printCap("DMA-BUF import", DRM_CAP_PRIME, DRM_PRIME_CAP_IMPORT);
    printCap("DMA-BUF export", DRM_CAP_PRIME, DRM_PRIME_CAP_EXPORT);
    printCap("Dumb buffers, for the OSD", DRM_CAP_DUMB_BUFFER);
    printCap("Tiled framebuffers (modifiers)", DRM_CAP_ADDFB2_MODIFIERS);
    printCap("CRTC in the flip event", DRM_CAP_CRTC_IN_VBLANK_EVENT);
    printCap("Monotonic timestamps", DRM_CAP_TIMESTAMP_MONOTONIC);
    printCap("Asynchronous flips", DRM_CAP_ASYNC_PAGE_FLIP);
    for (const auto &[label, cap] :
         std::to_array<std::pair<const char *, uint64_t>>({{"Universal planes", DRM_CLIENT_CAP_UNIVERSAL_PLANES},
                                                           {"Atomic modesetting", DRM_CLIENT_CAP_ATOMIC},
                                                           {"Picture aspect of the modes", DRM_CLIENT_CAP_ASPECT_RATIO},
                                                           {"3D modes", DRM_CLIENT_CAP_STEREO_3D}})) {
        PrintYesNo(label, drmSetClientCap(fd, cap, 1) == 0);
    }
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
    struct stat fileStat{};
    if (fstat(fd, &fileStat) != 0) {
        links.error = errno;
        return links;
    }
    for (int i = 0; i < resources.count_crtcs; ++i) {
        const std::string dir = std::format("/sys/kernel/debug/dri/{}/crtc-{}/", minor(fileStat.st_rdev), i);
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
    struct stat fileStat{};
    if (fstat(fd, &fileStat) != 0) {
        links.error = errno;
        return links;
    }
    const std::string path = std::format("/sys/kernel/debug/dri/{}/i915_display_info", minor(fileStat.st_rdev));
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
    struct stat fileStat{};
    if (fstat(fd, &fileStat) != 0) {
        return std::nullopt;
    }
    const std::string connectorDir = std::format("/sys/class/drm/card{}-{}", minor(fileStat.st_rdev), name);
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
    for (const auto &prop : props) {
        if (prop.name == name) {
            return &prop;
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
    const std::unique_ptr<drmModeObjectProperties, FreeDrm<drmModeFreeObjectProperties>> props{
        drmModeObjectGetProperties(fd, objectId, objectType)};
    if (!props) {
        return out;
    }
    for (uint32_t i = 0; i < props->count_props; ++i) {
        const std::unique_ptr<drmModePropertyRes, FreeDrm<drmModeFreeProperty>> prop{
            drmModeGetProperty(fd, props->props[i])};
        if (!prop) {
            continue;
        }
        PropEntry entry{
            .enumName = {}, .enumNames = {}, .name = prop->name, .range = std::nullopt, .value = props->prop_values[i]};
        if ((prop->flags & DRM_MODE_PROP_ENUM) != 0) {
            for (const auto &e : std::span{prop->enums, static_cast<size_t>(std::max(prop->count_enums, 0))}) {
                if (e.value == entry.value) {
                    entry.enumName = e.name;
                }
                entry.enumNames.emplace_back(e.name);
            }
        } else if ((prop->flags & DRM_MODE_PROP_RANGE) != 0 && prop->count_values == 2) {
            entry.range.emplace(prop->values[0], prop->values[1]);
        }
        out.push_back(std::move(entry));
    }
    return out;
}

/// The driver's name for the current value of @p prop, or the number when it is not an enum.
[[nodiscard]] auto PropValueLabel(const PropEntry &prop) -> std::string {
    return prop.enumName.empty() ? std::to_string(prop.value) : prop.enumName;
}

// ============================================================================
// === SINK EDID ===
// ============================================================================

/// Audio format codes 0..14 of a Short Audio Descriptor (CTA-861-G table 37); 15 is ExtendedAudioName().
constexpr auto CEA_AUDIO_FORMATS =
    std::to_array<const char *>({"Reserved", "PCM", "AC-3", "MPEG-1", "MP3", "MPEG-2", "AAC", "DTS", "ATRAC",
                                 "DSD (One Bit Audio)", "E-AC-3", "DTS-HD", "TrueHD (MAT)", "DST", "WMA Pro"});

/// HDMI 2.1 sec.10.3.2 Max_FRL_Rate codes 0..6 as (lanes, Gbps per lane); 0 = no FRL, 7+ reserved.
constexpr auto CEA_FRL_RATES =
    std::to_array<std::pair<unsigned, unsigned>>({{0, 0}, {3, 3}, {3, 6}, {4, 6}, {4, 8}, {4, 10}, {4, 12}});

constexpr uint32_t CEA_TMDS_STEP_KHZ = 5000;        ///< Unit of every Max_TMDS field (HDMI VSDB, HF-VSDB, HF-SCDB)
constexpr size_t EDID_BLOCK_BYTES = 128;            ///< One EDID block
constexpr size_t EDID_CHECKSUM_OFFSET = 127;        ///< Last byte of every block: its checksum
constexpr size_t EDID_EXTENSION_COUNT_OFFSET = 126; ///< Base-block byte: number of extension blocks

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
    std::vector<std::pair<double, std::string>> deep;    ///< Rates at 10 or 12 bpc RGB: (Hz, label)
    std::vector<std::pair<double, std::string>> deep420; ///< Rates at that depth in YCbCr 4:2:0 only: (Hz, label)
    uint16_t height{};                                   ///< Mode height
    std::vector<std::pair<double, std::string>> shallow; ///< Rates at 8 bpc: (Hz, label)
    uint32_t shallowClockKhz{};                          ///< Highest pixel clock among the 8 bpc rates
    uint16_t width{};                                    ///< Mode width
};

/// What the display declares in its EDID: the fields behind the plugin's HDR and 10-bit decisions (as in src/caps.cpp),
/// and others for the operator alone.
struct SinkCaps {
    // --- Identity ---
    std::string edidVersion;  ///< "1.4"
    std::string extensions;   ///< Names of the extension blocks; empty without one
    std::string hdmiAddress;  ///< HDMI VSDB physical address: "2.1.0.0" is output 1 of a receiver at input 2
    std::string made;         ///< Year, and week if declared
    std::string manufacturer; ///< Three-letter PNP code and product code; no serial number, as reports get posted
    std::string name;         ///< Product name; empty without one, as free text may hold a serial number
    std::string screenSize;   ///< Width, height and diagonal; empty for an aspect ratio or a projector
    // --- HDR and color ---
    bool bt2020Rgb{};         ///< Colorimetry bit 7 (BT.2020 RGB)
    bool bt2020Ycc{};         ///< Colorimetry bit 6 (BT.2020 Y'CbCr)
    bool dolbyVision{};       ///< Dolby VSVDB present (OUI 00-D0-46)
    uint8_t dvBlockVersion{}; ///< Dolby VSVDB layout version 0..2, not the DV generation
    bool dynMetaType1{};      ///< HDR Dynamic Metadata type 1 (SMPTE ST 2094-10)
    bool hdr10Plus{};         ///< HDR Dynamic Metadata type 4 or the HDR10+ VSVDB (SMPTE ST 2094-40)
    bool hdr10Pq{};           ///< EOTF bit 2 (SMPTE ST 2084 / PQ -> HDR10)
    bool hlg{};               ///< EOTF bit 3 (ARIB STD-B67 / HLG)
    uint8_t maxFallCode{};    ///< Desired frame-average luminance (coded as maxLumaCode); 0 = not declared
    uint8_t maxLumaCode{};    ///< Desired content max luminance (nits = 50 * 2^(code/32)); 0 = not declared
    uint8_t minLumaCode{};    ///< Desired content min luminance (nits = max * (code/255)^2 / 100); 0 = not declared
    bool slHdr1{};            ///< SL-HDR1 (HDR Dynamic Metadata type 2, bit 4)
    bool slHdr2{};            ///< SL-HDR2 (HDR Dynamic Metadata type 2, bit 5)
    bool slHdr3{};            ///< SL-HDR3 (HDR Dynamic Metadata type 2, bit 6)
    // --- Refresh rate range ---
    bool allm{};                ///< HF-VSDB ALLM: low-latency mode on request
    bool continuousFrequency{}; ///< Base-block feature bit 0
    uint8_t freeSyncMaxHz{};    ///< AMD FreeSync VSDB maximum refresh in Hz
    uint8_t freeSyncMinHz{};    ///< AMD FreeSync VSDB minimum refresh in Hz; 0 = block absent
    bool qms{};                 ///< HF-VSDB QMS: rate changes without a blackout, which no Linux driver uses yet
    uint16_t rangeMaxHz{};      ///< Base-block range limits: maximum vertical rate
    uint16_t rangeMinHz{};      ///< Base-block range limits: minimum vertical rate
    uint16_t vrrMaxHz{};        ///< HF-VSDB / HF-SCDB VRRmax in Hz (10-bit field)
    uint8_t vrrMinHz{};         ///< HF-VSDB / HF-SCDB VRRmin in Hz; 0 = HDMI VRR not advertised
    // --- Audio and latency ---
    std::vector<std::array<uint8_t, 3>> audio; ///< Short Audio Descriptors, as the ELD hands them to ALSA
    uint8_t audioLatencyCode{};                ///< HDMI VSDB audio latency (ms = 2 * (code - 1)); 0 = not declared
    bool basicAudio{};                         ///< Takes stereo PCM at 32, 44.1 and 48 kHz
    uint8_t speakers{};                        ///< Speaker Allocation, first byte
    uint8_t videoLatencyCode{};                ///< HDMI VSDB video latency, coded alike
    // --- Link: deep color and clock limits ---
    bool dc30{};                         ///< HDMI VSDB DC_30bit: 10 bpc RGB
    bool dc30Yuv420{};                   ///< HF-VSDB DC_30bit_420: 10 bpc in YCbCr 4:2:0
    bool dc36{};                         ///< HDMI VSDB DC_36bit: 12 bpc RGB
    bool dc36Yuv420{};                   ///< HF-VSDB DC_36bit_420: 12 bpc in YCbCr 4:2:0
    bool dc48{};                         ///< HDMI VSDB DC_48bit: 16 bpc RGB
    bool dc48Yuv420{};                   ///< HF-VSDB DC_48bit_420: 16 bpc in YCbCr 4:2:0
    bool dcY444{};                       ///< HDMI VSDB DC_Y444: the deep color depths in YCbCr 4:4:4 too
    uint8_t edidDepthBpc{};              ///< EDID 1.4 color depth in bpc, for a DisplayPort sink; 0 = undefined
    bool hdmiForum{};                    ///< HF-VSDB or HF-SCDB present (an HDMI 2.x sink)
    bool hdmiVsdb{};                     ///< HDMI VSDB present: an HDMI sink
    uint8_t maxFrl{};                    ///< HF-VSDB Max_FRL_Rate code; 0 = TMDS only, no HDMI 2.1 FRL
    uint32_t maxTmdsKhz{};               ///< Highest TMDS clock any HDMI block declares, as DisplayCaps::sinkMaxTmdsKhz
    bool stereo3d{};                     ///< HDMI VSDB 3D_present
    std::vector<uint8_t> vics;           ///< Video Data Block formats, in order: the Capability Map indexes them
    std::vector<uint8_t> yuv420Map;      ///< Capability Map bits over vics; resolved once every block is read
    bool yuv420MapAll{};                 ///< A Capability Map without bits: every format of vics
    std::vector<uint8_t> yuv420OnlyVics; ///< Formats the sink takes in YCbCr 4:2:0 only
    std::vector<uint8_t> yuv420Vics;     ///< Formats the sink takes in YCbCr 4:2:0
    bool yuv422{};                       ///< Takes YCbCr 4:2:2
    bool yuv444{};                       ///< Takes YCbCr 4:4:4
};

/// The sink takes @p deepBpc (10 or 12) in RGB: from its HDMI VSDB or, without one (DisplayPort), the EDID 1.4 depth.
/// As DisplayCaps::sinkDeepRgb.
[[nodiscard]] auto CanTakeDeepRgb(const SinkCaps &caps, unsigned deepBpc) -> bool {
    if (!caps.hdmiVsdb) {
        return caps.edidDepthBpc >= deepBpc;
    }
    return deepBpc > 10 ? caps.dc36 : caps.dc30;
}

/// Name of the extended audio format @p code (CTA-861-G table 39), the third byte of a descriptor with format 15.
[[nodiscard]] auto ExtendedAudioName(unsigned code) -> std::string {
    switch (code) {
        case 4:
        case 5:
        case 6:
        case 8:
        case 10:
            return "AAC (MPEG-4)";
        case 11:
            return "MPEG-H 3D Audio";
        case 12:
            return "AC-4";
        case 13:
            return "LPCM 3D";
        default:
            return std::format("Extended format {}", code);
    }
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

/// Parse the fields that the HDMI Forum VSDB (OUI C4-5D-D8) and the Sink Capability Data Block (extended tag 0x79)
/// share after a prefix of three bytes (HDMI 2.1 sec.10.3.2).
auto ParseHdmiForumBlock(std::span<const uint8_t> payload, SinkCaps &caps) -> void {
    caps.hdmiForum = true;
    if (payload.size() >= 5) { // Max_TMDS_Character_Rate
        caps.maxTmdsKhz = std::max(caps.maxTmdsKhz, payload[4] * CEA_TMDS_STEP_KHZ);
    }
    if (payload.size() >= 7) { // Max_FRL_Rate, DC_48bit_420, DC_36bit_420, DC_30bit_420
        caps.maxFrl = std::max(caps.maxFrl, static_cast<uint8_t>(payload[6] >> 4U));
        caps.dc48Yuv420 = caps.dc48Yuv420 || (payload[6] & 0x04U) != 0;
        caps.dc36Yuv420 = caps.dc36Yuv420 || (payload[6] & 0x02U) != 0;
        caps.dc30Yuv420 = caps.dc30Yuv420 || (payload[6] & 0x01U) != 0;
    }
    if (payload.size() >= 8) {
        caps.qms = caps.qms || (payload[7] & 0x40U) != 0;
        caps.allm = caps.allm || (payload[7] & 0x02U) != 0;
    }
    if (payload.size() >= 10) { // VRRmin in bits 5..0, VRRmax in bits 7..6 and the next byte; both zero = no VRR
        caps.vrrMinHz = static_cast<uint8_t>(payload[8] & 0x3FU);
        caps.vrrMaxHz = static_cast<uint16_t>(((payload[8] & 0xC0U) << 2U) | payload[9]);
    }
}

/// The format code of a Short Video Descriptor: 129..192 are 1..64 with the "native" flag (CTA-861-G sec.7.5.1).
[[nodiscard]] auto SvdToVic(uint8_t svd) -> uint8_t { return svd >= 129 && svd <= 192 ? svd & 0x7FU : svd; }

/// Parse a CTA-861 data block with an extended tag, which is @p payload[0].
auto ParseCtaExtendedBlock(std::span<const uint8_t> payload, SinkCaps &caps) -> void {
    const uint8_t tag = payload[0];
    if (tag == 0x01 && payload.size() >= 4) { // Vendor-Specific Video Data Block, OUI LSB-first
        if (payload[1] == 0x8B && payload[2] == 0x84 && payload[3] == 0x90) {
            caps.hdr10Plus = true; // for sinks that list no dynamic metadata type 4
        } else if (payload[1] == 0x46 && payload[2] == 0xD0 && payload[3] == 0x00) {
            caps.dolbyVision = true;
            caps.dvBlockVersion = payload.size() >= 5 ? static_cast<uint8_t>(payload[4] >> 5U) : uint8_t{0};
        }
    } else if (tag == 0x05 && payload.size() >= 2) { // Colorimetry (sec.7.5.6)
        caps.bt2020Ycc = caps.bt2020Ycc || (payload[1] & 0x40U) != 0;
        caps.bt2020Rgb = caps.bt2020Rgb || (payload[1] & 0x80U) != 0;
    } else if (tag == 0x06 && payload.size() >= 3) { // HDR Static Metadata (sec.7.5.13)
        caps.hdr10Pq = caps.hdr10Pq || (payload[1] & 0x04U) != 0;
        caps.hlg = caps.hlg || (payload[1] & 0x08U) != 0;
        caps.maxLumaCode = payload.size() >= 4 ? payload[3] : uint8_t{0};
        caps.maxFallCode = payload.size() >= 5 ? payload[4] : uint8_t{0};
        caps.minLumaCode = payload.size() >= 6 ? payload[5] : uint8_t{0};
    } else if (tag == 0x07) { // HDR Dynamic Metadata (sec.7.5.14)
        // Sub-blocks are (length, type-LSB, type-MSB, data...). Type 1 = SMPTE ST 2094-10, type 2 = ETSI TS 103 433
        // (SL-HDR), type 4 = SMPTE ST 2094-40 (HDR10+). One too short for its type would read the next one's bytes.
        for (size_t pos = 1; pos + 2 < payload.size() && payload[pos] >= 2 && pos + payload[pos] < payload.size();
             pos += 1U + payload[pos]) {
            const unsigned type = payload[pos + 1] | (static_cast<unsigned>(payload[pos + 2]) << 8U);
            caps.dynMetaType1 = caps.dynMetaType1 || type == 1;
            caps.hdr10Plus = caps.hdr10Plus || type == 4;
            // First data byte: low nibble = sub-block version, bits 4/5/6 = SL-HDR1/2/3 (version 1+).
            if (const uint8_t flags = type == 2 && payload[pos] > 2 ? payload[pos + 3] : uint8_t{0};
                (flags & 0x0FU) != 0) {
                caps.slHdr1 = caps.slHdr1 || (flags & 0x10U) != 0;
                caps.slHdr2 = caps.slHdr2 || (flags & 0x20U) != 0;
                caps.slHdr3 = caps.slHdr3 || (flags & 0x40U) != 0;
            }
        }
    } else if (tag == 0x0E) { // YCbCr 4:2:0 Video Data Block (sec.7.5.10)
        std::ranges::transform(payload.subspan(1), std::back_inserter(caps.yuv420OnlyVics), SvdToVic);
    } else if (tag == 0x0F) { // YCbCr 4:2:0 Capability Map (sec.7.5.11)
        caps.yuv420MapAll = caps.yuv420MapAll || payload.size() == 1;
        caps.yuv420Map.insert(caps.yuv420Map.end(), payload.begin() + 1, payload.end());
    } else if (tag == 0x79) {
        ParseHdmiForumBlock(payload, caps);
    }
}

/// Parse a Vendor-Specific Data Block; its first three bytes are the OUI, LSB first.
auto ParseCtaVendorBlock(std::span<const uint8_t> payload, SinkCaps &caps) -> void {
    const unsigned oui = payload[0] | (payload[1] << 8U) | (payload[2] << 16U);
    if (oui == 0x000C03) { // HDMI (HDMI 1.4b sec.8.3.2)
        caps.hdmiVsdb = true;
        if (payload.size() >= 5) {
            caps.hdmiAddress =
                std::format("{}.{}.{}.{}", payload[3] >> 4U, payload[3] & 0x0FU, payload[4] >> 4U, payload[4] & 0x0FU);
        }
        if (payload.size() >= 6) {
            caps.dc48 = caps.dc48 || (payload[5] & 0x40U) != 0;
            caps.dc36 = caps.dc36 || (payload[5] & 0x20U) != 0;
            caps.dc30 = caps.dc30 || (payload[5] & 0x10U) != 0;
            caps.dcY444 = caps.dcY444 || (payload[5] & 0x08U) != 0;
        }
        if (payload.size() >= 7) {
            caps.maxTmdsKhz = std::max(caps.maxTmdsKhz, payload[6] * CEA_TMDS_STEP_KHZ);
        }
        if (payload.size() >= 10 && (payload[7] & 0x80U) != 0) { // Latency_Fields_Present
            caps.videoLatencyCode = payload[8];
            caps.audioLatencyCode = payload[9];
        }
        if (payload.size() >= 8 && (payload[7] & 0x20U) != 0) { // HDMI_Video_present, after the latency fields
            const size_t video = 8U + ((payload[7] & 0x80U) != 0 ? 2U : 0U) + ((payload[7] & 0x40U) != 0 ? 2U : 0U);
            caps.stereo3d = caps.stereo3d || (video < payload.size() && (payload[video] & 0x80U) != 0);
        }
    } else if (oui == 0xC45DD8) {
        ParseHdmiForumBlock(payload, caps);
    } else if (oui == 0x00001A && payload.size() >= 7) { // AMD FreeSync
        caps.freeSyncMinHz = payload[5];
        caps.freeSyncMaxHz = payload[6];
    }
}

/// Parse one CTA-861 extension block (tag 0x02), ORing into @p caps, as a sink may have several. Covers
/// ParseCtaExtension() in src/caps.cpp and adds the fields for the operator.
auto ParseCtaExtension(std::span<const uint8_t> extension, SinkCaps &caps) -> void {
    const size_t dtdOffset = extension[2];
    const size_t dataBlockEnd = dtdOffset == 0 ? EDID_CHECKSUM_OFFSET : dtdOffset;
    if (extension[0] != 0x02 || dataBlockEnd > EDID_CHECKSUM_OFFSET) {
        return;
    }
    caps.basicAudio = caps.basicAudio || (extension[3] & 0x40U) != 0;
    caps.yuv444 = caps.yuv444 || (extension[3] & 0x20U) != 0;
    caps.yuv422 = caps.yuv422 || (extension[3] & 0x10U) != 0;
    size_t offset = 4;
    while (offset < dataBlockEnd) {
        const unsigned tag = extension[offset] >> 5U;
        const size_t length = extension[offset] & 0x1FU;
        // Payloads end at the checksum byte, not at the DTD offset, which some eDP panels declare inside the last data
        // block; amdgpu and edid-decode tolerate that too.
        if (offset + 1 + length > EDID_CHECKSUM_OFFSET) {
            break;
        }
        const std::span<const uint8_t> payload = extension.subspan(offset + 1, length);
        if (tag == 1) { // Audio Data Block
            for (size_t i = 0; i + 3 <= length; i += 3) {
                caps.audio.push_back({payload[i], payload[i + 1], payload[i + 2]});
            }
        } else if (tag == 2) { // Video Data Block (sec.7.5.1)
            std::ranges::transform(payload, std::back_inserter(caps.vics), SvdToVic);
        } else if (tag == 3 && length >= 3) {
            ParseCtaVendorBlock(payload, caps);
        } else if (tag == 4 && length >= 1) { // Speaker Allocation Data Block
            caps.speakers = payload[0];
        } else if (tag == 7 && length >= 1) {
            ParseCtaExtendedBlock(payload, caps);
        }
        offset += 1 + length;
    }
}

/// Parse the EDID base block (VESA EDID 1.4): identity, screen size, color depth, pixel formats, refresh rate range.
auto ParseEdidBaseBlock(std::span<const uint8_t> base, SinkCaps &caps) -> void {
    // Three letters of five bits, 1 = 'A'.
    const unsigned maker = (static_cast<unsigned>(base[8]) << 8U) | base[9];
    for (const unsigned shift : {10U, 5U, 0U}) {
        caps.manufacturer += static_cast<char>('@' + ((maker >> shift) & 0x1FU));
    }
    caps.manufacturer += std::format(", product {:02x}{:02x}", base[11], base[10]);
    const uint8_t week = base[16]; // 0 = not declared, 255 = the year is that of the model
    caps.made = std::format("{}{}", week == 255 ? "model year " : "", 1990 + base[17]);
    if (week >= 1 && week <= 54) {
        caps.made += std::format(" week {}", week);
    }
    caps.edidVersion = std::format("{}.{}", base[18], base[19]);
    if (base[21] != 0 && base[22] != 0) {
        caps.screenSize =
            std::format("{} x {} cm, {:.0f} inch", base[21], base[22], std::hypot(base[21], base[22]) / 2.54);
    }
    caps.continuousFrequency = (base[24] & 0x01U) != 0;
    // The depth and format fields of a digital input exist from EDID 1.4 on. Depth codes 1..6 = 6, 8, 10, 12, 14, 16
    // bpc; 0 = undefined, 7 = reserved.
    if (base[19] >= 4 && (base[20] & 0x80U) != 0) {
        const unsigned depth = (base[20] >> 4U) & 0x07U;
        caps.edidDepthBpc = depth >= 1 && depth <= 6 ? static_cast<uint8_t>(4 + (2 * depth)) : uint8_t{0};
        caps.yuv444 = (base[24] & 0x08U) != 0;
        caps.yuv422 = (base[24] & 0x10U) != 0;
    }
    // Four descriptors of 18 bytes; one whose first three bytes are zero is no timing, and the fourth is its tag.
    for (size_t offset = 54; offset < EDID_EXTENSION_COUNT_OFFSET; offset += 18) {
        const auto descriptor = base.subspan(offset, 18);
        if (descriptor[0] != 0 || descriptor[1] != 0 || descriptor[2] != 0) {
            continue;
        }
        const uint8_t tag = descriptor[3];
        if (tag == 0xFD) { // range limits; flag bits 0 and 1 add 255 to the minimum and the maximum rate
            caps.rangeMinHz = static_cast<uint16_t>(descriptor[5] + ((descriptor[4] & 0x01U) != 0 ? 255U : 0U));
            caps.rangeMaxHz = static_cast<uint16_t>(descriptor[6] + ((descriptor[4] & 0x02U) != 0 ? 255U : 0U));
        } else if (tag == 0xFC) { // product name
            caps.name.clear();
            for (const uint8_t c : descriptor.subspan(5)) {
                if (c == '\n') {
                    break;
                }
                caps.name += c >= 0x20 && c < 0x7F ? static_cast<char>(c) : '?';
            }
            caps.name.erase(caps.name.find_last_not_of(' ') + 1);
        }
    }
}

/// Parse the EDID of a connector with the properties @p props; nullopt without a usable one.
[[nodiscard]] auto ParseConnectorEdid(int fd, const std::vector<PropEntry> &props) -> std::optional<SinkCaps> {
    const PropEntry *const edidProp = FindProp(props, "EDID");
    const DrmBlobPtr blob{edidProp != nullptr && edidProp->value != 0
                              ? drmModeGetPropertyBlob(fd, static_cast<uint32_t>(edidProp->value))
                              : nullptr};
    if (!blob || blob->data == nullptr || blob->length < EDID_BLOCK_BYTES) {
        return std::nullopt;
    }
    SinkCaps caps;
    std::span<const uint8_t> edid{static_cast<const uint8_t *>(blob->data), blob->length};
    ParseEdidBaseBlock(edid.first(EDID_BLOCK_BYTES), caps);
    for (edid = edid.subspan(EDID_BLOCK_BYTES); edid.size() >= EDID_BLOCK_BYTES;
         edid = edid.subspan(EDID_BLOCK_BYTES)) {
        const uint8_t tag = edid[0];
        if (tag == 0x02) {
            AppendItem(caps.extensions, "CTA-861");
            ParseCtaExtension(edid.first(EDID_BLOCK_BYTES), caps);
        } else {
            AppendItem(caps.extensions, tag == 0x70 ? "DisplayID" : std::format("tag {:02x}", tag));
        }
    }
    caps.yuv420Vics = caps.yuv420OnlyVics;
    for (size_t i = 0; i < caps.vics.size(); ++i) {
        const bool mapped = i / 8 < caps.yuv420Map.size() && (caps.yuv420Map.at(i / 8) & (1U << (i % 8))) != 0;
        if (caps.yuv420MapAll || mapped) {
            caps.yuv420Vics.push_back(caps.vics.at(i));
        }
    }
    return caps;
}

/// Print, per resolution, the link of each mode once HDR or 10-bit output asks for more than 8 bpc. Mirrors
/// DisplayCaps::SelectDeepLink() in src/caps.cpp; any driver sends 4:2:0 unasked where the sink takes nothing else or
/// 8-bit RGB does not fit. An estimate, as board and adapter can have limits of their own. @p oldPortKhz: see
/// GetOldHdmiLimitKhz(). @p dithers: the driver dithers to 8 bpc instead of cutting the bits.
auto PrintLinkDepths(const std::string &name, const drmModeConnector &connector, const SinkCaps &sink,
                     const PropEntry *maxBpc, const PropEntry *colorFormat, uint32_t oldPortKhz, bool dithers) -> void {
    PrintSection(name + ": link depth by mode (estimate)");
    const unsigned deepBpc = oldPortKhz != 0 ? 12 : 10;
    // The lower of the two known; 0 = none is, as in SelectDeepLink().
    const auto [lowKhz, highKhz] = std::minmax(oldPortKhz, sink.maxTmdsKhz);
    const uint32_t limitKhz = lowKhz != 0 ? lowKhz : highKhz;
    const std::string shallowLink = dithers ? "8 bpc, dithered" : "8 bpc";
    const bool takesRgb = CanTakeDeepRgb(sink, deepBpc);
    const bool takes420 = deepBpc > 10 ? sink.dc36Yuv420 : sink.dc30Yuv420;
    if (maxBpc == nullptr) {
        PrintRow("Every mode", "8 bpc (the driver has no \"max bpc\" property)");
        return;
    }
    if (maxBpc->range && maxBpc->range->second < deepBpc) {
        PrintRow("Every mode", std::format("{} (\"max bpc\" ends below {})", shallowLink, deepBpc));
        return;
    }
    if (!takesRgb && !takes420) {
        PrintRow("Every mode", std::format("{} (the display declares no {} bpc)", shallowLink, deepBpc));
        return;
    }
    if (!sink.hdmiVsdb && oldPortKhz == 0) {
        PrintRow("Every mode", "10 bpc RGB, up to the pixel clock the DisplayPort link carries");
        return;
    }
    const bool canAsk420 = HasPropValue(colorFormat, "YUV 4:2:0");
    bool missed420 = false;
    std::vector<ResolutionDepths> rows;
    for (const auto &mode : std::span{connector.modes, static_cast<size_t>(std::max(connector.count_modes, 0))}) {
        if ((mode.flags & (DRM_MODE_FLAG_INTERLACE | DRM_MODE_FLAG_3D_MASK)) != 0) {
            continue; // the plugin never picks them for 2D
        }
        auto row = std::ranges::find_if(rows, [&mode](const ResolutionDepths &r) -> bool {
            return r.width == mode.hdisplay && r.height == mode.vdisplay;
        });
        if (row == rows.end()) {
            row = rows.insert(row, ResolutionDepths{.deep = {},
                                                    .deep420 = {},
                                                    .height = mode.vdisplay,
                                                    .shallow = {},
                                                    .shallowClockKhz = 0,
                                                    .width = mode.hdisplay});
        }
        const uint64_t deepClockKhz = (static_cast<uint64_t>(mode.clock) * deepBpc) / 8U;
        const bool takesYuv420 = IsYuv420Mode(sink.yuv420Vics, mode);
        const bool only420 =
            IsYuv420Mode(sink.yuv420OnlyVics, mode) || (takesYuv420 && limitKhz != 0 && mode.clock > limitKhz);
        const bool deep = !only420 && takesRgb && (limitKhz == 0 || deepClockKhz <= limitKhz);
        const bool fits420 = !deep && takes420 && deepClockKhz / 2U <= limitKhz && takesYuv420;
        const bool deep420 = fits420 && (canAsk420 || only420);
        missed420 = missed420 || (fits420 && !deep420);
        auto &rgbRates = deep ? row->deep : row->shallow;
        auto &rates = deep420 ? row->deep420 : rgbRates;
        const double hz = ModeRefreshHz(mode);
        if (std::string label = FormatRefreshHz(hz);
            std::ranges::find(rates, label, &std::pair<double, std::string>::second) == rates.end()) {
            rates.emplace_back(hz, std::move(label));
        }
        if (!deep && !deep420 && !only420) {
            row->shallowClockKhz = std::max(row->shallowClockKhz, mode.clock);
        }
    }
    const auto printRates = [](const ResolutionDepths &row, const std::string &link, auto rates,
                               const std::string &note) -> void {
        std::ranges::sort(rates);
        std::string list;
        for (const auto &rate : rates) {
            list += rate.second + " ";
        }
        if (!rates.empty()) {
            PrintRow(std::format("{}x{}, {}", row.width, row.height, link), list + "Hz" + note);
        }
    };
    for (const auto &row : rows) {
        printRates(row, std::format("{} bpc RGB", deepBpc), row.deep, "");
        printRates(row, std::format("{} bpc YCbCr 4:2:0", deepBpc), row.deep420, "");
        printRates(row, shallowLink, row.shallow,
                   row.shallowClockKhz == 0
                       ? ""
                       : std::format(" ({} bpc RGB needs {:.1f} MHz, the limit is {})", deepBpc,
                                     row.shallowClockKhz * deepBpc / 8.0 / 1000.0, limitKhz / 1000U));
    }
    if (missed420) {
        PrintRow("4K at 50/60 Hz",
                 std::format("{} bpc in YCbCr 4:2:0 if the driver had a \"color format\" property", deepBpc));
    }
    if (oldPortKhz != 0) {
        PrintRow("HDMI port",
                 std::format("8 or 12 bpc, up to {} MHz (Intel display before version 11)", oldPortKhz / 1000U));
    }
}

/// Print the audio formats, which ALSA gets as the ELD and the plugin's passthrough goes by.
auto PrintSinkAudio(const std::string &name, const SinkCaps &caps) -> void {
    PrintSection(name + ": audio (EDID)");
    if (caps.audio.empty()) {
        PrintRow("Formats", caps.basicAudio ? "PCM, 2 channels (basic audio)" : "none");
    }
    for (const auto &[format, rates, detail] : caps.audio) {
        const unsigned code = (format >> 3U) & 0x0FU;
        const unsigned extended = code == 15 ? detail >> 3U : 0U;
        // From MPEG-H on, these bits of an extended format are no plain channel count.
        std::string value = extended <= 10 ? std::format("{} channels, ", (format & 0x07U) + 1) : "";
        constexpr auto kRates = std::to_array<const char *>({"32", "44.1", "48", "88.2", "96", "176.4", "192"});
        for (size_t i = 0; i < kRates.size(); ++i) {
            value += (rates & (1U << i)) != 0 ? std::format("{} ", kRates.at(i)) : "";
        }
        value += "kHz";
        if (code == 1) {
            value +=
                ", " +
                JoinNames(
                    {{(detail & 0x01U) != 0, "16"}, {(detail & 0x02U) != 0, "20"}, {(detail & 0x04U) != 0, "24"}}) +
                " bit";
        } else if (code >= 2 && code <= 8) {
            value += std::format(", {} kbit/s", detail * 8U);
        } else if ((code == 10 || code == 12) && (detail & 0x01U) != 0) {
            value += ", Atmos";
        } else if (code == 11 && (detail & 0x02U) != 0) {
            value += ", DTS:X";
        }
        PrintRow(code == 15 ? ExtendedAudioName(extended) : CEA_AUDIO_FORMATS.at(code), value);
    }
    PrintRow("Speakers", caps.speakers == 0 ? "not declared"
                                            : JoinNames({{(caps.speakers & 0x01U) != 0, "FL/FR"},
                                                         {(caps.speakers & 0x02U) != 0, "LFE"},
                                                         {(caps.speakers & 0x04U) != 0, "FC"},
                                                         {(caps.speakers & 0x08U) != 0, "BL/BR"},
                                                         {(caps.speakers & 0x10U) != 0, "BC"},
                                                         {(caps.speakers & 0x20U) != 0, "FLC/FRC"},
                                                         {(caps.speakers & 0x40U) != 0, "RLC/RRC"}}));
}

/// Print the HDR half of the EDID.
auto PrintSinkHdr(const std::string &name, const SinkCaps &caps) -> void {
    PrintSection(name + ": HDR (EDID)");
    PrintYesNo("HDR10 (PQ)", caps.hdr10Pq);
    PrintYesNo("HLG", caps.hlg);
    PrintYesNo("BT.2020 YCbCr", caps.bt2020Ycc);
    PrintYesNo("BT.2020 RGB", caps.bt2020Rgb);
    PrintYesNo("HDR10+ (ST 2094-40)", caps.hdr10Plus);
    // The version is that of the block layout; "Dolby Vision 2" has no published EDID signaling.
    PrintYesNo("Dolby Vision", caps.dolbyVision,
               caps.dolbyVision ? std::format("EDID block version {}", caps.dvBlockVersion) : std::string{});
    PrintRow("SL-HDR (TS 103 433)",
             JoinNames({{caps.slHdr1, "SL-HDR1"}, {caps.slHdr2, "SL-HDR2"}, {caps.slHdr3, "SL-HDR3"}}));
    PrintYesNo("ST 2094-10 metadata", caps.dynMetaType1);
    // CTA-861-G sec.7.5.13.
    const auto nits = [](uint8_t code) -> double { return code == 0 ? 0 : 50.0 * std::exp2(code / 32.0); };
    const double maxLuma = nits(caps.maxLumaCode);
    const auto luminance = [](double value, int digits) -> std::string {
        return value == 0 ? "not declared" : std::format("{:.{}f} cd/m^2", value, digits);
    };
    PrintRow("Max luminance", luminance(maxLuma, 0));
    PrintRow("Max average luminance", luminance(nits(caps.maxFallCode), 0));
    PrintRow("Min luminance", luminance(maxLuma * std::pow(caps.minLumaCode / 255.0, 2) / 100.0, 3));
}

/// Print who made the display on connector @p name, and what it says about itself.
auto PrintSinkIdentity(const std::string &name, const SinkCaps &caps) -> void {
    PrintSection(name + ": display (EDID)");
    PrintRow("Name", caps.name.empty() ? "not declared" : caps.name);
    PrintRow("Manufacturer", std::format("{}, made {}", caps.manufacturer, caps.made));
    PrintRow("Screen size", caps.screenSize.empty() ? "not declared" : caps.screenSize);
    PrintRow("EDID version", caps.edidVersion);
    PrintRow("EDID extensions", caps.extensions.empty() ? "none" : caps.extensions);
    PrintRow("HDMI address (CEC)", caps.hdmiAddress.empty() ? "not declared" : caps.hdmiAddress);
    // An A/V receiver or a TV may delay the picture; `Audio latency` in the setup menu can make up for it.
    const auto latency = [](uint8_t code) -> std::string {
        return code == 0 || code > 251 ? "unknown" : std::format("{} ms", 2 * (code - 1));
    };
    PrintRow("Latency",
             caps.videoLatencyCode == 0 && caps.audioLatencyCode == 0
                 ? "not declared"
                 : std::format("video {}, audio {}", latency(caps.videoLatencyCode), latency(caps.audioLatencyCode)));
}

/// Print the link half of the EDID: pixel formats, deep color and clock limits.
auto PrintSinkLink(const std::string &name, const SinkCaps &caps) -> void {
    PrintSection(name + ": link (EDID)");
    const char *const version = caps.hdmiForum ? "HDMI 2.x" : "HDMI 1.x";
    PrintYesNo("HDMI display", caps.hdmiVsdb, caps.hdmiVsdb ? version : "");
    PrintRow("Pixel formats", JoinNames({{true, "RGB"},
                                         {caps.yuv444, "YCbCr 4:4:4"},
                                         {caps.yuv422, "YCbCr 4:2:2"},
                                         {!caps.yuv420Vics.empty(), "YCbCr 4:2:0"}}));
    std::string modes420;
    for (const uint8_t vic : caps.yuv420Vics) {
        const auto *const format = std::ranges::find(CEA_YUV420_FORMATS, vic, &Yuv420Format::vic);
        std::string mode = format != CEA_YUV420_FORMATS.end()
                               ? std::format("{}x{}@{}", format->width, format->height, format->hz)
                               : std::format("VIC {}", vic);
        if (std::ranges::find(caps.yuv420OnlyVics, vic) != caps.yuv420OnlyVics.end()) {
            mode += " (only so)";
        }
        // The 64:27 twins of a format name the same mode.
        if (modes420.find(mode) == std::string::npos) {
            AppendItem(modes420, mode);
        }
    }
    PrintRow("Modes in YCbCr 4:2:0", modes420.empty() ? "none" : modes420);
    if (!caps.hdmiVsdb) {
        PrintRow("Color depth", caps.edidDepthBpc == 0
                                    ? "not declared"
                                    : std::format("{} bpc", static_cast<unsigned>(caps.edidDepthBpc)));
        return;
    }
    const std::string deepRgb = JoinNames({{caps.dc30, "10"}, {caps.dc36, "12"}, {caps.dc48, "16"}});
    PrintRow("Deep color, RGB", deepRgb == "none"
                                    ? deepRgb
                                    : std::format("{} bpc{}", deepRgb, caps.dcY444 ? ", also in YCbCr 4:4:4" : ""));
    const std::string deep420 = JoinNames({{caps.dc30Yuv420, "10"}, {caps.dc36Yuv420, "12"}, {caps.dc48Yuv420, "16"}});
    PrintRow("Deep color, YCbCr 4:2:0", deep420 == "none" ? deep420 : deep420 + " bpc");
    // Three channels of 8 bits per clock.
    PrintRow("TMDS clock",
             caps.maxTmdsKhz == 0
                 ? "not declared"
                 : std::format("up to {} MHz: {:.1f} Gbps, in 10 bpc RGB a pixel clock of {:.1f} MHz",
                               caps.maxTmdsKhz / 1000U, caps.maxTmdsKhz * 24.0 / 1e6, caps.maxTmdsKhz * 0.8 / 1000.0));
    if (caps.maxFrl == 0 || caps.maxFrl >= CEA_FRL_RATES.size()) {
        PrintYesNo("HDMI 2.1 FRL", false, caps.maxFrl == 0 ? "" : "reserved code");
    } else {
        // FRL codes 16 bits as 18.
        const auto [lanes, gbps] = CEA_FRL_RATES.at(caps.maxFrl);
        PrintYesNo("HDMI 2.1 FRL", true,
                   std::format("{} lanes x {} Gbps, {:.1f} Gbps net", lanes, gbps, lanes * gbps * 16.0 / 18.0));
    }
    PrintYesNo("HDMI 3D", caps.stereo3d);
}

/// Print the refresh rate ranges: HDMI 2.1 VRR (HF-VSDB), AMD FreeSync (TVs and DP/eDP panels), and the VESA range
/// limits, which with the continuous-frequency flag make a DP/eDP display vrr_capable for the kernel.
auto PrintSinkRefresh(const std::string &name, const SinkCaps &caps) -> void {
    PrintSection(name + ": refresh rates (EDID)");
    const auto range = [](unsigned lowest, unsigned highest, const char *note = "") -> std::string {
        return lowest == 0 || highest == 0 ? "not declared" : std::format("{}-{} Hz{}", lowest, highest, note);
    };
    PrintRow("Range limits (VESA)", range(caps.rangeMinHz, caps.rangeMaxHz,
                                          caps.continuousFrequency ? ", any rate" : ", only the listed modes"));
    PrintRow("AMD FreeSync", range(caps.freeSyncMinHz, caps.freeSyncMaxHz));
    PrintRow("HDMI 2.1 VRR", range(caps.vrrMinHz, caps.vrrMaxHz));
    PrintYesNo("HDMI 2.1 QMS", caps.qms);
    PrintYesNo("Low-latency mode (ALLM)", caps.allm);
}

// ============================================================================
// === DRM CONNECTORS ===
// ============================================================================

/// Kernel-style name of @p connector ("HDMI-A-1", "DP-2"), as the plugin's -c takes it.
[[nodiscard]] auto ConnectorName(const drmModeConnector &connector) -> std::string {
    const char *const typeName = drmModeGetConnectorTypeName(connector.connector_type);
    return std::format("{}-{}", typeName != nullptr ? typeName : "Unknown", connector.connector_type_id);
}

/// The link @p crtc drives now, "unknown" with the cause if the kernel does not tell; @p connectorType: Intel's port
/// clock is the TMDS rate on HDMI, but the rate per lane on DP.
[[nodiscard]] auto FormatKernelLink(const KernelLinks &links, const drmModeCrtc &crtc, uint32_t connectorType)
    -> std::string {
    if (links.source == nullptr) {
        return "unknown (this driver does not tell)";
    }
    if (links.error != 0) {
        const char *hint = "";
        if (links.error == EACCES || links.error == EPERM) {
            hint = geteuid() != 0 ? ", run as root" : ", locked by Secure Boot";
        }
        return std::format("unknown ({}: {}{})", links.source, std::strerror(links.error), hint);
    }
    const auto it = std::ranges::find(links.crtcs, crtc.crtc_id, &KernelLink::crtcId);
    if (it == links.crtcs.end() || it->bpc == 0) {
        return std::format("unknown (not in {})", links.source);
    }
    if (it->pipeBpp == 0) {
        return it->colorspace.empty() ? std::format("{} bpc", it->bpc)
                                      : std::format("{} bpc, signal {}", it->bpc, it->colorspace);
    }
    const char *const dither = it->dither ? "dithered" : "not dithered";
    if (it->portClockKhz == 0) {
        return std::format("{} bpc, {}", it->bpc, dither);
    }
    if (connectorType == DRM_MODE_CONNECTOR_DisplayPort || connectorType == DRM_MODE_CONNECTOR_eDP) {
        // i915 keeps a DP port clock as a tenth of the per-lane link rate: 162000 is 1.62 Gbps.
        return std::format("{} bpc, {}, {} lanes x {:.2f} Gbps", it->bpc, dither, it->lanes,
                           it->portClockKhz / 100000.0);
    }
    // The report does not name the format, and i915 leaves the connector's "output_format" in debugfs at RGB. But it
    // sends nothing else than RGB and 4:2:0, which needs half the rate; 3/4 leaves room for rounded clocks.
    const uint64_t rgbClockKhz = (static_cast<uint64_t>(crtc.mode.clock) * it->bpc) / 8U;
    const bool isYuv420 = it->portClockKhz < rgbClockKhz * 3U / 4U;
    return std::format("{} bpc {}, {}, TMDS {:.2f} MHz", it->bpc, isYuv420 ? "YCbCr 4:2:0" : "RGB", dither,
                       it->portClockKhz / 1000.0);
}

/// One mode as "WxH{p,i}@Hz" with its pixel clock.
[[nodiscard]] auto FormatMode(const drmModeModeInfo &mode) -> std::string {
    return std::format("{}x{}{}@{:.3f} Hz, pixel clock {:.2f} MHz", mode.hdisplay, mode.vdisplay,
                       (mode.flags & DRM_MODE_FLAG_INTERLACE) != 0 ? "i" : "p", ModeRefreshHz(mode),
                       mode.clock / 1000.0);
}

/// The TMDS limit of an HDMI port that has 12 bpc but not 10 (i915 before display version 11), else 0. No property
/// tells the version, but XVYU2101010 planes came with 11 and P010 planes with 10 (Gemini Lake). The first plane has
/// them all.
[[nodiscard]] auto GetOldHdmiLimitKhz(int fd, const drmModeConnector &connector, const std::string &driver)
    -> uint32_t {
    if (driver != "i915" || connector.connector_type != DRM_MODE_CONNECTOR_HDMIA) {
        return 0;
    }
    const DrmPlaneListPtr planes{drmModeGetPlaneResources(fd)};
    const DrmPlanePtr plane{planes && planes->count_planes > 0 ? drmModeGetPlane(fd, *planes->planes) : nullptr};
    if (!plane) {
        return 0;
    }
    const auto lists = [&plane](uint32_t format) -> bool {
        const std::span formats{plane->formats, plane->count_formats};
        return std::ranges::find(formats, format) != formats.end();
    };
    if (lists(DRM_FORMAT_XVYU2101010)) {
        return 0;
    }
    return lists(DRM_FORMAT_P010) ? 594'000 : 300'000;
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

/// Print what the DisplayPort receiver of @p connector takes and the link it was trained to.
auto PrintDpReceiver(int fd, const drmModeConnector &connector) -> void {
    if (connector.connector_type != DRM_MODE_CONNECTOR_DisplayPort &&
        connector.connector_type != DRM_MODE_CONNECTOR_eDP) {
        return;
    }
    const auto receiver = ReadDpReceiver(fd, ConnectorName(connector));
    if (!receiver) {
        return;
    }
    PrintSection(ConnectorName(connector) + ": link (DisplayPort receiver)");
    if (receiver->error != 0) {
        PrintRow("Lanes", std::format("unknown ({}{})", std::strerror(receiver->error),
                                      receiver->error == EACCES || receiver->error == EPERM ? ", run as root" : ""));
        return;
    }
    const auto linkText = [](unsigned lanes, double laneGbps) -> std::string {
        const double net = DpNetGbps(lanes, laneGbps);
        // 30 bits per pixel; the pixel clock covers the blanking already.
        return lanes == 0 || laneGbps == 0
                   ? "off"
                   : std::format("{} lanes x {:.2f} Gbps: {:.1f} Gbps net, in 10 bpc RGB a pixel clock of {:.1f} MHz",
                                 lanes, laneGbps, net, net * 1000.0 / 30.0);
    };
    PrintRow("Possible link", linkText(receiver->maxLaneCount, receiver->maxLaneGbps));
    PrintRow("Current link", linkText(receiver->laneCount, receiver->laneGbps));
    PrintYesNo("Compression (DSC)", receiver->dsc);
}

/// The color tables another program left on the CRTC. The plugin removes them, as a console's gamma table cuts 10-bit
/// output to 8 bits on Intel and turns video green on AMD.
[[nodiscard]] auto ReadColorTables(int fd, const std::vector<PropEntry> &props) -> std::string {
    std::string tables;
    for (const char *const name : {"CTM", "DEGAMMA_LUT", "GAMMA_LUT"}) {
        const PropEntry *const prop = FindProp(props, name);
        if (prop == nullptr || prop->value == 0) {
            continue;
        }
        const DrmBlobPtr blob{drmModeGetPropertyBlob(fd, static_cast<uint32_t>(prop->value))};
        AppendItem(tables, blob && std::string_view{name}.ends_with("LUT")
                               ? std::format("{} ({} entries)", name, blob->length / sizeof(drm_color_lut))
                               : name);
    }
    return tables.empty() ? "none" : tables;
}

/// Print the state of @p connector and what the driver lets a client set on it.
auto PrintOutput(int fd, const drmModeConnector &connector, const std::vector<PropEntry> &props,
                 const KernelLinks &links) -> void {
    PrintSection(ConnectorName(connector) + ": output");
    const std::span modes{connector.modes, static_cast<size_t>(std::max(connector.count_modes, 0))};
    PrintRow("Connector ID", std::to_string(connector.connector_id));
    // Only a flagged mode is preferred: without one, the first is merely the largest.
    for (const auto &mode : modes) {
        if ((mode.type & DRM_MODE_TYPE_PREFERRED) != 0) {
            PrintRow("Preferred mode", FormatMode(mode));
        }
    }
    // The mode scanned out now is on the CRTC behind the active encoder, as the connector has only the mode list.
    const DrmEncoderPtr encoder{connector.encoder_id != 0 ? drmModeGetEncoder(fd, connector.encoder_id) : nullptr};
    const DrmCrtcPtr crtc{encoder && encoder->crtc_id != 0 ? drmModeGetCrtc(fd, encoder->crtc_id) : nullptr};
    if (crtc && crtc->mode_valid != 0) {
        const auto crtcProps = LoadObjectProps(fd, crtc->crtc_id, DRM_MODE_OBJECT_CRTC);
        const PropEntry *const vrr = FindProp(crtcProps, "VRR_ENABLED");
        PrintRow("Current mode", std::format("{}, CRTC {}", FormatMode(crtc->mode), crtc->crtc_id));
        PrintRow("Current link", FormatKernelLink(links, *crtc, connector.connector_type));
        PrintRow("Color tables", ReadColorTables(fd, crtcProps));
        PrintYesNo("VRR in use", vrr != nullptr && vrr->value != 0);
    } else {
        PrintRow("Current mode", "none");
    }
    // The driver's verdict from the sink's EDID and its own scanout support.
    const PropEntry *const vrrCapable = FindProp(props, "vrr_capable");
    PrintYesNo("VRR possible", vrrCapable != nullptr && vrrCapable->value != 0);
    PrintYesNo("HDR metadata", FindProp(props, "HDR_OUTPUT_METADATA") != nullptr);
    if (const PropEntry *const prop = FindProp(props, "Colorspace"); prop != nullptr) {
        // The driver takes either BT.2020 value for either pixel format.
        const bool bt2020 = HasPropValue(prop, "BT2020_YCC") || HasPropValue(prop, "BT2020_RGB");
        PrintRow("Color space", std::format("{} (BT.2020: {})", PropValueLabel(*prop), YesNo(bt2020)));
    } else {
        PrintRow("Color space", "no property");
    }
    // Only a cap: the link may run below it.
    if (const PropEntry *const prop = FindProp(props, "max bpc"); prop != nullptr) {
        PrintRow("Max bpc", prop->range ? std::format("{} (driver range {}-{})", prop->value, prop->range->first,
                                                      prop->range->second)
                                        : std::to_string(prop->value));
    } else {
        PrintRow("Max bpc", "no property");
    }
    if (const PropEntry *const prop = FindProp(props, "color format"); prop != nullptr) {
        std::string offered;
        for (const auto &format : prop->enumNames) {
            AppendItem(offered, format);
        }
        PrintRow("Color format", std::format("{} (driver offers {})", PropValueLabel(*prop), offered));
    } else {
        PrintRow("Color format", "no property, the driver picks RGB where it can");
    }
    // The layouts the plugin uses, for a file that declares 3D.
    for (const auto &[label, layout] :
         std::to_array<std::pair<const char *, uint32_t>>({{"3D side-by-side", DRM_MODE_FLAG_3D_SIDE_BY_SIDE_HALF},
                                                           {"3D top/bottom", DRM_MODE_FLAG_3D_TOP_AND_BOTTOM}})) {
        std::string list;
        for (const auto &mode : modes) {
            if ((mode.flags & DRM_MODE_FLAG_3D_MASK) == layout && (mode.flags & DRM_MODE_FLAG_INTERLACE) == 0) {
                AppendItem(list,
                           std::format("{}x{}@{}", mode.hdisplay, mode.vdisplay, FormatRefreshHz(ModeRefreshHz(mode))));
            }
        }
        PrintRow(label, list.empty() ? "none" : list);
    }
}

/// Print every connector of the card and details of the connected ones, or of @p wanted alone: false if that has no
/// display. @p links: what the CRTCs drive now.
[[nodiscard]] auto ProbeConnectors(int fd, const drmModeRes &resources, const KernelLinks &links,
                                   const std::string &driver, const std::string &wanted) -> bool {
    PrintSection("DRM: connectors");
    std::vector<DrmConnectorPtr> connected;
    for (const uint32_t id :
         std::span{resources.connectors, static_cast<size_t>(std::max(resources.count_connectors, 0))}) {
        DrmConnectorPtr connector{drmModeGetConnector(fd, id)};
        if (!connector) {
            continue;
        }
        const std::string name = ConnectorName(*connector);
        if (connector->connection != DRM_MODE_CONNECTED) {
            PrintRow(name, connector->connection == DRM_MODE_DISCONNECTED ? "disconnected" : "unknown");
            continue;
        }
        PrintRow(name, std::format("connected, {} modes", connector->count_modes));
        if (wanted.empty() || name == wanted) {
            connected.push_back(std::move(connector));
        }
    }
    // The display may be on another card: laptops wire some sockets to a second GPU.
    struct stat fileStat{};
    const std::string card = fstat(fd, &fileStat) == 0 ? std::format("/dev/dri/card{}", minor(fileStat.st_rdev)) : "";
    for (const auto &[otherCard, connector] : ListConnectedDisplays()) {
        if (otherCard != card) {
            PrintRow(connector, std::format("connected to another card, {}", otherCard));
        }
    }
    for (const auto &connector : connected) {
        const std::string name = ConnectorName(*connector);
        const auto props = LoadObjectProps(fd, connector->connector_id, DRM_MODE_OBJECT_CONNECTOR);
        PrintOutput(fd, *connector, props, links);
        if (const auto sink = ParseConnectorEdid(fd, props); sink) {
            PrintSinkIdentity(name, *sink);
            PrintSinkHdr(name, *sink);
            PrintSinkRefresh(name, *sink);
            PrintSinkAudio(name, *sink);
            PrintSinkLink(name, *sink);
            PrintLinkDepths(name, *connector, *sink, FindProp(props, "max bpc"), FindProp(props, "color format"),
                            GetOldHdmiLimitKhz(fd, *connector, driver), driver == "amdgpu");
        } else {
            PrintSection(name + ": display (EDID)");
            PrintRow("Name", "unknown (no readable EDID)");
        }
        PrintDpReceiver(fd, *connector);
    }
    return wanted.empty() || !connected.empty();
}

// ============================================================================
// === DRM PLANES ===
// ============================================================================

/// The formats of @p plane: from IN_FORMATS, which knows modifiers, else the raw list.
[[nodiscard]] auto LoadPlaneFormats(int fd, const drmModePlane &plane, const std::vector<PropEntry> &props)
    -> std::vector<uint32_t> {
    const PropEntry *const inFormats = FindProp(props, "IN_FORMATS");
    const DrmBlobPtr blob{inFormats != nullptr ? drmModeGetPropertyBlob(fd, static_cast<uint32_t>(inFormats->value))
                                               : nullptr};
    // A malformed or future-ABI blob must not cause an out-of-bounds read.
    if (blob && blob->data != nullptr && blob->length >= sizeof(drm_format_modifier_blob)) {
        const auto *header = static_cast<const drm_format_modifier_blob *>(blob->data);
        const size_t offset = header->formats_offset;
        const size_t bytes = size_t{header->count_formats} * sizeof(uint32_t);
        if (offset <= blob->length && bytes <= blob->length - offset) {
            const void *const formats = static_cast<const uint8_t *>(blob->data) + offset;
            const std::span list{static_cast<const uint32_t *>(formats), header->count_formats};
            return {list.begin(), list.end()};
        }
    }
    const std::span list{plane.formats, plane.count_formats};
    return {list.begin(), list.end()};
}

/// Report label for a DRM plane type.
[[nodiscard]] auto PlaneTypeName(uint64_t type) -> const char * {
    switch (type) {
        case DRM_PLANE_TYPE_PRIMARY:
            return "primary";
        case DRM_PLANE_TYPE_OVERLAY:
            return "overlay";
        case DRM_PLANE_TYPE_CURSOR:
            return "cursor";
        default:
            return "unknown type";
    }
}

/// Print each plane: its formats that matter for video and OSD, and the CRTCs it can serve.
auto ProbePlanes(int fd, const drmModeRes &resources) -> void {
    PrintSection("DRM: planes");
    const DrmPlaneListPtr planes{drmModeGetPlaneResources(fd)};
    if (!planes) {
        PrintRow("Planes", std::format("unknown ({})", std::strerror(errno)));
        return;
    }
    const auto crtcIds = std::span{resources.crtcs, static_cast<size_t>(std::clamp(resources.count_crtcs, 0, 32))};
    for (const uint32_t id : std::span{planes->planes, planes->count_planes}) {
        const DrmPlanePtr plane{drmModeGetPlane(fd, id)};
        if (!plane) {
            continue;
        }
        const auto props = LoadObjectProps(fd, id, DRM_MODE_OBJECT_PLANE);
        const auto formats = LoadPlaneFormats(fd, *plane, props);
        const auto lists = [&formats](uint32_t format) -> bool {
            return std::ranges::find(formats, format) != formats.end();
        };
        // NV12 for 8-bit video, P010 for 10 bits and HDR, XRGB2101010 for 10-bit SDR on planes without P010 (Intel
        // before Gemini Lake), ARGB8888 for the OSD.
        std::string text = JoinNames({{lists(DRM_FORMAT_NV12), "NV12"},
                                      {lists(DRM_FORMAT_P010), "P010"},
                                      {lists(DRM_FORMAT_XRGB2101010), "XRGB2101010"},
                                      {lists(DRM_FORMAT_ARGB8888), "ARGB8888"}});
        text += "; CRTC";
        for (size_t i = 0; i < crtcIds.size(); ++i) {
            text += (plane->possible_crtcs & (1U << i)) != 0 ? std::format(" {}", crtcIds[i]) : "";
        }
        text += plane->crtc_id != 0 ? std::format(", in use on {}", plane->crtc_id) : "";
        if (const PropEntry *const encoding = FindProp(props, "COLOR_ENCODING"); encoding != nullptr) {
            // HDR video needs it; the current value does not matter, as the plugin sets its own.
            text += HasPropValue(encoding, "ITU-R BT.2020 YCbCr") ? "; BT.2020" : "; no BT.2020";
        }
        const PropEntry *const type = FindProp(props, "type");
        PrintRow(std::format("Plane {}, {}", id, PlaneTypeName(type != nullptr ? type->value : ~uint64_t{0})), text);
    }
}

// ============================================================================
// === DRM REPORT ===
// ============================================================================

/// The DRM half of the report, of all connectors or only @p connector. False when the node offers no KMS resources or
/// that connector has no display.
[[nodiscard]] auto ProbeDrm(int fd, const std::string &driver, const std::string &connector) -> bool {
    ProbeDrmCaps(fd);
    // amdgpu tries HDMI 2.1 FRL only on request; the other drivers do not say.
    if (const auto mask = ReadSysfsUint("/sys/module/amdgpu/parameters/dcfeaturemask"); driver == "amdgpu" && mask) {
        constexpr uint64_t kFrlMask = 0x400; // DC_FRL_MASK
        const bool allowed = (*mask & kFrlMask) != 0;
        PrintYesNo("HDMI 2.1 FRL", allowed,
                   allowed ? "if the port's VBIOS entry has it" : "amdgpu.dcfeaturemask lacks bit 0x400");
    }
    const std::unique_ptr<drmModeRes, FreeDrm<drmModeFreeResources>> resources{drmModeGetResources(fd)};
    if (!resources) {
        PrintRow("Display outputs", std::format("none (drmModeGetResources failed: {})", std::strerror(errno)));
        return false;
    }
    KernelLinks links;
    if (driver == "amdgpu") {
        links = ReadAmdgpuLinks(fd, *resources);
    } else if (driver == "i915" || driver == "xe") {
        links = ReadIntelLinks(fd);
    }
    const bool found = ProbeConnectors(fd, *resources, links, driver, connector);
    ProbePlanes(fd, *resources);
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
    const int nodeType = drmGetNodeTypeFromFd(fd);
    const bool isPrimary = nodeType == DRM_NODE_PRIMARY;
    if (!isPrimary && nodeType != DRM_NODE_RENDER) {
        (void)std::fprintf(stderr, "ERROR: '%s' is not a DRM primary or render node.\n", path.c_str());
        close(fd);
        return EXIT_FAILURE;
    }
    if (!isPrimary && !arguments->connector.empty()) {
        (void)std::fprintf(stderr, "ERROR: '%s' is a render node, which has no connectors for -c.\n", path.c_str());
        close(fd);
        return EXIT_FAILURE;
    }
    std::printf("vaapivideo-probe: what this GPU and display offer vdr-plugin-vaapivideo\n");
    PrintSection("System");
    if (struct utsname uts{}; uname(&uts) == 0) {
        PrintRow("Kernel", std::format("{} {}, {}", uts.sysname, uts.release, uts.machine));
    }
    const std::string render = isPrimary ? ResolveRenderNode(fd) : path;
    PrintRow("DRM device", isPrimary ? path : "none (a render node: VAAPI only)");
    PrintRow("Render node", render.empty() ? "none" : render);
    const std::string driver = ProbeGpu(fd);
    // A VAAPI failure must not hide the KMS half, which explains many of them.
    bool usable = false;
    if (const int renderFd = render.empty() ? -1 : OpenNode(render); renderFd >= 0) {
        usable = ProbeVaapi(renderFd);
        close(renderFd);
    }
    if (isPrimary) {
        usable = ProbeDrm(fd, driver, arguments->connector) && usable;
    }
    close(fd);
    return usable ? EXIT_SUCCESS : EXIT_FAILURE;
}
