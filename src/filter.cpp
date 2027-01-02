// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file filter.cpp
 * @brief Filter graph construction, frame routing, HDR classification and VPP jobs outside the graphs.
 */

#include "filter.h"
#include "common.h"
#include "config.h"

// C++ Standard Library
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// DRM/KMS
#include <libdrm/drm_mode.h>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/codec_id.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavutil/avutil.h>
#include <libavutil/buffer.h>
#include <libavutil/common.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_vaapi.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>
}
#pragma GCC diagnostic pop

// VAAPI
#include <va/va.h>
#include <va/va_vpp.h>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/remux.h>
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {
/// Source and display rates closer than this (0.2%) count as matched and get no fps filter. Covers the 1000-ppm NTSC
/// gap (59.94 vs. 60), where the filter would only duplicate a frame about every 1000; the A/V sync controller corrects
/// that drift. Far below the smallest real cadence step (50 vs. 60 Hz = 200000 ppm).
constexpr uint64_t FILTER_RATE_MATCH_PPM = 2000;
} // namespace

// ============================================================================
// === FRAME CLASSIFICATION ===
// ============================================================================

auto ApplyColorDefaults(AVFrame *frame, int pictureHeight) noexcept -> void {
    if (frame->colorspace == AVCOL_SPC_UNSPECIFIED) {
        frame->colorspace = pictureHeight > 576 ? AVCOL_SPC_BT709 : AVCOL_SPC_BT470BG;
    }
    if (frame->color_range == AVCOL_RANGE_UNSPECIFIED) {
        frame->color_range = AVCOL_RANGE_MPEG;
    }
}

namespace {

/// True if the frame's luma samples are at least @p minBits wide; false when the pixel format is unknown.
[[nodiscard]] auto IsFrameBitDepthAtLeast(const AVFrame *frame, int minBits) noexcept -> bool {
    const AVPixelFormat swFormat = ResolveSwPixelFormat(frame);
    if (swFormat == AV_PIX_FMT_NONE) [[unlikely]] {
        return false;
    }
    const AVPixFmtDescriptor *descriptor = av_pix_fmt_desc_get(swFormat);
    if (!descriptor || descriptor->nb_components == 0) [[unlikely]] {
        return false;
    }
    return descriptor->comp[0].depth >= minBits;
}

} // namespace

auto ClassifyHdrKind(const AVFrame *frame) noexcept -> StreamHdrKind {
    if (!frame) [[unlikely]] {
        return StreamHdrKind::Sdr;
    }
    if (frame->color_primaries != AVCOL_PRI_BT2020) {
        return StreamHdrKind::Sdr;
    }
    if (!IsFrameBitDepthAtLeast(frame, 10)) {
        return StreamHdrKind::Sdr;
    }
    switch (frame->color_trc) {
        case AVCOL_TRC_SMPTE2084:
            return StreamHdrKind::Hdr10;
        case AVCOL_TRC_ARIB_STD_B67:
            return StreamHdrKind::Hlg;
        default:
            return StreamHdrKind::Sdr;
    }
}

auto ExtractHdrInfo(const AVFrame *frame) noexcept -> HdrStreamInfo {
    HdrStreamInfo hdrInfo{};
    hdrInfo.kind = ClassifyHdrKind(frame);
    if (hdrInfo.kind == StreamHdrKind::Sdr) {
        return hdrInfo; // also the null-frame case
    }
    // The size check guards against header/runtime ABI skew; >= tolerates a larger future layout.
    if (const AVFrameSideData *sideData = av_frame_get_side_data(frame, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA);
        sideData != nullptr && sideData->size >= sizeof(AVMasteringDisplayMetadata)) {
        hdrInfo.hasMastering = true;
        std::memcpy(&hdrInfo.mastering, sideData->data, sizeof(hdrInfo.mastering));
    }
    if (const AVFrameSideData *sideData = av_frame_get_side_data(frame, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL);
        sideData != nullptr && sideData->size >= sizeof(AVContentLightMetadata)) {
        hdrInfo.hasContentLight = true;
        std::memcpy(&hdrInfo.contentLight, sideData->data, sizeof(hdrInfo.contentLight));
    }
    return hdrInfo;
}

auto FrameFormatOf(const AVFrame *frame) noexcept -> FrameFormat {
    return {.colorRange = frame->color_range,
            .colorspace = frame->colorspace,
            .hdrKind = ClassifyHdrKind(frame),
            .height = frame->height,
            .pixelFormat = ResolveSwPixelFormat(frame),
            .sampleAspectDen = frame->sample_aspect_ratio.den,
            .sampleAspectNum = frame->sample_aspect_ratio.num,
            .width = frame->width};
}

auto ResolveSwPixelFormat(const AVFrame *frame) noexcept -> AVPixelFormat {
    if (!frame) [[unlikely]] {
        return AV_PIX_FMT_NONE;
    }
    if (frame->format != AV_PIX_FMT_VAAPI) {
        return static_cast<AVPixelFormat>(frame->format);
    }
    if (!frame->hw_frames_ctx) {
        return AV_PIX_FMT_NONE;
    }
    return HwFramesContextOf(frame->hw_frames_ctx)->sw_format;
}

auto ShowFieldAsFrame(AVCodecID codecId, AVFrame *frame) noexcept -> bool {
    if ((codecId != AV_CODEC_ID_HEVC && codecId != AV_CODEC_ID_VVC) || (frame->flags & AV_FRAME_FLAG_INTERLACED) == 0) {
        return false;
    }
    frame->flags &= ~(AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST);
    const AVRational sampleAspect = frame->sample_aspect_ratio.num > 0 && frame->sample_aspect_ratio.den > 0
                                        ? frame->sample_aspect_ratio
                                        : AVRational{.num = 1, .den = 1};
    frame->sample_aspect_ratio = av_mul_q(sampleAspect, AVRational{.num = 1, .den = 2});
    return true;
}

// ============================================================================
// === FILTER GRAPH TOKEN ===
// ============================================================================

namespace {

/// Frees a filter graph under the VA driver mutex: the last FilterGraphToken can drop on any thread, and
/// avfilter_graph_free() calls into the VA driver. Re-entry by a thread that already holds the mutex is safe:
/// cMutex::Lock() counts it, and in older VDR the ERRORCHECK mutex returns EDEADLK without blocking. No other lock is
/// taken while freeing.
struct FreeFilterGraphLocked {
    /// Borrowed from cVaapiDisplay; outlives every token, as the device destroys the decoder and its frames before the
    /// display.
    cMutex *vaDriverMutex{nullptr};
    /// Free @p graph, locked when vaDriverMutex is set.
    auto operator()(AVFilterGraph *graph) const noexcept -> void {
        // Null when no display supplied the mutex.
        if (vaDriverMutex == nullptr) [[unlikely]] {
            avfilter_graph_free(&graph);
            return;
        }
        const cMutexLock vaLock(vaDriverMutex);
        avfilter_graph_free(&graph);
    }
};

} // namespace

// ============================================================================
// === VIDEO FILTER CHAIN ===
// ============================================================================

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

namespace {

/// SW deinterlacers at field rate, their default. deint=interlaced decides per frame: MPEG-2 toggles progressive_frame
/// per GOP, so a fixed verdict would comb interlaced frames or double-rate progressive ones. w3fdif's filter=simple is
/// lighter than the default complex, with little loss on broadcast.
///@{
constexpr const char *FILTER_SW_DEINT_BWDIF = "bwdif=deint=interlaced";
constexpr const char *FILTER_SW_DEINT_W3FDIF = "w3fdif=filter=simple:deint=interlaced";
///@}

// Option values are integers or fractions, never decimals: FFmpeg's strtod() follows VDR's locale, and under a decimal
// comma "1.2" fails the graph with EINVAL.

/// Software denoise presets: hqdn3d luma_spatial:chroma_spatial:luma_tmp:chroma_tmp.
///@{
constexpr const char *FILTER_SW_DENOISE_MINIMAL = "hqdn3d=1:1:2:2";
constexpr const char *FILTER_SW_DENOISE_ENHANCED = "hqdn3d=2:3/2:4:7/2";
///@}

/// Software debanding: gradfun dithers the 8-bit steps of smooth gradients. It runs before the scale, so the scaler
/// interpolates the dither instead of enlarging the steps.
constexpr const char *FILTER_SW_DEBAND = "gradfun=strength=6/5:radius=16";

/// Software sharpen presets.
///@{
constexpr const char *FILTER_SW_SHARPEN_MILD = "unsharp=3:3:1/4:3:3:0";
constexpr const char *FILTER_SW_SHARPEN_MEDIUM = "unsharp=5:5:1/2:5:5:0";
///@}

/// What is shown of a picture, and how large.
struct PictureFit {
    uint32_t cropHeight{0}; ///< Height after the manual zoom
    uint32_t cropWidth{0};  ///< Width after the manual zoom
    uint32_t cropX{0};      ///< Columns cut off on each side
    uint32_t cropY{0};      ///< Rows cut off at top and bottom
    uint32_t height{0};     ///< Scaled height
    uint32_t width{0};      ///< Scaled width

    /// True if the manual zoom cuts something off.
    [[nodiscard]] auto HasCrop() const noexcept -> bool { return cropX > 0 || cropY > 0; }
    /// True if the scaler receives another size than it puts out.
    [[nodiscard]] auto NeedsResize() const noexcept -> bool { return width != cropWidth || height != cropHeight; }
};

/// Parameters of a graph's source besides its frames context.
struct SourceFormat {
    AVColorRange colorRange{AVCOL_RANGE_UNSPECIFIED}; ///< Left out of the graph while unspecified
    AVColorSpace colorspace{AVCOL_SPC_UNSPECIFIED};   ///< Left out of the graph while unspecified
    AVRational frameRate{.num = 0, .den = 1};         ///< 0/1 = unknown
    int height{0};                                    ///< Picture height
    AVPixelFormat pixelFormat{AV_PIX_FMT_NONE};       ///< AV_PIX_FMT_VAAPI for surfaces
    AVRational sampleAspect{.num = 1, .den = 1};      ///< Sample aspect ratio
    AVRational timeBase{.num = 1, .den = PTSTICKS};   ///< Of the frames' PTS
    int width{0};                                     ///< Picture width
};

/// Best mode in @p supportedMask that ranks no better than @p limitRank (VppDeintMode values), else the cheapest one
/// advertised: an unadvertised mode makes VAAPI reject the whole graph. Rank 0 or an empty mask returns @p gpuMode.
[[nodiscard]] auto ClampDeintMode(std::string_view gpuMode, int limitRank, unsigned supportedMask) -> std::string_view {
    const int firstRank = std::clamp(limitRank, 0, CONFIG_VPP_DEINT_MODE_COUNT - 1);
    if (firstRank == 0 || supportedMask == 0) {
        return gpuMode; // MCDI never limits; an empty mask names no safe mode
    }
    const auto supported = [supportedMask](int rank) -> bool {
        return (supportedMask & (1U << static_cast<unsigned>(rank))) != 0;
    };
    for (int rank = firstRank; rank < CONFIG_VPP_DEINT_MODE_COUNT;
         ++rank) { // best supported mode no better than the limit
        if (supported(rank)) {
            return VppDeintModeName(static_cast<VppDeintMode>(rank));
        }
    }
    for (int rank = CONFIG_VPP_DEINT_MODE_COUNT - 1; rank >= 0; --rank) { // none: the cheapest one on offer
        if (supported(rank)) {
            return VppDeintModeName(static_cast<VppDeintMode>(rank));
        }
    }
    return gpuMode;
}

/// Create and configure the graph @p description; null, and logged, on failure. @p hwFramesRef is the frames context of
/// a source with VAAPI frames, else null. @p threadCount is for software filters, 0 = one per CPU core.
[[nodiscard]] auto CreateFilterGraph(const std::string &description, const AVBufferRef *hwDeviceRef,
                                     AVBufferRef *hwFramesRef, int threadCount)
    -> std::unique_ptr<AVFilterGraph, FreeAVFilterGraph> {
    std::unique_ptr<AVFilterGraph, FreeAVFilterGraph> graph{avfilter_graph_alloc()};
    if (!graph) [[unlikely]] {
        esyslog("vaapivideo/filter: avfilter_graph_alloc failed");
        return nullptr;
    }
    graph->nb_threads = threadCount;

    // Segment API, not avfilter_graph_parse_ptr(), which creates and initializes a filter in one call: the source's
    // frames context and hwupload's device (FFmpeg 8.0+ fails without them) can only be set in between.
    AVFilterGraphSegment *parsedSegment = nullptr;
    int ret = avfilter_graph_segment_parse(graph.get(), description.c_str(), 0, &parsedSegment);
    const std::unique_ptr<AVFilterGraphSegment, FreeAVFilterGraphSegment> segment{parsedSegment};
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to parse graph '%s': %s", description.c_str(), AvErr(ret).data());
        return nullptr;
    }
    ret = avfilter_graph_segment_create_filters(segment.get(), 0);
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to create the filters of graph '%s': %s", description.c_str(),
                AvErr(ret).data());
        return nullptr;
    }

    // In the order of the description; only the configuration adds filters of its own.
    const std::span<AVFilterContext *> graphFilters{graph->filters, graph->nb_filters};
    AVFilterContext *source = graphFilters.front();
    if (hwFramesRef != nullptr) {
        AVBufferSrcParameters *sourceParams = av_buffersrc_parameters_alloc();
        if (sourceParams == nullptr) [[unlikely]] {
            esyslog("vaapivideo/filter: av_buffersrc_parameters_alloc failed");
            return nullptr;
        }
        sourceParams->hw_frames_ctx = hwFramesRef; // borrowed: the source takes its own reference
        ret = av_buffersrc_parameters_set(source, sourceParams);
        av_free(sourceParams);
        if (ret < 0) [[unlikely]] {
            esyslog("vaapivideo/filter: av_buffersrc_parameters_set failed: %s", AvErr(ret).data());
            return nullptr;
        }
    }
    // Only hwupload needs the device; the VAAPI filters take theirs from the input link's hw_frames_ctx, so the extra
    // refs are harmless.
    for (AVFilterContext *filter : graphFilters) {
        filter->hw_device_ctx = av_buffer_ref(hwDeviceRef);
        if (filter->hw_device_ctx == nullptr) [[unlikely]] {
            esyslog("vaapivideo/filter: av_buffer_ref(hwDeviceRef) failed for '%s'", filter->name);
            return nullptr;
        }
    }

    // No pads stay open, as the description has the source and the sink.
    AVFilterInOut *openInputs = nullptr;
    AVFilterInOut *openOutputs = nullptr;
    ret = avfilter_graph_segment_apply(segment.get(), 0, &openInputs, &openOutputs);
    avfilter_inout_free(&openInputs);
    avfilter_inout_free(&openOutputs);
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to init graph '%s': %s", description.c_str(), AvErr(ret).data());
        return nullptr;
    }

    ret = avfilter_graph_config(graph.get(), nullptr);
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to configure graph '%s': %s", description.c_str(), AvErr(ret).data());
        return nullptr;
    }
    return graph;
}

/// The graph "buffer,<filters>,buffersink" as text. pix_fmt as a number, as HW format names differ across FFmpeg
/// versions. colorspace/range only when tagged: without them, the first tagged frame makes buffersrc warn about
/// "changing video frame properties on the fly", and scale_vaapi gets no input matrix.
[[nodiscard]] auto DescribeGraph(const SourceFormat &source, std::span<const std::string> filters) -> std::string {
    std::string description = std::format(
        "buffer=video_size={}x{}:pix_fmt={}:time_base={}/{}:pixel_aspect={}/{}:frame_rate={}/{}", source.width,
        source.height, static_cast<int>(source.pixelFormat), source.timeBase.num, source.timeBase.den,
        source.sampleAspect.num, source.sampleAspect.den, source.frameRate.num, source.frameRate.den);
    if (source.colorspace != AVCOL_SPC_UNSPECIFIED) {
        description += std::format(":colorspace={}", static_cast<int>(source.colorspace));
    }
    if (source.colorRange != AVCOL_RANGE_UNSPECIFIED) {
        description += std::format(":range={}", static_cast<int>(source.colorRange));
    }
    for (const auto &filter : filters) {
        description += ',';
        description += filter;
    }
    return description + ",buffersink";
}

/// The buffersink of a graph from CreateFilterGraph(), its only filter without an output.
[[nodiscard]] auto FindSink(const AVFilterGraph *graph) -> AVFilterContext * {
    const std::span<AVFilterContext *> graphFilters{graph->filters, graph->nb_filters};
    return *std::ranges::find(graphFilters, 0U, &AVFilterContext::nb_outputs);
}

/// Fits a picture of @p srcWidth x @p srcHeight into the video rect, as KMS scans out 1:1.
[[nodiscard]] auto FitPicture(int srcWidth, int srcHeight, AVRational sampleAspect,
                              const cVideoFilterChain::BuildParams &params) -> PictureFit {
    // Even for 4:2:0 chroma, and never a surface of size 0.
    const auto evenAtLeastTwo = [](uint32_t value) noexcept -> uint32_t { return std::max(value & ~1U, 2U); };

    // Manual zoom: a symmetric crop before the scale. Offsets and sizes are even, as an odd one splits a 4:2:0 chroma
    // sample, and the kept region stays >= 2 px. The crop leaves the SAR alone, so the DAR fit below works on the
    // cropped size. 0.499 only guards against the degenerate 0.5; the largest zoom level maps to about 0.167.
    const auto cropOffset = [](uint32_t size, double fraction) noexcept -> uint32_t {
        const uint32_t maxOffset = size > 2U ? (((size - 2U) / 2U) & ~1U) : 0U;
        return std::min(static_cast<uint32_t>(static_cast<double>(size) * std::clamp(fraction, 0.0, 0.499)) & ~1U,
                        maxOffset);
    };
    PictureFit fit{.cropHeight = static_cast<uint32_t>(srcHeight), .cropWidth = static_cast<uint32_t>(srcWidth)};
    fit.cropX = cropOffset(fit.cropWidth, params.cropH);
    fit.cropY = cropOffset(fit.cropHeight, params.cropV);
    if (fit.HasCrop()) {
        fit.cropWidth = evenAtLeastTwo(fit.cropWidth - (2U * fit.cropX));
        fit.cropHeight = evenAtLeastTwo(fit.cropHeight - (2U * fit.cropY));
    }

    // Source DAR divided by the scanout pixel aspect: the shape in raster pixels that looks right on the panel. On an
    // anamorphic timing (720x576 flagged 16:9) a 16:9 source would otherwise letterbox into 720x405, which the TV
    // stretches to full width, 30% too short.
    const uint64_t aspectNum = params.outputPixelAspectNum > 0 ? params.outputPixelAspectNum : 1;
    const uint64_t aspectDen = params.outputPixelAspectDen > 0 ? params.outputPixelAspectDen : 1;
    uint64_t fitNum = static_cast<uint64_t>(fit.cropWidth) * static_cast<uint64_t>(sampleAspect.num) * aspectDen;
    uint64_t fitDen = static_cast<uint64_t>(fit.cropHeight) * static_cast<uint64_t>(sampleAspect.den) * aspectNum;
    // 3D: the TV stretches each half to the screen. Side by side from 2.5:1, or top/bottom under 1.5:1, packs
    // full-resolution eyes: fit one eye, half the frame's aspect on the packed axis.
    if (params.stereo3d == DRM_MODE_FLAG_3D_SIDE_BY_SIDE_HALF && fitNum * 2 >= fitDen * 5) {
        fitDen *= 2;
    } else if (params.stereo3d == DRM_MODE_FLAG_3D_TOP_AND_BOTTOM && fitNum * 2 < fitDen * 3) {
        fitNum *= 2;
    }

    const uint32_t dstWidth = params.outputWidth;
    const uint32_t dstHeight = params.outputHeight;
    fit.width = dstWidth;
    fit.height = dstHeight;
    // Cross-multiplied, to stay free of rounding.
    if (fitNum * dstHeight > fitDen * dstWidth) { // source wider: letterbox
        fit.height = static_cast<uint32_t>(dstWidth * fitDen / fitNum);
    } else if (fitNum * dstHeight < fitDen * dstWidth) { // source narrower: pillarbox
        fit.width = static_cast<uint32_t>(dstHeight * fitNum / fitDen);
    }
    fit.width = evenAtLeastTwo(fit.width);
    fit.height = evenAtLeastTwo(fit.height);

    // Snap to the exact rect within 2.5%, an invisible stretch: H.264 SD signals 16:9 as SAR 16:11, meant for the 704
    // active columns, so all 720 give 1.818:1 and thin black bars, and rounding leaves slivers too. Real
    // letterbox/pillarbox (4:3, 1.85:1, scope) is larger. The <= guards against unsigned underflow, as evenAtLeastTwo()
    // can exceed a 1-px rect.
    constexpr uint32_t kSnapDivisor = 40; // 1/40 = 2.5%
    if (fit.width <= dstWidth && dstWidth - fit.width <= dstWidth / kSnapDivisor) {
        fit.width = evenAtLeastTwo(dstWidth);
    }
    if (fit.height <= dstHeight && dstHeight - fit.height <= dstHeight / kSnapDivisor) {
        fit.height = evenAtLeastTwo(dstHeight);
    }
    return fit;
}

/// Bytes from the first to the last plane of a @p mapped surface.
[[nodiscard]] auto MappedBytes(const AVFrame *mapped) -> size_t {
    const AVPixFmtDescriptor *descriptor = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(mapped->format));
    std::ptrdiff_t bytes = 0;
    for (int plane = 0; plane < av_pix_fmt_count_planes(static_cast<AVPixelFormat>(mapped->format)); ++plane) {
        const int height = plane == 0 ? mapped->height : AV_CEIL_RSHIFT(mapped->height, descriptor->log2_chroma_h);
        bytes = std::max(bytes, mapped->data[plane] - mapped->data[0] +
                                    (static_cast<std::ptrdiff_t>(mapped->linesize[plane]) * height));
    }
    return static_cast<size_t>(bytes);
}

/// scale_vaapi for SDR output: full-range RGB for x2rgb10le, else limited-range BT.709. iHD picks the input matrix by
/// the primaries alone, and takes untagged ones for BT.601, so they are set to fit @p colorspace. BT.709 output names
/// its own, as it would inherit the input's and shift the colors of SD. A @p width and @p height of 0 keep the input's.
[[nodiscard]] auto SdrScaleFilter(AVColorSpace colorspace, uint32_t width, uint32_t height, std::string_view mode,
                                  std::string_view pixelFormat) -> std::string {
    const char *primaries = "bt470bg";
    if (colorspace == AVCOL_SPC_BT709) {
        primaries = "bt709";
    } else if (colorspace == AVCOL_SPC_BT2020_NCL || colorspace == AVCOL_SPC_BT2020_CL) {
        primaries = "bt2020";
    }
    return std::format("setparams=color_primaries={},scale_vaapi=w={}:h={}:mode={}:format={}{}", primaries, width,
                       height, mode, pixelFormat,
                       pixelFormat == "x2rgb10le" ? ":out_color_matrix=gbr:out_range=pc"
                                                  : ":out_color_matrix=bt709:out_color_primaries=bt709:out_range=tv");
}

/// AVBuffer callback: unmap the surface. Locks the VA driver mutex in the frame's opaque, as a software filter drops
/// the picture while it runs unlocked.
auto UnmapSurface(void *opaque, uint8_t * /*data*/) -> void {
    const std::unique_ptr<AVFrame, FreeAVFrame> mapped{static_cast<AVFrame *>(opaque)};
    const cMutexLock vaLock(static_cast<cMutex *>(mapped->opaque));
    av_frame_unref(mapped.get());
}

/// VppDeintMode rank of a user selection for ClampDeintMode().
[[nodiscard]] auto UserDeintRank(DeintMode mode) noexcept -> int {
    switch (mode) {
        case DeintMode::HwMotionAdaptive:
            return static_cast<int>(VppDeintMode::MotionAdaptive);
        case DeintMode::HwWeave:
            return static_cast<int>(VppDeintMode::Weave);
        case DeintMode::HwBob:
            return static_cast<int>(VppDeintMode::Bob);
        default: // Auto, and Sw* where HDR or UHD rules out the software block
            return static_cast<int>(VppDeintMode::MotionCompensated);
    }
}

/// Wait until the GPU has decoded @p frame, without the VA driver mutex; false if it could not decode all of it. A
/// filter would wait under the mutex, and the display thread, which needs that for every picture, could miss its VSync.
/// Mesa besides runs all VPP work in one queue, so scaling an undecoded frame would hold up the blend of a PIP window
/// behind it.
[[nodiscard]] auto WaitForDecode(const AVFrame *frame) -> bool {
    VADisplay vaDisplay =
        static_cast<AVVAAPIDeviceContext *>(HwFramesContextOf(frame->hw_frames_ctx)->device_ctx->hwctx)->display;
    const VAStatus status = vaSyncSurface(vaDisplay, VaSurfaceOf(frame));
    if (status != VA_STATUS_SUCCESS) [[unlikely]] {
        tsyslog("vaapivideo/filter: vaSyncSurface failed: %s", vaErrorStr(status));
    }
    return status == VA_STATUS_SUCCESS;
}

} // namespace

auto cVideoFilterChain::Build(AVFrame *firstFrame, const BuildParams &params) -> bool {
    if (graph) {
        return true;
    }

    if (!firstFrame) [[unlikely]] {
        esyslog("vaapivideo/filter: cannot build the graph -- no first frame");
        return false;
    }
    if (!params.hwDeviceRef) [[unlikely]] {
        esyslog("vaapivideo/filter: cannot build the graph -- no hw device");
        return false;
    }
    if (params.outputWidth == 0 || params.outputHeight == 0) [[unlikely]] {
        esyslog("vaapivideo/filter: cannot build the graph -- zero output size");
        return false;
    }
    const bool compactLog = params.compactLog;

    const int srcWidth = firstFrame->width;
    const int srcHeight = firstFrame->height;
    // streamInterlaced overrides the unreliable per-frame flag (see WantsDeinterlace()).
    const bool interlaced = WantsDeinterlace(firstFrame, params.streamInterlaced);
    const auto srcPixelFormat = static_cast<AVPixelFormat>(firstFrame->format);

    // 1088, not 1080: MPEG-2/H.264 pad the height to 16-px macroblocks.
    const bool isUhd = (srcWidth > 1920 || srcHeight > 1088);
    const bool isSoftwareDecode = (srcPixelFormat != AV_PIX_FMT_VAAPI);
    // A deeper source for HDR or 10-bit output keeps its low bits in system memory; an NV12 step would drop them.
    const bool keepDepth = (params.hdrPassthrough || params.deepOutput) && IsFrameBitDepthAtLeast(firstFrame, 9);
    // RGB has no matrix. Left to the format filters, swscale would convert it with the one of BT.601, unnoticed.
    const AVPixFmtDescriptor *srcDescriptor = av_pix_fmt_desc_get(srcPixelFormat);
    const bool isRgbSource =
        srcDescriptor != nullptr && (srcDescriptor->flags & (AV_PIX_FMT_FLAG_RGB | AV_PIX_FMT_FLAG_PAL)) != 0;

    // An unknown SAR (0/0) counts as square.
    const AVRational sampleAspect{
        .num = firstFrame->sample_aspect_ratio.num > 0 ? firstFrame->sample_aspect_ratio.num : 1,
        .den = firstFrame->sample_aspect_ratio.den > 0 ? firstFrame->sample_aspect_ratio.den : 1};
    const PictureFit fit = FitPicture(srcWidth, srcHeight, sampleAspect, params);
    const bool wantsCrop = fit.HasCrop();
    const bool needsResize = fit.NeedsResize();

    // The mode is explicit, as scale_vaapi defaults to hq, which costs too much GPU time at 4K. So is the size: a GPU
    // crop leaves the link size unchanged, to which w/h default. P010 keeps 10 bits through the VPP: HDR needs them,
    // and 10-bit output keeps the scaler's in-between values that NV12 would round to 8-bit steps.
    const char *deepFormat = params.deepRgb ? "x2rgb10le" : "p010le";
    const char *pixelFormat = (params.hdrPassthrough || params.deepOutput) ? deepFormat : "nv12";
    const char *vppScaleMode = (isUhd || params.scale == ScaleMode::HwFast) ? "fast" : "hq";
    std::string convertFilter;
    std::string scaleFilter;
    if (params.hdrPassthrough) {
        // The colorimetry is pinned, as scale_vaapi's default for it depends on the driver and can silently downgrade
        // HDR output to BT.709.
        const char *transfer = (params.hdrInfo.kind == StreamHdrKind::Hlg) ? "arib-std-b67" : "smpte2084";
        scaleFilter = std::format("scale_vaapi=w={}:h={}:mode={}:format={}:out_color_matrix=bt2020nc"
                                  ":out_color_primaries=bt2020:out_color_transfer={}:out_range=tv",
                                  fit.width, fit.height, vppScaleMode, pixelFormat, transfer);
    } else {
        // BT.601 is converted to BT.709 in a small pass ahead of one that crops or scales, as iHD rounds the matrix so
        // coarsely there that it tints the grays. Its conversion to RGB does not.
        AVColorSpace colorspace = isRgbSource ? AVCOL_SPC_BT709 : firstFrame->colorspace;
        if ((colorspace == AVCOL_SPC_BT470BG || colorspace == AVCOL_SPC_SMPTE170M) && (needsResize || wantsCrop) &&
            !params.deepRgb) {
            convertFilter = SdrScaleFilter(colorspace, 0, 0, vppScaleMode, pixelFormat);
            colorspace = AVCOL_SPC_BT709;
        }
        scaleFilter = SdrScaleFilter(colorspace, fit.width, fit.height, vppScaleMode, pixelFormat);
    }
    // Nothing to scale, crop or convert: behind a node that rendered the picture anew (a deinterlacer, an upload), the
    // scaler would only copy it, 50 times a second for 1080i on a 1080p screen.
    const bool scaleIsCopy = !needsResize && !wantsCrop && !params.hdrPassthrough && !params.deepOutput &&
                             ResolveSwPixelFormat(firstFrame) == AV_PIX_FMT_NV12 &&
                             firstFrame->colorspace == AVCOL_SPC_BT709 && firstFrame->color_range == AVCOL_RANGE_MPEG;

    // Trick and still run a minimal chain: no software block, no fps filter. Trick keeps a frame-rate (1x) deinterlacer
    // against combing; still has none, as a lone frame has no field partner and a temporal deinterlacer's delay would
    // swallow it.
    const bool minimalChain = params.trickMode || params.stillPicture;
    const bool frameRateDeint = params.trickMode;

    // 0 = no node. None on UHD: 4K decode and scale already load the GPU, and another full-frame pass stutters.
    const int gpuDenoiseLevel = (isUhd || minimalChain) ? 0 : params.hwDenoiseLevel;
    const int gpuSharpenLevel = (isUhd || minimalChain) ? 0 : params.hwSharpenLevel;

    // No software block for HDR (it has no P010/BT.2020), UHD (it stutters at 4K) or trick/still.
    const bool swDeintRequested =
        params.userDeintMode == DeintMode::SwBwdif || params.userDeintMode == DeintMode::SwW3fdif;
    const bool swDenoiseRequested =
        params.denoise == DenoiseMode::SwMinimal || params.denoise == DenoiseMode::SwEnhanced;
    // gradfun is 8-bit only, and a reduced FFmpeg build may lack it: an absent filter fails the whole graph. A deeper
    // source needs no gradfun, but for 8-bit output the dither of swscale, as the VPP just cuts the low bits off.
    const bool isDeepSource = IsFrameBitDepthAtLeast(firstFrame, 9);
    const bool gradfunRequested = params.deband && !isDeepSource && avfilter_get_by_name("gradfun") != nullptr;
    const bool ditherRequested = params.deband && isDeepSource && !params.deepOutput;
    const bool swSharpenRequested = params.sharpen == SharpenMode::SwMild || params.sharpen == SharpenMode::SwMedium;
    const bool swScaleRequested = params.scale == ScaleMode::SwQuality || params.scale == ScaleMode::SwFast;
    const bool useSwPost = !minimalChain && !params.hdrPassthrough && !isUhd &&
                           ((swDeintRequested && interlaced) || swDenoiseRequested || gradfunRequested ||
                            ditherRequested || swSharpenRequested || swScaleRequested);
    // The stages deinterlace, denoise, deband, scale, sharpen run in software up to the last software one, the rest on
    // the GPU. So the scale stays there unless it is a software one or a software sharpen pulls it along.
    const bool scaleInSw = useSwPost && (swScaleRequested || swSharpenRequested);
    // A picture in system memory is cropped before the upload, so that zoom adds no GPU readback.
    const bool cropInSw = scaleInSw || (isSoftwareDecode && !useSwPost);

    // DVB streams with variable bit rate may omit the frame rate; 50/1 is the DVB-S/T baseline (25i). It is already a
    // field rate, which fieldRateFactor doubles again: harmless for the fps filter, but fpsDeclared keeps it from the
    // mode matcher.
    const bool fpsDeclared = params.fpsNum > 0;
    const int fpsNum = fpsDeclared ? params.fpsNum : 50;
    const int fpsDen = params.fpsDen > 0 ? params.fpsDen : 1;

    // Upper bound of the output rate, as progressive frames pass 1:1. It doubles only behind a field-rate deinterlacer:
    // trick uses a 1x one, still none, and neither does the GPU path when the driver advertises no mode. Rounded, so
    // NTSC rates (30000/1001) give 30, not 29.
    const bool hasHwDeint = !params.deintMode.empty() && params.deintModeMask != 0U;
    const bool fieldRateDeint = interlaced && !minimalChain && (useSwPost || isSoftwareDecode || hasHwDeint);
    const int fieldRateFactor = fieldRateDeint ? 2 : 1;
    const int64_t outputRateNum = static_cast<int64_t>(fpsNum) * fieldRateFactor;
    const int64_t outputRateDen = std::max<int64_t>(fpsDen, 1);
    const int naturalOutputFps = static_cast<int>((outputRateNum + (outputRateDen / 2)) / outputRateDen);
    // Exact rate ahead of the fps filter, for the test below and the mode matcher.
    const auto outputRateMilliHz =
        static_cast<uint32_t>(((outputRateNum * 1000) + (outputRateDen / 2)) / outputRateDen);
    const uint32_t displayRefreshMilliHz = params.outputRefreshMilliHz;
    const int displayFps = static_cast<int>((displayRefreshMilliHz + 500U) / 1000U);
    // The fps filter goes in when the post-deinterlace rate differs from the display rate. Without it SubmitFrame()'s
    // vsync backpressure paces the decoder thread, so 60 fps on 50 Hz plays at 83% and 24 fps at 208%. With audio, the
    // sync controller corrects that by drops and repeats; video-only playback depends on this filter. Its drops and
    // duplicates give the cadence the display would show anyway. A tolerance, not equality: on a 59.94 Hz mode an exact
    // test would insert the filter for a 59.94 fps source.
    const uint64_t rateDeltaMilliHz = outputRateMilliHz > displayRefreshMilliHz
                                          ? outputRateMilliHz - displayRefreshMilliHz
                                          : static_cast<uint64_t>(displayRefreshMilliHz) - outputRateMilliHz;
    const bool ratesDiffer =
        outputRateMilliHz > 0 && displayRefreshMilliHz > 0 &&
        rateDeltaMilliHz * 1000000ULL > static_cast<uint64_t>(displayRefreshMilliHz) * FILTER_RATE_MATCH_PPM;
    // Trick and still stay at the natural rate.
    const bool insertFpsFilter = !minimalChain && ratesDiffer;
    const int outputFps = insertFpsFilter ? displayFps : naturalOutputFps;

    // Filter chain (comma-joined; useSwPost picks the domain). "|" is the cut between the software graph, which runs
    // without the VA driver mutex, and the GPU graph:
    //   GPU:    [deinterlace_vaapi], or for SW decode [bwdif|yadif] -> format -> [crop] | hwupload;
    //           then [denoise_vaapi] -> [convert] -> [crop] -> [scale_vaapi] -> [sharpness_vaapi] -> [fps]
    //   Hybrid: [bwdif|w3fdif] -> [hqdn3d] -> [gradfun] -> [crop] -> [scale] -> [unsharp] -> format=nv12|p010le
    //           | hwupload -> [denoise_vaapi] -> [convert] -> [crop] -> [scale_vaapi] -> [sharpness_vaapi] -> [fps]
    // [convert] is the scale_vaapi for BT.601, [crop] the manual zoom. The final surface is always VAAPI, for KMS
    // scanout.
    std::vector<std::string> softwareFilters;
    std::vector<std::string> filters;
    // Set below for each software deinterlacer; see HasFrames().
    bool chainHasFrames = insertFpsFilter;
    const std::string cropFilter = std::format("crop={}:{}:{}:{}", fit.cropWidth, fit.cropHeight, fit.cropX, fit.cropY);

    if (isRgbSource) {
        softwareFilters.push_back(std::format("scale=out_color_matrix={}:out_range=tv,format={}",
                                              params.hdrPassthrough ? "bt2020" : "bt709",
                                              keepDepth ? "yuv420p10le" : "yuv420p"));
    }
    if (useSwPost) {
        // --- Software post-processing: one download, one hwupload ---
        // A HW selection forced into software by another choice lands on bwdif.
        if (interlaced) {
            softwareFilters.emplace_back(params.userDeintMode == DeintMode::SwW3fdif ? FILTER_SW_DEINT_W3FDIF
                                                                                     : FILTER_SW_DEINT_BWDIF);
            chainHasFrames = true;
        }
        if (swDenoiseRequested) {
            softwareFilters.emplace_back(params.denoise == DenoiseMode::SwEnhanced ? FILTER_SW_DENOISE_ENHANCED
                                                                                   : FILTER_SW_DENOISE_MINIMAL);
        }
        if (gradfunRequested) {
            softwareFilters.emplace_back(FILTER_SW_DEBAND);
        }
        // swscale only for real work: a resize, a crop, or BT.601 to BT.709 / range normalization.
        if (scaleInSw) {
            if (wantsCrop) {
                softwareFilters.push_back(cropFilter);
            }
            const bool swNeedsScale = needsResize || wantsCrop || firstFrame->colorspace != AVCOL_SPC_BT709 ||
                                      firstFrame->color_range == AVCOL_RANGE_JPEG;
            if (swNeedsScale) {
                // HwFast gets here only when a software sharpen pulled the scale along; honor its "fast".
                const bool fastScale = params.scale == ScaleMode::SwFast || params.scale == ScaleMode::HwFast;
                const char *swScaleFlags = fastScale ? "bilinear" : "lanczos+full_chroma_int+accurate_rnd";
                softwareFilters.push_back(
                    std::format("scale=w={}:h={}:flags={}:in_color_matrix=auto:out_color_matrix=bt709:out_range=tv",
                                fit.width, fit.height, swScaleFlags));
            }
        }
        if (swSharpenRequested) {
            // 10-bit output: unsharp and the swscale ahead of it keep their in-between values.
            if (params.deepOutput) {
                softwareFilters.emplace_back("format=yuv420p10le");
            }
            softwareFilters.emplace_back(params.sharpen == SharpenMode::SwMedium ? FILTER_SW_SHARPEN_MEDIUM
                                                                                 : FILTER_SW_SHARPEN_MILD);
        }
        // -- hwupload --
        // An 8-bit picture the GPU still scales goes up as NV12, as scale_vaapi widens it. Behind a software scale the
        // upload is the final format, but for RGB.
        const bool uploadP010 = keepDepth || (params.deepOutput && scaleInSw);
        softwareFilters.emplace_back(uploadP010 ? "format=p010le" : "format=nv12"); // dithers a deeper picture
        filters.emplace_back("hwupload");
    } else {
        // --- GPU post-processing: zero-copy where possible ---
        if (interlaced && !params.stillPicture) {
            if (isSoftwareDecode) {
                // VAAPI cannot deinterlace a frame in system memory. Normal play: bwdif (2x). Trick:
                // yadif at 1x, only on frames flagged interlaced.
                softwareFilters.emplace_back(frameRateDeint ? "yadif=deint=interlaced" : FILTER_SW_DEINT_BWDIF);
                chainHasFrames = true;
            } else if (frameRateDeint && hasHwDeint) {
                // Trick: bob at frame rate (1x), clamped to an advertised mode, since an unadvertised one fails the
                // whole graph. A temporal fallback adds 1-2 frames of latency, which trick's continuous frame flow
                // absorbs.
                const std::string_view deintMode = ClampDeintMode(
                    VppDeintModeName(VppDeintMode::Bob), static_cast<int>(VppDeintMode::Bob), params.deintModeMask);
                filters.push_back(std::format("deinterlace_vaapi=mode={}:rate=frame:auto=1", deintMode));
            } else if (!frameRateDeint && hasHwDeint) {
                // auto=1 passes progressive frames through, so progressive_frame toggles per GOP need no rebuild.
                const std::string_view deintMode =
                    ClampDeintMode(params.deintMode, UserDeintRank(params.userDeintMode), params.deintModeMask);
                filters.push_back(std::format("deinterlace_vaapi=mode={}:rate=field:auto=1", deintMode));
            }
        }

        if (isSoftwareDecode) {
            // An 8-bit source goes up as NV12 even for 10-bit output, as scale_vaapi widens it.
            softwareFilters.emplace_back(keepDepth ? "format=p010le" : "format=nv12");
            if (wantsCrop) {
                softwareFilters.push_back(cropFilter);
            }
            filters.emplace_back("hwupload");
        }
    }

    // --- GPU tail ---
    if (scaleInSw) {
        // No denoise_vaapi: it belongs before the scale and would need a second round trip.
        if (params.deepRgb) {
            // Only converts to RGB, as swscale has scaled already.
            filters.push_back(SdrScaleFilter(AVCOL_SPC_BT709, fit.width, fit.height, "fast", pixelFormat));
        }
    } else {
        if (gpuDenoiseLevel > 0) {
            filters.push_back(std::format("denoise_vaapi=denoise={}", gpuDenoiseLevel));
        }
        if (!convertFilter.empty()) {
            filters.push_back(convertFilter);
        }
        // On a VAAPI surface crop only sets AVFrame::crop_*, which the next pass reads as the VPP surface_region: that
        // has to be scale_vaapi.
        if (wantsCrop && !cropInSw) {
            filters.push_back(cropFilter);
        }
        // Alone, the scaler stays even as a copy, so that neither reserve nor scanout holds the decoder's own surfaces.
        if (!scaleIsCopy || filters.empty()) {
            filters.push_back(scaleFilter);
        }
    }
    if (gpuSharpenLevel > 0) {
        filters.push_back(std::format("sharpness_vaapi=sharpness={}", gpuSharpenLevel));
    }

    if (params.sdrToHdr != StreamHdrKind::Sdr) {
        // In software, as no VPP converts this way. npl=203: SDR white inside an HDR picture (ITU-R BT.2408).
        // yuv420p10le: zscale has no P010 output and would pick 8 bits.
        filters.push_back(std::format("hwdownload,format=nv12,"
                                      "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv,"
                                      "zscale=primaries=bt2020:transfer={}:matrix=bt2020nc:npl=203,"
                                      "format=yuv420p10le,format=p010le,hwupload",
                                      params.sdrToHdr == StreamHdrKind::Hlg ? "arib-std-b67" : "smpte2084"));
    }

    if (insertFpsFilter) {
        // The exact rate as a fraction: fps=60 on a 59.94 Hz mode makes one frame too many every ~17 s.
        filters.push_back(std::format("fps={}/1000", displayRefreshMilliHz));
    }

    // Packet PTS is 90 kHz (the mediaplayer rebases files).
    SourceFormat source{.colorRange = firstFrame->color_range,
                        .colorspace = firstFrame->colorspace,
                        .frameRate = {.num = fpsNum, .den = fpsDen},
                        .height = srcHeight,
                        .pixelFormat = srcPixelFormat,
                        .sampleAspect = sampleAspect,
                        .width = srcWidth};
    std::string description;
    std::unique_ptr<AVFilterGraph, FreeAVFilterGraph> newSoftwareGraph;
    if (!softwareFilters.empty()) {
        source.pixelFormat = ResolveSwPixelFormat(firstFrame); // of the picture from DownloadFrame()
        description = DescribeGraph(source, softwareFilters);
        newSoftwareGraph = CreateFilterGraph(description, params.hwDeviceRef, nullptr, /*threadCount=*/0);
        if (!newSoftwareGraph) [[unlikely]] {
            return false;
        }
        const AVFilterContext *softwareSink = FindSink(newSoftwareGraph.get());
        source = {.colorRange = av_buffersink_get_color_range(softwareSink),
                  .colorspace = av_buffersink_get_colorspace(softwareSink),
                  .frameRate = av_buffersink_get_frame_rate(softwareSink),
                  .height = av_buffersink_get_h(softwareSink),
                  .pixelFormat = static_cast<AVPixelFormat>(av_buffersink_get_format(softwareSink)),
                  .sampleAspect = av_buffersink_get_sample_aspect_ratio(softwareSink),
                  .timeBase = av_buffersink_get_time_base(softwareSink),
                  .width = av_buffersink_get_w(softwareSink)};
        description += " | ";
    }
    const std::string gpuDescription = DescribeGraph(source, filters);
    description += gpuDescription;
    // Local until configured: every failure path frees it, and IsBuilt() never sees a half-built chain. Only the
    // conversion to HDR runs in software here; any other graph would just keep a thread per CPU core idle.
    std::unique_ptr<AVFilterGraph, FreeAVFilterGraph> newGraph =
        CreateFilterGraph(gpuDescription, params.hwDeviceRef, newSoftwareGraph ? nullptr : firstFrame->hw_frames_ctx,
                          /*threadCount=*/params.sdrToHdr == StreamHdrKind::Sdr ? 1 : 0);
    if (!newGraph) [[unlikely]] {
        return false;
    }

    // Committed only once the graph is configured: the reverse-trick flush decides on hasFrames, which must not
    // describe a failed chain.
    bufferSrcCtx = newGraph->filters[0];
    bufferSinkCtx = FindSink(newGraph.get());
    if (newSoftwareGraph) {
        softwareSrcCtx = newSoftwareGraph->filters[0];
        softwareSinkCtx = FindSink(newSoftwareGraph.get());
        softwareGraph = std::move(newSoftwareGraph);
    }
    inputFormat = FrameFormatOf(firstFrame);
    mapsSurfaces = params.mapsSurfaces;
    vaDriverMutex = params.vaDriverMutex;
    hasFrames = chainHasFrames;
    outputFrameMs = outputFps > 0 ? std::max(1, 1000 / outputFps) : 20; // 50 fps fallback
    // Only a declared frame rate reaches the mode matcher: for an interlaced stream the 50/1 fallback would report 100
    // Hz and could drive a 100 Hz mode above the operator's refresh cap, which exempts the source rate itself. 0 makes
    // the device restore the default mode.
    naturalRateMilliHz.store(fpsDeclared ? outputRateMilliHz : 0, std::memory_order_relaxed);

    // From here the chain and every frame it produces (FilterGraphToken) own the graph jointly.
    graph = std::shared_ptr<AVFilterGraph>(newGraph.release(), FreeFilterGraphLocked{params.vaDriverMutex});

    // A compact rebuild identical to the previous build logs nothing, as reverse trick rebuilds the same graph every
    // keyframe step.
    if (compactLog && description == lastDescription) {
        return true;
    }
    lastDescription = description;

    const char *cadenceTag = "";
    if (insertFpsFilter) {
        if (outputRateMilliHz < displayRefreshMilliHz) {
            // "duplicated" only when the display rate is a whole multiple of the source rate; anything else shows an
            // uneven, 3:2-style pattern. Same tolerance as the match test, so rounding does not mislabel 23.976 into
            // 59.94.
            const uint64_t multiple =
                (static_cast<uint64_t>(displayRefreshMilliHz) + (outputRateMilliHz / 2)) / outputRateMilliHz;
            const uint64_t ideal = multiple * outputRateMilliHz;
            const uint64_t deviation =
                ideal > displayRefreshMilliHz ? ideal - displayRefreshMilliHz : displayRefreshMilliHz - ideal;
            const bool wholeMultiple =
                multiple >= 1 &&
                deviation * 1000000ULL <= static_cast<uint64_t>(displayRefreshMilliHz) * FILTER_RATE_MATCH_PPM;
            cadenceTag = wholeMultiple ? ", duplicated" : ", uneven cadence";
        } else {
            cadenceTag = ", decimated";
        }
    }
    // "deinterlaced" describes the chain, not the source.
    const bool chainDeinterlaces = interlaced && !params.stillPicture && (useSwPost || isSoftwareDecode || hasHwDeint);
    const std::string fpsLabel =
        fpsDeclared ? std::format("@{:.3f}Hz", static_cast<double>(fpsNum) / fpsDen) : std::string{};
    const std::string sampleAspectLabel = sampleAspect.num != sampleAspect.den
                                              ? std::format(" SAR {}:{}", sampleAspect.num, sampleAspect.den)
                                              : std::string{};
    const std::string summary =
        std::format("{}x{}{}{} -> {}x{} {}, format={}{}{}", srcWidth, srcHeight, fpsLabel, sampleAspectLabel, fit.width,
                    fit.height, params.hdrPassthrough ? StreamHdrKindName(params.hdrInfo.kind) : "SDR", pixelFormat,
                    chainDeinterlaces ? ", deinterlaced" : "", cadenceTag);
    // The source args carry what the summary leaves out: pixel format, time base, color matrix and range.
    if (!compactLog) {
        isyslog("vaapivideo/filter: built graph -- %s", summary.c_str());
        dsyslog("vaapivideo/filter: graph chain -- '%s'", description.c_str());
    } else {
        dsyslog("vaapivideo/filter: rebuilt graph -- %s, chain='%s'", summary.c_str(), description.c_str());
    }
    return true;
}

auto cVideoFilterChain::Reset() noexcept -> void {
    bufferSrcCtx = nullptr;
    bufferSinkCtx = nullptr;
    softwareSrcCtx = nullptr;
    softwareSinkCtx = nullptr;
    softwareGraph.reset(); // not part of the token: its pictures are in system memory
    hasFrames = false;
    outputFrameMs = 20;
    naturalRateMilliHz.store(0, std::memory_order_relaxed);
    // With nothing in flight this is the last reference and frees the graph here.
    graph.reset();
}

// ============================================================================
// === FRAME I/O ===
// ============================================================================

auto cVideoFilterChain::DownloadFrame(const AVFrame *frame) -> std::unique_ptr<AVFrame, FreeAVFrame> {
    std::unique_ptr<AVFrame, FreeAVFrame> picture{av_frame_alloc()};
    if (!picture) [[unlikely]] {
        return nullptr;
    }
    const cMutexLock vaLock(vaDriverMutex);
    if (mapsSurfaces) {
        std::unique_ptr<AVFrame, FreeAVFrame> mapping{av_frame_alloc()};
        const int ret = mapping ? av_hwframe_map(mapping.get(), frame, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_DIRECT)
                                : AVERROR(ENOMEM);
        if (ret >= 0) [[likely]] {
            AVFrame *mapped = mapping.release(); // UnmapSurface() owns it now
            mapped->opaque = vaDriverMutex;
            picture->format = mapped->format;
            picture->width = mapped->width;
            picture->height = mapped->height;
            std::ranges::copy(mapped->data, picture->data);
            std::ranges::copy(mapped->linesize, picture->linesize);
            // Read-only, so that no filter works in place on the decoder's reference picture.
            picture->buf[0] =
                av_buffer_create(mapped->data[0], MappedBytes(mapped), UnmapSurface, mapped, AV_BUFFER_FLAG_READONLY);
            if (picture->buf[0] == nullptr) [[unlikely]] {
                UnmapSurface(mapped, nullptr);
                return nullptr;
            }
        } else {
            dsyslog("vaapivideo/filter: av_hwframe_map failed: %s -- copying the pictures", AvErr(ret).data());
            mapsSurfaces = false;
        }
    }
    if (!mapsSurfaces) {
        if (const int ret = av_hwframe_transfer_data(picture.get(), frame, 0); ret < 0) [[unlikely]] {
            dsyslog("vaapivideo/filter: av_hwframe_transfer_data failed: %s", AvErr(ret).data());
            return nullptr;
        }
    }
    // Last, as av_hwframe_transfer_data() overwrites the whole frame.
    return av_frame_copy_props(picture.get(), frame) < 0 ? nullptr : std::move(picture);
}

auto cVideoFilterChain::ReceiveFrame(AVFrame *out) noexcept -> int {
    if (!graph || !bufferSinkCtx) [[unlikely]] {
        return AVERROR(EINVAL);
    }
    int ret = 0;
    while (true) {
        {
            const cMutexLock vaLock(vaDriverMutex);
            ret = av_buffersink_get_frame(bufferSinkCtx, out);
        }
        if (ret != AVERROR(EAGAIN) || !softwareGraph) {
            break;
        }
        // Without the mutex, as the software filters run in this call, for one picture.
        ret = av_buffersink_get_frame(softwareSinkCtx, out);
        if (ret < 0 && ret != AVERROR_EOF) {
            break;
        }
        // This only queues, so it needs no mutex either: hwupload runs in the next round. nullptr passes the EOS on.
        ret = av_buffersrc_add_frame_flags(bufferSrcCtx, ret == AVERROR_EOF ? nullptr : out, 0);
        if (ret < 0) [[unlikely]] {
            av_frame_unref(out); // a refused picture is still ours
            break;
        }
    }
    if (ret < 0) {
        return ret;
    }
    // The sink's time base is not the source's 1/90k (halved by a field-rate deinterlacer, 1/rate behind fps). Rescale
    // rather than relabel: only a temporal filter knows which frame it emitted.
    const AVRational sinkTimeBase = av_buffersink_get_time_base(bufferSinkCtx);
    constexpr AVRational kPtsTimeBase{.num = 1, .den = PTSTICKS};
    if (out->pts != AV_NOPTS_VALUE) {
        out->pts = av_rescale_q(out->pts, sinkTimeBase, kPtsTimeBase);
    }
    if (out->duration > 0) {
        out->duration = av_rescale_q(out->duration, sinkTimeBase, kPtsTimeBase);
    }
    out->time_base = kPtsTimeBase;
    return ret;
}

auto cVideoFilterChain::SendFrame(AVFrame *frame) -> int {
    if (!graph || !bufferSrcCtx) [[unlikely]] {
        return AVERROR(EINVAL);
    }
    // Both graphs only queue, so this needs no mutex: their filters run in ReceiveFrame().
    AVFilterContext *src = softwareGraph ? softwareSrcCtx : bufferSrcCtx;
    if (frame == nullptr) {
        return av_buffersrc_add_frame_flags(src, nullptr, 0); // EOS: buffersrc hands the flags to av_buffersrc_close()
    }
    if (frame->format == AV_PIX_FMT_VAAPI) {
        const bool intact = WaitForDecode(frame);
        if (softwareGraph) {
            // The driver does not hand out a picture damaged in transmission. Leave it out and keep the graph.
            if (!intact) [[unlikely]] {
                return 0;
            }
            const auto picture = DownloadFrame(frame);
            return picture ? av_buffersrc_add_frame_flags(src, picture.get(), 0) : AVERROR_EXTERNAL;
        }
    }
    return av_buffersrc_add_frame_flags(src, frame, AV_BUFFERSRC_FLAG_KEEP_REF); // the caller keeps its frame
}

// ============================================================================
// === VPP CONTEXT ===
// ============================================================================

namespace {
/// Create a pool of @p surfaceCount VAAPI surfaces in @p framesRef; 0 or an AVERROR (VA driver mutex held).
[[nodiscard]] auto CreateSurfacePool(AVBufferRef *hwDeviceRef, AVPixelFormat swFormat, int width, int height,
                                     int surfaceCount, std::unique_ptr<AVBufferRef, FreeAVBufferRef> &framesRef)
    -> int {
    framesRef.reset(av_hwframe_ctx_alloc(hwDeviceRef));
    if (!framesRef) [[unlikely]] {
        return AVERROR(ENOMEM);
    }
    auto *frames = HwFramesContextOf(framesRef.get());
    frames->format = AV_PIX_FMT_VAAPI;
    frames->sw_format = swFormat;
    frames->width = width;
    frames->height = height;
    frames->initial_pool_size = surfaceCount;
    return av_hwframe_ctx_init(framesRef.get());
}
} // namespace

auto UploadFrame(AVBufferRef *hwDeviceRef, const AVFrame *swFrame, std::unique_ptr<AVFrame, FreeAVFrame> &surface)
    -> int {
    std::unique_ptr<AVBufferRef, FreeAVBufferRef> framesRef; // the frame keeps the pool alive
    if (const int ret = CreateSurfacePool(hwDeviceRef, static_cast<AVPixelFormat>(swFrame->format), swFrame->width,
                                          swFrame->height, 1, framesRef);
        ret < 0) [[unlikely]] {
        return ret;
    }
    surface.reset(av_frame_alloc());
    if (!surface) [[unlikely]] {
        return AVERROR(ENOMEM);
    }
    if (const int ret = av_hwframe_get_buffer(framesRef.get(), surface.get(), 0); ret < 0) [[unlikely]] {
        return ret;
    }
    return av_hwframe_transfer_data(surface.get(), swFrame, 0);
}

cVppContext::cVppContext(cMutex &vaDriverMutexArg) : vaDriverMutex(&vaDriverMutexArg) {}

cVppContext::~cVppContext() noexcept {
    const cMutexLock lock(vaDriverMutex);
    if (vaContext != VA_INVALID_ID) {
        if (const VAStatus status = vaDestroyContext(vaDisplay, vaContext); status != VA_STATUS_SUCCESS) [[unlikely]] {
            esyslog("vaapivideo/filter: vaDestroyContext failed: %s", vaErrorStr(status));
        }
    }
    if (vaConfig != VA_INVALID_ID) {
        if (const VAStatus status = vaDestroyConfig(vaDisplay, vaConfig); status != VA_STATUS_SUCCESS) [[unlikely]] {
            esyslog("vaapivideo/filter: vaDestroyConfig failed: %s", vaErrorStr(status));
        }
    }
    framesRef.reset(); // the last reference destroys the surfaces, which needs the lock too
}

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

auto cVppContext::Initialize(AVBufferRef *hwDeviceRef, AVPixelFormat swFormat, int width, int height, int surfaceCount)
    -> std::string {
    const std::unique_ptr<AVFrame, FreeAVFrame> surface{av_frame_alloc()};
    if (!surface) [[unlikely]] {
        return "out of memory";
    }
    // The sequence of FFmpeg's VPP filters (pool, config, context on one of its surfaces): a VPP context made otherwise
    // on the shared VADisplay breaks later ones on iHD (see ProbeGpuCaps()).
    const cMutexLock lock(vaDriverMutex);
    if (const int ret = CreateSurfacePool(hwDeviceRef, swFormat, width, height, surfaceCount, framesRef); ret < 0)
        [[unlikely]] {
        return std::format("surface pool: {}", AvErr(ret).data());
    }
    if (const int ret = GetSurface(surface.get()); ret < 0) [[unlikely]] {
        return std::format("surface: {}", AvErr(ret).data());
    }
    vaDisplay = static_cast<AVVAAPIDeviceContext *>(HwFramesContextOf(framesRef.get())->device_ctx->hwctx)->display;
    if (const VAStatus status = vaCreateConfig(vaDisplay, VAProfileNone, VAEntrypointVideoProc, nullptr, 0, &vaConfig);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        vaConfig = VA_INVALID_ID;
        return std::format("config: {}", vaErrorStr(status));
    }
    VASurfaceID target = VaSurfaceOf(surface.get());
    if (const VAStatus status =
            vaCreateContext(vaDisplay, vaConfig, width, height, VA_PROGRESSIVE, &target, 1, &vaContext);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        vaContext = VA_INVALID_ID;
        return std::format("context: {}", vaErrorStr(status));
    }
    return {};
}

// ============================================================================
// === RENDERING ===
// ============================================================================

auto cVppContext::CanBlendAlpha() const -> bool {
    const cMutexLock lock(vaDriverMutex);
    VAProcPipelineCaps caps{};
    if (const VAStatus status = vaQueryVideoProcPipelineCaps(vaDisplay, vaContext, nullptr, 0, &caps);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        dsyslog("vaapivideo/filter: vaQueryVideoProcPipelineCaps failed: %s", vaErrorStr(status));
        return false;
    }
    return (caps.blend_flags & VA_BLEND_GLOBAL_ALPHA) != 0;
}

auto cVppContext::GetSurface(AVFrame *frame) -> int {
    const cMutexLock lock(vaDriverMutex);
    return av_hwframe_get_buffer(framesRef.get(), frame, 0);
}

auto cVppContext::HasFormat(AVPixelFormat swFormat, int width, int height) const -> bool {
    const auto *frames = HwFramesContextOf(framesRef.get());
    return frames->sw_format == swFormat && frames->width == width && frames->height == height;
}

auto cVppContext::Render(const AVFrame *output, std::span<VAProcPipelineParameterBuffer> layers) -> VAStatus {
    const cMutexLock lock(vaDriverMutex);
    VAStatus status = vaBeginPicture(vaDisplay, vaContext, VaSurfaceOf(output));
    if (status != VA_STATUS_SUCCESS) [[unlikely]] {
        return status;
    }
    buffers.clear();
    // One call per layer, as va_vpp.h wants it.
    for (VAProcPipelineParameterBuffer &layer : layers) {
        VABufferID buffer = VA_INVALID_ID;
        status =
            vaCreateBuffer(vaDisplay, vaContext, VAProcPipelineParameterBufferType, sizeof(layer), 1, &layer, &buffer);
        if (status == VA_STATUS_SUCCESS) {
            buffers.push_back(buffer);
            status = vaRenderPicture(vaDisplay, vaContext, &buffer, 1);
        }
        if (status != VA_STATUS_SUCCESS) [[unlikely]] {
            break;
        }
    }
    const VAStatus endStatus = vaEndPicture(vaDisplay, vaContext); // a begun picture is ended even after an error
    for (const VABufferID buffer : buffers) {
        (void)vaDestroyBuffer(vaDisplay, buffer);
    }
    return status == VA_STATUS_SUCCESS ? endStatus : status;
}
