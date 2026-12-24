// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file filter.cpp
 * @brief VAAPI VPP filter chain implementation: graph construction, frame routing, and HDR helpers.
 */

#include "filter.h"

#include "common.h"
#include "config.h"

// C++ Standard Library
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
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
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavutil/avutil.h>
#include <libavutil/buffer.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>
}
#pragma GCC diagnostic pop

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
/// Source and display rates closer than this (0.2%) count as matched, so no fps re-timing filter is
/// emitted. Wide enough for the 1000-ppm NTSC gap (59.94 vs. 60), where an exact test would insert a
/// filter that duplicates a frame every ~1000; the residual drift stays far below a frame per minute
/// and the A/V sync controller corrects it. Must stay well under the smallest real cadence step
/// (50 vs. 60 Hz = 200000 ppm) so true mismatches still get the filter.
constexpr uint64_t FILTER_RATE_MATCH_TOLERANCE_PPM = 2000;
} // namespace

// ============================================================================
// === FRAME CLASSIFICATION ===
// ============================================================================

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
    HdrStreamInfo info{};
    info.kind = ClassifyHdrKind(frame);
    if (info.kind == StreamHdrKind::Sdr) {
        return info; // also the null-frame case
    }
    // Size check against header/runtime ABI skew: FFmpeg promises sizeof(AVMastering...), and >=
    // tolerates a larger future layout.
    if (const AVFrameSideData *sd = av_frame_get_side_data(frame, AV_FRAME_DATA_MASTERING_DISPLAY_METADATA);
        sd != nullptr && sd->size >= sizeof(AVMasteringDisplayMetadata)) {
        info.hasMasteringDisplay = true;
        std::memcpy(&info.mastering, sd->data, sizeof(info.mastering));
    }
    if (const AVFrameSideData *sd = av_frame_get_side_data(frame, AV_FRAME_DATA_CONTENT_LIGHT_LEVEL);
        sd != nullptr && sd->size >= sizeof(AVContentLightMetadata)) {
        info.hasContentLight = true;
        std::memcpy(&info.contentLight, sd->data, sizeof(info.contentLight));
    }
    return info;
}

auto IsFrameBitDepthAtLeast(const AVFrame *frame, int minBits) noexcept -> bool {
    const AVPixelFormat swFmt = ResolveSwPixFmt(frame);
    if (swFmt == AV_PIX_FMT_NONE) [[unlikely]] {
        return false;
    }
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(swFmt);
    if (!desc || desc->nb_components == 0) [[unlikely]] {
        return false;
    }
    return desc->comp[0].depth >= minBits;
}

auto ResolveSwPixFmt(const AVFrame *frame) noexcept -> AVPixelFormat {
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

// ============================================================================
// === FILTER GRAPH TOKEN ===
// ============================================================================

auto FreeFilterGraphLocked::operator()(AVFilterGraph *graph) const noexcept -> void {
    // Locked for the VA calls in the teardown (see the struct doc); a null mutex means no display
    // supplied one.
    if (vaDriverMutex == nullptr) [[unlikely]] {
        avfilter_graph_free(&graph);
        return;
    }
    const cMutexLock vaLock(vaDriverMutex);
    avfilter_graph_free(&graph);
}

// ============================================================================
// === VIDEO FILTER CHAIN ===
// ============================================================================

// ============================================================================
// === GRAPH LIFECYCLE ===
// ============================================================================

namespace {

///@{
/// SW deinterlacers at field rate (2x, like deinterlace_vaapi=rate=field). deint=interlaced decides per
/// frame from the picture's flag: MPEG-2 toggles progressive_frame per GOP, so a fixed verdict would comb
/// the interlaced frames or needlessly double-rate the progressive ones. mode/parity keep their
/// field-rate defaults; w3fdif filter=simple (2+3 taps) is lighter than the default complex (4+5) with
/// little loss on broadcast.
constexpr const char *FILTER_SW_DEINT_BWDIF = "bwdif=deint=interlaced";
constexpr const char *FILTER_SW_DEINT_W3FDIF = "w3fdif=filter=simple:deint=interlaced";
///@}

// Option values are integers or fractions, never decimals: FFmpeg reads them with strtod(), which follows VDR's
// locale, so under a decimal comma "1.2" stops at the '.' and the graph fails with EINVAL.

///@{
/// Software denoise (hqdn3d luma_spatial:chroma_spatial:luma_tmp:chroma_tmp) presets.
constexpr const char *FILTER_SW_DENOISE_MINIMAL = "hqdn3d=1:1:2:2";
constexpr const char *FILTER_SW_DENOISE_ENHANCED = "hqdn3d=2:3/2:4:7/2";
///@}

/// Software debanding: gradfun dithers the 8-bit steps a broadcast encoder leaves in smooth gradients. At the
/// source resolution, before the scale, so the scaler interpolates the dither instead of enlarging the steps.
constexpr const char *FILTER_SW_DEBAND = "gradfun=strength=6/5:radius=16";

///@{
/// Software sharpen (unsharp) presets.
constexpr const char *FILTER_SW_SHARPEN_MILD = "unsharp=3:3:1/4:3:3:0";
constexpr const char *FILTER_SW_SHARPEN_MEDIUM = "unsharp=5:5:1/2:5:5:0";
///@}

/// Pick the deinterlace_vaapi mode for rank @p capRank from the modes the driver advertises in
/// @p supportedMask. A VppDeintMode value is its rank (lower = better, see config.h); rank 0 (MCDI,
/// "best advertised") or an empty mask returns @p gpuMode unchanged. An unadvertised mode makes
/// VAAPI reject the whole graph, and a GPU may expose just one.
[[nodiscard]] auto ClampDeinterlaceMode(std::string_view gpuMode, int capRank, unsigned supportedMask)
    -> std::string_view {
    const int cap = std::clamp(capRank, 0, CONFIG_VPP_DEINT_MODE_COUNT - 1);
    if (cap == 0 || supportedMask == 0) {
        return gpuMode; // MCDI never limits; an empty mask means we can't safely pick a mode
    }
    const auto isSupported = [supportedMask](int rank) -> bool {
        return (supportedMask & (1U << static_cast<unsigned>(rank))) != 0;
    };
    for (int rank = cap; rank < CONFIG_VPP_DEINT_MODE_COUNT; ++rank) { // best supported mode no better than the cap
        if (isSupported(rank)) {
            return VppDeintModeArg(static_cast<VppDeintMode>(rank));
        }
    }
    for (int rank = CONFIG_VPP_DEINT_MODE_COUNT - 1; rank >= 0; --rank) { // cap unreachable: cheapest mode on offer
        if (isSupported(rank)) {
            return VppDeintModeArg(static_cast<VppDeintMode>(rank));
        }
    }
    return gpuMode;
}

/// Map a user Deinterlace HW selection to its VppDeintMode rank for ClampDeinterlaceMode. Auto resolves
/// to rank 0 (best advertised); Sw* never reach here.
[[nodiscard]] auto UserDeintRank(DeinterlaceMode mode) noexcept -> int {
    switch (mode) {
        case DeinterlaceMode::HwMotionAdaptive:
            return static_cast<int>(VppDeintMode::MotionAdaptive);
        case DeinterlaceMode::HwWeave:
            return static_cast<int>(VppDeintMode::Weave);
        case DeinterlaceMode::HwBob:
            return static_cast<int>(VppDeintMode::Bob);
        default: // Auto and (defensively) the Sw* values
            return static_cast<int>(VppDeintMode::MotionCompensated);
    }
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
    // Compact (one dsyslog line) for the caller's resize/mode/trick/seek rebuilds; Clear() and
    // channel switches log the full diagnostic.
    const bool compactLog = params.compactLog;

    const int srcWidth = firstFrame->width;
    const int srcHeight = firstFrame->height;
    // streamInterlaced overrides the unreliable per-frame flag (see ShouldDeinterlaceFrame).
    const bool isInterlaced = ShouldDeinterlaceFrame(firstFrame, params.streamInterlaced);
    const auto srcPixFmt = static_cast<AVPixelFormat>(firstFrame->format);

    // 1088, not 1080: MPEG-2/H.264 pad height to a 16-px macroblock boundary.
    const bool isUhd = (srcWidth > 1920 || srcHeight > 1088);
    const bool isSoftwareDecode = (srcPixFmt != AV_PIX_FMT_VAAPI);
    // 10-bit output of a deeper source: every system-memory step keeps the low bits an NV12 hop would drop.
    const bool keepDepth = params.deepOutput && IsFrameBitDepthAtLeast(firstFrame, 9);

    const uint32_t dstWidth = params.outputWidth;
    const uint32_t dstHeight = params.outputHeight;

    // VPP output is DAR-fitted to the video rect; KMS scanout stays 1:1 (no plane scaler). A SAR
    // of 0/0 (unknown) counts as square.
    const int sarNum = firstFrame->sample_aspect_ratio.num > 0 ? firstFrame->sample_aspect_ratio.num : 1;
    const int sarDen = firstFrame->sample_aspect_ratio.den > 0 ? firstFrame->sample_aspect_ratio.den : 1;

    // Manual zoom: crop symmetrically before scaling to remove baked-in black bars. Every dimension
    // and offset fed to crop/scale_vaapi must be even, or it splits a 2x2-subsampled 4:2:0 chroma
    // sample. Offsets are even-aligned and clamped so the kept region stays >= 2 px, and the kept
    // size is masked even too, so nothing relies on the source being even. Cropping leaves SAR alone,
    // so the DAR fit below works on the cropped size. The 0.499 clamp is a geometric safety short of
    // the degenerate 0.5; the config ceiling (+49.9% zoom-in) maps to only ~0.167.
    const double cropFracH = std::clamp(params.cropH, 0.0, 0.499);
    const double cropFracV = std::clamp(params.cropV, 0.0, 0.499);
    bool wantCrop = cropFracH > 0.0 || cropFracV > 0.0;
    auto croppedW = static_cast<uint32_t>(srcWidth);
    auto croppedH = static_cast<uint32_t>(srcHeight);
    uint32_t cropOffX = 0;
    uint32_t cropOffY = 0;
    if (wantCrop) {
        const auto sourceW = static_cast<uint32_t>(srcWidth);
        const auto sourceH = static_cast<uint32_t>(srcHeight);
        const uint32_t maxCropX = sourceW > 2U ? (((sourceW - 2U) / 2U) & ~1U) : 0U;
        const uint32_t maxCropY = sourceH > 2U ? (((sourceH - 2U) / 2U) & ~1U) : 0U;
        cropOffX = std::min(static_cast<uint32_t>(static_cast<double>(sourceW) * cropFracH) & ~1U, maxCropX);
        cropOffY = std::min(static_cast<uint32_t>(static_cast<double>(sourceH) * cropFracV) & ~1U, maxCropY);
        croppedW = std::max((sourceW - (2U * cropOffX)) & ~1U, 2U);
        croppedH = std::max((sourceH - (2U * cropOffY)) & ~1U, 2U);
        // A sub-pixel crop that rounded down to nothing is no crop.
        wantCrop = cropOffX > 0U || cropOffY > 0U;
    }

    // Source DAR divided by the scanout pixel aspect: the shape the picture must have in RASTER
    // pixels to look right on the panel, so the fit below is the plain square-pixel one. On an
    // anamorphic CEA timing (720x576 flagged 16:9) the two differ by 42%; without the divide a 16:9
    // source letterboxes into 720x405, which the TV stretches to full width ~30% short with black
    // bars. Every other mode has PAR 1:1, where this is the source DAR.
    const uint64_t parNum = params.outputParNum > 0 ? params.outputParNum : 1;
    const uint64_t parDen = params.outputParDen > 0 ? params.outputParDen : 1;
    uint64_t fitNum = static_cast<uint64_t>(croppedW) * static_cast<uint64_t>(sarNum) * parDen;
    uint64_t fitDen = static_cast<uint64_t>(croppedH) * static_cast<uint64_t>(sarDen) * parNum;
    // 3D mode: the TV stretches each half to the screen. Side by side from 2.5:1, or top/bottom under 1.5:1, packs
    // full-resolution eyes: fit one eye, half the frame's aspect on the packed axis.
    if (params.stereo3d == DRM_MODE_FLAG_3D_SIDE_BY_SIDE_HALF && fitNum * 2 >= fitDen * 5) {
        fitDen *= 2;
    } else if (params.stereo3d == DRM_MODE_FLAG_3D_TOP_AND_BOTTOM && fitNum * 2 < fitDen * 3) {
        fitNum *= 2;
    }

    uint32_t filterWidth = dstWidth;
    uint32_t filterHeight = dstHeight;

    // Integer cross-multiply avoids FP rounding: compare fitNum/fitDen vs dstWidth/dstHeight.
    if (fitNum * dstHeight > fitDen * static_cast<uint64_t>(dstWidth)) {
        filterWidth = dstWidth; // source wider -> letterbox
        filterHeight = static_cast<uint32_t>(static_cast<uint64_t>(dstWidth) * fitDen / fitNum);
    } else if (fitNum * dstHeight < fitDen * static_cast<uint64_t>(dstWidth)) {
        filterHeight = dstHeight; // source narrower -> pillarbox
        filterWidth = static_cast<uint32_t>(static_cast<uint64_t>(dstHeight) * fitNum / fitDen);
    }

    // Even for 4:2:0 chroma; at least 2 so scale_vaapi never gets a 0-size surface.
    const auto evenAtLeastTwo = [](uint32_t value) noexcept -> uint32_t { return std::max(value & ~1U, 2U); };
    filterWidth = evenAtLeastTwo(filterWidth);
    filterHeight = evenAtLeastTwo(filterHeight);

    // Snap to the exact rect within 2.5%, an invisible stretch. H.264 SD signals 16:9 as SAR 16:11, meant for the 704
    // active columns: all 720 give 1.818:1 and thin black bars (1920x1056). Rounding leaves slivers too (1920x1076 for
    // a zoomed 16:9 source). Real letterbox/pillarbox (4:3, 1.85:1, scope) is larger.
    // The <= dst guard prevents unsigned underflow (the min-2 clamp can exceed a degenerate 1-px rect);
    // the snap keeps the even/minimum-2 invariant.
    constexpr uint32_t kSnapDivisor = 40; // 1/40 = 2.5%
    if (filterWidth <= dstWidth && dstWidth - filterWidth <= dstWidth / kSnapDivisor) {
        filterWidth = evenAtLeastTwo(dstWidth);
    }
    if (filterHeight <= dstHeight && dstHeight - filterHeight <= dstHeight / kSnapDivisor) {
        filterHeight = evenAtLeastTwo(dstHeight);
    }

    // Against the cropped size: that is what the scaler receives.
    const bool needsResize = (filterWidth != croppedW || filterHeight != croppedH);

    // No denoise or sharpen unless asked for, for any content: a denoiser smooths away the grain that
    // dithers 8-bit gradients, so dark scenes band; a sharpener draws dark rims around text and edges
    // and lifts compression noise, and at 1:1 it only loses fidelity. Both stay opt-in (a VPP strength
    // or a sw-* preset).

    // scale_vaapi's options after w/h; they follow ':' (resize) or '=' (no resize), so no leading separator.
    // The mode is always explicit, since scale_vaapi defaults to hq: fast for ScaleMode::HwFast and at 4K,
    // where the HQ scaler costs too much GPU time. P010 keeps 10 bits through the VPP: HDR needs them, and
    // 10-bit output keeps the scaler's in-between values that NV12 would round back onto 8-bit steps.
    const char *pixFmt = (params.hdrPassthrough || params.deepOutput) ? "p010le" : "nv12";
    const char *vppScaleMode = (isUhd || params.scale == ScaleMode::HwFast) ? "fast" : "hq";
    std::string scaleVaapiArgs;
    if (params.hdrPassthrough) {
        // Pin the colorimetry: scale_vaapi's "preserve input" default is driver-dependent and can
        // silently downgrade HDR output to BT.709.
        const char *transfer = (params.hdrInfo.kind == StreamHdrKind::Hlg) ? "arib-std-b67" : "smpte2084";
        scaleVaapiArgs = std::format("mode={}:format={}:out_color_matrix=bt2020nc:out_color_primaries=bt2020:"
                                     "out_color_transfer={}:out_range=tv",
                                     vppScaleMode, pixFmt, transfer);
    } else {
        scaleVaapiArgs = std::format("mode={}:format={}:out_color_matrix=bt709:out_range=tv", vppScaleMode, pixFmt);
    }

    // Trick/still run a minimal chain: no software block, no fps filter. Trick keeps a frame-rate (1x)
    // deinterlacer so interlaced FF/RW/slow doesn't comb; still drops it, since a lone frame has no
    // field partner and a temporal deinterlacer's delay would swallow it.
    const bool minimalChain = params.trickMode || params.stillPicture;
    const bool useFrameRateDeinterlace = params.trickMode;

    // Opt-in VPP denoise/sharpen strength (0 = no node). Never on UHD: 4K decode and scale already load
    // the GPU, and another full-frame pass stutters.
    const int gpuDenoiseLevel = (isUhd || minimalChain) ? 0 : params.hwDenoiseLevel;
    const int gpuSharpenLevel = (isUhd || minimalChain) ? 0 : params.hwSharpenLevel;

    // Any effective sw-* choice or debanding pulls the needed pipeline prefix into one hwdownload..hwupload block.
    // Never for HDR (no P010/BT.2020 in the SW chain), UHD (SW filters stutter at 4K) or trick/still.
    const bool swDeintRequested =
        params.userDeint == DeinterlaceMode::SwBwdif || params.userDeint == DeinterlaceMode::SwW3fdif;
    const bool swDenoiseRequested =
        params.denoise == DenoiseMode::SwMinimal || params.denoise == DenoiseMode::SwEnhanced;
    // gradfun is 8-bit only, and a reduced FFmpeg build may lack it: an absent filter would fail the whole graph.
    const bool swDebandRequested =
        params.deband && !IsFrameBitDepthAtLeast(firstFrame, 9) && avfilter_get_by_name("gradfun") != nullptr;
    const bool swSharpenRequested = params.sharpen == SharpenMode::SwMild || params.sharpen == SharpenMode::SwMedium;
    const bool swScaleRequested = params.scale == ScaleMode::SwQuality || params.scale == ScaleMode::SwFast;
    const bool useSwPost = !minimalChain && !params.hdrPassthrough && !isUhd &&
                           ((swDeintRequested && isInterlaced) || swDenoiseRequested || swDebandRequested ||
                            swSharpenRequested || swScaleRequested);

    // VBR DVB streams (and some cable muxes) omit the frame rate; 50/1 is the DVB-S/T baseline (25i).
    // That fallback is already a FIELD rate, so fieldRateFactor doubles it again for an interlaced
    // stream: harmless for the fps-filter decision (fps=display then pins the real output rate), but
    // not a number the display-mode matcher may act on. fpsDeclared gates that (see the publish below).
    const bool fpsDeclared = params.fpsNum > 0;
    const int fpsNum = fpsDeclared ? params.fpsNum : 50;
    const int fpsDen = params.fpsDen > 0 ? params.fpsDen : 1;

    // rate=field doubles interlaced pairs (25i -> 50p) and auto=1/deint=interlaced pass progressive
    // frames 1:1, so this is the output-rate upper bound. It doubles only when a field-rate (2x)
    // deinterlacer is emitted: trick uses a 1x one, still none, and the HW-decode GPU path none when
    // the driver advertises no mode. Rounded so NTSC rates (30000/1001, 60000/1001) give 30/60, not 29/59.
    const bool hasHwDeinterlace = !params.deinterlaceMode.empty() && params.deinterlaceModeMask != 0U;
    const bool fieldRateDeint = isInterlaced && !minimalChain && (useSwPost || isSoftwareDecode || hasHwDeinterlace);
    const int fieldRateFactor = fieldRateDeint ? 2 : 1;
    const int64_t outputRateNum = static_cast<int64_t>(fpsNum) * fieldRateFactor;
    const int64_t outputRateDen = std::max<int64_t>(fpsDen, 1);
    const int naturalOutputFps = static_cast<int>((outputRateNum + (outputRateDen / 2)) / outputRateDen);
    // Exact pre-fps-filter rate, for the rate test below and the format published to the mode matcher.
    const auto naturalOutputMilliHz =
        static_cast<uint32_t>(((outputRateNum * 1000) + (outputRateDen / 2)) / outputRateDen);
    const uint32_t displayMilliHz = params.outputRefreshMilliHz;
    const int displayFps = static_cast<int>((displayMilliHz + 500U) / 1000U);
    // Insert fps=display whenever the post-deinterlace rate differs from the display rate. Without it
    // the decoder thread is paced by SubmitFrame()'s vsync backpressure (display rate), so source
    // consumption drifts off real time: 60 fps on 50 Hz plays at 83%, 24 fps on 50 Hz at 208%. With
    // audio anchored the due-gate corrects that (catch-up drops / re-presents), but video-only playback
    // depends on the fps filter for its pacing. Its nearest-neighbor drops/duplicates give the cadence
    // the display would show anyway, so it is safe on audio-clocked paths too and spares them the
    // routine catch-up drop work.
    //
    // A tolerance, not equality: with mode matching the output can sit on a genuine 59.94 Hz (or
    // 23.976 Hz) mode, where an exact test would insert a pointless fps filter against a 59.94 fps
    // source (see FILTER_RATE_MATCH_TOLERANCE_PPM).
    const uint64_t rateDeltaMilliHz = naturalOutputMilliHz > displayMilliHz
                                          ? naturalOutputMilliHz - displayMilliHz
                                          : static_cast<uint64_t>(displayMilliHz) - naturalOutputMilliHz;
    const bool ratesDiffer =
        naturalOutputMilliHz > 0 && displayMilliHz > 0 &&
        rateDeltaMilliHz * 1000000ULL > static_cast<uint64_t>(displayMilliHz) * FILTER_RATE_MATCH_TOLERANCE_PPM;
    // Trick/still (minimal chain) stay at the natural rate.
    const bool insertFpsFilter = !minimalChain && ratesDiffer;
    const int outputFps = insertFpsFilter ? displayFps : naturalOutputFps;

    // Filter chain (comma-joined; useSwPost picks the domain):
    //   GPU:    [deinterlace_vaapi], or for SW decode [bwdif|yadif] -> format -> [crop] -> hwupload;
    //           then [denoise_vaapi] -> [crop] -> scale_vaapi -> [sharpness_vaapi] -> [fps]
    //   Hybrid: [hwdownload] -> [bwdif|w3fdif] -> [hqdn3d] -> [gradfun] -> [crop] -> [scale] -> [unsharp]
    //           -> format=nv12|p010le,hwupload -> [denoise_vaapi] -> [crop] -> [scale_vaapi] -> [sharpness_vaapi]
    //           -> [fps]
    // The hybrid has exactly one hwdownload and one hwupload and runs only the SW deinterlacer and the
    // explicit sw-* nodes in system memory. [crop] is the manual-zoom node; the final surface is always
    // VAAPI for KMS scanout.
    std::vector<std::string> filters;
    // Set below for each software deinterlacer: with fps, the stages that hold a frame back (HoldsFrames()).
    bool chainHoldsFrames = insertFpsFilter;
    // Manual-zoom crop node (even-aligned geometry from above).
    const auto appendCropFilter = [&filters, croppedW, croppedH, cropOffX, cropOffY]() -> void {
        filters.push_back(std::format("crop={}:{}:{}:{}", croppedW, croppedH, cropOffX, cropOffY));
    };

    if (useSwPost) {
        // --- Hybrid SW/HW post-processing: ONE hwdownload, ONE hwupload ---
        // The SW segment is the pipeline prefix deinterlace -> denoise -> deband -> scale -> sharpen up to the
        // last SW stage; the rest runs on the GPU after the one upload (the chain cannot go back to the GPU
        // and return). So the scale stays on the GPU unless sw scale is asked for, or a sw sharpen
        // (post-scale) pulls it into SW, where it must run as swscale.
        const bool scaleInSw = swScaleRequested || swSharpenRequested;

        // -- hwdownload: HW decode only; a SW-decoded frame is already in system memory --
        if (!isSoftwareDecode) {
            filters.emplace_back(keepDepth ? "hwdownload,format=p010le" : "hwdownload,format=nv12");
        }
        // bwdif unless the user picked w3fdif; a HW selection forced into SW by another sw-* choice
        // lands on bwdif.
        if (isInterlaced) {
            filters.emplace_back(params.userDeint == DeinterlaceMode::SwW3fdif ? FILTER_SW_DEINT_W3FDIF
                                                                               : FILTER_SW_DEINT_BWDIF);
            chainHoldsFrames = true;
        }
        if (swDenoiseRequested) {
            filters.emplace_back(params.denoise == DenoiseMode::SwEnhanced ? FILTER_SW_DENOISE_ENHANCED
                                                                           : FILTER_SW_DENOISE_MINIMAL);
        }
        if (swDebandRequested) {
            filters.emplace_back(FILTER_SW_DEBAND);
        }
        // swscale only when it does real work: a resize, a manual-zoom crop, or BT.601->BT.709 / range
        // normalization.
        if (scaleInSw) {
            if (wantCrop) {
                appendCropFilter();
            }
            const bool swNeedsScale = needsResize || wantCrop || firstFrame->colorspace != AVCOL_SPC_BT709 ||
                                      firstFrame->color_range == AVCOL_RANGE_JPEG;
            if (swNeedsScale) {
                // Bilinear for SwFast / HwFast, lanczos otherwise. HwFast gets here only when a sw
                // sharpen pulled the scale into SW; honor its "fast" intent.
                const bool fastScale = params.scale == ScaleMode::SwFast || params.scale == ScaleMode::HwFast;
                const char *swScaleFlags = fastScale ? "bilinear" : "lanczos+full_chroma_int+accurate_rnd";
                filters.push_back(
                    std::format("scale=w={}:h={}:flags={}:in_color_matrix=auto:out_color_matrix=bt709:out_range=tv",
                                filterWidth, filterHeight, swScaleFlags));
            }
        }
        if (swSharpenRequested) {
            // 10-bit output: unsharp and the swscale ahead of it work at 10 bits, so their in-between values survive.
            if (params.deepOutput) {
                filters.emplace_back("format=yuv420p10le");
            }
            filters.emplace_back(params.sharpen == SharpenMode::SwMedium ? FILTER_SW_SHARPEN_MEDIUM
                                                                         : FILTER_SW_SHARPEN_MILD);
        }
        // -- hwupload --
        // An 8-bit picture the GPU still scales goes up as NV12: scale_vaapi widens it, the CPU need not.
        // A SW scale has no VPP pass after it, so the upload is the final format.
        const bool uploadP010 = keepDepth || (params.deepOutput && scaleInSw);
        filters.emplace_back(uploadP010 ? "format=p010le,hwupload" : "format=nv12,hwupload");

        // -- GPU tail --
        // A VPP denoise belongs before the scale. With the scale in SW it would have to run between two
        // SW stages, which one round trip cannot do, so it is dropped rather than run out of order.
        if (!scaleInSw && gpuDenoiseLevel > 0) {
            filters.push_back(std::format("denoise_vaapi=denoise={}", gpuDenoiseLevel));
        }
        if (!scaleInSw) {
            // HW crop: scale_vaapi consumes the crop_* metadata in the same pass.
            if (wantCrop) {
                appendCropFilter();
            }
            const bool needsExplicitScaleSize = needsResize || wantCrop;
            if (needsExplicitScaleSize) {
                filters.push_back(std::format("scale_vaapi=w={}:h={}:{}", filterWidth, filterHeight, scaleVaapiArgs));
            } else {
                filters.push_back(std::format("scale_vaapi={}", scaleVaapiArgs));
            }
        }
        if (gpuSharpenLevel > 0) {
            filters.push_back(std::format("sharpness_vaapi=sharpness={}", gpuSharpenLevel));
        }
    } else {
        // --- GPU VPP domain (zero-copy where possible) ---
        // Deinterlacer per the trick/still rule above.
        if (isInterlaced && !params.stillPicture) {
            if (isSoftwareDecode) {
                // VAAPI cannot deinterlace a frame in system memory. Normal play: bwdif (2x). Trick:
                // yadif at 1x, only on frames flagged interlaced.
                filters.emplace_back(useFrameRateDeinterlace ? "yadif=deint=interlaced" : FILTER_SW_DEINT_BWDIF);
                chainHoldsFrames = true;
            } else if (useFrameRateDeinterlace && hasHwDeinterlace) {
                // Trick: bob at frame rate (1x); auto=1 passes progressive frames of a mixed stream
                // through. Clamped to an advertised mode, since an unadvertised bob fails the whole
                // graph (no video in trick mode). A temporal fallback adds 1-2 frames of latency,
                // which trick's continuous frame flow absorbs; rate=frame keeps 1x either way.
                const std::string_view deintMode =
                    ClampDeinterlaceMode(VppDeintModeArg(VppDeintMode::Bob), static_cast<int>(VppDeintMode::Bob),
                                         params.deinterlaceModeMask);
                filters.push_back(std::format("deinterlace_vaapi=mode={}:rate=frame:auto=1", deintMode));
            } else if (!useFrameRateDeinterlace && hasHwDeinterlace) {
                // User HW selection clamped to an advertised mode (Auto = best advertised). auto=1
                // passes progressive frames through, so per-GOP progressive_frame toggles need no rebuild.
                const std::string_view deintMode = ClampDeinterlaceMode(
                    params.deinterlaceMode, UserDeintRank(params.userDeint), params.deinterlaceModeMask);
                filters.push_back(std::format("deinterlace_vaapi=mode={}:rate=field:auto=1", deintMode));
            }
        }

        if (isSoftwareDecode) {
            // Crop in system memory before the upload, so zoom adds no GPU readback. An 8-bit source uploads
            // as NV12 even for 10-bit output: scale_vaapi widens it, the CPU need not.
            filters.push_back(std::format("format={}", (params.hdrPassthrough || keepDepth) ? "p010le" : "nv12"));
            if (wantCrop) {
                appendCropFilter();
            }
            filters.emplace_back("hwupload");
        }

        // Ahead of the crop node: it only tags the surface, and scale_vaapi has to be the pass that reads it.
        if (gpuDenoiseLevel > 0) {
            filters.push_back(std::format("denoise_vaapi=denoise={}", gpuDenoiseLevel));
        }

        // On a VAAPI surface, crop only sets AVFrame::crop_*, which the scale_vaapi below reads as the VPP
        // surface_region, provided that pass really runs VPP: scale_vaapi passes frames through untouched
        // when the size is unchanged and no color option is set, and scaleVaapiArgs always sets
        // out_color_matrix/out_range. SW decode cropped before hwupload.
        if (wantCrop && !isSoftwareDecode) {
            appendCropFilter();
        }

        // A HW crop leaves the input link size unchanged (scale_vaapi's w/h default to it), so force an
        // explicit-size scale even when the kept region already matches the target.
        const bool needsExplicitScaleSize = needsResize || (wantCrop && !isSoftwareDecode);
        if (needsExplicitScaleSize) {
            filters.push_back(std::format("scale_vaapi=w={}:h={}:{}", filterWidth, filterHeight, scaleVaapiArgs));
        } else {
            filters.push_back(std::format("scale_vaapi={}", scaleVaapiArgs));
        }

        if (gpuSharpenLevel > 0) {
            filters.push_back(std::format("sharpness_vaapi=sharpness={}", gpuSharpenLevel));
        }
    }

    if (insertFpsFilter) {
        // Drops (source > display) or repeats (source < display) whole frames: exact 2x for 25->50 or
        // 24->48, an uneven cadence for other ratios, no pixel work. The exact rate as a fraction, not
        // the rounded one: fps=60 on a 59.94 Hz mode makes one frame too many every ~17 s.
        filters.push_back(std::format("fps={}/1000", displayMilliHz));
    }

    std::string filterChain;
    for (const auto &filter : filters) {
        if (!filterChain.empty()) {
            filterChain += ',';
        }
        filterChain += filter;
    }

    // Build()-local until fully configured: every failure path frees it on return, and graph
    // stays null so IsBuilt() never sees a half-built chain.
    std::unique_ptr<AVFilterGraph, FreeAVFilterGraph> newGraph{avfilter_graph_alloc()};
    if (!newGraph) [[unlikely]] {
        esyslog("vaapivideo/filter: avfilter_graph_alloc failed");
        return false;
    }
    // No nb_threads/thread_type override: the defaults (0 = auto, slice) already slice-thread the SW
    // filters across all cores, and a fixed count could only cap that.

    // Numeric pix_fmt: HW format names differ across FFmpeg versions. time_base 1/PTSTICKS: packet PTS
    // is 90 kHz (DVB PES natively, files rebased by the mediaplayer). colorspace/range go in when the
    // frame is tagged: an unspecified buffersrc warns about "changing video frame properties on the
    // fly" at the first tagged frame and gives scale_vaapi no input matrix. Unspecified is the default,
    // so it is omitted (as in device.cpp's RunGrabFilter()).
    std::string bufferSrcArgs =
        std::format("video_size={}x{}:pix_fmt={}:time_base=1/{}:pixel_aspect={}/{}:frame_rate={}/{}", srcWidth,
                    srcHeight, static_cast<int>(srcPixFmt), PTSTICKS, sarNum, sarDen, fpsNum, fpsDen);
    if (firstFrame->colorspace != AVCOL_SPC_UNSPECIFIED) {
        bufferSrcArgs += std::format(":colorspace={}", static_cast<int>(firstFrame->colorspace));
    }
    if (firstFrame->color_range != AVCOL_RANGE_UNSPECIFIED) {
        bufferSrcArgs += std::format(":range={}", static_cast<int>(firstFrame->color_range));
    }

    // hw_frames_ctx goes on the buffer source before avfilter_init_str(): FFmpeg 7.0+ rejects a
    // HW-format source without it.
    bufferSrcCtx = avfilter_graph_alloc_filter(newGraph.get(), avfilter_get_by_name("buffer"), "in");
    if (!bufferSrcCtx) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to allocate the graph source");
        return FailBuild();
    }

    if (!isSoftwareDecode) {
        if (!params.hwFramesCtx) [[unlikely]] {
            esyslog("vaapivideo/filter: hw frame without hw_frames_ctx");
            return FailBuild();
        }
        AVBufferSrcParameters *hwFramesParams = av_buffersrc_parameters_alloc();
        if (!hwFramesParams) [[unlikely]] {
            esyslog("vaapivideo/filter: av_buffersrc_parameters_alloc failed");
            return FailBuild();
        }

        hwFramesParams->hw_frames_ctx = av_buffer_ref(params.hwFramesCtx);
        if (!hwFramesParams->hw_frames_ctx) [[unlikely]] {
            esyslog("vaapivideo/filter: av_buffer_ref(hw_frames_ctx) failed");
            av_free(hwFramesParams);
            return FailBuild();
        }
        const int setRet = av_buffersrc_parameters_set(bufferSrcCtx, hwFramesParams);
        // av_buffersrc_parameters_set() takes its own ref, so ours is dropped on success and failure
        // alike, or every Build() leaks an AVHWFramesContext ref.
        av_buffer_unref(&hwFramesParams->hw_frames_ctx);
        av_free(hwFramesParams);
        if (setRet < 0) [[unlikely]] {
            esyslog("vaapivideo/filter: av_buffersrc_parameters_set failed: %s", AvErr(setRet).data());
            return FailBuild();
        }
    }

    int ret = avfilter_init_str(bufferSrcCtx, bufferSrcArgs.c_str());
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to init graph source '%s': %s", bufferSrcArgs.c_str(), AvErr(ret).data());
        return FailBuild();
    }

    ret = avfilter_graph_create_filter(&bufferSinkCtx, avfilter_get_by_name("buffersink"), "out", nullptr, nullptr,
                                       newGraph.get());
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to create the graph sink: %s", AvErr(ret).data());
        return FailBuild();
    }

    // Segment API, not avfilter_graph_parse_ptr(): parse_ptr creates every filter, sets its options
    // and initializes it in one call, but hwupload's init (FFmpeg 8.0+) fails without a hw_device_ctx,
    // which can only be set between creating a filter and initializing it. The segment API splits
    // those steps.
    AVFilterGraphSegment *segment = nullptr;
    ret = avfilter_graph_segment_parse(newGraph.get(), filterChain.c_str(), 0, &segment);
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to parse chain '%s': %s", filterChain.c_str(), AvErr(ret).data());
        return FailBuild();
    }

    ret = avfilter_graph_segment_create_filters(segment, 0);
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to create the filters of chain '%s': %s", filterChain.c_str(),
                AvErr(ret).data());
        avfilter_graph_segment_free(&segment);
        return FailBuild();
    }

    // Give every new filter the device; the buffer source/sink are already initialized. Only hwupload
    // needs it (its init returns EINVAL without one); the VAAPI filters take their device from the
    // input link's hw_frames_ctx, so the extra refs are harmless.
    for (unsigned int i = 0; i < newGraph->nb_filters; ++i) {
        AVFilterContext *filterCtx = newGraph->filters[i];
        if (filterCtx == bufferSrcCtx || filterCtx == bufferSinkCtx) {
            continue;
        }
        if (filterCtx->hw_device_ctx) {
            continue;
        }
        filterCtx->hw_device_ctx = av_buffer_ref(params.hwDeviceRef);
        if (!filterCtx->hw_device_ctx) [[unlikely]] {
            esyslog("vaapivideo/filter: av_buffer_ref(hwDeviceRef) failed for '%s'", filterCtx->name);
            avfilter_graph_segment_free(&segment);
            return FailBuild();
        }
    }

    AVFilterInOut *segmentInputs = nullptr;
    AVFilterInOut *segmentOutputs = nullptr;
    ret = avfilter_graph_segment_apply(segment, 0, &segmentInputs, &segmentOutputs);
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to apply chain '%s': %s", filterChain.c_str(), AvErr(ret).data());
        avfilter_inout_free(&segmentInputs);
        avfilter_inout_free(&segmentOutputs);
        avfilter_graph_segment_free(&segment);
        return FailBuild();
    }

    // segmentInputs: the chain head's unlinked input pads (buffersrc goes there); segmentOutputs: the
    // tail's unlinked output pads (they feed buffersink).
    if (!segmentInputs || !segmentOutputs) [[unlikely]] {
        esyslog("vaapivideo/filter: chain '%s' has no free in/out pads", filterChain.c_str());
        avfilter_inout_free(&segmentInputs);
        avfilter_inout_free(&segmentOutputs);
        avfilter_graph_segment_free(&segment);
        return FailBuild();
    }

    // AVFilterInOut::pad_idx is int, avfilter_link() takes unsigned; libavfilter only emits
    // non-negative indices, so the cast is safe.
    ret = avfilter_link(bufferSrcCtx, 0, segmentInputs->filter_ctx, static_cast<unsigned>(segmentInputs->pad_idx));
    if (ret >= 0) {
        ret =
            avfilter_link(segmentOutputs->filter_ctx, static_cast<unsigned>(segmentOutputs->pad_idx), bufferSinkCtx, 0);
    }
    avfilter_inout_free(&segmentInputs);
    avfilter_inout_free(&segmentOutputs);
    avfilter_graph_segment_free(&segment);
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to link graph source and sink to chain '%s': %s", filterChain.c_str(),
                AvErr(ret).data());
        return FailBuild();
    }

    ret = avfilter_graph_config(newGraph.get(), nullptr);
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/filter: failed to configure graph with chain '%s': %s", filterChain.c_str(),
                AvErr(ret).data());
        return FailBuild();
    }

    // Commit derived state only once the graph is configured: a failed Build() must not leave hasFpsFilter
    // or holdsFrames describing a chain that doesn't exist (the seek and reverse-trick flushes decide on them).
    hasFpsFilter = insertFpsFilter;
    holdsFrames = chainHoldsFrames;
    outputFrameDurationMs = outputFps > 0 ? std::max(1, 1000 / outputFps) : 20; // 20 ms = 50 fps fallback
    // Only a declared frame rate reaches the display-mode matcher: the 50/1 fallback is a field rate,
    // so an interlaced stream without VUI timing would report 100 Hz and could drive a 100 Hz mode,
    // above the operator's refresh cap (the matcher exempts the k==1 multiple from it). Zero fails
    // StreamModeRequest::IsValid(), so the device restores the default mode instead.
    naturalOutputRateMilliHz.store(fpsDeclared ? naturalOutputMilliHz : 0, std::memory_order_relaxed);

    // From here the chain and every frame it produces (FilterGraphToken) own the graph jointly, so it
    // survives Reset() while any of them is in flight.
    graph = std::shared_ptr<AVFilterGraph>(newGraph.release(), FreeFilterGraphLocked{params.vaDriverMutex});

    // A compact rebuild identical to the previous build logs nothing: reverse trick rebuilds the same graph every
    // keyframe step. The key carries the output size because a no-resize, no-crop chain has a scale_vaapi without
    // w=/h=.
    std::string graphKey = std::format("{}|{}|{}x{}", bufferSrcArgs, filterChain, filterWidth, filterHeight);
    const bool unchanged = graphKey == lastGraphKey;
    lastGraphKey = std::move(graphKey);
    if (compactLog && unchanged) {
        return true;
    }

    // One summary for both log forms: the full diagnostic (Clear / channel switch, even for a byte-identical
    // chain) and the compact rebuild line.
    const char *cadenceTag = "";
    if (insertFpsFilter) {
        if (naturalOutputMilliHz < displayMilliHz) {
            // "duplicated" only when the display rate is a whole multiple of the source rate (each
            // frame shown equally often); anything else beats out a 3:2-style uneven pattern. Same
            // tolerance as the match test, so 23.976-into-59.94 is not mislabeled over a rounding
            // remainder.
            const uint64_t multiple =
                (static_cast<uint64_t>(displayMilliHz) + (naturalOutputMilliHz / 2)) / naturalOutputMilliHz;
            const uint64_t ideal = multiple * naturalOutputMilliHz;
            const uint64_t deviation = ideal > displayMilliHz ? ideal - displayMilliHz : displayMilliHz - ideal;
            const bool wholeMultiple =
                multiple >= 1 &&
                deviation * 1000000ULL <= static_cast<uint64_t>(displayMilliHz) * FILTER_RATE_MATCH_TOLERANCE_PPM;
            cadenceTag = wholeMultiple ? ", duplicated" : ", uneven cadence";
        } else {
            cadenceTag = ", decimated";
        }
    }
    // "deinterlaced" describes the chain, not the source: still has no deinterlacer, nor does the
    // HW-decode GPU path without an advertised VPP mode.
    const bool chainDeinterlaces =
        isInterlaced && !params.stillPicture && (useSwPost || isSoftwareDecode || hasHwDeinterlace);
    const std::string fpsLabel =
        fpsDeclared ? std::format("@{:.3f}Hz", static_cast<double>(fpsNum) / fpsDen) : std::string{};
    const std::string sarLabel = sarNum != sarDen ? std::format(" SAR {}:{}", sarNum, sarDen) : std::string{};
    const std::string summary =
        std::format("{}x{}{}{} -> {}x{} {}, format={}{}{}", srcWidth, srcHeight, fpsLabel, sarLabel, filterWidth,
                    filterHeight, params.hdrPassthrough ? StreamHdrKindName(params.hdrInfo.kind) : "SDR", pixFmt,
                    chainDeinterlaces ? ", deinterlaced" : "", cadenceTag);
    // The source args carry what the summary leaves out: pixel format, time base, color matrix and range.
    if (!compactLog) {
        isyslog("vaapivideo/filter: built graph -- %s", summary.c_str());
        dsyslog("vaapivideo/filter: graph chain -- 'buffer=%s,%s'", bufferSrcArgs.c_str(), filterChain.c_str());
    } else {
        dsyslog("vaapivideo/filter: rebuilt graph -- %s, chain='buffer=%s,%s'", summary.c_str(), bufferSrcArgs.c_str(),
                filterChain.c_str());
    }
    return true;
}

auto cVideoFilterChain::Reset() noexcept -> void {
    bufferSrcCtx = nullptr;
    bufferSinkCtx = nullptr;
    hasFpsFilter = false;
    holdsFrames = false;
    outputFrameDurationMs = 20;
    naturalOutputRateMilliHz.store(0, std::memory_order_relaxed);
    // Only the chain's own reference (see FilterGraphToken). With nothing in flight it is the last one
    // and frees the graph here; every caller already holds vaDriverMutex, which the deleter re-enters
    // safely (see FreeFilterGraphLocked).
    graph.reset();
}

// ============================================================================
// === FRAME I/O ===
// ============================================================================

auto cVideoFilterChain::ReceiveFrame(AVFrame *out) noexcept -> int {
    if (!graph || !bufferSinkCtx) [[unlikely]] {
        return AVERROR(EINVAL);
    }
    const int ret = av_buffersink_get_frame(bufferSinkCtx, out);
    if (ret < 0) {
        return ret;
    }
    // The sink's time base differs from the source's 1/90k (halved by a field-rate deinterlacer, 1/rate
    // after fps=). Rescale rather than relabel: only a temporal filter knows which frame it emitted.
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

auto cVideoFilterChain::SendFrame(AVFrame *frame) noexcept -> int {
    if (!graph || !bufferSrcCtx) [[unlikely]] {
        return AVERROR(EINVAL);
    }
    // KEEP_REF: the graph takes its own reference and the caller keeps its frame. EOS (nullptr) has
    // no frame to reference; buffersrc hands its flags to av_buffersrc_close(), so pass 0.
    const int flags = (frame != nullptr) ? AV_BUFFERSRC_FLAG_KEEP_REF : 0;
    return av_buffersrc_add_frame_flags(bufferSrcCtx, frame, flags);
}

// ============================================================================
// === BUILD FAILURE ===
// ============================================================================

auto cVideoFilterChain::FailBuild() noexcept -> bool {
    bufferSrcCtx = nullptr;
    bufferSinkCtx = nullptr;
    hasFpsFilter = false;
    holdsFrames = false;
    outputFrameDurationMs = 20;
    naturalOutputRateMilliHz.store(0, std::memory_order_relaxed);
    return false;
}
