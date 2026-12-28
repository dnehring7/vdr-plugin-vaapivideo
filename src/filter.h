// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file filter.h
 * @brief VAAPI VPP filter chain: deinterlace, scale, opt-in denoise/deband/sharpen, and HDR classification.
 *
 * Build() gets every decision through BuildParams, so the chain depends on no decoder, display or VaapiContext. The HDR
 * helpers live here because they classify decoded AVFrames and drive scale_vaapi's color options.
 */

#ifndef VDR_VAAPIVIDEO_FILTER_H
#define VDR_VAAPIVIDEO_FILTER_H

#include "common.h"
#include "config.h"

// C++ Standard Library
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/thread.h>
#pragma GCC diagnostic pop

// ============================================================================
// === FRAME CLASSIFICATION ===
// ============================================================================

/// Give an untagged frame the matrix and range its resolution implies: SD (<= 576 lines) BT.601 (BT.470BG, DVB
/// convention), HD/UHD BT.709, limited range. DVB streams routinely omit color_description, and scale_vaapi's
/// conversion would be driver-dependent (desaturated, washed out). Explicit values win. @p pictureHeight is the shown
/// height (twice a field's).
auto ApplyColorDefaults(AVFrame *frame, int pictureHeight) noexcept -> void;

/// Classify the HDR kind from color_primaries, color_trc and bit depth. The codec profile is no gate, as HEVC Main10
/// can carry BT.709 SDR; SDR ad insertions in an HDR program yield Sdr.
[[nodiscard]] auto ClassifyHdrKind(const AVFrame *frame) noexcept -> StreamHdrKind;

/// HDR10 static metadata (mastering display, content light level) from the frame's side data. Either part may be
/// missing: check hasMastering / hasContentLight.
[[nodiscard]] auto ExtractHdrInfo(const AVFrame *frame) noexcept -> HdrStreamInfo;

/// True if the frame's luma samples are at least @p minBits wide; false when the pixel format is unknown.
[[nodiscard]] auto IsFrameBitDepthAtLeast(const AVFrame *frame, int minBits) noexcept -> bool;

/// Software pixel format of a decoded frame; AV_PIX_FMT_NONE when unknown. A VAAPI frame reports its frames context's
/// sw_format, so the bit depth is known without downloading the surface.
[[nodiscard]] auto ResolveSwPixelFormat(const AVFrame *frame) noexcept -> AVPixelFormat;

/// Show an HEVC/VVC field picture (FFmpeg returns each field alone, at half height, flagged interlaced) as a
/// progressive frame: one instant needs no deinterlacer, and halving the SAR makes the fit scale it to full height.
/// False, frame untouched, for anything else.
[[nodiscard]] auto ShowFieldAsFrame(AVCodecID codecId, AVFrame *frame) noexcept -> bool;

// ============================================================================
// === FILTER GRAPH TOKEN ===
// ============================================================================

/// Keeps alive what rendered a frame: its filter graph or a cVaapiDisplay::PipCanvas.
///
/// Exporting a VPP surface (av_hwframe_map() syncs) reaches back into the VA context that rendered it, but the AVFrame
/// refcounts only the surface: a graph freed while its frames are queued (up to ~1.3 s) crashes the display thread.
using FilterGraphToken = std::shared_ptr<const void>;

/// Frees a filter graph under the VA driver mutex: the last FilterGraphToken can drop on any thread, and
/// avfilter_graph_free() calls into the VA driver. Re-entry by a thread that already holds the mutex is safe:
/// cMutex::Lock() counts it, and in older VDR the ERRORCHECK mutex returns EDEADLK without blocking. No other lock is
/// taken while freeing.
struct FreeFilterGraphLocked {
    /// Borrowed from cVaapiDisplay; outlives every token, as the device destroys the decoder and its frames before the
    /// display.
    cMutex *vaDriverMutex{nullptr};
    /// Free @p graph, locked when vaDriverMutex is set.
    auto operator()(AVFilterGraph *graph) const noexcept -> void;
};

// ============================================================================
// === VIDEO FILTER CHAIN ===
// ============================================================================

/// VAAPI post-processing filter graph.
///
/// Build() runs on the first decoded frame, SendFrame()/ReceiveFrame() per frame, and Reset() whenever the chain must
/// change; frames in flight keep a retired graph alive through their FilterGraphToken.
///
/// Not thread-safe: callers serialize on the decoder's codecMutex and hold the VA driver mutex around Build() and
/// Reset(), which also run on the thread that flushes (Clear(), FlushForSeek()).
class cVideoFilterChain {
  public:
    cVideoFilterChain() = default;           ///< No graph until Build()
    ~cVideoFilterChain() noexcept = default; ///< Drops the chain's reference to the graph
    ///@{
    cVideoFilterChain(const cVideoFilterChain &) = delete; ///< No copies, no moves: frames hold tokens to its graph
    cVideoFilterChain(cVideoFilterChain &&) noexcept = delete;
    auto operator=(const cVideoFilterChain &) -> cVideoFilterChain & = delete;
    auto operator=(cVideoFilterChain &&) noexcept -> cVideoFilterChain & = delete;
    ///@}

    // ========================================================================
    // === NESTED TYPES ===
    // ========================================================================
    /// All inputs of Build(), filled per call. Build() takes its own buffer refs and keeps only vaDriverMutex.
    struct BuildParams {
        // --- Source stream ---
        int fpsDen{1};                     ///< GetStreamFrameRate().den
        int fpsNum{0};                     ///< GetStreamFrameRate().num; 0 = unknown (assumed 50)
        AVBufferRef *hwDeviceRef{nullptr}; ///< VAAPI device; required, borrowed
        AVBufferRef *hwFramesRef{nullptr}; ///< Decoder's frames context; nullptr for SW decode
        bool streamInterlaced{false};      ///< Sequence/container hint; true forces deinterlacing
        cMutex *vaDriverMutex{nullptr};    ///< For the graph's deleter, FreeFilterGraphLocked

        // --- Target surface ---
        uint32_t outputHeight{0}; ///< Target video rect height
        uint32_t outputParDen{1}; ///< Scanout pixel aspect denominator
        /// Scanout pixel aspect numerator: 1:1 on square-pixel timings, 64:45 on 720x576 flagged 16:9. KMS scans out
        /// 1:1, so only the DAR fit can compensate for an anamorphic raster.
        uint32_t outputParNum{1};
        /// Display refresh for the fps re-timing decision. Not whole Hz: on a 59.94 Hz mode, 60 would insert an fps
        /// filter that duplicates a frame about every 1000.
        uint32_t outputRefreshMilliHz{0};
        uint32_t outputWidth{0}; ///< Target video rect width

        // --- Output format ---
        // Resolved by the caller before Build().
        bool deepOutput{false};     ///< SDR as P010 instead of NV12, so the VPP passes keep their in-between values
        HdrStreamInfo hdrInfo{};    ///< Selects the PQ or HLG transfer function
        bool hdrPassthrough{false}; ///< Emit P010 with BT.2020 color options instead of BT.709
        /// PQ or HLG: convert the SDR picture to it, in software, as P010. For a window over HDR video.
        StreamHdrKind sdrToHdr{StreamHdrKind::Sdr};

        // --- GPU capabilities ---
        // From GpuCaps.
        std::string_view deintMode; ///< Best advertised mode as option value; empty = no HW deinterlacer
        unsigned deintModeMask{};   ///< Bit (1u << VppDeintMode) per advertised mode

        // --- Post-processing ---
        // The setup page's policies.
        bool deband{false};                       ///< Software gradfun, for 8-bit sources only
        DenoiseMode denoise{DenoiseMode::Auto};   ///< Denoiser selection
        int hwDenoiseLevel{0};                    ///< denoise_vaapi strength; 0 = none
        int hwSharpenLevel{0};                    ///< sharpness_vaapi strength; 0 = none
        ScaleMode scale{ScaleMode::Auto};         ///< Scaler selection
        SharpenMode sharpen{SharpenMode::Auto};   ///< Sharpener selection
        DeintMode userDeintMode{DeintMode::Auto}; ///< Deinterlacer selection

        // --- Manual zoom ---
        // Symmetric crop before the scaler, derived by the decoder from the zoom-in factor.
        double cropH{0.0}; ///< Crop per side as a fraction of the width; 0 = none
        double cropV{0.0}; ///< Crop per side as a fraction of the height; 0 = none

        // --- Stereo 3D ---
        uint32_t stereo3d{0}; ///< DRM_MODE_FLAG_3D_* layout of the active mode; 0 = 2D

        // --- Playback mode ---
        bool compactLog{false};   ///< Log one dsyslog line instead of the full diagnostic
        bool stillPicture{false}; ///< Single I-frame: no deinterlacer, as a temporal one would never flush
        bool trickMode{false};    ///< Trick speed: minimal chain with a frame-rate deinterlacer
    };

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    /// Build the filter graph from the geometry and format of @p firstFrame and the policies in @p params. True at once
    /// if already built; false leaves the chain unbuilt.
    [[nodiscard]] auto Build(AVFrame *firstFrame, const BuildParams &params) -> bool;
    /// True from a successful Build() until Reset().
    [[nodiscard]] auto IsBuilt() const noexcept -> bool { return graph != nullptr; }
    /// Drop the chain's reference to the graph and reset the derived state. The graph itself is freed with the last
    /// FilterGraphToken. Idempotent.
    auto Reset() noexcept -> void;

    // ========================================================================
    // === FRAME I/O ===
    // ========================================================================
    /// Token for the active graph, null while unbuilt. Every frame from ReceiveFrame() must carry one until its surface
    /// is retired.
    [[nodiscard]] auto GetCurrentGraphToken() const noexcept -> FilterGraphToken { return graph; }
    /// Pull one filtered frame, PTS and duration rescaled to 1/PTSTICKS; the caller must unref @p out. Returns 0,
    /// AVERROR(EAGAIN) when no frame is ready, AVERROR_EOF when the graph is drained, or AVERROR(EINVAL) while unbuilt.
    [[nodiscard]] auto ReceiveFrame(AVFrame *out) noexcept -> int;
    /// Feed a decoded frame into the graph; nullptr signals EOS and flushes. Returns 0 or a negative FFmpeg error,
    /// AVERROR(EINVAL) while unbuilt.
    [[nodiscard]] auto SendFrame(AVFrame *frame) noexcept -> int;

    // ========================================================================
    // === OUTPUT TIMING ===
    // ========================================================================
    /// Rate the chain emits ahead of any fps filter: the source rate, doubled by a field-rate deinterlacer (1080i25
    /// reports 50000). The mode matcher needs it, as the rate behind the fps filter would only re-assert the current
    /// mode. 0 while unbuilt and when the stream declares no frame rate.
    [[nodiscard]] auto GetNaturalRateMilliHz() const noexcept -> uint32_t {
        return naturalRateMilliHz.load(std::memory_order_relaxed);
    }
    /// Approximate output frame duration for the A/V sync controller; 20 ms (50 fps) while unbuilt.
    [[nodiscard]] auto GetOutputFrameMs() const noexcept -> int { return outputFrameMs; }
    /// True if the chain ends with `fps=N`, the only filter a seek-sized PTS jump corrupts: it bridges the jump with
    /// many duplicates at stale PTS, which sets off catch-up cascades. bwdif/yadif keep at most 1-2 fields from before
    /// the seek. A seek flush asks this before it pays for the ~100 ms rebuild.
    [[nodiscard]] auto HasFpsFilter() const noexcept -> bool { return hasFpsFilter; }
    /// True if the chain holds a frame back until the next one arrives and releases it on an EOF flush: a software
    /// deinterlacer or `fps=N`. Reverse trick asks this after each codec drain, since a step's lone frame would
    /// otherwise come out only with the next step. deinterlace_vaapi does not count: at frame rate it delays only
    /// priming frames, which EOF does not release.
    [[nodiscard]] auto HasFrames() const noexcept -> bool { return hasFrames; }

  private:
    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    /// Reset the derived state and return false, for the Build() failure paths once a graph exists. That graph is a
    /// local of Build() and frees itself.
    [[nodiscard]] auto FailBuild() noexcept -> bool;

    // ========================================================================
    // === STATE ===
    // ========================================================================
    AVFilterContext *bufferSinkCtx{};     ///< Owned by graph; valid only while graph is live
    AVFilterContext *bufferSrcCtx{};      ///< Owned by graph; valid only while graph is live
    std::shared_ptr<AVFilterGraph> graph; ///< Active graph; null while unbuilt
    bool hasFpsFilter{false};             ///< See HasFpsFilter()
    bool hasFrames{false};                ///< See HasFrames()
    /// Source args, chain and output size of the last build, so an unchanged compact rebuild is not logged again.
    /// Survives Reset(), as it tracks the log and not the graph.
    std::string lastGraphKey;
    std::atomic<uint32_t> naturalRateMilliHz{0}; ///< See GetNaturalRateMilliHz()
    int outputFrameMs{20};                       ///< See GetOutputFrameMs()
};

#endif // VDR_VAAPIVIDEO_FILTER_H
