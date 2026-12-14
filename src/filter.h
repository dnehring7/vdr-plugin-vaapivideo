// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file filter.h
 * @brief VAAPI VPP filter chain: deinterlace, scale, opt-in denoise/sharpen, and HDR classification.
 *
 * cVideoFilterChain is codec-agnostic: Build() gets every decision through BuildParams, so it
 * depends on no decoder, display or VaapiContext. Every frame a graph produces holds a
 * FilterGraphToken, so a retired graph outlives its in-flight surfaces (freeing it earlier is a
 * VA-driver use-after-free). The HDR helpers live here because they classify decoded AVFrames
 * and drive the scale_vaapi color directives.
 */

#ifndef VDR_VAAPIVIDEO_FILTER_H
#define VDR_VAAPIVIDEO_FILTER_H

#include "common.h"
#include "config.h"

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

/// Classify the HDR kind from color_primaries, color_trc and bit depth. The codec profile is no
/// gate: HEVC Main10 can carry BT.709 SDR, and ad-insertion frames inside an HDR program fall
/// back to Sdr.
[[nodiscard]] auto ClassifyHdrKind(const AVFrame *frame) noexcept -> StreamHdrKind;

/// Extract HDR10 static metadata (mastering display, content light level) from AVFrame side
/// data. Either blob may be missing: check hasMasteringDisplay / hasContentLight before reading
/// the payload.
[[nodiscard]] auto ExtractHdrInfo(const AVFrame *frame) noexcept -> HdrStreamInfo;

/// True if the frame's luma samples are at least @p minBits wide. Reads the pixel-format
/// descriptor, not a format list, so any driver-chosen surface (P010, NV20, YUV420P10LE) resolves.
[[nodiscard]] auto IsFrameBitDepthAtLeast(const AVFrame *frame, int minBits) noexcept -> bool;

/// Software pixel format of a decoded frame, for HW (AV_PIX_FMT_VAAPI) and SW decode alike. A
/// VAAPI frame reports its frames context's sw_format, so the bit depth is known without
/// downloading the surface; AV_PIX_FMT_NONE when unknown.
[[nodiscard]] auto ResolveSwPixFmt(const AVFrame *frame) noexcept -> AVPixelFormat;

// ============================================================================
// === FILTER GRAPH TOKEN ===
// ============================================================================

/// Keep-alive handle every produced frame holds on the graph that produced it.
///
/// The graph, not just the surface: a VPP surface stays tied to the VA context that rendered it,
/// and syncing it (av_hwframe_map() does on export) reaches back into that context. The AVFrame
/// refcounts the surface but nothing refcounts the context, so a graph freed while its frames are
/// still queued (up to ~1.3 s: DECODER_RESERVE_CAPACITY + display prerender) crashes the display
/// thread on its next export. Rapid ScaleVideo() rebuilds (skin menu open/close) hit that window.
/// Const: holders extend the graph's lifetime and never touch it.
using FilterGraphToken = std::shared_ptr<const AVFilterGraph>;

/// Deleter that frees a filter graph under the VA driver mutex: the last FilterGraphToken can drop
/// on any thread (decode, present, display, or main during Clear()), and avfilter_graph_free()
/// calls vaDestroyContext/vaDestroyConfig. Same-thread re-entry (a Reset() dropping the last
/// reference) is safe on every supported VDR: cMutex::Lock() skips it (thread.c 5.7), and older
/// ERRORCHECK mutexes return EDEADLK without blocking while `locked` balances. No other lock is
/// taken while freeing.
struct FreeFilterGraphLocked {
    /// Borrowed from cVaapiDisplay; outlives every token, because the device tears the decoder and
    /// all its frames down before the display.
    cMutex *vaDriverMutex{nullptr};
    /// Free @p graph, holding vaDriverMutex across the teardown when one was supplied.
    auto operator()(AVFilterGraph *graph) const noexcept -> void;
};

// ============================================================================
// === VIDEO FILTER CHAIN ===
// ============================================================================

/// VAAPI post-processing filter graph with frame-lifetime-tied retirement.
///
/// Lifecycle: Build() on the first decoded frame, SendFrame()/ReceiveFrame() per frame, Reset()
/// whenever the chain must change (Clear, resize, display mode, trick transition, a rejected
/// frame), then Build() again. Reset() and the destructor drop only the chain's own reference;
/// in-flight FilterGraphTokens keep a retired graph alive.
///
/// Not thread-safe: callers serialize on the decoder's codecMutex and hold the VA driver mutex
/// around Build() and Reset(), which also run on the thread that flushes (Clear(), FlushForSeek()).
/// Whichever thread drops the last token frees the graph, serialized by FreeFilterGraphLocked.
class cVideoFilterChain {
  public:
    cVideoFilterChain() = default;           ///< No graph until Build().
    ~cVideoFilterChain() noexcept = default; ///< Drops its token; frames in flight keep the graph alive.
    ///@{
    /// Frames hold tokens to its graph: no copies, no moves.
    cVideoFilterChain(const cVideoFilterChain &) = delete;
    cVideoFilterChain(cVideoFilterChain &&) noexcept = delete;
    auto operator=(const cVideoFilterChain &) -> cVideoFilterChain & = delete;
    auto operator=(cVideoFilterChain &&) noexcept -> cVideoFilterChain & = delete;
    ///@}

    // ========================================================================
    // === NESTED TYPES ===
    // ========================================================================
    /// All inputs Build() needs, filled per call. Build() keeps only its own buffer refs and vaDriverMutex.
    struct BuildParams {
        // --- Source stream ---
        int fpsDen{1};                     ///< GetStreamFrameRate().den: the codec's rate, else the container's
        int fpsNum{0};                     ///< GetStreamFrameRate().num; 0 = unknown (defaults to 50)
        AVBufferRef *hwDeviceRef{nullptr}; ///< VAAPI device (required, borrowed -- Build() refs internally)
        AVBufferRef *hwFramesCtx{nullptr}; ///< codecCtx->hw_frames_ctx; nullptr for SW decode
        bool streamInterlaced{false};      ///< Positive sequence/container hint; forces deinterlace when set
        cMutex *vaDriverMutex{nullptr};    ///< Stored in the graph's deleter -- see FreeFilterGraphLocked

        // --- Target surface ---
        uint32_t outputHeight{0}; ///< Target video rect height
        uint32_t outputParDen{1}; ///< Scanout pixel aspect denominator (see outputParNum)
        /// Scanout pixel aspect numerator, from ModePixelAspectRatio(): 1:1 on square-pixel timings, 64:45 on
        /// 720x576 flagged 16:9. KMS scans out 1:1, so only the DAR fit can compensate an anamorphic raster; the
        /// TV stretches the result back out.
        uint32_t outputParNum{1};
        /// Display refresh in millihertz; decides whether an fps re-timing filter is needed. Not whole Hz: on a
        /// genuine 59.94 Hz mode, 60 would read as a mismatch and insert an fps=60 that duplicates a frame
        /// about every 1000.
        uint32_t outputRefreshMilliHz{0};
        uint32_t outputWidth{0}; ///< Target video rect width; VPP output is DAR-fitted for 1:1 KMS scanout

        // --- Output format decisions (resolved by caller before Build) ---
        bool deepOutput{false};     ///< SDR as P010 (10-bit output): the VPP passes keep their in-between values
        HdrStreamInfo hdrInfo{};    ///< Picks the PQ or HLG transfer function in the scale_vaapi args
        bool hdrPassthrough{false}; ///< true -> emit P010 + BT.2020 color directives; false -> NV12 BT.709

        // --- GPU capabilities (queried from GpuCaps by caller) ---
        std::string_view deinterlaceMode; ///< Best advertised mode "motion_adaptive"/"bob"/...; empty = skip HW deint
        /// Bit (1u<<VppDeintMode) per driver-supported mode; bounds ClampDeinterlaceMode
        unsigned deinterlaceModeMask{};

        // --- Post-processing policies (resolved from config by caller) ---
        bool deband{false};                     ///< Software gradfun before the scale (8-bit sources only)
        DenoiseMode denoise{DenoiseMode::Auto}; ///< Denoise: none, a software hqdn3d preset, or Hw
        int hwDenoiseLevel{0};                  ///< denoise_vaapi strength for Hw on a capable GPU; 0 = none
        int hwSharpenLevel{0};                  ///< sharpness_vaapi strength for Hw on a capable GPU; 0 = none
        ScaleMode scale{ScaleMode::Auto};       ///< Scaler: scale_vaapi, or swscale lanczos/bilinear
        SharpenMode sharpen{SharpenMode::Auto}; ///< Sharpening: none, a software unsharp preset, or Hw
        DeinterlaceMode userDeint{DeinterlaceMode::Auto}; ///< Deinterlacer selection (GPU clamp or SW block)

        // --- Manual zoom (symmetric crop before scale) ---
        double cropH{0.0}; ///< Per-side horizontal crop fraction (decoder derives it from the zoom-in factor); 0 = none
        double cropV{0.0}; ///< Per-side vertical crop fraction (decoder derives it from the zoom-in factor); 0 = none

        // --- Stereo 3D ---
        uint32_t stereo3d{0}; ///< DRM_MODE_FLAG_3D_* layout of the active mode; 0 = 2D

        // --- Playback mode flags ---
        bool compactLog{false};   ///< Resize/mode/trick/seek rebuild: one dsyslog line, not the full diagnostic
        bool stillPicture{false}; ///< Single I-frame: no deinterlacer (a temporal one would never flush)
        bool trickMode{false};    ///< Trick speed: minimal chain + 1x deinterlace (yadif holds one frame)
    };

    // ========================================================================
    // === GRAPH LIFECYCLE ===
    // ========================================================================
    /// Build the filter graph. Source geometry and format (size, SAR, interlaced flag, pixel format,
    /// colorspace, range) come from @p firstFrame, every policy decision from @p params. Returns true
    /// at once if already built; on error returns false and leaves the chain unbuilt.
    [[nodiscard]] auto Build(AVFrame *firstFrame, const BuildParams &params) -> bool;

    /// True after Build() succeeds and until Reset() is called.
    [[nodiscard]] auto IsBuilt() const noexcept -> bool { return graph_ != nullptr; }

    /// Retire the active graph: drop the chain's reference and reset the derived state, so IsBuilt()
    /// turns false. The graph is freed with the last reference: here when no frame holds a token,
    /// otherwise when the last in-flight token drops. Idempotent.
    auto Reset() noexcept -> void;

    // ========================================================================
    // === FRAME I/O ===
    // ========================================================================
    /// Token for the active graph (null while unbuilt). Every frame pulled from
    /// ReceiveFrame() must carry one until its surface is retired -- see FilterGraphToken.
    [[nodiscard]] auto GetCurrentGraphToken() const noexcept -> FilterGraphToken { return graph_; }

    /// Pull one filtered frame, PTS and duration rescaled to 1/PTSTICKS. Returns 0 on success (caller
    /// owns @p out and must unref), AVERROR(EAGAIN) if no frame is ready yet, AVERROR_EOF when the
    /// graph is drained, AVERROR(EINVAL) while unbuilt.
    [[nodiscard]] auto ReceiveFrame(AVFrame *out) noexcept -> int;

    /// Feed a decoded frame into the graph; nullptr signals EOS and flushes. Returns 0 on success,
    /// a negative FFmpeg error otherwise, AVERROR(EINVAL) while unbuilt.
    [[nodiscard]] auto SendFrame(AVFrame *frame) noexcept -> int;

    // ========================================================================
    // === OUTPUT TIMING ===
    // ========================================================================
    /// Rate the chain emits in millihertz, before any fps re-timing: source rate times the
    /// field-rate factor (2x behind a field-rate deinterlacer, so 1080i25 reports 50000). Being
    /// display-independent is what makes it the mode matcher's input; the post-fps-filter rate would
    /// only re-assert the current mode. Returns 0 before the first successful Build(), after Reset(),
    /// and when the stream declares no frame rate.
    [[nodiscard]] auto GetNaturalOutputRateMilliHz() const noexcept -> uint32_t {
        return naturalOutputRateMilliHz_.load(std::memory_order_relaxed);
    }
    /// Approximate output frame duration in ms (1000 / output fps), set by Build(). Returns the 20 ms
    /// (50 fps) fallback while unbuilt, a failed Build() included. Feeds the A/V sync controller.
    [[nodiscard]] auto GetOutputFrameDurationMs() const noexcept -> int { return outputFrameDurationMs_; }
    /// True iff the active chain has a temporal filter that a seek-sized PTS jump corrupts, which only
    /// `fps=N` does. With a source rate below the display rate, it bridges previous_output_pts to the
    /// first post-seek input with many duplicates at stale PTS, setting off long stale-jitter /
    /// catch-up cascades; bwdif/yadif keep at most 1-2 pre-seek fields and self-clear. A seek flush
    /// asks this to decide whether to pay the ~100 ms rebuild.
    [[nodiscard]] auto HasFpsFilter() const noexcept -> bool { return hasFpsFilter_; }
    /// True iff the active chain holds a frame back until the next one arrives and releases it on an EOF
    /// flush: a software deinterlacer (yadif, bwdif, w3fdif) or `fps=N`. Reverse trick asks this after each
    /// codec drain, since a step's lone frame would otherwise come out only with the next step.
    /// deinterlace_vaapi does not count: at frame rate (trick) it delays only priming frames, and EOF
    /// releases none of them.
    [[nodiscard]] auto HoldsFrames() const noexcept -> bool { return holdsFrames_; }

  private:
    // ========================================================================
    // === BUILD FAILURE ===
    // ========================================================================
    /// Reset the derived state (filter-context pointers, hasFpsFilter_, holdsFrames_,
    /// outputFrameDurationMs_, naturalOutputRateMilliHz_) to the unbuilt defaults and return false. For the Build()
    /// failure paths once a graph exists; that half-built graph is a Build() local and frees itself, so this never
    /// touches graph_.
    [[nodiscard]] auto FailBuild() noexcept -> bool;

    // ========================================================================
    // === STATE ===
    // ========================================================================
    AVFilterContext *bufferSinkCtx_{}; ///< Owned by graph_; valid only while graph_ is live
    AVFilterContext *bufferSrcCtx_{};  ///< Owned by graph_; valid only while graph_ is live
    /// Active graph; null until the first Build() and after every Reset(). The FilterGraphTokens
    /// produced frames hold on it keep a retired graph's VA context alive.
    std::shared_ptr<AVFilterGraph> graph_;
    bool hasFpsFilter_{false}; ///< The active chain ends with `fps=N` (see HasFpsFilter())
    bool holdsFrames_{false};  ///< See HoldsFrames()
    /// Source args, chain and output size of the previous build. A compact rebuild matching it
    /// byte for byte skips the chain line (reverse trick rebuilds an identical graph every keyframe
    /// step). Survives Reset() on purpose: it tracks the log, not the graph.
    std::string lastChainLogKey_;
    /// Pre-fps-filter output rate (see GetNaturalOutputRateMilliHz()); the decode thread publishes it
    /// with the stream format for display-mode matching.
    std::atomic<uint32_t> naturalOutputRateMilliHz_{0};
    int outputFrameDurationMs_{20}; ///< 20 = 50 fps fallback; set by Build()
};

#endif // VDR_VAAPIVIDEO_FILTER_H
