// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file decoder.h
 * @brief Threaded VAAPI decoder with VPP filter graph and audio-mastered A/V sync
 */

#ifndef VDR_VAAPIVIDEO_DECODER_H
#define VDR_VAAPIVIDEO_DECODER_H

#include "common.h"
#include "filter.h"
#include "stream.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <queue>
#include <span>
#include <vector>

// VA-API
#include <va/va.h>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

class cAudioProcessor;
class cVaapiDisplay;
struct VaapiContext;

// ============================================================================
// === CONSTANTS ===
// ============================================================================

/// Cap on the decode-ahead reserve (handoffQueue + jitterBuf, ~1.3 s at 50 fps). The decode thread backpressures
/// before the published total (or handoffQueue alone) would pass it; each stage also drops oldest past it as a
/// runaway guard. Bounds GPU surface retention (64 4K NV12 surfaces ~= 0.8 GB GTT) yet dwarfs the <40 ms VPP variance
/// and the 8-slot display prerender. In the header for device.cpp's static_assert on its backpressure gate.
inline constexpr size_t DECODER_RESERVE_CAPACITY = 64;
/// Fast-trick hold for a step without two PTS (about one field period at 50 Hz); slow forward paces on content.
inline constexpr int DECODER_TRICK_HOLD_DEFAULT_MS = 20;
/// Depth-1: Poll() throttles the producer; overflow drops incoming.
inline constexpr size_t DECODER_TRICK_QUEUE_CAPACITY = 1;

// ============================================================================
// === STRUCTURES ===
// ============================================================================

/// Decoded output frame. Owns the AVFrame reference that keeps the VAAPI surface alive.
/// The display thread releases it after the DRM pageflip retires the surface.
struct VaapiFrame {
    VaapiFrame() = default; ///< Empty; the decoder fills it.
    ~VaapiFrame() noexcept; ///< Drops the surface reference (if owned) before graphToken.
    ///@{
    /// Owns a surface reference and travels by unique_ptr: no copies, no moves.
    VaapiFrame(const VaapiFrame &) = delete;
    VaapiFrame(VaapiFrame &&) noexcept = delete;
    auto operator=(const VaapiFrame &) -> VaapiFrame & = delete;
    auto operator=(VaapiFrame &&) noexcept -> VaapiFrame & = delete;
    ///@}

    // ========================================================================
    // === DATA ===
    // ========================================================================
    AVFrame *avFrame{}; ///< VAAPI surface buffer ref; keep alive until DRM retires it.
    /// Keeps the producing VPP graph alive while this surface is in flight (see FilterGraphToken); null for unfiltered
    /// frames. Released after avFrame: the dtor body frees avFrame first, and MapVaapiFrame() hands both to the
    /// DrmFramebuffer together.
    FilterGraphToken graphToken;
    bool ownsFrame{true}; ///< False once MapVaapiFrame() took avFrame (and nulled it); the dtor then frees nothing.
    /// clearEpoch at production (decode thread). The present thread drops frames older than the current clearEpoch,
    /// so pre-Clear material discards itself whatever the decode/present/Clear() race timing.
    uint64_t producedEpoch{0};
    int64_t pts{AV_NOPTS_VALUE}; ///< Presentation timestamp in 90 kHz units.
    bool stillPicture{false};    ///< Produced in still mode: shown unsynced even after the drain ends the mode.
    /// Painted by the device (black frame, notice, splash), not decoded; the display keeps the stream-start trace
    /// armed for such a frame.
    bool synthetic{false};
    VASurfaceID vaSurfaceId{VA_INVALID_SURFACE}; ///< Cached from avFrame->data[3] for zero-copy DRM PRIME export.
};

// ============================================================================
// === DECODER CLASS ===
// ============================================================================

/// Threaded VAAPI decoder. Pipeline and lock order: decoder.cpp's file comment and SYNCHRONIZATION below. The public
/// API runs on VDR's player and device threads; decode (Action()) and presentation (cPresenter) run on their own
/// cThreads. Cross-thread state is atomic or guarded by one of the mutexes below.
class cVaapiDecoder : public cThread {
  public:
    /// Both pointers are borrowed and must outlive the decoder; neither thread is started until Initialize().
    cVaapiDecoder(cVaapiDisplay *display, VaapiContext *vaapiCtx);
    ~cVaapiDecoder() noexcept override; ///< Calls Shutdown().
    ///@{
    /// Its two threads point back at it: no copies, no moves.
    cVaapiDecoder(const cVaapiDecoder &) = delete;
    cVaapiDecoder(cVaapiDecoder &&) noexcept = delete;
    auto operator=(const cVaapiDecoder &) -> cVaapiDecoder & = delete;
    auto operator=(cVaapiDecoder &&) noexcept -> cVaapiDecoder & = delete;
    ///@}

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    [[nodiscard]] auto Initialize() -> bool;             ///< Allocate staging frames, set ready, start both threads.
    [[nodiscard]] auto IsReady() const noexcept -> bool; ///< True after Initialize() succeeds.
    /// Attach the A/V sync master clock (an atomic pointer, read by the present thread).
    auto SetAudioProcessor(cAudioProcessor *audio) -> void;
    /// Hook called once per decode-loop iteration, including the ~100 ms idle ticks, so the device gets a tick even
    /// while a scrambled channel delivers no PES. Set before Initialize() starts the thread.
    auto SetLoopTickCallback(std::function<void()> callback) -> void;
    /// Hook the decode thread calls after a filter-graph build on the packet path: width, shown height (2x a field's)
    /// plus the chain's pre-fps-filter rate (field rate when deinterlacing: 1080i25 reports 50000 mHz), for the
    /// device's display-mode policy on live TV and recordings, whose rate is unknown until FFmpeg has parsed the VUI.
    /// Set before Initialize().
    auto SetStreamFormatCallback(std::function<void(uint32_t width, uint32_t height, uint32_t rateMilliHz)> callback)
        -> void;
    auto Shutdown() -> void; ///< Stop both threads and release all resources. Idempotent via the stopping flag.

    // ========================================================================
    // === CODEC ===
    // ========================================================================
    /// Open (or reuse) a decoder; HW versus SW via SelectVideoBackendCap() + GpuCaps. Reuse requires the same codec
    /// ID, HW/SW choice and extradata; anything else tears the context down.
    [[nodiscard]] auto OpenCodecWithInfo(const VideoStreamInfo &info) -> bool;
    auto RequestCodecReopen() -> void; ///< Force full codec teardown on next OpenCodecWithInfo() even for same ID.

    // ========================================================================
    // === PACKET FEED ===
    // ========================================================================
    /// PES path: parse raw NAL bytes with av_parser_parse2() and queue the complete AUs.
    auto EnqueueData(const uint8_t *data, size_t size, int64_t pts) -> void;
    /// Mediaplayer path (cVaapiDevice::SubmitVideoPacket()): queue a clone of a pre-demuxed AU.
    auto EnqueuePacket(const AVPacket *packet) -> void;
    /// Cross-thread snapshot of the decode-ahead reserve (jitterBuf + handoff), for the device's backpressure and
    /// EOS depth.
    [[nodiscard]] auto GetDecodedReserveSize() const noexcept -> size_t {
        return publishedDecodedReserveSize.load(std::memory_order_relaxed);
    }
    [[nodiscard]] auto GetQueueSize() const -> size_t; ///< Packets waiting in the decode queue.
    [[nodiscard]] auto IsQueueEmpty() const -> bool;   ///< VDR Flush(): true once the decode thread took every packet.
    [[nodiscard]] auto IsQueueFull() const -> bool;    ///< True when queue has reached DECODER_QUEUE_CAPACITY.

    // ========================================================================
    // === FLUSH / DRAIN ===
    // ========================================================================
    auto Clear() -> void;      ///< Flush queued packets, codec buffers, and filter graph; resets A/V sync state.
    auto ClearQueue() -> void; ///< Discard all queued packets without touching codec or filter state.
    /// Clear() for a seek inside one stream: keeps the filter graph unless it has an fps filter, and carries the
    /// converged A/V offset across as a seek hint.
    auto FlushForSeek() -> void;
    /// Force-drain the parser's held-back AU; required for a still picture (single I-frame delivery).
    auto FlushParser() -> void;
    /// True from the request until the drained reorder tail is in the reserve, so an EOS depth poll never reads 0
    /// while the decode thread still filters that tail. Pending is read first: the drain sets active before it clears
    /// pending.
    [[nodiscard]] auto IsCodecDrainPending() const noexcept -> bool {
        return codecDrainPending.load(std::memory_order_acquire) || codecDrainActive.load(std::memory_order_acquire);
    }
    /// FlushParser() + parser recreate (a flushed AVCodecParser keeps a stale frame_start_found that would cut the
    /// next AU at its first NAL). Called once the first keyframe's PES of a live codec open is complete, so it
    /// decodes without waiting for the next PES, and before an EOS drain.
    auto ReleasePendingAccessUnit() -> void;
    /// Ask the decode thread to drain the codec's reorder buffer and the filter chain (still picture, EOS).
    auto RequestCodecDrain() -> void;

    // ========================================================================
    // === PLAYBACK CONTROL ===
    // ========================================================================
    auto NotifyAudioChange() -> void; ///< Arm freerun after an audio codec/track switch; audio clock is NOPTS briefly.
    /// Schedule a debounced filter-graph rebuild, such as after a ScaleVideo() resize.
    auto RequestFilterRebuild() -> void;
    /// Presentation hold: Freeze() sets it, Play() and TrickSpeed() clear it (VDR's paused flag stays set through
    /// slow motion). The drain then holds jitterBuf against the pinned clock; a clock-less pause would freerun at
    /// vsync rate and resume far ahead of audio, a drain-stall loop that never recovers.
    auto SetDevicePaused(bool paused) noexcept -> void;
    auto SetLiveMode(bool live) -> void; ///< Hard-ahead policy: true = live TV (sleep), false = replay (block).
    /// Still mode: a minimal chain without a deinterlacer for single-frame output; the codec drain clears it.
    auto SetStillPictureMode(bool mode) -> void;

    // ========================================================================
    // === TRICK PLAY ===
    // ========================================================================
    /// True while packets go through the depth-1 trick queue, including the window after Play() in which the present
    /// thread is still resolving the exit (RequestTrickExit()'s cancellation grace). Feed gates hold normal-play
    /// packets during it.
    [[nodiscard]] auto IsInTrickMode() const noexcept -> bool {
        return trickSpeed.load(std::memory_order_acquire) != 0;
    }
    /// True once the trick pacing deadline has passed (always in normal play).
    [[nodiscard]] auto IsReadyForNextTrickFrame() const noexcept -> bool;
    auto RequestTrickExit() -> void; ///< Deferred Play()-without-TrickSpeed(0); cleared if SetTrickSpeed() follows.
    /// Configure trick-play pacing: speed 0 returns to normal play; fast = FF/REW, stepping on keyframes.
    auto SetTrickSpeed(int speed, bool forward = true, bool fast = false) -> void;
    /// Claim the next paced trick step from the feed thread, for an audio-only replay that never reaches
    /// SubmitTrickFrame(). Non-blocking (a feed thread must not sleep): false = hold running; true = due, next deadline
    /// armed from the content distance (GetTrickHoldMs()). @p prevPts is the caller's own previous step (AV_NOPTS_VALUE
    /// on entry).
    [[nodiscard]] auto TakeTrickStep(int64_t pts, int64_t prevPts) -> bool;

    // ========================================================================
    // === STREAM INFO ===
    // ========================================================================
    /// PTS of the last frame the present thread submitted or sync-dropped, in 90 kHz ticks, or AV_NOPTS_VALUE.
    /// Published by PublishLastPts() from SyncAndSubmitFrame() and SubmitTrickFrame(); NOPTS after a flush or a
    /// trick generation change. Feeds the device STC.
    [[nodiscard]] auto GetLastPts() const noexcept -> int64_t;
    [[nodiscard]] auto GetStreamAspect() const -> double; ///< Stream DAR (width x SAR / height), or 0.0 when closed.
    [[nodiscard]] auto GetStreamHeight() const -> int;    ///< Shown height (2x a field's), or 0 when closed.
    [[nodiscard]] auto GetStreamWidth() const -> int;     ///< Coded stream width, or 0 when closed.

    // ========================================================================
    // === DIAGNOSTICS ===
    // ========================================================================
    /// Stream-start trace: first decoded, presented and clock-paced frame against the switch epoch.
    auto ArmStartTrace(uint64_t epochMs) noexcept -> void;
    auto DisarmStartTrace() noexcept -> void; ///< Drop pending stream-start milestones.
    /// Sample the multiplex's A/V interleave: how far the video feed runs ahead of @p audioPts, the PTS of an audio AU
    /// arriving now. Called from both audio feed paths (PES and mediaplayer); reported by the A/V-locked trace and the
    /// sync log.
    auto NoteAudioPts(int64_t audioPts) noexcept -> void;

  protected:
    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action() -> void override; ///< Decode thread: dequeue -> VAAPI decode -> filter -> hand off to presenter.

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// The drain + A/V-sync controller runs on its own thread, so a slow 4K VPP step on the decode thread never
    /// stalls presentation. cThread runs one Action() per instance, hence a second cThread.
    class cPresenter : public cThread {
      public:
        /// @p owner must outlive the thread; cVaapiDecoder::Shutdown() joins before tearing down members.
        explicit cPresenter(cVaapiDecoder *owner) noexcept : cThread("vaapivideo/present"), owner_(owner) {}
        ~cPresenter() noexcept override = default; ///< Already joined by cVaapiDecoder::Shutdown().
        ///@{
        /// A thread bound to its owner: no copies, no moves.
        cPresenter(const cPresenter &) = delete;
        cPresenter(cPresenter &&) noexcept = delete;
        auto operator=(const cPresenter &) -> cPresenter & = delete;
        auto operator=(cPresenter &&) noexcept -> cPresenter & = delete;
        ///@}

        /// Public join wrapper (cThread::Cancel is protected).
        auto Stop(int waitSeconds) -> void { Cancel(waitSeconds); }

      protected:
        /// The loop lives in cVaapiDecoder::PresentAction(), next to the state it drives.
        auto Action() -> void override { owner_->PresentAction(); }

      private:
        cVaapiDecoder *owner_; ///< Stable for the thread's life: set before Start(), joined first in Shutdown().
    };

    /// Depth policy of PushPacketToQueue(). Bounded: trick mode drops the incoming packet on overflow, normal
    /// mode the oldest. Unbounded: a parser flush's last AU, or the second field of a kept PAFF I-frame --
    /// neither builds up, and dropping either loses a picture at trick depth 1.
    enum class QueueDepth : uint8_t { Bounded, Unbounded };

    // ========================================================================
    // === PRESENTATION THREAD ===
    // ========================================================================
    /// Present thread only. Release threshold for dueIn (headPts - clock - latency): half a refresh period around
    /// the targeted vblank (half a frame before the mode is known). Shared by the drain loop and the waitMs sleep
    /// so the two cannot disagree.
    [[nodiscard]] auto GetPresentWakeThreshold90k() const noexcept -> int64_t;
    /// Present thread only. True once clearEpoch moved past this iteration's presentEpoch: the frame or PTS in hand
    /// belongs to a superseded generation.
    [[nodiscard]] auto IsPresentEpochStale() const noexcept -> bool;
    /// Consume a pending Clear() / FlushForSeek(): reset the EMA, drop jitterBuf, zero pendingDrops and
    /// @p lastDrainMs. @p preserveSeekHint comes from the request itself (see jitterFlushRequest).
    auto PerformJitterFlush(uint64_t &lastDrainMs, bool preserveSeekHint) noexcept -> void;
    /// Presentation thread body: splice handoffQueue into the private jitterBuf, due-gated drain into
    /// SyncAndSubmitFrame(). Owns the whole A/V-sync controller state.
    auto PresentAction() -> void;
    /// Present thread only. Stores @p pts unless clearEpoch moved past presentEpoch (Clear-race guard).
    auto PublishLastPts(int64_t pts) noexcept -> void;
    /// Submit unless clearEpoch raced this iteration; a stale frame is dropped silently and returns true, so callers
    /// do not count it as a submit failure.
    [[nodiscard]] auto SubmitIfCurrent(std::unique_ptr<VaapiFrame> frame) -> bool;
    /// Stream-start trace: the first frame handed to the display and the first clock-paced frame.
    auto TracePresent(int64_t pts, const cAudioProcessor *ap, const char *path, bool paced,
                      int64_t rawDelta90k) noexcept -> void;
    /// Broadcast handoffCondition so the present thread acts on a control change (flush, freerun arm, trick exit,
    /// pause) at once instead of after the bounded due-gate wait.
    auto WakePresenter() noexcept -> void;

    // ========================================================================
    // === PARSER / PACKET QUEUE ===
    // ========================================================================
    /// False = drop: fast forward keeps keyframes (and a PAFF I-frame's 2nd field). Caller holds parserMutex.
    [[nodiscard]] auto AdmitInFastForward() -> bool;
    /// False = drop: an MPEG-1/2 picture before the first I after a Clear(). Caller holds parserMutex.
    [[nodiscard]] auto AdmitParsedAu(std::span<const uint8_t> au) -> bool;
    /// Packet of a parsed AU (MPEG-2 display size made explicit); null = OOM. Caller holds parserMutex.
    [[nodiscard]] auto CreateAuPacket(std::span<const uint8_t> au) -> std::unique_ptr<AVPacket, FreeAVPacket>;
    /// The one path from av_parser_parse2() to packetQueue: gates, packet, queue. Caller holds parserMutex.
    auto EnqueueParsedAu(std::span<const uint8_t> au, QueueDepth depth) -> void;
    auto FlushParserLocked() -> void; ///< NULL-input flush of av_parser_parse2. Caller holds parserMutex.
    /// Takes ownership of @p pkt; true = queued. Shared by the PES feed, the parser flush and the mediaplayer.
    [[nodiscard]] auto PushPacketToQueue(AVPacket *pkt, QueueDepth depth) -> bool;
    auto RecreateParser() -> void; ///< Fresh parser, drops a kept head. Caller holds parserMutex.

    // ========================================================================
    // === DECODE ===
    // ========================================================================
    /// avcodec_send_packet() + drain loop, appending the frames. Caller holds codecMutex; codecCtx is set.
    auto DecodeOnePacket(AVPacket *pkt, std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;
    /// NULL-packet EOS drain, then avcodec_flush_buffers() to re-arm the codec. Caller holds codecMutex.
    auto DrainCodecAtEos(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;
    /// Label a NOPTS decoded frame from lastDecodedPts before it enters the chain. Caller holds codecMutex.
    auto FillMissingFramePts(AVFrame *frame) noexcept -> void;
    /// Field geometry and colorimetry for decodedFrame; returns the shown height. Caller holds codecMutex.
    [[nodiscard]] auto PrepareDecodedFrame() noexcept -> int;
    /// avcodec_flush_buffers() + drop the staging frames; the NOPTS label chain restarts. Caller holds codecMutex and
    /// vaDriverMutex.
    auto FlushCodecAndFrames() -> void;
    /// Shared body of Clear() (@p forSeek false: the graph and the seek hint go) and FlushForSeek() (true: a graph
    /// without an fps filter and the seek hint survive). The seek-hint policy travels inside the flush request, so the
    /// present thread always consumes a flush together with its matching policy.
    auto FlushPipeline(bool forSeek) -> void;
    /// Codec-reported rate, else the container's; 0/1 when neither knows. Caller holds codecMutex.
    [[nodiscard]] auto GetStreamFrameRate() const noexcept -> AVRational;
    /// Starvation diagnostic: counts packets and keyframes until the first frame lands; one load after that.
    auto NoteStarvationTick(const AVPacket *pkt) noexcept -> void;

    // ========================================================================
    // === COLOR / HDR ===
    // ========================================================================
    /// Fill UNSPECIFIED frame color from the container hints, so VP9/DV streams classify as HDR. Caller holds
    /// codecMutex.
    auto ApplyContainerColorHints(AVFrame *frame) const noexcept -> void;
    /// ExtractHdrInfo() plus the container's mastering/content-light data where the frame lacks it. Caller holds
    /// codecMutex.
    [[nodiscard]] auto ResolveHdrInfo(const AVFrame *frame) const noexcept -> HdrStreamInfo;
    /// True when the stream, GPU (vppP010), display and the HdrMode setting all permit HDR passthrough.
    [[nodiscard]] auto ShouldUseHdrPassthrough(const HdrStreamInfo &info) const noexcept -> bool;

    // ========================================================================
    // === FILTER GRAPH ===
    // ========================================================================
    /// Fill BuildParams and delegate to filterChain.Build(). @p compactLog = chain line only, for rebuilds of an
    /// unchanged chain (resize, seek, trick, recovery); false for a first build or a channel switch.
    [[nodiscard]] auto BuildFilterGraph(AVFrame *firstFrame, bool compactLog = false) -> bool;
    /// Cancel a debounced rebuild that an explicit filter reset just subsumed.
    auto CancelFilterRebuild() noexcept -> void;
    /// av_frame_clone() the filtered surface and read its VASurfaceID from data[3].
    [[nodiscard]] auto CreateVaapiFrame(AVFrame *src) const -> std::unique_ptr<VaapiFrame>;
    /// Push decodedFrame through the filter graph (built lazily) and append the outputs. Caller holds codecMutex and
    /// must have populated decodedFrame.
    auto FilterAndAppendDecodedFrame(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;
    /// EOS-flush a built chain into @p outFrames (a temporal deinterlacer holds its last frames) and retire it: the
    /// graph is in EOF state afterward. Caller holds codecMutex.
    auto FlushFilterChain(std::vector<std::unique_ptr<VaapiFrame>> &outFrames, bool compactRebuild) -> void;
    /// Append every frame the chain has ready; a hard error retires the graph. Caller holds codecMutex and
    /// vaDriverMutex.
    auto ReceiveFilteredFrames(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;
    /// Retire the chain's graph (in-flight tokens keep it alive) and cancel the debounced rebuild it would have
    /// served; @p compactRebuild asks the next Build() for the one-line log. Caller holds codecMutex and vaDriverMutex.
    auto RetireFilterGraph(bool compactRebuild) noexcept -> void;
    /// Consume a debounced RequestFilterRebuild(); true = rebuild now. Decode thread only.
    [[nodiscard]] auto TakeFilterRebuild() noexcept -> bool;

    // ========================================================================
    // === TRICK TRANSITIONS / PACING ===
    // ========================================================================
    /// Entry into or exit from a non-contiguous trick feed (fast forward, reverse): drop the queue, flush the codec,
    /// retire the graph, recreate the parser. Caller holds codecMutex and parserMutex.
    auto FlushForTrickBoundary() -> void;
    /// Reverse step: drain the codec, and EOF-flush the chain too when it holds frames (yadif), so the step's picture
    /// shows now and not with the next step. Any other chain stays: retiring it would rebuild a graph per step.
    /// Caller holds codecMutex.
    auto FlushReverseTrickStep(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;
    /// Per-step hold from the content covered: fast = |pts - prevPts| / multiplier, slow = |pts - prevPts| *
    /// slowdown. Without two PTS: trickHoldMs, or one output frame * slowdown in slow forward.
    [[nodiscard]] auto GetTrickHoldMs(int64_t pts, int64_t prevPts) const noexcept -> uint64_t;
    /// FF or reverse (non-contiguous feed): outputs get synthetic stamps and the ghost-field drop.
    [[nodiscard]] auto IsSeekingTrick() const noexcept -> bool;
    /// Present thread only. Resolve a deferred Play()-out-of-trick once its cancellation grace expires: flush the
    /// codec for FF and reverse, switch to normal play under codecMutex -> parserMutex, purge the reserve. True if it
    /// just left trick mode.
    [[nodiscard]] auto PerformTrickExit() -> bool;
    /// Exit to normal play without a flush: a chain built under trick pacing is the light one and gives way to the
    /// full one; one built in normal play stays. Caller holds codecMutex.
    auto RetireTrickGraph() -> void;
    /// Trick pacing: skip reverse-GOP duplicates and FF stragglers, wait out the deadline, hold through a pause, arm
    /// the next deadline; then submit.
    [[nodiscard]] auto SubmitTrickFrame(std::unique_ptr<VaapiFrame> frame) -> bool;

    // ========================================================================
    // === A/V SYNC CONTROLLER ===
    // ========================================================================
    /// Catch-up log throttle; flushes a pending "cycling settled" summary on the first logged entry after a
    /// suppressed run. True if this entry should be logged.
    [[nodiscard]] auto BeginCatchUpLogCycle() noexcept -> bool;
    /// Bulk-pop heads more than DECODER_SYNC_HARD_THRESHOLD_90K behind the clock; keeps >= 1 frame outside catch-up.
    auto DropStaleJitterFrames(cAudioProcessor *ap) -> void;
    /// Arm the catch-up regime with the frame at hand as its first drop; true = this cycle logs.
    [[nodiscard]] auto EnterCatchUp() noexcept -> bool;
    /// User latency knob (PCM or passthrough) + the display's time-to-scanout estimate (one frame without a recent
    /// flip). nullptr selects the PCM knob (safe before an audio processor is attached).
    [[nodiscard]] auto GetSyncLatency90k(const cAudioProcessor *ap) const noexcept -> int64_t;
    /// Periodic sync-stats log; suppressed during EMA warmup.
    auto LogSyncStats(int64_t rawDelta90k, int64_t latency90k, const cAudioProcessor *ap) -> void;
    auto ResetSmoothedDelta() noexcept -> void; ///< Invalidate the EMA; reset warmup, debounce and catch-up state.
    /// Audio-master A/V sync gate (four regimes; see decoder.cpp's file comment and AVSYNC.md).
    [[nodiscard]] auto SyncAndSubmitFrame(std::unique_ptr<VaapiFrame> frame) -> bool;
    /// Residual-accumulator EMA update; call exactly once per output frame.
    auto UpdateSmoothedDelta(int64_t rawDelta90k) noexcept -> void;
    /// Replay hard-ahead: block until the audio clock reaches the video PTS, for at most delta + 1 s and 5 s.
    auto WaitForAudioCatchUp(cAudioProcessor *ap, int64_t pts, int64_t latency, int64_t delta) -> void;

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    // Lock order: codecMutex -> parserMutex -> packetMutex; ClearQueue() takes only packetMutex.
    // handoffMutex is a near-leaf: no thread takes codecMutex/parserMutex/packetMutex or the display's bufferMutex
    // while holding it, and it is never held across display->SubmitFrame() or cCondWait::SleepMs(). Its one outgoing
    // edge is handoffMutex -> vaDriverMutex: destroying a VaapiFrame under it may drop the last FilterGraphToken,
    // whose deleter locks vaDriverMutex. Safe because vaDriverMutex leads back to no decoder lock (it precedes only
    // the display's leaf mutexes, see display.h). FlushPipeline() relies on this when it wakes the presenter while
    // holding codecMutex and parserMutex.
    //
    // codecMutex and parserMutex are separate so the PES feed (EnqueueData()) parses while the decode thread is busy
    // in VAAPI; a shared mutex serializes the two, which in UHD-upscale replay costs enough GPU submission time to
    // show as sustained negative drift. av_parser_parse2() reads only immutable codecCtx fields (codec_id); whoever
    // reopens or flushes codec state (OpenCodecWithInfo(), FlushPipeline(), the trick transitions) takes both, in
    // order; a parser-only flush or recreate (FlushParser(), the PES feed) takes parserMutex alone.
    mutable cMutex codecMutex;  ///< Guards codec context + filter graph (decode thread vs reopen/clear).
    mutable cMutex parserMutex; ///< Guards parser context (EnqueueData vs reopen/clear).
    mutable cMutex packetMutex; ///< Guards packetQueue; also the mutex of packetCondition.
    cCondVar packetCondition;   ///< Wakes the decode thread on enqueue, drain request, flush or shutdown.
    /// Guards handoffQueue (decode producer -> present consumer). Near-leaf: dropping the last frame token under it
    /// may take vaDriverMutex (see above).
    mutable cMutex handoffMutex;
    /// Wakes the presentation thread: a handed-off batch, a control change (WakePresenter()), or shutdown.
    cCondVar handoffCondition;
    /// Wakes the decode thread when the presenter drains the reserve below the cap (producer backpressure, so a
    /// present-thread sync sleep cannot overflow the handoff).
    cCondVar handoffNotFull;

    // ========================================================================
    // === REFERENCES ===
    // ========================================================================
    /// A/V sync master clock. Written by the main thread, read by the present thread.
    std::atomic<cAudioProcessor *> audioProcessor{nullptr};
    cVaapiDisplay *display;                 ///< Receives completed VaapiFrames via SubmitFrame().
    std::function<void()> loopTickCallback; ///< Per-iteration device hook; set before Initialize(), then read-only.
    /// Post-filter-build device hook (width, height, rate in mHz) for display-mode matching; set before Initialize(),
    /// then read-only.
    std::function<void(uint32_t, uint32_t, uint32_t)> streamFormatCallback;
    VaapiContext *vaapiContext; ///< Shared VAAPI hw_device_ctx and GpuCaps.

    // ========================================================================
    // === FFMPEG STATE ===
    // ========================================================================
    // --- Codec ---
    /// Active decoder context (HW or SW). Null before OpenCodecWithInfo().
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> codecCtx;
    AVCodecID currentCodecId{AV_CODEC_ID_NONE}; ///< Codec ID currently open; used for reuse check and parser recreate.
    /// Staging for avcodec_receive_frame(); unref'd each iteration.
    std::unique_ptr<AVFrame, FreeAVFrame> decodedFrame;
    bool fieldPictures{false}; ///< Last frame was a field picture, shown at 2x height (codecMutex).
    bool forceCodecReopen{};   ///< Set by RequestCodecReopen(); cleared by OpenCodecWithInfo().
    /// PTS of the last frame fed to the chain (codecMutex); plus one frame period, it labels a NOPTS frame. NOPTS
    /// after every codec flush.
    int64_t lastDecodedPts{AV_NOPTS_VALUE};
    bool streamHasPts{false};     ///< A frame of the open stream carried its own PTS (codecMutex); false = DTS only
    bool streamInterlaced{false}; ///< Positive sequence-level hint; forces deinterlace at graph build.

    // --- Container hints ---
    // Container hints from VideoStreamInfo; set + read under codecMutex. UNSPECIFIED / 0/1 on the PES path.
    AVColorPrimaries hintColorPrimaries{AVCOL_PRI_UNSPECIFIED};             ///< Container color primaries
    AVColorRange hintColorRange{AVCOL_RANGE_UNSPECIFIED};                   ///< Container range (tv/pc)
    AVColorSpace hintColorSpace{AVCOL_SPC_UNSPECIFIED};                     ///< Container matrix coefficients
    AVColorTransferCharacteristic hintColorTransfer{AVCOL_TRC_UNSPECIFIED}; ///< Container transfer function
    AVContentLightMetadata hintContentLight{};    ///< HDR10 MaxCLL/MaxFALL; valid if hintHasContentLight
    AVRational hintFrameRate{.num = 0, .den = 1}; ///< Container frame rate; GetStreamFrameRate()'s fallback
    bool hintHasContentLight{false};              ///< Whether hintContentLight carries a payload
    bool hintHasMasteringDisplay{false};          ///< Whether hintMasteringDisplay carries a payload
    AVMasteringDisplayMetadata
        hintMasteringDisplay{}; ///< HDR10 mastering display volume; valid if hintHasMasteringDisplay

    // --- Filter graph ---
    /// The built graph is the light trick chain (codecMutex); one built in normal play survives a slow-forward exit.
    bool filterBuiltInTrickMode{false};
    cVideoFilterChain filterChain; ///< VPP graph (bwdif/deinterlace -> scale_vaapi; opt-in denoise/sharpen).
    /// Staging for filterChain.ReceiveFrame(); unref'd each iteration.
    std::unique_ptr<AVFrame, FreeAVFrame> filteredFrame;

    // --- Parser (parserMutex) ---
    std::vector<uint8_t> auStaging;    ///< CreateAuPacket()'s AU with an inserted display extension (parserMutex).
    bool firstAuPending{false};        ///< No AU emitted since the codec open (parserMutex).
    bool mpeg2DisplaySizeTaken{false}; ///< MPEG-2: the context took a sequence_display_extension (parserMutex).
    /// Null on mediaplayer path (extradata present). Slices PES NAL bytes into whole AUs.
    std::unique_ptr<AVCodecParserContext, FreeAVCodecParserContext> parserCtx;
    bool parserHeadKept{false};        ///< Clear() kept a cut first picture; the next payload decides (parserMutex).
    std::vector<uint8_t> parserInput;  ///< EnqueueData()'s payload plus the parser's padding (parserMutex).
    size_t resyncDropsLeft{0};         ///< MPEG-1/2 pictures that may still be dropped before an I (parserMutex).
    bool trickAwaitSecondField{false}; ///< FF keyframe filter: keep the PAFF I-frame's 2nd field (parserMutex).

    // ========================================================================
    // === PACKET QUEUE ===
    // ========================================================================
    cTimeMs lastTrickDropWarn;          ///< Rate-limits the trick-enqueue drop log (packetMutex).
    std::queue<AVPacket *> packetQueue; ///< FIFO of parsed packets awaiting decode (packetMutex); owns them.
    /// Bumped by ClearQueue(): a packet claimed under an older value predates the flush. Atomic: checked under
    /// codecMutex.
    std::atomic<uint64_t> packetQueueGeneration{0};
    size_t trickDropsSinceWarn{0}; ///< Drops accumulated since the last emitted trick-drop log line.

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited{true};     ///< False only while Action() (decode) runs; checked by Shutdown().
    std::atomic<bool> presentExited{true}; ///< False only while PresentAction() runs; checked by Shutdown().
    std::atomic<bool> ready{false};        ///< Set by Initialize(), cleared by Shutdown(); gates OpenCodecWithInfo().
    std::atomic<bool> stopping{false};     ///< Shutdown signal. Set by Shutdown(); read by both threads and the feeds.

    // ========================================================================
    // === PLAYBACK STATE ===
    // ========================================================================
    // --- Mode ---
    std::atomic<bool> devicePaused{false}; ///< Presentation hold; see SetDevicePaused().
    std::atomic<bool> liveMode{false};     ///< Hard-ahead policy: replay blocks via WaitForAudioCatchUp, live sleeps.

    // --- Codec drain and still picture ---
    /// Set before codecDrainPending is claimed, cleared once the drained frames are handed off; IsCodecDrainPending()
    /// covers both.
    std::atomic<bool> codecDrainActive{false};
    /// RequestCodecDrain() pending; the decode thread claims (clears) it once packetQueue is empty, then drains.
    std::atomic<bool> codecDrainPending{false};
    std::atomic<bool> stillPictureMode{false}; ///< Minimal chain without a deinterlacer; cleared after the drain.

    // --- Timeline ---
    /// Flush generation, bumped by FlushPipeline(), PerformTrickExit() and a trick generation boundary (not a
    /// slow-forward entry). Tags frames (producedEpoch) and gates lastPts.
    std::atomic<uint64_t> clearEpoch{0};
    /// Newest PTS the stream delivered, recorded at ingress before any codec or parser gate, so it tracks the feed,
    /// not the decode. Input to NoteAudioPts().
    std::atomic<int64_t> lastEnqueuedPts{AV_NOPTS_VALUE};
    /// Last PTS the present thread published (PublishLastPts()), in 90 kHz ticks; read by GetLastPts().
    std::atomic<int64_t> lastPts{AV_NOPTS_VALUE};
    /// Present thread only. clearEpoch snapshot per present iteration; gates SubmitIfCurrent(), PublishLastPts() and
    /// the drain loop's stale-frame break. The decode thread needs none: it stamps producedEpoch from clearEpoch while
    /// holding codecMutex for the producing operation.
    uint64_t presentEpoch{0};
    /// Last interleave sample from NoteAudioPts() in 90 kHz ticks; positive = video ahead of audio in the stream.
    /// AV_NOPTS_VALUE until both feeds have delivered a timed unit. Diagnostic only.
    std::atomic<int64_t> streamAvSkew{AV_NOPTS_VALUE};

    // --- Stream start and starvation ---
    std::atomic<uint64_t> codecOpenTimeMs{0};     ///< cTimeMs::Now() at the last codec open; starvation tiers.
    std::atomic<bool> hasLoggedFirstFrame{false}; ///< One-time first-frame log guard; reset in OpenCodecWithInfo().
    std::atomic<size_t> keyPacketsSinceOpen{0};   ///< Subset with AV_PKT_FLAG_KEY; silent feed vs HW stall.
    std::atomic<size_t> packetsSinceOpen{0};      ///< avcodec_send_packet calls since last open; starvation counters.
    StreamStartTrace startTrace;                  ///< Stream-start milestones (decoded / presented / paced)
    std::atomic<bool> starvationWarned{false};    ///< One-time "no frame 3 s after open" warning; reset per open.
    /// One-time "still no frame 15 s after open" warning; reset per codec open.
    std::atomic<bool> starvationWarnedSustained{false};
    std::atomic<size_t> tracePacketsSent{0}; ///< Packets fed since ArmStartTrace(); the reorder delay at first frame

    // --- Filter rebuild requests ---
    // Debounced rebuild request (ScaleVideo / zoom), written by RequestFilterRebuild(), consumed
    // by TakeFilterRebuild() on the decode thread. Timestamps are published before the flag.
    /// One-line chain log requested for the next BuildFilterGraph() instead of the full dump. Set by
    /// RetireFilterGraph(true), consumed by the decode-thread build, canceled by a plain Clear().
    std::atomic<bool> filterCompactRebuildPending{false};
    std::atomic<uint64_t> filterRebuildFirstRequestMs{0}; ///< Burst start; bounds the total deferral.
    std::atomic<uint64_t> filterRebuildLastRequestMs{0};  ///< Most recent request; restarts the quiet window.
    std::atomic<bool> filterRebuildPending{false};        ///< Set last; TakeFilterRebuild() consumes.

    // ========================================================================
    // === TRICK MODE ===
    // ========================================================================
    /// cTimeMs::Now() deadline after which the deferred exit resolves.
    std::atomic<uint64_t> deferredTrickExitDueMs{0};
    /// Play() without TrickSpeed(0), resolved on the present thread once the cancellation grace expires
    /// (queue-independent, so FF cannot hang waiting for a keyframe that never arrives).
    std::atomic<bool> deferredTrickExitPending{false};
    std::atomic<bool> isTrickFastForward{false}; ///< FF: only keyframes (and a PAFF I-frame's 2nd field) are queued.
    std::atomic<bool> isTrickReverse{false};     ///< REW: GOPs arrive backward; skip frames with rising PTS in a GOP.
    std::atomic<uint64_t> nextTrickFrameDue{0};  ///< cTimeMs::Now() deadline for the next paced step.
    std::atomic<int64_t> prevTrickPts{AV_NOPTS_VALUE}; ///< PTS of the previous paced trick frame (hold distance).
    /// Fallback hold for a step without two PTS: fast trick's base hold, slow reverse's nominal stride at 1/speed, 0
    /// in slow forward (one output frame instead). Zero-init matches the normal-play state both trick exits publish,
    /// so a SetTrickSpeed(0) no-op is not mistaken for a change.
    std::atomic<uint64_t> trickHoldMs{0};
    std::atomic<uint64_t> trickMultiplier{0}; ///< Fast-mode PTS-derived hold divisor (2/4/8x). 0 = slow mode.
    std::atomic<int> trickSpeed{0};           ///< 0 = normal; >0 = trick mode (speed value mirrors VDR TrickSpeed).

    // ========================================================================
    // === A/V SYNC ===
    // ========================================================================
    // --- Controller ---
    bool catchingUp{};         ///< Bulk-dropping a catastrophic backlog (seek / startup stall).
    int catchUpDrops{};        ///< Frames silently dropped in the current catch-up pass.
    uint64_t catchUpStartMs{}; ///< cTimeMs::Now() at catch-up entry; reported at exit.
    /// Integer EMA remainder: carries sub-sample rounding so the filter converges exactly to the mean instead of
    /// stalling when |diff| < DECODER_SYNC_EMA_SAMPLES ticks.
    int64_t emaResidual90k{};
    /// Bypass A/V sync for N frames (Clear(), trick exit, NotifyAudioChange()). Starts at 1, or the due-gate would
    /// hold the very first frame, on a black screen, until the audio clock anchors.
    std::atomic<int> freerunFrames{1};
    int hardAheadDebounce{};  ///< Consecutive rawDelta > HARD_THRESHOLD; 2-sample debounce before action.
    int hardBehindDebounce{}; ///< Consecutive rawDelta < -HARD_THRESHOLD; 2-sample debounce before action.
    /// Deferred flush for the present thread (one exchange(0) per iteration): 0 = none, 1 = Clear() (drop the seek
    /// hint), 2 = FlushForSeek() (keep it). The policy travels in the request, so a flush never pairs with another
    /// issuer's policy; last writer wins, which is right (Clear() after FlushForSeek() is a content boundary, two seeks
    /// coalesce).
    std::atomic<int> jitterFlushRequest{0};
    uint64_t lastCatchUpExitMs{}; ///< cTimeMs::Now() at catch-up exit; diagnostic for cascade detection.
    /// Presentation thread only. Frames still to drop in the current soft-/hard-behind burst, one per
    /// SyncAndSubmitFrame() call.
    int pendingDrops{};
    /// Cross-thread snapshot of the decoded reserve (jitterBuf + handoffQueue). Written by the present thread each
    /// iteration and drained frame, and added to by the decode thread per batch; read by the decode-thread
    /// backpressure and the device.
    std::atomic<size_t> publishedDecodedReserveSize{0};
    /// Presentation thread only. One-shot fast-start hint: the converged smoothedDelta carried across a FlushForSeek(),
    /// used as catch-up exit target and EMA seed, so playback resumes at the steady-state offset without the warmup.
    /// Consumed once the EMA is seeded, so later resets warm up from real samples.
    int64_t seekHintDelta90k{AV_NOPTS_VALUE};
    /// Presentation thread only. A sync-correction sleep ran; the drain loop's miss check consumes it, so that gap
    /// does not count in drainMissCount.
    bool sleptInLastSubmit{};
    int64_t smoothedDelta90k{};     ///< EMA-smoothed A/V delta in 90 kHz ticks. Presentation thread only.
    bool smoothedDeltaValid{false}; ///< True after warmup completes. Gates soft-corridor and catch-up (sustained).
    /// Presentation thread only. smoothedDelta at each hard-/soft-ahead sleep, before the post-sleep `-= extraMs`
    /// feedback makes it transient: the seek-hint source, so a seek inside the recovery window still gets the
    /// long-term offset. AV_NOPTS_VALUE until the first sleep; cleared by ResetSmoothedDelta().
    int64_t stableDelta90k{AV_NOPTS_VALUE};
    /// cTimeMs::Now() of the stableDelta90k capture (0 = none). Past DECODER_SYNC_HINT_AGE_MAX_MS the hint uses
    /// smoothedDelta instead, so one old correction cannot dominate seeks after the pipeline settled elsewhere.
    uint64_t stableDeltaCapturedMs{};
    cTimeMs syncCooldown;         ///< Rate-limits soft corrections to once per DECODER_SYNC_COOLDOWN_MS.
    int warmupSampleCount{};      ///< Samples accumulated during EMA warmup (post-reset). Presentation thread only.
    int64_t warmupSampleSum90k{}; ///< Warmup accumulator in 90 kHz ticks. Presentation thread only.

    // --- Sync log ---
    /// Drain gaps > 2x frameDur since the last sync log (upstream starvation); controller-driven pacing (trick, sync
    /// sleep, still-frame hold) is excluded.
    int drainMissCount{};
    /// Presentation thread only. smoothedDelta90k at the last sync line; a new line fires once the EMA drifts
    /// DECODER_SYNC_LOG_AVG_STEP_90K from it.
    int64_t lastLoggedAvg90k{};
    cTimeMs nextSyncLog;              ///< Presentation thread only. Deadline for the periodic sync-stats evaluation.
    int rawDeltaCountSinceLog{};      ///< Sample count for rawDeltaSumSinceLog90k.
    int64_t rawDeltaSumSinceLog90k{}; ///< Accumulator for interval-mean rawDelta in the sync log.
    int staleJitterDropsSinceLog{};   ///< Stale-jitter frames dropped while the gate suppressed the log.
    /// Rate-limits the "stale-jitter bulk" drop log (present thread); a rapid-seek burst fires it per seek
    /// and would otherwise flood/block the drain on syslog.
    cTimeMs staleJitterLogGate;
    int syncDropSinceLog{}; ///< Frames dropped (video behind) since last sync log. Presentation thread only.
    /// Presentation thread only. Max-silence deadline: forces a sync line even when nothing changed, so a quiet log
    /// still proves the loop is alive.
    cTimeMs syncLogHeartbeat;
    std::atomic<bool> syncLogPending{false}; ///< Force sync log on next frame regardless of timer.
    int syncSkipSinceLog{}; ///< Frames delayed (video ahead) since last sync log. Presentation thread only.

    // --- Catch-up log throttling ---
    // Sustained catch-up cycling (VVC software decode, a marginal HW decoder dropping ~5%) logs an entry+exit pair per
    // cycle. Two entries within DECODER_SYNC_CATCHUP_LOG_INTERVAL_MS form a run: its first entry logs, the rest are
    // aggregated into a "sustained" summary every DECODER_SYNC_CATCHUP_SUMMARY_INTERVAL_MS and a final "settled"
    // summary once the gap exceeds the window. Logging only; the controller is unaffected.
    bool catchUpLogThisCycle{false}; ///< Set at entry, read at exit, so a suppressed entry's exit stays silent too.
    /// cTimeMs::Now() of the latest catch-up entry, logged or suppressed; its gap against
    /// DECODER_SYNC_CATCHUP_LOG_INTERVAL_MS detects a run.
    uint64_t lastCatchUpEntryMs{};
    uint64_t nextCatchUpSummaryMs{};    ///< cTimeMs::Now() at which the next periodic-during-run summary should fire.
    int suppressedCatchUpCycles{};      ///< Cycles aggregated since the run started (or the last periodic summary).
    int suppressedCatchUpDrops{};       ///< Cumulative dropped-frame count of those cycles.
    uint64_t suppressedCatchUpWallMs{}; ///< Cumulative wall time spent inside those cycles.

    // ========================================================================
    // === JITTER BUFFER ===
    // ========================================================================
    /// Decode->present handoff, FIFO. Producer: decode thread (push under handoffMutex); consumer: present thread
    /// (splice under handoffMutex). Bounded by DECODER_RESERVE_CAPACITY with producer backpressure via handoffNotFull.
    std::deque<std::unique_ptr<VaapiFrame>> handoffQueue;
    /// Decoded frames pending display. Presentation thread only (spliced from handoffQueue each present
    /// iteration); see AVSYNC.md.
    std::deque<std::unique_ptr<VaapiFrame>> jitterBuf;
    /// Field/frame duration in ms (20 = 50 fps field rate, 40 = 25 fps). Written by the decode thread per graph
    /// build, read by both threads; relaxed, as a value one rebuild stale only perturbs one frame's pacing.
    std::atomic<int> outputFrameDurationMs{20};

    /// Presentation (drain + A/V-sync) thread; started and stopped with the decode thread. Declared last so it is
    /// destroyed first: PresentAction() uses handoffMutex, the queues and the controller state above. The dtor's
    /// Shutdown() join is the primary guarantee; this order is defense in depth.
    cPresenter presenter{this};
};

#endif // VDR_VAAPIVIDEO_DECODER_H
