// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file decoder.h
 * @brief Threaded VAAPI decoder with VPP filter graph and audio-mastered A/V sync.
 */

#ifndef VDR_VAAPIVIDEO_DECODER_H
#define VDR_VAAPIVIDEO_DECODER_H

#include "common.h"
#include "filter.h"
#include "stream.h"

// C++ Standard Library
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <queue>
#include <span>
#include <vector>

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

/// Cap on the decode-ahead reserve (handoffQueue + jitterBuffer, ~1.3 s at 50 fps): the decode thread holds back before
/// passing it, and the present thread takes no frame past it. Bounds GPU memory (64 4K NV12 surfaces ~= 0.8 GB GTT) yet
/// dwarfs the VPP variance (< 40 ms) and the 8-slot display prerender. In the header for device.cpp's static_assert.
inline constexpr size_t DECODER_RESERVE_CAPACITY = 64;
inline constexpr size_t DECODER_TRICK_QUEUE_CAPACITY = 1; ///< Poll() throttles the producer; overflow drops incoming

// ============================================================================
// === TYPES ===
// ============================================================================

/// Decoded output frame: a VAAPI surface with the VPP graph that rendered it. The display thread releases it once the
/// DRM pageflip retired the surface.
struct VaapiFrame {
    VaapiFrame() = default;           ///< Empty; the decoder fills it
    ~VaapiFrame() noexcept = default; ///< Drops the surface, then the graph
    ///@{
    VaapiFrame(const VaapiFrame &) = delete; ///< Owns a surface reference, travels by unique_ptr: no copies, no moves
    VaapiFrame(VaapiFrame &&) noexcept = delete;
    auto operator=(const VaapiFrame &) -> VaapiFrame & = delete;
    auto operator=(VaapiFrame &&) noexcept -> VaapiFrame & = delete;
    ///@}

    // ========================================================================
    // === QUERIES ===
    // ========================================================================
    /// Another reference to the surface and its graph, without the timing; null when out of memory.
    [[nodiscard]] auto Ref() const -> std::unique_ptr<VaapiFrame>;

    // ========================================================================
    // === STATE ===
    // ========================================================================
    /// Keeps the producing VPP graph alive while this surface is in flight (see FilterGraphToken); null for unfiltered
    /// frames. Declared first, so it is released after avFrame, as the VA driver requires.
    FilterGraphToken graphToken;
    std::unique_ptr<AVFrame, FreeAVFrame> avFrame; ///< VAAPI surface reference; keep alive until DRM retires it
    /// HDR state of the samples, which the commit that shows them signals. With the picture, as the queues still hold
    /// ones of the old kind when a stream changes it.
    HdrStreamInfo hdrInfo{};
    /// clearGen at production (decode thread). The present thread drops frames older than the current clearGen,
    /// whatever the timing of a racing flush.
    uint64_t producedGen{0};
    int64_t pts{AV_NOPTS_VALUE}; ///< Presentation timestamp in 90 kHz units
    bool stillPicture{false};    ///< Produced in still mode: shown unsynced even after the drain ends the mode
    bool synthetic{false}; ///< Painted by the device (black, notice, splash), not decoded: keeps the start trace armed
};

// ============================================================================
// === DECODER ===
// ============================================================================

/// Threaded VAAPI decoder: pipeline and sync regimes in decoder.cpp's file comment, lock order in SYNCHRONIZATION
/// below. The public API runs on VDR's player and device threads; decode (Action()) and presentation (cPresenter) run
/// on their own cThreads.
class cVaapiDecoder : public cThread {
  public:
    /// Both pointers are borrowed and must outlive the decoder; Initialize() starts the threads.
    cVaapiDecoder(cVaapiDisplay *displayArg, VaapiContext *vaapiContextArg);
    ~cVaapiDecoder() noexcept override; ///< Calls Shutdown()
    ///@{
    cVaapiDecoder(const cVaapiDecoder &) = delete; ///< Its two threads point back at it: no copies, no moves
    cVaapiDecoder(cVaapiDecoder &&) noexcept = delete;
    auto operator=(const cVaapiDecoder &) -> cVaapiDecoder & = delete;
    auto operator=(cVaapiDecoder &&) noexcept -> cVaapiDecoder & = delete;
    ///@}

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    [[nodiscard]] auto Initialize() -> bool;                   ///< Allocate the staging frames and start both threads
    [[nodiscard]] auto IsInitialized() const noexcept -> bool; ///< True after Initialize() succeeds
    auto SetAudioProcessor(cAudioProcessor *audio) -> void;    ///< Attach the A/V sync master clock
    /// Hook the decode thread calls after a filter-graph build on the packet path, for the device's display-mode
    /// policy: the rate of live TV and recordings is unknown until FFmpeg has parsed the VUI. Passes the width, the
    /// shown height (2x a field's) and the rate in mHz before an fps filter (field rate when deinterlacing). Set before
    /// Initialize().
    auto SetFormatCallback(std::function<void(uint32_t width, uint32_t height, uint32_t rateMilliHz)> callback) -> void;
    /// Hook called on every decode-loop iteration, the ~100 ms idle ticks included, so the device gets a tick even
    /// while a scrambled channel delivers no PES. Set before Initialize().
    auto SetLoopTickCallback(std::function<void()> callback) -> void;
    auto Shutdown() -> void; ///< Stop both threads and release all resources; idempotent

    // ========================================================================
    // === CODEC ===
    // ========================================================================
    /// Open a decoder, HW or SW via SelectVideoBackendCap() + GpuCaps. The open context is reused if codec ID, HW/SW
    /// choice and extradata match, otherwise torn down.
    [[nodiscard]] auto OpenCodecWithInfo(const VideoStreamInfo &info) -> bool;
    auto RequestCodecReopen() -> void; ///< Make the next OpenCodecWithInfo() tear the codec down even for the same ID

    // ========================================================================
    // === PACKET FEED ===
    // ========================================================================
    auto EnqueueData(const uint8_t *data, size_t size, int64_t pts) -> void; ///< PES path: queue the parsed AUs
    auto EnqueuePacket(const AVPacket *packet) -> void; ///< Mediaplayer path: queue a clone of a demuxed AU
    /// Snapshot of the decode-ahead reserve (jitterBuffer + handoffQueue), for the device's backpressure and EOS depth.
    [[nodiscard]] auto GetDecodedReserveSize() const noexcept -> size_t {
        return publishedReserveSize.load(std::memory_order_relaxed);
    }
    [[nodiscard]] auto GetQueueSize() const -> size_t; ///< Packets waiting in the decode queue
    [[nodiscard]] auto IsQueueEmpty() const -> bool;   ///< VDR Flush(): true once the decode thread took every packet
    [[nodiscard]] auto IsQueueFull() const -> bool;    ///< True at DECODER_QUEUE_CAPACITY

    // ========================================================================
    // === FLUSH AND DRAIN ===
    // ========================================================================
    auto Clear() -> void;        ///< Flush queued packets, codec buffers, and filter graph; resets A/V sync state
    auto ClearQueue() -> void;   ///< Discard all queued packets; codec and filter state stay
    auto FlushForSeek() -> void; ///< Clear() for a seek inside a stream: the A/V offset survives as a seek hint
    auto FlushParser() -> void;  ///< Force out the parser's held-back AU; a still picture (one I-frame) needs it
    /// True from the request until the drained reorder tail is in the reserve, so an EOS poll never reads depth 0 while
    /// that tail is still filtered. Pending is read first: the drain sets active before it clears pending.
    [[nodiscard]] auto IsCodecDrainPending() const noexcept -> bool {
        return codecDrainPending.load(std::memory_order_acquire) || codecDrainActive.load(std::memory_order_acquire);
    }
    /// FlushParser() + parser recreate: a flushed AVCodecParser keeps a stale frame_start_found that would cut the next
    /// AU at its first NAL. Called once the first keyframe's PES of a live codec open is complete, so it decodes
    /// without waiting for the next PES, and before an EOS drain.
    auto ReleaseAccessUnit() -> void;
    auto RequestCodecDrain() -> void; ///< Have the decode thread drain codec and filter chain (still picture, EOS)

    // ========================================================================
    // === PLAYBACK CONTROL ===
    // ========================================================================
    auto NotifyAudioChange() -> void; ///< Arm freerun for an audio codec/track switch, while the audio clock is NOPTS
    auto RequestFilterRebuild() -> void; ///< Schedule a debounced filter-graph rebuild, as after a ScaleVideo() resize
    /// Presentation hold of jitterBuffer: Freeze() sets it, Play() and TrickSpeed() clear it (VDR's paused flag stays
    /// set through slow motion). Without it a clock-less pause would freerun at vsync rate and resume far ahead of
    /// audio, a drain-stall loop that never recovers.
    auto SetDevicePaused(bool paused) noexcept -> void;
    auto SetLiveMode(bool enable) -> void; ///< Hard-ahead policy: true = live TV (sleep), false = replay (block)
    auto SetStillPictureMode(bool enable) -> void; ///< Minimal chain without a deinterlacer; the codec drain ends it

    // ========================================================================
    // === TRICK PLAY ===
    // ========================================================================
    /// True while packets go through the depth-1 trick queue, including RequestTrickExit()'s cancellation grace after
    /// Play(); feed gates hold normal-play packets meanwhile.
    [[nodiscard]] auto IsInTrickMode() const noexcept -> bool {
        return trickSpeed.load(std::memory_order_acquire) != 0;
    }
    [[nodiscard]] auto IsTrickFrameDue() const noexcept -> bool; ///< Trick deadline passed; always in normal play
    auto RequestTrickExit() -> void; ///< Deferred Play()-without-TrickSpeed(0); cleared if SetTrickSpeed() follows
    /// Set the trick pacing: speed 0 returns to normal play; fast = FF/REW, stepping on keyframes.
    auto SetTrickSpeed(int speed, bool forward = true, bool fast = false) -> void;
    /// Claim the next paced trick step from the feed thread, for an audio-only replay that never reaches
    /// SubmitTrickFrame(). Never blocks: false = hold running; true = due, next deadline armed from the content
    /// distance (GetTrickHoldMs()). @p prevPts is the caller's own previous step (AV_NOPTS_VALUE on entry).
    [[nodiscard]] auto TakeTrickStep(int64_t pts, int64_t prevPts) -> bool;

    // ========================================================================
    // === STREAM INFO ===
    // ========================================================================
    /// PTS of the last frame the present thread submitted or sync-dropped, in 90 kHz ticks; AV_NOPTS_VALUE after a
    /// flush or a trick generation change. Feeds the device STC.
    [[nodiscard]] auto GetLastPts() const noexcept -> int64_t;
    [[nodiscard]] auto GetStreamAspect() const -> double; ///< Stream DAR (width x SAR / height), or 0.0 when closed
    [[nodiscard]] auto GetStreamHeight() const -> int;    ///< Shown height (2x a field's), or 0 when closed
    [[nodiscard]] auto GetStreamWidth() const -> int;     ///< Coded stream width, or 0 when closed

    // ========================================================================
    // === STREAM-START TRACE ===
    // ========================================================================
    auto ArmStartTrace(uint64_t epochMs) noexcept -> void; ///< Arm the first decoded, presented and paced milestones
    auto DisarmStartTrace() noexcept -> void;              ///< Drop pending stream-start milestones
    /// Sample the multiplex's A/V interleave: how far the video feed runs ahead of @p audioPts, the PTS of an audio AU
    /// arriving now on either feed path. For the A/V-locked trace and the sync log.
    auto NoteAudioPts(int64_t audioPts) noexcept -> void;

  protected:
    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action() -> void override; ///< Decode thread: dequeue, decode, filter, hand off to the presenter

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// Thread of the drain and A/V-sync controller, so a slow 4K VPP step on the decode thread never stalls
    /// presentation. A second cThread, as each instance runs one Action().
    class cPresenter : public cThread {
      public:
        /// @p ownerArg must outlive the thread: cVaapiDecoder::Shutdown() joins it before tearing down members.
        explicit cPresenter(cVaapiDecoder *ownerArg) noexcept : cThread("vaapivideo/present"), owner(ownerArg) {}
        ~cPresenter() noexcept override = default; ///< Already joined by cVaapiDecoder::Shutdown()
        ///@{
        cPresenter(const cPresenter &) = delete; ///< A thread bound to its owner: no copies, no moves
        cPresenter(cPresenter &&) noexcept = delete;
        auto operator=(const cPresenter &) -> cPresenter & = delete;
        auto operator=(cPresenter &&) noexcept -> cPresenter & = delete;
        ///@}

        auto Stop(int waitSeconds) -> void { Cancel(waitSeconds); } ///< Public join: cThread::Cancel() is protected

      protected:
        auto Action() -> void override { owner->PresentAction(); } ///< The loop is cVaapiDecoder::PresentAction()

      private:
        cVaapiDecoder *owner; ///< Set before Start(); valid for the thread's life
    };

    /// Depth policy of PushPacketToQueue().
    enum class QueueDepth : uint8_t {
        Bounded,  ///< On overflow trick mode drops the incoming packet, normal mode the oldest
        Unbounded ///< A flushed last AU, a kept PAFF I-frame's second field: rare, and dropping one loses a picture
    };

    // ========================================================================
    // === CODEC ===
    // ========================================================================
    /// Take color, HDR and frame rate of @p info over, into @p ctx as well. Caller holds codecMutex.
    auto SetStreamHints(AVCodecContext *ctx, const VideoStreamInfo &info) -> void;

    // ========================================================================
    // === FLUSH AND DRAIN ===
    // ========================================================================
    /// NULL-packet EOS drain, then avcodec_flush_buffers() to re-arm the codec. Caller holds codecMutex.
    auto DrainCodecAtEos(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;
    auto FlushCodec() -> void; ///< Flush codecCtx, restart the NOPTS label chain (codecMutex and vaDriverMutex held)
    auto FlushPipeline(bool forSeek) -> void; ///< Shared body of Clear() (@p forSeek false) and FlushForSeek() (true)

    // ========================================================================
    // === TRICK PLAY ===
    // ========================================================================
    /// Enter or leave a non-contiguous trick feed (fast forward, reverse): drop the queue, flush the codec, retire the
    /// graph, recreate the parser. Caller holds codecMutex and parserMutex.
    auto FlushForTrickBoundary() -> void;
    /// Reverse step: drain the codec, and EOF-flush the chain too when it holds frames (yadif), so the step's picture
    /// shows now and not with the next step. Any other chain stays, which saves a graph build per step. Caller holds
    /// codecMutex.
    auto FlushReverseTrickStep(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;
    /// Hold from the content a step covers: fast = |pts - prevPts| / multiplier, slow = |pts - prevPts| * slowdown.
    /// Without two PTS: trickHoldMs, in slow forward one output frame * slowdown.
    [[nodiscard]] auto GetTrickHoldMs(int64_t pts, int64_t prevPts) const noexcept -> uint64_t;
    /// FF or reverse (non-contiguous feed): outputs get synthetic stamps and the ghost-field drop.
    [[nodiscard]] auto IsSeekingTrick() const noexcept -> bool;
    /// Present thread only. Resolve a deferred Play() out of trick play once its cancellation grace expires; true if it
    /// just left trick mode. Takes codecMutex -> parserMutex.
    [[nodiscard]] auto PerformTrickExit() -> bool;
    /// Exit to normal play without a flush: retire the light chain of a graph built in trick play; one built in normal
    /// play stays. Caller holds codecMutex.
    auto RetireTrickGraph() -> void;
    /// Trick pacing: skip reverse-GOP duplicates and FF stragglers, wait out the hold, submit.
    [[nodiscard]] auto SubmitTrickFrame(std::unique_ptr<VaapiFrame> frame) -> bool;

    // ========================================================================
    // === STREAM INFO ===
    // ========================================================================
    /// Codec-reported rate, else the container's; 0/1 when neither knows. Caller holds codecMutex.
    [[nodiscard]] auto GetStreamFrameRate() const noexcept -> AVRational;

    // ========================================================================
    // === PARSER ===
    // ========================================================================
    /// False = drop: an MPEG-1/2 picture before the first I after a Clear(). Caller holds parserMutex.
    [[nodiscard]] auto AdmitAccessUnit(std::span<const uint8_t> accessUnit) -> bool;
    /// False = drop: fast forward keeps keyframes (and a PAFF I-frame's 2nd field). Caller holds parserMutex.
    [[nodiscard]] auto AdmitInFastForward() -> bool;
    [[nodiscard]] auto CreateAccessUnitPacket(std::span<const uint8_t> accessUnit)
        -> std::unique_ptr<AVPacket, FreeAVPacket>; ///< Explicit MPEG-2 display size; null = OOM (parserMutex held)
    /// The one path from av_parser_parse2() to packetQueue: gates, packet, queue. Caller holds parserMutex.
    auto EnqueueAccessUnit(std::span<const uint8_t> accessUnit, QueueDepth depth) -> void;
    auto FlushParserLocked() -> void; ///< Flush av_parser_parse2() with NULL input. Caller holds parserMutex.
    auto RecreateParser() -> void;    ///< Fresh parser, drops a kept head. Caller holds parserMutex.

    // ========================================================================
    // === PACKET QUEUE ===
    // ========================================================================
    /// True = queued, false = dropped.
    [[nodiscard]] auto PushPacketToQueue(std::unique_ptr<AVPacket, FreeAVPacket> packet, QueueDepth depth) -> bool;

    // ========================================================================
    // === DECODE ===
    // ========================================================================
    /// Decode @p packet and append its frames; an error flushes the codec. Caller holds codecMutex; codecCtx is set.
    auto DecodePacket(const AVPacket *packet, std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;
    /// Label a NOPTS decoded frame from lastDecodedPts before it enters the chain. Caller holds codecMutex.
    auto FillMissingFramePts(AVFrame *frame) noexcept -> void;
    auto LogFirstFrame() const -> void; ///< Format, profile and color of decodedFrame, once per codec open
    /// Starvation diagnostic: counts packets and keyframes until the first frame; one load after that.
    auto NoteStarvationTick(const AVPacket *packet) noexcept -> void;
    /// Field geometry and colorimetry for decodedFrame; returns the shown height. Caller holds codecMutex.
    [[nodiscard]] auto PrepareDecodedFrame() noexcept -> int;
    /// Take every finished frame from the codec through the chain, corrupt ones excepted. Caller holds codecMutex.
    auto ReceiveDecodedFrames(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;

    // ========================================================================
    // === COLOR AND HDR ===
    // ========================================================================
    /// Fill UNSPECIFIED frame color from the container hints, so VP9/DV streams classify as HDR. Caller holds
    /// codecMutex.
    auto ApplyColorHints(AVFrame *frame) const noexcept -> void;
    /// ExtractHdrInfo() plus the container's mastering/content-light data where the frame lacks it. Caller holds
    /// codecMutex.
    [[nodiscard]] auto ResolveHdrInfo(const AVFrame *frame) const noexcept -> HdrStreamInfo;
    /// True when stream, GPU (vppP010), display and the HdrMode setting all permit HDR passthrough.
    [[nodiscard]] auto WantsHdrPassthrough(const HdrStreamInfo &info) const noexcept -> bool;

    // ========================================================================
    // === FILTER GRAPH ===
    // ========================================================================
    /// Fill BuildParams and run filterChain.Build(). @p compactLog = chain line only, for rebuilds of an unchanged
    /// chain (resize, seek, trick, recovery).
    [[nodiscard]] auto BuildFilterGraph(AVFrame *firstFrame, bool compactLog = false) -> bool;
    auto CancelFilterRebuild() noexcept -> void; ///< Cancel a debounced rebuild that a filter reset subsumed
    [[nodiscard]] auto CreateVaapiFrame(std::unique_ptr<AVFrame, FreeAVFrame> surface) const
        -> std::unique_ptr<VaapiFrame>; ///< Wrap @p surface with its graph; null = no VAAPI frame (codecMutex held)
    /// Push decodedFrame through the filter graph (built lazily) and append the outputs; a new graph reports its format
    /// to the device. Caller holds codecMutex.
    auto FilterDecodedFrame(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;
    /// EOS-flush a built chain into @p outFrames (a temporal deinterlacer holds its last frames) and retire it, as the
    /// graph is then at EOF. Caller holds codecMutex.
    auto FlushFilterChain(std::vector<std::unique_ptr<VaapiFrame>> &outFrames, bool compactRebuild) -> void;
    /// Append every frame the chain has ready; a hard error retires the graph. Caller holds codecMutex.
    auto ReceiveFilteredFrames(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void;
    /// Retire the chain's graph (in-flight tokens keep it alive) and cancel the debounced rebuild it subsumes;
    /// @p compactRebuild asks the next Build() for the one-line log. Caller holds codecMutex.
    auto RetireFilterGraph(bool compactRebuild) noexcept -> void;
    /// Consume a debounced RequestFilterRebuild(); true = rebuild now. Decode thread only.
    [[nodiscard]] auto TakeFilterRebuild() noexcept -> bool;

    // ========================================================================
    // === A/V SYNC ===
    // ========================================================================
    /// Catch-up log throttle: true if this entry is logged. The first one logged after a suppressed run flushes that
    /// run's "cycling settled" summary.
    [[nodiscard]] auto BeginCatchUpLogCycle() noexcept -> bool;
    /// Drop heads more than DECODER_SYNC_HARD_THRESHOLD_90K behind the clock; one frame stays, except in a catch-up
    /// that is not futile yet.
    auto DropStaleJitterFrames(cAudioProcessor *audio) -> void;
    [[nodiscard]] auto EnterCatchUp() noexcept -> bool; ///< Start with the frame at hand as first drop; true = logs
    /// User latency knob (PCM or passthrough, PCM for nullptr) + the display's time to scanout, one frame without a
    /// recent flip.
    [[nodiscard]] auto GetSyncLatency90k(const cAudioProcessor *audio) const noexcept -> int64_t;
    /// Catch-up has shown no picture for DECODER_CATCH_UP_FREEZE_MS: the decoder is slower than the clock and would
    /// keep the screen frozen, so a late picture is shown if there is no newer one.
    [[nodiscard]] auto IsCatchUpFutile() const noexcept -> bool;
    /// True once no sync line went out for the heartbeat interval, so a quiet log still proves the loop is alive.
    [[nodiscard]] auto IsSyncLogHeartbeatDue() const -> bool;
    /// Periodic sync-stats log; suppressed during EMA warmup.
    auto LogSyncStats(int64_t rawDelta90k, int64_t latency90k, const cAudioProcessor *audio) -> void;
    auto ResetSmoothedDelta() noexcept -> void; ///< Invalidate the EMA; reset warmup, debounce and catch-up state
    /// Audio-master A/V sync gate; its regimes are in decoder.cpp's file comment and AVSYNC.md.
    [[nodiscard]] auto SyncAndSubmitFrame(std::unique_ptr<VaapiFrame> frame) -> bool;
    auto UpdateSmoothedDelta(int64_t rawDelta90k) noexcept -> void; ///< Residual-accumulator EMA; once per output frame
    /// Replay hard-ahead: block until the audio clock reaches the video PTS, for at most delta + 1 s and 5 s.
    auto WaitForAudioCatchUp(cAudioProcessor *audio, int64_t pts, int64_t latency90k, int64_t delta90k) -> void;

    // ========================================================================
    // === PRESENTATION THREAD ===
    // ========================================================================
    /// Present thread only. Release threshold for headPts - clock - latency: half a refresh period, or half a frame
    /// before the mode is known. Shared by the drain loop and its sleep, so the two cannot disagree.
    [[nodiscard]] auto GetWakeThreshold90k() const noexcept -> int64_t;
    /// Present thread only. True once clearGen moved past presentGen: the frame or PTS in hand is superseded.
    [[nodiscard]] auto IsPresentGenStale() const noexcept -> bool;
    /// Consume a pending flush: reset the EMA, jitterBuffer, pendingDrops and @p lastDrainMs. @p preserveSeekHint comes
    /// from the request itself (see jitterFlushRequest).
    auto PerformJitterFlush(uint64_t &lastDrainMs, bool preserveSeekHint) noexcept -> void;
    auto PresentAction() -> void; ///< Present thread: splice handoffQueue into jitterBuffer, submit what is due
    auto PublishLastPts(int64_t pts) noexcept -> void; ///< Store @p pts unless a flush raced it. Present thread only.
    /// Submit unless a flush raced this iteration; a stale frame is dropped and returns true, as it is no submit
    /// failure.
    [[nodiscard]] auto SubmitIfCurrent(std::unique_ptr<VaapiFrame> frame) -> bool;
    /// Stream-start trace: the first frame handed to the display and the first clock-paced frame.
    auto TracePresent(int64_t pts, const cAudioProcessor *audio, const char *path, bool paced,
                      int64_t rawDelta90k) noexcept -> void;
    /// Broadcast handoffCondition, so the present thread acts on a control change at once and not after its bounded
    /// wait.
    auto WakePresenter() noexcept -> void;

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    // Lock order: codecMutex -> parserMutex -> packetMutex. handoffMutex is a near-leaf: no thread takes one of these
    // or the display's bufferMutex while holding it, nor holds it across display->SubmitFrame() or
    // cCondWait::SleepMs(). Its one outgoing edge is handoffMutex -> vaDriverMutex: destroying a VaapiFrame may drop
    // the last FilterGraphToken, whose deleter locks vaDriverMutex, and that leads back to no decoder lock (see
    // display.h). FlushPipeline() relies on this when it wakes the presenter while holding codecMutex and parserMutex.
    //
    // codecMutex and parserMutex are separate so the PES feed (EnqueueData()) parses while the decode thread is busy in
    // the VA driver; a shared mutex costs UHD-upscale replay enough GPU submission time to show as sustained negative
    // drift. av_parser_parse2() reads only codecCtx fields that are fixed at open (codec_id). Whoever reopens or
    // flushes codec state takes both, in order; a parser-only flush or recreate takes parserMutex alone.
    mutable cMutex codecMutex;   ///< Guards codec context + filter graph (decode thread vs reopen/clear)
    mutable cMutex parserMutex;  ///< Guards parser context (EnqueueData() vs reopen/clear)
    mutable cMutex packetMutex;  ///< Guards packetQueue; also the mutex of packetCondition
    cCondVar packetCondition;    ///< Wakes the decode thread on enqueue, drain request, flush or shutdown
    mutable cMutex handoffMutex; ///< Guards handoffQueue (decode producer, present consumer); near-leaf
    cCondVar handoffCondition;   ///< Wakes the presenter: a handed-off batch, WakePresenter() or shutdown
    /// Wakes the decode thread when the presenter drains the reserve below the cap, so a sync sleep cannot overflow the
    /// handoff.
    cCondVar handoffSlotCondition;

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited{true};     ///< False only while Action() (decode) runs; checked by Shutdown()
    std::atomic<bool> initialized{false};  ///< Set by Initialize(), cleared by Shutdown(); gates OpenCodecWithInfo()
    std::atomic<bool> presentExited{true}; ///< False only while PresentAction() runs; checked by Shutdown()
    std::atomic<bool> stopping{false};     ///< Shutdown signal, read by both threads and the feeds

    // ========================================================================
    // === REFERENCES ===
    // ========================================================================
    std::atomic<cAudioProcessor *> audioProcessor{nullptr}; ///< A/V sync master clock, set by the main thread
    cVaapiDisplay *display;                                 ///< Receives completed VaapiFrames via SubmitFrame()
    /// SetFormatCallback()'s hook (width, height, rate in mHz); read-only after Initialize().
    std::function<void(uint32_t, uint32_t, uint32_t)> formatCallback;
    std::function<void()> loopTickCallback; ///< SetLoopTickCallback()'s hook; read-only after Initialize()
    VaapiContext *vaapiContext;             ///< Shared VAAPI hw_device_ctx and GpuCaps

    // ========================================================================
    // === CODEC ===
    // ========================================================================
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> codecCtx; ///< HW or SW decoder; null before OpenCodecWithInfo()
    bool codecReopenPending{};                  ///< Set by RequestCodecReopen(); cleared by OpenCodecWithInfo()
    AVCodecID currentCodecId{AV_CODEC_ID_NONE}; ///< Codec ID currently open, for the reuse check and parser recreate
    std::unique_ptr<AVFrame, FreeAVFrame> decodedFrame; ///< Staging for ReceiveDecodedFrames(), empty outside of it
    bool fieldPictures{false}; ///< Last frame was a field picture, shown at 2x height (codecMutex)
    /// PTS of the last frame fed to the chain (codecMutex); plus one frame period, it labels a NOPTS frame. NOPTS after
    /// FlushCodec().
    int64_t lastDecodedPts{AV_NOPTS_VALUE};
    bool streamHasPts{false};     ///< A frame of the open stream carried its own PTS (codecMutex); false = DTS only
    bool streamInterlaced{false}; ///< Positive sequence-level hint; forces deinterlace at graph build

    // --- Container hints ---
    // From VideoStreamInfo; set + read under codecMutex. UNSPECIFIED / 0/1 on the PES path.
    AVColorPrimaries hintColorPrimaries{AVCOL_PRI_UNSPECIFIED};             ///< Container color primaries
    AVColorRange hintColorRange{AVCOL_RANGE_UNSPECIFIED};                   ///< Container range (tv/pc)
    AVColorSpace hintColorspace{AVCOL_SPC_UNSPECIFIED};                     ///< Container matrix coefficients
    AVColorTransferCharacteristic hintColorTransfer{AVCOL_TRC_UNSPECIFIED}; ///< Container transfer function
    AVContentLightMetadata hintContentLight{};    ///< HDR10 MaxCLL/MaxFALL; valid if hintHasContentLight
    AVRational hintFrameRate{.num = 0, .den = 1}; ///< Container frame rate; GetStreamFrameRate()'s fallback
    bool hintHasContentLight{false};              ///< Whether hintContentLight carries a payload
    bool hintHasMastering{false};                 ///< Whether hintMastering carries a payload
    AVMasteringDisplayMetadata hintMastering{};   ///< HDR10 mastering display volume; valid if hintHasMastering

    // ========================================================================
    // === PACKET FEED ===
    // ========================================================================
    /// Newest PTS the stream delivered, recorded before any codec or parser gate, so it tracks the feed, not the
    /// decode. Input to NoteAudioPts().
    std::atomic<int64_t> lastEnqueuedPts{AV_NOPTS_VALUE};

    // ========================================================================
    // === FLUSH AND DRAIN ===
    // ========================================================================
    /// Flush generation, bumped by FlushPipeline(), PerformTrickExit() and a trick generation boundary (not a
    /// slow-forward entry). Tags frames (producedGen) and gates lastPts.
    std::atomic<uint64_t> clearGen{0};
    /// Set before codecDrainPending is claimed, cleared once the drained frames are handed off; see
    /// IsCodecDrainPending().
    std::atomic<bool> codecDrainActive{false};
    std::atomic<bool> codecDrainPending{false}; ///< RequestCodecDrain() pending; claimed once packetQueue is empty

    // ========================================================================
    // === PLAYBACK CONTROL ===
    // ========================================================================
    std::atomic<bool> devicePaused{false}; ///< Presentation hold; see SetDevicePaused()
    std::atomic<bool> liveMode{false};     ///< Hard-ahead policy: replay blocks (WaitForAudioCatchUp()), live sleeps
    std::atomic<bool> stillPictureMode{false}; ///< Minimal chain without a deinterlacer; cleared after the drain

    // ========================================================================
    // === TRICK PLAY ===
    // ========================================================================
    std::atomic<uint64_t> nextTrickDueMs{0};           ///< cTimeMs::Now() deadline for the next paced step
    std::atomic<int64_t> prevTrickPts{AV_NOPTS_VALUE}; ///< PTS of the previous paced trick frame (hold distance)
    std::atomic<uint64_t> trickExitDueMs{0};   ///< cTimeMs::Now() deadline after which the deferred exit resolves
    std::atomic<bool> trickExitPending{false}; ///< Play() without TrickSpeed(0) pending; see PerformTrickExit()
    std::atomic<bool> trickFastForward{false}; ///< FF: only keyframes (and a PAFF I-frame's 2nd field) are queued
    /// Hold of a step without two PTS: fast trick's base hold, slow reverse's nominal stride at 1/speed, 0 in slow
    /// forward (one output frame instead). 0 in normal play, as both trick exits publish it, so a SetTrickSpeed(0)
    /// no-op is not mistaken for a change.
    std::atomic<uint64_t> trickHoldMs{0};
    std::atomic<uint64_t> trickMultiplier{0}; ///< Fast-mode PTS-derived hold divisor (2/4/8x). 0 = slow mode
    std::atomic<bool> trickReverse{false};    ///< REW: GOPs arrive backward; skip frames with rising PTS in a GOP
    std::atomic<int> trickSpeed{0};           ///< 0 = normal; >0 = trick mode (speed value mirrors VDR TrickSpeed)

    // ========================================================================
    // === STREAM INFO ===
    // ========================================================================
    std::atomic<int64_t> lastPts{AV_NOPTS_VALUE}; ///< Last PTS of PublishLastPts() in 90 kHz ticks

    // ========================================================================
    // === STREAM-START TRACE ===
    // ========================================================================
    StreamStartTrace startTrace; ///< Stream-start milestones (decoded / presented / paced)
    /// Last interleave sample of NoteAudioPts() in 90 kHz ticks; positive = video ahead of audio. AV_NOPTS_VALUE until
    /// both feeds delivered a timed unit. Diagnostic only.
    std::atomic<int64_t> streamAvSkew{AV_NOPTS_VALUE};
    std::atomic<size_t> tracePacketsSent{0}; ///< Packets fed since ArmStartTrace(); the reorder delay at first frame

    // ========================================================================
    // === PARSER ===
    // ========================================================================
    // Guarded by parserMutex.
    std::vector<uint8_t> accessUnitStaging; ///< CreateAccessUnitPacket()'s AU with an inserted display extension
    bool firstAccessUnitPending{false};     ///< No AU emitted since the codec open
    bool mpeg2DisplaySizeTaken{false};      ///< MPEG-2: the context took a sequence_display_extension
    /// Slices PES bytes into whole AUs; null on the mediaplayer path (extradata present).
    std::unique_ptr<AVCodecParserContext, FreeAVCodecParserContext> parserCtx;
    bool parserHeadKept{false};        ///< Clear() kept a cut first picture; the next payload decides
    std::vector<uint8_t> parserInput;  ///< EnqueueData()'s payload plus the parser's padding
    size_t resyncDropsLeft{0};         ///< MPEG-1/2 pictures that may still be dropped before an I
    bool trickAwaitSecondField{false}; ///< FF keyframe filter: keep the PAFF I-frame's 2nd field

    // ========================================================================
    // === PACKET QUEUE ===
    // ========================================================================
    std::queue<std::unique_ptr<AVPacket, FreeAVPacket>> packetQueue; ///< Parsed packets awaiting decode (packetMutex)
    /// Bumped by ClearQueue(): a packet claimed under an older value predates the flush. Atomic, as it is checked under
    /// codecMutex.
    std::atomic<uint64_t> packetQueueGen{0};
    cTimeMs trickDropLogTimer;    ///< Rate-limits the trick-enqueue drop log (packetMutex)
    size_t trickDropsSinceLog{0}; ///< Drops since the last trick-drop log line

    // ========================================================================
    // === DECODE ===
    // ========================================================================
    std::atomic<uint64_t> codecOpenedMs{0};        ///< cTimeMs::Now() at the last codec open; starvation tiers
    std::atomic<bool> firstFrameLogged{false};     ///< One-time first-frame log guard; reset in OpenCodecWithInfo()
    std::atomic<size_t> keyPacketsSinceOpen{0};    ///< Subset with AV_PKT_FLAG_KEY; silent feed vs HW stall
    std::atomic<bool> longStarvationLogged{false}; ///< Once-only "still no frame" warning; reset per codec open
    std::atomic<size_t> packetsSinceOpen{0};       ///< avcodec_send_packet calls since last open; starvation counters
    std::atomic<bool> starvationLogged{false};     ///< One-time "no frame 3 s after open" warning; reset per open

    // ========================================================================
    // === FILTER GRAPH ===
    // ========================================================================
    bool filterBuiltInTrickMode{false}; ///< The graph is the light trick chain (codecMutex); see RetireTrickGraph()
    cVideoFilterChain filterChain;      ///< VPP graph (bwdif/deinterlace -> scale_vaapi; opt-in denoise/sharpen)
    std::unique_ptr<AVFrame, FreeAVFrame> filteredFrame; ///< For the next output; every drain ends with an empty one
    HdrStreamInfo outputHdrInfo{}; ///< HDR state of the graph's output (codecMutex), copied into every VaapiFrame

    // --- Rebuild requests ---
    /// The next BuildFilterGraph() logs one chain line instead of the full dump. Set by RetireFilterGraph(true),
    /// consumed by the build, canceled by a plain Clear().
    std::atomic<bool> rebuildCompact{false};
    std::atomic<uint64_t> rebuildFirstMs{0}; ///< Burst start; bounds the total deferral
    std::atomic<uint64_t> rebuildLastMs{0};  ///< Most recent request; restarts the quiet window
    std::atomic<bool> rebuildPending{false}; ///< Set last; TakeFilterRebuild() consumes

    // ========================================================================
    // === A/V SYNC ===
    // ========================================================================
    // Present thread only, except the atomics.
    bool catchingUp{};         ///< Dropping a catastrophic backlog in bulk (seek / startup stall)
    int catchUpDrops{};        ///< Frames dropped in the current catch-up pass
    uint64_t catchUpStartMs{}; ///< cTimeMs::Now() at catch-up entry; reported at exit
    /// Integer EMA remainder, so the filter converges to the mean instead of stalling when
    /// |diff| < DECODER_SYNC_EMA_SAMPLES ticks.
    int64_t emaResidual90k{};
    /// Frames still to submit without A/V sync (Clear(), trick exit, NotifyAudioChange()). Starts at 1, or the due-gate
    /// would hold the very first frame, on a black screen, until the audio clock anchors.
    std::atomic<int> freerunFrames{1};
    int hardAheadDebounce{};  ///< Consecutive rawDelta90k > DECODER_SYNC_HARD_THRESHOLD_90K; acts on the 2nd
    int hardBehindDebounce{}; ///< Consecutive rawDelta90k < -DECODER_SYNC_HARD_THRESHOLD_90K; acts on the 2nd
    /// Deferred flush for the present thread: 0 = none, 1 = Clear() or a trick boundary (drop the seek hint),
    /// 2 = FlushForSeek() (keep it). The policy travels in the request, so a flush never pairs with another issuer's.
    /// The last writer wins, as a Clear() after a FlushForSeek() is a content boundary.
    std::atomic<int> jitterFlushRequest{0};
    uint64_t lastCatchUpExitMs{}; ///< cTimeMs::Now() at catch-up exit; diagnostic for cascade detection
    int pendingDrops{};           ///< Frames still to drop in the current correction burst
    /// Snapshot of the decoded reserve (jitterBuffer + handoffQueue) for the decode thread's backpressure and the
    /// device. Stored by the present thread, added to by the decode thread per batch.
    std::atomic<size_t> publishedReserveSize{0};
    /// One-shot fast-start hint: the converged smoothedDelta90k carried across a FlushForSeek() as catch-up exit target
    /// and EMA seed, so playback resumes at the steady-state offset without the warmup.
    int64_t seekHintDelta90k{AV_NOPTS_VALUE};
    bool sleptInLastSubmit{};       ///< A sync-correction sleep ran; the drain loop's miss check consumes it
    int64_t smoothedDelta90k{};     ///< EMA-smoothed A/V delta in 90 kHz ticks
    bool smoothedDeltaValid{false}; ///< True after the warmup; gates soft corridor and sustained catch-up
    /// smoothedDelta90k at each hard-/soft-ahead sleep, before the post-sleep `-= extraMs` makes it transient: the
    /// seek-hint source. AV_NOPTS_VALUE until the first sleep after ResetSmoothedDelta().
    int64_t stableDelta90k{AV_NOPTS_VALUE};
    /// cTimeMs::Now() of the stableDelta90k capture (0 = none). Past DECODER_SYNC_HINT_AGE_MAX_MS the hint uses
    /// smoothedDelta90k, so one old correction cannot dominate later seeks.
    uint64_t stableDeltaCapturedMs{};
    cTimeMs syncCorrectionTimer;  ///< Rate-limits soft corrections to once per DECODER_SYNC_COOLDOWN_MS
    int warmupSampleCount{};      ///< Samples of the current EMA warmup
    int64_t warmupSampleSum90k{}; ///< Sum of the warmup samples in 90 kHz ticks

    // --- Sync log ---
    /// Drain gaps > 2x the frame duration since the last sync log (upstream starvation), deliberate pacing (trick, sync
    /// sleep, still-frame hold) excluded.
    int drainMissCount{};
    int64_t lastLoggedAvg90k{};       ///< smoothedDelta90k at the last sync line (DECODER_SYNC_LOG_AVG_STEP_90K)
    int rawDeltaCountSinceLog{};      ///< Samples in rawDeltaSumSinceLog90k
    int64_t rawDeltaSumSinceLog90k{}; ///< Sum for the interval-mean rawDelta90k in the sync log
    int staleDropsSinceLog{};         ///< Stale-jitter frames dropped while the gate suppressed the log
    cTimeMs staleJitterLogTimer; ///< Limits the "stale-jitter bulk" log, or a burst of seeks blocks the drain on syslog
    int syncDropsSinceLog{};     ///< Frames dropped (video behind) since the last sync log
    cTimeMs syncHeartbeatTimer;  ///< Set at each sync line: IsSyncLogHeartbeatDue()
    std::atomic<bool> syncLogPending{false}; ///< Force a sync line on the next frame, whatever the timer
    cTimeMs syncLogTimer;                    ///< Deadline for the next sync-stats evaluation
    int syncSkipsSinceLog{};                 ///< Frames delayed (video ahead) since the last sync log

    // --- Catch-up log throttling ---
    bool catchUpLogThisCycle{false}; ///< Set at entry, read at exit, so a suppressed entry's exit stays silent too
    uint64_t lastCatchUpEntryMs{};   ///< Latest catch-up entry; a gap below DECODER_CATCH_UP_LOG_MS marks a run
    int mutedCatchUpDrops{};         ///< Frames dropped in the suppressed cycles
    int mutedCatchUps{};             ///< Suppressed cycles since the run started or the last summary
    uint64_t mutedCatchUpWallMs{};   ///< Wall time spent in the suppressed cycles
    uint64_t nextCatchUpSummaryMs{}; ///< cTimeMs::Now() at which a run's next summary is due

    // ========================================================================
    // === PRESENTATION THREAD ===
    // ========================================================================
    /// Decode-to-present handoff, FIFO, under handoffMutex. Bounded by DECODER_RESERVE_CAPACITY, with producer
    /// backpressure via handoffSlotCondition.
    std::deque<std::unique_ptr<VaapiFrame>> handoffQueue;
    std::deque<std::unique_ptr<VaapiFrame>> jitterBuffer; ///< Decoded frames pending display. Present thread only.
    /// Field/frame duration in ms (20 = 50 fps field rate, 40 = 25 fps). Written by the decode thread per graph build,
    /// read by both threads; relaxed, as a stale value only perturbs one frame's pacing.
    std::atomic<int> outputFrameMs{20};
    uint64_t presentGen{0}; ///< clearGen of this iteration, for splice and IsPresentGenStale(). Present thread only.
    /// Present thread. Declared last and so destroyed first, before the state PresentAction() uses: a second line of
    /// defense behind the dtor's Shutdown() join.
    cPresenter presenter{this};
};

#endif // VDR_VAAPIVIDEO_DECODER_H
