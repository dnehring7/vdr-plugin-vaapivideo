// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file decoder.cpp
 * @brief Threaded VAAPI decoder with VPP filter graph and audio-mastered A/V sync.
 *
 * Pipeline (two threads, so a slow 4K VPP step never stalls presentation):
 *   EnqueueData() -> packetQueue -> Action() [DECODE thread]: VAAPI decode -> filter graph
 *      -> handoffQueue (epoch-stamped)
 *   handoffQueue -> PresentAction() [PRESENT thread]: splice -> jitterBuf -> due-gated drain
 *      -> SyncAndSubmitFrame -> display->SubmitFrame
 *   Live and replay share it; liveMode only selects the hard-ahead policy in SyncAndSubmitFrame.
 *
 * Filters:
 *   Default: [bwdif|deinterlace_vaapi rate=field] -> scale_vaapi (NV12 BT.709 TV-range).
 *   Opt-in software denoise/deband/sharpen run before the hwupload, the VPP ones around scale_vaapi;
 *   AVSYNC.md "Filter pipeline" has both chains. VPP nodes probed per GPU at device init (caps.cpp).
 *
 * Sync (audio-master, four regimes):
 *   freerun  -- no clock / post-event window             -> submit unpaced
 *   catch-up -- raw < -2xHARD_THRESHOLD (or EMA, before  -> silent bulk drop until in-range
 *               warmup raw, < -2xCORRIDOR)
 *   hard     -- |raw| > HARD_THRESHOLD                   -> replay: block ahead / drop behind
 *                                                           live: one big sleep ahead / drop behind
 *   soft     -- |EMA| > CORRIDOR, cooldown OK            -> correctMs = min(|raw|, CORRECTION_MAX):
 *                                                           round(correctMs/frameDur) drops or one
 *                                                           sleep of (correctMs + frameDur);
 *                                                           EMA adjusted by measured effect
 *
 * Threading (lock order and the handoffMutex rules: decoder.h, SYNCHRONIZATION):
 *   codecMutex guards codec context + filter graph, parserMutex the AVCodecParserContext, packetMutex
 *   packetQueue (and its condvar). Codec state changes take codecMutex -> parserMutex; the decode
 *   thread never takes parserMutex and EnqueueData() never takes codecMutex, so the feed never waits
 *   behind VAAPI. handoffMutex guards handoffQueue. jitterBuf and the sync controller belong to the
 *   present thread; other threads reach them through atomics applied at the top of PresentAction().
 */

#include "decoder.h"
#include "audio.h"
#include "common.h"
#include "config.h"
#include "device.h"
#include "display.h"
#include "filter.h"
#include "stream.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

// DRM/KMS
#include <libdrm/drm_mode.h>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/codec.h>
#include <libavcodec/codec_id.h>
#include <libavcodec/defs.h>
#include <libavcodec/packet.h>
#include <libavutil/avutil.h>
#include <libavutil/buffer.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/mem.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>
}
#pragma GCC diagnostic pop

// VAAPI
#include <va/va.h>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/osd.h>
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

// --- Packet / present queues ---
/// Fallback TimedWait bound of the decode/present loops when idle or held. Every producer and control path
/// broadcasts its condvar, so the waits are wake-driven; this only bounds the reaction to a broadcast racing a loop's
/// lock-free predicate reads and to changes nothing broadcasts (AV-delay knob, audio-clock anomalies), and paces the
/// loopTickCallback watchdog (3 s encryption-notice grace, 30x margin). 10 Hz idle keeps the CPU cost negligible;
/// do not lower it toward a poll.
constexpr int DECODER_IDLE_WAIT_MS = 100;
/// Decode queue depth, ~4 s at 50 fps. Overflow drops oldest; trick mode limits it to DECODER_TRICK_QUEUE_CAPACITY.
constexpr size_t DECODER_QUEUE_CAPACITY = 200;
constexpr int DECODER_SUBMIT_TIMEOUT_MS = 100; ///< VSync backpressure budget inside display->SubmitFrame().

// --- Decode output ---
/// Most frames an EOS codec drain flushes at once: the reorder delay and the deinterlacer's look-ahead, doubled
/// at field rate.
constexpr size_t DECODER_EOS_FLUSH_MAX_FRAMES = 8;
/// Most frames one decoded picture becomes: two at field-rate deinterlacing. The handoff backpressure keeps room
/// for them; with one slot left, a pair's second field would pass the cap and be dropped as overflow.
constexpr size_t DECODER_OUTPUT_BATCH_MAX_FRAMES = 2;
/// Most MPEG-1/2 pictures dropped after a Clear() while waiting for an I-picture (~4 s at 25 fps): a stream
/// without I-pictures (intra refresh) would otherwise never resume.
constexpr size_t DECODER_RESYNC_DROP_LIMIT = 100;

// --- Filter rebuild debounce ---
/// Quiet window a RequestFilterRebuild() burst must clear before the graph is rebuilt: it swallows the several
/// ScaleVideo() calls a skin makes per menu transition (within a few ms) without visibly lagging a real resize. The
/// old-sized fbs keep painting at the old rect meanwhile (PresentBuffer promotes videoRect on arrival).
constexpr uint64_t DECODER_FILTER_REBUILD_DEBOUNCE_MS = 150;
/// Hard cap on the total deferral, so a caller that keeps requesting cannot starve the rebuild.
constexpr uint64_t DECODER_FILTER_REBUILD_DEFER_MAX_MS = 500;

// --- Sync controller: catch-up ---
/// Min interval between catch-up entry/exit log pairs, against log floods from sustained slow-decode cycling (VVC
/// software decode); the next unthrottled entry logs a summary of the suppressed cycles.
constexpr int DECODER_SYNC_CATCHUP_LOG_INTERVAL_MS = 2000;
/// Periodic summary cadence while catch-up keeps cycling under the log interval.
constexpr int DECODER_SYNC_CATCHUP_SUMMARY_INTERVAL_MS = 10000;

// --- Sync controller: corridor / EMA / hard transients ---
constexpr int DECODER_SYNC_COOLDOWN_MS = 5000; ///< Min interval between soft corrections; equals 5x EMA time constant.
/// Soft half-width: 50 ms, below the ~80 ms lip-sync perception threshold.
constexpr int64_t DECODER_SYNC_CORRIDOR_90K = 50 * PTS_TICKS_PER_MS;
/// EMA alpha = 1/N (~= 1 s at 50 fps); the residual accumulator avoids a truncation stall.
constexpr int DECODER_SYNC_EMA_SAMPLES = 50;
constexpr int DECODER_SYNC_FREERUN_FRAMES = 1; ///< Unpaced frames after Clear() / track switch / trick-exit.
/// Live hard-ahead sleep cap: prevents an endless chase and upstream queue overflow.
constexpr int DECODER_SYNC_HARD_AHEAD_MAX_MS = 500;
/// Hard-transient threshold, 200 ms: beyond it the soft corridor cannot recover in one event.
constexpr int64_t DECODER_SYNC_HARD_THRESHOLD_90K = 200 * PTS_TICKS_PER_MS;
/// Per-event soft-correction cap = HARD_THRESHOLD (200 ms); one event clears any in-corridor offset.
constexpr int DECODER_SYNC_CORRECTION_MAX_MS = static_cast<int>(DECODER_SYNC_HARD_THRESHOLD_90K / PTS_TICKS_PER_MS);
/// Max age of a pre-correction stableDelta snapshot as seek hint; older, the hint uses smoothedDelta. Equal to the
/// cooldown: with no correction in that window, smoothedDelta is at its own steady state and the better seed.
constexpr int DECODER_SYNC_HINT_AGE_MAX_MS = DECODER_SYNC_COOLDOWN_MS;
/// Mean-seed samples before the EMA starts; sqrt(N) cuts the 50p deinterlace bias.
constexpr int DECODER_SYNC_WARMUP_SAMPLES = 50;

// --- Sync controller: log ---
/// EMA drift since the last line that justifies a new one: 1 ms. Sub-millisecond wobble around a converged EMA only
/// buries real events.
constexpr int64_t DECODER_SYNC_LOG_AVG_STEP_90K = PTS_TICKS_PER_MS;
/// Max silence between sync lines: a stable stream still proves liveness every 30 s, the systemd watchdog ping
/// cadence, so the two liveness signals interleave.
constexpr int DECODER_SYNC_LOG_HEARTBEAT_MS = 30000;
constexpr int DECODER_SYNC_LOG_INTERVAL_MS = 2000; ///< Sync-stats evaluation cadence (not every check emits a line).

// --- Present-thread drain ---
// DECODER_RESERVE_CAPACITY lives in decoder.h (statically coupled to the mediaplayer backpressure gate).
/// Drop a head more than this far ahead of the audio clock: a real PTS discontinuity (ATTA anchor swap, broadcast
/// PCR break, stale snd_pcm_delay clamp). Must stay above legitimate offsets: a TS live recording can lead audio by
/// ~1500 ms after a channel switch or recording start, which converges as the clock advances. Mediaplayer streams are
/// aligned at the source (cVaapiMediaSource::PopulateStreamInfo() rebases both to the later stream start).
constexpr int64_t DECODER_DRAIN_FUTURE_MAX_MS = 3000;
/// Post-flush grace before drain gaps count as misses: after a Clear(), seek or mediaplayer open the pipeline stalls
/// legitimately (filter rebuild, HDMI retrain on a mode switch, audio re-anchor). Mirrors the display's
/// DISPLAY_WARMUP_GRACE_MS.
constexpr uint64_t DECODER_DRAIN_MISS_GRACE_MS = 3000;
/// Wall time the drain holds the first frame still (jitterBuf non-empty, ap set, GetClock() NOPTS) for the audio
/// clock to anchor before falling back to no-clock freerun, so post-seek frames stay buffered instead of running ahead
/// of the clock at VSync rate. Entered only once audio was queued since the Clear() (none may come); bounded so audio
/// that never anchors cannot freeze video; the nearCap escape skips it when jitterBuf fills.
constexpr uint64_t DECODER_NO_CLOCK_HOLD_MS = 1500;

// --- Trick-play pacing ---
/// Floor on any PTS-derived trick hold: a near-zero step would compute a zero hold and free-run.
constexpr uint64_t DECODER_TRICK_HOLD_MIN_MS = 10;
/// Ceiling on a PTS-derived fast or slow-forward hold: a PTS discontinuity (recording join, PCR break) can measure
/// minutes. Slow reverse is bounded by DECODER_TRICK_REVERSE_STEP_MAX_MS instead.
constexpr uint64_t DECODER_TRICK_HOLD_MAX_MS = 2000;
/// Fast-trick hold for a step without two PTS (about one field period at 50 Hz); slow forward paces on content.
constexpr uint64_t DECODER_TRICK_HOLD_DEFAULT_MS = 20;
/// Content one slow-reverse step may count (~one broadcast GOP). More is a discontinuity or a very long GOP: better
/// faster than 1/speed than one picture held for many seconds.
constexpr uint64_t DECODER_TRICK_REVERSE_STEP_MAX_MS = 1000;
/// Nominal content per reverse step (dvbplayer.c steps back d = 0.4 * fps, snapped to the I-frame below); slow
/// reverse's fallback for a step without two PTS.
constexpr uint64_t DECODER_TRICK_REVERSE_STEP_MS = 400;

// --- Stream-start trace milestones (cVaapiDecoder::startTrace; see StreamStartTrace in common.h) ---
constexpr uint32_t TRACE_DECODED = 1U << 0;   ///< First frame out of the codec + filter (decode thread)
constexpr uint32_t TRACE_PRESENTED = 1U << 1; ///< First frame handed to the display (present thread; usually freerun)
constexpr uint32_t TRACE_PACED = 1U << 2;     ///< First clock-gated submit: A/V locked from here on

} // namespace

// ============================================================================
// === STRUCTURES ===
// ============================================================================

VaapiFrame::~VaapiFrame() noexcept {
    // graphToken dies after this body, so after the surface ref: the order the VA driver requires (FilterGraphToken).
    if (avFrame && ownsFrame) {
        av_frame_free(&avFrame);
    }
}

// ============================================================================
// === DECODER ===
// ============================================================================

cVaapiDecoder::cVaapiDecoder(cVaapiDisplay *displayPtr, VaapiContext *vaapiCtxPtr)
    : cThread("vaapivideo/decoder"), display(displayPtr), vaapiContext(vaapiCtxPtr) {}

cVaapiDecoder::~cVaapiDecoder() noexcept {
    dsyslog("vaapivideo/decoder: destroying (stopping=%d)", stopping.load(std::memory_order_relaxed));
    Shutdown();
}

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

[[nodiscard]] auto cVaapiDecoder::Initialize() -> bool {
    if (!display || !vaapiContext || !vaapiContext->hwDeviceRef) [[unlikely]] {
        esyslog("vaapivideo/decoder: missing display or VAAPI context");
        return false;
    }

    decodedFrame.reset(av_frame_alloc());
    filteredFrame.reset(av_frame_alloc());

    if (!decodedFrame || !filteredFrame) [[unlikely]] {
        esyslog("vaapivideo/decoder: failed to allocate frames");
        return false;
    }

    // Reset stopping + both exit flags before Start() so the spawned threads observe a clean state.
    stopping.store(false, std::memory_order_release);
    hasExited.store(false, std::memory_order_release);
    presentExited.store(false, std::memory_order_release);
    initialized.store(true, std::memory_order_release);
    // Presenter first, so it is parked on handoffCondition before the first handoff. On failure start no decode
    // thread, and mark both exited so Shutdown() returns at once.
    if (!presenter.Start()) {
        esyslog("vaapivideo/decoder: failed to start presentation thread");
        hasExited.store(true, std::memory_order_release);
        presentExited.store(true, std::memory_order_release);
        initialized.store(false, std::memory_order_release);
        return false;
    }
    // On a pthread_create failure Action() never runs: hasExited would stay false and Shutdown()'s spin would wait
    // out SHUTDOWN_TIMEOUT_MS. Mark it exited and stop the running presenter (stopping, wake, join).
    if (!Start()) { // decode thread
        esyslog("vaapivideo/decoder: failed to start decode thread");
        hasExited.store(true, std::memory_order_release);
        initialized.store(false, std::memory_order_release);
        stopping.store(true, std::memory_order_release);
        {
            const cMutexLock hl(&handoffMutex);
            handoffCondition.Broadcast();
        }
        presenter.Stop(3);
        presentExited.store(true, std::memory_order_release);
        return false;
    }

    dsyslog("vaapivideo/decoder: initialized (packet queue size=%zu)", DECODER_QUEUE_CAPACITY);
    return true;
}

[[nodiscard]] auto cVaapiDecoder::IsInitialized() const noexcept -> bool {
    return initialized.load(std::memory_order_acquire);
}

auto cVaapiDecoder::SetAudioProcessor(cAudioProcessor *audio) -> void {
    audioProcessor.store(audio, std::memory_order_release);
}

auto cVaapiDecoder::SetLoopTickCallback(std::function<void()> callback) -> void {
    // Set once before Initialize() starts the thread, so the decode loop reads it without a lock.
    loopTickCallback = std::move(callback);
}

auto cVaapiDecoder::SetStreamFormatCallback(std::function<void(uint32_t, uint32_t, uint32_t)> callback) -> void {
    // Same contract as loopTickCallback: set once before the thread starts, then read-only.
    streamFormatCallback = std::move(callback);
}

auto cVaapiDecoder::Shutdown() -> void {
    // Idempotent: the first caller signals and cancels, later callers still wait and drain. Afterward (barring a join
    // timeout) both threads are out and the queues drained, so callers may tear down the codec context,
    // hw_frames_ctx and VAAPI surfaces.
    const bool wasStopping = stopping.exchange(true, std::memory_order_acq_rel);
    // Close the public gate so a concurrent OpenCodecWithInfo() bails out (the feeds check stopping).
    initialized.store(false, std::memory_order_release);
    if (!wasStopping) {
        dsyslog("vaapivideo/decoder: shutting down");
    }

    if (!wasStopping) {
        // Decode first: stop the producer before joining the consumer, so the present thread can drain the
        // handed-off frames. Wake both loops, then Cancel.
        {
            const cMutexLock lock(&packetMutex);
            packetCondition.Broadcast();
        }
        {
            const cMutexLock lock(&handoffMutex);
            handoffCondition.Broadcast(); // present thread parked on the due-gate wait
            handoffNotFull.Broadcast();   // decode thread parked on backpressure
        }
        // cThread::Running() is unfenced; the exit flags default to true (no thread started), so Cancel only a
        // loop that runs.
        if (!hasExited.load(std::memory_order_acquire)) {
            Cancel(3);
        }
        if (!presentExited.load(std::memory_order_acquire)) {
            presenter.Stop(3);
        }
    }

    // Both spins run for every caller, so a second Shutdown() cannot reach the clears below while a thread still
    // drains handed-off frames. Separate deadlines, so a slow decode join does not eat the presenter's budget; each
    // loop's condvars are re-broadcast every 10 ms against a lost wakeup (the decode thread may sit in backpressure).
    const cTimeMs decodeTimeout(SHUTDOWN_TIMEOUT_MS);
    while (!hasExited.load(std::memory_order_acquire) && !decodeTimeout.TimedOut()) {
        {
            const cMutexLock lock(&packetMutex);
            packetCondition.Broadcast();
        }
        {
            const cMutexLock lock(&handoffMutex);
            handoffNotFull.Broadcast();
        }
        cCondWait::SleepMs(10);
    }
    const cTimeMs presentTimeout(SHUTDOWN_TIMEOUT_MS);
    while (!presentExited.load(std::memory_order_acquire) && !presentTimeout.TimedOut()) {
        {
            const cMutexLock lock(&handoffMutex);
            handoffCondition.Broadcast();
        }
        cCondWait::SleepMs(10);
    }

    // Drain once both threads are out: a packet enqueued after the decode thread's last stopping check would leak
    // (the queue holds raw pointers), and handed-off VaapiFrames pin VAAPI surfaces.
    ClearQueue();
    {
        const cMutexLock lock(&handoffMutex);
        handoffQueue.clear();
        // jitterBuf is presenter-owned, but PresentAction() has exited (checked below), and its frames pin VAAPI
        // surfaces that callers expect freed after Shutdown(). Skipped only when the presenter was canceled via
        // pthread_cancel (spin timeout, presentExited never set): its state may be mid-mutation. handoffMutex
        // serializes concurrent Shutdown() callers here.
        if (presentExited.load(std::memory_order_acquire)) {
            jitterBuf.clear();
        }
    }
}

// ============================================================================
// === CODEC ===
// ============================================================================

namespace {

/// True if @p codec has a VAAPI HW_DEVICE_CTX config entry, to pick a sibling decoder when avcodec_find_decoder()'s
/// default is software-only (libdav1d / libvpx in typical FFmpeg builds).
[[nodiscard]] auto HasVaapiHwConfig(const AVCodec *codec) noexcept -> bool {
    if (codec == nullptr) {
        return false;
    }
    for (int i = 0;; ++i) {
        const AVCodecHWConfig *hwCfg = avcodec_get_hw_config(codec, i);
        if (hwCfg == nullptr) {
            return false;
        }
        if ((hwCfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) != 0 &&
            hwCfg->device_type == AV_HWDEVICE_TYPE_VAAPI) {
            return true;
        }
    }
}

/// First registered decoder for @p codecId that passes HasVaapiHwConfig(), or nullptr: the caller then keeps its
/// avcodec_find_decoder() result as the SW fallback and clears useHwDecode.
[[nodiscard]] auto FindVaapiDecoder(AVCodecID codecId) noexcept -> const AVCodec * {
    void *iter = nullptr;
    while (const AVCodec *codec = av_codec_iterate(&iter)) {
        if (av_codec_is_decoder(codec) != 0 && codec->id == codecId && HasVaapiHwConfig(codec)) {
            return codec;
        }
    }
    return nullptr;
}

/// AVCodecContext::get_format callback pinning decode output to VAAPI surfaces; without it FFmpeg may silently fall
/// back to SW frames.
[[nodiscard]] auto SelectVaapiPixelFormat(AVCodecContext * /*ctx*/, const AVPixelFormat *formats) -> AVPixelFormat {
    for (const AVPixelFormat *fmt = formats; *fmt != AV_PIX_FMT_NONE; ++fmt) {
        if (*fmt == AV_PIX_FMT_VAAPI) {
            return AV_PIX_FMT_VAAPI;
        }
    }
    return AV_PIX_FMT_NONE;
}

} // namespace

[[nodiscard]] auto cVaapiDecoder::OpenCodecWithInfo(const VideoStreamInfo &info) -> bool {
    // Both contexts reopen as one step; fixed order codec -> parser.
    const cMutexLock decodeLock(&codecMutex);
    const cMutexLock parseLock(&parserMutex);

    if (!initialized.load(std::memory_order_acquire) || stopping.load(std::memory_order_acquire)) [[unlikely]] {
        dsyslog("vaapivideo/decoder: not initialized or shutting down");
        return false;
    }

    const AVCodec *decoder = avcodec_find_decoder(info.codecId);
    if (!decoder) [[unlikely]] {
        esyslog("vaapivideo/decoder: no decoder for %s", avcodec_get_name(info.codecId));
        return false;
    }

    // Table-driven (STREAM_VIDEO_BACKEND_TABLE in stream.h): returns the GpuCaps member pointer for this
    // codec/profile/depth, or nullptr for SW-only. Adding a codec = one row in stream.h + one probe in caps.cpp.
    bool useHwDecode = false;
    if (const auto capFlag = SelectVideoBackendCap(info); capFlag != nullptr) {
        useHwDecode = vaapiContext->caps.*capFlag;
    }

    // A VA profile is not enough: avcodec_find_decoder() returns the highest-priority decoder, for AV1/VP9 in most
    // distro builds the software-only libdav1d/libvpx, which would bypass VAAPI despite hwAv1/hwVp9. Switch to a
    // sibling with a VAAPI HW config; without one, the original stays as the SW decoder.
    if (useHwDecode) {
        if (const AVCodec *hwDecoder = FindVaapiDecoder(info.codecId); hwDecoder != nullptr) {
            decoder = hwDecoder;
        } else {
            useHwDecode = false;
        }
    }

    // Reuse needs codec ID, HW/SW choice and extradata to match: a same-codec change can switch bit depth (Main ->
    // Main10 flips the STREAM_VIDEO_BACKEND_TABLE row) or replace the extradata.
    bool extradataMatches = true;
    if (codecCtx) {
        if (codecCtx->extradata_size != info.extradataSize) {
            extradataMatches = false;
        } else if (info.extradataSize > 0) {
            extradataMatches =
                codecCtx->extradata != nullptr && info.extradata != nullptr &&
                std::memcmp(codecCtx->extradata, info.extradata, static_cast<size_t>(info.extradataSize)) == 0;
        }
    }

    // An open starts a new stream at its detected keyframe: nothing an earlier Clear() kept or armed applies.
    if (parserHeadKept) {
        RecreateParser();
    }
    firstAuPending = true;
    streamHasPts = false;
    resyncDropsLeft = 0;

    if (codecCtx && currentCodecId == info.codecId && !forceCodecReopen &&
        ((codecCtx->hw_device_ctx != nullptr) == useHwDecode) && extradataMatches) {
        // A reused context spans an MPEG-2 -> MPEG-2 switch: refresh the hint, which the graph the preceding Clear()
        // reset rebuilds with.
        streamInterlaced = info.streamInterlaced;
        fieldPictures = false;
        // VP9/AV1 carry no extradata, so two different files share this context: refresh the hints, or the rebuilt
        // graph and HDR_OUTPUT_METADATA keep the old file's mastering data and fps. codecCtx->color_* too: FFmpeg
        // stamps them onto frames whose bitstream leaves them UNSPECIFIED, which ApplyContainerColorHints() then
        // skips, so a stale seed would leak the old file's HDR/SDR tags.
        codecCtx->color_primaries = info.primaries;
        codecCtx->color_trc = info.transfer;
        codecCtx->colorspace = info.colorSpace;
        codecCtx->color_range = info.range;
        hintColorPrimaries = info.primaries;
        hintColorTransfer = info.transfer;
        hintColorSpace = info.colorSpace;
        hintColorRange = info.range;
        hintHasMasteringDisplay = info.hasMasteringDisplay;
        hintMasteringDisplay = info.masteringDisplay;
        hintHasContentLight = info.hasContentLight;
        hintContentLight = info.contentLight;
        // 0/1 when the new file has none: pace at DVB 50/1, not at the previous file's rate.
        hintFrameRate = (info.fpsNum > 0 && info.fpsDen > 0) ? AVRational{.num = info.fpsNum, .den = info.fpsDen}
                                                             : AVRational{.num = 0, .den = 1};
        codecCtx->framerate = hintFrameRate;
        return true;
    }
    forceCodecReopen = false;

    // Full teardown: the filter graph holds a hw_frames_ctx ref tied to the old context. hasLoggedFirstFrame is reset
    // here only, so the "first frame" line fires once per open.
    parserCtx.reset();
    {
        // vaDriverMutex: vaDestroyContext (VAAPI hwaccel) + VPP teardown make VA API calls.
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        codecCtx.reset();
        RetireFilterGraph(/*compactRebuild=*/false);
    }
    currentCodecId = AV_CODEC_ID_NONE;
    mpeg2DisplaySizeTaken = false; // a fresh context has no display size
    streamInterlaced = false;
    fieldPictures = false;
    hasLoggedFirstFrame.store(false, std::memory_order_relaxed);
    // Reset so the 3 s and 15 s starvation tiers fire at most once per codec open.
    starvationWarned.store(false, std::memory_order_relaxed);
    starvationWarnedSustained.store(false, std::memory_order_relaxed);
    packetsSinceOpen.store(0, std::memory_order_relaxed);
    keyPacketsSinceOpen.store(0, std::memory_order_relaxed);
    codecOpenTimeMs.store(cTimeMs::Now(), std::memory_order_relaxed);

    // PES path: NAL stream, parser mandatory. Mediaplayer path: pre-demuxed AUs + extradata, no parser.
    // info.extradata == nullptr marks the PES path.
    parserCtx.reset();
    const bool needsParser = (info.extradata == nullptr) || (info.extradataSize <= 0);
    if (needsParser) {
        parserCtx.reset(av_parser_init(info.codecId));
        if (!parserCtx) [[unlikely]] {
            esyslog("vaapivideo/decoder: failed to create the %s parser", decoder->name);
            return false;
        }
    }

    std::unique_ptr<AVCodecContext, FreeAVCodecContext> decoderCtx{avcodec_alloc_context3(decoder)};
    if (!decoderCtx) [[unlikely]] {
        esyslog("vaapivideo/decoder: failed to allocate the %s context", decoder->name);
        return false;
    }

    // VP9/AV1 often lack a bitstream rate; without the container's the filter chain assumes DVB 50/1.
    // Kept apart from the codec seed: libdav1d resets it to 0/1 at open and on each sequence header.
    hintFrameRate = (info.fpsNum > 0 && info.fpsDen > 0) ? AVRational{.num = info.fpsNum, .den = info.fpsDen}
                                                         : AVRational{.num = 0, .den = 1};
    decoderCtx->framerate = hintFrameRate;

    // VP9/AV1 signal HDR transfer/primaries only in the container, not the bitstream. Seed the codec
    // color fields so FFmpeg stamps them onto every frame; UNSPECIFIED on the PES path leaves the
    // in-bitstream VUI authoritative.
    decoderCtx->color_primaries = info.primaries;
    decoderCtx->color_trc = info.transfer;
    decoderCtx->colorspace = info.colorSpace;
    decoderCtx->color_range = info.range;

    // Post-decode net for the seed: a decoder may rewrite the frame's color from an UNSPECIFIED VUI
    // (HEVC/DV base layers), and mastering/content-light have no avctx field at all.
    hintColorPrimaries = info.primaries;
    hintColorTransfer = info.transfer;
    hintColorSpace = info.colorSpace;
    hintColorRange = info.range;
    hintHasMasteringDisplay = info.hasMasteringDisplay;
    hintMasteringDisplay = info.masteringDisplay;
    hintHasContentLight = info.hasContentLight;
    hintContentLight = info.contentLight;

    // Mediaplayer path: container demuxers (mkv/mp4) store parameter sets in the track header,
    // not in every AU like DVB. FFmpeg requires them here before avcodec_open2.
    if (info.extradata && info.extradataSize > 0) {
        const size_t padded = static_cast<size_t>(info.extradataSize) + AV_INPUT_BUFFER_PADDING_SIZE;
        decoderCtx->extradata = static_cast<uint8_t *>(av_mallocz(padded));
        if (!decoderCtx->extradata) [[unlikely]] {
            esyslog("vaapivideo/decoder: failed to allocate %d bytes of extradata", info.extradataSize);
            return false;
        }
        std::memcpy(decoderCtx->extradata, info.extradata, static_cast<size_t>(info.extradataSize));
        decoderCtx->extradata_size = info.extradataSize;
    }

    if (useHwDecode) {
        // GPU parallelizes decode internally; FFmpeg slice-threading would only contend on the VA driver.
        decoderCtx->thread_count = 1;

        decoderCtx->hw_device_ctx = av_buffer_ref(vaapiContext->hwDeviceRef);
        if (!decoderCtx->hw_device_ctx) [[unlikely]] {
            esyslog("vaapivideo/decoder: failed to reference the VAAPI device for %s", decoder->name);
            return false;
        }

        decoderCtx->get_format = SelectVaapiPixelFormat;
    }
    // SW decode: thread_count left at lavc auto (libdav1d honors it via FF_CODEC_CAP_AUTO_THREADS);
    // hw_device_ctx left unset, filter chain's hwupload still runs VPP on the GPU.

    if (const int ret = avcodec_open2(decoderCtx.get(), decoder, nullptr); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/decoder: failed to open %s: %s", decoder->name, AvErr(ret).data());
        return false;
    }

    codecCtx = std::move(decoderCtx);
    currentCodecId = info.codecId;
    streamInterlaced = info.streamInterlaced;
    // No profile here: it stays AV_PROFILE_UNKNOWN until the first SPS/VPS; DecodeOnePacket's first-frame log has it.
    isyslog("vaapivideo/decoder: opened %s (%s%s)", decoder->name, useHwDecode ? "hardware" : "software",
            info.extradataSize > 0 ? ", extradata" : "");

    // Diagnostic only: heavy codecs in software likely miss real time on consumer hardware (VVC rarely has a HW
    // decoder, AV1 SW pegs the CPU at 1080p+, HEVC SW is borderline at 4K); the line explains catch-up cycling.
    if (!useHwDecode) {
        const bool tooHeavy = info.codecId == AV_CODEC_ID_VVC ||
                              (info.codecId == AV_CODEC_ID_AV1 && info.codedHeight >= 1080) ||
                              (info.codecId == AV_CODEC_ID_HEVC && info.codedHeight >= 2160);
        if (tooHeavy) {
            isyslog(
                "vaapivideo/decoder: %s %dx%d decodes in software -- it may not keep up (watch for 'catch-up cycling')",
                decoder->name, info.codedWidth, info.codedHeight);
        }
    }

    return true;
}

auto cVaapiDecoder::RequestCodecReopen() -> void {
    const cMutexLock lock(&codecMutex);
    forceCodecReopen = true;
}

// ============================================================================
// === PACKET FEED ===
// ============================================================================

namespace {

/// True when the payload opens with an MPEG-1/2 picture, GOP, sequence or sequence-end header, as every new
/// position does (a seek, a DVD VOBU, a still). A cut picture continues with slice data, a slice, an extension
/// or user data -- or, rarely, its second field's picture header, which then reads as new data and costs the
/// GOP the keep would have saved, never a corrupt picture.
[[nodiscard]] auto IsMpegPositionStart(std::span<const uint8_t> payload) noexcept -> bool {
    const auto zeros = static_cast<size_t>(
        std::ranges::find_if(payload, [](uint8_t byte) -> bool { return byte != 0; }) - payload.begin());
    if (zeros < 2 || payload.size() - zeros < 2 || payload[zeros] != 0x01) {
        return false;
    }
    const uint8_t code = payload[zeros + 1];
    return code == 0x00 || code == 0xB3 || code == 0xB7 || code == 0xB8;
}

} // namespace

auto cVaapiDecoder::EnqueueData(const uint8_t *data, size_t size, int64_t pts) -> void {
    if (!data || size == 0 || stopping.load(std::memory_order_relaxed)) {
        return;
    }
    if (pts != AV_NOPTS_VALUE) {
        // Before the codec/parser gates below: this is what the stream delivered, not what decoded.
        lastEnqueuedPts.store(pts, std::memory_order_relaxed);
    }

    // parserMutex only: av_parser_parse2() reads just codecCtx's codec_id (set at open), so this runs concurrently
    // with the decode thread's codecMutex work; whoever replaces or flushes codec state takes both.
    const cMutexLock parseLock(&parserMutex);

    if (!codecCtx || !parserCtx) {
        return;
    }

    if (parserHeadKept) [[unlikely]] {
        parserHeadKept = false;
        // New data carries a PTS or opens with a header of its own; a cut picture's continuation has neither.
        if (pts != AV_NOPTS_VALUE || IsMpegPositionStart({data, size})) {
            RecreateParser(); // the kept head belongs to nothing that follows
            if (!parserCtx) [[unlikely]] {
                return; // re-init failed (logged): bail like the gate above until the next codec open
            }
        } else {
            dsyslog("vaapivideo/decoder: Clear() cut the first picture -- the stream continues it, kept");
        }
    }

    // pts is valid only for the first segment of each AU; the parser propagates it internally.
    if (size > static_cast<size_t>(INT_MAX)) [[unlikely]] {
        return;
    }
    const uint8_t *parseData = PadParserInput(parserInput, {data, size}).data();
    int parseSize = static_cast<int>(size);
    int64_t currentPts = pts;

    while (parseSize > 0) {
        uint8_t *parsedData = nullptr;
        int parsedSize = 0;

        const int parsed = av_parser_parse2(parserCtx.get(), codecCtx.get(), &parsedData, &parsedSize, parseData,
                                            parseSize, currentPts, AV_NOPTS_VALUE, 0);

        if (parsed < 0) [[unlikely]] {
            break;
        }

        // No progress (typical at MPEG-2 PES boundaries); break to avoid infinite loop.
        if (parsed == 0 && parsedSize == 0) {
            break;
        }

        parseData += parsed;
        parseSize -= parsed;
        currentPts = AV_NOPTS_VALUE;

        if (parsedSize > 0) {
            EnqueueParsedAu({parsedData, static_cast<size_t>(parsedSize)}, QueueDepth::Bounded);
        }
    }

    // No drain here: the parser withholds the last AU until the next start code, and a per-call drain would split
    // multi-PES I-frames. FlushParser() drains once all PES chunks are in.
}

auto cVaapiDecoder::EnqueuePacket(const AVPacket *packet) -> void {
    // Container demuxers (av_read_frame) yield whole AUs: no parser, same trick/queue-depth policy as EnqueueData().
    if (!packet || stopping.load(std::memory_order_relaxed)) {
        return;
    }
    if (packet->pts != AV_NOPTS_VALUE) {
        lastEnqueuedPts.store(packet->pts, std::memory_order_relaxed); // feed position; see EnqueueData
    }

    // parserMutex, not codecMutex, guards the codecCtx check, as in EnqueueData(). The decode thread holds codecMutex
    // for a packet's whole decode + filter pass (~20 ms at interlaced 4K50): behind it, the single demux cursor would
    // submit one video packet per decoded frame, the reserve would never build a read-ahead cushion, and the decoder
    // would starve. Whoever replaces codecCtx takes both mutexes; parserMutex -> packetMutex (PushPacketToQueue())
    // keeps the lock order.
    const cMutexLock parseLock(&parserMutex);
    if (!codecCtx) {
        return;
    }

    // FF keeps keyframes only; the demuxer's AV_PKT_FLAG_KEY stands in for the parser verdict of the PES path.
    if (trickSpeed.load(std::memory_order_acquire) != 0 && isTrickFastForward.load(std::memory_order_relaxed) &&
        (packet->flags & AV_PKT_FLAG_KEY) == 0) {
        return;
    }

    AVPacket *pkt = av_packet_clone(packet);
    if (!pkt) [[unlikely]] {
        return;
    }
    (void)PushPacketToQueue(pkt, QueueDepth::Bounded);
}

[[nodiscard]] auto cVaapiDecoder::GetQueueSize() const -> size_t {
    const cMutexLock lock(&packetMutex);
    return packetQueue.size();
}

[[nodiscard]] auto cVaapiDecoder::IsQueueEmpty() const -> bool {
    const cMutexLock lock(&packetMutex);
    return packetQueue.empty();
}

[[nodiscard]] auto cVaapiDecoder::IsQueueFull() const -> bool {
    const cMutexLock lock(&packetMutex);
    return packetQueue.size() >= DECODER_QUEUE_CAPACITY;
}

// ============================================================================
// === FLUSH / DRAIN ===
// ============================================================================

auto cVaapiDecoder::Clear() -> void {
    // Content boundary (channel switch, playlist advance, mediaplayer close): the new pipeline may have a different
    // GPU-vs-audio offset, so the EMA warms up from scratch and no seek hint survives.
    FlushPipeline(/*forSeek=*/false);
}

auto cVaapiDecoder::ClearQueue() -> void {
    const cMutexLock lock(&packetMutex);
    packetQueueGeneration.fetch_add(1, std::memory_order_relaxed);
    while (!packetQueue.empty()) {
        const std::unique_ptr<AVPacket, FreeAVPacket> dropped{packetQueue.front()};
        packetQueue.pop();
    }
    packetCondition.Broadcast();
}

auto cVaapiDecoder::FlushForSeek() -> void {
    // Same stream and pipeline: keep the graph unless it has an fps filter, and carry the converged smoothedDelta
    // across as a fast-start hint (the GPU-vs-audio offset belongs to the pipeline, not to the position).
    FlushPipeline(/*forSeek=*/true);
}

auto cVaapiDecoder::FlushParser() -> void {
    // Still-picture / Goto(Still): the parser withholds the last AU until a start code follows.
    // NULL-input flush surfaces the single I-frame immediately.
    const cMutexLock parseLock(&parserMutex);
    FlushParserLocked();
}

auto cVaapiDecoder::ReleasePendingAccessUnit() -> void {
    const cMutexLock parseLock(&parserMutex);
    if (!codecCtx || !parserCtx || currentCodecId == AV_CODEC_ID_NONE) {
        return;
    }
    FlushParserLocked();
    // The fresh parser reports key_frame=0 until the next in-band SPS/PPS, which only trick-play filtering and the
    // starvation diagnostics read: neither matters in the windows this serves (live start, EOS).
    RecreateParser();
}

auto cVaapiDecoder::RequestCodecDrain() -> void {
    codecDrainPending.store(true, std::memory_order_release);
    // Wake the decode thread, parked on packetCondition when the queue is empty: a still picture needs the drain
    // now, not on the fallback tick. packetMutex is innermost, so taking it alone is safe.
    const cMutexLock lock(&packetMutex);
    packetCondition.Broadcast();
}

// ============================================================================
// === PLAYBACK CONTROL ===
// ============================================================================

auto cVaapiDecoder::NotifyAudioChange() -> void {
    // The audio clock is NOPTS for ~100-500 ms while the new pipeline primes: freerun shows the next frame at once,
    // catch-up realigns once the clock re-anchors.
    freerunFrames.store(DECODER_SYNC_FREERUN_FRAMES, std::memory_order_relaxed);
    syncLogPending.store(true, std::memory_order_relaxed);
    WakePresenter(); // the present thread consumes freerunFrames
}

auto cVaapiDecoder::RequestFilterRebuild() -> void {
    // Timestamps before flag: the consumer's acquire load of the flag makes them visible, so a set
    // flag never pairs with a stale window. CAS: only the first request of a burst arms the hard
    // deadline (two racing callers -- ScaleVideo/main, ZOOM/SVDRP -- must not both claim it).
    const uint64_t nowMs = cTimeMs::Now();
    filterRebuildLastRequestMs.store(nowMs, std::memory_order_relaxed);
    uint64_t noBurst = 0;
    filterRebuildFirstRequestMs.compare_exchange_strong(noBurst, nowMs, std::memory_order_relaxed);
    filterRebuildPending.store(true, std::memory_order_release);
}

auto cVaapiDecoder::SetDevicePaused(bool paused) noexcept -> void {
    devicePaused.store(paused, std::memory_order_release);
    WakePresenter(); // observed within one present iteration, not after the fallback wait
}

auto cVaapiDecoder::SetLiveMode(bool live) -> void { liveMode.store(live, std::memory_order_relaxed); }

auto cVaapiDecoder::SetStillPictureMode(bool mode) -> void { stillPictureMode.store(mode, std::memory_order_release); }

// ============================================================================
// === TRICK PLAY ===
// ============================================================================

[[nodiscard]] auto cVaapiDecoder::IsReadyForNextTrickFrame() const noexcept -> bool {
    if (trickSpeed.load(std::memory_order_relaxed) == 0) {
        return true;
    }
    const uint64_t dueTime = nextTrickFrameDue.load(std::memory_order_relaxed);
    return cTimeMs::Now() >= dueTime;
}

auto cVaapiDecoder::RequestTrickExit() -> void {
    // One-frame cancellation grace: VDR fires Play() as the middle leg of REW->PLAY->REW, so a SetTrickSpeed()
    // within a frame period supersedes this. After it the present thread resolves the exit whatever the queue holds
    // (PerformTrickExit()), so FF cannot hang on a keyframe the FF gate would first have to admit.
    const auto graceMs = static_cast<uint64_t>(std::max(1, outputFrameDurationMs.load(std::memory_order_relaxed)));
    deferredTrickExitDueMs.store(cTimeMs::Now() + graceMs, std::memory_order_relaxed);
    deferredTrickExitPending.store(true, std::memory_order_release);
    WakePresenter(); // the present thread resolves the exit; wake it so its wait honors the grace deadline
}

namespace {

/// Slowdown of a slow REVERSE speed: 24/48/63 -> 2/4/8. The /8 level reaches us clamped to 63, which a plain
/// division would read as /5, so the clamp maps to the slowest notch, the one next to normal speed.
[[nodiscard]] constexpr auto SlowReverseSlowdown(int speed) noexcept -> uint64_t {
    if (speed >= VDR_MAX_VIDEO_SLOWMOTION) {
        return static_cast<uint64_t>(-VDR_SPEEDS.at(VDR_NORMAL_SPEED - 1));
    }
    return std::max<uint64_t>(1, static_cast<uint64_t>(std::max(0, speed)) / VDR_SPEED_MULT);
}
static_assert(SlowReverseSlowdown(24) == 2 && SlowReverseSlowdown(48) == 4 && SlowReverseSlowdown(63) == 8);

} // namespace

auto cVaapiDecoder::SetTrickSpeed(int speed, bool forward, bool fast) -> void {
    // speed=0: normal. fast: FF/REW (speed>=6->2x, >=3->4x, else 8x). !fast: slow motion at 1/speed.
    deferredTrickExitPending.store(false, std::memory_order_relaxed); // supersedes any pending deferred trick-exit
    deferredTrickExitDueMs.store(0, std::memory_order_relaxed);

    // Tell the display before the codec/filter teardown below: that can hold vaDriverMutex for several VSyncs, and
    // the display would count the empty queue as underruns. speed == 0 clears the flag at the end instead, once the
    // new pacing state is published.
    if (display && speed != 0) {
        display->SetTrickActive(true);
    }

    // Derived purely from the arguments, so it needs no view of the old state.
    const bool newFastForward = forward && fast;
    const bool newReverse = !forward;

    // The old state is snapshotted under codecMutex -> parserMutex below, not here: PerformTrickExit() publishes the
    // same tuple under those locks with trickSpeed last, so a lock-free read can pair a pre-exit speed with post-exit
    // flags (acquire orders the loads but makes no group of them atomic). A torn snapshot misjudges
    // generationBoundary, exactly on the REW->PLAY->REW handoff that arms the deferred exit.
    int previousSpeed = 0;
    bool generationBoundary = false;
    bool needsFlush = false;
    bool pacingChanged = false;

    // Fast (FF/REW) holds derive from PTS via trickMultiplier; both slow directions pace on content in
    // GetTrickHoldMs(), so only their fallbacks are set here.
    uint64_t newMultiplier = 0;
    uint64_t newHoldMs = 0;
    if (speed > 0 && !forward && !fast) {
        newHoldMs = SlowReverseSlowdown(speed) * DECODER_TRICK_REVERSE_STEP_MS; // VDR's nominal stride at 1/speed
    }
    // Slow forward keeps 0: its fallback is one output frame of the running graph (GetTrickHoldMs).
    if (fast && speed > 0) {
        if (speed >= 6) {
            newMultiplier = 2;
        } else if (speed >= 3) {
            newMultiplier = 4;
        } else {
            newMultiplier = 8;
        }
        newHoldMs = DECODER_TRICK_HOLD_DEFAULT_MS;
    }

    {
        // Both locks, as in Clear(): codec flush and parser recreate must not race an EnqueueData() parse.
        const cMutexLock decodeLock(&codecMutex);
        const cMutexLock parseLock(&parserMutex);

        // A generation boundary is entry/exit (0 <-> N) or a change of the FF/reverse mode; an in-mode speed change
        // is not. pacingChanged also covers fast <-> slow REW (same direction, other hold model); it gates the log
        // line, as pmNone and StillPicture call SetTrickSpeed(0) on every zap and mark jump.
        previousSpeed = trickSpeed.load(std::memory_order_acquire);
        const bool oldFastForward = isTrickFastForward.load(std::memory_order_relaxed);
        const bool oldReverse = isTrickReverse.load(std::memory_order_relaxed);
        const uint64_t oldMultiplier = trickMultiplier.load(std::memory_order_relaxed);
        const uint64_t oldHoldMs = trickHoldMs.load(std::memory_order_relaxed);
        generationBoundary = (previousSpeed == 0) != (speed == 0) ||
                             (speed != 0 && (oldFastForward != newFastForward || oldReverse != newReverse));
        pacingChanged =
            speed != previousSpeed || generationBoundary || newMultiplier != oldMultiplier || newHoldMs != oldHoldMs;

        // VDR skips DeviceClear() on trick entry, and the FF/REW/slow-reverse feeds are non-contiguous: stale partial
        // NALs of the previous generation would corrupt the parser, so flush on the boundary into those modes. An
        // in-mode speed change keeps the feed structure; a flush there would drop the buffered trick frames and
        // rebuild an identical graph, a visible stutter per key press.
        needsFlush = generationBoundary && (speed > 0) && (fast || !forward);

        if (needsFlush) {
            FlushForTrickBoundary();
        } else if (generationBoundary && speed == 0) {
            // Exit to normal play: the codec stream stays contiguous (no flush), but a light trick chain must
            // give way to the full one. Slow-forward entry keeps its graph: a reset would drop the pictures a
            // temporal deinterlacer or fps filter still holds, and at 1/speed the full chain is cheap.
            RetireTrickGraph();
        }

        // All of it is published under parserMutex, so a concurrent EnqueueData() never filters against a stale
        // trickSpeed right after the flush; flags before the trickSpeed release-store, so an acquire reader that sees
        // the new speed sees a consistent mode and direction.
        trickAwaitSecondField = false; // forget a pending PAFF field pair
        isTrickFastForward.store(newFastForward, std::memory_order_relaxed);
        isTrickReverse.store(newReverse, std::memory_order_relaxed);
        prevTrickPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
        trickMultiplier.store(newMultiplier, std::memory_order_relaxed);
        trickHoldMs.store(newHoldMs, std::memory_order_relaxed);
        nextTrickFrameDue.store(cTimeMs::Now(), std::memory_order_relaxed); // no initial hold

        // Generation boundary: purge the decoded reserve (clearEpoch + deferred flush), as the seeking modes restart
        // elsewhere and after an exit audio resumes at the player's read position, ahead of the reserve. Slow-forward
        // entry keeps it: VDR enters from a pause without Clear() and reads on where it stopped, so nobody resends
        // it. Epoch before NOPTS (Clear-race guard).
        const bool slowForwardEntry = previousSpeed == 0 && speed > 0 && forward && !fast;
        if (generationBoundary && !slowForwardEntry) {
            clearEpoch.fetch_add(1, std::memory_order_release);
            lastPts.store(AV_NOPTS_VALUE, std::memory_order_release);
            jitterFlushRequest.store(1, std::memory_order_release);
            if (speed == 0) {
                freerunFrames.store(DECODER_SYNC_FREERUN_FRAMES, std::memory_order_relaxed);
            }
            syncLogPending.store(true, std::memory_order_relaxed);
        }

        trickSpeed.store(speed, std::memory_order_release);
    }

    // Outside the locks: dsyslog does I/O and both mutexes gate the decode path.
    if (pacingChanged) {
        dsyslog("vaapivideo/decoder: SetTrickSpeed %d -> %d forward=%d fast=%d needsFlush=%d mult=%llu hold=%llums",
                previousSpeed, speed, forward, fast, needsFlush, static_cast<unsigned long long>(newMultiplier),
                static_cast<unsigned long long>(newHoldMs));
    }

    // speed == 0: clear the display's trick flag now that the pacing state is published.
    if (display && speed == 0) {
        display->SetTrickActive(false);
    }

    // Wake the presenter so it observes the clearEpoch bump (stale-frame purge) and the new pacing.
    WakePresenter();
}

[[nodiscard]] auto cVaapiDecoder::TakeTrickStep(int64_t pts, int64_t prevPts) -> bool {
    // prevTrickPts belongs to the present thread's SubmitTrickFrame(); this runs on the feed thread, hence the
    // caller's prevPts. Acquire first, like every lock-free reader of the pacing flags: SetTrickSpeed()'s
    // release-store of trickSpeed publishes them, so the relaxed loads below match the speed seen here.
    const int speed = trickSpeed.load(std::memory_order_acquire);
    if (speed == 0) [[unlikely]] {
        return true; // decoder already left trick (deferred exit resolved); nothing to pace
    }
    if (!IsReadyForNextTrickFrame()) {
        return false;
    }
    // Content pacing (GetTrickHoldMs): an audio step carries ~85 ms, which a per-step hold would ignore.
    nextTrickFrameDue.store(cTimeMs::Now() + GetTrickHoldMs(pts, prevPts), std::memory_order_relaxed);
    return true;
}

// ============================================================================
// === STREAM INFO ===
// ============================================================================

[[nodiscard]] auto cVaapiDecoder::GetLastPts() const noexcept -> int64_t {
    return lastPts.load(std::memory_order_acquire);
}

[[nodiscard]] auto cVaapiDecoder::GetStreamAspect() const -> double {
    const cMutexLock lock(&codecMutex);
    if (!codecCtx || codecCtx->width == 0 || codecCtx->height == 0) [[unlikely]] {
        return 0.0;
    }
    const int sarNum = codecCtx->sample_aspect_ratio.num > 0 ? codecCtx->sample_aspect_ratio.num : 1;
    const int sarDen = codecCtx->sample_aspect_ratio.den > 0 ? codecCtx->sample_aspect_ratio.den : 1;
    const int height = codecCtx->height * (fieldPictures ? 2 : 1);
    return (static_cast<double>(codecCtx->width) * sarNum) / (static_cast<double>(height) * sarDen);
}

[[nodiscard]] auto cVaapiDecoder::GetStreamHeight() const -> int {
    const cMutexLock lock(&codecMutex);
    if (!codecCtx) {
        return 0;
    }
    return codecCtx->height * (fieldPictures ? 2 : 1);
}

[[nodiscard]] auto cVaapiDecoder::GetStreamWidth() const -> int {
    const cMutexLock lock(&codecMutex);
    return codecCtx ? codecCtx->width : 0;
}

// ============================================================================
// === DIAGNOSTICS ===
// ============================================================================

auto cVaapiDecoder::ArmStartTrace(uint64_t epochMs) noexcept -> void {
    tracePacketsSent.store(0, std::memory_order_relaxed);
    startTrace.Arm(epochMs, TRACE_DECODED | TRACE_PRESENTED | TRACE_PACED);
}

auto cVaapiDecoder::DisarmStartTrace() noexcept -> void { startTrace.Disarm(); }

auto cVaapiDecoder::NoteAudioPts(int64_t audioPts) noexcept -> void {
    // Both operands are ingress positions in the same multiplex, read as the audio AU arrives, so no queue, jitter
    // buffer, ALSA tail or latency knob enters the figure: it is the broadcaster's interleave, which buffers absorb
    // but never change.
    const int64_t videoPts = lastEnqueuedPts.load(std::memory_order_relaxed);
    if (audioPts == AV_NOPTS_VALUE || videoPts == AV_NOPTS_VALUE) [[unlikely]] {
        return;
    }
    streamAvSkew.store(videoPts - audioPts, std::memory_order_relaxed);
}

// ============================================================================
// === cThread OVERRIDES ===
// ============================================================================

auto cVaapiDecoder::Action() -> void {
    std::vector<std::unique_ptr<VaapiFrame>> pendingFrames;
    int trickEmptyDecodes{0};        ///< Consecutive reverse-trick packets that yielded no frame; arms force-drain.
    cTimeMs jitterOverflowLogGate;   ///< Rate-limits the per-iter "handoff overflow" syslog spam.
    size_t jitterOverflowSinceLog{}; ///< Sum of frames dropped since the last overflow log line.

    // Stamp the frames a producing op appended ([firstIndex, size)) with the epoch the caller read while holding
    // codecMutex, under which every clearEpoch bump happens: a flush between two producing ops then cannot give the
    // later op's post-flush frames a stale epoch.
    const auto stampProducedEpoch = [](std::vector<std::unique_ptr<VaapiFrame>> &frames, size_t firstIndex,
                                       uint64_t epoch) -> void {
        for (size_t index = firstIndex; index < frames.size(); ++index) {
            frames.at(index)->producedEpoch = epoch;
        }
    };

    while (!stopping.load(std::memory_order_acquire)) {
        // Every iteration, idle waits included, so the device ticks even on a scrambled channel without PES. No
        // decoder lock is held here.
        if (loopTickCallback) {
            loopTickCallback();
        }

        // Handoff backpressure: while the present thread has not drained the reserve below the cap (in a hard-ahead
        // sleep, say), stop decoding ahead instead of overflowing the handoff; packetQueue then fills and the
        // upstream gates (IsQueueFull(), AUDIO_QUEUE_HIGHWATER) throttle the feed. The wait holds only handoffMutex
        // (near-leaf), so Clear()/EnqueueData() never block on it.
        //
        // Trick play caps the depth at DECODER_TRICK_QUEUE_CAPACITY: its pacing runs on the present thread
        // (SubmitTrickFrame()), so without the cap the decode thread would drain packetQueue into the handoff far
        // faster than the pacer consumes it, and the device's IsReadyForNextTrickFrame() gate would no longer
        // throttle the feed (over-buffering, wrong speed, overflow drops).
        const bool inTrick = trickSpeed.load(std::memory_order_acquire) != 0;
        const size_t handoffCap = inTrick ? DECODER_TRICK_QUEUE_CAPACITY : DECODER_RESERVE_CAPACITY;
        // Room for the whole batch this iteration may push, not just one frame. Trick play pushes single
        // frames. A drain requested after this sample can still overshoot once.
        size_t batchMax = 1;
        if (!inTrick) {
            batchMax = codecDrainPending.load(std::memory_order_acquire) ? DECODER_EOS_FLUSH_MAX_FRAMES
                                                                         : DECODER_OUTPUT_BATCH_MAX_FRAMES;
        }
        {
            const cMutexLock hl(&handoffMutex);
            // Bound the total reserve (publishedDecodedReserveSize): the present thread splices handoffQueue into
            // jitterBuf, so handoffQueue alone would let jitterBuf grow under a due-gate hold until the consumer guard
            // drops frames. Not in trick mode: the handoffQueue check bounds it there, and the published total lags one
            // (long) present iteration, which would stall fast FF/REW. Every handoffNotFull broadcast holds
            // handoffMutex, under which this predicate re-checks, so no wakeup is lost.
            while (
                (handoffQueue.size() + batchMax > handoffCap ||
                 (!inTrick && publishedDecodedReserveSize.load(std::memory_order_relaxed) + batchMax > handoffCap)) &&
                !stopping.load(std::memory_order_acquire)) {
                handoffNotFull.TimedWait(handoffMutex, DECODER_IDLE_WAIT_MS);
            }
        }
        if (stopping.load(std::memory_order_acquire)) {
            break;
        }

        std::unique_ptr<AVPacket, FreeAVPacket> queuedPacket;
        uint64_t packetGeneration = 0;

        // Every enqueue and RequestCodecDrain() broadcasts under packetMutex, which this check holds, so no arrival
        // is missed. codecDrainPending is in the predicate because it is stored outside the mutex: a request that
        // landed before the lock already fired its broadcast, and the drain would sleep out the timeout, which
        // otherwise only paces loopTickCallback.
        {
            const cMutexLock lock(&packetMutex);
            if (packetQueue.empty() && !codecDrainPending.load(std::memory_order_acquire) &&
                !stopping.load(std::memory_order_acquire)) {
                packetCondition.TimedWait(packetMutex, DECODER_IDLE_WAIT_MS);
            }

            if (stopping.load(std::memory_order_acquire)) {
                break;
            }

            // Mode change: the display rejects frames sized for the outgoing mode; wait for the new geometry.
            if (display && display->IsModeChangePending()) [[unlikely]] {
                packetCondition.TimedWait(packetMutex, 5);
                continue;
            }

            if (!packetQueue.empty()) {
                packetGeneration = packetQueueGeneration.load(std::memory_order_relaxed);
                queuedPacket.reset(packetQueue.front());
                packetQueue.pop();
            }
        }

        // --- Decode ---
        pendingFrames.clear();
        bool drainedCodecAtEof = false;

        // codecMutex covers the decode only, released before the handoff push so Clear()/SetTrickSpeed() do not stall
        // behind it; producedEpoch is read inside it (see stampProducedEpoch).
        if (queuedPacket && !stopping.load(std::memory_order_acquire)) {
            const cMutexLock decodeLock(&codecMutex);
            // Flushed since the pop: the old packet would decode into the fresh codec under the new epoch.
            if (packetGeneration != packetQueueGeneration.load(std::memory_order_relaxed)) {
                trickEmptyDecodes = 0;
                continue;
            }
            if (codecCtx) {
                const uint64_t producedEpoch = clearEpoch.load(std::memory_order_acquire);
                const size_t firstProducedIndex = pendingFrames.size();
                DecodeOnePacket(queuedPacket.get(), pendingFrames);
                stampProducedEpoch(pendingFrames, firstProducedIndex, producedEpoch);
            }
        }
        // Trick reverse: H.264 holds IDRs in the reorder buffer until later input pushes them out. Reverse-ordered
        // isolated IDRs never fill it, so no frame reaches SubmitTrickFrame() to advance nextTrickFrameDue, and
        // dvbplayer race-feeds past the recording start. Force-drain to surface the held IDR, through the graph too
        // when it holds frames (FlushReverseTrickStep()). A fallback deadline covers a step without a frame (corrupt
        // packet), so VDR's gate still throttles. Reverse only: in forward trick, 1 packet -> 0 frames is routine
        // B-frame reordering, and a drain there would flush the codec's references mid-GOP. Two consecutive empty
        // decodes: PAFF reverse outputs nothing for field 1 and a frame on field 2; a drain after field 1 would
        // discard the pair.
        const bool reverseTrick =
            trickSpeed.load(std::memory_order_acquire) != 0 && isTrickReverse.load(std::memory_order_relaxed);
        if (queuedPacket && reverseTrick) {
            trickEmptyDecodes = pendingFrames.empty() ? trickEmptyDecodes + 1 : 0;
        } else {
            trickEmptyDecodes = 0;
        }
        if (queuedPacket && reverseTrick && pendingFrames.empty() && trickEmptyDecodes >= 2) {
            const cMutexLock decodeLock(&codecMutex);
            if (packetGeneration != packetQueueGeneration.load(std::memory_order_relaxed)) {
                trickEmptyDecodes = 0; // flushed meanwhile: nothing of this step is left to drain
                continue;
            }
            if (codecCtx) {
                const uint64_t producedEpoch = clearEpoch.load(std::memory_order_acquire);
                const size_t firstProducedIndex = pendingFrames.size();
                FlushReverseTrickStep(pendingFrames); // takes vaDriverMutex internally only where needed
                stampProducedEpoch(pendingFrames, firstProducedIndex, producedEpoch);
            }
            if (pendingFrames.empty()) {
                const uint64_t holdMs = trickHoldMs.load(std::memory_order_relaxed);
                nextTrickFrameDue.store(cTimeMs::Now() + holdMs, std::memory_order_relaxed);
            }
            trickEmptyDecodes = 0; // codec was just flushed; restart the consecutive-empty counter
        }

        // --- Codec drain (still picture, EOS) ---
        // Only with the queue empty: EOS between a PAFF pair's packets keeps the top field alone, which is
        // discarded -> frozen 1080i still. Claimed under codecMutex (a Clear() between claim and drain would
        // flush the next stream and drop its still flag) and packetMutex (empty check and claim in one step).
        if (codecDrainPending.load(std::memory_order_acquire)) {
            const cMutexLock decodeLock(&codecMutex);
            {
                const cMutexLock queueLock(&packetMutex);
                if (packetQueue.empty() && codecDrainPending.load(std::memory_order_acquire)) {
                    // Active first: IsCodecDrainPending() must not read both clear while the tail is in flight.
                    codecDrainActive.store(true, std::memory_order_release);
                    codecDrainPending.store(false, std::memory_order_release);
                    drainedCodecAtEof = true;
                }
            }
            if (drainedCodecAtEof) {
                const uint64_t producedEpoch = clearEpoch.load(std::memory_order_acquire);
                const size_t firstProducedIndex = pendingFrames.size();
                DrainCodecAtEos(pendingFrames);
                FlushFilterChain(pendingFrames, /*compactRebuild=*/false);

                // Exit still mode: next packet rebuilds the graph with full temporal filters.
                stillPictureMode.store(false, std::memory_order_release);
                stampProducedEpoch(pendingFrames, firstProducedIndex, producedEpoch);
                tsyslog("vaapivideo/decoder: codec drain -- %zu frame(s) flushed from the reorder buffer and the chain",
                        pendingFrames.size() - firstProducedIndex);
            }
        }

        // --- Hand off to the presentation thread ---
        // Each frame carries the epoch it was produced under, so the presenter's splice discards what a racing flush
        // superseded; no recheck here. handoffMutex is near-leaf, so this never blocks Clear()/EnqueueData().
        if (!pendingFrames.empty()) {
            const cMutexLock hl(&handoffMutex);
            size_t retainedNewFrames = pendingFrames.size();
            for (auto &frame : pendingFrames) {
                handoffQueue.push_back(std::move(frame));
            }
            // Safety net only (the backpressure wait already bounds the producer): drop oldest if a wedged presenter
            // let the handoff pass the cap, so memory stays bounded.
            if (handoffQueue.size() > DECODER_RESERVE_CAPACITY) [[unlikely]] {
                const size_t dropCount = handoffQueue.size() - DECODER_RESERVE_CAPACITY;
                // Worst case for the count below: assume the drops reach the just-pushed frames.
                retainedNewFrames = (dropCount >= retainedNewFrames) ? 0 : retainedNewFrames - dropCount;
                for (size_t i = 0; i < dropCount; ++i) {
                    handoffQueue.pop_front();
                }
                jitterOverflowSinceLog += dropCount;
                if (jitterOverflowLogGate.Elapsed() >= 500) {
                    dsyslog("vaapivideo/decoder: handoff overflow -- dropped %zu frame(s), cap=%zu",
                            jitterOverflowSinceLog, DECODER_RESERVE_CAPACITY);
                    jitterOverflowSinceLog = 0;
                    jitterOverflowLogGate.Set();
                }
            }
            // Count the batch now (under handoffMutex; an over-count is safe): the present thread may sit in a VSync
            // wait, and neither backpressure nor an EOS poll may read its stale total.
            if (retainedNewFrames > 0) {
                publishedDecodedReserveSize.fetch_add(retainedNewFrames, std::memory_order_relaxed);
            }
            handoffCondition.Broadcast();
        }
        pendingFrames.clear();
        if (drainedCodecAtEof) {
            codecDrainActive.store(false, std::memory_order_release); // the tail is in the reserve count now
        }
    }

    hasExited.store(true, std::memory_order_release);
}

// ============================================================================
// === PRESENTATION THREAD ===
// ============================================================================

auto cVaapiDecoder::GetPresentWakeThreshold90k() const noexcept -> int64_t {
    // Half a refresh period each way picks the vblank nearest the frame; half a frame would allow a whole vblank
    // early where frames outlast it (25p on 50 Hz).
    if (const uint32_t milliHz = display ? display->GetOutputRefreshMilliHz() : 0; milliHz != 0) {
        return (PTS_TICKS_PER_MS * 1'000'000) / (2 * static_cast<int64_t>(milliHz));
    }
    return static_cast<int64_t>(outputFrameDurationMs.load(std::memory_order_relaxed)) * PTS_TICKS_PER_MS / 2;
}

auto cVaapiDecoder::IsPresentEpochStale() const noexcept -> bool {
    return clearEpoch.load(std::memory_order_acquire) != presentEpoch;
}

auto cVaapiDecoder::PerformJitterFlush(uint64_t &lastDrainMs, bool preserveSeekHint) noexcept -> void {
    // FlushForSeek() keeps the converged offset as a fast-start hint (catch-up exit target and EMA seed, saving the
    // ~50-frame warmup): the GPU-vs-audio offset (decode + VPP + KMS queue latency vs ALSA hw_ptr) belongs to the
    // pipeline, not to the position. A plain Clear() drops it: other content can have other decode latency.
    //
    // The source is stableDelta90k while fresh: the soft-/hard-ahead path applies a predictive `-=` to smoothedDelta
    // after each sleep, so a seek inside the recovery window (~3 s on low-fps content) would take a transient low as
    // the hint. Without a correction since, smoothedDelta itself is clean.
    //
    // An invalid EMA keeps the stored hint: in a rapid seek burst, flush N+1 can come before any frame reseeded the
    // EMA that flush N reset, while flush N's hint is still current. Overwriting it with NOPTS would send the next
    // catch-up to the cold-start +halfFrame target.
    if (preserveSeekHint) {
        if (smoothedDeltaValid) {
            // stableDelta90k counts only while younger than DECODER_SYNC_HINT_AGE_MAX_MS: an older snapshot comes from
            // another operating point, and smoothedDelta has been running clean since.
            const uint64_t nowMs = cTimeMs::Now();
            const bool stableHintFresh = stableDelta90k != AV_NOPTS_VALUE && stableDeltaCapturedMs != 0 &&
                                         nowMs - stableDeltaCapturedMs <= DECODER_SYNC_HINT_AGE_MAX_MS;
            const int64_t rawHint90k = stableHintFresh ? stableDelta90k : smoothedDelta90k;
            // Clamp at capture, so catch-up target and EMA seed see one bounded value: a hint above +CORRIDOR would
            // seed an EMA that trips soft-ahead on the very next frame, a double correction.
            seekHintDelta90k =
                std::clamp<int64_t>(rawHint90k, -DECODER_SYNC_CORRIDOR_90K + 1, DECODER_SYNC_CORRIDOR_90K);
        }
        // else: keep seekHintDelta90k, a prior valid hint is still current.
    } else {
        seekHintDelta90k = AV_NOPTS_VALUE;
        // A content boundary also cancels a compact-log request a preceding FlushForSeek() left armed (a Clear()
        // overriding its flush, 2 -> 1, before the rebuild): new content gets the full graph dump.
        filterCompactRebuildPending.store(false, std::memory_order_release);
    }
    ResetSmoothedDelta();
    jitterBuf.clear();
    pendingDrops = 0;
    lastDrainMs = 0;
    // "sinceCatchUp" diagnostic baseline: only meaningful within one playback session.
    lastCatchUpExitMs = 0;
    catchUpLogThisCycle = false;
    // Catch-up log-throttle run state: reset only on a content boundary, whose earlier cycles describe another
    // pipeline. A seek keeps it, so a rapid seek burst counts as one throttled run instead of logging an entry+exit
    // pair per seek on this hot thread (a journal flood that blocks the drain on syslog I/O while the user scrubs).
    if (!preserveSeekHint) {
        lastCatchUpEntryMs = 0;
        suppressedCatchUpCycles = 0;
        suppressedCatchUpDrops = 0;
        suppressedCatchUpWallMs = 0;
        nextCatchUpSummaryMs = 0;
        // Sync-stats counters too: LogSyncStats() resets them only after warmup, so pre-switch counts would show as a
        // phantom drop spike in the new content's first line. A seek keeps them: its catch-up drops belong to it.
        drainMissCount = 0;
        syncDropSinceLog = 0;
        syncSkipSinceLog = 0;
        rawDeltaSumSinceLog90k = 0;
        rawDeltaCountSinceLog = 0;
    }
}

auto cVaapiDecoder::PresentAction() -> void {
    uint64_t noClockBlockedSinceMs{0}; ///< Walltime of the first no-clock hold; 0 = not holding.
    uint64_t lastDrainMs{0};
    uint64_t missGraceUntilMs{0};    ///< Drain-miss suppression deadline; armed by each consumed flush.
    cTimeMs jitterOverflowLogGate;   ///< Rate-limits the "jitterBuf overflow" syslog spam.
    size_t jitterOverflowSinceLog{}; ///< Frames dropped by the runaway guard since the last overflow log.
    cTimeMs futureDropLogGate;       ///< Rate-limits the "head too far in future" drop log (it can fire per frame).
    size_t futureDropSinceLog{};     ///< Future-head frames dropped since the last log line.

    while (!stopping.load(std::memory_order_acquire)) {
        // Consume a deferred flush (single consumer). presentEpoch is read after the exchange, so the splice below
        // uses the freshest epoch and drops a just-superseded batch there, not only at the drain loop's epoch break.
        if (const int flushRequest = jitterFlushRequest.exchange(0, std::memory_order_acquire); flushRequest != 0) {
            PerformJitterFlush(lastDrainMs, /*preserveSeekHint=*/flushRequest == 2);
            noClockBlockedSinceMs = 0;
            missGraceUntilMs = cTimeMs::Now() + DECODER_DRAIN_MISS_GRACE_MS;
        }
        presentEpoch = clearEpoch.load(std::memory_order_acquire);

        // A flush armed after the exchange would have this iteration drain the first new frame with stale EMA/drop
        // state: loop back and consume it first (bounded: back-to-back flushes are user-paced).
        if (jitterFlushRequest.load(std::memory_order_acquire) != 0) {
            continue;
        }

        // Resolve a deferred trick exit here, not frame-driven (the FF keyframe gate can starve this thread of
        // frames), and before the splice, so its clearEpoch bump refreshes presentEpoch and the splice purges the
        // trick-era reserve.
        (void)PerformTrickExit();

        // Splice the handoff into jitterBuf, dropping frames of a superseded (strictly older) epoch. clearEpoch is
        // monotonic, so producedEpoch < presentEpoch is pre-flush material, while producedEpoch > presentEpoch is
        // newer than this iteration's snapshot (a flush after it): keep that, the drain loop's epoch guard
        // re-validates it next iteration. The broadcast resumes a backpressured decode thread.
        {
            const cMutexLock hl(&handoffMutex);
            while (!handoffQueue.empty()) {
                if (handoffQueue.front()->producedEpoch < presentEpoch) {
                    handoffQueue.pop_front(); // superseded: discard
                    continue;
                }
                // jitterBuf full: leave the rest in handoffQueue, so producer backpressure throttles the decode thread
                // instead of the runaway guard dropping decoded frames.
                if (jitterBuf.size() >= DECODER_RESERVE_CAPACITY) {
                    break;
                }
                jitterBuf.push_back(std::move(handoffQueue.front()));
                handoffQueue.pop_front();
            }
            handoffNotFull.Broadcast();
        }

        // Defensive stale purge: older-epoch frames spliced on an earlier iteration go here, without relying on the
        // drain loop's break. Epochs only grow, so they sit at the front; `<`, not `!=`, keeps a newer-than-snapshot
        // frame, as in the splice.
        while (!jitterBuf.empty() && jitterBuf.front()->producedEpoch < presentEpoch) {
            jitterBuf.pop_front();
        }

        // Runaway guard, a backstop to the capped splice: DropStaleJitterFrames() and the due-gate drop only heads
        // behind the clock, so a stuck-but-valid clock with PTS marching ahead would hold the gate closed. Drop
        // oldest to bound GPU surface retention.
        if (jitterBuf.size() > DECODER_RESERVE_CAPACITY) [[unlikely]] {
            const size_t dropCount = jitterBuf.size() - DECODER_RESERVE_CAPACITY;
            for (size_t i = 0; i < dropCount; ++i) {
                jitterBuf.pop_front();
            }
            jitterOverflowSinceLog += dropCount;
            if (jitterOverflowLogGate.Elapsed() >= 500) {
                dsyslog("vaapivideo/decoder: jitterBuf overflow -- dropped %zu frame(s), cap=%zu",
                        jitterOverflowSinceLog, DECODER_RESERVE_CAPACITY);
                jitterOverflowSinceLog = 0;
                jitterOverflowLogGate.Set();
            }
        }

        auto *const ap = audioProcessor.load(std::memory_order_acquire);

        // Bulk-drop catastrophically stale heads (post-seek, long decode stall, trick-exit backlog). Not while
        // paused: every held frame is still to be shown, and a clock-less pause would make them all look
        // stale. Not in trick play: SubmitTrickFrame paces it, and a pin left by the pause a trick started
        // from reads every slow-reverse frame as behind.
        if (ap && !jitterBuf.empty() && !devicePaused.load(std::memory_order_acquire) &&
            trickSpeed.load(std::memory_order_acquire) == 0) {
            DropStaleJitterFrames(ap);
        }

        // Freerun and pendingDrops (soft-behind burst) bypass the due-gate.
        while (!jitterBuf.empty() && !stopping.load(std::memory_order_relaxed)) {
            // A flush raced this iteration: abandon the stale jitterBuf rather than show pre-flush frames or spend the
            // new freerun budget on them; the next iteration's flush empties it.
            if (IsPresentEpochStale()) [[unlikely]] {
                break;
            }
            // Trick frames are paced by SubmitTrickFrame(), not by the audio clock, which goes NOPTS ~1 s into trick
            // play (no audio at trick speeds): the due-gate would hold them in the no-clock window or drop them as
            // future heads.
            const bool inTrick = trickSpeed.load(std::memory_order_acquire) != 0;

            // Presentation hold (Freeze()): the head must not drift against the stopped clock (see SetDevicePaused()).
            // Trick play included: VDR pauses slow motion with a bare Freeze(). The trackers reset, so the pause does
            // not read as a stall or miss spike on resume. A still picture is exempt: the player sent it to be shown.
            const bool stillPicture = jitterBuf.front()->stillPicture;
            if (devicePaused.load(std::memory_order_acquire) && !stillPicture) [[unlikely]] {
                noClockBlockedSinceMs = 0;
                lastDrainMs = 0;
                break;
            }
            // Mode change (~250 ms): the display refuses frames. Hold them, or a clock-less stream (video only)
            // loses them at decode speed and runs fast; with a clock the due-gate drops the late ones.
            if (display && display->IsModeChangePending()) [[unlikely]] {
                lastDrainMs = 0;
                break;
            }
            const bool consumingDrop = pendingDrops > 0;
            const bool canFreerun = freerunFrames.load(std::memory_order_relaxed) > 0;

            // A still picture (a DVD menu's VOBU, often a whole GOP) is submitted unsynced anyway; holding it would
            // only delay its drain.
            if (!inTrick && !consumingDrop && !canFreerun && !stillPicture && ap) {
                // With a valid clock, hold until the head PTS is due. A missing clock (track switch,
                // ALSA reset, video-only stream) falls through to SyncAndSubmitFrame()'s no-clock freerun.
                const int64_t clock = ap->GetClock();
                // Only once audio is queued: none may come (a DVD's silent clip), and a muxed stream's follows
                // its first picture within tens of ms. Timed from then, or a silent lead-in uses up the hold.
                if (clock == AV_NOPTS_VALUE && ap->HasQueuedSinceClear()) {
                    // Audio anchor incoming: hold, so freerun does not submit pre-anchor video at VSync rate and leave
                    // the head far ahead of the clock. After DECODER_NO_CLOCK_HOLD_MS, or once jitterBuf nears the cap
                    // (a fast HW decoder would overflow it), fall through to no-clock submit without resetting
                    // noClockBlockedSinceMs, so a stuck-NOPTS stream does not re-hold and stutter; a flush or a valid
                    // clock re-arms it.
                    const uint64_t nowMs = cTimeMs::Now();
                    if (noClockBlockedSinceMs == 0) {
                        noClockBlockedSinceMs = nowMs;
                    }
                    // As full as the decode thread fills it: it stops a whole batch short of the cap.
                    const bool nearCap = jitterBuf.size() + DECODER_OUTPUT_BATCH_MAX_FRAMES > DECODER_RESERVE_CAPACITY;
                    if (!nearCap && nowMs - noClockBlockedSinceMs < DECODER_NO_CLOCK_HOLD_MS) {
                        break;
                    }
                } else {
                    noClockBlockedSinceMs = 0;
                    const int64_t headPts = jitterBuf.front()->pts;
                    if (clock != AV_NOPTS_VALUE && headPts != AV_NOPTS_VALUE) {
                        // Only into an empty display queue: it drains at the arrival rate, so extra depth (mode
                        // switch, audio-clock jump) would stay as lag the sync never measures. Held here, a late
                        // frame can still be dropped.
                        if (display && display->GetPendingDepth() != 0) {
                            break;
                        }
                        const int64_t dueIn = headPts - clock - GetSyncLatency90k(ap);
                        const int64_t frameDur90k =
                            static_cast<int64_t>(outputFrameDurationMs.load(std::memory_order_relaxed)) *
                            PTS_TICKS_PER_MS;
                        // Over a frame late with a successor at hand: drop it, or a lag inside the corridor would
                        // stay. A frame, not a refresh period: until its successor is due it is the better picture,
                        // and the margin keeps drop and hold apart.
                        if (dueIn < -frameDur90k && jitterBuf.size() > 1) {
                            jitterBuf.pop_front();
                            ++syncDropSinceLog;
                            continue;
                        }
                        // Release the head within the wake threshold (shared with the waitMs sleep below).
                        if (dueIn > GetPresentWakeThreshold90k()) {
                            // More than DECODER_DRAIN_FUTURE_MAX_MS ahead: a real PTS discontinuity, not a startup
                            // offset. Drop it; catch-up handles the residual.
                            if (dueIn > DECODER_DRAIN_FUTURE_MAX_MS * PTS_TICKS_PER_MS) {
                                // Throttled: a discontinuity fires this per frame, which would flood the journal
                                // and block this hot thread on syslog.
                                ++futureDropSinceLog;
                                if (futureDropLogGate.Elapsed() >= 500) {
                                    tsyslog("vaapivideo/decoder: head too far in future (dueIn=%+lldms buf=%zu) -- "
                                            "dropping (%zu since last)",
                                            static_cast<long long>(dueIn / PTS_TICKS_PER_MS), jitterBuf.size(),
                                            futureDropSinceLog);
                                    futureDropSinceLog = 0;
                                    futureDropLogGate.Set();
                                }
                                jitterBuf.pop_front();
                                continue; // re-check new head
                            }
                            // Head ahead of the clock: hold until due, the post-flush freerun frame stays on screen. A
                            // hold outside the corridor zeroes lastDrainMs, so the resume is not flagged as a miss.
                            if (dueIn > DECODER_SYNC_CORRIDOR_90K) {
                                lastDrainMs = 0;
                            }
                            break;
                        }
                    }
                }
            }

            // Not misses: trick holds (10 ms to seconds; lastDrainMs resets so the first post-trick drain is not
            // flagged either), the gap after a sync-correction sleep (sleptInLastSubmit skips exactly one), a
            // still-frame hold resume (lastDrainMs == 0), and the post-flush window before missGraceUntilMs.
            const bool consumedSleep = std::exchange(sleptInLastSubmit, false);
            const uint64_t nowMs = cTimeMs::Now();
            if (!inTrick && !consumedSleep && lastDrainMs > 0 && nowMs >= missGraceUntilMs &&
                static_cast<int>(nowMs - lastDrainMs) > outputFrameDurationMs.load(std::memory_order_relaxed) * 2) {
                ++drainMissCount;
            }
            lastDrainMs = inTrick ? 0 : nowMs;

            auto drainFrame = std::move(jitterBuf.front());
            jitterBuf.pop_front();
            (void)SyncAndSubmitFrame(std::move(drainFrame));
            // Republish per frame, after the submit (no premature 0 for an EOS poll): without a clock one drain runs
            // a whole reserve out at VSync pace, and a stale total would block backpressure and stall the EOS drain.
            // The last frame is published at the end of the iteration.
            if (!jitterBuf.empty()) {
                const cMutexLock hl(&handoffMutex);
                publishedDecodedReserveSize.store(jitterBuf.size() + handoffQueue.size(), std::memory_order_relaxed);
                handoffNotFull.Broadcast();
            }
        }

        // Sleep until the head is due or a handoff/control change wakes us (both broadcast handoffCondition, so the
        // timeouts are fallbacks). waitMs stays in [1, DECODER_IDLE_WAIT_MS]: the cap bounds the reaction to what
        // nothing broadcasts (audio-clock progress, the AV-delay knob), the floor bounds CPU while the head stays
        // due. Never skip the sleep when due: that spins at 100%.
        int waitMs = DECODER_IDLE_WAIT_MS; // jitterBuf empty: park until the next handoff
        if (devicePaused.load(std::memory_order_acquire)) {
            // Freeze() pins GetClock() and the drain holds, so the clock path below would clamp waitMs to 1 and wake
            // at ~1 kHz for the whole pause; SetDevicePaused(false) wakes us anyway.
            waitMs = DECODER_IDLE_WAIT_MS;
        } else if (!jitterBuf.empty() && display && display->IsModeChangePending()) {
            // The modeset's end broadcasts nothing: poll, so the first frame on the new mode is not late.
            waitMs = 5;
        } else if (!jitterBuf.empty()) {
            const bool consumingDrop = pendingDrops > 0;
            const bool canFreerun = freerunFrames.load(std::memory_order_relaxed) > 0;
            if (consumingDrop || canFreerun || !ap) {
                // Near-unreachable: with these flags the drain only stops on an empty jitterBuf or an epoch race,
                // which the next iteration purges.
                waitMs = 1;
            } else {
                const int64_t clock = ap->GetClock();
                const int64_t headPts = jitterBuf.front()->pts;
                if (clock == AV_NOPTS_VALUE || headPts == AV_NOPTS_VALUE) {
                    // A real poll: the clock anchor broadcasts nothing, and first-frame latency after a seek rides on
                    // spotting it. Transient: DECODER_NO_CLOCK_HOLD_MS bounds the hold, then no-clock freerun paces
                    // via the display.
                    waitMs = 18;
                } else if (display && display->GetPendingDepth() != 0) {
                    // Gated: the latency estimate holds for the head only once the queued frame leaves at the
                    // display's next pick, which broadcasts nothing. Wake 1 ms after it (event delivery, cTimeMs
                    // truncation); poll a quarter period without a prediction.
                    if (const std::optional<int64_t> pickIn90k = display->EstimateNextPickDelay90k()) {
                        waitMs = static_cast<int>(*pickIn90k / PTS_TICKS_PER_MS) + 1;
                    } else {
                        waitMs = std::max(1, static_cast<int>(GetPresentWakeThreshold90k() / (2 * PTS_TICKS_PER_MS)));
                    }
                } else {
                    const int64_t dueIn90k = headPts - clock - GetSyncLatency90k(ap);
                    // Sleep the remaining time: the audio clock runs ~1:1 with wall time, so the wake lands at the
                    // release threshold (1 ms once due). The cap limits far-from-due holds (video ahead, up to the
                    // 3 s future-drop bound) to the 10 Hz fallback tick.
                    waitMs = std::clamp(static_cast<int>((dueIn90k - GetPresentWakeThreshold90k()) / PTS_TICKS_PER_MS),
                                        1, DECODER_IDLE_WAIT_MS);
                }
            }
        }

        // Do not sleep past a pending trick-exit deadline (~one frame of grace), so the loop-top PerformTrickExit()
        // fires on time even when no frame wakes us.
        if (deferredTrickExitPending.load(std::memory_order_acquire)) {
            const uint64_t dueMs = deferredTrickExitDueMs.load(std::memory_order_relaxed);
            const uint64_t nowMs = cTimeMs::Now();
            const int exitWaitMs = (dueMs > nowMs) ? std::clamp(static_cast<int>(dueMs - nowMs), 1, 18) : 1;
            waitMs = std::min(waitMs, exitWaitMs);
        }

        // Condvar wait under handoffMutex, so a handoff or control broadcast between the splice and here is never
        // missed. The reserve total is published here, under the same lock.
        {
            const cMutexLock hl(&handoffMutex);
            const size_t decodedReserve = jitterBuf.size() + handoffQueue.size();
            publishedDecodedReserveSize.store(decodedReserve, std::memory_order_relaxed);
            // Wake a backpressured decode thread now that the total is republished: its predicate reads this value,
            // and the splice's broadcast came before the drain lowered it.
            const size_t reserveCap = (trickSpeed.load(std::memory_order_acquire) != 0) ? DECODER_TRICK_QUEUE_CAPACITY
                                                                                        : DECODER_RESERVE_CAPACITY;
            if (decodedReserve < reserveCap) {
                handoffNotFull.Broadcast();
            }
            // Wait also when handoffQueue holds frames the splice cannot take (jitterBuf at the cap under a hold):
            // skipping it would spin at 100% CPU for the whole hold, and nothing moves before this thread drains.
            if ((handoffQueue.empty() || jitterBuf.size() >= DECODER_RESERVE_CAPACITY) &&
                !stopping.load(std::memory_order_acquire)) {
                handoffCondition.TimedWait(handoffMutex, waitMs);
            }
        }
    }

    presentExited.store(true, std::memory_order_release);
}

auto cVaapiDecoder::PublishLastPts(int64_t pts) noexcept -> void {
    // The only writer of a real PTS to lastPts (the flushes store NOPTS). The recheck-undo closes the window of a
    // flush between check and store, in which a stale PTS would clobber the flush's NOPTS and surface via
    // cVaapiDevice::GetSTC().
    if (IsPresentEpochStale()) [[unlikely]] {
        return;
    }
    lastPts.store(pts, std::memory_order_release);
    if (IsPresentEpochStale()) [[unlikely]] {
        lastPts.store(AV_NOPTS_VALUE, std::memory_order_release);
    }
}

[[nodiscard]] auto cVaapiDecoder::SubmitIfCurrent(std::unique_ptr<VaapiFrame> frame) -> bool {
    // Clear-race guard for paths that sleep before the submit: a flush during the sleep leaves the frame in the old
    // epoch.
    if (IsPresentEpochStale()) [[unlikely]] {
        return true;
    }
    return display->SubmitFrame(std::move(frame), DECODER_SUBMIT_TIMEOUT_MS);
}

auto cVaapiDecoder::TracePresent(int64_t pts, const cAudioProcessor *ap, const char *path, bool paced,
                                 int64_t rawDelta90k) noexcept -> void {
    // "presented" = first visible (freerun) frame; "paced" = first frame the clock gate released, from which picture
    // and sound move together. The first frame's clock relation predicts the still-frame hold (positive) or catch-up
    // drops (negative). SubmitIfCurrent()'s guard: a frame a racing flush drops must not spend a one-shot milestone.
    if (IsPresentEpochStale()) [[unlikely]] {
        return;
    }
    if (const int64_t traceMs = startTrace.Fire(TRACE_PRESENTED); traceMs >= 0) [[unlikely]] {
        const int64_t clock = ap ? ap->GetClock() : AV_NOPTS_VALUE;
        if (clock == AV_NOPTS_VALUE || pts == AV_NOPTS_VALUE) {
            tsyslog("vaapivideo/decoder: trace +%lldms first frame presented (%s) pts=%lld -- audio clock not anchored "
                    "yet, buf=%zu",
                    static_cast<long long>(traceMs), path, static_cast<long long>(pts), jitterBuf.size());
        } else {
            const int64_t dueIn90k = pts - clock - GetSyncLatency90k(ap);
            tsyslog("vaapivideo/decoder: trace +%lldms first frame presented (%s) pts=%lld clock=%lld -- video "
                    "%+lldms vs audio: %s, buf=%zu",
                    static_cast<long long>(traceMs), path, static_cast<long long>(pts), static_cast<long long>(clock),
                    static_cast<long long>(dueIn90k / PTS_TICKS_PER_MS),
                    dueIn90k > 0 ? "still-frame hold until the audio clock catches up"
                                 : "behind, catch-up drops until aligned",
                    jitterBuf.size());
        }
    }
    if (paced) {
        if (const int64_t traceMs = startTrace.Fire(TRACE_PACED); traceMs >= 0) [[unlikely]] {
            // av is the multiplex's own interleave (NoteAudioPts()), untouched by buffering; lat and raw are the
            // pipeline's answer to it, vbuf/abuf the cushions that absorb it.
            const int64_t skew90k = streamAvSkew.load(std::memory_order_relaxed);
            const int64_t streamAv90k = (skew90k == AV_NOPTS_VALUE) ? 0 : skew90k;
            const int frameDurMs = std::max(1, outputFrameDurationMs.load(std::memory_order_relaxed));
            tsyslog("vaapivideo/decoder: trace +%lldms A/V locked pts=%lld av=%+lldms lat=%lldms raw=%+lldms buf=%zu "
                    "vbuf=%dms abuf=%dms",
                    static_cast<long long>(traceMs), static_cast<long long>(pts),
                    static_cast<long long>(streamAv90k / PTS_TICKS_PER_MS),
                    static_cast<long long>(GetSyncLatency90k(ap) / PTS_TICKS_PER_MS),
                    static_cast<long long>(rawDelta90k / PTS_TICKS_PER_MS), jitterBuf.size(),
                    static_cast<int>(jitterBuf.size()) * frameDurMs, ap ? ap->GetBufferedMs() : 0);
        }
    }
}

auto cVaapiDecoder::WakePresenter() noexcept -> void {
    const cMutexLock hl(&handoffMutex);
    handoffCondition.Broadcast();
}

// ============================================================================
// === PARSER / PACKET QUEUE ===
// ============================================================================

namespace {

/// The sequence-level headers an MPEG-2 AU opens with, as far as its display size goes.
struct Mpeg2SequenceHeaders {
    size_t extensionsEnd{0};      ///< Offset of the first start code after the sequence extension; 0 = none (MPEG-1)
    unsigned width{0};            ///< Coded size, with the sequence extension's high bits
    unsigned height{0};           ///< Coded height, likewise
    bool displayExtension{false}; ///< A sequence_display_extension follows the sequence header
};

/// A sequence_display_extension giving the coded size as the display size, the default when there is none.
[[nodiscard]] constexpr auto BuildMpeg2DisplayExtension(unsigned width, unsigned height) noexcept
    -> std::array<uint8_t, 9> {
    // Identifier 2, video_format 5 (unspecified), no color description; 14-bit sizes around a marker bit.
    const uint32_t sizes = (width & 0x3FFFU) << 18 | 1U << 17 | (height & 0x3FFFU) << 3;
    return {0x00,
            0x00,
            0x01,
            0xB5,
            0x2A,
            static_cast<uint8_t>(sizes >> 24),
            static_cast<uint8_t>(sizes >> 16),
            static_cast<uint8_t>(sizes >> 8),
            static_cast<uint8_t>(sizes)};
}

/// PAFF: the parser delimited one field of a complementary pair, not a frame.
[[nodiscard]] auto IsFieldPicture(const AVCodecParserContext &parser) noexcept -> bool {
    return parser.picture_structure == AV_PICTURE_STRUCTURE_TOP_FIELD ||
           parser.picture_structure == AV_PICTURE_STRUCTURE_BOTTOM_FIELD;
}

/// True when the AU's FIRST MPEG-1/2 picture header codes an I-picture. Not parserCtx->pict_type: that is
/// the last header in the AU, and a field pair carries two, so an I/P pair would read as P.
[[nodiscard]] auto IsFirstPictureIntra(std::span<const uint8_t> au) noexcept -> bool {
    constexpr std::array<uint8_t, 4> kPictureStartCode{0x00, 0x00, 0x01, 0x00};
    const auto header = static_cast<size_t>(std::ranges::search(au, kPictureStartCode).begin() - au.begin());
    // Start code, then temporal_reference (10 bits) and picture_coding_type (3 bits).
    if (au.size() - header < 6) {
        return false;
    }
    return ((au[header + 5] >> 3) & 0x07) == AV_PICTURE_TYPE_I;
}

/// Scans @p au from its sequence header to the GOP or picture header; all zero when it has none.
[[nodiscard]] auto ParseMpeg2SequenceHeaders(std::span<const uint8_t> au) noexcept -> Mpeg2SequenceHeaders {
    constexpr std::array<uint8_t, 3> kStartCodePrefix{0x00, 0x00, 0x01};
    constexpr size_t kHeaderBytes = 7; // start code + the longest field read below
    Mpeg2SequenceHeaders headers;
    bool inSequence = false;
    bool afterSequenceExtension = false;
    size_t pos = 0;
    while (pos < au.size()) {
        const auto at =
            static_cast<size_t>(std::ranges::search(au.subspan(pos), kStartCodePrefix).begin() - au.begin());
        if (au.size() - at < kHeaderBytes) {
            break;
        }
        const uint8_t code = au[at + 3];
        if (afterSequenceExtension && headers.extensionsEnd == 0) {
            headers.extensionsEnd = at;
        }
        if (code == 0xB3) { // sequence header: horizontal_size (12 bits), vertical_size (12 bits)
            headers.width = static_cast<unsigned>(au[at + 4]) << 4 | static_cast<unsigned>(au[at + 5]) >> 4;
            headers.height = (static_cast<unsigned>(au[at + 5]) & 0x0F) << 8 | au[at + 6];
            inSequence = true;
        } else if (!inSequence) {
            return {};                                     // the AU doesn't open a sequence
        } else if (code == 0xB5 && au[at + 4] >> 4 == 1) { // sequence extension: the sizes' high bits
            headers.width |= ((au[at + 5] & 0x01U) << 1 | au[at + 6] >> 7) << 12;
            headers.height |= ((au[at + 6] >> 5) & 0x03U) << 12;
            afterSequenceExtension = true;
        } else if (code == 0xB5 && au[at + 4] >> 4 == 2) {
            headers.displayExtension = true;
        } else if (code == 0xB8 || code == 0x00) { // GOP or picture: the sequence-level headers end
            break;
        }
        pos = at + 4;
    }
    return headers;
}

} // namespace

[[nodiscard]] auto cVaapiDecoder::AdmitInFastForward() -> bool {
    // Inter frames are undisplayable in fast forward. PAFF exception: an I-frame is two field pictures whose
    // second carries key_frame==0 -- keep it too, or the decoder gets an unpaired first field and rejects it
    // (send_packet EINVAL). Reverse skips the filter for the same reason. A kept keyframe field arms the next.
    // An unknown verdict (-1, the MPEG-2 parser) passes: treating it as inter would drop every picture.
    if (trickSpeed.load(std::memory_order_acquire) == 0 || !isTrickFastForward.load(std::memory_order_relaxed)) {
        return true;
    }
    const bool isField = IsFieldPicture(*parserCtx);
    if (parserCtx->key_frame != 0) {
        trickAwaitSecondField = isField; // I-frame first field -> keep its pair's second field
        return true;
    }
    const bool secondField = trickAwaitSecondField && isField;
    trickAwaitSecondField = false;
    return secondField; // the second field completes the keyframe pair; anything else is an inter frame
}

[[nodiscard]] auto cVaapiDecoder::AdmitParsedAu(std::span<const uint8_t> au) -> bool {
    // Caller holds parserMutex. Only an armed MPEG-1/2 resync drops anything; the first I-picture ends it.
    firstAuPending = false;
    if (resyncDropsLeft == 0) [[likely]] {
        return true;
    }
    const size_t dropped = DECODER_RESYNC_DROP_LIMIT - resyncDropsLeft;
    if (IsFirstPictureIntra(au)) {
        resyncDropsLeft = 0;
        if (dropped > 0) {
            dsyslog("vaapivideo/decoder: resync -- dropped %zu picture(s) without references before the I-picture",
                    dropped);
        }
        return true;
    }
    if (--resyncDropsLeft == 0) [[unlikely]] {
        dsyslog("vaapivideo/decoder: resync -- no I-picture within %zu pictures, decoding on", dropped + 1);
        return true;
    }
    return false;
}

[[nodiscard]] auto cVaapiDecoder::CreateAuPacket(std::span<const uint8_t> au)
    -> std::unique_ptr<AVPacket, FreeAVPacket> {
    // Caller holds parserMutex. FFmpeg's MPEG-2 decoder takes the display size of a sequence_display_extension
    // into its aspect ratio and keeps it until the next one, across a flush: a stream without one, shown after
    // one with (a DVD's 4:3 notice after its 16:9 menu, pan&scan 540 wide), came out 64:45 -- stretched to
    // 16:9. A context that has taken one gets the default spelled out wherever a sequence lacks it.
    std::span<const uint8_t> bytes = au;
    if (currentCodecId == AV_CODEC_ID_MPEG2VIDEO) {
        const Mpeg2SequenceHeaders headers = ParseMpeg2SequenceHeaders(au);
        if (headers.displayExtension) {
            mpeg2DisplaySizeTaken = true;
        } else if (mpeg2DisplaySizeTaken && headers.extensionsEnd > 0) {
            const auto extension = BuildMpeg2DisplayExtension(headers.width, headers.height);
            auStaging.assign(au.begin(), au.begin() + static_cast<std::ptrdiff_t>(headers.extensionsEnd));
            auStaging.insert(auStaging.end(), extension.begin(), extension.end());
            auStaging.insert(auStaging.end(), au.begin() + static_cast<std::ptrdiff_t>(headers.extensionsEnd),
                             au.end());
            bytes = auStaging;
        }
    }

    std::unique_ptr<AVPacket, FreeAVPacket> pkt{av_packet_alloc()};
    if (!pkt || av_new_packet(pkt.get(), static_cast<int>(bytes.size())) < 0) [[unlikely]] {
        return nullptr;
    }
    std::ranges::copy(bytes, pkt->data);
    pkt->pts = parserCtx->pts;
    pkt->dts = parserCtx->dts;
    if (parserCtx->key_frame == 1) {
        pkt->flags |= AV_PKT_FLAG_KEY;
    }
    return pkt;
}

auto cVaapiDecoder::EnqueueParsedAu(std::span<const uint8_t> au, QueueDepth depth) -> void {
    // The second field of a kept PAFF I-frame has to follow its first into the codec, and the trick queue holds
    // one packet: both fields can arrive before the decode thread takes the first. Decided before the gate,
    // which consumes the pairing flag.
    const bool completesPair = trickAwaitSecondField && parserCtx->key_frame == 0 && IsFieldPicture(*parserCtx);
    if (!AdmitParsedAu(au) || !AdmitInFastForward()) {
        return;
    }
    auto pkt = CreateAuPacket(au);
    if (!pkt) [[unlikely]] {
        trickAwaitSecondField = false; // a lost first field must not let its mate in alone
        return;
    }
    if (!PushPacketToQueue(pkt.release(), completesPair ? QueueDepth::Unbounded : depth)) {
        trickAwaitSecondField = false;
    }
}

auto cVaapiDecoder::FlushParserLocked() -> void {
    // NULL/0 input is av_parser_parse2()'s EOS-flush idiom. Callers: FlushParser() (still picture) and
    // ReleasePendingAccessUnit() (live first keyframe, EOS); packetMutex is taken inside, codecCtx only read.
    if (!codecCtx || !parserCtx) {
        return;
    }
    if (parserHeadKept) [[unlikely]] { // no payload since the Clear(): nothing continues the kept head
        RecreateParser();
        return;
    }

    uint8_t *parsedData = nullptr;
    int parsedSize = 0;
    const int parsed = av_parser_parse2(parserCtx.get(), codecCtx.get(), &parsedData, &parsedSize, nullptr, 0,
                                        AV_NOPTS_VALUE, AV_NOPTS_VALUE, 0);

    if (parsed < 0 || parsedSize <= 0 || !parsedData) {
        return;
    }
    EnqueueParsedAu({parsedData, static_cast<size_t>(parsedSize)}, QueueDepth::Unbounded);
}

[[nodiscard]] auto cVaapiDecoder::PushPacketToQueue(AVPacket *pkt, QueueDepth depth) -> bool {
    // Takes ownership of pkt regardless of outcome: freed on overflow/trick drop, queued otherwise.
    const cMutexLock lock(&packetMutex);
    const bool isTrickMode = trickSpeed.load(std::memory_order_relaxed) != 0;
    const size_t maxDepth = isTrickMode ? DECODER_TRICK_QUEUE_CAPACITY : DECODER_QUEUE_CAPACITY;
    if (depth == QueueDepth::Bounded && packetQueue.size() >= maxDepth) {
        if (isTrickMode) {
            // Depth 1, and a TrickSpeed transition can bulk-feed dozens of stale packets within milliseconds: one log
            // per 500 ms with a drop count.
            ++trickDropsSinceWarn;
            if (lastTrickDropWarn.Elapsed() > 500) {
                dsyslog("vaapivideo/decoder: trick packet queue full (depth=%zu) -- %zu dropped since the last report",
                        packetQueue.size(), trickDropsSinceWarn);
                trickDropsSinceWarn = 0;
                lastTrickDropWarn.Set();
            }
            av_packet_free(&pkt);
            return false;
        }
        const std::unique_ptr<AVPacket, FreeAVPacket> dropped{packetQueue.front()};
        packetQueue.pop();
    }
    packetQueue.push(pkt);
    packetCondition.Broadcast();
    return true;
}

auto cVaapiDecoder::RecreateParser() -> void {
    // AVCodecParserContext has no flush API. Caller holds parserMutex and checked parserCtx + currentCodecId.
    // firstAuPending stays: only an open starts a stream whose first picture a Clear() may cut.
    parserCtx.reset(av_parser_init(currentCodecId));
    if (!parserCtx) [[unlikely]] { // EnqueueData() bails from here until the next codec open
        esyslog("vaapivideo/decoder: parser re-init failed for %s", avcodec_get_name(currentCodecId));
    }
    parserHeadKept = false;
    trickAwaitSecondField = false; // forget a pending PAFF field pair
}

// ============================================================================
// === DECODE ===
// ============================================================================

namespace {

/// Tag an untagged frame with the matrix and range its resolution implies. DVB streams routinely omit
/// color_description, and an untagged buffersrc leaves scale_vaapi's BT.709/tv conversion driver-dependent
/// (desaturated color, washed-out levels). SD (<= 576 lines) is BT.601 (BT.470BG, DVB convention), HD/UHD BT.709,
/// limited range either way. Only UNSPECIFIED fields are filled, so explicit bitstream/container values win.
/// @p pictureHeight is the shown height (twice a field's).
auto ApplyColorDefaults(AVFrame *frame, int pictureHeight) noexcept -> void {
    if (frame->colorspace == AVCOL_SPC_UNSPECIFIED) {
        frame->colorspace = pictureHeight > 576 ? AVCOL_SPC_BT709 : AVCOL_SPC_BT470BG;
    }
    if (frame->color_range == AVCOL_RANGE_UNSPECIFIED) {
        frame->color_range = AVCOL_RANGE_MPEG;
    }
}

/// Shows an HEVC/VVC field picture (FFmpeg returns each field alone, at half height, flagged interlaced) as a
/// progressive frame: one instant needs no deinterlacer, and the halved SAR (broadcast as the frame's) makes the
/// fit scale it to full height. False, frame untouched, for anything else.
[[nodiscard]] auto ShowFieldAsFrame(AVCodecID codecId, AVFrame *frame) noexcept -> bool {
    if ((codecId != AV_CODEC_ID_HEVC && codecId != AV_CODEC_ID_VVC) || (frame->flags & AV_FRAME_FLAG_INTERLACED) == 0) {
        return false;
    }
    frame->flags &= ~(AV_FRAME_FLAG_INTERLACED | AV_FRAME_FLAG_TOP_FIELD_FIRST);
    const AVRational sar = frame->sample_aspect_ratio.num > 0 && frame->sample_aspect_ratio.den > 0
                               ? frame->sample_aspect_ratio
                               : AVRational{.num = 1, .den = 1};
    frame->sample_aspect_ratio = av_mul_q(sar, AVRational{.num = 1, .den = 2});
    return true;
}

/// Normal play and slow forward keep the chain's own stamps: a temporal deinterlacer emits frame N only once
/// N+1 arrived, so the input PTS would label 1080i one frame late, and slow forward paces on the stamps.
/// Fast and reverse stamp sourcePts + i*frameDur: they pace on source strides, and the ghost-field drop
/// finds pts == sourcePts.
auto StampFilterOutputs(std::vector<std::unique_ptr<VaapiFrame>> &outFrames, size_t prevOutCount, int64_t sourcePts,
                        bool trick, int64_t frameDurMs) noexcept -> void {
    if (!trick) {
        return;
    }
    for (size_t i = prevOutCount; i < outFrames.size(); ++i) {
        const auto step = static_cast<int64_t>(i - prevOutCount);
        outFrames.at(i)->pts =
            sourcePts != AV_NOPTS_VALUE ? sourcePts + (frameDurMs * PTS_TICKS_PER_MS * step) : sourcePts;
    }
}

} // namespace

auto cVaapiDecoder::DecodeOnePacket(AVPacket *pkt, std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void {
    bool packetSent = false;

    // EAGAIN = VAAPI surface pool full; drain available frames then retry. Normally one iteration.
    while (!packetSent) {
        const int ret = avcodec_send_packet(codecCtx.get(), pkt);
        if (ret == AVERROR(EAGAIN)) {
            // Fall through to drain loop; next outer iteration retries the send.
        } else {
            if (ret < 0 && ret != AVERROR_EOF) [[unlikely]] {
                // Hard failure (a corrupt HEVC NAL, say): flush and retire the graph so the next IDR recovers cleanly,
                // under vaDriverMutex (the flush is a VA call that must not overlap the display's map). Compact
                // rebuild: the chain is unchanged, so a corruption burst logs one line per reset.
                dsyslog("vaapivideo/decoder: avcodec_send_packet failed: %s -- flushing", AvErr(ret).data());
                const cMutexLock vaLock(&display->GetVaDriverMutex());
                // lastDecodedPts stays: the stream is contiguous, so a NOPTS frame after the recovery still
                // continues it.
                avcodec_flush_buffers(codecCtx.get());
                RetireFilterGraph(/*compactRebuild=*/true);
                return;
            }
            packetSent = true; // success or EOF; don't retry
            NoteStarvationTick(pkt);
            if (startTrace.IsPending(TRACE_DECODED)) [[unlikely]] {
                tracePacketsSent.fetch_add(1, std::memory_order_relaxed);
            }
        }

        bool receivedThisIteration = false;
        while (true) {
            av_frame_unref(decodedFrame.get());
            const int recvRet = avcodec_receive_frame(codecCtx.get(), decodedFrame.get());
            if (recvRet == AVERROR(EAGAIN) || recvRet == AVERROR_EOF) {
                break;
            }
            if (recvRet < 0) [[unlikely]] {
                break;
            }

            receivedThisIteration = true;

            // Drop concealment frames: a corrupt stream can yield zeroed chroma (full green) that the still-frame hold
            // would freeze on. Clean streams never set these flags.
            if (decodedFrame->decode_error_flags != 0 || (decodedFrame->flags & AV_FRAME_FLAG_CORRUPT) != 0)
                [[unlikely]] {
                continue; // re-check the receive queue for the next (hopefully clean) frame
            }

            // Before the log + filter/HDR build below, so all of them see the shown geometry and colorimetry.
            const int pictureHeight = PrepareDecodedFrame();

            // The packet count exposes the reorder delay (an IDR leaves the DPB only after has_b_frames
            // later pictures); the filter build is the other decode-side cost before presentation.
            if (const int64_t traceMs = startTrace.Fire(TRACE_DECODED); traceMs >= 0) [[unlikely]] {
                tsyslog("vaapivideo/decoder: trace +%lldms first decoded frame pts=%lld (%dx%d type=%c%s, after %zu "
                        "packet(s), filter %s)",
                        static_cast<long long>(traceMs), static_cast<long long>(decodedFrame->pts), decodedFrame->width,
                        decodedFrame->height, av_get_picture_type_char(decodedFrame->pict_type),
                        (decodedFrame->flags & AV_FRAME_FLAG_KEY) != 0 ? " key" : "",
                        tracePacketsSent.load(std::memory_order_relaxed), filterChain.IsBuilt() ? "ready" : "to build");
            }

            if (!hasLoggedFirstFrame.exchange(true, std::memory_order_relaxed)) {
                const char *fmtName = av_get_pix_fmt_name(static_cast<AVPixelFormat>(decodedFrame->format));
                const char *swFmtName = av_get_pix_fmt_name(ResolveSwPixFmt(decodedFrame.get()));
                const HdrStreamInfo hdr = ResolveHdrInfo(decodedFrame.get());
                // codecCtx->profile is set once the first SPS/VPS is parsed, which precedes the first frame.
                const AVCodec *openedDecoder = codecCtx ? codecCtx->codec : nullptr;
                const char *profileName =
                    openedDecoder ? av_get_profile_name(openedDecoder, codecCtx->profile) : nullptr;
                // Match the filter chain's verdict (stream hint folded in) so the log can't read
                // "progressive" while the chain deinterlaces. See ShouldDeinterlaceFrame().
                isyslog("vaapivideo/decoder: first frame %dx%d %s (sw=%s, profile=%s)%s", decodedFrame->width,
                        decodedFrame->height, fmtName ? fmtName : "unknown", swFmtName ? swFmtName : "unknown",
                        profileName ? profileName : "unknown",
                        fieldPictures                                                  ? " field-coded"
                        : ShouldDeinterlaceFrame(decodedFrame.get(), streamInterlaced) ? " interlaced"
                                                                                       : "");
                // FFmpeg's names (bt709), as the filter chain spells them; nullptr for an out-of-range value.
                const auto colorName = [](const char *name) -> const char * { return name ? name : "unknown"; };
                dsyslog("vaapivideo/decoder: colorimetry -- primaries=%s trc=%s space=%s range=%s kind=%s",
                        colorName(av_color_primaries_name(decodedFrame->color_primaries)),
                        colorName(av_color_transfer_name(decodedFrame->color_trc)),
                        colorName(av_color_space_name(decodedFrame->colorspace)),
                        colorName(av_color_range_name(decodedFrame->color_range)), StreamHdrKindName(hdr.kind));
                if (hdr.hasMasteringDisplay) {
                    // AVRationals in cd/m^2 (typically over a 10000 denominator).
                    const double maxLuma = hdr.mastering.has_luminance ? av_q2d(hdr.mastering.max_luminance) : 0.0;
                    const double minLuma = hdr.mastering.has_luminance ? av_q2d(hdr.mastering.min_luminance) : 0.0;
                    dsyslog("vaapivideo/decoder: mastering display -- max=%.0f cd/m^2 min=%.4f cd/m^2", maxLuma,
                            minLuma);
                }
                if (hdr.hasContentLight) {
                    dsyslog("vaapivideo/decoder: content light -- MaxCLL=%u MaxFALL=%u", hdr.contentLight.MaxCLL,
                            hdr.contentLight.MaxFALL);
                }
            }

            // No decode-side catch-up shortcut: every frame goes through the handoff, and the present-thread
            // controller drops what it must; the reserve absorbs the VPP cost.

            // vaDriverMutex serializes VAAPI access against the display thread's DRM PRIME export. The graph is
            // built lazily: on the first frame and after each reset.
            FillMissingFramePts(decodedFrame.get());
            const int64_t sourcePts = decodedFrame->pts;
            const size_t prevOutCount = outFrames.size();
            bool filterRebuilt = false;
            {
                const cMutexLock vaLock(&display->GetVaDriverMutex());

                // ScaleVideo() target changed: rebuild for the new size once the request burst settled
                // (TakeFilterRebuild() debounces). jitterBuf stays; old-sized frames keep painting at the old rect
                // until a matching fb arrives (PresentBuffer promotes videoRect) and keep their graph alive via
                // FilterGraphToken. Trick builds log compact regardless: the trick entry's jitter flush can cancel
                // the pending flag on the present thread first.
                bool compactLog = trickSpeed.load(std::memory_order_acquire) != 0;
                if (TakeFilterRebuild()) {
                    filterChain.Reset();
                    compactLog = true;
                }
                // The display changed CRTC mode: rebuild for the new output size and rate. The display already reset
                // both rects, so a reset picks the new geometry up.
                if (display->TakeGeometryChange()) {
                    filterChain.Reset();
                    compactLog = true;
                }
                // A seek, trick or recovery reset asked for the one-line log: the chain is unchanged, so the full
                // diagnostic would be noise.
                if (filterCompactRebuildPending.exchange(false, std::memory_order_acq_rel)) {
                    compactLog = true;
                }
                if (!filterChain.IsBuilt()) {
                    filterRebuilt = BuildFilterGraph(decodedFrame.get(), compactLog);
                }

                if (filterChain.IsBuilt()) {
                    if (filterChain.SendFrame(decodedFrame.get()) < 0) [[unlikely]] {
                        RetireFilterGraph(/*compactRebuild=*/false);
                        continue;
                    }
                    ReceiveFilteredFrames(outFrames);
                } else {
                    // Filter graph unavailable: pass the raw frame through unscaled.
                    if (auto vaapiFrame = CreateVaapiFrame(decodedFrame.get())) {
                        outFrames.push_back(std::move(vaapiFrame));
                    }
                }
            }

            // Outside the vaDriverMutex block: the callback reaches the device, and the display's lock order is
            // importMutex -> vaDriverMutex. The rate comes from the chain, the only one to know whether a field-rate
            // deinterlacer doubled it. Published even at 0 ("cannot be matched"), so the device restores the default
            // mode now instead of keeping the previous stream's until the idle watchdog notices. Not for a graph the
            // first pull already retired: Reset() cleared its rate, and the rebuild publishes the real one.
            if (filterRebuilt && filterChain.IsBuilt() && streamFormatCallback) {
                streamFormatCallback(static_cast<uint32_t>(decodedFrame->width), static_cast<uint32_t>(pictureHeight),
                                     filterChain.GetNaturalOutputRateMilliHz());
            }

            // Only [prevOutCount, end): earlier receive iterations are already final.
            const size_t newOutCount = outFrames.size() - prevOutCount;
            const bool seekingTrick = IsSeekingTrick();
            StampFilterOutputs(outFrames, prevOutCount, sourcePts, seekingTrick,
                               static_cast<int64_t>(outputFrameDurationMs.load(std::memory_order_relaxed)));

            // A 2x deinterlacer's first output blends temporally distant fields (green ghosting on FF/REW): drop it,
            // keep the clean second field. FF and reverse build a 1x chain, so this guards a 2x graph left in place.
            if (seekingTrick && newOutCount > 1 && outFrames.at(prevOutCount)->pts == sourcePts) {
                outFrames.erase(outFrames.begin() + static_cast<std::ptrdiff_t>(prevOutCount));
            }
        }

        if (!packetSent && !receivedThisIteration) {
            // EAGAIN with nothing to drain would loop forever; drop and move on.
            esyslog("vaapivideo/decoder: decoder takes no packet and returns no frame -- dropping the packet");
            break;
        }
    }

    // Reverse: drain the DPB after each non-key packet, so non-IDR I-frames (broadcast H.264) surface at once instead
    // of piling up in the reorder buffer. In PAFF that is the second field, so the pair is complete first.
    if (trickSpeed.load(std::memory_order_acquire) != 0 && isTrickReverse.load(std::memory_order_relaxed) &&
        !(pkt->flags & AV_PKT_FLAG_KEY)) {
        FlushReverseTrickStep(outFrames);
    }

    // codecDrainPending is handled in Action(), so that drain runs even with no packet queued.
}

auto cVaapiDecoder::DrainCodecAtEos(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void {
    if (!codecCtx) {
        return;
    }
    // NULL-packet EOS idiom; avcodec_flush_buffers() afterward re-arms the codec, so the next packet gets no spurious
    // AVERROR_EOF. EAGAIN from send_packet(NULL) means output must be drained before the send is retried.
    while (true) {
        const int sendRet = avcodec_send_packet(codecCtx.get(), nullptr);
        if (sendRet == AVERROR(EAGAIN)) {
            bool drainedAny = false;
            while (true) {
                av_frame_unref(decodedFrame.get());
                const int recvRet = avcodec_receive_frame(codecCtx.get(), decodedFrame.get());
                if (recvRet == AVERROR(EAGAIN) || recvRet == AVERROR_EOF) {
                    break;
                }
                if (recvRet < 0) [[unlikely]] {
                    dsyslog("vaapivideo/decoder: avcodec_receive_frame failed during the drain: %s",
                            AvErr(recvRet).data());
                    break;
                }
                drainedAny = true;
                FilterAndAppendDecodedFrame(outFrames);
            }
            if (!drainedAny) {
                // EAGAIN with nothing to drain would loop forever; codec is wedged.
                break;
            }
            continue;
        }
        if (sendRet < 0 && sendRet != AVERROR_EOF) [[unlikely]] {
            dsyslog("vaapivideo/decoder: avcodec_send_packet(NULL) failed during the drain: %s", AvErr(sendRet).data());
            break;
        }
        // sendRet >= 0 or AVERROR_EOF: drain remaining frames to AVERROR_EOF.
        while (true) {
            av_frame_unref(decodedFrame.get());
            const int recvRet = avcodec_receive_frame(codecCtx.get(), decodedFrame.get());
            if (recvRet == AVERROR(EAGAIN) || recvRet == AVERROR_EOF) {
                break;
            }
            if (recvRet < 0) [[unlikely]] {
                dsyslog("vaapivideo/decoder: avcodec_receive_frame failed during the drain: %s", AvErr(recvRet).data());
                break;
            }
            FilterAndAppendDecodedFrame(outFrames);
        }
        break;
    }
    {
        // vaDriverMutex: the hwaccel reset must not overlap the display thread's map on the same VADisplay.
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        FlushCodecAndFrames();
    }
}

auto cVaapiDecoder::FillMissingFramePts(AVFrame *frame) noexcept -> void {
    // A stream that never carries a PTS (a raw H.265 file, numbered in decode order by the mediaplayer): FFmpeg's
    // best-effort stamp follows those DTS through the reorder, one frame period apart. Streams with stamps keep
    // the chain below for the odd frame without one.
    if (frame->pts != AV_NOPTS_VALUE) {
        streamHasPts = true;
    } else if (!streamHasPts) {
        frame->pts = frame->best_effort_timestamp;
    }
    // The deinterlacers do arithmetic on NOPTS, turning neighboring stamps into garbage the presenter
    // drops as stale. Frames leave the codec in presentation order: previous label + one frame period.
    if (frame->pts == AV_NOPTS_VALUE && lastDecodedPts != AV_NOPTS_VALUE) {
        const AVRational rate = GetStreamFrameRate();
        const int64_t frameDur90k =
            rate.num > 0 && rate.den > 0 ? (1000 * PTS_TICKS_PER_MS * rate.den) / rate.num : 40 * PTS_TICKS_PER_MS;
        frame->pts = lastDecodedPts + frameDur90k;
    }
    if (frame->pts != AV_NOPTS_VALUE) {
        lastDecodedPts = frame->pts;
    }
}

auto cVaapiDecoder::FlushCodecAndFrames() -> void {
    // The hwaccel reset is a VA call (hence vaDriverMutex). It drops the reference pictures, so the NOPTS label chain
    // restarts with the next stamped frame.
    if (codecCtx) {
        avcodec_flush_buffers(codecCtx.get());
    }
    lastDecodedPts = AV_NOPTS_VALUE;
    if (decodedFrame) {
        av_frame_unref(decodedFrame.get());
    }
    if (filteredFrame) {
        av_frame_unref(filteredFrame.get());
    }
}

auto cVaapiDecoder::FlushPipeline(bool forSeek) -> void {
    // codecMutex -> parserMutex excludes the decode thread and any EnqueueData() parse, so codec and parser reset as
    // one step.
    const cMutexLock decodeLock(&codecMutex);
    const cMutexLock parseLock(&parserMutex);

    ClearQueue();

    {
        // vaDriverMutex: avcodec_flush_buffers (VAAPI hwaccel reset) and filterChain.Reset()
        // (VPP teardown) make VA API calls that race the display thread's PRIME export.
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        FlushCodecAndFrames(); // codec stays open; the next I-frame continues without a reopen
        // A content boundary retires the graph: it may hold stale-PTS frames, and the next stream may need another
        // chain. A seek retires only an `fps=N` chain (source rate below the display rate): across a seek-sized PTS
        // jump it fills the gap from previous_output_pts with hundreds of duplicates at stale PTS, a long
        // stale-jitter/catch-up cascade. bwdif/yadif hold at most 1-2 pre-seek fields and self-clear within one
        // filter window, so other chains survive the seek and save the ~100 ms rebuild and its log lines.
        if (!forSeek || filterChain.HasFpsFilter()) {
            RetireFilterGraph(/*compactRebuild=*/forSeek);
        }
    }
    // hasLoggedFirstFrame stays: only a codec open resets it.

    // Null parserCtx means the mediaplayer path (extradata present); reintroducing a parser mid-stream
    // would corrupt AU boundaries.
    if (parserCtx && currentCodecId != AV_CODEC_ID_NONE) {
        const bool mpegVideo = currentCodecId == AV_CODEC_ID_MPEG2VIDEO || currentCodecId == AV_CODEC_ID_MPEG1VIDEO;
        // A Clear() inside the first picture can be a player resetting the device while its data runs on (the
        // dvd plugin, at its first audio pack): dropping the head would cost the first GOP. Keep it until the
        // next payload shows whether it continues the picture -- MPEG-1/2 only, where new data opens with a
        // picture-level header; an H.264/HEVC continuation looks like new data.
        if (firstAuPending && mpegVideo) {
            parserHeadKept = true;
        } else {
            RecreateParser();
        }
        // The flush dropped the reference pictures, and MPEG-1/2 fails every P/B picture without them --
        // each failure another codec flush. H.264/HEVC skip to the next recovery point by themselves.
        resyncDropsLeft = mpegVideo ? DECODER_RESYNC_DROP_LIMIT : 0;
    } else if (currentCodecId == AV_CODEC_ID_NONE) {
        parserCtx.reset();
    }
    trickAwaitSecondField = false; // forget a pending PAFF field pair

    // Epoch before NOPTS: an in-flight PublishLastPts() sees the new epoch on its check or recheck and aborts or
    // undoes; the reverse order would let a stale publish overwrite NOPTS.
    clearEpoch.fetch_add(1, std::memory_order_release);
    lastPts.store(AV_NOPTS_VALUE, std::memory_order_release);
    lastEnqueuedPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed); // new stream: no interleave measured yet
    streamAvSkew.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    codecDrainPending.store(false, std::memory_order_relaxed);
    stillPictureMode.store(false, std::memory_order_relaxed);

    // jitterBuf and the EMA belong to the present thread: their reset is deferred via jitterFlushRequest, which
    // carries the seek-hint policy. freerunFrames first: otherwise the present thread could consume the flush without
    // the freerun budget and hold the first frame for the still-NOPTS clock, on a black screen.
    freerunFrames.store(DECODER_SYNC_FREERUN_FRAMES, std::memory_order_relaxed);
    jitterFlushRequest.store(forSeek ? 2 : 1, std::memory_order_release);

    syncLogPending.store(true, std::memory_order_relaxed);

    // Wake the presenter to consume the flush; safe under codecMutex/parserMutex, as handoffMutex leads only to
    // vaDriverMutex.
    WakePresenter();
}

[[nodiscard]] auto cVaapiDecoder::GetStreamFrameRate() const noexcept -> AVRational {
    if (codecCtx && codecCtx->framerate.num > 0 && codecCtx->framerate.den > 0) {
        return codecCtx->framerate;
    }
    return hintFrameRate;
}

auto cVaapiDecoder::NoteStarvationTick(const AVPacket *pkt) noexcept -> void {
    if (hasLoggedFirstFrame.load(std::memory_order_relaxed)) {
        return;
    }

    const size_t sent = packetsSinceOpen.fetch_add(1, std::memory_order_relaxed) + 1;
    if (pkt != nullptr && (pkt->flags & AV_PKT_FLAG_KEY) != 0) {
        keyPacketsSinceOpen.fetch_add(1, std::memory_order_relaxed);
    }

    const uint64_t openedMs = codecOpenTimeMs.load(std::memory_order_relaxed);
    if (openedMs == 0) [[unlikely]] {
        return;
    }
    const uint64_t nowMs = cTimeMs::Now();
    const uint64_t elapsed = nowMs - openedMs;

    // Tier 1 (~3 s): typical for long-GOP streams where mid-entry must wait for the next IDR.
    if (elapsed > 3000 && !starvationWarned.exchange(true, std::memory_order_relaxed)) {
        dsyslog("vaapivideo/decoder: no frame %llums after open (packets=%zu keyframes=%zu) -- waiting for a "
                "random-access point (mid-GOP entry)",
                static_cast<unsigned long long>(elapsed), sent, keyPacketsSinceOpen.load(std::memory_order_relaxed));
    }
    // Tier 2 (~15 s): kf==0 -> upstream silent/off-air; kf>=1 -> HW decoder stall.
    if (elapsed > 15000 && !starvationWarnedSustained.exchange(true, std::memory_order_relaxed)) {
        const size_t kf = keyPacketsSinceOpen.load(std::memory_order_relaxed);
        isyslog("vaapivideo/decoder: still no frame %llums after open (packets=%zu keyframes=%zu) -- %s",
                static_cast<unsigned long long>(elapsed), sent, kf,
                kf == 0 ? "no keyframe on the wire (upstream silent / off-air?)"
                        : "keyframe arrived but decoder is not producing output (HW decoder stall)");
    }
}

[[nodiscard]] auto cVaapiDecoder::PrepareDecodedFrame() noexcept -> int {
    // A container field_order hint describes frames; it must not deinterlace a field.
    fieldPictures = ShowFieldAsFrame(codecCtx->codec_id, decodedFrame.get());
    if (fieldPictures) {
        streamInterlaced = false;
    }
    const int pictureHeight = decodedFrame->height * (fieldPictures ? 2 : 1);
    ApplyContainerColorHints(decodedFrame.get());
    ApplyColorDefaults(decodedFrame.get(), pictureHeight);
    return pictureHeight;
}

// ============================================================================
// === COLOR / HDR ===
// ============================================================================

auto cVaapiDecoder::ApplyContainerColorHints(AVFrame *frame) const noexcept -> void {
    // Fill only UNSPECIFIED fields so an explicit in-bitstream VUI always wins over the container.
    if (frame->color_primaries == AVCOL_PRI_UNSPECIFIED && hintColorPrimaries != AVCOL_PRI_UNSPECIFIED) {
        frame->color_primaries = hintColorPrimaries;
    }
    if (frame->color_trc == AVCOL_TRC_UNSPECIFIED && hintColorTransfer != AVCOL_TRC_UNSPECIFIED) {
        frame->color_trc = hintColorTransfer;
    }
    if (frame->colorspace == AVCOL_SPC_UNSPECIFIED && hintColorSpace != AVCOL_SPC_UNSPECIFIED) {
        frame->colorspace = hintColorSpace;
    }
    if (frame->color_range == AVCOL_RANGE_UNSPECIFIED && hintColorRange != AVCOL_RANGE_UNSPECIFIED) {
        frame->color_range = hintColorRange;
    }
}

auto cVaapiDecoder::ResolveHdrInfo(const AVFrame *frame) const noexcept -> HdrStreamInfo {
    HdrStreamInfo info = ExtractHdrInfo(frame);
    // Container mastering/content-light fills only what the frame lacks (VP9/AV1 keep it in the MKV/MP4 header).
    if (info.kind != StreamHdrKind::Sdr) {
        if (!info.hasMasteringDisplay && hintHasMasteringDisplay) {
            info.hasMasteringDisplay = true;
            info.mastering = hintMasteringDisplay;
        }
        if (!info.hasContentLight && hintHasContentLight) {
            info.hasContentLight = true;
            info.contentLight = hintContentLight;
        }
    }
    return info;
}

[[nodiscard]] auto cVaapiDecoder::ShouldUseHdrPassthrough(const HdrStreamInfo &info) const noexcept -> bool {
    if (info.kind == StreamHdrKind::Sdr) {
        return false;
    }
    const HdrMode userMode = vaapiConfig.hdrMode.load(std::memory_order_relaxed);
    if (userMode == HdrMode::Off) {
        return false;
    }
    // vppP010 is the GPU-side minimum: SW HEVC Main10 decode uploads via `format=p010le; hwupload`.
    if (!vaapiContext->caps.vppP010 || !display) {
        return false;
    }
    // On skips the EDID gate but still needs every KMS prerequisite (a partial set shows black); Auto also needs
    // the sink's EDID EOTF for this kind (PQ/HLG).
    return (userMode == HdrMode::On) ? display->CanDriveHdrPlane() : display->SupportsHdrPassthrough(info.kind);
}

// ============================================================================
// === FILTER GRAPH ===
// ============================================================================

[[nodiscard]] auto cVaapiDecoder::BuildFilterGraph(AVFrame *firstFrame, bool compactLog) -> bool {
    // Fills BuildParams from decoder, display, config and caps for cVideoFilterChain::Build().
    if (!display) [[unlikely]] {
        esyslog("vaapivideo/decoder: no display for filter setup");
        return false;
    }
    if (!codecCtx) [[unlikely]] {
        esyslog("vaapivideo/decoder: no codec context for filter setup");
        return false;
    }

    // Stage the HDR decision on the display before the build, so the next atomic commit carries (or clears) the
    // HDR metadata.
    const HdrStreamInfo hdrInfo = ResolveHdrInfo(firstFrame);
    const bool hdrPassthrough = ShouldUseHdrPassthrough(hdrInfo);
    display->SetHdrOutputState(hdrPassthrough ? hdrInfo : HdrStreamInfo{});

    cVideoFilterChain::BuildParams params;
    params.streamInterlaced = streamInterlaced;
    const AVRational frameRate = GetStreamFrameRate();
    params.fpsNum = frameRate.num;
    params.fpsDen = frameRate.den;
    params.hwFramesCtx = codecCtx->hw_frames_ctx;
    params.hwDeviceRef = vaapiContext->hwDeviceRef;
    // Kept in the graph's deleter; outlives every token, as cVaapiDevice destroys the decoder before the display.
    params.vaDriverMutex = &display->GetVaDriverMutex();
    // The staged ScaleVideo() rect, not the active one, so the next fb already fits and KMS scanout stays 1:1.
    const cRect targetRect = display->GetTargetVideoRect();
    params.outputWidth = static_cast<uint32_t>(targetRect.Width());
    params.outputHeight = static_cast<uint32_t>(targetRect.Height());
    // Pixel aspect of the mode, not the rect: a ScaleVideo() sub-rect inherits the raster's anamorphism.
    const AspectRatio outputPar = display->GetOutputPixelAspect();
    params.outputParNum = outputPar.num;
    params.outputParDen = outputPar.den;
    // Likewise the staged refresh rate: the mediaplayer requests the mode before the first frame decodes, so the
    // first chain already paces for it instead of carrying fps=50 into the new mode until the rebuild.
    params.outputRefreshMilliHz = display->GetTargetRefreshMilliHz();
    // The active mode, not the request: 3D geometry only once the TV gets the 3D signal (each modeset rebuilds).
    params.stereo3d = display->GetActiveMode().flags & DRM_MODE_FLAG_3D_MASK;
    params.hdrPassthrough = hdrPassthrough;
    params.hdrInfo = hdrInfo;
    // 10-bit output where plane, link and sink carry P010 at the active mode; each modeset rebuilds, so a
    // mode past the sink's TMDS limit at 10 bpc falls back to NV12. The display caps line names the gate.
    if (!hdrPassthrough && vaapiConfig.deepColor.load(std::memory_order_relaxed) == DeepColorMode::Auto) {
        params.deepOutput = vaapiContext->caps.vppP010 && display->SupportsDeepColorOutput();
        if (!params.deepOutput && !compactLog) {
            dsyslog("vaapivideo/decoder: 10-bit output unsupported at this mode -- NV12 output");
        }
    }
    params.deinterlaceMode = vaapiContext->caps.deinterlaceMode;
    params.deinterlaceModeMask = vaapiContext->caps.deinterlaceModeMask;
    // Post-processing policies; re-read on every filter-graph rebuild so a setup change applies live.
    params.userDeint = vaapiConfig.deinterlaceMode.load(std::memory_order_relaxed);
    params.deband = vaapiConfig.deband.load(std::memory_order_relaxed);
    params.denoise = vaapiConfig.denoiseMode.load(std::memory_order_relaxed);
    params.scale = vaapiConfig.scaleMode.load(std::memory_order_relaxed);
    params.sharpen = vaapiConfig.sharpenMode.load(std::memory_order_relaxed);
    // Opt-in VPP strengths only when the GPU has that filter: an absent one would fail the whole graph.
    params.hwDenoiseLevel = (params.denoise == DenoiseMode::Hw && vaapiContext->caps.vppDenoise)
                                ? vaapiConfig.denoiseLevel.load(std::memory_order_relaxed)
                                : 0;
    params.hwSharpenLevel = (params.sharpen == SharpenMode::Hw && vaapiContext->caps.vppSharpness)
                                ? vaapiConfig.sharpenLevel.load(std::memory_order_relaxed)
                                : 0;
    params.trickMode = trickSpeed.load(std::memory_order_relaxed) != 0;
    params.stillPicture = stillPictureMode.load(std::memory_order_relaxed);
    params.compactLog = compactLog;
    // Manual zoom: the active stop's level (0 = Off) is a zoom-in in tenths of a percent (344 = z 1.344); the
    // per-side crop that refills the screen at magnification z is (1 - 1/z)/2.
    if (const int level = vaapiConfig.GetZoomLevelOfStop(vaapiConfig.zoomActive.load(std::memory_order_relaxed));
        level > 0) {
        const double z = 1.0 + (static_cast<double>(level) / 1000.0);
        const double cropFraction = (1.0 - (1.0 / z)) / 2.0;
        params.cropH = cropFraction;
        params.cropV = cropFraction;
    }

    bool built = filterChain.Build(firstFrame, params);
    if (!built && params.deepOutput) {
        // The P010 probe allocates one small surface; the driver can still refuse the full graph.
        isyslog("vaapivideo/decoder: 10-bit graph failed -- retrying with NV12 output");
        params.deepOutput = false;
        built = filterChain.Build(firstFrame, params);
    }
    if (built) {
        filterBuiltInTrickMode = params.trickMode;
    }
    // Relaxed: a standalone scalar for the present-thread sync math. Stored on failure too, so a failed rebuild
    // reports the chain's 20 ms fallback, not the previous graph's cadence.
    outputFrameDurationMs.store(filterChain.GetOutputFrameDurationMs(), std::memory_order_relaxed);
    return built;
}

auto cVaapiDecoder::CancelFilterRebuild() noexcept -> void {
    // A reset subsumes any debounced request: the next Build() reads the current rect, zoom and config anyway, so
    // the stale request would only rebuild an identical graph. Reset paths only, never the TakeFilterRebuild() /
    // TakeGeometryChange() consumers, which own the request. Callers hold codecMutex (serializing against
    // TakeFilterRebuild()); a racing RequestFilterRebuild() is harmless: kept, it costs one redundant rebuild.
    filterRebuildPending.store(false, std::memory_order_relaxed);
    filterRebuildFirstRequestMs.store(0, std::memory_order_relaxed);
    filterRebuildLastRequestMs.store(0, std::memory_order_relaxed);
}

[[nodiscard]] auto cVaapiDecoder::CreateVaapiFrame(AVFrame *src) const -> std::unique_ptr<VaapiFrame> {
    if (!src || src->format != AV_PIX_FMT_VAAPI) [[unlikely]] {
        return nullptr;
    }

    auto vaapiFrame = std::make_unique<VaapiFrame>();

    // av_frame_clone() takes a surface reference, which travels with avFrame (to the DrmFramebuffer on mapping).
    vaapiFrame->avFrame = av_frame_clone(src);
    if (!vaapiFrame->avFrame) [[unlikely]] {
        return nullptr;
    }

    // Pin the producing VPP graph (FilterGraphToken); null while unbuilt, the unfiltered-surface case.
    vaapiFrame->graphToken = filterChain.GetCurrentGraphToken();

    // FFmpeg VAAPI ABI: data[3] carries the VASurfaceID as a uintptr_t, not a pointer; never dereference it.
    vaapiFrame->vaSurfaceId = static_cast<VASurfaceID>(std::bit_cast<uintptr_t>(vaapiFrame->avFrame->data[3]));
    vaapiFrame->pts = src->pts;
    // Per frame: Action() leaves still mode right after the drain, before the presenter has shown its output.
    vaapiFrame->stillPicture = stillPictureMode.load(std::memory_order_acquire);

    return vaapiFrame;
}

auto cVaapiDecoder::FilterAndAppendDecodedFrame(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void {
    (void)PrepareDecodedFrame();
    FillMissingFramePts(decodedFrame.get());

    const int64_t sourcePts = decodedFrame->pts;
    const size_t prevOutCount = outFrames.size();
    {
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        if (!filterChain.IsBuilt()) {
            // Second build site, for the codec drain (reverse trick drains every keyframe step here): the decode
            // loop's compact rules, or reverse would log the full diagnostic once per step.
            const bool compactLog = filterCompactRebuildPending.exchange(false, std::memory_order_acq_rel) ||
                                    trickSpeed.load(std::memory_order_acquire) != 0;
            (void)BuildFilterGraph(decodedFrame.get(), compactLog);
        }

        if (filterChain.IsBuilt()) {
            // A graph that rejected a frame rejects the rest of the tail too: retire it, the next one rebuilds.
            if (filterChain.SendFrame(decodedFrame.get()) >= 0) {
                ReceiveFilteredFrames(outFrames);
            } else {
                RetireFilterGraph(/*compactRebuild=*/true);
            }
        } else {
            // Filter graph failed to build (rare: GPU OOM, driver bug); pass raw frame through unscaled.
            if (auto vaapiFrame = CreateVaapiFrame(decodedFrame.get())) {
                outFrames.push_back(std::move(vaapiFrame));
            }
        }
    }

    StampFilterOutputs(outFrames, prevOutCount, sourcePts, IsSeekingTrick(),
                       static_cast<int64_t>(outputFrameDurationMs.load(std::memory_order_relaxed)));
}

namespace {

/// The chain's EOF flush extrapolates the last field's stamp: deinterlace_vaapi before FFmpeg 9.1 keeps prev_pts in
/// an int (truncating past 2^31 ticks, 6.6 h), yadif skips the NOPTS check. A garbage stamp makes the presenter
/// drop the last picture as stale. Only the flush outputs are repaired: no real jump can occur inside one.
auto RepairEosFlushPts(std::vector<std::unique_ptr<VaapiFrame>> &frames, size_t firstFlushIndex, int64_t refPts,
                       int64_t frameDur90k) noexcept -> void {
    constexpr int64_t kMaxStep90k = int64_t{10} * 1000 * PTS_TICKS_PER_MS; // 10 s
    if (refPts == AV_NOPTS_VALUE) {
        return;
    }
    for (size_t i = firstFlushIndex; i < frames.size(); ++i) {
        int64_t &pts = frames.at(i)->pts;
        if (pts == AV_NOPTS_VALUE || pts < refPts - kMaxStep90k || pts > refPts + kMaxStep90k) {
            pts = refPts + frameDur90k;
        }
        refPts = pts;
    }
}

} // namespace

auto cVaapiDecoder::FlushFilterChain(std::vector<std::unique_ptr<VaapiFrame>> &outFrames, bool compactRebuild) -> void {
    // Caller holds codecMutex. A temporal filter (bwdif, deinterlace_vaapi) holds frames until more input; the NULL
    // send releases them. The graph is then at EOF, so it is retired and the next frame rebuilds it.
    if (!filterChain.IsBuilt()) {
        return;
    }
    const cMutexLock vaLock(&display->GetVaDriverMutex());
    const size_t firstFlushIndex = outFrames.size();
    const int64_t refPts = firstFlushIndex > 0 ? outFrames.back()->pts : lastPts.load(std::memory_order_acquire);
    if (filterChain.SendFrame(nullptr) >= 0) {
        ReceiveFilteredFrames(outFrames);
        // Contiguous playback only: FF/REW step whole GOPs between presented pictures, so a flushed stamp far
        // from the last one is a real step there, and rewriting it forward would make reverse discard it.
        if (!IsSeekingTrick()) {
            RepairEosFlushPts(outFrames, firstFlushIndex, refPts,
                              static_cast<int64_t>(outputFrameDurationMs.load(std::memory_order_relaxed)) *
                                  PTS_TICKS_PER_MS);
        }
    }
    RetireFilterGraph(compactRebuild);
}

auto cVaapiDecoder::ReceiveFilteredFrames(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void {
    // Caller holds codecMutex and vaDriverMutex. EAGAIN and EOF end the pull. A hard error retires the graph
    // here: buffersrc only queues the input, so the graph runs -- and fails -- on the receive side, and the
    // next SendFrame() would keep succeeding against a broken graph.
    while (true) {
        av_frame_unref(filteredFrame.get());
        const int ret = filterChain.ReceiveFrame(filteredFrame.get());
        if (ret < 0) {
            if (ret != AVERROR(EAGAIN) && ret != AVERROR_EOF) [[unlikely]] {
                dsyslog("vaapivideo/decoder: av_buffersink_get_frame failed: %s -- rebuilding the filter chain",
                        AvErr(ret).data());
                RetireFilterGraph(/*compactRebuild=*/true);
            }
            break;
        }
        if (auto vaapiFrame = CreateVaapiFrame(filteredFrame.get())) {
            outFrames.push_back(std::move(vaapiFrame));
        }
    }
}

auto cVaapiDecoder::RetireFilterGraph(bool compactRebuild) noexcept -> void {
    // Caller holds codecMutex and vaDriverMutex (Reset() tears VPP state down). The compact flag is set-only: a
    // plain Clear() cancels it on the present thread (PerformJitterFlush), together with the flush it belongs to.
    CancelFilterRebuild();
    filterChain.Reset();
    if (compactRebuild) {
        filterCompactRebuildPending.store(true, std::memory_order_release);
    }
}

[[nodiscard]] auto cVaapiDecoder::TakeFilterRebuild() noexcept -> bool {
    if (!filterRebuildPending.load(std::memory_order_acquire)) {
        return false;
    }
    // Debounce: a skin calls ScaleVideo() several times per menu transition, and each rebuild retires a VPP graph
    // and its surface pool. Wait for the burst to settle, but never past DEFER_MAX.
    const uint64_t nowMs = cTimeMs::Now();
    if (nowMs - filterRebuildLastRequestMs.load(std::memory_order_relaxed) < DECODER_FILTER_REBUILD_DEBOUNCE_MS &&
        nowMs - filterRebuildFirstRequestMs.load(std::memory_order_relaxed) < DECODER_FILTER_REBUILD_DEFER_MAX_MS) {
        return false;
    }
    // Flag first, burst start second: a request landing in between fails its burst CAS (start still nonzero) and
    // re-sets the flag, so it is never lost; at worst the zeroed start lets the next Take skip the debounce.
    filterRebuildPending.store(false, std::memory_order_release);
    filterRebuildFirstRequestMs.store(0, std::memory_order_relaxed);
    return true;
}

// ============================================================================
// === TRICK TRANSITIONS / PACING ===
// ============================================================================

auto cVaapiDecoder::FlushForTrickBoundary() -> void {
    // Caller holds codecMutex and parserMutex, so the codec flush and the parser recreate are one step against a
    // concurrent EnqueueData(). The FF/REW/slow-reverse feeds are non-contiguous and VDR skips DeviceClear() on
    // trick entry: queued packets, stale partial NALs and decoded frames of the old generation would corrupt the new.
    ClearQueue();
    {
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        FlushCodecAndFrames();
        // The graph goes too: it may hold frames of the old generation, and entry or exit switches between the full
        // and the trick chain. A trick rebuild logs one line.
        RetireFilterGraph(/*compactRebuild=*/true);
    }
    // Null parserCtx = mediaplayer path; must not introduce one mid-stream.
    if (parserCtx && currentCodecId != AV_CODEC_ID_NONE) {
        RecreateParser();
    }
}

auto cVaapiDecoder::FlushReverseTrickStep(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void {
    // The codec flush can give the decoder a new surface pool (H.264 renegotiates its format at the next slice). A
    // kept graph runs on it: buffersrc does not compare frame pools, and VPP takes any surface of the display.
    DrainCodecAtEos(outFrames);
    if (filterChain.HoldsFrames()) {
        FlushFilterChain(outFrames, /*compactRebuild=*/true); // one chain line per reverse step
    }
}

[[nodiscard]] auto cVaapiDecoder::GetTrickHoldMs(int64_t pts, int64_t prevPts) const noexcept -> uint64_t {
    // Holds follow the content a step covers, not the frames shown, so the speed is the same whatever a step
    // carries (I-frame stride, audio step, 20 ms field, 40 ms frame): fast = distance / multiplier, slow = distance
    // * slowdown. A fixed per-step hold would tie slow speed to the graph's frame rate. Slow reverse steps a GOP
    // per shown I-frame, so its holds reach seconds at /8.
    const bool havePtsDelta = pts != AV_NOPTS_VALUE && prevPts != AV_NOPTS_VALUE;
    const uint64_t ptsDeltaMs =
        havePtsDelta ? static_cast<uint64_t>(std::abs(pts - prevPts)) / static_cast<uint64_t>(PTS_TICKS_PER_MS) : 0;
    const uint64_t mult = trickMultiplier.load(std::memory_order_relaxed);
    if (mult != 0) {
        return havePtsDelta ? std::clamp(ptsDeltaMs / mult, DECODER_TRICK_HOLD_MIN_MS, DECODER_TRICK_HOLD_MAX_MS)
                            : trickHoldMs.load(std::memory_order_relaxed);
    }
    const int speed = trickSpeed.load(std::memory_order_relaxed);
    if (isTrickReverse.load(std::memory_order_relaxed)) {
        // Without two PTS (the first step, an empty decode step) a step counts VDR's nominal stride.
        const uint64_t contentMs =
            havePtsDelta ? std::min(ptsDeltaMs, DECODER_TRICK_REVERSE_STEP_MAX_MS) : DECODER_TRICK_REVERSE_STEP_MS;
        return std::max(contentMs * SlowReverseSlowdown(speed), DECODER_TRICK_HOLD_MIN_MS);
    }
    // Slow forward. Without two PTS (the first step after entry or a speed change) a step covers one output
    // frame of the running graph.
    const auto slowdown = static_cast<uint64_t>(std::max(1, speed));
    const uint64_t contentMs =
        havePtsDelta ? ptsDeltaMs
                     : static_cast<uint64_t>(std::max(1, outputFrameDurationMs.load(std::memory_order_relaxed)));
    return std::clamp(contentMs * slowdown, DECODER_TRICK_HOLD_MIN_MS, DECODER_TRICK_HOLD_MAX_MS);
}

[[nodiscard]] auto cVaapiDecoder::IsSeekingTrick() const noexcept -> bool {
    // Acquire on the speed, like every lock-free reader of the pacing flags (see TakeTrickStep()).
    return trickSpeed.load(std::memory_order_acquire) != 0 &&
           (isTrickFastForward.load(std::memory_order_relaxed) || isTrickReverse.load(std::memory_order_relaxed));
}

[[nodiscard]] auto cVaapiDecoder::PerformTrickExit() -> bool {
    // Present thread only. Resolves RequestTrickExit()'s deferred exit once its grace expires, without waiting for
    // a frame: in FF the keyframe gate can starve this thread, so a frame-driven exit could hang. Called at every
    // loop top and again from SyncAndSubmitFrame() as a frame arrives.
    if (!deferredTrickExitPending.load(std::memory_order_acquire)) {
        return false;
    }
    const uint64_t dueMs = deferredTrickExitDueMs.load(std::memory_order_relaxed);
    if (dueMs != 0 && cTimeMs::Now() < dueMs) {
        return false; // grace running: a SetTrickSpeed() may still supersede
    }

    {
        // codecMutex -> parserMutex, like SetTrickSpeed(): flush, parser recreate, epoch bump and trickSpeed publish
        // are one step against a concurrent EnqueueData().
        const cMutexLock decodeLock(&codecMutex);
        const cMutexLock parseLock(&parserMutex);

        // Claim under the locks: SetTrickSpeed() publishes under the same pair, so a pre-lock claim could lose the
        // lock race to a SetTrickSpeed(N) and then tear its fresh mode back down to normal play.
        if (!deferredTrickExitPending.exchange(false, std::memory_order_acq_rel)) {
            return false; // superseded by SetTrickSpeed()
        }
        deferredTrickExitDueMs.store(0, std::memory_order_relaxed);
        if (trickSpeed.load(std::memory_order_acquire) == 0) {
            return false; // pending was armed while already normal (defensive); nothing to tear down.
        }

        // FF and reverse feeds are non-contiguous (keyframe-only, backward GOPs): flush codec and parser so stale
        // partial NALs cannot corrupt the first normal-play frames. Only slow forward stayed contiguous, as in
        // SetTrickSpeed()'s needsFlush rule.
        const bool flushCodec =
            isTrickFastForward.load(std::memory_order_relaxed) || isTrickReverse.load(std::memory_order_relaxed);
        if (flushCodec) {
            FlushForTrickBoundary();
        } else {
            // Slow-forward deferred exit (contiguous, no codec flush): a rebuild during slow motion (zoom,
            // format change) built the light trick chain, and normal play needs the full one.
            RetireTrickGraph();
        }

        // Publish normal play: flags before the trickSpeed release-store, so an acquire reader seeing speed 0 sees a
        // consistent mode and direction; epoch before NOPTS (Clear-race guard), as in SetTrickSpeed().
        trickAwaitSecondField = false; // trick session over: forget any pending PAFF field-pair (parserMutex held)
        isTrickFastForward.store(false, std::memory_order_relaxed);
        isTrickReverse.store(false, std::memory_order_relaxed);
        prevTrickPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
        trickMultiplier.store(0, std::memory_order_relaxed);
        trickHoldMs.store(0, std::memory_order_relaxed);
        nextTrickFrameDue.store(cTimeMs::Now(), std::memory_order_relaxed);
        clearEpoch.fetch_add(1, std::memory_order_release);
        lastPts.store(AV_NOPTS_VALUE, std::memory_order_release);
        trickSpeed.store(0, std::memory_order_release);
    }

    // Present-private reset (this is the present thread): epoch snapshot, trick-era jitterBuf, EMA, and freerun
    // while the audio clock re-anchors.
    presentEpoch = clearEpoch.load(std::memory_order_acquire);
    jitterBuf.clear();
    pendingDrops = 0;
    ResetSmoothedDelta();
    freerunFrames.store(DECODER_SYNC_FREERUN_FRAMES, std::memory_order_relaxed);
    syncLogPending.store(true, std::memory_order_relaxed);

    // Purge old-epoch handoffs, republish the reserve total and wake the decode thread (its backpressure cap
    // shrinks back to the normal reserve).
    {
        const cMutexLock hl(&handoffMutex);
        while (!handoffQueue.empty() && handoffQueue.front()->producedEpoch < presentEpoch) {
            handoffQueue.pop_front();
        }
        publishedDecodedReserveSize.store(jitterBuf.size() + handoffQueue.size(), std::memory_order_relaxed);
        handoffNotFull.Broadcast();
    }

    if (display) {
        display->SetTrickActive(false); // re-enable the underrun detector now that pacing is normal.
    }
    return true;
}

auto cVaapiDecoder::RetireTrickGraph() -> void {
    // Caller holds codecMutex. In-flight surfaces keep the retired graph alive via FilterGraphToken. A graph
    // built in normal play (slow forward keeps it) is the full chain already: retiring it would only cost a
    // rebuild and the pictures its temporal filters hold.
    if (!display || !filterChain.IsBuilt() || !filterBuiltInTrickMode) {
        return;
    }
    const cMutexLock vaLock(&display->GetVaDriverMutex());
    RetireFilterGraph(/*compactRebuild=*/true);
}

[[nodiscard]] auto cVaapiDecoder::SubmitTrickFrame(std::unique_ptr<VaapiFrame> frame) -> bool {
    const int64_t pts = frame->pts;
    const int64_t prevPts = prevTrickPts.load(std::memory_order_relaxed);

    // Reverse: GOPs arrive backward, each one's frames in ascending PTS order; show only the first (lowest PTS).
    if (isTrickReverse.load(std::memory_order_relaxed) && pts != AV_NOPTS_VALUE && prevPts != AV_NOPTS_VALUE &&
        pts > prevPts) {
        return true;
    }

    // FF (mirror of the reverse skip): isolated open-GOP I-frames can leave the reorder buffer out of PTS order,
    // and a straggler older than the last shown keyframe would step backward. The skip leaves prevTrickPts alone,
    // so the next hold still counts from the last shown frame.
    if (isTrickFastForward.load(std::memory_order_relaxed) && pts != AV_NOPTS_VALUE && prevPts != AV_NOPTS_VALUE &&
        pts < prevPts) {
        return true;
    }

    // Pace once per distinct PTS: an output repeating the previous stamp passes without a second hold.
    if (pts != prevPts) {
        prevTrickPts.store(pts, std::memory_order_relaxed);
        if (pts != AV_NOPTS_VALUE) {
            PublishLastPts(pts);
        }

        // Wait out the hold in chunks: holds reach seconds, so a speed change, a Play() (only this thread resolves
        // its deferred exit) or a Clear() ends it early.
        constexpr uint64_t kTrickWaitChunkMs = 50;
        const uint64_t due = nextTrickFrameDue.load(std::memory_order_relaxed);
        const int pacedSpeed = trickSpeed.load(std::memory_order_relaxed);
        while (!stopping.load(std::memory_order_relaxed) && trickSpeed.load(std::memory_order_relaxed) == pacedSpeed &&
               !deferredTrickExitPending.load(std::memory_order_acquire) && !IsPresentEpochStale()) {
            const uint64_t nowMs = cTimeMs::Now();
            if (nowMs >= due) {
                break;
            }
            cCondWait::SleepMs(static_cast<int>(std::min(due - nowMs, kTrickWaitChunkMs)));
        }

        // Freeze() in slow motion: keep this popped frame until the hold lifts (the drain loop holds the rest),
        // before arming the next deadline so resume paces a full hold after it. Every control path wakes
        // handoffCondition. Not across a deferred trick exit, which only this thread resolves (the mediaplayer
        // leaves slow motion into a pause with Play() + Freeze()).
        if (devicePaused.load(std::memory_order_acquire)) [[unlikely]] {
            const cMutexLock lock(&handoffMutex);
            while (devicePaused.load(std::memory_order_acquire) && !IsPresentEpochStale() &&
                   !deferredTrickExitPending.load(std::memory_order_acquire) &&
                   !stopping.load(std::memory_order_acquire)) {
                handoffCondition.TimedWait(handoffMutex, DECODER_IDLE_WAIT_MS);
            }
        }

        nextTrickFrameDue.store(cTimeMs::Now() + GetTrickHoldMs(pts, prevPts), std::memory_order_relaxed);
    }

    // Clear-race guard: pacing wait above may have been raced by SetTrickSpeed(0) / Clear().
    if (IsPresentEpochStale()) [[unlikely]] {
        return true;
    }
    return display->SubmitFrame(std::move(frame), DECODER_SUBMIT_TIMEOUT_MS);
}

// ============================================================================
// === A/V SYNC CONTROLLER ===
// ============================================================================

[[nodiscard]] auto cVaapiDecoder::BeginCatchUpLogCycle() noexcept -> bool {
    const uint64_t nowMs = cTimeMs::Now();
    // A run is keyed off the gap to the previous entry, logged or suppressed: keyed off the last logged one, it
    // would log every interval and never reach the longer "sustained" summary.
    const bool runActive =
        lastCatchUpEntryMs != 0 && (nowMs - lastCatchUpEntryMs) < DECODER_SYNC_CATCHUP_LOG_INTERVAL_MS;
    lastCatchUpEntryMs = nowMs;
    if (runActive) {
        // Inside a run: suppress this entry and its exit; the exit aggregates the cycle into the "sustained" summary.
        catchUpLogThisCycle = false;
        return false;
    }
    // Run boundary (first catch-up, or cycling stopped): a run that just ended logs its "settled" summary first.
    if (suppressedCatchUpCycles > 0) {
        isyslog("vaapivideo/decoder: catch-up cycling settled -- cycles=%d drops=%d wall=%llums since the last report",
                suppressedCatchUpCycles, suppressedCatchUpDrops,
                static_cast<unsigned long long>(suppressedCatchUpWallMs));
        suppressedCatchUpCycles = 0;
        suppressedCatchUpDrops = 0;
        suppressedCatchUpWallMs = 0;
    }
    nextCatchUpSummaryMs = 0; // re-armed by the next run's first suppressed exit
    catchUpLogThisCycle = true;
    return true;
}

auto cVaapiDecoder::DropStaleJitterFrames(cAudioProcessor *ap) -> void {
    // Bulk-drop heads more than HARD_THRESHOLD behind the clock, faster than SyncAndSubmitFrame()'s one-by-one path
    // after a decode stall or USB audio re-sync.
    const int64_t latency = GetSyncLatency90k(ap);
    int dropped = 0;
    int64_t firstDelta90k = 0;
    // Catch-up may empty it silently (SyncAndSubmitFrame() logs the summary on exit); otherwise one frame stays
    // for the display.
    const bool silent = catchingUp;
    while ((silent ? !jitterBuf.empty() : jitterBuf.size() > 1) && !stopping.load(std::memory_order_relaxed)) {
        if (jitterBuf.front()->stillPicture || jitterBuf.front()->pts == AV_NOPTS_VALUE) {
            break;
        }
        const int64_t clock = ap->GetClock();
        if (clock == AV_NOPTS_VALUE) {
            break;
        }
        // Stop dropping once inside the hard window; soft corridor handles the residual.
        const int64_t currentDelta = jitterBuf.front()->pts - clock - latency;
        if (currentDelta >= -DECODER_SYNC_HARD_THRESHOLD_90K) {
            break;
        }
        if (dropped == 0) {
            firstDelta90k = currentDelta;
        }
        jitterBuf.pop_front();
        ++syncDropSinceLog;
        ++dropped;
    }
    if (dropped > 0) {
        if (silent) {
            catchUpDrops += dropped;
        } else {
            // sinceCatchUp exposes a cascade: stale-jitter within ~2 s of a catch-up exit means the drift outruns
            // the follow-up margin, a recovery loop (0 = no catch-up yet). Throttled, as a rapid-seek burst fires
            // this per seek and syslog I/O would block this hot thread; suppressed drops fold into the next count.
            staleJitterDropsSinceLog += dropped;
            if (staleJitterLogGate.Elapsed() >= 500) {
                const uint64_t sinceCatchUpMs = (lastCatchUpExitMs != 0) ? (cTimeMs::Now() - lastCatchUpExitMs) : 0;
                tsyslog("vaapivideo/decoder: sync drop (stale-jitter bulk) count=%d firstRaw=%+lldms buf=%zu "
                        "sinceCatchUp=%llums (%d since last)",
                        dropped, static_cast<long long>(firstDelta90k / PTS_TICKS_PER_MS), jitterBuf.size(),
                        static_cast<unsigned long long>(sinceCatchUpMs), staleJitterDropsSinceLog);
                staleJitterDropsSinceLog = 0;
                staleJitterLogGate.Set();
            }
        }
    }
}

[[nodiscard]] auto cVaapiDecoder::EnterCatchUp() noexcept -> bool {
    // The frame at hand is the regime's first drop: the caller returns true for it without a submit.
    catchingUp = true;
    catchUpStartMs = cTimeMs::Now();
    catchUpDrops = 1;
    ++syncDropSinceLog;
    return BeginCatchUpLogCycle();
}

[[nodiscard]] auto cVaapiDecoder::GetSyncLatency90k(const cAudioProcessor *ap) const noexcept -> int64_t {
    // User knob (PCM or passthrough) + time to scanout, from the last flip: a fixed frame is off by up to one vblank
    // with the phase, and d= would not show the screen. One frame without a recent flip (start, mode change, pause).
    const int latencyMs = (ap && ap->IsPassthrough()) ? vaapiConfig.passthroughLatency.load(std::memory_order_relaxed)
                                                      : vaapiConfig.pcmLatency.load(std::memory_order_relaxed);
    const int64_t scanout90k = display ? display->EstimateScanoutDelay90k() : 0;
    const int64_t knob90k = static_cast<int64_t>(latencyMs) * PTS_TICKS_PER_MS;
    if (scanout90k > 0) {
        return knob90k + scanout90k;
    }
    return knob90k + (static_cast<int64_t>(outputFrameDurationMs.load(std::memory_order_relaxed)) * PTS_TICKS_PER_MS);
}

auto cVaapiDecoder::LogSyncStats(int64_t rawDelta90k, int64_t latency90k, const cAudioProcessor *ap) -> void {
    // Silent during warmup; syncLogPending is checked after this guard, so a Clear()-armed request fires on the
    // first post-warmup frame.
    if (!smoothedDeltaValid) {
        return;
    }
    const bool forced = syncLogPending.exchange(false, std::memory_order_relaxed);
    if (!forced && !nextSyncLog.TimedOut()) {
        return;
    }
    // Event-driven: the timer only evaluates. A line goes out when a counter ticked, the EMA drifted >= 1 ms since
    // the last line, or on the heartbeat; otherwise the window keeps accumulating, so d= covers the whole gap.
    const bool countersDirty = drainMissCount != 0 || syncDropSinceLog != 0 || syncSkipSinceLog != 0;
    const bool avgDrifted = std::abs(smoothedDelta90k - lastLoggedAvg90k) >= DECODER_SYNC_LOG_AVG_STEP_90K;
    if (!forced && !countersDirty && !avgDrifted && !syncLogHeartbeat.TimedOut()) {
        nextSyncLog.Set(DECODER_SYNC_LOG_INTERVAL_MS);
        return;
    }
    // d= is the interval mean, not a point sample; lat= is GetSyncLatency90k() (time to scanout + active knob), so it
    // follows the vblank phase.
    const int64_t meanRawDelta90k =
        (rawDeltaCountSinceLog > 0) ? (rawDeltaSumSinceLog90k / rawDeltaCountSinceLog) : rawDelta90k;
    const auto meanTenths = static_cast<long long>(meanRawDelta90k * 10 / PTS_TICKS_PER_MS);
    const auto avgTenths = static_cast<long long>(smoothedDelta90k * 10 / PTS_TICKS_PER_MS);
    // aq is the lock-free GetQueueSizeRelaxed(): the exact IsQueueFull() takes queueMutex, and this hot thread
    // takes no audio lock for a log field. av (the feed's interleave) holds still while buf/aq swing, which tells
    // a feed property from a pipeline one; AVSYNC.md "Diagnostic log" lists the fields. Ungated (dsyslog):
    // rate-limited, and its counters sum up the gated per-event lines.
    const int64_t skew90k = streamAvSkew.load(std::memory_order_relaxed);
    dsyslog("vaapivideo/decoder: sync d=%+lld.%01lldms avg=%+lld.%01lldms av=%+lldms lat=%lldms buf=%zu aq=%zu "
            "miss=%d drop=%d skip=%d",
            meanTenths / 10, std::abs(meanTenths % 10), avgTenths / 10, std::abs(avgTenths % 10),
            static_cast<long long>((skew90k == AV_NOPTS_VALUE ? 0 : skew90k) / PTS_TICKS_PER_MS),
            static_cast<long long>(latency90k / PTS_TICKS_PER_MS), jitterBuf.size(), ap->GetQueueSizeRelaxed(),
            drainMissCount, syncDropSinceLog, syncSkipSinceLog);
    rawDeltaSumSinceLog90k = 0;
    rawDeltaCountSinceLog = 0;
    drainMissCount = 0;
    syncDropSinceLog = 0;
    syncSkipSinceLog = 0;
    lastLoggedAvg90k = smoothedDelta90k;
    nextSyncLog.Set(DECODER_SYNC_LOG_INTERVAL_MS);
    syncLogHeartbeat.Set(DECODER_SYNC_LOG_HEARTBEAT_MS);
}

auto cVaapiDecoder::ResetSmoothedDelta() noexcept -> void {
    smoothedDeltaValid = false;
    smoothedDelta90k = 0;
    emaResidual90k = 0;
    warmupSampleCount = 0;
    warmupSampleSum90k = 0;
    rawDeltaSumSinceLog90k = 0;
    rawDeltaCountSinceLog = 0;
    hardAheadDebounce = 0;
    hardBehindDebounce = 0;
    catchingUp = false;
    catchUpDrops = 0;
    stableDelta90k = AV_NOPTS_VALUE;
    stableDeltaCapturedMs = 0;
    // Not lastCatchUpExitMs: this runs on many paths (no-clock freerun, hard-behind, catch-up exit), and a reset
    // here would pin "sinceCatchUp" at 0. PerformJitterFlush() clears it.
}

[[nodiscard]] auto cVaapiDecoder::SyncAndSubmitFrame(std::unique_ptr<VaapiFrame> frame) -> bool {
    if (!frame || !display) [[unlikely]] {
        return false;
    }

    const int64_t pts = frame->pts;
    // Snapshot once: a decode-thread rebuild may rewrite it; a stale value only perturbs this frame's pacing.
    const int frameDurMs = outputFrameDurationMs.load(std::memory_order_relaxed);

    // --- Trick mode ---
    // A deferred Play()-out-of-trick past its grace resolves here too (the loop-top call may not have run since
    // this frame became due) and leaves trickSpeed 0, so the frame re-anchors normal play; until then, trick pacing.
    if (trickSpeed.load(std::memory_order_acquire) != 0 && !PerformTrickExit()) {
        return SubmitTrickFrame(std::move(frame));
    }

    // Still picture: nothing to sync against; the sync logic would drop or delay it.
    if (frame->stillPicture) {
        if (pts != AV_NOPTS_VALUE) {
            PublishLastPts(pts);
        }
        return SubmitIfCurrent(std::move(frame));
    }

    // For GetLastPts(): the device STC behind VDR's position and mark math.
    if (pts != AV_NOPTS_VALUE) {
        PublishLastPts(pts);
    }

    // Freerun bypass: no audio processor, no PTS, or inside the post-Clear / trick-exit window.
    auto *const ap = audioProcessor.load(std::memory_order_acquire);
    if (!ap || pts == AV_NOPTS_VALUE) {
        TracePresent(pts, ap, "unsynced", /*paced=*/false, 0);
        return SubmitIfCurrent(std::move(frame));
    }
    if (freerunFrames.load(std::memory_order_relaxed) > 0) {
        freerunFrames.fetch_sub(1, std::memory_order_relaxed);
        // Reset the whole controller, so the old clock domain does not bleed into the new one.
        pendingDrops = 0;
        ResetSmoothedDelta();
        TracePresent(pts, ap, "freerun", /*paced=*/false, 0);
        return SubmitIfCurrent(std::move(frame));
    }

    // Snapshot latency once per frame; a mid-frame PCM<->passthrough flip must not change it.
    const int64_t latency = GetSyncLatency90k(ap);
    const int64_t clock = ap->GetClock();
    if (clock == AV_NOPTS_VALUE) {
        // No clock (ALSA, codec or device reset): freerun and reset the controller, or a stale-domain EMA fires a
        // bogus correction once the clock re-anchors. Sources that skip Clear()/NotifyAudioChange() rely on this.
        pendingDrops = 0;
        ResetSmoothedDelta();
        // Heartbeat cadence: freerun is a state, not an event; a video-only source would repeat it every interval.
        if (syncLogPending.exchange(false, std::memory_order_relaxed) ||
            (nextSyncLog.TimedOut() && syncLogHeartbeat.TimedOut())) {
            tsyslog("vaapivideo/decoder: sync freerun (no clock) buf=%zu", jitterBuf.size());
            nextSyncLog.Set(DECODER_SYNC_LOG_INTERVAL_MS);
            syncLogHeartbeat.Set(DECODER_SYNC_LOG_HEARTBEAT_MS);
        }
        TracePresent(pts, ap, "no-clock freerun", /*paced=*/false, 0);
        return SubmitIfCurrent(std::move(frame));
    }

    // One pending drop of an earlier burst (soft/hard-behind, catch-up follow-up); its trigger logged the count and
    // reset the EMA.
    if (pendingDrops > 0) {
        --pendingDrops;
        ++syncDropSinceLog;
        return true;
    }

    // rawDelta > 0 = video ahead. The EMA updates only outside catch-up, so spike drops do not poison it.
    const int64_t rawDelta = pts - clock - latency;

    // Catch-up: silent bulk drop until the delta is back inside the corridor.
    //   Spike entry:     raw < -2*HARD_THRESHOLD (~-400 ms); 2x guards against a lone outlier.
    //   Warmup entry:    raw < -2*CORRIDOR before the EMA is valid (a stale pre-roll backlog).
    //   Sustained entry: EMA < -2*CORRIDOR (~-100 ms), replay lag soft-behind cannot clear in its cooldown.
    //   Exit: raw > -CORRIDOR; ResetSmoothedDelta() forces a fresh warmup before re-entry (no ping-pong).
    if (catchingUp) {
        // Exit at -CORRIDOR, not +halfFrame: a drop gains on the clock only while jitterBuf holds cached frames (a
        // fast pop). Once drained, each drop waits a VPP cycle, and on marginal hardware (UHD upscale at ~50 fps)
        // the clock advances as fast as the PTS: +halfFrame would never be reached and catch-up would drop every
        // new frame. -CORRIDOR is reachable from any typical entry; the residual stays below lip-sync perception.
        if (rawDelta > -DECODER_SYNC_CORRIDOR_90K) {
            // Target: with a seek hint (same pipeline), the converged pre-seek offset, which does not depend on the
            // position, so nothing settles afterward. Without one (channel switch, first play), half a frame past
            // the clock: with no positive margin, a drain rate slightly below the audio rate erodes the gain, the
            // head drifts back past -HARD_THRESHOLD within seconds, DropStaleJitterFrames() drops it, and catch-up
            // re-enters in a loop. The margin buys drift headroom per cycle.
            const int64_t frameDur90k = static_cast<int64_t>(frameDurMs) * PTS_TICKS_PER_MS;
            const int64_t halfFrame90k = frameDur90k / 2;
            const bool haveHint = (seekHintDelta90k != AV_NOPTS_VALUE);
            // The hint stays in (-CORRIDOR, +CORRIDOR], as clamped at capture: the lower bound keeps it out of the
            // catch-up zone; the upper one is CORRIDOR, not halfFrame, as low-fps content (15 fps on 50 Hz) settles
            // well above halfFrame through its normal soft-ahead pacing, and a halfFrame clamp would leave the EMA
            // drifting back up for seconds. Without a measured offset the cold start keeps +halfFrame.
            const int64_t hintClamped = haveHint ? std::clamp<int64_t>(seekHintDelta90k, -DECODER_SYNC_CORRIDOR_90K + 1,
                                                                       DECODER_SYNC_CORRIDOR_90K)
                                                 : halfFrame90k;
            const int64_t targetRaw = haveHint ? hintClamped : halfFrame90k;
            const int64_t shift = std::max<int64_t>(0, targetRaw - rawDelta);
            // Cap the follow-up at 8 frames (160 ms at 50 fps): it covers the -CORRIDOR..+CORRIDOR swing, and a
            // catch-up that cannot reach the target does not burn dozens of frames at the corridor edge.
            const int followUpDrops = std::min<int>(8, static_cast<int>((shift + frameDur90k - 1) / frameDur90k));
            const auto targetMs = static_cast<long long>(targetRaw / PTS_TICKS_PER_MS);
            const uint64_t exitNowMs = cTimeMs::Now();
            const uint64_t cycleWallMs = exitNowMs - catchUpStartMs;
            if (catchUpLogThisCycle) {
                tsyslog("vaapivideo/decoder: catch-up complete dropped=%d wall=%llums exit-raw=%+lldms "
                        "follow-up=%d (target=%+lldms%s)",
                        catchUpDrops, static_cast<unsigned long long>(cycleWallMs),
                        static_cast<long long>(rawDelta / PTS_TICKS_PER_MS), followUpDrops, targetMs,
                        haveHint ? "/hint" : "");
            } else {
                ++suppressedCatchUpCycles;
                suppressedCatchUpDrops += catchUpDrops;
                suppressedCatchUpWallMs += cycleWallMs;
                if (nextCatchUpSummaryMs == 0) {
                    // First suppression of this run -- schedule the periodic summary.
                    nextCatchUpSummaryMs = exitNowMs + DECODER_SYNC_CATCHUP_SUMMARY_INTERVAL_MS;
                } else if (exitNowMs >= nextCatchUpSummaryMs) {
                    // Still cycling at the interval: log "sustained" and reset the aggregate to one interval.
                    isyslog(
                        "vaapivideo/decoder: catch-up cycling sustained -- cycles=%d drops=%d wall=%llums in %dms, the "
                        "decoder cannot keep up",
                        suppressedCatchUpCycles, suppressedCatchUpDrops,
                        static_cast<unsigned long long>(suppressedCatchUpWallMs),
                        DECODER_SYNC_CATCHUP_SUMMARY_INTERVAL_MS);
                    suppressedCatchUpCycles = 0;
                    suppressedCatchUpDrops = 0;
                    suppressedCatchUpWallMs = 0;
                    nextCatchUpSummaryMs = exitNowMs + DECODER_SYNC_CATCHUP_SUMMARY_INTERVAL_MS;
                }
            }
            catchingUp = false;
            catchUpDrops = 0;
            lastCatchUpExitMs = exitNowMs;
            ResetSmoothedDelta();
            // Arm the follow-up only when jitterBuf holds enough cached frames: a cached drop is a fast pop that gains
            // a frame on the clock, but on a drained pipeline each drop waits a VPP cycle while audio advances a
            // frame, so the burst would discard good frames for no gain and pin buf at 1. There the next frame is
            // submitted normally and the cushion rebuilds.
            pendingDrops = (jitterBuf.size() > static_cast<size_t>(followUpDrops)) ? followUpDrops : 0;
        } else {
            ++catchUpDrops;
            ++syncDropSinceLog;
            return true;
        }
    } else if (rawDelta < -2 * DECODER_SYNC_HARD_THRESHOLD_90K) {
        if (EnterCatchUp()) {
            tsyslog("vaapivideo/decoder: catch-up entered (spike) raw=%+lldms",
                    static_cast<long long>(rawDelta / PTS_TICKS_PER_MS));
        }
        return true;
    } else if (!smoothedDeltaValid && rawDelta < -2 * DECODER_SYNC_CORRIDOR_90K) {
        // Pre-warmup raw-based entry: drains a stale pre-roll backlog before it poisons the EMA.
        if (EnterCatchUp()) {
            tsyslog("vaapivideo/decoder: catch-up entered (warmup) raw=%+lldms",
                    static_cast<long long>(rawDelta / PTS_TICKS_PER_MS));
        }
        return true;
    } else if (smoothedDeltaValid && smoothedDelta90k < -2 * DECODER_SYNC_CORRIDOR_90K) {
        if (EnterCatchUp()) {
            tsyslog("vaapivideo/decoder: catch-up entered (sustained) avg=%+lldms raw=%+lldms",
                    static_cast<long long>(smoothedDelta90k / PTS_TICKS_PER_MS),
                    static_cast<long long>(rawDelta / PTS_TICKS_PER_MS));
        }
        return true;
    }

    UpdateSmoothedDelta(rawDelta);
    LogSyncStats(rawDelta, latency, ap);

    // Hard-behind: batch-drop the gap and reset the EMA. The 2-sample debounce ignores a lone GetClock() /
    // snd_pcm_delay outlier that would wipe ~1 s of EMA. A single drop would leave ~HARD_THRESHOLD pinned for the
    // cooldown; pendingDrops and the warmup serialize follow-up events, and the reseeded EMA lands in the corridor.
    if (rawDelta < -DECODER_SYNC_HARD_THRESHOLD_90K) [[unlikely]] {
        if (++hardBehindDebounce < 2) {
            return SubmitIfCurrent(std::move(frame));
        }
        hardBehindDebounce = 0;
        const int correctMs = static_cast<int>(-rawDelta / PTS_TICKS_PER_MS);
        const int totalDrops = std::max(1, (correctMs + (frameDurMs / 2)) / frameDurMs);
        pendingDrops = totalDrops - 1;
        ++syncDropSinceLog;
        tsyslog("vaapivideo/decoder: sync drop (hard-behind) pts=%lld raw=%+lldms thr=%lldms drops=%d",
                static_cast<long long>(pts), static_cast<long long>(rawDelta / PTS_TICKS_PER_MS),
                static_cast<long long>(DECODER_SYNC_HARD_THRESHOLD_90K / PTS_TICKS_PER_MS), totalDrops);
        ResetSmoothedDelta();
        return true;
    }
    hardBehindDebounce = 0;

    uint64_t preSleepMs = 0; // non-zero if a sleep occurred; used for post-submit EMA correction.

    // Hard-ahead: replay blocks via WaitForAudioCatchUp; live sleeps <= HARD_AHEAD_MAX_MS.
    // 2-sample debounce same as hard-behind: avoids a 500 ms freeze on a lone snd_pcm_delay spike.
    if (rawDelta > DECODER_SYNC_HARD_THRESHOLD_90K) {
        if (++hardAheadDebounce < 2) {
            return SubmitIfCurrent(std::move(frame));
        }
        hardAheadDebounce = 0;
        if (!liveMode.load(std::memory_order_relaxed)) {
            WaitForAudioCatchUp(ap, pts, latency, rawDelta);
            ++syncSkipSinceLog;
            tsyslog("vaapivideo/decoder: sync skip (hard-ahead replay, post audio-catchup) pts=%lld raw=%+lldms",
                    static_cast<long long>(pts), static_cast<long long>(rawDelta / PTS_TICKS_PER_MS));
            pendingDrops = 0;
            syncCooldown.Set(DECODER_SYNC_COOLDOWN_MS);
            return SubmitIfCurrent(std::move(frame));
        }
        const int rawDeltaMs = static_cast<int>(rawDelta / PTS_TICKS_PER_MS);
        const int bigSleepMs = std::min(rawDeltaMs, DECODER_SYNC_HARD_AHEAD_MAX_MS);
        preSleepMs = cTimeMs::Now();
        if (display) {
            display->SetSyncSleeping(true);
        }
        cCondWait::SleepMs(bigSleepMs + frameDurMs);
        if (display) {
            display->SetSyncSleeping(false);
        }
        ++syncSkipSinceLog;
        tsyslog("vaapivideo/decoder: sync skip (hard-ahead live) pts=%lld raw=%+lldms slept=%dms",
                static_cast<long long>(pts), static_cast<long long>(rawDelta / PTS_TICKS_PER_MS),
                bigSleepMs + frameDurMs);
        pendingDrops = 0;
        syncCooldown.Set(DECODER_SYNC_COOLDOWN_MS);
    } else {
        hardAheadDebounce = 0;
    }

    // Soft corridor: |EMA| > CORRIDOR means real drift, not noise. The EMA triggers, the raw delta sizes the
    // correction (the actual gap, not the lagging mean). Behind: a drop burst and an EMA reset, a smaller
    // hard-behind. Ahead: one sleep. The cooldown rate-limits both.
    if (syncCooldown.TimedOut() && smoothedDeltaValid) {
        const int64_t absDelta90k = smoothedDelta90k < 0 ? -smoothedDelta90k : smoothedDelta90k;
        if (absDelta90k > DECODER_SYNC_CORRIDOR_90K) {
            const int correctMs =
                std::min(static_cast<int>(std::abs(rawDelta) / PTS_TICKS_PER_MS), DECODER_SYNC_CORRECTION_MAX_MS);
            syncCooldown.Set(DECODER_SYNC_COOLDOWN_MS);

            if (smoothedDelta90k < 0) {
                const int totalDrops = std::max(1, (correctMs + (frameDurMs / 2)) / frameDurMs);
                pendingDrops = totalDrops - 1;
                const auto triggerAvgMs = static_cast<long long>(smoothedDelta90k / PTS_TICKS_PER_MS);
                ++syncDropSinceLog;
                tsyslog("vaapivideo/decoder: sync drop (soft-behind) pts=%lld raw=%+lldms avg=%+lldms corr=%dms "
                        "drops=%d",
                        static_cast<long long>(pts), static_cast<long long>(rawDelta / PTS_TICKS_PER_MS), triggerAvgMs,
                        correctMs, totalDrops);
                ResetSmoothedDelta();
                return true;
            }
            // Ahead: sleep once; EMA feedback applied from measured elapsed after SubmitFrame.
            preSleepMs = cTimeMs::Now();
            if (display) {
                display->SetSyncSleeping(true);
            }
            cCondWait::SleepMs(correctMs + frameDurMs);
            if (display) {
                display->SetSyncSleeping(false);
            }
            ++syncSkipSinceLog;
            tsyslog("vaapivideo/decoder: sync skip (soft-ahead) pts=%lld raw=%+lldms avg=%+lldms slept=%dms",
                    static_cast<long long>(pts), static_cast<long long>(rawDelta / PTS_TICKS_PER_MS),
                    static_cast<long long>(smoothedDelta90k / PTS_TICKS_PER_MS), correctMs + frameDurMs);
        }
    }

    TracePresent(pts, ap, "paced", /*paced=*/true, rawDelta);
    const bool submitted = SubmitIfCurrent(std::move(frame));
    if (preSleepMs != 0) {
        // EMA feedback: subtract measured shift (elapsed - frameDur); std::max guards underflow.
        const auto elapsedMs = static_cast<int>(cTimeMs::Now() - preSleepMs);
        const int extraMs = std::max(0, elapsedMs - frameDurMs);
        // Snapshot the pre-correction EMA as the seek hint: the `-=` below makes smoothedDelta90k transient through
        // the recovery window (~3 s at 15 fps), and a FlushForSeek() inside it would seed the post-seek EMA from
        // that. The stamp ages the snapshot out after DECODER_SYNC_HINT_AGE_MAX_MS.
        if (smoothedDeltaValid) {
            stableDelta90k = smoothedDelta90k;
            stableDeltaCapturedMs = cTimeMs::Now();
        }
        smoothedDelta90k -= static_cast<int64_t>(extraMs) * PTS_TICKS_PER_MS;
        // The gap around this submit was a deliberate sleep, not starvation: skip the next miss check.
        sleptInLastSubmit = true;
    }
    return submitted;
}

auto cVaapiDecoder::UpdateSmoothedDelta(int64_t rawDelta90k) noexcept -> void {
    // Phase 1: an N-sample mean seeds the EMA (alternating field stamps of deinterlaced 50p skew early samples).
    // Phase 2: residual-accumulator EMA, alpha = 1/DECODER_SYNC_EMA_SAMPLES.
    // INVARIANT: once per output frame; a second call site changes the reaction time.
    rawDeltaSumSinceLog90k += rawDelta90k;
    ++rawDeltaCountSinceLog;

    if (!smoothedDeltaValid) {
        // Fast start: a FlushForSeek() left the converged pre-seek offset; seed the EMA from it and skip the warmup.
        // One-shot: later resets (no-clock freerun, hard-behind, a later catch-up exit) warm up from real samples.
        // A catch-up exit before this point may already have used it as its target: the same shot, a step earlier.
        if (seekHintDelta90k != AV_NOPTS_VALUE) {
            smoothedDelta90k = seekHintDelta90k;
            seekHintDelta90k = AV_NOPTS_VALUE;
            smoothedDeltaValid = true;
            warmupSampleCount = 0;
            warmupSampleSum90k = 0;
            emaResidual90k = 0;
            return;
        }
        warmupSampleSum90k += rawDelta90k;
        ++warmupSampleCount;
        if (warmupSampleCount < DECODER_SYNC_WARMUP_SAMPLES) {
            return;
        }
        smoothedDelta90k = warmupSampleSum90k / warmupSampleCount;
        smoothedDeltaValid = true;
        warmupSampleCount = 0;
        warmupSampleSum90k = 0;
        emaResidual90k = 0;
        return;
    }
    // Residual accumulator: no integer truncation stall when |diff| < DECODER_SYNC_EMA_SAMPLES ticks.
    const int64_t diff = rawDelta90k - smoothedDelta90k;
    emaResidual90k += diff;
    const int64_t step = emaResidual90k / DECODER_SYNC_EMA_SAMPLES;
    smoothedDelta90k += step;
    emaResidual90k -= step * DECODER_SYNC_EMA_SAMPLES;
}

auto cVaapiDecoder::WaitForAudioCatchUp(cAudioProcessor *ap, int64_t pts, int64_t latency, int64_t delta) -> void {
    tsyslog("vaapivideo/decoder: sync ahead d=%+lldms -- waiting for audio",
            static_cast<long long>(delta / PTS_TICKS_PER_MS));

    // Cap = delta + 1 s headroom, max 5 s: prevents a dead audio path from blocking indefinitely.
    const int64_t maxWaitMs = std::min<int64_t>((delta / PTS_TICKS_PER_MS) + 1000, 5000LL);
    const cTimeMs deadline(static_cast<int>(maxWaitMs));

    // A deliberate pause: the display's underrun detector must not count the re-presents.
    if (display) {
        display->SetSyncSleeping(true);
    }
    while (!deadline.TimedOut() && !stopping.load(std::memory_order_relaxed)) {
        // A flush or audio change arms freerunFrames: bail, so the new clock domain starts fresh.
        if (freerunFrames.load(std::memory_order_relaxed) > 0) {
            break;
        }
        const int64_t freshClock = ap->GetClock();
        if (freshClock == AV_NOPTS_VALUE) {
            break;
        }
        const int64_t remaining90k = pts - freshClock - latency;
        if (remaining90k <= 0) {
            break;
        }
        // Chunks of the remaining gap, 10 ms to DECODER_IDLE_WAIT_MS: each wake re-checks stopping, freerun and the
        // clock, so a Clear() or Shutdown() ends this multi-second wait within one chunk.
        cCondWait::SleepMs(
            static_cast<int>(std::clamp<int64_t>(remaining90k / PTS_TICKS_PER_MS, 10, DECODER_IDLE_WAIT_MS)));
    }
    if (display) {
        display->SetSyncSleeping(false);
    }

    // The long gap was a deliberate wait, not starvation: skip the next miss check.
    sleptInLastSubmit = true;
    ResetSmoothedDelta();
    syncCooldown.Set(DECODER_SYNC_COOLDOWN_MS);
    syncLogPending.store(true, std::memory_order_relaxed);
}
