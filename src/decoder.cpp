// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file decoder.cpp
 * @brief Threaded VAAPI decoder with VPP filter graph and audio-mastered A/V sync.
 *
 * Pipeline, for live and replay alike (two threads, so a slow 4K VPP step never stalls presentation):
 *   EnqueueData() -> packetQueue -> Action() [decode thread]: VAAPI decode -> filter graph -> handoffQueue
 *   PresentAction() [present thread]: handoffQueue -> jitterBuffer -> SyncAndSubmitFrame() -> display
 *
 * Filters: [bwdif|deinterlace_vaapi] -> scale_vaapi by default; AVSYNC.md "Filter pipeline" has both chains
 * and the opt-in filters. The VPP nodes are probed per GPU at device init (caps.cpp).
 *
 * Sync (audio-master, four regimes; constants without their DECODER_SYNC_ prefix and unit):
 *   freerun  -- no clock / post-event window             -> submit unpaced
 *   catch-up -- raw < -2xHARD_THRESHOLD (or EMA, before  -> silent bulk drop until in-range
 *               warmup raw, < -2xCORRIDOR)
 *   hard     -- |raw| > HARD_THRESHOLD                   -> behind: drop the gap, reset the EMA
 *                                                           ahead: replay blocks, live sleeps once
 *   soft     -- |EMA| > CORRIDOR, cooldown OK            -> correctMs = min(|raw|, CORRECTION_MAX)
 *                                                           behind: drop correctMs, reset the EMA
 *                                                           ahead: sleep correctMs + one frame, EMA
 *                                                           adjusted by the measured effect
 *
 * Threading (lock order and the handoffMutex rules: decoder.h, SYNCHRONIZATION): the decode thread never takes
 * parserMutex and EnqueueData() never takes codecMutex, so the feed never waits behind VAAPI. jitterBuffer and the
 * sync controller belong to the present thread; other threads reach them through atomics applied at the top of
 * PresentAction().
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

// --- Packet and present queues ---
/// Fallback bound of the decode and present waits. Every producer and control path broadcasts its condvar, so this only
/// covers a broadcast racing a loop's lock-free reads and what nothing broadcasts (AV-delay knob, audio clock), and
/// paces loopTickCallback. Do not lower it toward a poll.
constexpr int DECODER_IDLE_WAIT_MS = 100;
constexpr size_t DECODER_QUEUE_CAPACITY = 200; ///< Decode queue depth, ~4 s at 50 fps; overflow drops oldest
constexpr int DECODER_SUBMIT_TIMEOUT_MS = 100; ///< VSync backpressure budget inside display->SubmitFrame()

// --- Decode output ---
/// Most frames one decoded picture becomes: two at field-rate deinterlacing. The backpressure keeps room for both, or
/// the second field would pass the cap and be dropped.
constexpr size_t DECODER_BATCH_MAX_FRAMES = 2;
/// Most frames an EOS codec drain flushes: the reorder delay and the deinterlacer's look-ahead, doubled at field rate.
constexpr size_t DECODER_EOS_FLUSH_MAX_FRAMES = 8;
/// Most MPEG-1/2 pictures dropped after a Clear() while waiting for an I-picture (~4 s at 25 fps), as an intra-refresh
/// stream has none.
constexpr size_t DECODER_RESYNC_DROP_LIMIT = 100;

// --- Filter rebuild ---
/// Quiet window before a RequestFilterRebuild() burst rebuilds the graph: swallows the several ScaleVideo() calls of a
/// skin's menu transition without visibly lagging a real resize.
constexpr uint64_t DECODER_REBUILD_DEBOUNCE_MS = 150;
constexpr uint64_t DECODER_REBUILD_DEFER_MAX_MS = 500; ///< Cap on the deferral, so endless requests still rebuild

// --- Sync controller: catch-up ---
/// Min interval between catch-up log pairs, against floods from sustained cycling (VVC software decode); suppressed
/// cycles go into a summary.
constexpr int DECODER_CATCHUP_LOG_MS = 2000;
constexpr int DECODER_CATCHUP_SUMMARY_MS = 10000; ///< Summary interval while catch-up keeps cycling

// --- Sync controller: corridor, EMA, hard transients ---
constexpr int DECODER_SYNC_COOLDOWN_MS = 5000; ///< Min interval between soft corrections: 5x the EMA time constant
/// Soft half-width: 50 ms, below the ~80 ms lip-sync perception threshold.
constexpr int64_t DECODER_SYNC_CORRIDOR_90K = 50 * PTS_TICKS_PER_MS;
constexpr int DECODER_SYNC_EMA_SAMPLES = 50;        ///< EMA alpha = 1/N (~= 1 s at 50 fps)
constexpr int DECODER_SYNC_FREERUN_FRAMES = 1;      ///< Unpaced frames after Clear() / track switch / trick-exit
constexpr int DECODER_SYNC_HARD_AHEAD_MAX_MS = 500; ///< Live hard-ahead sleep cap, against upstream queue overflow
/// Hard-transient threshold, 200 ms: beyond it one soft correction cannot recover.
constexpr int64_t DECODER_SYNC_HARD_THRESHOLD_90K = 200 * PTS_TICKS_PER_MS;
/// Soft-correction cap: the hard threshold, so one event clears any offset below it.
constexpr int DECODER_SYNC_CORRECTION_MAX_MS = static_cast<int>(DECODER_SYNC_HARD_THRESHOLD_90K / PTS_TICKS_PER_MS);
/// Max age of a stableDelta90k snapshot as seek hint. Equal to the cooldown: without a correction in that window,
/// smoothedDelta90k is at its own steady state and the better seed.
constexpr int DECODER_SYNC_HINT_AGE_MAX_MS = DECODER_SYNC_COOLDOWN_MS;
constexpr int DECODER_SYNC_WARMUP_SAMPLES = 50; ///< Their mean seeds the EMA, averaging out the 50p deinterlace bias

// --- Sync controller: log ---
/// EMA drift since the last sync line that justifies a new one: 1 ms, as smaller wobble buries real events.
constexpr int64_t DECODER_SYNC_LOG_AVG_STEP_90K = PTS_TICKS_PER_MS;
/// Max silence between sync lines, as a sign of life: corrections and drift log on their own.
constexpr uint64_t DECODER_SYNC_LOG_HEARTBEAT_MS = 60000;
constexpr int DECODER_SYNC_LOG_MS = 2000;             ///< Sync-stats evaluation cadence (not every check emits a line)
constexpr uint64_t DECODER_SYNC_LOG_TRACE_MS = 30000; ///< Max silence while tracing, to show the steady state too

// --- Presentation drain ---
// DECODER_RESERVE_CAPACITY lives in decoder.h, as device.cpp checks its backpressure gate against it.
/// Drop a head more than this far ahead of the audio clock: a real PTS discontinuity (ATTA anchor swap, PCR break,
/// stale snd_pcm_delay() clamp). Must stay above legitimate offsets: a TS live recording can lead audio by ~1500 ms
/// after a channel switch. Mediaplayer streams are aligned at the source (cVaapiMediaSource::PopulateStreamInfo()).
constexpr int64_t DECODER_DRAIN_FUTURE_MAX_MS = 3000;
/// Grace after a flush before drain gaps count as misses: the pipeline stalls legitimately (filter rebuild, HDMI
/// retrain, audio re-anchor). Mirrors the display's DISPLAY_WARMUP_GRACE_MS.
constexpr uint64_t DECODER_DRAIN_MISS_GRACE_MS = 3000;
/// How long the drain holds frames for the audio clock to anchor before it freeruns, so post-seek frames do not run
/// ahead of the clock at VSync rate. Entered only once audio was queued since the Clear(), as none may come; bounded,
/// so audio that never anchors cannot freeze video.
constexpr uint64_t DECODER_NO_CLOCK_HOLD_MS = 1500;

// --- Trick play ---
/// Content one slow-reverse step may count (~one broadcast GOP). After a discontinuity, better faster than 1/speed than
/// one picture held for many seconds.
constexpr uint64_t DECODER_REVERSE_STEP_MAX_MS = 1000;
/// Nominal content per reverse step, as dvbplayer.c steps back 0.4 * fps frames to an I-frame; slow reverse's fallback
/// without two PTS.
constexpr uint64_t DECODER_REVERSE_STEP_MS = 400;
constexpr uint64_t DECODER_TRICK_HOLD_MIN_MS = 10; ///< Floor on a PTS-derived hold: a near-zero step would free-run
/// Ceiling on a PTS-derived fast or slow-forward hold, as a discontinuity (recording join, PCR break) can measure
/// minutes; slow reverse has DECODER_REVERSE_STEP_MAX_MS.
constexpr uint64_t DECODER_TRICK_HOLD_MAX_MS = 2000;
constexpr uint64_t DECODER_TRICK_HOLD_DEFAULT_MS = 20; ///< Fast-trick hold without two PTS, ~one field at 50 Hz

// --- Stream-start trace ---
// Milestones of cVaapiDecoder::startTrace; see StreamStartTrace in common.h.
constexpr uint32_t TRACE_DECODED = 1U << 0;   ///< First frame out of the codec + filter (decode thread)
constexpr uint32_t TRACE_PRESENTED = 1U << 1; ///< First frame handed to the display (usually freerun)
constexpr uint32_t TRACE_PACED = 1U << 2;     ///< First clock-gated submit: A/V locked from here on

} // namespace

// ============================================================================
// === STRUCTURES ===
// ============================================================================

VaapiFrame::~VaapiFrame() noexcept {
    // graphToken dies after this body and so after the surface, as the VA driver requires (see FilterGraphToken).
    if (avFrame && ownsFrame) {
        av_frame_free(&avFrame);
    }
}

// ============================================================================
// === DECODER ===
// ============================================================================

cVaapiDecoder::cVaapiDecoder(cVaapiDisplay *displayPtr, VaapiContext *vaapiContextPtr)
    : cThread("vaapivideo/decoder"), display(displayPtr), vaapiContext(vaapiContextPtr) {}

cVaapiDecoder::~cVaapiDecoder() noexcept { Shutdown(); }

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

    // Before Start(), so the spawned threads see a clean state.
    stopping.store(false, std::memory_order_release);
    hasExited.store(false, std::memory_order_release);
    presentExited.store(false, std::memory_order_release);
    initialized.store(true, std::memory_order_release);
    // Presenter first, so it waits on handoffCondition before the first handoff. On failure both threads count as
    // exited, so Shutdown() returns at once.
    if (!presenter.Start()) {
        esyslog("vaapivideo/decoder: failed to start presentation thread");
        hasExited.store(true, std::memory_order_release);
        presentExited.store(true, std::memory_order_release);
        initialized.store(false, std::memory_order_release);
        return false;
    }
    // Action() never runs, so hasExited would stay false and Shutdown() wait out SHUTDOWN_TIMEOUT_MS: mark it exited
    // and stop the running presenter.
    if (!Start()) { // decode thread
        esyslog("vaapivideo/decoder: failed to start decode thread");
        hasExited.store(true, std::memory_order_release);
        initialized.store(false, std::memory_order_release);
        stopping.store(true, std::memory_order_release);
        {
            const cMutexLock handoffLock(&handoffMutex);
            handoffCondition.Broadcast();
        }
        presenter.Stop(3);
        presentExited.store(true, std::memory_order_release);
        return false;
    }
    return true;
}

[[nodiscard]] auto cVaapiDecoder::IsInitialized() const noexcept -> bool {
    return initialized.load(std::memory_order_acquire);
}

auto cVaapiDecoder::SetAudioProcessor(cAudioProcessor *audio) -> void {
    audioProcessor.store(audio, std::memory_order_release);
}

auto cVaapiDecoder::SetFormatCallback(std::function<void(uint32_t, uint32_t, uint32_t)> callback) -> void {
    // Set once before the decode thread starts, which therefore reads it without a lock.
    formatCallback = std::move(callback);
}

auto cVaapiDecoder::SetLoopTickCallback(std::function<void()> callback) -> void {
    loopTickCallback = std::move(callback);
}

auto cVaapiDecoder::Shutdown() -> void {
    // Idempotent: the first caller signals and cancels, every caller waits and drains. Afterward (barring a join
    // timeout) callers may tear down the codec context, hw_frames_ctx and the surfaces.
    const bool wasStopping = stopping.exchange(true, std::memory_order_acq_rel);
    // Close the public gate to a concurrent OpenCodecWithInfo(); the feeds check stopping.
    initialized.store(false, std::memory_order_release);
    if (!wasStopping) {
        dsyslog("vaapivideo/decoder: shutting down");
    }

    if (!wasStopping) {
        // Decode first: stop the producer before joining the consumer, so the present thread can drain the handed-off
        // frames.
        {
            const cMutexLock lock(&packetMutex);
            packetCondition.Broadcast();
        }
        {
            const cMutexLock lock(&handoffMutex);
            handoffCondition.Broadcast(); // present thread parked on the due-gate wait
            handoffNotFull.Broadcast();   // decode thread parked on backpressure
        }
        // cThread::Running() is unfenced; the exit flags (true while no thread runs) tell which loop to cancel.
        if (!hasExited.load(std::memory_order_acquire)) {
            Cancel(3);
        }
        if (!presentExited.load(std::memory_order_acquire)) {
            presenter.Stop(3);
        }
    }

    // Every caller waits, so a second Shutdown() cannot reach the clears below while a thread still drains frames.
    // Separate deadlines, so a slow decode join does not eat the presenter's budget; the re-broadcasts guard against a
    // lost wakeup.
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

    // Only now: a packet enqueued after the decode thread's last stopping check would leak (the queue holds raw
    // pointers), and handed-off frames pin VAAPI surfaces.
    ClearQueue();
    {
        const cMutexLock lock(&handoffMutex);
        handoffQueue.clear();
        // jitterBuffer is presenter-owned, but its frames pin surfaces that callers expect freed. Skipped when the
        // presenter was killed by pthread_cancel (presentExited never set), as its state may be mid-mutation.
        // handoffMutex serializes concurrent Shutdown() callers here.
        if (presentExited.load(std::memory_order_acquire)) {
            jitterBuffer.clear();
        }
    }
}

// ============================================================================
// === CODEC ===
// ============================================================================

namespace {

/// True if @p codec decodes on a VAAPI hw_device_ctx. avcodec_find_decoder()'s default may be software-only (libdav1d /
/// libvpx in typical FFmpeg builds).
[[nodiscard]] auto HasVaapiHwConfig(const AVCodec *codec) noexcept -> bool {
    if (codec == nullptr) {
        return false;
    }
    for (int i = 0;; ++i) {
        const AVCodecHWConfig *hwConfig = avcodec_get_hw_config(codec, i);
        if (hwConfig == nullptr) {
            return false;
        }
        if ((hwConfig->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) != 0 &&
            hwConfig->device_type == AV_HWDEVICE_TYPE_VAAPI) {
            return true;
        }
    }
}

/// First registered decoder for @p codecId that passes HasVaapiHwConfig(); nullptr = decode in software.
[[nodiscard]] auto FindVaapiDecoder(AVCodecID codecId) noexcept -> const AVCodec * {
    void *iter = nullptr;
    while (const AVCodec *codec = av_codec_iterate(&iter)) {
        if (av_codec_is_decoder(codec) != 0 && codec->id == codecId && HasVaapiHwConfig(codec)) {
            return codec;
        }
    }
    return nullptr;
}

/// AVCodecContext::get_format callback pinning the output to VAAPI surfaces; without it FFmpeg may silently fall back
/// to SW frames.
[[nodiscard]] auto SelectVaapiPixelFormat(AVCodecContext * /*ctx*/, const AVPixelFormat *formats) -> AVPixelFormat {
    for (const AVPixelFormat *format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == AV_PIX_FMT_VAAPI) {
            return AV_PIX_FMT_VAAPI;
        }
    }
    return AV_PIX_FMT_NONE;
}

} // namespace

[[nodiscard]] auto cVaapiDecoder::OpenCodecWithInfo(const VideoStreamInfo &info) -> bool {
    // Both contexts reopen as one step.
    const cMutexLock codecLock(&codecMutex);
    const cMutexLock parserLock(&parserMutex);

    if (!initialized.load(std::memory_order_acquire) || stopping.load(std::memory_order_acquire)) [[unlikely]] {
        dsyslog("vaapivideo/decoder: not initialized or shutting down");
        return false;
    }

    const AVCodec *decoder = avcodec_find_decoder(info.codecId);
    if (!decoder) [[unlikely]] {
        esyslog("vaapivideo/decoder: no decoder for %s", avcodec_get_name(info.codecId));
        return false;
    }

    // STREAM_VIDEO_BACKEND_TABLE (stream.h) maps codec/profile/depth to a GpuCaps member, nullptr for SW-only. Adding a
    // codec = one row there + one probe in caps.cpp.
    bool useHwDecode = false;
    if (const auto capFlag = SelectVideoBackendCap(info); capFlag != nullptr) {
        useHwDecode = vaapiContext->caps.*capFlag;
    }

    // A VA profile is not enough: for AV1/VP9 avcodec_find_decoder() returns the software-only libdav1d/libvpx in most
    // distro builds. Switch to a sibling with a VAAPI HW config; without one, the original decodes in software.
    if (useHwDecode) {
        if (const AVCodec *hwDecoder = FindVaapiDecoder(info.codecId); hwDecoder != nullptr) {
            decoder = hwDecoder;
        } else {
            useHwDecode = false;
        }
    }

    // The same codec ID can still change bit depth (Main -> Main10 flips the STREAM_VIDEO_BACKEND_TABLE row) or
    // extradata.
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
        // A reused context spans an MPEG-2 -> MPEG-2 switch: refresh the hint for the graph rebuild.
        streamInterlaced = info.streamInterlaced;
        fieldPictures = false;
        // VP9/AV1 carry no extradata, so different files share this context: stale hints would give the new graph and
        // HDR_OUTPUT_METADATA the old file's mastering data and fps. codecCtx->color_* too, as FFmpeg stamps them onto
        // frames without own tags, which ApplyColorHints() then skips.
        codecCtx->color_primaries = info.primaries;
        codecCtx->color_trc = info.transfer;
        codecCtx->colorspace = info.colorSpace;
        codecCtx->color_range = info.range;
        hintColorPrimaries = info.primaries;
        hintColorTransfer = info.transfer;
        hintColorSpace = info.colorSpace;
        hintColorRange = info.range;
        hintHasMastering = info.hasMastering;
        hintMastering = info.mastering;
        hintHasContentLight = info.hasContentLight;
        hintContentLight = info.contentLight;
        // Without a rate 0/1: pace at DVB 50/1, not at the previous file's rate.
        hintFrameRate = (info.fpsNum > 0 && info.fpsDen > 0) ? AVRational{.num = info.fpsNum, .den = info.fpsDen}
                                                             : AVRational{.num = 0, .den = 1};
        codecCtx->framerate = hintFrameRate;
        return true;
    }
    forceCodecReopen = false;

    // Full teardown: the filter graph holds a hw_frames_ctx reference tied to the old context.
    parserCtx.reset();
    {
        // vaDriverMutex: vaDestroyContext() and the VPP teardown are VA API calls.
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        codecCtx.reset();
        RetireFilterGraph(/*compactRebuild=*/false);
    }
    currentCodecId = AV_CODEC_ID_NONE;
    mpeg2DisplaySizeTaken = false; // a fresh context has no display size
    streamInterlaced = false;
    fieldPictures = false;
    hasLoggedFirstFrame.store(false, std::memory_order_relaxed);
    // The starvation tiers fire at most once per codec open.
    starvationWarned.store(false, std::memory_order_relaxed);
    starvationWarnedLong.store(false, std::memory_order_relaxed);
    packetsSinceOpen.store(0, std::memory_order_relaxed);
    keyPacketsSinceOpen.store(0, std::memory_order_relaxed);
    codecOpenTimeMs.store(cTimeMs::Now(), std::memory_order_relaxed);

    // No extradata marks the PES path, a NAL stream that needs a parser; the mediaplayer's demuxed AUs bypass it.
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

    // VP9/AV1 often lack a bitstream rate, for which the filter chain would assume DVB 50/1. Kept apart from the codec
    // seed, which libdav1d resets to 0/1 at open and on each sequence header.
    hintFrameRate = (info.fpsNum > 0 && info.fpsDen > 0) ? AVRational{.num = info.fpsNum, .den = info.fpsDen}
                                                         : AVRational{.num = 0, .den = 1};
    decoderCtx->framerate = hintFrameRate;

    // VP9/AV1 signal HDR transfer/primaries only in the container, not the bitstream. Seed the codec color fields so
    // FFmpeg stamps them onto every frame; UNSPECIFIED on the PES path leaves the in-bitstream VUI authoritative.
    decoderCtx->color_primaries = info.primaries;
    decoderCtx->color_trc = info.transfer;
    decoderCtx->colorspace = info.colorSpace;
    decoderCtx->color_range = info.range;

    // Second net after the decode: a decoder may overwrite the seed from an UNSPECIFIED VUI (HEVC/DV base layers), and
    // mastering/content-light have no AVCodecContext field.
    hintColorPrimaries = info.primaries;
    hintColorTransfer = info.transfer;
    hintColorSpace = info.colorSpace;
    hintColorRange = info.range;
    hintHasMastering = info.hasMastering;
    hintMastering = info.mastering;
    hintHasContentLight = info.hasContentLight;
    hintContentLight = info.contentLight;

    // mkv/mp4 store the parameter sets in the track header, not in every AU like DVB; FFmpeg needs them before
    // avcodec_open2().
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
        // The GPU parallelizes decode itself; slice threads would only contend on the VA driver.
        decoderCtx->thread_count = 1;

        decoderCtx->hw_device_ctx = av_buffer_ref(vaapiContext->hwDeviceRef);
        if (!decoderCtx->hw_device_ctx) [[unlikely]] {
            esyslog("vaapivideo/decoder: failed to reference the VAAPI device for %s", decoder->name);
            return false;
        }

        decoderCtx->get_format = SelectVaapiPixelFormat;
    }
    // SW decode: thread_count stays at lavc's auto (libdav1d honors it via FF_CODEC_CAP_AUTO_THREADS); hwupload still
    // brings the frames to VPP on the GPU.

    if (const int ret = avcodec_open2(decoderCtx.get(), decoder, nullptr); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/decoder: failed to open %s: %s", decoder->name, AvErr(ret).data());
        return false;
    }

    codecCtx = std::move(decoderCtx);
    currentCodecId = info.codecId;
    streamInterlaced = info.streamInterlaced;
    // The profile is unknown until the first SPS/VPS; DecodeOnePacket()'s first-frame log has it.
    isyslog("vaapivideo/decoder: opened %s decoder -- %s%s", decoder->name, useHwDecode ? "hardware" : "software",
            info.extradataSize > 0 ? ", extradata" : "");

    // Diagnostic only, to explain catch-up cycling: VVC rarely has a HW decoder, and AV1 at 1080p+ or HEVC at 4K in
    // software likely misses real time on consumer hardware.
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

/// True when the payload opens with an MPEG-1/2 picture, GOP, sequence or sequence-end header, as every new position
/// does (a seek, a DVD VOBU, a still). A cut picture continues without one; rarely its second field's picture header
/// follows, which reads as new data and costs the GOP, never a corrupt picture.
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

    // parserMutex only, so the feed runs concurrently with the decode thread (see decoder.h, SYNCHRONIZATION).
    const cMutexLock parserLock(&parserMutex);

    if (!codecCtx || !parserCtx) {
        return;
    }

    if (parserHeadKept) [[unlikely]] {
        parserHeadKept = false;
        // New data carries a PTS or opens with a header of its own; a cut picture's continuation has neither.
        if (pts != AV_NOPTS_VALUE || IsMpegPositionStart({data, size})) {
            RecreateParser(); // the kept head belongs to nothing that follows
            if (!parserCtx) [[unlikely]] {
                return; // re-init failed (logged): bail until the next codec open
            }
        } else {
            dsyslog("vaapivideo/decoder: Clear() cut the first picture -- the stream continues it, kept");
        }
    }

    // The PTS belongs to the first segment of each AU; the parser propagates it.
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

        // No progress (typical at MPEG-2 PES boundaries) would loop forever.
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
    // multi-PES I-frames. FlushParser() drains once all PES are in.
}

auto cVaapiDecoder::EnqueuePacket(const AVPacket *packet) -> void {
    // Container demuxers yield whole AUs: no parser, same trick/queue-depth policy as EnqueueData().
    if (!packet || stopping.load(std::memory_order_relaxed)) {
        return;
    }
    if (packet->pts != AV_NOPTS_VALUE) {
        lastEnqueuedPts.store(packet->pts, std::memory_order_relaxed); // feed position; see EnqueueData()
    }

    // parserMutex guards the codecCtx check, as whoever replaces codecCtx takes both mutexes. The decode thread holds
    // codecMutex for a whole decode + filter pass (~20 ms at interlaced 4K50): behind it, the demux cursor would submit
    // one packet per decoded frame, and the reserve would never build up.
    const cMutexLock parserLock(&parserMutex);
    if (!codecCtx) {
        return;
    }

    // FF keeps keyframes only; AV_PKT_FLAG_KEY stands in for the parser verdict of the PES path.
    if (trickSpeed.load(std::memory_order_acquire) != 0 && isTrickFastForward.load(std::memory_order_relaxed) &&
        (packet->flags & AV_PKT_FLAG_KEY) == 0) {
        return;
    }

    AVPacket *clone = av_packet_clone(packet);
    if (!clone) [[unlikely]] {
        return;
    }
    (void)PushPacketToQueue(clone, QueueDepth::Bounded);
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
// === FLUSH AND DRAIN ===
// ============================================================================

auto cVaapiDecoder::Clear() -> void {
    // Content boundary (channel switch, playlist advance): the new pipeline may have a different GPU-vs-audio offset,
    // so no seek hint survives.
    FlushPipeline(/*forSeek=*/false);
}

auto cVaapiDecoder::ClearQueue() -> void {
    const cMutexLock lock(&packetMutex);
    packetQueueGen.fetch_add(1, std::memory_order_relaxed);
    while (!packetQueue.empty()) {
        const std::unique_ptr<AVPacket, FreeAVPacket> dropped{packetQueue.front()};
        packetQueue.pop();
    }
    packetCondition.Broadcast();
}

auto cVaapiDecoder::DrainCodecAtEos(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void {
    if (!codecCtx) {
        return;
    }
    // NULL-packet EOS idiom; without the avcodec_flush_buffers() below the next packet would get AVERROR_EOF. EAGAIN
    // means output must be drained before the send is retried.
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
                FilterDecodedFrame(outFrames);
            }
            if (!drainedAny) {
                // EAGAIN with nothing to drain would loop forever; the codec is wedged.
                break;
            }
            continue;
        }
        if (sendRet < 0 && sendRet != AVERROR_EOF) [[unlikely]] {
            dsyslog("vaapivideo/decoder: avcodec_send_packet(NULL) failed during the drain: %s", AvErr(sendRet).data());
            break;
        }
        // Accepted or already at EOF: drain the remaining frames.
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
            FilterDecodedFrame(outFrames);
        }
        break;
    }
    {
        // vaDriverMutex: the hwaccel reset must not overlap the display thread's map on the same VADisplay.
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        FlushCodecAndFrames();
    }
}

auto cVaapiDecoder::FlushCodecAndFrames() -> void {
    // The flush drops the reference pictures, so the NOPTS label chain restarts with the next stamped frame.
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

auto cVaapiDecoder::FlushForSeek() -> void {
    // Same pipeline: the converged GPU-vs-audio offset does not depend on the position, so it survives as a fast-start
    // hint.
    FlushPipeline(/*forSeek=*/true);
}

auto cVaapiDecoder::FlushParser() -> void {
    const cMutexLock parserLock(&parserMutex);
    FlushParserLocked();
}

auto cVaapiDecoder::FlushPipeline(bool forSeek) -> void {
    // Both locks, so codec and parser reset as one step against the decode thread and any EnqueueData() parse.
    const cMutexLock codecLock(&codecMutex);
    const cMutexLock parserLock(&parserMutex);

    ClearQueue();

    {
        // vaDriverMutex: the hwaccel reset and the VPP teardown are VA API calls that race the display thread's PRIME
        // export.
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        FlushCodecAndFrames(); // codec stays open; the next I-frame continues without a reopen
        // A content boundary retires the graph: it may hold stale-PTS frames, and the next stream may need another
        // chain. A seek retires only an `fps=N` chain, which would fill the PTS jump with hundreds of stale duplicates,
        // a long catch-up cascade. Other chains hold at most 1-2 pre-seek fields (bwdif/yadif), and keeping them saves
        // the ~100 ms rebuild.
        if (!forSeek || filterChain.HasFpsFilter()) {
            RetireFilterGraph(/*compactRebuild=*/forSeek);
        }
    }
    // hasLoggedFirstFrame stays: only a codec open resets it.

    // A null parserCtx means the mediaplayer path; a parser added mid-stream would corrupt AU boundaries.
    if (parserCtx && currentCodecId != AV_CODEC_ID_NONE) {
        const bool mpegVideo = currentCodecId == AV_CODEC_ID_MPEG2VIDEO || currentCodecId == AV_CODEC_ID_MPEG1VIDEO;
        // A Clear() inside the first picture can be a player resetting the device while its data runs on (the dvd
        // plugin, at its first audio pack), and dropping the head would cost the first GOP. Keep it until the next
        // payload shows whether it continues the picture; an H.264/HEVC continuation looks like new data, hence
        // MPEG-1/2 only.
        if (firstAuPending && mpegVideo) {
            parserHeadKept = true;
        } else {
            RecreateParser();
        }
        // MPEG-1/2 fails every P/B picture without its references, each failure another codec flush. H.264/HEVC skip to
        // the next recovery point by themselves.
        resyncDropsLeft = mpegVideo ? DECODER_RESYNC_DROP_LIMIT : 0;
    } else if (currentCodecId == AV_CODEC_ID_NONE) {
        parserCtx.reset();
    }
    trickAwaitSecondField = false; // forget a pending PAFF field pair

    // Epoch before NOPTS: an in-flight PublishLastPts() then sees the new epoch and aborts or undoes, instead of
    // overwriting NOPTS.
    clearEpoch.fetch_add(1, std::memory_order_release);
    lastPts.store(AV_NOPTS_VALUE, std::memory_order_release);
    lastEnqueuedPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed); // new stream: no interleave measured yet
    streamAvSkew.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    codecDrainPending.store(false, std::memory_order_relaxed);
    stillPictureMode.store(false, std::memory_order_relaxed);

    // jitterBuffer and the EMA belong to the present thread, hence the deferred request. freerunFrames first, or that
    // thread could consume the flush without the budget and hold the first frame for the still-NOPTS clock, on a black
    // screen.
    freerunFrames.store(DECODER_SYNC_FREERUN_FRAMES, std::memory_order_relaxed);
    jitterFlushRequest.store(forSeek ? 2 : 1, std::memory_order_release);

    syncLogPending.store(true, std::memory_order_relaxed);

    // Safe under codecMutex and parserMutex, as handoffMutex leads only to vaDriverMutex.
    WakePresenter();
}

auto cVaapiDecoder::ReleasePendingAu() -> void {
    const cMutexLock parserLock(&parserMutex);
    if (!codecCtx || !parserCtx || currentCodecId == AV_CODEC_ID_NONE) {
        return;
    }
    FlushParserLocked();
    // The fresh parser reports key_frame=0 until the next in-band SPS/PPS, which only trick filtering and the
    // starvation diagnostics read: neither matters at a live start or EOS.
    RecreateParser();
}

auto cVaapiDecoder::RequestCodecDrain() -> void {
    codecDrainPending.store(true, std::memory_order_release);
    // Wake the decode thread: a still picture needs the drain now, not on the fallback tick.
    const cMutexLock lock(&packetMutex);
    packetCondition.Broadcast();
}

// ============================================================================
// === PLAYBACK CONTROL ===
// ============================================================================

auto cVaapiDecoder::NotifyAudioChange() -> void {
    // The audio clock is NOPTS for ~100-500 ms while the new pipeline primes: freerun shows the next frame at once,
    // catch-up realigns later.
    freerunFrames.store(DECODER_SYNC_FREERUN_FRAMES, std::memory_order_relaxed);
    syncLogPending.store(true, std::memory_order_relaxed);
    WakePresenter(); // the present thread consumes freerunFrames
}

auto cVaapiDecoder::RequestFilterRebuild() -> void {
    // Timestamps before the flag, whose acquire load makes them visible to the consumer. CAS: only the first request of
    // a burst arms the hard deadline, and callers race (ScaleVideo() on the main thread, ZOOM over SVDRP).
    const uint64_t nowMs = cTimeMs::Now();
    rebuildLastMs.store(nowMs, std::memory_order_relaxed);
    uint64_t noBurst = 0;
    rebuildFirstMs.compare_exchange_strong(noBurst, nowMs, std::memory_order_relaxed);
    rebuildPending.store(true, std::memory_order_release);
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

auto cVaapiDecoder::FlushForTrickBoundary() -> void {
    // Queued packets, stale partial NALs and decoded frames of the old generation would corrupt the new, non-contiguous
    // one.
    ClearQueue();
    {
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        FlushCodecAndFrames();
        // The graph may hold frames of the old generation, and entry or exit switches between the full and the trick
        // chain.
        RetireFilterGraph(/*compactRebuild=*/true);
    }
    // Null on the mediaplayer path (see FlushPipeline()).
    if (parserCtx && currentCodecId != AV_CODEC_ID_NONE) {
        RecreateParser();
    }
}

auto cVaapiDecoder::FlushReverseTrickStep(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void {
    // The codec flush can give an H.264 decoder a new surface pool. A kept graph runs on it: buffersrc does not compare
    // frame pools, and VPP takes any surface of the display.
    DrainCodecAtEos(outFrames);
    if (filterChain.HoldsFrames()) {
        FlushFilterChain(outFrames, /*compactRebuild=*/true); // one chain line per reverse step
    }
}

namespace {

/// Slowdown of a slow reverse speed: 24/48/63 -> 2/4/8. The /8 level arrives clamped to 63, which a plain division
/// would read as /5, so the clamp maps to the -8 entry of VDR_SPEEDS.
[[nodiscard]] constexpr auto SlowReverseSlowdown(int speed) noexcept -> uint64_t {
    if (speed >= VDR_MAX_VIDEO_SLOWMOTION) {
        return static_cast<uint64_t>(-VDR_SPEEDS.at(VDR_NORMAL_SPEED - 1));
    }
    return std::max<uint64_t>(1, static_cast<uint64_t>(std::max(0, speed)) / VDR_SPEED_MULT);
}
static_assert(SlowReverseSlowdown(24) == 2 && SlowReverseSlowdown(48) == 4 && SlowReverseSlowdown(63) == 8);

} // namespace

[[nodiscard]] auto cVaapiDecoder::GetTrickHoldMs(int64_t pts, int64_t prevPts) const noexcept -> uint64_t {
    // Holds follow the content a step covers, not the frames shown, so the speed is the same for an I-frame stride, an
    // audio step or a 20 ms field, whatever the graph's frame rate. Slow reverse shows one I-frame per GOP, so its
    // holds reach seconds at /8.
    const bool hasPtsDelta = pts != AV_NOPTS_VALUE && prevPts != AV_NOPTS_VALUE;
    const uint64_t ptsDeltaMs =
        hasPtsDelta ? static_cast<uint64_t>(std::abs(pts - prevPts)) / static_cast<uint64_t>(PTS_TICKS_PER_MS) : 0;
    const uint64_t mult = trickMultiplier.load(std::memory_order_relaxed);
    if (mult != 0) {
        return hasPtsDelta ? std::clamp(ptsDeltaMs / mult, DECODER_TRICK_HOLD_MIN_MS, DECODER_TRICK_HOLD_MAX_MS)
                           : trickHoldMs.load(std::memory_order_relaxed);
    }
    const int speed = trickSpeed.load(std::memory_order_relaxed);
    if (isTrickReverse.load(std::memory_order_relaxed)) {
        // Without two PTS (the first step, an empty decode step) a step counts VDR's nominal stride.
        const uint64_t contentMs =
            hasPtsDelta ? std::min(ptsDeltaMs, DECODER_REVERSE_STEP_MAX_MS) : DECODER_REVERSE_STEP_MS;
        return std::max(contentMs * SlowReverseSlowdown(speed), DECODER_TRICK_HOLD_MIN_MS);
    }
    // Slow forward. Without two PTS (after entry or a speed change) a step covers one output frame of the graph.
    const auto slowdown = static_cast<uint64_t>(std::max(1, speed));
    const uint64_t contentMs =
        hasPtsDelta ? ptsDeltaMs : static_cast<uint64_t>(std::max(1, outputFrameMs.load(std::memory_order_relaxed)));
    return std::clamp(contentMs * slowdown, DECODER_TRICK_HOLD_MIN_MS, DECODER_TRICK_HOLD_MAX_MS);
}

[[nodiscard]] auto cVaapiDecoder::IsSeekingTrick() const noexcept -> bool {
    // Acquire on the speed publishes the pacing flags (see TakeTrickStep()).
    return trickSpeed.load(std::memory_order_acquire) != 0 &&
           (isTrickFastForward.load(std::memory_order_relaxed) || isTrickReverse.load(std::memory_order_relaxed));
}

[[nodiscard]] auto cVaapiDecoder::IsTrickFrameDue() const noexcept -> bool {
    if (trickSpeed.load(std::memory_order_relaxed) == 0) {
        return true;
    }
    const uint64_t dueTime = nextTrickFrameDue.load(std::memory_order_relaxed);
    return cTimeMs::Now() >= dueTime;
}

[[nodiscard]] auto cVaapiDecoder::PerformTrickExit() -> bool {
    // Not frame-driven, as the FF keyframe gate can starve this thread of frames: called at every loop top, and again
    // from SyncAndSubmitFrame() as a frame arrives.
    if (!trickExitPending.load(std::memory_order_acquire)) {
        return false;
    }
    const uint64_t dueMs = trickExitDueMs.load(std::memory_order_relaxed);
    if (dueMs != 0 && cTimeMs::Now() < dueMs) {
        return false; // grace running: a SetTrickSpeed() may still supersede
    }

    {
        // As in SetTrickSpeed(): flush, parser recreate, epoch bump and trickSpeed publish are one step against a
        // concurrent EnqueueData().
        const cMutexLock codecLock(&codecMutex);
        const cMutexLock parserLock(&parserMutex);

        // Claim under the locks SetTrickSpeed() publishes under: an earlier claim could lose the lock race to a
        // SetTrickSpeed(N) and then tear its fresh mode back down.
        if (!trickExitPending.exchange(false, std::memory_order_acq_rel)) {
            return false; // superseded by SetTrickSpeed()
        }
        trickExitDueMs.store(0, std::memory_order_relaxed);
        if (trickSpeed.load(std::memory_order_acquire) == 0) {
            return false; // armed while already normal; nothing to tear down
        }

        // FF and reverse feeds are non-contiguous: flush, so stale partial NALs cannot corrupt the first normal-play
        // frames. Slow forward stayed contiguous, as in SetTrickSpeed()'s needsFlush rule.
        const bool flushCodec =
            isTrickFastForward.load(std::memory_order_relaxed) || isTrickReverse.load(std::memory_order_relaxed);
        if (flushCodec) {
            FlushForTrickBoundary();
        } else {
            // A rebuild during slow motion (zoom, format change) built the light trick chain; normal play needs the
            // full one.
            RetireTrickGraph();
        }

        // Flags before the trickSpeed release-store, so an acquire reader seeing speed 0 sees a consistent mode and
        // direction; epoch before NOPTS, as in FlushPipeline().
        trickAwaitSecondField = false; // forget a pending PAFF field pair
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

    // This thread's own state, with freerun while the audio clock re-anchors.
    presentEpoch = clearEpoch.load(std::memory_order_acquire);
    jitterBuffer.clear();
    pendingDrops = 0;
    ResetSmoothedDelta();
    freerunFrames.store(DECODER_SYNC_FREERUN_FRAMES, std::memory_order_relaxed);
    syncLogPending.store(true, std::memory_order_relaxed);

    // Purge old-epoch handoffs, republish the reserve total and wake the decode thread, whose backpressure cap grows
    // back to the normal reserve.
    {
        const cMutexLock handoffLock(&handoffMutex);
        while (!handoffQueue.empty() && handoffQueue.front()->producedEpoch < presentEpoch) {
            handoffQueue.pop_front();
        }
        publishedReserveSize.store(jitterBuffer.size() + handoffQueue.size(), std::memory_order_relaxed);
        handoffNotFull.Broadcast();
    }

    if (display) {
        display->SetTrickActive(false); // re-enable the underrun detector
    }
    return true;
}

auto cVaapiDecoder::RequestTrickExit() -> void {
    // One frame of cancellation grace: VDR fires Play() as the middle leg of REW->PLAY->REW, so a SetTrickSpeed()
    // within a frame period supersedes this.
    const auto graceMs = static_cast<uint64_t>(std::max(1, outputFrameMs.load(std::memory_order_relaxed)));
    trickExitDueMs.store(cTimeMs::Now() + graceMs, std::memory_order_relaxed);
    trickExitPending.store(true, std::memory_order_release);
    WakePresenter(); // so its wait honors the grace deadline
}

auto cVaapiDecoder::RetireTrickGraph() -> void {
    // A graph built in normal play (slow forward keeps it) is the full chain already: retiring it would only cost a
    // rebuild and the pictures its temporal filters hold.
    if (!display || !filterChain.IsBuilt() || !filterBuiltInTrickMode) {
        return;
    }
    const cMutexLock vaLock(&display->GetVaDriverMutex());
    RetireFilterGraph(/*compactRebuild=*/true);
}

auto cVaapiDecoder::SetTrickSpeed(int speed, bool forward, bool fast) -> void {
    trickExitPending.store(false, std::memory_order_relaxed); // supersedes a pending deferred trick exit
    trickExitDueMs.store(0, std::memory_order_relaxed);

    // Before the codec/filter teardown, which can hold vaDriverMutex for several VSyncs that the display would count as
    // underruns. speed == 0 clears the flag at the end instead, once the new pacing is published.
    if (display && speed != 0) {
        display->SetTrickActive(true);
    }

    // Derived from the arguments alone, so no lock is needed yet.
    const bool newFastForward = forward && fast;
    const bool newReverse = !forward;

    // The old state is read under the locks below: PerformTrickExit() publishes the same tuple under them, trickSpeed
    // last, so a lock-free read could pair a pre-exit speed with post-exit flags and misjudge generationBoundary,
    // exactly on the REW->PLAY->REW handoff that arms the deferred exit.
    int prevSpeed = 0;
    bool generationBoundary = false;
    bool needsFlush = false;
    bool pacingChanged = false;

    // Fast holds derive from PTS via trickMultiplier, slow ones from the content (GetTrickHoldMs()); newHoldMs is their
    // fallback without two PTS, 0 in slow forward.
    uint64_t newMultiplier = 0;
    uint64_t newHoldMs = 0;
    if (speed > 0 && !forward && !fast) {
        newHoldMs = SlowReverseSlowdown(speed) * DECODER_REVERSE_STEP_MS; // VDR's nominal stride at 1/speed
    }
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
        // Both locks: codec flush and parser recreate must not race an EnqueueData() parse.
        const cMutexLock codecLock(&codecMutex);
        const cMutexLock parserLock(&parserMutex);

        // A generation boundary is entry, exit or a change of the FF/reverse mode. pacingChanged also covers speed
        // changes and fast <-> slow REW; it gates the log line, as pmNone and StillPicture() call SetTrickSpeed(0) on
        // every zap and mark jump.
        prevSpeed = trickSpeed.load(std::memory_order_acquire);
        const bool oldFastForward = isTrickFastForward.load(std::memory_order_relaxed);
        const bool oldReverse = isTrickReverse.load(std::memory_order_relaxed);
        const uint64_t oldMultiplier = trickMultiplier.load(std::memory_order_relaxed);
        const uint64_t oldHoldMs = trickHoldMs.load(std::memory_order_relaxed);
        generationBoundary = (prevSpeed == 0) != (speed == 0) ||
                             (speed != 0 && (oldFastForward != newFastForward || oldReverse != newReverse));
        pacingChanged =
            speed != prevSpeed || generationBoundary || newMultiplier != oldMultiplier || newHoldMs != oldHoldMs;

        // VDR skips DeviceClear() on trick entry, and the FF/REW/slow-reverse feeds are non-contiguous: stale partial
        // NALs of the previous generation would corrupt the parser, so flush on the boundary into those modes. A speed
        // change within one keeps the feed structure: a flush would drop the buffered frames and rebuild an identical
        // graph, a stutter per key press.
        needsFlush = generationBoundary && (speed > 0) && (fast || !forward);

        if (needsFlush) {
            FlushForTrickBoundary();
        } else if (generationBoundary && speed == 0) {
            // Exit to normal play: the codec stream stays contiguous, but a light trick chain must go. Slow-forward
            // entry keeps its graph and the pictures a temporal filter still holds; at 1/speed the full chain is cheap.
            RetireTrickGraph();
        }

        // Published under parserMutex, so an EnqueueData() right after the flush never filters against a stale
        // trickSpeed; flags before the trickSpeed release-store, as in PerformTrickExit().
        trickAwaitSecondField = false; // forget a pending PAFF field pair
        isTrickFastForward.store(newFastForward, std::memory_order_relaxed);
        isTrickReverse.store(newReverse, std::memory_order_relaxed);
        prevTrickPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
        trickMultiplier.store(newMultiplier, std::memory_order_relaxed);
        trickHoldMs.store(newHoldMs, std::memory_order_relaxed);
        nextTrickFrameDue.store(cTimeMs::Now(), std::memory_order_relaxed); // no initial hold

        // Purge the decoded reserve on a boundary: the seeking modes restart elsewhere, and after an exit audio resumes
        // at the player's read position, ahead of the reserve. Not on slow-forward entry, where VDR reads on from the
        // pause and nobody resends it. Epoch before NOPTS, as in FlushPipeline().
        const bool slowForwardEntry = prevSpeed == 0 && speed > 0 && forward && !fast;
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
        dsyslog(
            "vaapivideo/decoder: SetTrickSpeed(%d) -- previous=%d forward=%s fast=%s flush=%s mult=%llu hold=%llums",
            speed, prevSpeed, YesNo(forward), YesNo(fast), YesNo(needsFlush),
            static_cast<unsigned long long>(newMultiplier), static_cast<unsigned long long>(newHoldMs));
    }

    if (display && speed == 0) {
        display->SetTrickActive(false);
    }

    // The presenter must see the clearEpoch bump (stale-frame purge) and the new pacing.
    WakePresenter();
}

[[nodiscard]] auto cVaapiDecoder::SubmitTrickFrame(std::unique_ptr<VaapiFrame> frame) -> bool {
    const int64_t pts = frame->pts;
    const int64_t prevPts = prevTrickPts.load(std::memory_order_relaxed);

    // Reverse: GOPs arrive backward, each one's frames in ascending PTS order; show only the first (lowest PTS).
    if (isTrickReverse.load(std::memory_order_relaxed) && pts != AV_NOPTS_VALUE && prevPts != AV_NOPTS_VALUE &&
        pts > prevPts) {
        return true;
    }

    // FF: isolated open-GOP I-frames can leave the reorder buffer out of PTS order, and a straggler would step
    // backward. prevTrickPts stays, so the next hold still counts from the last shown frame.
    if (isTrickFastForward.load(std::memory_order_relaxed) && pts != AV_NOPTS_VALUE && prevPts != AV_NOPTS_VALUE &&
        pts < prevPts) {
        return true;
    }

    // Pace once per distinct PTS: a repeated stamp passes without a second hold.
    if (pts != prevPts) {
        prevTrickPts.store(pts, std::memory_order_relaxed);
        if (pts != AV_NOPTS_VALUE) {
            PublishLastPts(pts);
        }

        // In chunks, as holds reach seconds: a speed change, a Play() (only this thread resolves its deferred exit) or
        // a Clear() ends the wait early.
        constexpr uint64_t kTrickWaitChunkMs = 50;
        const uint64_t due = nextTrickFrameDue.load(std::memory_order_relaxed);
        const int pacedSpeed = trickSpeed.load(std::memory_order_relaxed);
        while (!stopping.load(std::memory_order_relaxed) && trickSpeed.load(std::memory_order_relaxed) == pacedSpeed &&
               !trickExitPending.load(std::memory_order_acquire) && !IsPresentEpochStale()) {
            const uint64_t nowMs = cTimeMs::Now();
            if (nowMs >= due) {
                break;
            }
            cCondWait::SleepMs(static_cast<int>(std::min(due - nowMs, kTrickWaitChunkMs)));
        }

        // Freeze() in slow motion: keep this popped frame until the hold lifts, before arming the next deadline, so
        // resume paces a full hold. Not across a deferred trick exit, which only this thread resolves (the mediaplayer
        // leaves slow motion into a pause with Play() + Freeze()).
        if (devicePaused.load(std::memory_order_acquire)) [[unlikely]] {
            const cMutexLock lock(&handoffMutex);
            while (devicePaused.load(std::memory_order_acquire) && !IsPresentEpochStale() &&
                   !trickExitPending.load(std::memory_order_acquire) && !stopping.load(std::memory_order_acquire)) {
                handoffCondition.TimedWait(handoffMutex, DECODER_IDLE_WAIT_MS);
            }
        }

        nextTrickFrameDue.store(cTimeMs::Now() + GetTrickHoldMs(pts, prevPts), std::memory_order_relaxed);
    }

    // SetTrickSpeed(0) or Clear() may have raced the waits above.
    if (IsPresentEpochStale()) [[unlikely]] {
        return true;
    }
    return display->SubmitFrame(std::move(frame), DECODER_SUBMIT_TIMEOUT_MS);
}

[[nodiscard]] auto cVaapiDecoder::TakeTrickStep(int64_t pts, int64_t prevPts) -> bool {
    // Acquire first: SetTrickSpeed()'s release-store of trickSpeed publishes the pacing flags, so the relaxed loads
    // below match the speed seen here. prevTrickPts belongs to the present thread, hence the feed thread's own prevPts.
    const int speed = trickSpeed.load(std::memory_order_acquire);
    if (speed == 0) [[unlikely]] {
        return true; // deferred exit already resolved; nothing to pace
    }
    if (!IsTrickFrameDue()) {
        return false;
    }
    // An audio step carries ~85 ms of content, which a fixed per-step hold would ignore.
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

[[nodiscard]] auto cVaapiDecoder::GetStreamFrameRate() const noexcept -> AVRational {
    if (codecCtx && codecCtx->framerate.num > 0 && codecCtx->framerate.den > 0) {
        return codecCtx->framerate;
    }
    return hintFrameRate;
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
// === STREAM-START TRACE ===
// ============================================================================

auto cVaapiDecoder::ArmStartTrace(uint64_t epochMs) noexcept -> void {
    tracePacketsSent.store(0, std::memory_order_relaxed);
    startTrace.Arm(epochMs, TRACE_DECODED | TRACE_PRESENTED | TRACE_PACED);
}

auto cVaapiDecoder::DisarmStartTrace() noexcept -> void { startTrace.Disarm(); }

auto cVaapiDecoder::NoteAudioPts(int64_t audioPts) noexcept -> void {
    // Both are ingress positions in the same multiplex, so no queue, ALSA tail or latency knob enters the figure: it is
    // the broadcaster's interleave, which buffers absorb but never change.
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
    int trickEmptyDecodes{0};         ///< Consecutive reverse-trick packets without a frame; arms the forced drain
    cTimeMs handoffOverflowLogGate;   ///< Rate-limits the "handoff overflow" log
    size_t handoffOverflowSinceLog{}; ///< Frames dropped since the last overflow log line

    // Stamp the frames an operation appended ([firstIndex, size)) with the epoch read under its codecMutex hold, which
    // every clearEpoch bump takes too: a flush between two operations cannot give the later frames a stale epoch.
    const auto stampProducedEpoch = [](std::vector<std::unique_ptr<VaapiFrame>> &frames, size_t firstIndex,
                                       uint64_t epoch) -> void {
        for (size_t index = firstIndex; index < frames.size(); ++index) {
            frames.at(index)->producedEpoch = epoch;
        }
    };

    while (!stopping.load(std::memory_order_acquire)) {
        // Every iteration, idle waits included; no decoder lock is held here.
        if (loopTickCallback) {
            loopTickCallback();
        }

        // Handoff backpressure: while the reserve is full (the present thread in a hard-ahead sleep, say), stop
        // decoding ahead; packetQueue then fills and the upstream gates (IsQueueFull(), AUDIO_QUEUE_HIGHWATER) throttle
        // the feed. Trick play caps the depth at DECODER_TRICK_QUEUE_CAPACITY, or the device's IsTrickFrameDue() gate
        // would not hold the feed to the present thread's pacing.
        const bool inTrick = trickSpeed.load(std::memory_order_acquire) != 0;
        const size_t handoffCap = inTrick ? DECODER_TRICK_QUEUE_CAPACITY : DECODER_RESERVE_CAPACITY;
        // Room for the whole batch this iteration may push. A drain requested after this sample can still overshoot
        // once.
        size_t batchMax = 1;
        if (!inTrick) {
            batchMax = codecDrainPending.load(std::memory_order_acquire) ? DECODER_EOS_FLUSH_MAX_FRAMES
                                                                         : DECODER_BATCH_MAX_FRAMES;
        }
        {
            const cMutexLock handoffLock(&handoffMutex);
            // The splice moves handoffQueue into jitterBuffer, so bound the total, or a due-gate hold would let it grow
            // until frames are dropped. Not in trick mode, where the total lags one long present iteration and would
            // stall fast FF/REW. Every handoffNotFull broadcast holds handoffMutex, so no wakeup is lost.
            while ((handoffQueue.size() + batchMax > handoffCap ||
                    (!inTrick && publishedReserveSize.load(std::memory_order_relaxed) + batchMax > handoffCap)) &&
                   !stopping.load(std::memory_order_acquire)) {
                handoffNotFull.TimedWait(handoffMutex, DECODER_IDLE_WAIT_MS);
            }
        }
        if (stopping.load(std::memory_order_acquire)) {
            break;
        }

        std::unique_ptr<AVPacket, FreeAVPacket> queuedPacket;
        uint64_t packetGen = 0;

        // Every enqueue and RequestCodecDrain() broadcasts under packetMutex, so no arrival is missed.
        // codecDrainPending is stored outside it, hence the check: the broadcast of an earlier request is already gone,
        // and the drain would sleep out the timeout.
        {
            const cMutexLock lock(&packetMutex);
            if (packetQueue.empty() && !codecDrainPending.load(std::memory_order_acquire) &&
                !stopping.load(std::memory_order_acquire)) {
                packetCondition.TimedWait(packetMutex, DECODER_IDLE_WAIT_MS);
            }

            if (stopping.load(std::memory_order_acquire)) {
                break;
            }

            // The display rejects frames sized for the outgoing mode; wait for the new geometry.
            if (display && display->IsModeChangePending()) [[unlikely]] {
                packetCondition.TimedWait(packetMutex, 5);
                continue;
            }

            if (!packetQueue.empty()) {
                packetGen = packetQueueGen.load(std::memory_order_relaxed);
                queuedPacket.reset(packetQueue.front());
                packetQueue.pop();
            }
        }

        // --- Decode ---
        pendingFrames.clear();
        bool drainedCodecAtEof = false;

        // codecMutex is released before the handoff push, so Clear() and SetTrickSpeed() do not stall behind it.
        if (queuedPacket && !stopping.load(std::memory_order_acquire)) {
            const cMutexLock codecLock(&codecMutex);
            // Flushed since the pop: the old packet would enter the fresh codec under the new epoch.
            if (packetGen != packetQueueGen.load(std::memory_order_relaxed)) {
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
        // Reverse: H.264 holds IDRs in the reorder buffer until later input pushes them out, which isolated
        // reverse-ordered IDRs never do: nextTrickFrameDue would not advance, and dvbplayer would race past the
        // recording start. So force a drain, with a fallback deadline if the step still has no frame (corrupt packet).
        // Two empty decodes, as PAFF outputs nothing for field 1 and a drain there would discard the pair. Not in
        // forward trick, where an empty decode is routine B-frame reordering and a drain would flush the references
        // mid-GOP.
        const bool reverseTrick =
            trickSpeed.load(std::memory_order_acquire) != 0 && isTrickReverse.load(std::memory_order_relaxed);
        if (queuedPacket && reverseTrick) {
            trickEmptyDecodes = pendingFrames.empty() ? trickEmptyDecodes + 1 : 0;
        } else {
            trickEmptyDecodes = 0;
        }
        if (queuedPacket && reverseTrick && pendingFrames.empty() && trickEmptyDecodes >= 2) {
            const cMutexLock codecLock(&codecMutex);
            if (packetGen != packetQueueGen.load(std::memory_order_relaxed)) {
                trickEmptyDecodes = 0; // flushed meanwhile: nothing of this step is left to drain
                continue;
            }
            if (codecCtx) {
                const uint64_t producedEpoch = clearEpoch.load(std::memory_order_acquire);
                const size_t firstProducedIndex = pendingFrames.size();
                FlushReverseTrickStep(pendingFrames);
                stampProducedEpoch(pendingFrames, firstProducedIndex, producedEpoch);
            }
            if (pendingFrames.empty()) {
                const uint64_t holdMs = trickHoldMs.load(std::memory_order_relaxed);
                nextTrickFrameDue.store(cTimeMs::Now() + holdMs, std::memory_order_relaxed);
            }
            trickEmptyDecodes = 0; // the codec was just flushed
        }

        // --- Codec drain ---
        // Only with the queue empty: EOS between a PAFF pair's packets leaves the top field alone, which is discarded
        // (a frozen 1080i still). Claimed under codecMutex, or a Clear() before the drain would let it flush the next
        // stream and drop its still flag, and under packetMutex, so empty check and claim are one step.
        if (codecDrainPending.load(std::memory_order_acquire)) {
            const cMutexLock codecLock(&codecMutex);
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

                // The next packet rebuilds the graph with full temporal filters.
                stillPictureMode.store(false, std::memory_order_release);
                stampProducedEpoch(pendingFrames, firstProducedIndex, producedEpoch);
                tsyslog("vaapivideo/decoder: codec drain -- %zu frame(s) flushed from the reorder buffer and the chain",
                        pendingFrames.size() - firstProducedIndex);
            }
        }

        // --- Hand off to the presentation thread ---
        // No epoch recheck here: the presenter's splice discards what a racing flush superseded.
        if (!pendingFrames.empty()) {
            const cMutexLock handoffLock(&handoffMutex);
            size_t retainedNewFrames = pendingFrames.size();
            for (auto &frame : pendingFrames) {
                handoffQueue.push_back(std::move(frame));
            }
            // Safety net behind the backpressure wait: drop oldest if a wedged presenter let the handoff pass the cap.
            if (handoffQueue.size() > DECODER_RESERVE_CAPACITY) [[unlikely]] {
                const size_t dropCount = handoffQueue.size() - DECODER_RESERVE_CAPACITY;
                // Worst case: the drops reach the just-pushed frames.
                retainedNewFrames = (dropCount >= retainedNewFrames) ? 0 : retainedNewFrames - dropCount;
                for (size_t i = 0; i < dropCount; ++i) {
                    handoffQueue.pop_front();
                }
                handoffOverflowSinceLog += dropCount;
                if (handoffOverflowLogGate.Elapsed() >= 500) {
                    dsyslog("vaapivideo/decoder: handoff overflow -- dropped=%zu cap=%zu", handoffOverflowSinceLog,
                            DECODER_RESERVE_CAPACITY);
                    handoffOverflowSinceLog = 0;
                    handoffOverflowLogGate.Set();
                }
            }
            // Count the batch now: the present thread may sit in a VSync wait, and neither backpressure nor an EOS poll
            // may read its stale total. An over-count is safe.
            if (retainedNewFrames > 0) {
                publishedReserveSize.fetch_add(retainedNewFrames, std::memory_order_relaxed);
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
// === PARSER ===
// ============================================================================

namespace {

/// Sequence-level headers of an MPEG-2 AU, as far as its display size goes.
struct Mpeg2Headers {
    bool displayExtension{false}; ///< A sequence_display_extension follows the sequence header
    size_t extensionsEnd{0};      ///< Offset of the first start code after the sequence extension; 0 = none (MPEG-1)
    unsigned height{0};           ///< Coded height, with the sequence extension's high bits
    unsigned width{0};            ///< Coded width, likewise
};

/// A sequence_display_extension giving the coded size as the display size, the default when there is none.
[[nodiscard]] constexpr auto BuildMpeg2DisplayExt(unsigned width, unsigned height) noexcept -> std::array<uint8_t, 9> {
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

/// True when the AU's first MPEG-1/2 picture header codes an I-picture. parserCtx->pict_type is the AU's last header,
/// so an I/P field pair would read as P.
[[nodiscard]] auto IsFirstPictureIntra(std::span<const uint8_t> au) noexcept -> bool {
    constexpr std::array<uint8_t, 4> kPictureStartCode{0x00, 0x00, 0x01, 0x00};
    const auto header = static_cast<size_t>(std::ranges::search(au, kPictureStartCode).begin() - au.begin());
    // Start code, then temporal_reference (10 bits) and picture_coding_type (3 bits).
    if (au.size() - header < 6) {
        return false;
    }
    return ((au[header + 5] >> 3) & 0x07) == AV_PICTURE_TYPE_I;
}

/// Scan @p au from its sequence header to the GOP or picture header; all zero when it has none.
[[nodiscard]] auto ParseMpeg2Headers(std::span<const uint8_t> au) noexcept -> Mpeg2Headers {
    constexpr std::array<uint8_t, 3> kStartCodePrefix{0x00, 0x00, 0x01};
    constexpr size_t kHeaderBytes = 7; // start code + the longest field read below
    Mpeg2Headers headers;
    bool inSequence = false;
    bool afterExtension = false;
    size_t pos = 0;
    while (pos < au.size()) {
        const auto at =
            static_cast<size_t>(std::ranges::search(au.subspan(pos), kStartCodePrefix).begin() - au.begin());
        if (au.size() - at < kHeaderBytes) {
            break;
        }
        const uint8_t code = au[at + 3];
        if (afterExtension && headers.extensionsEnd == 0) {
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
            afterExtension = true;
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
    // Inter frames are undisplayable in fast forward. A PAFF I-frame's second field carries key_frame==0; keep it too,
    // or the decoder rejects the unpaired first field (EINVAL). An unknown verdict (-1, the MPEG-2 parser) passes:
    // treating it as inter would drop every picture.
    if (trickSpeed.load(std::memory_order_acquire) == 0 || !isTrickFastForward.load(std::memory_order_relaxed)) {
        return true;
    }
    const bool isField = IsFieldPicture(*parserCtx);
    if (parserCtx->key_frame != 0) {
        trickAwaitSecondField = isField; // I-frame first field: keep its pair's second field
        return true;
    }
    const bool secondField = trickAwaitSecondField && isField;
    trickAwaitSecondField = false;
    return secondField; // the second field completes the pair; anything else is an inter frame
}

[[nodiscard]] auto cVaapiDecoder::AdmitParsedAu(std::span<const uint8_t> au) -> bool {
    // Only an armed MPEG-1/2 resync drops anything; the first I-picture ends it.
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
    // The MPEG-2 decoder keeps the display size of a sequence_display_extension until the next one, across a flush. A
    // stream without one, shown after one with (a DVD's 4:3 notice after its 16:9 menu), would inherit the wrong aspect
    // ratio, so a context that has taken one gets the default spelled out wherever a sequence lacks it.
    std::span<const uint8_t> bytes = au;
    if (currentCodecId == AV_CODEC_ID_MPEG2VIDEO) {
        const Mpeg2Headers headers = ParseMpeg2Headers(au);
        if (headers.displayExtension) {
            mpeg2DisplaySizeTaken = true;
        } else if (mpeg2DisplaySizeTaken && headers.extensionsEnd > 0) {
            const auto extension = BuildMpeg2DisplayExt(headers.width, headers.height);
            auStaging.assign(au.begin(), au.begin() + static_cast<std::ptrdiff_t>(headers.extensionsEnd));
            auStaging.insert(auStaging.end(), extension.begin(), extension.end());
            auStaging.insert(auStaging.end(), au.begin() + static_cast<std::ptrdiff_t>(headers.extensionsEnd),
                             au.end());
            bytes = auStaging;
        }
    }

    std::unique_ptr<AVPacket, FreeAVPacket> packet{av_packet_alloc()};
    if (!packet || av_new_packet(packet.get(), static_cast<int>(bytes.size())) < 0) [[unlikely]] {
        return nullptr;
    }
    std::ranges::copy(bytes, packet->data);
    packet->pts = parserCtx->pts;
    packet->dts = parserCtx->dts;
    if (parserCtx->key_frame == 1) {
        packet->flags |= AV_PKT_FLAG_KEY;
    }
    return packet;
}

auto cVaapiDecoder::EnqueueParsedAu(std::span<const uint8_t> au, QueueDepth depth) -> void {
    // The second field of a kept PAFF I-frame has to follow its first, which may still fill the one-packet trick queue.
    // Decided before the gate, which consumes the pairing flag.
    const bool completesPair = trickAwaitSecondField && parserCtx->key_frame == 0 && IsFieldPicture(*parserCtx);
    if (!AdmitParsedAu(au) || !AdmitInFastForward()) {
        return;
    }
    auto packet = CreateAuPacket(au);
    if (!packet) [[unlikely]] {
        trickAwaitSecondField = false; // a lost first field must not let its mate in alone
        return;
    }
    if (!PushPacketToQueue(packet.release(), completesPair ? QueueDepth::Unbounded : depth)) {
        trickAwaitSecondField = false;
    }
}

auto cVaapiDecoder::FlushParserLocked() -> void {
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

auto cVaapiDecoder::RecreateParser() -> void {
    // AVCodecParserContext has no flush API. firstAuPending stays: only an open starts a stream whose first picture a
    // Clear() may cut.
    parserCtx.reset(av_parser_init(currentCodecId));
    if (!parserCtx) [[unlikely]] { // EnqueueData() bails from here until the next codec open
        esyslog("vaapivideo/decoder: parser re-init failed for %s", avcodec_get_name(currentCodecId));
    }
    parserHeadKept = false;
    trickAwaitSecondField = false; // forget a pending PAFF field pair
}

// ============================================================================
// === PACKET QUEUE ===
// ============================================================================

[[nodiscard]] auto cVaapiDecoder::PushPacketToQueue(AVPacket *packet, QueueDepth depth) -> bool {
    const cMutexLock lock(&packetMutex);
    const bool isTrickMode = trickSpeed.load(std::memory_order_relaxed) != 0;
    const size_t maxDepth = isTrickMode ? DECODER_TRICK_QUEUE_CAPACITY : DECODER_QUEUE_CAPACITY;
    if (depth == QueueDepth::Bounded && packetQueue.size() >= maxDepth) {
        if (isTrickMode) {
            // A TrickSpeed() transition can bulk-feed dozens of stale packets within milliseconds: one log per 500 ms.
            ++trickDropsSinceWarn;
            if (lastTrickDropWarn.Elapsed() > 500) {
                dsyslog("vaapivideo/decoder: trick packet queue full -- depth=%zu dropped=%zu", packetQueue.size(),
                        trickDropsSinceWarn);
                trickDropsSinceWarn = 0;
                lastTrickDropWarn.Set();
            }
            av_packet_free(&packet);
            return false;
        }
        const std::unique_ptr<AVPacket, FreeAVPacket> dropped{packetQueue.front()};
        packetQueue.pop();
    }
    packetQueue.push(packet);
    packetCondition.Broadcast();
    return true;
}

// ============================================================================
// === DECODE ===
// ============================================================================

namespace {

/// Give an untagged frame the matrix and range its resolution implies: SD (<= 576 lines) BT.601 (BT.470BG, DVB
/// convention), HD/UHD BT.709, limited range. DVB streams routinely omit color_description, and scale_vaapi's
/// conversion would be driver-dependent (desaturated, washed out). Explicit values win. @p pictureHeight is the shown
/// height (twice a field's).
auto ApplyColorDefaults(AVFrame *frame, int pictureHeight) noexcept -> void {
    if (frame->colorspace == AVCOL_SPC_UNSPECIFIED) {
        frame->colorspace = pictureHeight > 576 ? AVCOL_SPC_BT709 : AVCOL_SPC_BT470BG;
    }
    if (frame->color_range == AVCOL_RANGE_UNSPECIFIED) {
        frame->color_range = AVCOL_RANGE_MPEG;
    }
}

/// Show an HEVC/VVC field picture (FFmpeg returns each field alone, at half height, flagged interlaced) as a
/// progressive frame: one instant needs no deinterlacer, and halving the SAR makes the fit scale it to full height.
/// False, frame untouched, for anything else.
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

/// Stamp FF and reverse outputs sourcePts + i*frameDuration: they pace on source strides, and the ghost-field drop
/// looks for pts == sourcePts. Others keep the chain's own stamps: a temporal deinterlacer emits frame N only once N+1
/// arrived, so the input PTS would label 1080i one frame late.
auto StampFilterOutputs(std::vector<std::unique_ptr<VaapiFrame>> &outFrames, size_t prevOutCount, int64_t sourcePts,
                        bool trick, int64_t frameDurationMs) noexcept -> void {
    if (!trick) {
        return;
    }
    for (size_t i = prevOutCount; i < outFrames.size(); ++i) {
        const auto step = static_cast<int64_t>(i - prevOutCount);
        outFrames.at(i)->pts =
            sourcePts != AV_NOPTS_VALUE ? sourcePts + (frameDurationMs * PTS_TICKS_PER_MS * step) : sourcePts;
    }
}

} // namespace

auto cVaapiDecoder::DecodeOnePacket(AVPacket *packet, std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void {
    bool packetSent = false;

    // EAGAIN = VAAPI surface pool full: drain the available frames, then retry.
    while (!packetSent) {
        const int ret = avcodec_send_packet(codecCtx.get(), packet);
        if (ret == AVERROR(EAGAIN)) {
            // The drain loop below makes room; the next iteration retries the send.
        } else {
            if (ret < 0 && ret != AVERROR_EOF) [[unlikely]] {
                // Hard failure (a corrupt HEVC NAL, say): flush and retire the graph, so the next IDR recovers cleanly.
                // The chain is unchanged: with a compact rebuild a corruption burst logs one line per reset.
                dsyslog("vaapivideo/decoder: avcodec_send_packet failed: %s -- flushing", AvErr(ret).data());
                const cMutexLock vaLock(&display->GetVaDriverMutex());
                // lastDecodedPts stays: the stream is contiguous, so a NOPTS frame after the recovery still
                // continues it.
                avcodec_flush_buffers(codecCtx.get());
                RetireFilterGraph(/*compactRebuild=*/true);
                return;
            }
            packetSent = true; // success or EOF; no retry
            NoteStarvationTick(packet);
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

            // Drop concealment frames: a corrupt stream can yield zeroed chroma (full green) that a still-frame hold
            // would freeze on.
            if (decodedFrame->decode_error_flags != 0 || (decodedFrame->flags & AV_FRAME_FLAG_CORRUPT) != 0)
                [[unlikely]] {
                continue;
            }

            // First, so the log and the filter/HDR build below see the shown geometry and colorimetry.
            const int pictureHeight = PrepareDecodedFrame();

            // The packet count exposes the reorder delay: an IDR leaves the DPB only after has_b_frames later pictures.
            if (const int64_t traceMs = startTrace.Fire(TRACE_DECODED); traceMs >= 0) [[unlikely]] {
                tsyslog("vaapivideo/decoder: trace +%lldms first decoded frame -- pts=%lld size=%dx%d type=%c key=%s "
                        "packets=%zu filter=%s",
                        static_cast<long long>(traceMs), static_cast<long long>(decodedFrame->pts), decodedFrame->width,
                        decodedFrame->height, av_get_picture_type_char(decodedFrame->pict_type),
                        YesNo((decodedFrame->flags & AV_FRAME_FLAG_KEY) != 0),
                        tracePacketsSent.load(std::memory_order_relaxed), filterChain.IsBuilt() ? "ready" : "pending");
            }

            if (!hasLoggedFirstFrame.exchange(true, std::memory_order_relaxed)) {
                const char *swFormatName = av_get_pix_fmt_name(ResolveSwPixelFormat(decodedFrame.get()));
                const HdrStreamInfo hdr = ResolveHdrInfo(decodedFrame.get());
                const AVCodec *openedDecoder = codecCtx ? codecCtx->codec : nullptr;
                const char *profileName =
                    openedDecoder ? av_get_profile_name(openedDecoder, codecCtx->profile) : nullptr;
                // FFmpeg's names (bt709), as the filter chain spells them; nullptr for an out-of-range value.
                const auto orUnknown = [](const char *name) -> const char * { return name ? name : "unknown"; };
                // ShouldDeinterlace(), not the frame's flag, which misses sources the chain deinterlaces.
                isyslog("vaapivideo/decoder: first frame %dx%d%s %s -- format=%s profile='%s'", decodedFrame->width,
                        decodedFrame->height,
                        fieldPictures                                             ? " field-coded"
                        : ShouldDeinterlace(decodedFrame.get(), streamInterlaced) ? " interlaced"
                                                                                  : "",
                        StreamHdrKindName(hdr.kind), orUnknown(swFormatName), orUnknown(profileName));
                // The frame's own format: "vaapi" only if the GPU really decoded it.
                dsyslog("vaapivideo/decoder: first frame colors -- pix_fmt=%s primaries=%s trc=%s space=%s range=%s",
                        orUnknown(av_get_pix_fmt_name(static_cast<AVPixelFormat>(decodedFrame->format))),
                        orUnknown(av_color_primaries_name(decodedFrame->color_primaries)),
                        orUnknown(av_color_transfer_name(decodedFrame->color_trc)),
                        orUnknown(av_color_space_name(decodedFrame->colorspace)),
                        orUnknown(av_color_range_name(decodedFrame->color_range)));
                if (hdr.hasMastering) {
                    // AVRationals in cd/m^2.
                    const double maxLuma = hdr.mastering.has_luminance ? av_q2d(hdr.mastering.max_luminance) : 0.0;
                    const double minLuma = hdr.mastering.has_luminance ? av_q2d(hdr.mastering.min_luminance) : 0.0;
                    dsyslog("vaapivideo/decoder: mastering display -- max=%.0fcd/m^2 min=%.4fcd/m^2", maxLuma, minLuma);
                }
                if (hdr.hasContentLight) {
                    dsyslog("vaapivideo/decoder: content light -- max_cll=%u max_fall=%u", hdr.contentLight.MaxCLL,
                            hdr.contentLight.MaxFALL);
                }
            }

            // No catch-up shortcut here: the present-thread controller drops what it must, and the reserve absorbs the
            // VPP cost.

            // vaDriverMutex serializes VAAPI access against the display thread's DRM PRIME export.
            FillMissingFramePts(decodedFrame.get());
            const int64_t sourcePts = decodedFrame->pts;
            const size_t prevOutCount = outFrames.size();
            bool filterRebuilt = false;
            {
                const cMutexLock vaLock(&display->GetVaDriverMutex());

                // ScaleVideo() target changed. Old-sized frames in jitterBuffer keep painting at the old rect until a
                // matching fb arrives (PresentBuffer() promotes videoRect). Trick builds log compact regardless, as the
                // trick entry's jitter flush can cancel the pending flag first.
                bool compactLog = trickSpeed.load(std::memory_order_acquire) != 0;
                if (TakeFilterRebuild()) {
                    filterChain.Reset();
                    compactLog = true;
                }
                // The display changed CRTC mode and already reset both rects, so a rebuild picks up the new output size
                // and rate.
                if (display->TakeGeometryChange()) {
                    filterChain.Reset();
                    compactLog = true;
                }
                // A seek, trick or recovery reset: the chain is unchanged, so the full diagnostic would be noise.
                if (rebuildCompact.exchange(false, std::memory_order_acq_rel)) {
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
                    // No filter graph: pass the raw frame through unscaled.
                    if (auto vaapiFrame = CreateVaapiFrame(decodedFrame.get())) {
                        outFrames.push_back(std::move(vaapiFrame));
                    }
                }
            }

            // Outside the vaDriverMutex block: the callback reaches the device, and the display's lock order is
            // importMutex -> vaDriverMutex. Only the chain knows whether a deinterlacer doubled the rate. Published
            // even at 0 ("cannot be matched"), so the device restores the default mode now and not when the idle
            // watchdog notices. Not for a graph the first pull already retired: the rebuild publishes its rate.
            if (filterRebuilt && filterChain.IsBuilt() && formatCallback) {
                formatCallback(static_cast<uint32_t>(decodedFrame->width), static_cast<uint32_t>(pictureHeight),
                               filterChain.GetNaturalRateMilliHz());
            }

            // Only [prevOutCount, end): earlier receive iterations are already final.
            const size_t newOutCount = outFrames.size() - prevOutCount;
            const bool seekingTrick = IsSeekingTrick();
            StampFilterOutputs(outFrames, prevOutCount, sourcePts, seekingTrick,
                               static_cast<int64_t>(outputFrameMs.load(std::memory_order_relaxed)));

            // A 2x deinterlacer's first output blends temporally distant fields (green ghosting on FF/REW): keep only
            // the second. FF and reverse build a 1x chain, so this guards a 2x graph left in place.
            if (seekingTrick && newOutCount > 1 && outFrames.at(prevOutCount)->pts == sourcePts) {
                outFrames.erase(outFrames.begin() + static_cast<std::ptrdiff_t>(prevOutCount));
            }
        }

        if (!packetSent && !receivedThisIteration) {
            // EAGAIN with nothing to drain would loop forever.
            esyslog("vaapivideo/decoder: decoder takes no packet and returns no frame -- dropping the packet");
            break;
        }
    }

    // Reverse: drain the DPB after each non-key packet, so non-IDR I-frames (broadcast H.264) surface at once. In PAFF
    // that is the second field, so the pair is complete first.
    if (trickSpeed.load(std::memory_order_acquire) != 0 && isTrickReverse.load(std::memory_order_relaxed) &&
        !(packet->flags & AV_PKT_FLAG_KEY)) {
        FlushReverseTrickStep(outFrames);
    }
}

auto cVaapiDecoder::FillMissingFramePts(AVFrame *frame) noexcept -> void {
    // A stream that never carries a PTS (a raw H.265 file, numbered in decode order by the mediaplayer): FFmpeg's
    // best-effort stamp follows those DTS through the reorder, one frame period apart.
    if (frame->pts != AV_NOPTS_VALUE) {
        streamHasPts = true;
    } else if (!streamHasPts) {
        frame->pts = frame->best_effort_timestamp;
    }
    // The deinterlacers do arithmetic on NOPTS, turning neighboring stamps into garbage the presenter drops as stale.
    // Frames leave the codec in presentation order: previous label + one frame period.
    if (frame->pts == AV_NOPTS_VALUE && lastDecodedPts != AV_NOPTS_VALUE) {
        const AVRational rate = GetStreamFrameRate();
        const int64_t frameDuration90k =
            rate.num > 0 && rate.den > 0 ? (1000 * PTS_TICKS_PER_MS * rate.den) / rate.num : 40 * PTS_TICKS_PER_MS;
        frame->pts = lastDecodedPts + frameDuration90k;
    }
    if (frame->pts != AV_NOPTS_VALUE) {
        lastDecodedPts = frame->pts;
    }
}

auto cVaapiDecoder::NoteStarvationTick(const AVPacket *packet) noexcept -> void {
    if (hasLoggedFirstFrame.load(std::memory_order_relaxed)) {
        return;
    }

    const size_t sent = packetsSinceOpen.fetch_add(1, std::memory_order_relaxed) + 1;
    if (packet != nullptr && (packet->flags & AV_PKT_FLAG_KEY) != 0) {
        keyPacketsSinceOpen.fetch_add(1, std::memory_order_relaxed);
    }

    const uint64_t openedMs = codecOpenTimeMs.load(std::memory_order_relaxed);
    if (openedMs == 0) [[unlikely]] {
        return;
    }
    const uint64_t nowMs = cTimeMs::Now();
    const uint64_t elapsed = nowMs - openedMs;

    // Tier 1: typical for long-GOP streams, where a mid-GOP entry waits for the next IDR.
    if (elapsed > 3000 && !starvationWarned.exchange(true, std::memory_order_relaxed)) {
        dsyslog("vaapivideo/decoder: no frame %llums after open -- packets=%zu keyframes=%zu, waiting for a "
                "random-access point (mid-GOP entry)",
                static_cast<unsigned long long>(elapsed), sent, keyPacketsSinceOpen.load(std::memory_order_relaxed));
    }
    // Tier 2: without a keyframe upstream is silent or off-air, otherwise the HW decoder stalls.
    if (elapsed > 15000 && !starvationWarnedLong.exchange(true, std::memory_order_relaxed)) {
        const size_t keyPackets = keyPacketsSinceOpen.load(std::memory_order_relaxed);
        isyslog("vaapivideo/decoder: still no frame %llums after open -- packets=%zu keyframes=%zu, %s",
                static_cast<unsigned long long>(elapsed), sent, keyPackets,
                keyPackets == 0 ? "no keyframe on the wire (upstream silent / off-air?)"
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
    ApplyColorHints(decodedFrame.get());
    ApplyColorDefaults(decodedFrame.get(), pictureHeight);
    return pictureHeight;
}

// ============================================================================
// === COLOR AND HDR ===
// ============================================================================

auto cVaapiDecoder::ApplyColorHints(AVFrame *frame) const noexcept -> void {
    // An explicit in-bitstream VUI always wins over the container.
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
    // The container fills only what the frame lacks (VP9/AV1 keep it in the MKV/MP4 header).
    if (info.kind != StreamHdrKind::Sdr) {
        if (!info.hasMastering && hintHasMastering) {
            info.hasMastering = true;
            info.mastering = hintMastering;
        }
        if (!info.hasContentLight && hintHasContentLight) {
            info.hasContentLight = true;
            info.contentLight = hintContentLight;
        }
    }
    return info;
}

[[nodiscard]] auto cVaapiDecoder::WantsHdrPassthrough(const HdrStreamInfo &info) const noexcept -> bool {
    if (info.kind == StreamHdrKind::Sdr) {
        return false;
    }
    const HdrMode userMode = vaapiConfig.hdrMode.load(std::memory_order_relaxed);
    if (userMode == HdrMode::Off) {
        return false;
    }
    // The GPU-side minimum, as even SW-decoded HEVC Main10 is uploaded as P010.
    if (!vaapiContext->caps.vppP010 || !display) {
        return false;
    }
    // On skips the EDID gate but still needs every KMS prerequisite (a partial set shows black); Auto also needs the
    // sink's EDID EOTF for this kind.
    return (userMode == HdrMode::On) ? display->CanDriveHdrPlane() : display->SupportsHdrPassthrough(info.kind);
}

// ============================================================================
// === FILTER GRAPH ===
// ============================================================================

[[nodiscard]] auto cVaapiDecoder::BuildFilterGraph(AVFrame *firstFrame, bool compactLog) -> bool {
    if (!display) [[unlikely]] {
        esyslog("vaapivideo/decoder: no display for filter setup");
        return false;
    }
    if (!codecCtx) [[unlikely]] {
        esyslog("vaapivideo/decoder: no codec context for filter setup");
        return false;
    }

    // Staged before the build, so the next atomic commit carries (or clears) the HDR metadata.
    const HdrStreamInfo hdrInfo = ResolveHdrInfo(firstFrame);
    const bool hdrPassthrough = WantsHdrPassthrough(hdrInfo);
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
    // Of the mode, not the rect: a ScaleVideo() sub-rect inherits the raster's anamorphism.
    const AspectRatio outputPar = display->GetOutputPixelAspect();
    params.outputParNum = outputPar.num;
    params.outputParDen = outputPar.den;
    // Staged too: the mediaplayer requests the mode before the first frame decodes, so the first chain already paces
    // for it.
    params.outputRefreshMilliHz = display->GetTargetRefreshMilliHz();
    // The active mode, not the request: 3D geometry only once the TV gets the 3D signal (each modeset rebuilds).
    params.stereo3d = display->GetActiveMode().flags & DRM_MODE_FLAG_3D_MASK;
    params.hdrPassthrough = hdrPassthrough;
    params.hdrInfo = hdrInfo;
    // The active mode decides, as a bigger one may exceed the link at 10 bpc.
    if (!hdrPassthrough && vaapiConfig.deepColor.load(std::memory_order_relaxed) == DeepColorMode::Auto) {
        params.deepOutput = vaapiContext->caps.vppP010 && display->SupportsDeepColor();
        if (!params.deepOutput && !compactLog) {
            dsyslog("vaapivideo/decoder: 10-bit output unsupported at this mode -- NV12 output");
        }
    }
    params.deintMode = vaapiContext->caps.deintMode;
    params.deintModeMask = vaapiContext->caps.deintModeMask;
    // Post-processing policies, re-read on every rebuild so a setup change applies live.
    params.userDeintMode = vaapiConfig.deintMode.load(std::memory_order_relaxed);
    params.deband = vaapiConfig.deband.load(std::memory_order_relaxed);
    params.denoise = vaapiConfig.denoiseMode.load(std::memory_order_relaxed);
    params.scale = vaapiConfig.scaleMode.load(std::memory_order_relaxed);
    params.sharpen = vaapiConfig.sharpenMode.load(std::memory_order_relaxed);
    // Only when the GPU has that filter: an absent one would fail the whole graph.
    params.hwDenoiseLevel = (params.denoise == DenoiseMode::Hw && vaapiContext->caps.vppDenoise)
                                ? vaapiConfig.denoiseLevel.load(std::memory_order_relaxed)
                                : 0;
    params.hwSharpenLevel = (params.sharpen == SharpenMode::Hw && vaapiContext->caps.vppSharpness)
                                ? vaapiConfig.sharpenLevel.load(std::memory_order_relaxed)
                                : 0;
    params.trickMode = trickSpeed.load(std::memory_order_relaxed) != 0;
    params.stillPicture = stillPictureMode.load(std::memory_order_relaxed);
    params.compactLog = compactLog;
    // Manual zoom: the level is a zoom-in in tenths of a percent (344 = z 1.344, 0 = Off); the per-side crop that
    // refills the screen at magnification z is (1 - 1/z)/2.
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
    // On failure too, so a failed rebuild reports the chain's 20 ms fallback, not the previous graph's cadence.
    outputFrameMs.store(filterChain.GetOutputFrameMs(), std::memory_order_relaxed);
    return built;
}

auto cVaapiDecoder::CancelFilterRebuild() noexcept -> void {
    // The next Build() reads the current rect, zoom and config anyway, so the stale request would only rebuild an
    // identical graph. Reset paths only: TakeFilterRebuild() and TakeGeometryChange() own their request. Callers hold
    // codecMutex; a racing RequestFilterRebuild() costs at worst one redundant rebuild.
    rebuildPending.store(false, std::memory_order_relaxed);
    rebuildFirstMs.store(0, std::memory_order_relaxed);
    rebuildLastMs.store(0, std::memory_order_relaxed);
}

[[nodiscard]] auto cVaapiDecoder::CreateVaapiFrame(AVFrame *src) const -> std::unique_ptr<VaapiFrame> {
    if (!src || src->format != AV_PIX_FMT_VAAPI) [[unlikely]] {
        return nullptr;
    }

    auto vaapiFrame = std::make_unique<VaapiFrame>();

    // The surface reference travels with avFrame (to the DrmFramebuffer on mapping).
    vaapiFrame->avFrame = av_frame_clone(src);
    if (!vaapiFrame->avFrame) [[unlikely]] {
        return nullptr;
    }

    // Pin the producing VPP graph; null in the unfiltered-surface case.
    vaapiFrame->graphToken = filterChain.GetCurrentGraphToken();

    // FFmpeg VAAPI ABI: data[3] carries the VASurfaceID as a uintptr_t, not a pointer; never dereference it.
    vaapiFrame->vaSurfaceId = static_cast<VASurfaceID>(std::bit_cast<uintptr_t>(vaapiFrame->avFrame->data[3]));
    vaapiFrame->pts = src->pts;
    // Per frame: Action() leaves still mode right after the drain, before the presenter has shown its output.
    vaapiFrame->stillPicture = stillPictureMode.load(std::memory_order_acquire);

    return vaapiFrame;
}

auto cVaapiDecoder::FilterDecodedFrame(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void {
    (void)PrepareDecodedFrame();
    FillMissingFramePts(decodedFrame.get());

    const int64_t sourcePts = decodedFrame->pts;
    const size_t prevOutCount = outFrames.size();
    {
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        if (!filterChain.IsBuilt()) {
            // Second build site, with the decode loop's compact rules: reverse trick drains every keyframe step here
            // and would log the full diagnostic per step.
            const bool compactLog = rebuildCompact.exchange(false, std::memory_order_acq_rel) ||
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
            // Filter build failed (GPU OOM, driver bug): pass the raw frame through unscaled.
            if (auto vaapiFrame = CreateVaapiFrame(decodedFrame.get())) {
                outFrames.push_back(std::move(vaapiFrame));
            }
        }
    }

    StampFilterOutputs(outFrames, prevOutCount, sourcePts, IsSeekingTrick(),
                       static_cast<int64_t>(outputFrameMs.load(std::memory_order_relaxed)));
}

namespace {

/// Repair the stamps of the chain's EOF flush: deinterlace_vaapi before FFmpeg 9.1 keeps prev_pts in an int (truncating
/// past 2^31 ticks, 6.6 h), yadif skips the NOPTS check, and the presenter would drop the last picture as stale. No
/// real jump can occur inside a flush.
auto RepairEosFlushPts(std::vector<std::unique_ptr<VaapiFrame>> &frames, size_t firstFlushIndex, int64_t referencePts,
                       int64_t frameDuration90k) noexcept -> void {
    constexpr int64_t kMaxStep90k = int64_t{10} * 1000 * PTS_TICKS_PER_MS; // 10 s
    if (referencePts == AV_NOPTS_VALUE) {
        return;
    }
    for (size_t i = firstFlushIndex; i < frames.size(); ++i) {
        int64_t &pts = frames.at(i)->pts;
        if (pts == AV_NOPTS_VALUE || pts < referencePts - kMaxStep90k || pts > referencePts + kMaxStep90k) {
            pts = referencePts + frameDuration90k;
        }
        referencePts = pts;
    }
}

} // namespace

auto cVaapiDecoder::FlushFilterChain(std::vector<std::unique_ptr<VaapiFrame>> &outFrames, bool compactRebuild) -> void {
    // The NULL send releases the frames a temporal filter (bwdif, deinterlace_vaapi) still holds.
    if (!filterChain.IsBuilt()) {
        return;
    }
    const cMutexLock vaLock(&display->GetVaDriverMutex());
    const size_t firstFlushIndex = outFrames.size();
    const int64_t referencePts = firstFlushIndex > 0 ? outFrames.back()->pts : lastPts.load(std::memory_order_acquire);
    if (filterChain.SendFrame(nullptr) >= 0) {
        ReceiveFilteredFrames(outFrames);
        // Contiguous playback only: FF/REW step whole GOPs, so a stamp far from the last one is real there, and
        // rewriting it forward would make reverse discard it.
        if (!IsSeekingTrick()) {
            RepairEosFlushPts(outFrames, firstFlushIndex, referencePts,
                              static_cast<int64_t>(outputFrameMs.load(std::memory_order_relaxed)) * PTS_TICKS_PER_MS);
        }
    }
    RetireFilterGraph(compactRebuild);
}

auto cVaapiDecoder::ReceiveFilteredFrames(std::vector<std::unique_ptr<VaapiFrame>> &outFrames) -> void {
    // A hard error retires the graph here: buffersrc only queues the input, so the graph fails on the receive side, and
    // the next SendFrame() would keep succeeding against a broken graph.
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
    // Set-only: a plain Clear() cancels the flag on the present thread (PerformJitterFlush()), together with the flush
    // it belongs to.
    CancelFilterRebuild();
    filterChain.Reset();
    if (compactRebuild) {
        rebuildCompact.store(true, std::memory_order_release);
    }
}

[[nodiscard]] auto cVaapiDecoder::TakeFilterRebuild() noexcept -> bool {
    if (!rebuildPending.load(std::memory_order_acquire)) {
        return false;
    }
    // Each rebuild retires a VPP graph and its surface pool: wait for the burst to settle, but never past
    // DECODER_REBUILD_DEFER_MAX_MS.
    const uint64_t nowMs = cTimeMs::Now();
    if (nowMs - rebuildLastMs.load(std::memory_order_relaxed) < DECODER_REBUILD_DEBOUNCE_MS &&
        nowMs - rebuildFirstMs.load(std::memory_order_relaxed) < DECODER_REBUILD_DEFER_MAX_MS) {
        return false;
    }
    // Flag first, burst start second: a request landing in between fails its burst CAS (start still nonzero) but
    // re-sets the flag, so it is never lost; at worst the next take skips the debounce.
    rebuildPending.store(false, std::memory_order_release);
    rebuildFirstMs.store(0, std::memory_order_relaxed);
    return true;
}

// ============================================================================
// === A/V SYNC ===
// ============================================================================

[[nodiscard]] auto cVaapiDecoder::BeginCatchUpLogCycle() noexcept -> bool {
    const uint64_t nowMs = cTimeMs::Now();
    // Keyed off the previous entry, logged or suppressed: keyed off the last logged one, a run would log every interval
    // and never reach the longer "sustained" summary.
    const bool runActive = lastCatchUpEntryMs != 0 && (nowMs - lastCatchUpEntryMs) < DECODER_CATCHUP_LOG_MS;
    lastCatchUpEntryMs = nowMs;
    if (runActive) {
        // Suppress this entry; its exit adds the cycle to the summary.
        catchUpLogThisCycle = false;
        return false;
    }
    // A run that just ended logs its "settled" summary first.
    if (mutedCatchUps > 0) {
        isyslog("vaapivideo/decoder: catch-up cycling settled -- cycles=%d drops=%d wall=%llums, since the last report",
                mutedCatchUps, mutedCatchUpDrops, static_cast<unsigned long long>(mutedCatchUpWallMs));
        mutedCatchUps = 0;
        mutedCatchUpDrops = 0;
        mutedCatchUpWallMs = 0;
    }
    nextCatchUpSummaryMs = 0; // re-armed by the next run's first suppressed exit
    catchUpLogThisCycle = true;
    return true;
}

auto cVaapiDecoder::DropStaleJitterFrames(cAudioProcessor *audio) -> void {
    // Faster than SyncAndSubmitFrame()'s one-by-one path after a decode stall or USB audio re-sync.
    const int64_t latency = GetSyncLatency90k(audio);
    int dropped = 0;
    int64_t firstDelta90k = 0;
    // Catch-up may empty it silently; otherwise one frame stays for the display.
    const bool silent = catchingUp;
    while ((silent ? !jitterBuffer.empty() : jitterBuffer.size() > 1) && !stopping.load(std::memory_order_relaxed)) {
        if (jitterBuffer.front()->stillPicture || jitterBuffer.front()->pts == AV_NOPTS_VALUE) {
            break;
        }
        const int64_t clock = audio->GetClock();
        if (clock == AV_NOPTS_VALUE) {
            break;
        }
        // Inside the hard window the soft corridor handles the residual.
        const int64_t currentDelta = jitterBuffer.front()->pts - clock - latency;
        if (currentDelta >= -DECODER_SYNC_HARD_THRESHOLD_90K) {
            break;
        }
        if (dropped == 0) {
            firstDelta90k = currentDelta;
        }
        jitterBuffer.pop_front();
        ++syncDropSinceLog;
        ++dropped;
    }
    if (dropped > 0) {
        if (silent) {
            catchUpDrops += dropped;
        } else {
            // since_catch_up within ~2 s exposes a recovery loop: the drift outruns the follow-up margin (0 = no
            // catch-up yet). Throttled, as a rapid-seek burst fires this per seek and syslog I/O would block this hot
            // thread.
            staleDropsSinceLog += dropped;
            if (staleJitterLogGate.Elapsed() >= 500) {
                const uint64_t sinceCatchUpMs = (lastCatchUpExitMs != 0) ? (cTimeMs::Now() - lastCatchUpExitMs) : 0;
                tsyslog("vaapivideo/decoder: sync drop (stale-jitter bulk) -- count=%d first_raw=%+lldms "
                        "buf=%zu since_catch_up=%llums drops=%d",
                        dropped, static_cast<long long>(firstDelta90k / PTS_TICKS_PER_MS), jitterBuffer.size(),
                        static_cast<unsigned long long>(sinceCatchUpMs), staleDropsSinceLog);
                staleDropsSinceLog = 0;
                staleJitterLogGate.Set();
            }
        }
    }
}

[[nodiscard]] auto cVaapiDecoder::EnterCatchUp() noexcept -> bool {
    // The caller returns true for this frame without a submit, hence the first drop.
    catchingUp = true;
    catchUpStartMs = cTimeMs::Now();
    catchUpDrops = 1;
    ++syncDropSinceLog;
    return BeginCatchUpLogCycle();
}

[[nodiscard]] auto cVaapiDecoder::GetSyncLatency90k(const cAudioProcessor *audio) const noexcept -> int64_t {
    // Time to scanout from the last flip: a fixed frame is off by up to one vblank with the phase, and d= would not
    // show the screen.
    const int latencyMs = (audio && audio->IsPassthrough())
                              ? vaapiConfig.passthroughLatency.load(std::memory_order_relaxed)
                              : vaapiConfig.pcmLatency.load(std::memory_order_relaxed);
    const int64_t scanout90k = display ? display->GetScanoutDelay90k() : 0;
    const int64_t knob90k = static_cast<int64_t>(latencyMs) * PTS_TICKS_PER_MS;
    if (scanout90k > 0) {
        return knob90k + scanout90k;
    }
    return knob90k + (static_cast<int64_t>(outputFrameMs.load(std::memory_order_relaxed)) * PTS_TICKS_PER_MS);
}

[[nodiscard]] auto cVaapiDecoder::IsSyncLogHeartbeatDue() const -> bool {
    // Elapsed time, not a deadline, so TRACE on takes effect at once.
    return sinceSyncLog.Elapsed() >= (IsTraceEnabled() ? DECODER_SYNC_LOG_TRACE_MS : DECODER_SYNC_LOG_HEARTBEAT_MS);
}

auto cVaapiDecoder::LogSyncStats(int64_t rawDelta90k, int64_t latency90k, const cAudioProcessor *audio) -> void {
    // syncLogPending is checked after this guard, so a Clear()-armed request fires on the first post-warmup frame.
    if (!smoothedDeltaValid) {
        return;
    }
    const bool forced = syncLogPending.exchange(false, std::memory_order_relaxed);
    if (!forced && !nextSyncLog.TimedOut()) {
        return;
    }
    // The timer only evaluates: a line goes out when a counter ticked, the EMA drifted, or on the heartbeat. Otherwise
    // the window keeps accumulating, so d= covers the whole gap.
    const bool countersDirty = drainMissCount != 0 || syncDropSinceLog != 0 || syncSkipSinceLog != 0;
    const bool avgDrifted = std::abs(smoothedDelta90k - lastLoggedAvg90k) >= DECODER_SYNC_LOG_AVG_STEP_90K;
    if (!forced && !countersDirty && !avgDrifted && !IsSyncLogHeartbeatDue()) {
        nextSyncLog.Set(DECODER_SYNC_LOG_MS);
        return;
    }
    // d= is the interval mean, not a point sample; lat= follows the vblank phase (GetSyncLatency90k()).
    const int64_t meanRawDelta90k =
        (rawDeltaCountSinceLog > 0) ? (rawDeltaSumSinceLog90k / rawDeltaCountSinceLog) : rawDelta90k;
    const auto meanTenths = static_cast<long long>(meanRawDelta90k * 10 / PTS_TICKS_PER_MS);
    const auto avgTenths = static_cast<long long>(smoothedDelta90k * 10 / PTS_TICKS_PER_MS);
    // Fields: AVSYNC.md "Diagnostic log". GetQueueSizeRelaxed(), as this hot thread takes no audio lock for a log
    // field. Ungated (dsyslog), as the counters sum up the gated lines.
    const int64_t skew90k = streamAvSkew.load(std::memory_order_relaxed);
    dsyslog("vaapivideo/decoder: sync -- d=%+lld.%01lldms avg=%+lld.%01lldms av=%+lldms lat=%lldms buf=%zu aq=%zu "
            "miss=%d drop=%d skip=%d",
            meanTenths / 10, std::abs(meanTenths % 10), avgTenths / 10, std::abs(avgTenths % 10),
            static_cast<long long>((skew90k == AV_NOPTS_VALUE ? 0 : skew90k) / PTS_TICKS_PER_MS),
            static_cast<long long>(latency90k / PTS_TICKS_PER_MS), jitterBuffer.size(), audio->GetQueueSizeRelaxed(),
            drainMissCount, syncDropSinceLog, syncSkipSinceLog);
    rawDeltaSumSinceLog90k = 0;
    rawDeltaCountSinceLog = 0;
    drainMissCount = 0;
    syncDropSinceLog = 0;
    syncSkipSinceLog = 0;
    lastLoggedAvg90k = smoothedDelta90k;
    nextSyncLog.Set(DECODER_SYNC_LOG_MS);
    sinceSyncLog.Set();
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
    // Not lastCatchUpExitMs: this runs on many paths, and a reset here would pin "since_catch_up" at 0.
    // PerformJitterFlush() clears it.
}

[[nodiscard]] auto cVaapiDecoder::SyncAndSubmitFrame(std::unique_ptr<VaapiFrame> frame) -> bool {
    if (!frame || !display) [[unlikely]] {
        return false;
    }

    const int64_t pts = frame->pts;
    // Snapshot once, as a decode-thread rebuild may rewrite it.
    const int frameDurationMs = outputFrameMs.load(std::memory_order_relaxed);

    // --- Trick mode ---
    // A deferred trick exit past its grace resolves here too, as the loop-top call may not have run since this frame
    // became due; the frame then re-anchors normal play.
    if (trickSpeed.load(std::memory_order_acquire) != 0 && !PerformTrickExit()) {
        return SubmitTrickFrame(std::move(frame));
    }

    // Nothing to sync a still picture against: the sync logic would drop or delay it.
    if (frame->stillPicture) {
        if (pts != AV_NOPTS_VALUE) {
            PublishLastPts(pts);
        }
        return SubmitIfCurrent(std::move(frame));
    }

    if (pts != AV_NOPTS_VALUE) {
        PublishLastPts(pts);
    }

    // No audio processor or no PTS: nothing to sync against.
    auto *const audio = audioProcessor.load(std::memory_order_acquire);
    if (!audio || pts == AV_NOPTS_VALUE) {
        TracePresent(pts, audio, "unsynced", /*paced=*/false, 0);
        return SubmitIfCurrent(std::move(frame));
    }
    if (freerunFrames.load(std::memory_order_relaxed) > 0) {
        freerunFrames.fetch_sub(1, std::memory_order_relaxed);
        // Reset the whole controller, so the old clock domain does not bleed into the new one.
        pendingDrops = 0;
        ResetSmoothedDelta();
        TracePresent(pts, audio, "freerun", /*paced=*/false, 0);
        return SubmitIfCurrent(std::move(frame));
    }

    // Once per frame: a mid-frame PCM<->passthrough flip must not change it.
    const int64_t latency = GetSyncLatency90k(audio);
    const int64_t clock = audio->GetClock();
    if (clock == AV_NOPTS_VALUE) {
        // No clock (ALSA, codec or device reset): without the reset a stale EMA fires a bogus correction once the clock
        // re-anchors. Sources that skip Clear()/NotifyAudioChange() rely on this.
        pendingDrops = 0;
        ResetSmoothedDelta();
        // Heartbeat cadence, as a video-only source would repeat the line every interval.
        if (syncLogPending.exchange(false, std::memory_order_relaxed) ||
            (nextSyncLog.TimedOut() && IsSyncLogHeartbeatDue())) {
            tsyslog("vaapivideo/decoder: sync freerun (no clock) -- buf=%zu", jitterBuffer.size());
            nextSyncLog.Set(DECODER_SYNC_LOG_MS);
            sinceSyncLog.Set();
        }
        TracePresent(pts, audio, "no-clock freerun", /*paced=*/false, 0);
        return SubmitIfCurrent(std::move(frame));
    }

    // Pending drop of an earlier burst, whose trigger logged the count and reset the EMA.
    if (pendingDrops > 0) {
        --pendingDrops;
        ++syncDropSinceLog;
        return true;
    }

    // Positive = video ahead. The EMA updates only outside catch-up, so spike drops do not poison it.
    const int64_t rawDelta = pts - clock - latency;

    // Catch-up: silent bulk drop until the delta is back inside the corridor. Entered below on a spike (2x the hard
    // threshold, against a lone outlier), a stale pre-roll backlog during the warmup, or a sustained lag that
    // soft-behind cannot clear. The EMA reset on exit forces a fresh warmup before re-entry.
    if (catchingUp) {
        // Exit at -DECODER_SYNC_CORRIDOR_90K, not +halfFrame: a drop gains on the clock only while jitterBuffer holds
        // cached frames. Once drained, each drop waits a VPP cycle, and on marginal hardware (UHD upscale at ~50 fps)
        // the clock advances as fast as the PTS, so catch-up would never end. The residual stays below lip-sync
        // perception.
        if (rawDelta > -DECODER_SYNC_CORRIDOR_90K) {
            // Target: with a seek hint the converged pre-seek offset, so nothing settles afterward. Otherwise half a
            // frame past the clock: with no margin, a drain rate slightly below the audio rate drifts the head back
            // past -DECODER_SYNC_HARD_THRESHOLD_90K within seconds, and catch-up re-enters in a loop.
            const int64_t frameDuration90k = static_cast<int64_t>(frameDurationMs) * PTS_TICKS_PER_MS;
            const int64_t halfFrame90k = frameDuration90k / 2;
            const bool hasHint = (seekHintDelta90k != AV_NOPTS_VALUE);
            // The hint may reach +DECODER_SYNC_CORRIDOR_90K, not just halfFrame: low-fps content (15 fps on 50 Hz)
            // settles well above that, and a tighter clamp would leave the EMA drifting back up for seconds.
            const int64_t hintClamped = hasHint ? std::clamp<int64_t>(seekHintDelta90k, -DECODER_SYNC_CORRIDOR_90K + 1,
                                                                      DECODER_SYNC_CORRIDOR_90K)
                                                : halfFrame90k;
            const int64_t targetRaw = hasHint ? hintClamped : halfFrame90k;
            const int64_t shift = std::max<int64_t>(0, targetRaw - rawDelta);
            // At most 8 follow-up drops (160 ms at 50 fps): they cover the swing across the corridor, and an
            // unreachable target does not burn dozens of frames.
            const int followUpDrops =
                std::min<int>(8, static_cast<int>((shift + frameDuration90k - 1) / frameDuration90k));
            const auto targetMs = static_cast<long long>(targetRaw / PTS_TICKS_PER_MS);
            const uint64_t exitNowMs = cTimeMs::Now();
            const uint64_t cycleWallMs = exitNowMs - catchUpStartMs;
            if (catchUpLogThisCycle) {
                tsyslog("vaapivideo/decoder: catch-up complete -- dropped=%d wall=%llums exit_raw=%+lldms "
                        "follow_up=%d target=%+lldms hint=%s",
                        catchUpDrops, static_cast<unsigned long long>(cycleWallMs),
                        static_cast<long long>(rawDelta / PTS_TICKS_PER_MS), followUpDrops, targetMs, YesNo(hasHint));
            } else {
                ++mutedCatchUps;
                mutedCatchUpDrops += catchUpDrops;
                mutedCatchUpWallMs += cycleWallMs;
                if (nextCatchUpSummaryMs == 0) {
                    // First suppressed cycle of this run.
                    nextCatchUpSummaryMs = exitNowMs + DECODER_CATCHUP_SUMMARY_MS;
                } else if (exitNowMs >= nextCatchUpSummaryMs) {
                    // Still cycling at the interval: report and restart the aggregate.
                    isyslog(
                        "vaapivideo/decoder: catch-up cycling sustained -- cycles=%d drops=%d wall=%llums window=%dms, "
                        "the decoder cannot keep up",
                        mutedCatchUps, mutedCatchUpDrops, static_cast<unsigned long long>(mutedCatchUpWallMs),
                        DECODER_CATCHUP_SUMMARY_MS);
                    mutedCatchUps = 0;
                    mutedCatchUpDrops = 0;
                    mutedCatchUpWallMs = 0;
                    nextCatchUpSummaryMs = exitNowMs + DECODER_CATCHUP_SUMMARY_MS;
                }
            }
            catchingUp = false;
            catchUpDrops = 0;
            lastCatchUpExitMs = exitNowMs;
            ResetSmoothedDelta();
            // Only when jitterBuffer holds enough cached frames: on a drained pipeline each drop waits a VPP cycle
            // while audio advances a frame, so the burst would discard good frames for no gain and pin buf at 1.
            pendingDrops = (jitterBuffer.size() > static_cast<size_t>(followUpDrops)) ? followUpDrops : 0;
        } else {
            ++catchUpDrops;
            ++syncDropSinceLog;
            return true;
        }
    } else if (rawDelta < -2 * DECODER_SYNC_HARD_THRESHOLD_90K) {
        if (EnterCatchUp()) {
            tsyslog("vaapivideo/decoder: catch-up entered (spike) -- raw=%+lldms",
                    static_cast<long long>(rawDelta / PTS_TICKS_PER_MS));
        }
        return true;
    } else if (!smoothedDeltaValid && rawDelta < -2 * DECODER_SYNC_CORRIDOR_90K) {
        // Drains a stale pre-roll backlog before it poisons the EMA.
        if (EnterCatchUp()) {
            tsyslog("vaapivideo/decoder: catch-up entered (warmup) -- raw=%+lldms",
                    static_cast<long long>(rawDelta / PTS_TICKS_PER_MS));
        }
        return true;
    } else if (smoothedDeltaValid && smoothedDelta90k < -2 * DECODER_SYNC_CORRIDOR_90K) {
        if (EnterCatchUp()) {
            tsyslog("vaapivideo/decoder: catch-up entered (sustained) -- avg=%+lldms raw=%+lldms",
                    static_cast<long long>(smoothedDelta90k / PTS_TICKS_PER_MS),
                    static_cast<long long>(rawDelta / PTS_TICKS_PER_MS));
        }
        return true;
    }

    UpdateSmoothedDelta(rawDelta);
    LogSyncStats(rawDelta, latency, audio);

    // Hard-behind: drop the whole gap at once, as a single drop would leave ~DECODER_SYNC_HARD_THRESHOLD_90K pinned for
    // the cooldown. The 2-sample debounce ignores a lone GetClock() / snd_pcm_delay() outlier that would wipe ~1 s of
    // EMA.
    if (rawDelta < -DECODER_SYNC_HARD_THRESHOLD_90K) [[unlikely]] {
        if (++hardBehindDebounce < 2) {
            return SubmitIfCurrent(std::move(frame));
        }
        hardBehindDebounce = 0;
        const int correctMs = static_cast<int>(-rawDelta / PTS_TICKS_PER_MS);
        const int totalDrops = std::max(1, (correctMs + (frameDurationMs / 2)) / frameDurationMs);
        pendingDrops = totalDrops - 1;
        ++syncDropSinceLog;
        tsyslog("vaapivideo/decoder: sync drop (hard-behind) -- pts=%lld raw=%+lldms thr=%lldms drops=%d",
                static_cast<long long>(pts), static_cast<long long>(rawDelta / PTS_TICKS_PER_MS),
                static_cast<long long>(DECODER_SYNC_HARD_THRESHOLD_90K / PTS_TICKS_PER_MS), totalDrops);
        ResetSmoothedDelta();
        return true;
    }
    hardBehindDebounce = 0;

    uint64_t preSleepMs = 0; // start of a sync sleep, for the EMA correction after the submit

    // Hard-ahead: replay blocks via WaitForAudioCatchUp(), live sleeps <= DECODER_SYNC_HARD_AHEAD_MAX_MS. Debounced
    // like hard-behind, against a 500 ms freeze on a lone snd_pcm_delay() spike.
    if (rawDelta > DECODER_SYNC_HARD_THRESHOLD_90K) {
        if (++hardAheadDebounce < 2) {
            return SubmitIfCurrent(std::move(frame));
        }
        hardAheadDebounce = 0;
        if (!liveMode.load(std::memory_order_relaxed)) {
            WaitForAudioCatchUp(audio, pts, latency, rawDelta);
            ++syncSkipSinceLog;
            tsyslog("vaapivideo/decoder: sync skip (hard-ahead replay, post audio-catchup) -- pts=%lld raw=%+lldms",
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
        cCondWait::SleepMs(bigSleepMs + frameDurationMs);
        if (display) {
            display->SetSyncSleeping(false);
        }
        ++syncSkipSinceLog;
        tsyslog("vaapivideo/decoder: sync skip (hard-ahead live) -- pts=%lld raw=%+lldms slept=%dms",
                static_cast<long long>(pts), static_cast<long long>(rawDelta / PTS_TICKS_PER_MS),
                bigSleepMs + frameDurationMs);
        pendingDrops = 0;
        syncCooldown.Set(DECODER_SYNC_COOLDOWN_MS);
    } else {
        hardAheadDebounce = 0;
    }

    // Soft corridor: the EMA triggers (real drift, not noise), the raw delta sizes the correction (the actual gap, not
    // the lagging mean). Behind: a drop burst and an EMA reset. Ahead: one sleep. The cooldown rate-limits both.
    if (syncCooldown.TimedOut() && smoothedDeltaValid) {
        const int64_t absDelta90k = smoothedDelta90k < 0 ? -smoothedDelta90k : smoothedDelta90k;
        if (absDelta90k > DECODER_SYNC_CORRIDOR_90K) {
            const int correctMs =
                std::min(static_cast<int>(std::abs(rawDelta) / PTS_TICKS_PER_MS), DECODER_SYNC_CORRECTION_MAX_MS);
            syncCooldown.Set(DECODER_SYNC_COOLDOWN_MS);

            if (smoothedDelta90k < 0) {
                const int totalDrops = std::max(1, (correctMs + (frameDurationMs / 2)) / frameDurationMs);
                pendingDrops = totalDrops - 1;
                const auto triggerAvgMs = static_cast<long long>(smoothedDelta90k / PTS_TICKS_PER_MS);
                ++syncDropSinceLog;
                tsyslog("vaapivideo/decoder: sync drop (soft-behind) -- pts=%lld raw=%+lldms avg=%+lldms corr=%dms "
                        "drops=%d",
                        static_cast<long long>(pts), static_cast<long long>(rawDelta / PTS_TICKS_PER_MS), triggerAvgMs,
                        correctMs, totalDrops);
                ResetSmoothedDelta();
                return true;
            }
            // The EMA feedback follows after the submit, from the measured time.
            preSleepMs = cTimeMs::Now();
            if (display) {
                display->SetSyncSleeping(true);
            }
            cCondWait::SleepMs(correctMs + frameDurationMs);
            if (display) {
                display->SetSyncSleeping(false);
            }
            ++syncSkipSinceLog;
            tsyslog("vaapivideo/decoder: sync skip (soft-ahead) -- pts=%lld raw=%+lldms avg=%+lldms slept=%dms",
                    static_cast<long long>(pts), static_cast<long long>(rawDelta / PTS_TICKS_PER_MS),
                    static_cast<long long>(smoothedDelta90k / PTS_TICKS_PER_MS), correctMs + frameDurationMs);
        }
    }

    TracePresent(pts, audio, "paced", /*paced=*/true, rawDelta);
    const bool submitted = SubmitIfCurrent(std::move(frame));
    if (preSleepMs != 0) {
        // EMA feedback: subtract the measured shift.
        const auto elapsedMs = static_cast<int>(cTimeMs::Now() - preSleepMs);
        const int extraMs = std::max(0, elapsedMs - frameDurationMs);
        // Snapshot the EMA as the seek hint first: the `-=` below makes it transient for ~3 s at 15 fps, and a
        // FlushForSeek() meanwhile would seed the post-seek EMA from that.
        if (smoothedDeltaValid) {
            stableDelta90k = smoothedDelta90k;
            stableDeltaCapturedMs = cTimeMs::Now();
        }
        smoothedDelta90k -= static_cast<int64_t>(extraMs) * PTS_TICKS_PER_MS;
        // A deliberate sleep, not starvation: skip the next miss check.
        sleptInLastSubmit = true;
    }
    return submitted;
}

auto cVaapiDecoder::UpdateSmoothedDelta(int64_t rawDelta90k) noexcept -> void {
    // A mean seeds the EMA, as the alternating field stamps of deinterlaced 50p skew early samples. Once per output
    // frame: a second call site would change the reaction time.
    rawDeltaSumSinceLog90k += rawDelta90k;
    ++rawDeltaCountSinceLog;

    if (!smoothedDeltaValid) {
        // Fast start: seed the EMA from the converged pre-seek offset and skip the warmup. One-shot, so later resets
        // warm up from real samples; a catch-up exit just before may already have used it as its target.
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
    const int64_t diff = rawDelta90k - smoothedDelta90k;
    emaResidual90k += diff;
    const int64_t step = emaResidual90k / DECODER_SYNC_EMA_SAMPLES;
    smoothedDelta90k += step;
    emaResidual90k -= step * DECODER_SYNC_EMA_SAMPLES;
}

auto cVaapiDecoder::WaitForAudioCatchUp(cAudioProcessor *audio, int64_t pts, int64_t latency, int64_t delta) -> void {
    tsyslog("vaapivideo/decoder: sync ahead -- d=%+lldms, waiting for audio",
            static_cast<long long>(delta / PTS_TICKS_PER_MS));

    // 1 s headroom, max 5 s: a dead audio path must not block indefinitely.
    const int64_t maxWaitMs = std::min<int64_t>((delta / PTS_TICKS_PER_MS) + 1000, 5000LL);
    const cTimeMs deadline(static_cast<int>(maxWaitMs));

    // A deliberate pause: the display's underrun detector must not count the re-presents.
    if (display) {
        display->SetSyncSleeping(true);
    }
    while (!deadline.TimedOut() && !stopping.load(std::memory_order_relaxed)) {
        // Armed by a flush or audio change: bail, so the new clock domain starts fresh.
        if (freerunFrames.load(std::memory_order_relaxed) > 0) {
            break;
        }
        const int64_t freshClock = audio->GetClock();
        if (freshClock == AV_NOPTS_VALUE) {
            break;
        }
        const int64_t remaining90k = pts - freshClock - latency;
        if (remaining90k <= 0) {
            break;
        }
        // In chunks, so a Clear() or Shutdown() ends this multi-second wait within one of them.
        cCondWait::SleepMs(
            static_cast<int>(std::clamp<int64_t>(remaining90k / PTS_TICKS_PER_MS, 10, DECODER_IDLE_WAIT_MS)));
    }
    if (display) {
        display->SetSyncSleeping(false);
    }

    // A deliberate wait, not starvation: skip the next miss check.
    sleptInLastSubmit = true;
    ResetSmoothedDelta();
    syncCooldown.Set(DECODER_SYNC_COOLDOWN_MS);
    syncLogPending.store(true, std::memory_order_relaxed);
}

// ============================================================================
// === PRESENTATION THREAD ===
// ============================================================================

auto cVaapiDecoder::GetWakeThreshold90k() const noexcept -> int64_t {
    // Half a refresh period each way picks the vblank nearest the frame; half a frame would allow a whole vblank
    // early where frames outlast it (25p on 50 Hz).
    if (const uint32_t refreshMilliHz = display ? display->GetOutputRefreshMilliHz() : 0; refreshMilliHz != 0) {
        return (PTS_TICKS_PER_MS * 1'000'000) / (2 * static_cast<int64_t>(refreshMilliHz));
    }
    return static_cast<int64_t>(outputFrameMs.load(std::memory_order_relaxed)) * PTS_TICKS_PER_MS / 2;
}

auto cVaapiDecoder::IsPresentEpochStale() const noexcept -> bool {
    return clearEpoch.load(std::memory_order_acquire) != presentEpoch;
}

auto cVaapiDecoder::PerformJitterFlush(uint64_t &lastDrainMs, bool preserveSeekHint) noexcept -> void {
    // The GPU-vs-audio offset (decode + VPP + KMS queue latency vs ALSA hw_ptr) belongs to the pipeline, not to the
    // position, so a seek keeps it as a fast-start hint; after a plain Clear() other content can have other decode
    // latency.
    //
    // The source is stableDelta90k while fresh, as a recent correction leaves smoothedDelta90k at a transient low. An
    // invalid EMA keeps the stored hint: in a rapid seek burst no frame may have reseeded it since the previous flush,
    // whose hint is still current.
    if (preserveSeekHint) {
        if (smoothedDeltaValid) {
            // An older snapshot comes from another operating point, and smoothedDelta90k has been running clean since.
            const uint64_t nowMs = cTimeMs::Now();
            const bool stableHintFresh = stableDelta90k != AV_NOPTS_VALUE && stableDeltaCapturedMs != 0 &&
                                         nowMs - stableDeltaCapturedMs <= DECODER_SYNC_HINT_AGE_MAX_MS;
            const int64_t rawHint90k = stableHintFresh ? stableDelta90k : smoothedDelta90k;
            // Clamped, as a hint above +DECODER_SYNC_CORRIDOR_90K would seed an EMA that trips soft-ahead on the very
            // next frame, a double correction.
            seekHintDelta90k =
                std::clamp<int64_t>(rawHint90k, -DECODER_SYNC_CORRIDOR_90K + 1, DECODER_SYNC_CORRIDOR_90K);
        }
    } else {
        seekHintDelta90k = AV_NOPTS_VALUE;
        // Cancel a compact-log request that an overridden FlushForSeek() left armed: new content gets the full graph
        // dump.
        rebuildCompact.store(false, std::memory_order_release);
    }
    ResetSmoothedDelta();
    jitterBuffer.clear();
    pendingDrops = 0;
    lastDrainMs = 0;
    // "since_catch_up" is only meaningful within one playback session.
    lastCatchUpExitMs = 0;
    catchUpLogThisCycle = false;
    // A seek keeps the log-throttle state, so a rapid seek burst counts as one throttled run instead of logging a pair
    // per seek, which would block this hot thread on syslog I/O.
    if (!preserveSeekHint) {
        lastCatchUpEntryMs = 0;
        mutedCatchUps = 0;
        mutedCatchUpDrops = 0;
        mutedCatchUpWallMs = 0;
        nextCatchUpSummaryMs = 0;
        // LogSyncStats() resets these only after warmup, so pre-switch counts would show as a phantom drop spike in the
        // new content's first line. A seek's catch-up drops do belong to it.
        drainMissCount = 0;
        syncDropSinceLog = 0;
        syncSkipSinceLog = 0;
        rawDeltaSumSinceLog90k = 0;
        rawDeltaCountSinceLog = 0;
    }
}

auto cVaapiDecoder::PresentAction() -> void {
    uint64_t noClockBlockedSinceMs{0}; ///< Start of the no-clock hold; 0 = not holding
    uint64_t lastDrainMs{0};
    uint64_t missGraceUntilMs{0}; ///< End of the drain-miss grace; armed by each consumed flush
    cTimeMs futureDropLogGate;    ///< Rate-limits the "head too far in the future" log
    size_t futureDropSinceLog{};  ///< Future-head frames dropped since the last log line

    while (!stopping.load(std::memory_order_acquire)) {
        // presentEpoch is read after the exchange, so the splice below uses the freshest epoch and drops a
        // just-superseded batch.
        if (const int flushRequest = jitterFlushRequest.exchange(0, std::memory_order_acquire); flushRequest != 0) {
            PerformJitterFlush(lastDrainMs, /*preserveSeekHint=*/flushRequest == 2);
            noClockBlockedSinceMs = 0;
            missGraceUntilMs = cTimeMs::Now() + DECODER_DRAIN_MISS_GRACE_MS;
        }
        presentEpoch = clearEpoch.load(std::memory_order_acquire);

        // A flush armed since would have this iteration drain the first new frame with stale EMA/drop state: consume it
        // first.
        if (jitterFlushRequest.load(std::memory_order_acquire) != 0) {
            continue;
        }

        // Before the splice, so its clearEpoch bump refreshes presentEpoch and the splice purges the trick-era reserve.
        (void)PerformTrickExit();

        // Drop frames of a superseded epoch. clearEpoch only grows, so a producedEpoch above presentEpoch is newer than
        // this iteration's snapshot: keep that frame, the next iteration re-validates it. The broadcast resumes a
        // backpressured decode thread.
        {
            const cMutexLock handoffLock(&handoffMutex);
            while (!handoffQueue.empty()) {
                if (handoffQueue.front()->producedEpoch < presentEpoch) {
                    handoffQueue.pop_front();
                    continue;
                }
                // Full: a stuck but valid clock releases nothing. Leaving the rest in handoffQueue bounds the GPU
                // surfaces and throttles the decode thread.
                if (jitterBuffer.size() >= DECODER_RESERVE_CAPACITY) {
                    break;
                }
                jitterBuffer.push_back(std::move(handoffQueue.front()));
                handoffQueue.pop_front();
            }
            handoffNotFull.Broadcast();
        }

        // Frames spliced earlier may be superseded by now. Epochs only grow, so they sit at the front; `<`, not `!=`,
        // as in the splice.
        while (!jitterBuffer.empty() && jitterBuffer.front()->producedEpoch < presentEpoch) {
            jitterBuffer.pop_front();
        }

        auto *const audio = audioProcessor.load(std::memory_order_acquire);

        // Bulk-drop stale heads (post-seek, long decode stall, trick-exit backlog). Not while paused: every held frame
        // is still to be shown. Not in trick play: SubmitTrickFrame() paces it, and a clock still pinned by the pause
        // before it would make every slow-reverse frame look late.
        if (audio && !jitterBuffer.empty() && !devicePaused.load(std::memory_order_acquire) &&
            trickSpeed.load(std::memory_order_acquire) == 0) {
            DropStaleJitterFrames(audio);
        }

        // The freerun budget and pendingDrops bypass the due-gate.
        while (!jitterBuffer.empty() && !stopping.load(std::memory_order_relaxed)) {
            // A flush raced this iteration: neither show pre-flush frames nor spend the new freerun budget on them; the
            // next iteration empties jitterBuffer.
            if (IsPresentEpochStale()) [[unlikely]] {
                break;
            }
            // SubmitTrickFrame() paces trick frames. The audio clock goes NOPTS ~1 s into trick play, so the due-gate
            // would hold them in the no-clock window or drop them as future heads.
            const bool inTrick = trickSpeed.load(std::memory_order_acquire) != 0;

            // Presentation hold (see SetDevicePaused()), trick play included: VDR pauses slow motion with a bare
            // Freeze(). The trackers reset, so the pause does not read as a stall on resume. A still picture was sent
            // to be shown.
            const bool stillPicture = jitterBuffer.front()->stillPicture;
            if (devicePaused.load(std::memory_order_acquire) && !stillPicture) [[unlikely]] {
                noClockBlockedSinceMs = 0;
                lastDrainMs = 0;
                break;
            }
            // The display refuses frames during a mode change (~250 ms). Without the hold a clock-less stream loses
            // them at decode speed and runs fast; with a clock the due-gate drops the late ones.
            if (display && display->IsModeChangePending()) [[unlikely]] {
                lastDrainMs = 0;
                break;
            }
            const bool consumingDrop = pendingDrops > 0;
            const bool canFreerun = freerunFrames.load(std::memory_order_relaxed) > 0;

            // A still picture (a DVD menu's VOBU, often a whole GOP) is submitted unsynced anyway.
            if (!inTrick && !consumingDrop && !canFreerun && !stillPicture && audio) {
                // With a valid clock, hold until the head PTS is due. A missing clock (track switch,
                // ALSA reset, video-only stream) falls through to SyncAndSubmitFrame()'s no-clock freerun.
                const int64_t clock = audio->GetClock();
                // Only once audio is queued: none may come (a DVD's silent clip), and a silent lead-in would use up the
                // hold.
                if (clock == AV_NOPTS_VALUE && audio->HasQueuedSinceClear()) {
                    // Hold, so freerun does not submit pre-anchor video at VSync rate and leave the head far ahead of
                    // the clock. After DECODER_NO_CLOCK_HOLD_MS, or near the cap, fall through without resetting
                    // noClockBlockedSinceMs, so a stuck-NOPTS stream does not re-hold and stutter; a flush or a valid
                    // clock re-arms it.
                    const uint64_t nowMs = cTimeMs::Now();
                    if (noClockBlockedSinceMs == 0) {
                        noClockBlockedSinceMs = nowMs;
                    }
                    // The decode thread stops a whole batch short of the cap.
                    const bool nearCap = jitterBuffer.size() + DECODER_BATCH_MAX_FRAMES > DECODER_RESERVE_CAPACITY;
                    if (!nearCap && nowMs - noClockBlockedSinceMs < DECODER_NO_CLOCK_HOLD_MS) {
                        break;
                    }
                } else {
                    noClockBlockedSinceMs = 0;
                    const int64_t headPts = jitterBuffer.front()->pts;
                    if (clock != AV_NOPTS_VALUE && headPts != AV_NOPTS_VALUE) {
                        // Only into an empty display queue: it drains at the arrival rate, so extra depth (mode switch,
                        // audio-clock jump) would stay as lag the sync never measures, while a late frame held here can
                        // still be dropped.
                        if (display && display->GetPendingDepth() != 0) {
                            break;
                        }
                        const int64_t dueIn = headPts - clock - GetSyncLatency90k(audio);
                        const int64_t frameDuration90k =
                            static_cast<int64_t>(outputFrameMs.load(std::memory_order_relaxed)) * PTS_TICKS_PER_MS;
                        // Over a frame late with a successor at hand: drop it, or a lag inside the corridor would stay.
                        // A whole frame, as until then it is the better picture, and the margin keeps drop and hold
                        // apart.
                        if (dueIn < -frameDuration90k && jitterBuffer.size() > 1) {
                            jitterBuffer.pop_front();
                            ++syncDropSinceLog;
                            continue;
                        }
                        if (dueIn > GetWakeThreshold90k()) {
                            // A real PTS discontinuity, not a startup offset: drop it, catch-up handles the residual.
                            if (dueIn > DECODER_DRAIN_FUTURE_MAX_MS * PTS_TICKS_PER_MS) {
                                // Throttled: a discontinuity fires this per frame, which would block this hot thread on
                                // syslog.
                                ++futureDropSinceLog;
                                if (futureDropLogGate.Elapsed() >= 500) {
                                    tsyslog("vaapivideo/decoder: head too far in the future -- due_in=%+lldms buf=%zu "
                                            "dropped=%zu",
                                            static_cast<long long>(dueIn / PTS_TICKS_PER_MS), jitterBuffer.size(),
                                            futureDropSinceLog);
                                    futureDropSinceLog = 0;
                                    futureDropLogGate.Set();
                                }
                                jitterBuffer.pop_front();
                                continue;
                            }
                            // Hold until due; the post-flush freerun frame stays on screen. A hold outside the corridor
                            // zeroes lastDrainMs, so the resume is not flagged as a miss.
                            if (dueIn > DECODER_SYNC_CORRIDOR_90K) {
                                lastDrainMs = 0;
                            }
                            break;
                        }
                    }
                }
            }

            // Not misses: trick holds and the first drain after them, the gap after a sync-correction sleep, a resumed
            // still-frame hold (lastDrainMs == 0) and the grace after a flush.
            const bool consumedSleep = std::exchange(sleptInLastSubmit, false);
            const uint64_t nowMs = cTimeMs::Now();
            if (!inTrick && !consumedSleep && lastDrainMs > 0 && nowMs >= missGraceUntilMs &&
                static_cast<int>(nowMs - lastDrainMs) > outputFrameMs.load(std::memory_order_relaxed) * 2) {
                ++drainMissCount;
            }
            lastDrainMs = inTrick ? 0 : nowMs;

            auto drainFrame = std::move(jitterBuffer.front());
            jitterBuffer.pop_front();
            (void)SyncAndSubmitFrame(std::move(drainFrame));
            // Republish per frame, after the submit (no premature 0 for an EOS poll): without a clock one drain runs a
            // whole reserve out at VSync pace, and a stale total would stall the decode thread. The last frame is
            // published at the end of the iteration.
            if (!jitterBuffer.empty()) {
                const cMutexLock handoffLock(&handoffMutex);
                publishedReserveSize.store(jitterBuffer.size() + handoffQueue.size(), std::memory_order_relaxed);
                handoffNotFull.Broadcast();
            }
        }

        // Handoffs and control changes broadcast handoffCondition, so waitMs only covers what does not: the head's due
        // time, audio-clock progress, the AV-delay knob. Never skip the sleep when due: that spins at 100% CPU.
        int waitMs = DECODER_IDLE_WAIT_MS; // jitterBuffer empty: park until the next handoff
        if (devicePaused.load(std::memory_order_acquire)) {
            // The pinned clock would clamp waitMs to 1 and wake at ~1 kHz for the whole pause; SetDevicePaused(false)
            // wakes it anyway.
            waitMs = DECODER_IDLE_WAIT_MS;
        } else if (!jitterBuffer.empty() && display && display->IsModeChangePending()) {
            // The modeset's end broadcasts nothing: poll, so the first frame on the new mode is not late.
            waitMs = 5;
        } else if (!jitterBuffer.empty()) {
            const bool consumingDrop = pendingDrops > 0;
            const bool canFreerun = freerunFrames.load(std::memory_order_relaxed) > 0;
            if (consumingDrop || canFreerun || !audio) {
                // Near-unreachable: here the drain only stops on an empty jitterBuffer or an epoch race.
                waitMs = 1;
            } else {
                const int64_t clock = audio->GetClock();
                const int64_t headPts = jitterBuffer.front()->pts;
                if (clock == AV_NOPTS_VALUE || headPts == AV_NOPTS_VALUE) {
                    // A real poll: the clock anchor broadcasts nothing, and first-frame latency after a seek rides on
                    // spotting it. DECODER_NO_CLOCK_HOLD_MS bounds it.
                    waitMs = 18;
                } else if (display && display->GetPendingDepth() != 0) {
                    // Gated until the queued frame leaves at the display's next pick, which broadcasts nothing. Wake 1
                    // ms after it (event delivery, cTimeMs truncation); poll a quarter period without a prediction.
                    if (const std::optional<int64_t> pickIn90k = display->GetPickDelay90k()) {
                        waitMs = static_cast<int>(*pickIn90k / PTS_TICKS_PER_MS) + 1;
                    } else {
                        waitMs = std::max(1, static_cast<int>(GetWakeThreshold90k() / (2 * PTS_TICKS_PER_MS)));
                    }
                } else {
                    const int64_t dueIn90k = headPts - clock - GetSyncLatency90k(audio);
                    // The audio clock runs ~1:1 with wall time, so the wake lands at the release threshold; the cap
                    // leaves far-from-due holds to the 10 Hz fallback tick.
                    waitMs = std::clamp(static_cast<int>((dueIn90k - GetWakeThreshold90k()) / PTS_TICKS_PER_MS), 1,
                                        DECODER_IDLE_WAIT_MS);
                }
            }
        }

        // Do not sleep past a pending trick-exit deadline, so the loop-top PerformTrickExit() fires on time even
        // without a frame.
        if (trickExitPending.load(std::memory_order_acquire)) {
            const uint64_t dueMs = trickExitDueMs.load(std::memory_order_relaxed);
            const uint64_t nowMs = cTimeMs::Now();
            const int exitWaitMs = (dueMs > nowMs) ? std::clamp(static_cast<int>(dueMs - nowMs), 1, 18) : 1;
            waitMs = std::min(waitMs, exitWaitMs);
        }

        // Under handoffMutex, so a handoff since the splice is not missed; a control broadcast in that window costs at
        // most waitMs.
        {
            const cMutexLock handoffLock(&handoffMutex);
            const size_t decodedReserve = jitterBuffer.size() + handoffQueue.size();
            publishedReserveSize.store(decodedReserve, std::memory_order_relaxed);
            // Wake a backpressured decode thread again: its predicate reads this total, and the splice's broadcast came
            // before the drain lowered it.
            const size_t reserveCap = (trickSpeed.load(std::memory_order_acquire) != 0) ? DECODER_TRICK_QUEUE_CAPACITY
                                                                                        : DECODER_RESERVE_CAPACITY;
            if (decodedReserve < reserveCap) {
                handoffNotFull.Broadcast();
            }
            // Also with frames the splice cannot take (jitterBuffer at the cap under a hold): skipping the wait would
            // spin at 100% CPU for the whole hold.
            if ((handoffQueue.empty() || jitterBuffer.size() >= DECODER_RESERVE_CAPACITY) &&
                !stopping.load(std::memory_order_acquire)) {
                handoffCondition.TimedWait(handoffMutex, waitMs);
            }
        }
    }

    presentExited.store(true, std::memory_order_release);
}

auto cVaapiDecoder::PublishLastPts(int64_t pts) noexcept -> void {
    // The only writer of a real PTS to lastPts. The recheck undoes a store that raced a flush, whose NOPTS it would
    // clobber (visible in cVaapiDevice::GetSTC()).
    if (IsPresentEpochStale()) [[unlikely]] {
        return;
    }
    lastPts.store(pts, std::memory_order_release);
    if (IsPresentEpochStale()) [[unlikely]] {
        lastPts.store(AV_NOPTS_VALUE, std::memory_order_release);
    }
}

[[nodiscard]] auto cVaapiDecoder::SubmitIfCurrent(std::unique_ptr<VaapiFrame> frame) -> bool {
    // A flush during a sleep before the submit leaves the frame in the old epoch.
    if (IsPresentEpochStale()) [[unlikely]] {
        return true;
    }
    return display->SubmitFrame(std::move(frame), DECODER_SUBMIT_TIMEOUT_MS);
}

auto cVaapiDecoder::TracePresent(int64_t pts, const cAudioProcessor *audio, const char *path, bool paced,
                                 int64_t rawDelta90k) noexcept -> void {
    // The first frame's clock relation predicts the still-frame hold (positive) or catch-up drops (negative). A frame
    // that a racing flush drops must not spend a one-shot milestone.
    if (IsPresentEpochStale()) [[unlikely]] {
        return;
    }
    if (const int64_t traceMs = startTrace.Fire(TRACE_PRESENTED); traceMs >= 0) [[unlikely]] {
        const int64_t clock = audio ? audio->GetClock() : AV_NOPTS_VALUE;
        if (clock == AV_NOPTS_VALUE || pts == AV_NOPTS_VALUE) {
            tsyslog("vaapivideo/decoder: trace +%lldms first frame presented (%s) -- pts=%lld buf=%zu, audio clock not "
                    "anchored yet",
                    static_cast<long long>(traceMs), path, static_cast<long long>(pts), jitterBuffer.size());
        } else {
            const int64_t dueIn90k = pts - clock - GetSyncLatency90k(audio);
            tsyslog("vaapivideo/decoder: trace +%lldms first frame presented (%s) -- pts=%lld clock=%lld "
                    "video_ahead=%+lldms buf=%zu, %s",
                    static_cast<long long>(traceMs), path, static_cast<long long>(pts), static_cast<long long>(clock),
                    static_cast<long long>(dueIn90k / PTS_TICKS_PER_MS), jitterBuffer.size(),
                    dueIn90k > 0 ? "still-frame hold until the audio clock catches up"
                                 : "catch-up drops until aligned");
        }
    }
    if (paced) {
        if (const int64_t traceMs = startTrace.Fire(TRACE_PACED); traceMs >= 0) [[unlikely]] {
            // av is the multiplex's own interleave (NoteAudioPts()), lat and raw the pipeline's answer to it, vbuf/abuf
            // the cushions that absorb it.
            const int64_t skew90k = streamAvSkew.load(std::memory_order_relaxed);
            const int64_t streamAv90k = (skew90k == AV_NOPTS_VALUE) ? 0 : skew90k;
            const int frameDurationMs = std::max(1, outputFrameMs.load(std::memory_order_relaxed));
            tsyslog(
                "vaapivideo/decoder: trace +%lldms A/V locked -- pts=%lld av=%+lldms lat=%lldms raw=%+lldms buf=%zu "
                "vbuf=%dms abuf=%dms",
                static_cast<long long>(traceMs), static_cast<long long>(pts),
                static_cast<long long>(streamAv90k / PTS_TICKS_PER_MS),
                static_cast<long long>(GetSyncLatency90k(audio) / PTS_TICKS_PER_MS),
                static_cast<long long>(rawDelta90k / PTS_TICKS_PER_MS), jitterBuffer.size(),
                static_cast<int>(jitterBuffer.size()) * frameDurationMs, audio ? audio->GetBufferedMs() : 0);
        }
    }
}

auto cVaapiDecoder::WakePresenter() noexcept -> void {
    const cMutexLock handoffLock(&handoffMutex);
    handoffCondition.Broadcast();
}
