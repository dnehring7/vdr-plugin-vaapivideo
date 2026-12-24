// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file audio.cpp
 * @brief ALSA audio sink: IEC61937 compressed passthrough with decoded-PCM fallback.
 *
 * Threading model:
 *   - PES producer: EnqueueData() parses under `mutex`, then EnqueuePacket() takes queueMutex only.
 *     Mediaplayer producers call EnqueuePacket() directly and never wait behind the ALSA write.
 *   - Consumer Action(): PCM decode holds `decoderMutex` against codec teardown, released across the ALSA write
 *     (which takes `mutex`); passthrough holds `mutex` across WritePassthroughUnit() against CloseSpdifMuxer().
 *   - GetClock() is lock-free, seqlock-paired with the clock publishers (WritePcmToAlsa() and the pause paths).
 */

#include "audio.h"
#include "caps.h"
#include "common.h"
#include "config.h"
#include "stream.h"

// ALSA
#include <alsa/asoundlib.h>

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/codec.h>
#include <libavcodec/codec_id.h>
#include <libavcodec/codec_par.h>
#include <libavcodec/defs.h>
#include <libavcodec/packet.h>
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
#include <libavutil/opt.h>
#include <libavutil/rational.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>
}
#pragma GCC diagnostic pop

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/remux.h>
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// Pin the derived constant to VDR's authoritative definition.
static_assert(PTS_TICKS_PER_MS == PTSTICKS / 1000, "PTS_TICKS_PER_MS must equal VDR PTSTICKS / 1000");

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

/// ALSA ring size, a floor (ALSA may negotiate slightly larger). An upper bound, not the running level: a 1x feed
/// keeps the ring at AUDIO_ALSA_START_MS (AVSYNC.md "Ring cushion").
constexpr int AUDIO_ALSA_BUFFER_MS = 800;
/// Consecutive full-ring waits (about 2 s of slices) before -EAGAIN falls into the write-error recovery tiers. A
/// running DAC frees ring space every slice, so only a sink that stopped draining without erroring reaches this.
constexpr int AUDIO_ALSA_EAGAIN_WAIT_LIMIT = 400;
constexpr int AUDIO_ALSA_EAGAIN_WAIT_MS = 5; ///< snd_pcm_wait() slice taken while the ring has no room
constexpr int AUDIO_ALSA_ERROR_LIMIT = 5;    ///< Consecutive snd_pcm_writei failures before device reopen
/// snd_pcm_open() mode for IEC61937: the words must reach the link unchanged, and a plug PCM would convert them (or
/// accept 8 channels and downmix them), softvol would scale them.
constexpr int AUDIO_ALSA_OPEN_EXACT =
    SND_PCM_NO_AUTO_RESAMPLE | SND_PCM_NO_AUTO_CHANNELS | SND_PCM_NO_AUTO_FORMAT | SND_PCM_NO_SOFTVOL;
/// Ring room Action() waits for unlocked before each packet; above the largest write (E-AC-3, 128 ms), so it fits.
constexpr int AUDIO_ALSA_WRITE_ROOM_MS = 200;
static_assert(AUDIO_ALSA_START_MS < AUDIO_ALSA_BUFFER_MS, "the ring must hold the start cushion plus write headroom");
static_assert(AUDIO_ALSA_START_MS + AUDIO_ALSA_WRITE_ROOM_MS <= AUDIO_ALSA_BUFFER_MS,
              "a ring at the start cushion must not wait for room");
/// Recovery cascades tolerated with no decoded frame before the sink asks the PES feed to re-detect. Each cascade is
/// AUDIO_DECODER_ERROR_LIMIT failures, so >= 150 packets yielding nothing: a mismatched codec, not a transient
/// discontinuity (any decoded frame resets the count).
constexpr int AUDIO_CASCADE_RECOVERY_LIMIT = 3;
/// After this age GetClock() returns AV_NOPTS_VALUE to force video freerun instead of drifting against a frozen
/// audio clock (channel switch, dead ALSA device).
constexpr uint64_t AUDIO_CLOCK_STALE_MS = 1000;
constexpr int AUDIO_DECODER_ERROR_LIMIT = 50; ///< Consecutive avcodec_send_packet failures before flush + parser reset
/// Minimum interval between repeated decode-error log messages.
constexpr int AUDIO_DECODER_ERROR_LOG_INTERVAL_MS = 2000;
/// Error logs suppressed after a decoder (re)init or flush; absorbs parser priming garbage on the first frames.
constexpr int AUDIO_DECODER_GRACE_PACKETS = 3;
/// Consecutive coreless DTS-HD units before passthrough gives up: one is the stray extension a seek can leave.
constexpr int AUDIO_DTS_CORELESS_LIMIT = 2;
/// The audio.h queue limits count ~32 ms AC-3 packets; a TrueHD access unit is 40 samples (1/1200 s at 48 kHz).
constexpr size_t AUDIO_QUEUE_TRUEHD_SCALE = 38;
/// Carrier frames of one TrueHD access unit (40 samples, 4 carrier frames each) on either HBR carrier.
constexpr int64_t AUDIO_TRUEHD_UNIT_FRAMES = 160;

// --- Stream-start trace milestones (cAudioProcessor::startTrace; see StreamStartTrace in common.h) ---
constexpr uint32_t TRACE_FIRST_WRITE = 1U << 0; ///< First ALSA write after the switch: the master clock anchors here
constexpr uint32_t TRACE_DAC_RUNNING = 1U << 1; ///< Ring crossed the start threshold; the DAC is audibly playing

} // namespace

// ============================================================================
// === HELPERS ===
// ============================================================================

namespace {

/// snd_pcm_prepare() outside a display modeset: see HdmiModesetMutex().
[[nodiscard]] auto PreparePcm(snd_pcm_t *handle) -> int {
    const cMutexLock lock(&HdmiModesetMutex());
    return snd_pcm_prepare(handle);
}

/// Discards the ring and prepares the device for new data.
auto DropAndPreparePcm(snd_pcm_t *handle) -> void {
    (void)snd_pcm_drop(handle);
    (void)PreparePcm(handle);
}

/// Believable snd_pcm_delay() ceiling (2x the ring): some drivers report stale multi-second delays for a few
/// writes after snd_pcm_drop+prepare.
[[nodiscard]] constexpr auto MaxSaneDelayFrames(unsigned rate) noexcept -> snd_pcm_sframes_t {
    return static_cast<snd_pcm_sframes_t>(static_cast<uint64_t>(rate) * AUDIO_ALSA_BUFFER_MS * 2 / 1000);
}

/// A decoder that has only the stream parameters (OpenDecoder()): raw PCM carries neither layout nor rate in-band, and
/// one without AV_CODEC_CAP_CHANNEL_CONF (WMA, ADPCM, APE) takes layout and framing from the container too.
[[nodiscard]] auto NeedsContainerLayout(AVCodecID codecId) -> bool {
    if (codecId >= AV_CODEC_ID_PCM_S16LE && codecId < AV_CODEC_ID_ADPCM_IMA_QT) {
        return true;
    }
    const AVCodec *codec = avcodec_find_decoder(codecId);
    return codec != nullptr && (codec->capabilities & AV_CODEC_CAP_CHANNEL_CONF) == 0;
}

/// IEC61937 carrier for @p params. DTS sends more than its core only with @p withDtsHd and an HD profile: Master Audio
/// (up to 24.5 Mbit/s) needs the 8-channel HBR carrier, High Resolution (up to 6 Mbit/s) the stereo 192 kHz one.
[[nodiscard]] constexpr auto PassthroughCarrierFor(const AudioStreamParams &params, bool withDtsHd) noexcept
    -> PassthroughCarrier {
    const unsigned streamRate = params.sampleRate > 0 ? static_cast<unsigned>(params.sampleRate) : 48000U;
    // The 44.1 kHz family keeps the 176.4 kHz carriers, every other rate takes the 192 kHz ones.
    const unsigned hbrRate = streamRate % 44100 == 0 ? 176400U : 192000U;
    switch (params.codecId) {
        case AV_CODEC_ID_TRUEHD:
            // A 61440-byte MAT frame (24 access units) plays in real time only on the 8ch carrier.
            return {.channels = 8, .rate = hbrRate};
        case AV_CODEC_ID_DTS:
            if (withDtsHd) {
                switch (params.profile) {
                    case AV_PROFILE_DTS_HD_MA:
                    case AV_PROFILE_DTS_HD_MA_X:
                    case AV_PROFILE_DTS_HD_MA_X_IMAX:
                        return {.channels = 8, .dtshdRate = static_cast<int>(hbrRate * 4), .rate = hbrRate};
                    case AV_PROFILE_DTS_HD_HRA:
                        return {.channels = 2, .dtshdRate = static_cast<int>(hbrRate), .rate = hbrRate};
                    default:
                        break;
                }
            }
            // The core bursts are timed for 48 kHz (44.1) even when the stream decodes at 96 or 192 kHz (X96, XLL).
            return {.rate = std::min(streamRate, hbrRate / 4)};
        case AV_CODEC_ID_EAC3:
        case AV_CODEC_ID_AC4:
        case AV_CODEC_ID_MPEGH_3D_AUDIO:
            // DD+, AC-4 and MPEG-H need 4x the stream rate so the receiver can reassemble the bursts.
            return {.rate = streamRate * 4};
        default:
            return {.rate = streamRate}; // AC-3
    }
}

/// snd_pcm_recover() outside a display modeset: an xrun recovers by prepare.
[[nodiscard]] auto RecoverPcm(snd_pcm_t *handle, int err) -> int {
    const cMutexLock lock(&HdmiModesetMutex());
    return snd_pcm_recover(handle, err, 1);
}

} // namespace

// ============================================================================
// === AUDIO PROCESSOR ===
// ============================================================================

cAudioProcessor::cAudioProcessor()
    : cThread("vaapivideo/audio"), mutex(std::make_unique<cMutex>()), queueMutex(std::make_unique<cMutex>()) {}

cAudioProcessor::~cAudioProcessor() noexcept { Shutdown(); }

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

[[nodiscard]] auto cAudioProcessor::Initialize(std::string_view alsaDevice) -> bool {
    if (alsaDevice.empty()) {
        esyslog("vaapivideo/audio: empty ALSA device name");
        return false;
    }

    const cMutexLock lock(mutex.get());

    if (initialized.load(std::memory_order_relaxed)) {
        if (alsaDeviceName == alsaDevice) {
            return true;
        }
        CloseDevice(); // different device: the processing thread stays, saving its create/destroy round trip
    }

    alsaDeviceName = std::string(alsaDevice);

    ProbeSinkCaps();

    if (!OpenAlsaDevice()) {
        CloseDevice();
        alsaDeviceName.clear();
        return false;
    }

    initialized.store(true, std::memory_order_release);
    stopping.store(false, std::memory_order_release);
    hasExited.store(false, std::memory_order_relaxed);
    // Start() after the flag writes: a stale stopping=true from a prior Shutdown() would end Action() at once.
    Start();
    return true;
}

[[nodiscard]] auto cAudioProcessor::IsInitialized() const noexcept -> bool {
    return initialized.load(std::memory_order_relaxed);
}

auto cAudioProcessor::Shutdown() -> void {
    // Only the first caller signals the thread; every caller still waits and runs CloseDevice(), so a stop the worker
    // flagged itself (fatal ALSA error) still closes the device.
    const bool wasStopping = stopping.exchange(true, std::memory_order_release);
    if (!wasStopping) {
        dsyslog("vaapivideo/audio: shutting down");
        packetCondition.Broadcast();
        Cancel(3);
    }

    const cTimeMs timeout(SHUTDOWN_TIMEOUT_MS);
    while (!hasExited.load(std::memory_order_acquire) && !timeout.TimedOut()) {
        packetCondition.Broadcast();
        cCondWait::SleepMs(10);
    }

    CloseDevice();
}

// ============================================================================
// === STREAM SETUP ===
// ============================================================================

[[nodiscard]] auto cAudioProcessor::OpenCodec(AVCodecID codecId, int sampleRate, int channels) -> bool {
    if (sampleRate <= 0 || channels <= 0) [[unlikely]] {
        esyslog("vaapivideo/audio: invalid parameters (%dHz %dch)", sampleRate, channels);
        return false;
    }

    return ApplyStreamParams({.channels = channels, .codecId = codecId, .sampleRate = sampleRate});
}

[[nodiscard]] auto cAudioProcessor::OpenCodecWithInfo(const AudioStreamInfo &info) -> bool {
    return ApplyStreamParams(info);
}

// ============================================================================
// === PACKET INPUT ===
// ============================================================================

auto cAudioProcessor::EnqueueData(const uint8_t *data, size_t size, int64_t pts) -> void {
    if (!data || size == 0) [[unlikely]] {
        return;
    }

    const cMutexLock lock(mutex.get());

    if (!decoder) [[unlikely]] {
        return;
    }

    // Cascade recovery handed over by DecodeToPcm() (see parserNeedsReset): recreate the parser here under `mutex`,
    // drop the packets it already emitted, and bump clearGeneration so a packet Action() already dequeued is dropped.
    if (parserNeedsReset.exchange(false, std::memory_order_acquire)) {
        dsyslog("vaapivideo/audio: cascade recovery -- recreating parser for %s",
                avcodec_get_name(streamParams.codecId));
        RecreateParser();
        ClearPacketQueue();
        clearGeneration.fetch_add(1, std::memory_order_release);
        // Cascades without a decoded frame mean the bitstream does not match the opened codec, which no parser
        // recreate fixes. Hand the verdict to the PES feed and stop parsing: the next PlayAudio() consumes it first.
        if (cascadeRecoveryCount.fetch_add(1, std::memory_order_relaxed) + 1 >= AUDIO_CASCADE_RECOVERY_LIMIT) {
            dsyslog("vaapivideo/audio: %d recovery cascades without a decoded frame -- requesting codec re-detection",
                    AUDIO_CASCADE_RECOVERY_LIMIT);
            cascadeRecoveryCount.store(0, std::memory_order_relaxed);
            codecRedetectRequested.store(true, std::memory_order_release);
            return;
        }
    }

    if (!parserCtx) {
        // No parser (PCM): a payload is whole samples, so it is one packet.
        EnqueuePayload({data, size}, pts);
        return;
    }

    const uint8_t *currentData = PadParserInput(parserInput, {data, size}).data();
    int remainingSize = static_cast<int>(size);

    while (remainingSize > 0) {
        uint8_t *parsedData = nullptr;
        int parsedSize = 0;

        const int consumed = av_parser_parse2(parserCtx.get(), parserCodecCtx.get(), &parsedData, &parsedSize,
                                              currentData, remainingSize, pts, AV_NOPTS_VALUE, 0);
        if (consumed < 0) {
            break;
        }

        currentData += consumed;
        remainingSize -= consumed;
        pts = AV_NOPTS_VALUE; // only the first chunk of a PES unit carries the PTS

        if (parsedSize > 0 && parsedData) {
            AVPacket pkt{};
            pkt.data = parsedData;
            pkt.size = parsedSize;
            pkt.pts = parserCtx->pts;
            pkt.dts = parserCtx->dts;
            (void)EnqueuePacket(&pkt);
        }
    }
}

[[nodiscard]] auto cAudioProcessor::EnqueuePacket(const AVPacket *rawPacket) -> bool {
    if (!rawPacket || !rawPacket->data || rawPacket->size <= 0 || !initialized.load(std::memory_order_relaxed))
        [[unlikely]] {
        return false;
    }

    auto packet = std::unique_ptr<AVPacket, FreeAVPacket>{av_packet_clone(rawPacket)};
    if (!packet) [[unlikely]] {
        esyslog("vaapivideo/audio: failed to clone packet");
        return false;
    }

    {
        // queueMutex, not `mutex`: the audio thread holds `mutex` across its blocking ALSA write, and on the
        // mediaplayer's single demux cursor a blocked enqueue stalls video reads too, pacing the demux to ~1x.
        const cMutexLock lock(queueMutex.get());

        if (packetQueue.size() >= AUDIO_QUEUE_CAPACITY * queueLimitScale) [[unlikely]] {
            if (lastQueueWarn.Elapsed() > 500) {
                // Depth only: streamParams needs `mutex`, and the open-time log has the codec details.
                esyslog("vaapivideo/audio: packet queue full (%zu) -- dropping packets", packetQueue.size());
                lastQueueWarn.Set();
            }
            return false;
        }

        packetQueue.push(packet.release());
        approxQueueSize.store(packetQueue.size(), std::memory_order_relaxed);
        queuedSinceClear.store(true, std::memory_order_relaxed);
    }

    packetCondition.Broadcast();
    return true;
}

[[nodiscard]] auto cAudioProcessor::IsQueueFull(size_t limit) const -> bool {
    const cMutexLock lock(queueMutex.get());
    return packetQueue.size() >= limit * queueLimitScale;
}

// ============================================================================
// === PLAYBACK CONTROL ===
// ============================================================================

auto cAudioProcessor::Clear() -> void {
    const cMutexLock lock(mutex.get());

    if (alsaHandle) {
        DropAndPreparePcm(alsaHandle);
    }

    alsaErrorCount.store(0, std::memory_order_relaxed);
    ResetPlaybackClock();
    clearGeneration.fetch_add(1, std::memory_order_release);
    {
        // Emptied and flagged in one critical section: EnqueuePacket() takes only queueMutex, and a packet it
        // queued in between would stay queued with queuedSinceClear reset (the decoder's no-clock hold gate).
        const cMutexLock queueLock(queueMutex.get());
        ClearPacketQueueLocked();
        drainRequested = false; // a Clear() cancels an EOS drain (cDevice::Drain() contract); DropOutput() keeps it
        queuedSinceClear.store(false, std::memory_order_relaxed);
        // Ends a pause too: a stop while paused (SetPlayMode() without Play()) must not leave the worker parked.
        outputHeld.store(false, std::memory_order_release);
        packetCondition.Broadcast();
    }
    // The parser recreate below subsumes any pending reset requested by Action().
    parserNeedsReset.store(false, std::memory_order_relaxed);
    // Stream boundary (seek / channel change): pre-boundary failure evidence must not carry over.
    cascadeRecoveryCount.store(0, std::memory_order_relaxed);
    codecRedetectRequested.store(false, std::memory_order_relaxed);

    if (decoder && streamParams.codecId == AV_CODEC_ID_PCM_DVD) {
        // FFmpeg's pcm_dvd has no flush callback: a partial 20/24-bit sample group would survive the flush and
        // misalign every group after it. The generation bumped above drops the old era's packets.
        OpenDecoder();
    } else if (decoder) {
        needsFlush.store(true, std::memory_order_release);
    }

    RecreateParser();
}

auto cAudioProcessor::DropOutput() -> void {
    // Clear() without the clock reset: the ring is discarded and in-flight packets are dropped by the generation
    // bump, but GetClock() stays valid so the decoder stays paced. Audio from another timeline (FF/REW exit) trips
    // the >5 s PTS-jump guard in Action(), which resets the clock.
    const cMutexLock lock(mutex.get());
    if (alsaHandle) {
        DropAndPreparePcm(alsaHandle);
    }
    alsaErrorCount.store(0, std::memory_order_relaxed);
    DiscardPartialBurst(); // the units it holds precede the dropped queue
    // pcmNextPts/playbackPts survive the drop: flag it, or GetPendingWorkSize() reads them as a draining tail.
    outputDropped.store(true, std::memory_order_release);
    clearGeneration.fetch_add(1, std::memory_order_release);
    ClearPacketQueue();
    {
        // A drop ends a pause: the kept ring is gone. VDR enters slow motion from a pause without Play(), and a
        // held worker would defer the EOS drain, so DrainDevice() would never see the slow-motion tail end.
        const cMutexLock queueLock(queueMutex.get());
        outputHeld.store(false, std::memory_order_release);
        packetCondition.Broadcast();
    }
}

auto cAudioProcessor::PauseOutput() -> void {
    // Ring and queue survive the pause: dropped, the first write after Play() would anchor ~1 s ahead and the
    // presenter would cut that much video as stale. A packet already popped finishes first and FinishPacket()
    // applies the pause -- written into a paused ring it would publish NOPTS over the pin, or stall on a full ring
    // into the write-error recovery. Hold and in-flight flag change under queueMutex, so exactly one side applies it.
    bool inFlight = false;
    {
        const cMutexLock queueLock(queueMutex.get());
        if (outputHeld.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        inFlight = packetInFlight.load(std::memory_order_acquire);
    }
    if (!inFlight) {
        ApplyOutputPause();
    }
}

auto cAudioProcessor::RequestDrain() -> void {
    const cMutexLock lock(queueMutex.get());
    if (!initialized.load(std::memory_order_acquire)) {
        return; // no worker to consume it; an armed request would hold the EOS depth up forever
    }
    drainRequested = true;
    packetCondition.Broadcast();
}

auto cAudioProcessor::ResumeOutput() -> void {
    const cMutexLock lock(mutex.get());
    if (alsaHandle && snd_pcm_state(alsaHandle) == SND_PCM_STATE_PAUSED) {
        if (const int err = snd_pcm_pause(alsaHandle, 0); err < 0) [[unlikely]] {
            dsyslog("vaapivideo/audio: snd_pcm_pause(resume) failed: %s -- dropping the ring", snd_strerror(err));
            DropAndPreparePcm(alsaHandle);
            outputDropped.store(true, std::memory_order_release);
        }
    }
    bool eosTail = eosClockHold.load(std::memory_order_acquire);
    {
        // The worker may pop again, and an EOS drain deferred by the pause may run.
        const cMutexLock queueLock(queueMutex.get());
        eosTail = eosTail || drainRequested;
        outputHeld.store(false, std::memory_order_release);
        packetCondition.Broadcast();
    }
    // Lift the pin here: at EOS no write follows to do it. Extrapolation resumes from the pin only over a
    // running DAC; a stopped ring (no hardware pause, failed resume, dropped by a trick) reads NOPTS until
    // audio restarts -- except the EOS tail, whose video must stay paced without further writes.
    if (!clockPaused.load(std::memory_order_relaxed)) {
        return;
    }
    const bool dacRunning = alsaHandle != nullptr && snd_pcm_state(alsaHandle) == SND_PCM_STATE_RUNNING;
    clockSequence.fetch_add(1, std::memory_order_acq_rel);
    if (!dacRunning && !eosTail) {
        playbackPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    }
    lastClockUpdateMs.store(cTimeMs::Now(), std::memory_order_relaxed);
    clockPaused.store(false, std::memory_order_relaxed);
    clockSequence.fetch_add(1, std::memory_order_release);
}

auto cAudioProcessor::SetVolume(int vol) -> void {
    const int clampedVol = std::clamp(vol, 0, 255);
    const int oldVol = volume.exchange(clampedVol, std::memory_order_relaxed);
    if (oldVol != clampedVol) {
        // Audible only once the ring's content (~AUDIO_ALSA_START_MS) has played out: WriteToAlsa() applies it.
        const char *tag = "";
        if (clampedVol == 0) {
            tag = " -- muted";
        } else if (oldVol == 0) {
            tag = " -- unmuted";
        }
        dsyslog("vaapivideo/audio: SetVolume(%d)%s", clampedVol, tag);
    }
}

// ============================================================================
// === CLOCK AND STATUS ===
// ============================================================================

[[nodiscard]] auto cAudioProcessor::GetBufferedMs() const noexcept -> int {
    // GetPendingWorkSize()'s tail estimate as a duration: pcmNextPts is one past the last sample handed to ALSA,
    // GetClock() is where the DAC is. A dropped ring is empty while both values survive, hence the veto.
    if (outputDropped.load(std::memory_order_acquire)) {
        return 0;
    }
    const int64_t endPts = pcmNextPts.load(std::memory_order_acquire);
    const int64_t clock = GetClock();
    if (endPts == AV_NOPTS_VALUE || clock == AV_NOPTS_VALUE || clock >= endPts) [[unlikely]] {
        return 0;
    }
    return static_cast<int>((endPts - clock) / PTS_TICKS_PER_MS);
}

[[nodiscard]] auto cAudioProcessor::GetClock() const noexcept -> int64_t {
    // Extrapolate from the last published snapshot, which ages between writes (they arrive in bursts): audio plays
    // in real time, so the DAC advances exactly ageMs * 90 ticks. When writes stop (channel switch, codec swap) the
    // extrapolation balloons, so after AUDIO_CLOCK_STALE_MS return NOPTS to force video freerun.
    //
    // Seqlock read of (playbackPts, lastClockUpdateMs, clockPaused): the pin belongs to the tuple, or a reader could
    // pair a lifted pin with the pause-time timestamp and extrapolate across the pause. Both barriers are
    // load-bearing: seq1's acquire keeps the data loads below it, and their own acquire keeps seq2 below them --
    // without it the compiler (even on x86) may sink the data loads past seq2 and let a torn snapshot pass
    // (Boehm's seqlock hazard). Per-load acquire, not a std::atomic_thread_fence: TSAN does not instrument
    // standalone fences (-Wtsan warns, then reports false races here), and acquire loads are free on x86.
    uint64_t lastMs = 0;
    int64_t pts = AV_NOPTS_VALUE;
    bool pinned = false;
    while (true) {
        const uint32_t seq1 = clockSequence.load(std::memory_order_acquire);
        if ((seq1 & 1U) != 0U) {
            continue; // writer mid-update
        }
        lastMs = lastClockUpdateMs.load(std::memory_order_acquire);
        pts = playbackPts.load(std::memory_order_acquire);
        pinned = clockPaused.load(std::memory_order_acquire);

        const uint32_t seq2 = clockSequence.load(std::memory_order_relaxed);
        if (seq1 == seq2) {
            break;
        }
    }
    if (lastMs == 0 || pts == AV_NOPTS_VALUE) {
        return AV_NOPTS_VALUE; // post-reset / pre-first-write: an expected freerun, not worth a log
    }
    if (pinned) {
        // Pinned by a pause: neither extrapolate nor age out through it. Re-arm the stale-log edge so a long
        // pause does not mute a real staleness report later.
        clockStaleLogged.store(false, std::memory_order_relaxed);
        return pts;
    }
    const uint64_t nowMs = cTimeMs::Now();
    // Unsigned subtraction: wrap on clock skew / atomic race makes ageMs huge -> stale check fires safely.
    const uint64_t ageMs = nowMs - lastMs;
    // After the EOS drain no write will follow, yet the video tail past the last sample must stay
    // paced: keep extrapolating instead of going stale (the presenter would hold, then freerun).
    if (ageMs > AUDIO_CLOCK_STALE_MS && !eosClockHold.load(std::memory_order_acquire)) {
        // The writer stopped publishing without ResetPlaybackClock(); log the stall once (clockStaleLogged).
        if (!clockStaleLogged.exchange(true, std::memory_order_relaxed)) {
            dsyslog("vaapivideo/audio: clock stale -- age=%lums limit=%lums, GetClock() returns NOPTS",
                    static_cast<unsigned long>(ageMs), static_cast<unsigned long>(AUDIO_CLOCK_STALE_MS));
        }
        return AV_NOPTS_VALUE;
    }
    clockStaleLogged.store(false, std::memory_order_relaxed);
    return pts + (static_cast<int64_t>(ageMs) * PTS_TICKS_PER_MS);
}

[[nodiscard]] auto cAudioProcessor::GetPendingWorkSize() const -> size_t {
    size_t depth = 0;
    {
        const cMutexLock lock(queueMutex.get());
        depth = packetQueue.size() + (drainRequested ? 1U : 0U);
    }
    // Queue reads 0 while Action() still holds a popped packet mid-handoff to ALSA.
    if (packetInFlight.load(std::memory_order_acquire)) {
        ++depth;
    }
    // Unplayed samples while the DAC clock is short of the end of the queued PTS -- except after a drop (mute,
    // trick, pause without hardware pause): ALSA is empty then but both values survive, a phantom tail.
    if (!outputDropped.load(std::memory_order_acquire)) {
        const int64_t endPts = pcmNextPts.load(std::memory_order_acquire);
        if (endPts != AV_NOPTS_VALUE) {
            const int64_t clock = GetClock();
            if (clock != AV_NOPTS_VALUE && clock < endPts) {
                ++depth;
            }
        }
    }
    return depth;
}

[[nodiscard]] auto cAudioProcessor::IsPassthrough() const noexcept -> bool {
    return alsaPassthroughActive.load(std::memory_order_acquire);
}

// ============================================================================
// === STREAM-START TRACE ===
// ============================================================================

auto cAudioProcessor::ArmStartTrace(uint64_t epochMs) noexcept -> void {
    startTrace.Arm(epochMs, TRACE_FIRST_WRITE | TRACE_DAC_RUNNING);
}

auto cAudioProcessor::DisarmStartTrace() noexcept -> void { startTrace.Disarm(); }

// ============================================================================
// === cThread OVERRIDES ===
// ============================================================================

auto cAudioProcessor::Action() -> void {
    while (!stopping.load(std::memory_order_acquire)) {
        std::unique_ptr<AVPacket, FreeAVPacket> packet;
        bool passthrough = false;
        bool drainNow = false;
        uint32_t generationAtDequeue = 0;

        // Wait for ring room unlocked: the ALSA write waits holding `mutex`, so a backlog larger than the ring
        // (zapcache splice) would lock out Clear() and with it the next channel switch. GetBufferedMs() is lock-free.
        for (int waits = 0; waits < AUDIO_ALSA_EAGAIN_WAIT_LIMIT && !stopping.load(std::memory_order_acquire) &&
                            GetBufferedMs() > AUDIO_ALSA_BUFFER_MS - AUDIO_ALSA_WRITE_ROOM_MS;
             ++waits) {
            cCondWait::SleepMs(AUDIO_ALSA_EAGAIN_WAIT_MS);
        }

        {
            // queueMutex, not `mutex`: popping must not hold the producer behind the ALSA write.
            const cMutexLock lock(queueMutex.get());
            // A pause holds packets and an EOS drain alike until ResumeOutput() / DropOutput() / Clear() wakes us.
            while ((outputHeld.load(std::memory_order_acquire) || (packetQueue.empty() && !drainRequested)) &&
                   !stopping.load(std::memory_order_acquire)) {
                packetCondition.TimedWait(*queueMutex, 100);
            }

            if (stopping.load(std::memory_order_acquire)) {
                break;
            }

            if (packetQueue.empty()) {
                drainNow = true; // PerformDrain() consumes the request, so a Freeze()/Clear() racing in cannot lose it
            } else {
                packet.reset(packetQueue.front());
                packetQueue.pop();
            }
            approxQueueSize.store(packetQueue.size(), std::memory_order_relaxed);
            // Latched under queueMutex so GetPendingWorkSize() never sees an empty queue and nothing in flight
            // while this packet is still on its way to ALSA.
            packetInFlight.store(true, std::memory_order_release);
            passthrough = alsaPassthroughActive.load(std::memory_order_relaxed);
            // Not atomic with the bumps, which happen under `mutex`: the paths below re-check it under `mutex`
            // to drop packets of a codec era swapped out mid-flight.
            generationAtDequeue = clearGeneration.load(std::memory_order_relaxed);
        }

        // A runtime passthrough change reopens the output here, on the only consumer thread, before this packet is
        // processed. The queue survives, so the gap is just the ALSA ring; the mode is re-read so the packet takes
        // the new path. An EOS drain keeps its tail, and a pause defers the reopen to the first packet after it.
        if (!drainNow && passthroughRecheckPending.exchange(false, std::memory_order_acquire)) {
            PerformPassthroughRecheck();
            passthrough = alsaPassthroughActive.load(std::memory_order_relaxed);
        }

        // Drop stale-era packets before they touch pcmNextPts or the 5 s jump path: an old-era PTS would anchor the
        // new timeline, and WritePcmToAlsa() would publish a bogus playbackPts on the next valid packet.
        if (clearGeneration.load(std::memory_order_acquire) != generationAtDequeue) {
            FinishPacket();
            continue;
        }

        if (drainNow) {
            PerformDrain(generationAtDequeue, passthrough);
            FinishPacket();
            continue;
        }

        const int64_t pts = packet->pts;
        if (pts != AV_NOPTS_VALUE) {
            // Every pcmNextPts writer holds `mutex`, here across read, decision and store: a store outside it could
            // race ResetPlaybackClock() and leave a stale pre-jump value for the next prevNextPts. It also orders the
            // 5 s jump path's flush + reset before the new anchor. One lock per PTS-carrying packet is negligible. A
            // new lock-free pcmNextPts reader must re-verify this ordering.
            const cMutexLock lock(mutex.get());
            // Re-check under `mutex`: an era bumped while we waited must not let this packet anchor pcmNextPts (the
            // paths below would drop it, but only after the store).
            if (clearGeneration.load(std::memory_order_acquire) != generationAtDequeue) {
                FinishPacket();
                continue;
            }
            const int64_t prevNextPts = pcmNextPts.load(std::memory_order_relaxed);
            if (prevNextPts != AV_NOPTS_VALUE) {
                const int64_t diff = (pts > prevNextPts) ? (pts - prevNextPts) : (prevNextPts - pts);
                if (diff > (int64_t{5} * PTSTICKS)) {
                    // >5 s PTS jump (channel switch, seek, FF/REW exit): flush ALSA so WritePcmToAlsa()
                    // publishes a clean playbackPts on the new timeline.
                    if (alsaHandle) {
                        DropAndPreparePcm(alsaHandle);
                    }
                    ResetPlaybackClock();
                }
            }
            if (!passthrough) { // passthrough: the end of the written bursts; a unit's PTS dates its burst
                pcmNextPts.store(pts, std::memory_order_relaxed);
            }
        }

        if (passthrough) {
            // Serializes WritePassthroughUnit() with CloseSpdifMuxer(), which would free spdifMuxCtx mid-write.
            // cMutex is recursive, so WritePcmToAlsa() nests.
            const cMutexLock lock(mutex.get());
            if (clearGeneration.load(std::memory_order_acquire) != generationAtDequeue) {
                FinishPacket();
                continue;
            }
            WritePassthroughUnit(std::span(packet->data, static_cast<size_t>(packet->size)), pts, generationAtDequeue);
        } else {
            // The packet itself, not its payload: its skip/padding side data trims the encoder delay and tail.
            (void)DecodeToPcm(packet.get(), generationAtDequeue);
            // Not inside DecodeToPcm(): the reopen takes `mutex`, which must not be waited for under decoderMutex.
            if (outputChannelsChangePending.exchange(false, std::memory_order_acquire)) {
                ReconfigurePcmOutput();
            }
        }
        FinishPacket();
    }

    hasExited.store(true, std::memory_order_release);
}

// ============================================================================
// === STREAM CONFIGURATION ===
// ============================================================================

auto cAudioProcessor::AdoptStreamParams(const AudioStreamParams &params) -> void {
    streamParams = params;
    if (params.extradata != nullptr && params.extradataSize > 0) {
        const auto size = static_cast<size_t>(params.extradataSize);
        storedExtradata.assign(params.extradata, params.extradata + size);
        streamParams.extradata = storedExtradata.data();
    } else {
        storedExtradata.clear();
        streamParams.extradata = nullptr;
        streamParams.extradataSize = 0;
    }
}

[[nodiscard]] auto cAudioProcessor::ApplyStreamParams(const AudioStreamParams &params) -> bool {
    if (params.sampleRate <= 0 || params.channels <= 0) [[unlikely]] {
        esyslog("vaapivideo/audio: invalid stream parameters");
        return false;
    }

    const cMutexLock lock(mutex.get());

    // Probe first, so ShouldUsePassthrough() and the fast path below see the current ELD.
    ProbeSinkCaps();

    const bool wantPassthrough = ShouldUsePassthrough(params);
    const bool currentlyPassthrough = alsaPassthroughActive.load(std::memory_order_relaxed);

    // Against the owned copy: the previous caller's buffer may be gone (AudioStreamInfo::extradata is non-owning).
    const auto storedSize = static_cast<int>(storedExtradata.size());
    bool extradataMatches = storedSize == params.extradataSize;
    if (extradataMatches && params.extradataSize > 0) {
        extradataMatches = params.extradata != nullptr && std::memcmp(storedExtradata.data(), params.extradata,
                                                                      static_cast<size_t>(params.extradataSize)) == 0;
    }
    // No parserCtx test: PCM runs without a parser (OpenDecoder()).
    const bool hasActivePipeline = alsaHandle != nullptr && decoder != nullptr;
    // Such a decoder keeps the layout, rate and framing it was opened with, so another format needs a new one even
    // when codec and ALSA geometry stay (5.1 after stereo on a stereo sink, quad after 4.0). The codec lookup last:
    // live TV, which calls in for every codec check, never gets past the compares.
    const bool containerFormatChanged =
        (streamParams.channels != params.channels || streamParams.channelMask != params.channelMask ||
         streamParams.sampleRate != params.sampleRate || streamParams.blockAlign != params.blockAlign ||
         streamParams.bitsPerCodedSample != params.bitsPerCodedSample || streamParams.bitRate != params.bitRate) &&
        NeedsContainerLayout(params.codecId);
    // An ELD read late (AVR woke up) can widen or narrow decoded PCM with the stream unchanged.
    const bool pcmFormatStale = !wantPassthrough && !currentlyPassthrough && alsaHandle != nullptr &&
                                WantsS32Pcm(alsaChannels.load(std::memory_order_relaxed)) !=
                                    (alsaFormat.load(std::memory_order_relaxed) == SND_PCM_FORMAT_S32_LE);

    // Fast path: params and passthrough decision unchanged, pipeline live. The decision compare matters: the setup
    // menu can flip PassthroughMode between identical-codec calls. hasActivePipeline keeps a broken prior open from
    // reporting success.
    if (streamParams.codecId == params.codecId && streamParams.profile == params.profile &&
        streamParams.sampleRate == params.sampleRate && streamParams.channels == params.channels && extradataMatches &&
        !containerFormatChanged && wantPassthrough == currentlyPassthrough && !pcmFormatStale && hasActivePipeline) {
        // OpenDecoder()'s reset is skipped here: clear the recovery evidence, or an unconsumed redetect flag of a
        // prior era fires spuriously.
        cascadeRecoveryCount.store(0, std::memory_order_relaxed);
        codecRedetectRequested.store(false, std::memory_order_relaxed);
        return true;
    }

    // PassthroughMode::On ignores the ELD by design; log the override so a "no audio with On" report shows it.
    if (wantPassthrough && vaapiConfig.passthroughMode.load(std::memory_order_relaxed) == PassthroughMode::On &&
        sinkCaps.hasEld && !IsSupportedBySink(params.codecId)) {
        isyslog("vaapivideo/audio: forcing %s passthrough -- the sink's ELD lacks it, silence if the receiver "
                "cannot decode it",
                avcodec_get_name(params.codecId));
    }

    const AVCodecID oldCodecId = streamParams.codecId;
    const bool decoderConfigChanged = oldCodecId != params.codecId || !extradataMatches || containerFormatChanged;

    {
        const cMutexLock queueLock(queueMutex.get());
        ClearPacketQueueLocked();
        queueLimitScale = params.codecId == AV_CODEC_ID_TRUEHD ? AUDIO_QUEUE_TRUEHD_SCALE : 1;
    }

    AdoptStreamParams(params);

    // Producer's hint only; DecodeToPcm() replaces it with the decoded frame's true layout.
    inputChannels.store(params.channels, std::memory_order_relaxed);

    // Reopen ALSA when the handle is missing or the passthrough decision, rate, channel count or PCM format changed. A
    // missing decoder alone is no reason: the branch below rebuilds it, the common path of the first OpenCodec() after
    // Initialize().
    const unsigned currentAlsaRate = alsaSampleRate.load(std::memory_order_relaxed);
    const unsigned currentAlsaChannels = alsaChannels.load(std::memory_order_relaxed);
    // The geometry tells every carrier apart, DTS core from DTS-HD included. Compare the chosen PCM output count, not
    // the input's: a 5.1 stream downmixed to 2.0 is no channel change against a 2ch handle.
    const PassthroughCarrier carrier = PassthroughCarrierFor(params, sinkCaps.dtshd);
    const unsigned targetRate = wantPassthrough ? carrier.rate : static_cast<unsigned>(params.sampleRate);
    const unsigned targetChannels = wantPassthrough ? carrier.channels : SelectOutputChannels(params.channels);
    // Passthrough adds decoderConfigChanged: the muxer is bound to its codec, so a swap between codecs sharing a
    // carrier (AC-3 -> DTS at 48 kHz 2ch) needs the reopen too, or every burst fails to wrap.
    const bool needsReconfig = !initialized.load(std::memory_order_relaxed) || alsaHandle == nullptr ||
                               currentlyPassthrough != wantPassthrough || targetRate != currentAlsaRate ||
                               targetChannels != currentAlsaChannels || pcmFormatStale ||
                               (wantPassthrough && decoderConfigChanged);

    // Bump clearGeneration before the teardown: Action() may hold a dequeued packet of the old codec era, which must
    // be dropped rather than fed to the fresh decoder. Not every caller ran Clear() first.
    if (needsReconfig || decoderConfigChanged) {
        // Cancel a channel reopen the old era flagged: this reconfig reopens for the new stream, and a later
        // ReconfigurePcmOutput() would run against stale inputChannels.
        outputChannelsChangePending.store(false, std::memory_order_release);
        clearGeneration.fetch_add(1, std::memory_order_release);
    }

    if (needsReconfig) {
        if (oldCodecId != AV_CODEC_ID_NONE && !currentlyPassthrough) {
            CloseDecoder();
        }
        ResetPlaybackClock(); // the reopen below drops the ring the clock was measured on

        if (!OpenAlsaDevice()) {
            esyslog("vaapivideo/audio: failed to reopen the device for the new stream");
            return false;
        }
        OpenDecoder();
        return alsaHandle != nullptr && decoder != nullptr;
    }

    if (decoderConfigChanged || !hasActivePipeline) {
        // Same ALSA geometry, but the codec, extradata or container format changed, or there is no decoder (first
        // OpenCodec() after Initialize(), or a failed OpenDecoder()). Drop the ring so GetClock() does not count the
        // previous codec's samples, then rebuild the decoder side.
        if (alsaHandle) {
            DropAndPreparePcm(alsaHandle);
        }
        ResetPlaybackClock();
        OpenDecoder();
        return alsaHandle != nullptr && decoder != nullptr;
    }
    return true;
}

[[nodiscard]] auto cAudioProcessor::IsCodecWrappable(AVCodecID codecId) -> bool {
    return IsPassthroughCapable(codecId); // the list is STREAM_AUDIO_PASSTHROUGH_TABLE
}

[[nodiscard]] auto cAudioProcessor::IsSupportedBySink(AVCodecID codecId) const -> bool {
    // A DTS-HD sink plays the DTS core too; whether the HD extension rides along is the carrier's call
    // (PassthroughCarrierFor()).
    return sinkCaps.Supports(codecId);
}

[[nodiscard]] auto cAudioProcessor::SelectOutputChannels(int inChannels) const noexcept -> unsigned {
    const auto in = static_cast<unsigned>(inChannels > 0 ? inChannels : 2);
    const unsigned ceiling = pcmChannelCeiling.load(std::memory_order_relaxed);

    // Snap to a standard HDMI layout, capped by `in` (downmix only, never invent surround) and by
    // `ceiling` (the width the device has proven it opens, so the decode-driven reopen converges).
    const auto snap = [in, ceiling](unsigned cap) -> unsigned {
        const unsigned want = std::min({cap, in, ceiling});
        if (want >= 8) {
            return 8; // 7.1
        }
        if (want >= 6) {
            return 6; // 5.1
        }
        return 2; // stereo (covers mono/2.0 and any odd 3/4/5 -> safe downmix)
    };

    switch (vaapiConfig.pcmChannelMode.load(std::memory_order_relaxed)) {
        case PcmChannelMode::Stereo:
            return 2;
        case PcmChannelMode::Multichannel:
            // Explicit operator override: honor the ELD cap when present, otherwise trust the
            // stream's own layout (the user asked for multichannel on a sink that gave no ELD).
            return snap(sinkHasEld.load(std::memory_order_relaxed) ? sinkMaxPcmChannels.load(std::memory_order_relaxed)
                                                                   : 8U);
        case PcmChannelMode::Auto:
            break;
    }
    // Auto: conservative -- never exceed stereo unless the ELD positively advertises more PCM channels.
    return snap(sinkHasEld.load(std::memory_order_relaxed) ? sinkMaxPcmChannels.load(std::memory_order_relaxed) : 2U);
}

[[nodiscard]] auto cAudioProcessor::ShouldUsePassthrough(const AudioStreamParams &params) const -> bool {
    // DTS Express has no core, and the spdif muxer frames DTS only around one: every burst would fail.
    if (params.codecId == AV_CODEC_ID_DTS && params.profile == AV_PROFILE_DTS_EXPRESS) {
        return false;
    }
    // Non-wrappable codecs (AAC, MP2, ...) return false from both IsCodecWrappable() and
    // IsSupportedBySink() and always take the PCM path. See README for mode semantics.
    switch (vaapiConfig.passthroughMode.load(std::memory_order_relaxed)) {
        case PassthroughMode::Off:
            return false;
        case PassthroughMode::On:
            return IsCodecWrappable(params.codecId);
        case PassthroughMode::Auto:
            break;
    }
    return IsSupportedBySink(params.codecId);
}

[[nodiscard]] auto cAudioProcessor::WantsS32Pcm(unsigned channels) const -> bool {
    // Without a valid ELD an HDMI sink is unknown (asleep, mid-modeset), not absent, and its driver then lifts every
    // limit: S16 until the ELD arrives. A device without an ELD control (analog, USB) enforces its own sizes. Per
    // sink, not per stream: S32 costs 8- and 16-bit sources nothing, keeps float decoders and volume scaling precise,
    // and a switch between files reopens nothing.
    if (pcmS32Refused) {
        return false;
    }
    return sinkCaps.hasEld ? channels <= sinkCaps.pcmWideChannels : sinkEldAbsent;
}

// ============================================================================
// === SINK PROBE AND IEC958 CONTROL ===
// ============================================================================

namespace {

/// ELD index sweep bound: multi-port HDMI cards expose one ELD per physical port.
constexpr unsigned AUDIO_ELD_SCAN_LIMIT = 8;
/// The element name every ALSA driver agrees on for the consumer channel-status word.
constexpr const char *AUDIO_IEC958_CTL_NAME = "IEC958 Playback Default";
/// Control-index sweep bound; no consumer card comes near 16 digital converters.
constexpr unsigned AUDIO_IEC958_CTL_SCAN_LIMIT = 16;

/// True if the card has control @p name at @p device / @p index; queried via its info, never opened.
[[nodiscard]] auto HasCtlElem(snd_ctl_t *ctl, snd_ctl_elem_iface_t iface, const char *name, unsigned device,
                              unsigned index) noexcept -> bool {
    snd_ctl_elem_id_t *id = nullptr;
    snd_ctl_elem_id_alloca(&id);
    snd_ctl_elem_id_set_interface(id, iface);
    snd_ctl_elem_id_set_name(id, name);
    snd_ctl_elem_id_set_device(id, device);
    snd_ctl_elem_id_set_index(id, index);

    snd_ctl_elem_info_t *info = nullptr;
    snd_ctl_elem_info_alloca(&info);
    snd_ctl_elem_info_set_id(info, id);
    return snd_ctl_elem_info(ctl, info) == 0;
}

/// True if a PCM's name marks a digital output: the fallback for cards that expose no ELD control.
[[nodiscard]] auto IsDigitalPcmName(const char *name) noexcept -> bool {
    if (name == nullptr) [[unlikely]] {
        return false;
    }
    constexpr std::array<std::string_view, 6> kDigitalMarkers{"HDMI",   "DisplayPort", "Digital",
                                                              "IEC958", "SPDIF",       "S/PDIF"};
    const std::string_view label{name};
    return std::ranges::any_of(kDigitalMarkers, [label](std::string_view marker) -> bool {
        return label.find(marker) != std::string_view::npos;
    });
}

/// Position of `deviceId` among the card's digital playback PCMs. snd_hda_intel indexes its per-converter
/// "IEC958 Playback Default" controls card-wide in the same order the PCM devices are numbered
/// (hda_codec.c find_empty_mixer_ctl_idx), so this ordinal IS our pin's control index. UINT_MAX when the
/// device is not a digital output or the card refuses to enumerate.
[[nodiscard]] auto FindDigitalPcmOrdinal(snd_ctl_t *ctl, int deviceId) noexcept -> unsigned {
    snd_pcm_info_t *info = nullptr;
    snd_pcm_info_alloca(&info);

    unsigned ordinal = 0;
    int device = -1;
    while (snd_ctl_pcm_next_device(ctl, &device) == 0 && device >= 0) {
        snd_pcm_info_set_device(info, static_cast<unsigned>(device));
        snd_pcm_info_set_subdevice(info, 0);
        snd_pcm_info_set_stream(info, SND_PCM_STREAM_PLAYBACK);
        if (snd_ctl_pcm_info(ctl, info) < 0) {
            continue; // device has no playback stream
        }
        // An ELD proves an HDMI/DP pin even on cards whose PCM name does not say so. Sweep the index range
        // ProbeSinkCaps() reads: a card with its ELD at a later index would otherwise drop out of this walk and
        // shift every following pin's ordinal, arming the wrong port's IEC958 control.
        bool hasEld = false;
        for (unsigned index = 0; index < AUDIO_ELD_SCAN_LIMIT && !hasEld; ++index) {
            hasEld = HasCtlElem(ctl, SND_CTL_ELEM_IFACE_PCM, "ELD", static_cast<unsigned>(device), index);
        }
        if (!hasEld && !IsDigitalPcmName(snd_pcm_info_get_name(info))) {
            continue;
        }
        if (device == deviceId) {
            return ordinal;
        }
        ++ordinal;
    }
    return UINT_MAX;
}

/// Log text for what the sink's ELD announces.
[[nodiscard]] auto SinkCapsLabel(const AudioSinkCaps &caps) -> std::string {
    constexpr std::array<std::pair<bool AudioSinkCaps::*, std::string_view>, 7> kFormats{
        {{&AudioSinkCaps::ac3, "AC-3"},
         {&AudioSinkCaps::eac3, "E-AC-3"},
         {&AudioSinkCaps::truehd, "TrueHD"},
         {&AudioSinkCaps::dts, "DTS"},
         {&AudioSinkCaps::dtshd, "DTS-HD"},
         {&AudioSinkCaps::ac4, "AC-4"},
         {&AudioSinkCaps::mpegh, "MPEG-H"}}};
    constexpr std::array<std::pair<uint8_t, std::string_view>, 3> kSampleSizes{
        {{0x01, "16"}, {0x02, "20"}, {0x04, "24"}}};
    const auto append = [](std::string &list, std::string_view item) -> void {
        list += std::format("{}{}", list.empty() ? "" : ",", item);
    };

    std::string passthrough;
    for (const auto &[member, name] : kFormats) {
        if (caps.*member) {
            append(passthrough, name);
        }
    }
    std::string bits;
    for (const auto &[bit, name] : kSampleSizes) {
        if ((caps.pcmSampleSizes & bit) != 0) {
            append(bits, name);
        }
    }
    std::string rates;
    for (const int hz : caps.pcmRates) {
        append(rates, std::to_string(hz));
    }
    if (caps.pcmWideChannels > 0) {
        bits += std::format(" (over 16 up to {}ch)", caps.pcmWideChannels);
    }
    // The plugin does not pass AAC through: named only to explain a receiver that lists it.
    return std::format("passthrough={}{}; pcm={}ch bits={} rates={}Hz speakers={}",
                       passthrough.empty() ? "none" : passthrough, caps.aac ? " (AAC unused)" : "", caps.pcmMaxChannels,
                       bits.empty() ? "16" : bits, rates.empty() ? "48000" : rates,
                       FormatSpeakerAlloc(caps.speakerAlloc));
}

} // namespace

[[nodiscard]] auto cAudioProcessor::AccessIec958NonAudio(std::optional<bool> enable) const -> std::optional<bool> {
    if (alsaCardId < 0 || alsaIec958CtlIndex == UINT_MAX) {
        return std::nullopt; // probe never ran or IEC958 control not exposed (e.g. ALSA 'default' via dmix)
    }

    // A stack buffer, not std::format: ~cAudioProcessor() reaches here (Shutdown() -> CloseDevice()) noexcept, and
    // std::format / std::string can throw bad_alloc.
    std::array<char, 16> ctlName{};
    (void)std::snprintf(ctlName.data(), ctlName.size(), "hw:%d", alsaCardId);
    snd_ctl_t *ctl = nullptr;
    if (const int err = snd_ctl_open(&ctl, ctlName.data(), enable ? 0 : SND_CTL_READONLY); err < 0) {
        dsyslog("vaapivideo/audio: snd_ctl_open(%s) failed: %s", ctlName.data(), snd_strerror(err));
        return std::nullopt;
    }
    const std::unique_ptr<snd_ctl_t, decltype(&snd_ctl_close)> ctlGuard{ctl, snd_ctl_close};

    snd_ctl_elem_id_t *id = nullptr;
    snd_ctl_elem_id_alloca(&id);
    FillIec958CtlId(id);

    snd_ctl_elem_value_t *val = nullptr;
    snd_ctl_elem_value_alloca(&val);
    snd_ctl_elem_value_set_id(val, id);

    if (const int err = snd_ctl_elem_read(ctl, val); err < 0) {
        dsyslog("vaapivideo/audio: failed to read the IEC958 control of 'hw:%d' at index %u: %s", alsaCardId,
                alsaIec958CtlIndex, snd_strerror(err));
        return std::nullopt;
    }
    snd_aes_iec958_t status{};
    snd_ctl_elem_value_get_iec958(val, &status);
    const unsigned char aes0 = status.status[0];
    const bool nonAudio = (aes0 & IEC958_AES0_NONAUDIO) != 0;
    if (!enable) {
        return nonAudio; // read only
    }

    // Always write, never compare-and-skip: the kernel's cached value drifts from the link across AVR power cycles,
    // hotplug and other writers. Log only a real change, though: every device open re-asserts the bit.
    const auto newAes0 = *enable ? static_cast<unsigned char>(aes0 | IEC958_AES0_NONAUDIO)
                                 : static_cast<unsigned char>(aes0 & ~IEC958_AES0_NONAUDIO);
    status.status[0] = newAes0;
    snd_ctl_elem_value_set_iec958(val, &status);
    if (const int err = snd_ctl_elem_write(ctl, val); err < 0) {
        dsyslog("vaapivideo/audio: failed to write aes0=0x%02x to the IEC958 control of 'hw:%d': %s", newAes0,
                alsaCardId, snd_strerror(err));
        return nonAudio;
    }
    if (newAes0 != aes0) {
        dsyslog("vaapivideo/audio: switched the IEC958 status of 'hw:%d' to %s -- aes0=0x%02x previous=0x%02x",
                alsaCardId, *enable ? "non-audio" : "audio", newAes0, aes0);
    }
    return enable;
}

auto cAudioProcessor::FillIec958CtlId(snd_ctl_elem_id_t *id) const noexcept -> void {
    snd_ctl_elem_id_set_interface(id, alsaIec958CtlMixer ? SND_CTL_ELEM_IFACE_MIXER : SND_CTL_ELEM_IFACE_PCM);
    snd_ctl_elem_id_set_name(id, AUDIO_IEC958_CTL_NAME);
    snd_ctl_elem_id_set_device(id, alsaIec958CtlDevice);
    snd_ctl_elem_id_set_index(id, alsaIec958CtlIndex);
}

auto cAudioProcessor::ProbeSinkCaps() -> void {
    if (sinkCapsCached && sinkCapsDevice == alsaDeviceName) {
        return;
    }

    sinkCaps = AudioSinkCaps{};
    // Publish the conservative default mirror up front: a probe that fails early after a device swap would leave
    // the decode thread's SelectOutputChannels() trusting the previous sink's ELD.
    sinkHasEld.store(false, std::memory_order_release);
    sinkMaxPcmChannels.store(sinkCaps.pcmMaxChannels, std::memory_order_release);
    sinkEldAbsent = false; // unknown until the control scan below
    const bool deviceNameChanged = sinkCapsDevice != alsaDeviceName;
    const int previousCardId = alsaCardId;
    sinkCapsDevice = alsaDeviceName;
    sinkCapsCached = true;
    if (deviceNameChanged) {
        // Only a different sink invalidates the resolved IEC958 element. A failed re-probe of the same device (AVR
        // asleep) keeps it: dropping it would stop managing the non-audio bit, including the clear on the next PCM
        // open, and strand the sink in IEC61937 mode.
        alsaCardId = -1;
        alsaIec958CtlDevice = 0;
        alsaIec958CtlIndex = UINT_MAX; // re-resolved by ResolveIec958Control() below
        alsaIec958CtlMatched = false;
        alsaIec958CtlMixer = false;
    }

    // Card/device ids come from the open handle when there is one: a second handle on an exclusive HDMI PCM gets
    // -EBUSY, so every re-probe (the "don't cache the miss" case below) would sleep through the retries with the
    // mutex held and fail, and passthrough could never light up without a VDR restart.
    snd_pcm_t *probeHandle = nullptr;

    if (alsaHandle == nullptr) {
        // Retry on EBUSY: a fast device swap may still hold the PCM. Linear backoff: 100 ms, 200 ms.
        for (int retry = 0; retry < 3; ++retry) {
            const int ret =
                snd_pcm_open(&probeHandle, alsaDeviceName.c_str(), SND_PCM_STREAM_PLAYBACK, SND_PCM_NONBLOCK);

            if (ret == 0) {
                break;
            }

            if (ret == -EBUSY && retry < 2) {
                dsyslog("vaapivideo/audio: device busy -- retry %d/3", retry + 1);
                cCondWait::SleepMs(100 * (retry + 1));
                continue;
            }

            dsyslog("vaapivideo/audio: failed to probe the sink capabilities: %s -- PCM only until the next probe",
                    snd_strerror(ret));
            sinkCapsCached = false; // transient (e.g. device busy mid channel-switch): re-probe next time
            return;
        }
    }

    snd_pcm_t *const infoHandle = (alsaHandle != nullptr) ? alsaHandle : probeHandle;

    snd_pcm_info_t *info = nullptr;
    snd_pcm_info_alloca(&info);

    if (const int err = snd_pcm_info(infoHandle, info); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_info failed: %s", snd_strerror(err));
        if (probeHandle != nullptr) {
            snd_pcm_close(probeHandle);
        }
        sinkCapsCached = false; // not a permanent verdict; allow a later retry to read the ELD
        return;
    }

    const int cardId = snd_pcm_info_get_card(info);
    const int deviceId = static_cast<int>(snd_pcm_info_get_device(info));

    // A hotplug can renumber cards under an unchanged name ("hw:0,3" is an index, not an identity), and a cached
    // control index then belongs to the previous card: drop it.
    if (!deviceNameChanged && previousCardId >= 0 && previousCardId != cardId) {
        alsaIec958CtlDevice = 0;
        alsaIec958CtlIndex = UINT_MAX;
        alsaIec958CtlMatched = false;
        alsaIec958CtlMixer = false;
    }
    alsaCardId = cardId;

    if (probeHandle != nullptr) {
        snd_pcm_close(probeHandle);
    }

    const auto ctlName = std::format("hw:{}", cardId);

    snd_ctl_t *ctlRaw = nullptr;
    if (const int err = snd_ctl_open(&ctlRaw, ctlName.c_str(), SND_CTL_READONLY); err < 0) {
        dsyslog("vaapivideo/audio: snd_ctl_open(hw:%d) failed: %s", cardId, snd_strerror(err));
        sinkCapsCached = false; // we learned nothing: re-probe on the next codec change, as after the failures above
        return;
    }
    const std::unique_ptr<snd_ctl_t, decltype(&snd_ctl_close)> ctl{ctlRaw, snd_ctl_close};

    snd_ctl_elem_id_t *elemId = nullptr;
    snd_ctl_elem_id_alloca(&elemId);
    snd_ctl_elem_id_set_interface(elemId, SND_CTL_ELEM_IFACE_PCM);
    snd_ctl_elem_id_set_name(elemId, "ELD");
    snd_ctl_elem_id_set_device(elemId, static_cast<unsigned>(deviceId));

    snd_ctl_elem_value_t *elemValue = nullptr;
    snd_ctl_elem_value_alloca(&elemValue);

    bool foundValidEld = false;
    bool foundEldControl = false;

    // Multi-port HDMI cards expose one ELD per physical port; scan all indices.
    for (unsigned index = 0; index < AUDIO_ELD_SCAN_LIMIT && !foundValidEld; ++index) {
        snd_ctl_elem_id_set_index(elemId, index);
        snd_ctl_elem_value_set_id(elemValue, elemId);

        if (snd_ctl_elem_read(ctl.get(), elemValue) < 0) {
            continue;
        }
        foundEldControl = true;

        snd_ctl_elem_info_t *elemInfo = nullptr;
        snd_ctl_elem_info_alloca(&elemInfo);
        snd_ctl_elem_info_set_id(elemInfo, elemId);

        if (snd_ctl_elem_info(ctl.get(), elemInfo) < 0) {
            continue;
        }

        const unsigned eldSize = snd_ctl_elem_info_get_count(elemInfo);
        constexpr unsigned kEldFixedHeader = 20; ///< ELD fixed header (bytes 0-19); see kernel sound/hda/hda_eld.c
        if (eldSize < kEldFixedHeader) {
            continue; // empty while the sink is off or its link still trains
        }

        std::vector<uint8_t> eldBuffer(eldSize);
        for (unsigned i = 0; i < eldSize; ++i) {
            eldBuffer.at(i) = static_cast<uint8_t>(snd_ctl_elem_value_get_byte(elemValue, i));
        }

        // ELD decoding lives in caps.cpp (pure, testable). data()+size() rather than eldBuffer itself: the same in
        // C++20, but IntelliSense misparses span's range constructor.
        const std::span<const uint8_t> eldSpan{eldBuffer.data(), eldBuffer.size()};
        if (auto parsed = ParseEldSinkCaps(eldSpan); parsed) {
            sinkCaps = *parsed;
            foundValidEld = true;
        } else {
            dsyslog("vaapivideo/audio: ELD at index %u is empty or truncated (%u bytes) -- trying the next index",
                    index, eldSize);
        }
    }

    sinkCaps.hasEld = foundValidEld;
    sinkEldAbsent = !foundEldControl;
    if (!foundValidEld) {
        // Don't cache the miss: an all-zero/absent ELD often means the receiver is off or asleep, and becomes valid
        // after a wake/hotplug. Re-probing on the next call lets multichannel light up without a VDR restart.
        sinkCapsCached = false;
    }

    // Lock-free mirror for SelectOutputChannels() on the decode thread: sinkCaps holds a std::vector and needs `mutex`.
    sinkHasEld.store(sinkCaps.hasEld, std::memory_order_release);
    sinkMaxPcmChannels.store(sinkCaps.pcmMaxChannels, std::memory_order_release);

    ResolveIec958Control(ctl.get(), deviceId);

    // Once per verdict: without an ELD every open probes again, each seek of a scrub included.
    std::string report;
    if (sinkCaps.hasEld) {
        report = std::format("sink capabilities on '{}' -- {}", alsaDeviceName, SinkCapsLabel(sinkCaps));
    } else if (sinkEldAbsent) {
        report = std::format("no sink capabilities on '{}' -- the device has no ELD, passthrough 'auto' uses PCM",
                             alsaDeviceName);
    } else { // asleep, or its link still trains
        report = std::format("no sink capabilities on '{}' yet -- no valid ELD, passthrough 'auto' stays PCM until a "
                             "later probe finds one",
                             alsaDeviceName);
    }
    if (report == lastSinkReport) {
        return;
    }
    if (sinkCaps.hasEld || sinkEldAbsent) {
        isyslog("vaapivideo/audio: %s", report.c_str());
    } else {
        dsyslog("vaapivideo/audio: %s", report.c_str());
    }
    lastSinkReport = std::move(report);
}

auto cAudioProcessor::ResolveIec958Control(snd_ctl_t *ctl, int deviceId) -> void {
    // Resolve into locals and publish only on success: this runs again on every re-probe of the same
    // sink, and a transient miss must not disarm a control that was already resolved and is in use.
    bool mixer = false;
    unsigned device = 0;
    unsigned index = UINT_MAX;

    // 1. Drivers that key the channel status by PCM device (USB, and single-digital-out cards).
    for (unsigned idx = 0; idx < AUDIO_IEC958_CTL_SCAN_LIMIT && index == UINT_MAX; ++idx) {
        if (HasCtlElem(ctl, SND_CTL_ELEM_IFACE_PCM, AUDIO_IEC958_CTL_NAME, static_cast<unsigned>(deviceId), idx)) {
            device = static_cast<unsigned>(deviceId);
            index = idx;
        }
    }

    // 2. snd_hda_intel (HDA HDMI/DP codecs): iface=MIXER, no device field, indexed in PCM-device order
    //    (FindDigitalPcmOrdinal). Its HDMI controls are never on iface=PCM, and index 0 can be another port's pin.
    if (index == UINT_MAX) {
        if (const unsigned ordinal = FindDigitalPcmOrdinal(ctl, deviceId);
            ordinal != UINT_MAX && HasCtlElem(ctl, SND_CTL_ELEM_IFACE_MIXER, AUDIO_IEC958_CTL_NAME, 0, ordinal)) {
            index = ordinal;
            mixer = true;
        }
    }

    // 3. Exactly one such control on the whole card: nothing to disambiguate, whatever the scheme -- but it may
    //    serve another output, so it does not arm HBR (ConfigurePassthrough()).
    const bool matched = index != UINT_MAX;
    unsigned candidates = 0;
    if (index == UINT_MAX) {
        bool onlyMixer = false;
        unsigned onlyIndex = 0;
        for (const bool wantMixer : {false, true}) {
            const auto iface = wantMixer ? SND_CTL_ELEM_IFACE_MIXER : SND_CTL_ELEM_IFACE_PCM;
            for (unsigned idx = 0; idx < AUDIO_IEC958_CTL_SCAN_LIMIT; ++idx) {
                if (HasCtlElem(ctl, iface, AUDIO_IEC958_CTL_NAME, 0, idx)) {
                    onlyMixer = wantMixer;
                    onlyIndex = idx;
                    ++candidates;
                }
            }
        }
        if (candidates == 1) {
            index = onlyIndex;
            mixer = onlyMixer;
        }
    }

    if (index == UINT_MAX) [[unlikely]] {
        if (alsaIec958CtlIndex != UINT_MAX) {
            return; // keep the element resolved earlier for this sink; it is still the right one
        }
        // No control (dmix 'default'), or several, none tied to our device: a guess would arm the wrong port.
        dsyslog(
            "vaapivideo/audio: no IEC958 control for 'hw:%d,%d' -- candidates=%u, the non-audio bit stays unmanaged",
            alsaCardId, deviceId, candidates);
        return;
    }

    const bool unchanged = index == alsaIec958CtlIndex && device == alsaIec958CtlDevice &&
                           mixer == alsaIec958CtlMixer && matched == alsaIec958CtlMatched;
    alsaIec958CtlDevice = device;
    alsaIec958CtlIndex = index;
    alsaIec958CtlMatched = matched;
    alsaIec958CtlMixer = mixer;
    if (!unchanged) { // re-probes of an ELD-less sink run this repeatedly; log the element once
        dsyslog("vaapivideo/audio: found the IEC958 control on 'hw:%d' -- iface=%s device=%u index=%u%s", alsaCardId,
                mixer ? "MIXER" : "PCM", device, index, matched ? "" : ", the card's only one");
    }
}

// ============================================================================
// === OUTPUT DEVICE ===
// ============================================================================

auto cAudioProcessor::CloseAlsaHandle(snd_pcm_t *&handle) const -> void {
    if (!handle) {
        return;
    }
    (void)snd_pcm_drop(handle);
    (void)snd_pcm_hw_free(handle);
    SetIec958NonAudio(false);
    snd_pcm_close(handle);
    handle = nullptr;
}

auto cAudioProcessor::CloseDevice() -> void {
    // Runs after the worker exited (Shutdown()) or beside it (Initialize() device swap), which then finds no decoder
    // until the next OpenCodec().
    const cMutexLock lock(mutex.get());

    {
        // First: a worker parked in WritePcmToAlsa() would otherwise decode on with the freed decoder.
        const cMutexLock queueLock(queueMutex.get());
        clearGeneration.fetch_add(1, std::memory_order_release);
        ClearPacketQueueLocked();
    }
    CloseSpdifMuxer();
    CloseDecoder();
    CloseAlsaHandle(alsaHandle);

    alsaErrorCount.store(0, std::memory_order_relaxed);
    ResetPlaybackClock();
    parserNeedsReset.store(false, std::memory_order_relaxed); // CloseDecoder() above already destroyed the parser
    cascadeRecoveryCount.store(0, std::memory_order_relaxed); // device boundary: wrong-codec evidence is void
    codecRedetectRequested.store(false, std::memory_order_relaxed);
    alsaPassthroughActive.store(false, std::memory_order_release);
    alsaFormat.store(SND_PCM_FORMAT_UNKNOWN, std::memory_order_relaxed);
    alsaFrameBytes.store(0, std::memory_order_release);
    alsaChannels.store(0, std::memory_order_relaxed);
    alsaSampleRate.store(0, std::memory_order_relaxed);
    outputChannelsChangePending.store(false, std::memory_order_relaxed);
    pcmChannelCeiling.store(8, std::memory_order_relaxed); // fresh device: let it advertise its full width again
    pcmS32Refused = false;
    initialized.store(false, std::memory_order_release);
}

[[nodiscard]] auto cAudioProcessor::ConfigureAlsaParams(snd_pcm_t *handle, snd_pcm_format_t format, unsigned channels,
                                                        unsigned rate, bool allowResample) -> bool {
    if (!handle) {
        return false;
    }

    snd_pcm_hw_params_t *hwParams = nullptr;
    snd_pcm_hw_params_alloca(&hwParams);

    if (const int err = snd_pcm_nonblock(handle, 1); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_nonblock failed: %s", snd_strerror(err));
        return false;
    }

    if (const int err = snd_pcm_hw_params_any(handle, hwParams); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_hw_params_any failed: %s", snd_strerror(err));
        return false;
    }

    if (const int err = snd_pcm_hw_params_set_access(handle, hwParams, SND_PCM_ACCESS_RW_INTERLEAVED); err < 0) {
        dsyslog("vaapivideo/audio: interleaved access not supported: %s", snd_strerror(err));
        return false;
    }

    if (const int err = snd_pcm_hw_params_set_format(handle, hwParams, format); err < 0) {
        dsyslog("vaapivideo/audio: format %s not supported: %s", snd_pcm_format_name(format), snd_strerror(err));
        return false;
    }

    if (const int err = snd_pcm_hw_params_set_channels(handle, hwParams, channels); err < 0) {
        dsyslog("vaapivideo/audio: %uch not supported: %s", channels, snd_strerror(err));
        return false;
    }

    if (const int err = snd_pcm_hw_params_set_rate_resample(handle, hwParams, allowResample ? 1 : 0); err < 0) {
        dsyslog("vaapivideo/audio: rate-resample mode not supported: %s", snd_strerror(err));
        return false;
    }

    // set_rate_near takes the closest rate the device offers; strict set_rate either gets the exact rate or fails,
    // so it needs no post-check.
    unsigned actualRate = rate;
    if (const int err = allowResample ? snd_pcm_hw_params_set_rate_near(handle, hwParams, &actualRate, nullptr)
                                      : snd_pcm_hw_params_set_rate(handle, hwParams, actualRate, 0);
        err < 0) {
        dsyslog("vaapivideo/audio: %uHz sample rate not supported: %s", rate, snd_strerror(err));
        return false;
    }

    // A 25 ms period keeps interrupt overhead low; it is also the avail_min wake-up of a full-ring wait.
    auto bufferSize = static_cast<snd_pcm_uframes_t>(static_cast<uint64_t>(actualRate) * AUDIO_ALSA_BUFFER_MS / 1000);
    auto periodSize = static_cast<snd_pcm_uframes_t>(actualRate / 40); // 25 ms per interrupt

    if (const int err = snd_pcm_hw_params_set_buffer_size_near(handle, hwParams, &bufferSize); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_hw_params_set_buffer_size_near failed: %s", snd_strerror(err));
        return false;
    }
    if (const int err = snd_pcm_hw_params_set_period_size_near(handle, hwParams, &periodSize, nullptr); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_hw_params_set_period_size_near failed: %s", snd_strerror(err));
        return false;
    }
    {
        const cMutexLock modesetLock(&HdmiModesetMutex()); // snd_pcm_hw_params() prepares as well
        if (const int err = snd_pcm_hw_params(handle, hwParams); err < 0) {
            dsyslog("vaapivideo/audio: snd_pcm_hw_params failed: %s", snd_strerror(err));
            return false;
        }
        alsaBufferFrames.store(bufferSize, std::memory_order_relaxed);
        alsaCanPause = snd_pcm_hw_params_can_pause(hwParams) != 0;
        if (const int err = snd_pcm_prepare(handle); err < 0) {
            dsyslog("vaapivideo/audio: snd_pcm_prepare failed: %s", snd_strerror(err));
            return false;
        }
    }

    snd_pcm_sw_params_t *swParams = nullptr;
    snd_pcm_sw_params_alloca(&swParams);

    if (const int err = snd_pcm_sw_params_current(handle, swParams); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_sw_params_current failed: %s", snd_strerror(err));
        return false;
    }

    // Start threshold = AUDIO_ALSA_START_MS, the cushion the stream keeps. Capped at 3/4 of the granted ring, so a
    // device that rounded the ring down keeps a quarter as write headroom and can reach the threshold at all.
    const auto requestedStart =
        static_cast<snd_pcm_uframes_t>(static_cast<uint64_t>(actualRate) * AUDIO_ALSA_START_MS / 1000);
    const snd_pcm_uframes_t startThreshold = std::min(requestedStart, bufferSize / 4 * 3);
    if (const int err = snd_pcm_sw_params_set_start_threshold(handle, swParams, startThreshold); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_sw_params_set_start_threshold failed: %s", snd_strerror(err));
        return false;
    }
    if (const int err = snd_pcm_sw_params_set_avail_min(handle, swParams, periodSize); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_sw_params_set_avail_min failed: %s", snd_strerror(err));
        return false;
    }
    if (const int err = snd_pcm_sw_params(handle, swParams); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_sw_params failed: %s", snd_strerror(err));
        return false;
    }

    // What the device granted, not what was asked for: the set_*_near() calls above may round or cap it.
    const auto toMs = [actualRate](snd_pcm_uframes_t frames) -> unsigned {
        return actualRate > 0 ? static_cast<unsigned>(((frames * 1000) + (actualRate / 2)) / actualRate) : 0U;
    };
    // Geometry only: OpenAlsaDevice() logs rate, channels and format.
    if (std::string report = std::format("size={}ms asked={}ms period={}ms start={}ms", toMs(bufferSize),
                                         AUDIO_ALSA_BUFFER_MS, toMs(periodSize), toMs(startThreshold));
        report != lastBufferReport) {
        dsyslog("vaapivideo/audio: ALSA buffer -- %s", report.c_str());
        lastBufferReport = std::move(report);
    }

    unsigned configuredChannels = 0;
    unsigned configuredRate = 0;
    if (const int err = snd_pcm_hw_params_get_channels(hwParams, &configuredChannels); err < 0) [[unlikely]] {
        dsyslog("vaapivideo/audio: snd_pcm_hw_params_get_channels failed: %s", snd_strerror(err));
        return false;
    }
    if (const int err = snd_pcm_hw_params_get_rate(hwParams, &configuredRate, nullptr); err < 0) [[unlikely]] {
        dsyslog("vaapivideo/audio: snd_pcm_hw_params_get_rate failed: %s", snd_strerror(err));
        return false;
    }
    alsaChannels.store(configuredChannels, std::memory_order_release);
    alsaFormat.store(format, std::memory_order_release);
    alsaSampleRate.store(configuredRate, std::memory_order_release);

    const auto frameBytes = snd_pcm_frames_to_bytes(handle, 1);
    if (frameBytes <= 0) {
        dsyslog("vaapivideo/audio: snd_pcm_frames_to_bytes returned no frame size");
        return false;
    }

    alsaFrameBytes.store(static_cast<size_t>(frameBytes), std::memory_order_release);

    // Multichannel PCM only: learn the device's channel order so EmitConvertedPcm() can permute swr's output to
    // match. The unconditional reset covers stereo and passthrough (IEC61937 words stay in wire order);
    // allowResample marks the decoded-PCM path.
    channelReorder.store(0, std::memory_order_release);
    if (allowResample && configuredChannels > 2) {
        ProbeDeviceChannelOrder(handle, configuredChannels);
    }

    return true;
}

[[nodiscard]] auto cAudioProcessor::ConfigurePassthrough(snd_pcm_t *handle, const PassthroughCarrier &carrier) -> bool {
    // The kernel enables HBR only for a non-audio stream: a missing control, one belonging to another output, a
    // failed write or an ALSA hook rewriting the bit (the `hdmi:` alias) would send the bursts as 8ch LPCM --
    // full-scale noise. A stereo carrier is safe either way, sinks find the IEC61937 preamble in it.
    const bool hbr = carrier.channels > 2;
    if (hbr && !alsaIec958CtlMatched) {
        isyslog("vaapivideo/audio: %s passthrough on %uch needs the IEC958 control of '%s' -- none matched",
                avcodec_get_name(streamParams.codecId), carrier.channels, alsaDeviceName.c_str());
        return false;
    }
    SetIec958NonAudio(true);
    // IEC61937 frames the bursts in 16-bit words.
    if (!ConfigureAlsaParams(handle, SND_PCM_FORMAT_S16_LE, carrier.channels, carrier.rate, false)) {
        dsyslog("vaapivideo/audio: passthrough carrier %uHz %uch refused", carrier.rate, carrier.channels);
        return false;
    }
    if (hbr && !AccessIec958NonAudio(std::nullopt).value_or(false)) { // read back after prepare, which latches it
        isyslog("vaapivideo/audio: %s passthrough on %uch needs the IEC958 non-audio bit -- not settable on '%s'",
                avcodec_get_name(streamParams.codecId), carrier.channels, alsaDeviceName.c_str());
        return false;
    }
    if (!OpenSpdifMuxer(streamParams.codecId, streamParams.sampleRate, carrier.dtshdRate)) {
        dsyslog("vaapivideo/audio: spdif muxer unavailable -- no passthrough");
        return false;
    }
    return true;
}

[[nodiscard]] auto cAudioProcessor::OpenAlsaDevice(bool allowPassthrough) -> bool {
    if (alsaDeviceName.empty()) {
        esyslog("vaapivideo/audio: empty ALSA device name");
        return false;
    }

    CloseAlsaHandle(alsaHandle);

    alsaErrorCount.store(0, std::memory_order_relaxed);
    // Cleared up front, so no early return leaves a stale true for WriteToAlsa() to treat the next data as IEC61937.
    alsaPassthroughActive.store(false, std::memory_order_release);

    CloseSpdifMuxer();

    // A failed open leaves the non-audio bit alone (only a handle we held is cleared on close): -EBUSY means another
    // process owns the device, and clearing the card-wide control would break its passthrough.
    const bool wantPassthrough = allowPassthrough && ShouldUsePassthrough(streamParams);
    snd_pcm_t *handle = nullptr;
    // Attempt passthrough first; fall back to decoded PCM on any failure (hw config, non-audio bit or spdif
    // muxer). Each attempt takes a fresh handle: a failed or refused configuration leaves the old one unusable.
    if (wantPassthrough) {
        PassthroughCarrier carrier = PassthroughCarrierFor(streamParams, sinkCaps.dtshd);
        bool opened = ReopenAlsaHandle(handle, AUDIO_ALSA_OPEN_EXACT) && ConfigurePassthrough(handle, carrier);
        if (!opened && carrier.dtshdRate != 0) {
            // Every DTS-HD decoder plays the core, and its stereo carrier opens where the HD one may not.
            isyslog("vaapivideo/audio: DTS-HD carrier %uHz %uch refused on '%s' -- passing the DTS core", carrier.rate,
                    carrier.channels, alsaDeviceName.c_str());
            carrier = PassthroughCarrierFor(streamParams, false);
            opened = ReopenAlsaHandle(handle, AUDIO_ALSA_OPEN_EXACT) && ConfigurePassthrough(handle, carrier);
        }
        if (opened) {
            alsaHandle = handle;
            alsaPassthroughActive.store(true, std::memory_order_release);
            isyslog("vaapivideo/audio: opened '%s' -- passthrough carrier %uHz %uch%s", alsaDeviceName.c_str(),
                    alsaSampleRate.load(std::memory_order_relaxed), alsaChannels.load(std::memory_order_relaxed),
                    carrier.dtshdRate != 0 ? " as DTS-HD" : "");
            return true;
        }
    }

    const unsigned streamRate = streamParams.sampleRate > 0 ? static_cast<unsigned>(streamParams.sampleRate) : 48000;
    // From the last known input count: the producer's hint, later the decoded frame's true layout.
    const unsigned pcmChannels = SelectOutputChannels(inputChannels.load(std::memory_order_relaxed));
    for (const unsigned channels : {pcmChannels, 2U}) {
        const bool wantS32 = WantsS32Pcm(channels);
        for (const snd_pcm_format_t format : {SND_PCM_FORMAT_S32_LE, SND_PCM_FORMAT_S16_LE}) {
            if (format == SND_PCM_FORMAT_S32_LE && !wantS32) {
                continue;
            }
            // S32 without format conversion: a plug PCM would take it for any device and cut it to 16 bits there.
            if (!ReopenAlsaHandle(handle, format == SND_PCM_FORMAT_S32_LE ? SND_PCM_NO_AUTO_FORMAT : 0)) {
                return false;
            }
            SetIec958NonAudio(false);
            if (!ConfigureAlsaParams(handle, format, channels, streamRate, true)) {
                continue;
            }
            alsaHandle = handle;
            if (channels < pcmChannels) {
                // Pin the ceiling the device accepts, or the next decoded frame asks for more again: a reopen loop.
                pcmChannelCeiling.store(channels, std::memory_order_release);
            }
            // S16 opened where S32 did not: pinned for the same reason.
            pcmS32Refused = pcmS32Refused || (wantS32 && format == SND_PCM_FORMAT_S16_LE);
            isyslog("vaapivideo/audio: opened '%s' -- %s %uHz %uch %s", alsaDeviceName.c_str(),
                    wantPassthrough ? "PCM fallback" : "PCM", alsaSampleRate.load(std::memory_order_relaxed), channels,
                    snd_pcm_format_name(format));
            return true;
        }
        if (channels <= 2) {
            break;
        }
    }

    esyslog("vaapivideo/audio: all configuration attempts failed on '%s'", alsaDeviceName.c_str());
    CloseAlsaHandle(handle);
    return false;
}

auto cAudioProcessor::PerformPassthroughRecheck() -> void {
    const cMutexLock lock(mutex.get());
    if (alsaHandle == nullptr || streamParams.codecId == AV_CODEC_ID_NONE) {
        return; // nothing open: the next open reads the mode anyway
    }
    ProbeSinkCaps(); // as on an open: retries an ELD read that failed then (AVR asleep), a no-op once cached
    const bool wantPassthrough = ShouldUsePassthrough(streamParams);
    if (wantPassthrough == alsaPassthroughActive.load(std::memory_order_relaxed)) {
        return; // decision unchanged: AAC/MP2 decode either way, Auto on a sink without support stays PCM
    }

    isyslog("vaapivideo/audio: passthrough mode %s -- reopening %s as %s",
            PassthroughModeName(vaapiConfig.passthroughMode.load(std::memory_order_relaxed)),
            avcodec_get_name(streamParams.codecId), wantPassthrough ? "passthrough" : "PCM");

    // Same reopen as ReconfigurePcmOutput(): no clearGeneration bump, the queued packets belong to this stream.
    // The decoder stays open in both modes (ApplyStreamParams() opens it for passthrough too), so the PCM side
    // needs no rebuild; OpenAlsaDevice() sets the IEC958 non-audio bit and the muxer for the new mode.
    ResetResampler();
    ResetPlaybackClock();
    if (!wantPassthrough) {
        needsFlush.store(true, std::memory_order_release); // the decoder's history predates passthrough
    }
    if (!OpenAlsaDevice()) {
        esyslog("vaapivideo/audio: failed to reopen the device after the passthrough change");
    }
}

namespace {

/// Map an ALSA chmap position to the FFmpeg channel id. Covers the 2.0 / 5.1 / 7.1 layouts; any other position
/// yields AV_CHAN_NONE, so the caller declines to reorder rather than guess.
[[nodiscard]] auto AlsaToAvChannel(unsigned pos) noexcept -> AVChannel {
    switch (pos) {
        case SND_CHMAP_FL:
            return AV_CHAN_FRONT_LEFT;
        case SND_CHMAP_FR:
            return AV_CHAN_FRONT_RIGHT;
        case SND_CHMAP_FC:
            return AV_CHAN_FRONT_CENTER;
        case SND_CHMAP_LFE:
            return AV_CHAN_LOW_FREQUENCY;
        case SND_CHMAP_RL:
            return AV_CHAN_BACK_LEFT;
        case SND_CHMAP_RR:
            return AV_CHAN_BACK_RIGHT;
        case SND_CHMAP_SL:
            return AV_CHAN_SIDE_LEFT;
        case SND_CHMAP_SR:
            return AV_CHAN_SIDE_RIGHT;
        case SND_CHMAP_RC:
            return AV_CHAN_BACK_CENTER;
        case SND_CHMAP_FLC:
            return AV_CHAN_FRONT_LEFT_OF_CENTER;
        case SND_CHMAP_FRC:
            return AV_CHAN_FRONT_RIGHT_OF_CENTER;
        default:
            return AV_CHAN_NONE;
    }
}

} // namespace

auto cAudioProcessor::ProbeDeviceChannelOrder(snd_pcm_t *handle, unsigned channels) -> void {
    channelReorder.store(0, std::memory_order_release); // identity until a real device order is proven
    if (handle == nullptr || channels < 2 || channels > 8) {
        return;
    }

    // hw/plughw answer the query (though they reject snd_pcm_set_chmap with ENXIO); software mixers such as
    // `default` may return NULL, an unknown order that keeps swr's FFmpeg-default order.
    snd_pcm_chmap_t *rawMap = snd_pcm_get_chmap(handle);
    if (rawMap == nullptr) {
        dsyslog("vaapivideo/audio: snd_pcm_get_chmap unavailable -- using swr's channel order");
        return;
    }
    // Copy out and free right away, so no early return below owes a free. Bounded by the map's own width: pos[] is a
    // flexible array of exactly mapChannels entries.
    const unsigned mapChannels = rawMap->channels;
    std::array<unsigned, 8> pos{};
    for (unsigned i = 0; i < mapChannels && i < pos.size(); ++i) {
        pos.at(i) = rawMap->pos[i];
    }
    std::free(rawMap); // NOLINT(cppcoreguidelines-no-malloc): ALSA-malloc'd, free() is its documented release
    if (mapChannels != channels) {
        return;
    }

    // Per device slot, the nibble-packed index of the swr-output (FFmpeg-default order) channel that feeds it.
    // EmitConvertedPcm() permutes the samples accordingly: snd_pcm_set_chmap's effect, also on plug/`default`.
    AVChannelLayout swrOrder{};
    av_channel_layout_default(&swrOrder, static_cast<int>(channels));
    uint64_t packed = channels & 0xFU;
    bool identity = true;
    for (unsigned slot = 0; slot < channels; ++slot) {
        const AVChannel ch = AlsaToAvChannel(pos.at(slot));
        const int src = (ch != AV_CHAN_NONE) ? av_channel_layout_index_from_channel(&swrOrder, ch) : -1;
        if (src < 0) {
            av_channel_layout_uninit(&swrOrder);
            return; // a slot we can't place: don't risk a wrong permutation, keep swr default order
        }
        packed |= static_cast<uint64_t>(src & 0xF) << (4U * (slot + 1U));
        identity = identity && std::cmp_equal(src, slot);
    }
    av_channel_layout_uninit(&swrOrder);

    if (identity) {
        return; // device already matches swr order (typical for raw hw:) -> no permutation needed
    }
    channelReorder.store(packed, std::memory_order_release);
    dsyslog("vaapivideo/audio: %uch device channel order differs from swr's -- remapping", channels);
}

auto cAudioProcessor::ReconfigurePcmOutput() -> void {
    const cMutexLock lock(mutex.get());

    // A passthrough carrier is fixed by the stream and the sink; only the decoded-PCM path follows a layout.
    if (alsaPassthroughActive.load(std::memory_order_relaxed) || alsaHandle == nullptr) {
        return;
    }

    const unsigned want = SelectOutputChannels(inputChannels.load(std::memory_order_relaxed));
    if (want == alsaChannels.load(std::memory_order_relaxed)) {
        return; // already matches (mode flipped back, or a racing producer reopen got there first)
    }

    isyslog("vaapivideo/audio: switching PCM output to %uch -- decoded input is %dch", want,
            inputChannels.load(std::memory_order_relaxed));

    // No clearGeneration bump: the triggering frame was already dropped, and the queued packets belong to this
    // stream.
    ResetResampler(); // the next frame rebuilds it for `want`
    ResetPlaybackClock();
    // PCM only: a passthrough open here would repeat the one that already failed for this stream.
    if (!OpenAlsaDevice(false)) {
        esyslog("vaapivideo/audio: failed to reopen the device at %uch", want);
    }
}

[[nodiscard]] auto cAudioProcessor::ReopenAlsaHandle(snd_pcm_t *&handle, int mode) const -> bool {
    CloseAlsaHandle(handle);
    if (const int err = snd_pcm_open(&handle, alsaDeviceName.c_str(), SND_PCM_STREAM_PLAYBACK, SND_PCM_NONBLOCK | mode);
        err < 0) {
        esyslog("vaapivideo/audio: snd_pcm_open('%s') failed: %s", alsaDeviceName.c_str(), snd_strerror(err));
        handle = nullptr;
        return false;
    }
    return true;
}

// ============================================================================
// === PACKET QUEUE OPERATIONS ===
// ============================================================================

auto cAudioProcessor::ClearPacketQueue() -> void {
    const cMutexLock lock(queueMutex.get()); // callers hold `mutex`: lock order mutex -> queueMutex
    ClearPacketQueueLocked();
}

auto cAudioProcessor::ClearPacketQueueLocked() -> void {
    while (!packetQueue.empty()) {
        const std::unique_ptr<AVPacket, FreeAVPacket> dropped{packetQueue.front()};
        packetQueue.pop();
    }
    approxQueueSize.store(0, std::memory_order_relaxed);
}

auto cAudioProcessor::EnqueuePayload(std::span<const uint8_t> payload, int64_t pts) -> void {
    const std::unique_ptr<AVPacket, FreeAVPacket> packet{av_packet_alloc()};
    if (!packet || av_new_packet(packet.get(), static_cast<int>(payload.size())) < 0) [[unlikely]] {
        esyslog("vaapivideo/audio: failed to allocate a %zu-byte packet", payload.size());
        return;
    }
    std::ranges::copy(payload, packet->data);
    packet->pts = pts;
    (void)EnqueuePacket(packet.get()); // a refcounted packet: the queued clone shares the buffer
}

auto cAudioProcessor::FinishPacket() -> void {
    bool held = false;
    {
        const cMutexLock queueLock(queueMutex.get());
        packetInFlight.store(false, std::memory_order_release);
        held = outputHeld.load(std::memory_order_acquire);
    }
    if (held) [[unlikely]] {
        ApplyOutputPause(); // PauseOutput() arrived while this packet was in flight
    }
}

// ============================================================================
// === PCM DECODE ===
// ============================================================================

auto cAudioProcessor::CloseDecoder() -> void {
    const cMutexLock decoderLock(&decoderMutex);
    decoder.reset();
    parserCtx.reset();
    parserCodecCtx.reset();
    ResetResampler();
}

[[nodiscard]] auto cAudioProcessor::DecodeToPcm(std::span<const uint8_t> data, int64_t pts, uint32_t expectedGeneration)
    -> bool {
    // An empty span is the EOS flush: a NULL packet, then the resampler tail, then the codec is re-armed.
    if (data.empty()) {
        return DecodeToPcm(nullptr, expectedGeneration);
    }
    const std::unique_ptr<AVPacket, FreeAVPacket> packet{av_packet_alloc()};
    if (!packet || av_new_packet(packet.get(), static_cast<int>(data.size())) < 0) [[unlikely]] {
        return false;
    }
    std::memcpy(packet->data, data.data(), data.size());
    packet->pts = pts;
    return DecodeToPcm(packet.get(), expectedGeneration);
}

[[nodiscard]] auto cAudioProcessor::DecodeToPcm(const AVPacket *packet, uint32_t expectedGeneration) -> bool {
    const cMutexLock decoderLock(&decoderMutex);
    // An old-era packet would send a new decoder into an INVALIDDATA cascade.
    if (!decoder || clearGeneration.load(std::memory_order_acquire) != expectedGeneration) {
        return false;
    }

    if (needsFlush.exchange(false, std::memory_order_acquire)) {
        FlushDecoderState();
    }

    const bool flush = packet == nullptr;
    int sendRet = avcodec_send_packet(decoder.get(), packet);
    if (flush && sendRet == AVERROR_EOF) {
        sendRet = 0; // already draining: nothing new to flush, still collect the tail below
    }

    if (sendRet < 0 && sendRet != AVERROR(EAGAIN)) [[unlikely]] {
        if (decoderGracePackets > 0) {
            --decoderGracePackets;
        } else if (lastDecodeErrorLog.Elapsed() > AUDIO_DECODER_ERROR_LOG_INTERVAL_MS) {
            dsyslog("vaapivideo/audio: avcodec_send_packet failed: %s -- %d in a row", AvErr(sendRet).data(),
                    consecutiveDecodeErrors);
            lastDecodeErrorLog.Set();
        }

        ++consecutiveDecodeErrors;
        if (consecutiveDecodeErrors >= AUDIO_DECODER_ERROR_LIMIT) {
            dsyslog("vaapivideo/audio: %d consecutive decode failures -- flushing", consecutiveDecodeErrors);
            FlushDecoderState();
            // Sustained INVALIDDATA means the parser (the producer's, in EnqueueData()) is stuck on a corrupt
            // partial frame from a PES discontinuity and keeps producing garbage. EnqueueData() recreates it on its
            // next entry (see parserNeedsReset).
            parserNeedsReset.store(true, std::memory_order_release);
        }

        return true; // soft failure: decoder may recover on a later packet
    }

    consecutiveDecodeErrors = 0;

    const std::unique_ptr<AVFrame, FreeAVFrame> frame{av_frame_alloc()};
    if (!frame) {
        return false;
    }

    while (avcodec_receive_frame(decoder.get(), frame.get()) == 0) {
        // Only an emitted frame clears the cascade counter: a wrong codec can swallow packets (send returns
        // 0/EAGAIN) yet never decode, which must still escalate to re-detection.
        cascadeRecoveryCount.store(0, std::memory_order_relaxed);
        if (frame->nb_samples <= 0) [[unlikely]] {
            av_frame_unref(frame.get());
            continue;
        }

        const auto frameFmt = static_cast<AVSampleFormat>(frame->format);
        const int frameCh = frame->ch_layout.nb_channels;

        // The decoded frame's layout is authoritative (the producer only guessed, such as stereo before the first
        // AAC 5.1 frame). A reopen needs `mutex`, which must not be waited for under decoderMutex: flag it for
        // Action() and drop this frame.
        inputChannels.store(frameCh, std::memory_order_relaxed);
        const unsigned outCh = SelectOutputChannels(frameCh);
        if (outCh != alsaChannels.load(std::memory_order_relaxed)) {
            outputChannelsChangePending.store(true, std::memory_order_release);
            av_frame_unref(frame.get());
            return true;
        }

        // Output at the device rate, not the frame rate: a no-op for 48 kHz DVB, but a non-48 kHz stream (44.1 kHz
        // radio) keeps its pitch instead of playing fast. The format too: a reopen may have changed it.
        const unsigned deviceRate = alsaSampleRate.load(std::memory_order_relaxed);
        const int outRate = deviceRate > 0 ? static_cast<int>(deviceRate) : frame->sample_rate;
        const AVSampleFormat outFormat =
            alsaFormat.load(std::memory_order_relaxed) == SND_PCM_FORMAT_S32_LE ? AV_SAMPLE_FMT_S32 : AV_SAMPLE_FMT_S16;

        // The whole layout, not the count: quad and 4.0 (or 5.1 and 6.0) mix to different speakers.
        if (swrCtx && (frameFmt != swrFormat || av_channel_layout_compare(&frame->ch_layout, &swrLayout) != 0 ||
                       std::cmp_not_equal(outCh, swrOutChannels) || frame->sample_rate != swrInRate ||
                       outRate != swrOutRate || outFormat != swrOutFormat)) {
            ResetResampler();
        }

        if (!swrCtx) {
            AVChannelLayout outLayout{};
            av_channel_layout_default(&outLayout, static_cast<int>(outCh));

            const int ret = swr_alloc_set_opts2(&swrCtx, &outLayout, outFormat, outRate, &frame->ch_layout, frameFmt,
                                                frame->sample_rate, 0, nullptr);

            if (ret < 0 || !swrCtx || swr_init(swrCtx) < 0) {
                esyslog("vaapivideo/audio: swr_alloc_set_opts2 failed for %dHz %dch %s -> %dHz %uch %s",
                        frame->sample_rate, frameCh, av_get_sample_fmt_name(frameFmt), outRate, outCh,
                        av_get_sample_fmt_name(outFormat));
                ResetResampler();
                return false;
            }

            swrFormat = frameFmt;
            if (av_channel_layout_copy(&swrLayout, &frame->ch_layout) < 0) [[unlikely]] {
                ResetResampler();
                return false;
            }
            swrInRate = frame->sample_rate;
            swrOutChannels = static_cast<int>(outCh);
            swrOutFormat = outFormat;
            swrOutRate = outRate;
            dsyslog("vaapivideo/audio: decoded audio -- %dHz %dch %s, output %dHz %uch %s", frame->sample_rate, frameCh,
                    av_get_sample_fmt_name(frameFmt), outRate, outCh, av_get_sample_fmt_name(outFormat));
        }

        const auto sampleBytes = static_cast<size_t>(av_get_bytes_per_sample(outFormat));
        const int estimatedOut = swr_get_out_samples(swrCtx, frame->nb_samples);
        const int maxOutSamples = std::max(estimatedOut, frame->nb_samples) + 128;
        std::vector<uint8_t> convertedBuffer(static_cast<size_t>(maxOutSamples) * outCh * sampleBytes);

        // Packed output is a single plane.
        const std::array<uint8_t *, 1> outPlanes{convertedBuffer.data()};
        // extended_data, not data: a planar layout with more than eight channels has more planes than data[] holds.
        const int converted =
            swr_convert(swrCtx, outPlanes.data(), maxOutSamples, frame->extended_data, frame->nb_samples);

        if (converted < 0) [[unlikely]] {
            esyslog("vaapivideo/audio: swr_convert failed: %s", AvErr(converted).data());
            return false;
        }

        if (converted == 0) {
            // swr returns 0 while priming a resampler (non-48 kHz input), and WriteToAlsa() rejects an empty span.
            av_frame_unref(frame.get());
            continue;
        }

        // Re-check: the receive loop can run for many ms (large packets, swr conversion), a window for
        // ApplyStreamParams()/Clear(). Stale PCM must not reach ALSA or pcmNextPts.
        if (clearGeneration.load(std::memory_order_acquire) != expectedGeneration) [[unlikely]] {
            return true;
        }

        const bool writeOk = EmitConvertedPcm(std::span<uint8_t>(convertedBuffer), static_cast<unsigned>(converted),
                                              outCh, sampleBytes, expectedGeneration);
        av_frame_unref(frame.get());

        if (!writeOk) {
            return false;
        }
    }

    if (flush) {
        // The resampler holds a few samples of delay across calls; only a NULL input releases them.
        if (swrCtx && swrOutChannels > 0) {
            if (const int pendingOut = swr_get_out_samples(swrCtx, 0); pendingOut > 0) {
                const auto outCh = static_cast<unsigned>(swrOutChannels);
                const auto sampleBytes = static_cast<size_t>(av_get_bytes_per_sample(swrOutFormat));
                std::vector<uint8_t> tail(static_cast<size_t>(pendingOut + 128) * outCh * sampleBytes);
                const std::array<uint8_t *, 1> outPlanes{tail.data()};
                const int converted = swr_convert(swrCtx, outPlanes.data(), pendingOut + 128, nullptr, 0);
                if (converted > 0 && clearGeneration.load(std::memory_order_acquire) == expectedGeneration) {
                    (void)EmitConvertedPcm(std::span<uint8_t>(tail), static_cast<unsigned>(converted), outCh,
                                           sampleBytes, expectedGeneration);
                }
            }
        }
        // decoderMutex was released for the tail's write (EmitConvertedPcm()): the decoder may be gone.
        if (clearGeneration.load(std::memory_order_acquire) != expectedGeneration) {
            return true;
        }
        // send_packet(NULL) left the codec at EOF; data can follow without a Clear() (a growing recording).
        FlushDecoderState();
    }

    return true;
}

namespace {

/// PCM bytes as samples of type T (int16_t or int32_t, the device format), in place. Sound: the callers' vector
/// storage is aligned for any sample type.
template <typename T> [[nodiscard]] auto PcmSamples(std::span<uint8_t> pcm) noexcept -> std::span<T> {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- the device format by contract, see above
    return {reinterpret_cast<T *>(pcm.data()), pcm.size() / sizeof(T)};
}

/// Moves each interleaved frame of @p outCh samples into the device's slots: slot s takes the sample at nibble s+1
/// of @p packed (ProbeDeviceChannelOrder()).
template <typename T> auto PermuteChannels(std::span<uint8_t> pcm, unsigned outCh, uint64_t packed) noexcept -> void {
    const std::span<T> samples = PcmSamples<T>(pcm);
    std::array<T, 8> slotSamples{};
    for (size_t base = 0; base + outCh <= samples.size(); base += outCh) {
        for (unsigned slot = 0; slot < outCh; ++slot) {
            slotSamples.at(slot) = samples[base + ((packed >> (4U * (slot + 1U))) & 0xFU)];
        }
        std::copy_n(slotSamples.begin(), outCh, samples.begin() + static_cast<std::ptrdiff_t>(base));
    }
}

/// Scales every sample by @p volume / 255, truncating toward zero; 64-bit, as an S32 sample times 255 overflows.
template <typename T> auto ScaleSamples(std::span<uint8_t> pcm, int volume) noexcept -> void {
    for (T &sample : PcmSamples<T>(pcm)) {
        sample = static_cast<T>((int64_t{sample} * volume) / 255);
    }
}

} // namespace

[[nodiscard]] auto cAudioProcessor::EmitConvertedPcm(std::span<uint8_t> pcm, unsigned frames, unsigned outCh,
                                                     size_t sampleBytes, uint32_t expectedGeneration) -> bool {
    // A reopen since the swr build (recovery, late ELD; the EOS tail drains a context it did not reset) may have
    // changed the device frame: written anyway, the samples would be noise.
    const size_t frameBytes = outCh * sampleBytes;
    if (frameBytes != alsaFrameBytes.load(std::memory_order_relaxed)) [[unlikely]] {
        return false;
    }
    pcm = pcm.first(frames * frameBytes);
    // Permute swr's FFmpeg-order interleaved output into the device's channel slots (ProbeDeviceChannelOrder()).
    // No-op when the packed count is 0 (device matches swr / order unreadable). The count guard also drops a
    // torn read against an in-flight reopen -- the caller's generation check drops such frames anyway.
    if (const uint64_t packed = channelReorder.load(std::memory_order_acquire); (packed & 0xFU) == outCh && outCh > 2) {
        if (sampleBytes == sizeof(int32_t)) {
            PermuteChannels<int32_t>(pcm, outCh, packed);
        } else {
            PermuteChannels<int16_t>(pcm, outCh, packed);
        }
    }
    // Released across the write: a teardown holds `mutex` while it waits for decoderMutex. It bumps clearGeneration
    // first, which the final check sees.
    decoderMutex.Unlock();
    // Clock advances by the real output count (== nb_samples unless swr resamples / rebuffers).
    const bool written = WritePcmToAlsa(pcm, pcmNextPts.load(std::memory_order_relaxed), frames, expectedGeneration);
    decoderMutex.Lock();
    return written && clearGeneration.load(std::memory_order_acquire) == expectedGeneration;
}

auto cAudioProcessor::FlushDecoderState() -> void {
    avcodec_flush_buffers(decoder.get());
    // The resampler too: its delay line would leak a few samples of the timeline left past a seek. DecodeToPcm()
    // rebuilds it with the next frame.
    ResetResampler();
    consecutiveDecodeErrors = 0;
    decoderGracePackets = AUDIO_DECODER_GRACE_PACKETS;
}

auto cAudioProcessor::OpenDecoder() -> void {
    const cMutexLock decoderLock(&decoderMutex);
    CloseDecoder();

    if (streamParams.codecId == AV_CODEC_ID_NONE) {
        return;
    }

    const AVCodec *codec = avcodec_find_decoder(streamParams.codecId);
    if (!codec) {
        esyslog("vaapivideo/audio: no decoder for %s", avcodec_get_name(streamParams.codecId));
        return;
    }

    AVCodecContext *ctx = avcodec_alloc_context3(codec);
    if (!ctx) {
        esyslog("vaapivideo/audio: avcodec_alloc_context3 failed");
        return;
    }

    decoder.reset(ctx);

    // Packets carry 90 kHz timestamps; libavcodec needs the unit to trim skip samples (encoder delay, end padding).
    ctx->pkt_timebase = AVRational{.num = 1, .den = 90000};
    // Packed instead of planar where a decoder offers both (FLAC up to 16 bits); no decoder drops bits for it.
    ctx->request_sample_fmt = AV_SAMPLE_FMT_S16;
    ctx->sample_rate = std::max(streamParams.sampleRate, 0);
    // CAREFUL turns on the AC-3/E-AC-3/DTS frame CRC check (FFmpeg skips it by default): a frame damaged in reception
    // is then concealed (the last block repeats) instead of decoded into a burst of noise.
    ctx->err_recognition = AV_EF_CAREFUL;

    // No ch_layout pre-seed: the decoder reports the true layout (AAC 5.1, say), and a stereo default would mask
    // it. Except where the configuration is not in-band: such a decoder needs the container's layout, and WMA,
    // ADPCM and APE its framing too.
    ctx->bit_rate = streamParams.bitRate;
    ctx->bits_per_coded_sample = streamParams.bitsPerCodedSample;
    ctx->block_align = streamParams.blockAlign;
    if (NeedsContainerLayout(streamParams.codecId) && streamParams.channels > 0) {
        const uint64_t mask = streamParams.channelMask;
        if (std::popcount(mask) != streamParams.channels || av_channel_layout_from_mask(&ctx->ch_layout, mask) < 0) {
            av_channel_layout_default(&ctx->ch_layout, streamParams.channels);
        }
    }

    // FFmpeg requires AV_INPUT_BUFFER_PADDING_SIZE zero bytes after extradata (SIMD overread).
    if (streamParams.extradata && streamParams.extradataSize > 0) {
        const size_t allocSize = static_cast<size_t>(streamParams.extradataSize) + AV_INPUT_BUFFER_PADDING_SIZE;
        ctx->extradata = static_cast<uint8_t *>(av_malloc(allocSize));
        if (!ctx->extradata) [[unlikely]] {
            esyslog("vaapivideo/audio: av_malloc failed for extradata");
            decoder.reset();
            return;
        }
        std::memcpy(ctx->extradata, streamParams.extradata, static_cast<size_t>(streamParams.extradataSize));
        std::memset(ctx->extradata + streamParams.extradataSize, 0, AV_INPUT_BUFFER_PADDING_SIZE);
        ctx->extradata_size = streamParams.extradataSize;
    }

    if (const int ret = avcodec_open2(ctx, codec, nullptr); ret < 0) {
        esyslog("vaapivideo/audio: avcodec_open2(%s) failed: %s", codec->name, AvErr(ret).data());
        decoder.reset();
        return;
    }

    // PCM has no parser and needs none: EnqueueData() then feeds each payload whole.
    parserCtx.reset(av_parser_init(streamParams.codecId));
    if (!parserCtx) {
        dsyslog("vaapivideo/audio: no parser for %s -- payloads are fed whole", avcodec_get_name(streamParams.codecId));
    } else {
        parserCodecCtx.reset(avcodec_alloc_context3(nullptr));
        if (!parserCodecCtx) [[unlikely]] {
            // No fallback to whole payloads: a PES payload can end mid-frame, which only the parser reassembles.
            esyslog("vaapivideo/audio: avcodec_alloc_context3 failed for the %s parser",
                    avcodec_get_name(streamParams.codecId));
            parserCtx.reset();
            decoder.reset();
            return;
        }
        parserCodecCtx->codec_type = AVMEDIA_TYPE_AUDIO;
        parserCodecCtx->codec_id = streamParams.codecId;
    }

    decoderGracePackets = AUDIO_DECODER_GRACE_PACKETS;
    // Fresh codec era: failure evidence gathered against the previous codec is void.
    cascadeRecoveryCount.store(0, std::memory_order_relaxed);
    codecRedetectRequested.store(false, std::memory_order_relaxed);
    // The codec's name, not the decoder's ("mp3float"), as in every other line. Channels only when known: 0 until a
    // frame header carries the layout (DVB MP2/AAC); the "decoded audio" line has them then.
    const bool passthroughOpen = alsaPassthroughActive.load(std::memory_order_relaxed);
    const int openChannels = ctx->ch_layout.nb_channels;
    const std::string channelLabel = openChannels > 0 ? std::format(" {}ch", openChannels) : std::string{};
    isyslog("vaapivideo/audio: opened %s decoder -- %s %dHz%s", avcodec_get_name(ctx->codec_id),
            passthroughOpen ? "passthrough" : "PCM", ctx->sample_rate, channelLabel.c_str());
}

auto cAudioProcessor::RecreateParser() -> void {
    av_parser_close(parserCtx.release()); // no flush API: close (nullptr-safe) + re-init
    if (streamParams.codecId != AV_CODEC_ID_NONE && parserCodecCtx) {
        parserCtx.reset(av_parser_init(streamParams.codecId));
    }
}

auto cAudioProcessor::ResetResampler() noexcept -> void {
    if (swrCtx) {
        swr_free(&swrCtx);
    }
    av_channel_layout_uninit(&swrLayout);
    swrFormat = AV_SAMPLE_FMT_NONE;
    swrInRate = 0;
    swrOutChannels = 0;
    swrOutRate = 0;
}

// ============================================================================
// === IEC61937 PASSTHROUGH ===
// ============================================================================

auto cAudioProcessor::CloseSpdifMuxer() -> void {
    if (spdifMuxCtx) {
        if (spdifMuxCtx->pb) {
            av_freep(static_cast<void *>(&spdifMuxCtx->pb->buffer));
            avio_context_free(&spdifMuxCtx->pb);
        }
        avformat_free_context(spdifMuxCtx);
        spdifMuxCtx = nullptr;
    }
    spdifMuxFed = false;
    spdifOutputBuf.clear();
    burstPendingFrames = 0; // the partial burst went with the muxer
    burstStartPts = AV_NOPTS_VALUE;
    dtsCorelessUnits = 0;
}

auto cAudioProcessor::DiscardPartialBurst() -> void {
    burstPendingFrames = 0;
    burstStartPts = AV_NOPTS_VALUE;
    if (!spdifMuxFed) {
        return; // closed, or fresh: a teardown calls this several times in a row
    }
    // Read before the reopen frees them. Only TrueHD holds units back: the rest emit a burst per unit.
    const AVCodecParameters *const par = (*spdifMuxCtx->streams)->codecpar;
    const AVCodecID codecId = par->codec_id;
    const int sampleRate = par->sample_rate;
    if (codecId == AV_CODEC_ID_TRUEHD && !OpenSpdifMuxer(codecId, sampleRate, 0)) {
        esyslog("vaapivideo/audio: spdif muxer restart failed -- passthrough silent until the next open");
    }
}

namespace {
/// AVIO write callback for the spdif muxer: appends IEC61937 burst bytes to spdifOutputBuf.
auto SpdifWriteCallback(void *opaque, const uint8_t *buf, int bufSize) -> int {
    auto &output = *static_cast<std::vector<uint8_t> *>(opaque);
    output.insert(output.end(), buf, buf + bufSize);
    return bufSize;
}
} // namespace

auto cAudioProcessor::OpenSpdifMuxer(AVCodecID codecId, int sampleRate, int dtshdRate) -> bool {
    CloseSpdifMuxer();

    if (const int ret = avformat_alloc_output_context2(&spdifMuxCtx, nullptr, "spdif", nullptr);
        ret < 0 || !spdifMuxCtx) {
        dsyslog("vaapivideo/audio: avformat_alloc_output_context2(spdif) failed: %s", AvErr(ret).data());
        return false;
    }

    constexpr int kIoBufSize = 32768; // AVIO scratch buffer; SpdifWriteCallback drains it on every av_write_frame()
    auto *ioBuffer = static_cast<uint8_t *>(av_malloc(kIoBufSize));
    if (!ioBuffer) {
        avformat_free_context(spdifMuxCtx);
        spdifMuxCtx = nullptr;
        return false;
    }

    spdifMuxCtx->pb =
        avio_alloc_context(ioBuffer, kIoBufSize, 1, &spdifOutputBuf, nullptr, SpdifWriteCallback, nullptr);
    if (!spdifMuxCtx->pb) {
        av_free(ioBuffer);
        avformat_free_context(spdifMuxCtx);
        spdifMuxCtx = nullptr;
        return false;
    }

    // const: the writes below go through its codecpar pointer.
    const AVStream *const stream = avformat_new_stream(spdifMuxCtx, nullptr);
    if (!stream) {
        CloseSpdifMuxer();
        return false;
    }

    stream->codecpar->codec_type = AVMEDIA_TYPE_AUDIO;
    stream->codecpar->codec_id = codecId;
    stream->codecpar->sample_rate = sampleRate;
    av_channel_layout_default(&stream->codecpar->ch_layout, 2);

    // Type IV carries DTS-HD whole. A frame too big for the rate goes out as its core, and only that one: the
    // muxer's default would strip the extension for the next 60 s.
    if (dtshdRate > 0 && (av_opt_set_int(spdifMuxCtx, "dtshd_rate", dtshdRate, AV_OPT_SEARCH_CHILDREN) < 0 ||
                          av_opt_set_int(spdifMuxCtx, "dtshd_fallback_time", 0, AV_OPT_SEARCH_CHILDREN) < 0)) {
        dsyslog("vaapivideo/audio: spdif muxer rejected dtshd_rate %d", dtshdRate);
        CloseSpdifMuxer();
        return false;
    }

    if (const int ret = avformat_write_header(spdifMuxCtx, nullptr); ret < 0) {
        dsyslog("vaapivideo/audio: avformat_write_header(spdif) failed for %s: %s", avcodec_get_name(codecId),
                AvErr(ret).data());
        CloseSpdifMuxer();
        return false;
    }

    return true;
}

[[nodiscard]] auto cAudioProcessor::WrapIec61937(std::span<const uint8_t> accessUnit) -> bool {
    spdifOutputBuf.clear();
    if (!spdifMuxCtx || accessUnit.empty()) {
        return false;
    }
    const std::unique_ptr<AVPacket, FreeAVPacket> pkt{av_packet_alloc()};
    if (!pkt) {
        return false;
    }
    // av_write_frame() only reads pkt->data, so the const_cast is safe.
    pkt->data = const_cast<uint8_t *>(accessUnit.data()); // NOLINT(cppcoreguidelines-pro-type-const-cast)
    pkt->size = static_cast<int>(accessUnit.size());
    if (av_write_frame(spdifMuxCtx, pkt.get()) < 0) {
        return false;
    }
    spdifMuxFed = true;
    return true;
}

auto cAudioProcessor::WritePassthroughUnit(std::span<const uint8_t> accessUnit, int64_t pts, uint32_t generation)
    -> void {
    if (!WrapIec61937(accessUnit)) {
        // TrueHD minor units ahead of the first major sync and a stray DTS-HD extension after a seek are normal. A
        // DTS-HD stream without a core never wraps (the muxer frames DTS around its core): decode it instead.
        constexpr uint32_t kDtsHdSubstreamSync = 0x64582025;
        const bool coreless = streamParams.codecId == AV_CODEC_ID_DTS && accessUnit.size() >= 4 &&
                              ReadBe32(accessUnit.data()) == kDtsHdSubstreamSync;
        dtsCorelessUnits = coreless ? dtsCorelessUnits + 1 : 0;
        if (dtsCorelessUnits >= AUDIO_DTS_CORELESS_LIMIT) {
            isyslog("vaapivideo/audio: DTS-HD without a core cannot pass through -- decoding it");
            ResetPlaybackClock();
            if (OpenAlsaDevice(false)) {
                needsFlush.store(true, std::memory_order_release); // the decoder's history predates passthrough
                pcmNextPts.store(pts, std::memory_order_relaxed);
                (void)DecodeToPcm(accessUnit, pts, generation);
            }
        }
        return;
    }
    dtsCorelessUnits = 0;

    const size_t bpf = alsaFrameBytes.load(std::memory_order_relaxed);
    const unsigned rate = alsaSampleRate.load(std::memory_order_relaxed);
    if (bpf == 0 || rate == 0) {
        return;
    }
    const auto frames = static_cast<int64_t>(spdifOutputBuf.size() / bpf);
    // A burst leaves with the unit completing it, and TrueHD may start the next MAT frame with that unit's rest: date
    // each burst from its oldest unit, this one's PTS minus the muxer's backlog.
    if (pts != AV_NOPTS_VALUE) {
        burstStartPts = pts - av_rescale(burstPendingFrames, PTSTICKS, rate);
    } else if (burstStartPts == AV_NOPTS_VALUE) {
        burstStartPts = pcmNextPts.load(std::memory_order_relaxed); // a PES continuation follows the last write
    }
    if (streamParams.codecId == AV_CODEC_ID_TRUEHD) {
        burstPendingFrames = std::max<int64_t>(burstPendingFrames + AUDIO_TRUEHD_UNIT_FRAMES - frames, 0);
    }
    if (frames == 0) {
        return; // the burst is still filling
    }
    const int64_t startPts90k = std::exchange(burstStartPts, AV_NOPTS_VALUE);
    (void)WritePcmToAlsa(spdifOutputBuf, startPts90k, static_cast<unsigned>(frames), generation);
}

// ============================================================================
// === ALSA WRITE AND CLOCK ===
// ============================================================================

auto cAudioProcessor::ResetPlaybackClock() -> void {
    // lastClockUpdateMs == 0 is GetClock()'s "no clock yet" sentinel; a NOPTS pcmNextPts makes the next write
    // re-anchor. `mutex` serializes this writer against the other clock publishers (seqlock single writer).
    clockSequence.fetch_add(1, std::memory_order_acq_rel);
    playbackPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    lastClockUpdateMs.store(0, std::memory_order_relaxed);
    clockPaused.store(false, std::memory_order_relaxed); // the new timeline must not inherit a pause pin
    clockSequence.fetch_add(1, std::memory_order_release);
    outputDropped.store(false, std::memory_order_release);
    pcmNextPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    DiscardPartialBurst(); // a burst still filling belongs to the old timeline
    eosClockHold.store(false, std::memory_order_release);
}

[[nodiscard]] auto cAudioProcessor::WritePcmToAlsa(std::span<const uint8_t> data, int64_t startPts90k, unsigned frames,
                                                   uint32_t expectedGeneration) -> bool {
    // Serializes ALSA write, seqlock publish and pcmNextPts advance against CloseDevice() and ResetPlaybackClock();
    // WriteToAlsa()'s recovery re-locks it recursively. pcmNextPts advances here, not at the call sites, so a
    // generation bump or a failed write leaves it intact.
    const cMutexLock lock(mutex.get());

    // Pre-write gate: don't write old-era bytes to a freshly re-prepared ALSA handle.
    if (clearGeneration.load(std::memory_order_acquire) != expectedGeneration) [[unlikely]] {
        return true;
    }
    if (!WriteToAlsa(data)) {
        return false;
    }
    // Bytes queued again (even on the NOPTS/zero-frame early-out below): the ALSA tail is real now.
    outputDropped.store(false, std::memory_order_release);

    const unsigned rate = alsaSampleRate.load(std::memory_order_relaxed);
    if (startPts90k == AV_NOPTS_VALUE || frames == 0U || rate == 0U) {
        return true;
    }

    // Stable: a truncated tick per write would drift at 176.4 or 44.1 kHz.
    const int64_t endPts =
        av_add_stable(av_make_q(1, PTSTICKS), startPts90k, av_make_q(1, static_cast<int>(rate)), frames);

    // playbackPts = PTS leaving the DAC = endPts minus the ring backlog. A driver that under-reports
    // snd_pcm_delay() for IEC61937 biases GetClock() forward (a positive rawDelta offset in the sync log).
    int64_t currentPlaybackPts = endPts;
    snd_pcm_sframes_t delayFrames = 0;
    if (alsaHandle && snd_pcm_delay(alsaHandle, &delayFrames) == 0) {
        delayFrames = std::max<snd_pcm_sframes_t>(delayFrames, 0);
        // Upward clamp: a stale delay would pin playbackPts in the past and freeze video startup.
        const snd_pcm_sframes_t maxSaneDelay = MaxSaneDelayFrames(rate);
        if (delayFrames > maxSaneDelay) [[unlikely]] {
            dsyslog("vaapivideo/audio: implausible snd_pcm_delay -- frames=%ld rate=%uHz cap=%ld, clamping",
                    static_cast<long>(delayFrames), rate, static_cast<long>(maxSaneDelay));
            delayFrames = maxSaneDelay;
        }
        const auto delay90k = static_cast<int64_t>((static_cast<uint64_t>(delayFrames) * PTSTICKS) / rate);
        currentPlaybackPts = endPts - delay90k;
    }

    // No clock before the DAC runs: in PREPARED snd_pcm_delay() only counts queued frames, so GetClock()
    // would extrapolate through audio nobody hears and snap back on every write. NOPTS keeps the decoder
    // in its no-clock hold, so the picture starts with the sound after a switch, seek or resume.
    const bool dacRunning = alsaHandle != nullptr && snd_pcm_state(alsaHandle) == SND_PCM_STATE_RUNNING;

    // Single-writer seqlock (`mutex` held); GetClock() retries past the odd sequence.
    const uint64_t nowMs = cTimeMs::Now();
    clockSequence.fetch_add(1, std::memory_order_acq_rel);
    playbackPts.store(dacRunning ? currentPlaybackPts : AV_NOPTS_VALUE, std::memory_order_relaxed);
    lastClockUpdateMs.store(nowMs, std::memory_order_relaxed);
    // A write re-anchors: lift any pin (a pause ended by a trick keeps it until here) in the same publish.
    clockPaused.store(false, std::memory_order_relaxed);
    clockSequence.fetch_add(1, std::memory_order_release);
    eosClockHold.store(false, std::memory_order_release); // data flows again: staleness detection is back on

    // NOPTS continuations of a multi-frame PES inherit endPts as their startPts90k.
    pcmNextPts.store(endPts, std::memory_order_relaxed);

    // The first write, then the one that tips the ring over the start threshold (PREPARED -> RUNNING inside it;
    // nothing is audible and no clock exists before). IsPending() keeps this off the steady state.
    if (startTrace.IsPending(TRACE_FIRST_WRITE | TRACE_DAC_RUNNING)) [[unlikely]] {
        if (const int64_t traceMs = startTrace.Fire(TRACE_FIRST_WRITE); traceMs >= 0) {
            tsyslog("vaapivideo/audio: trace +%lldms first ALSA write -- pts=%lld frames=%u delay=%ld",
                    static_cast<long long>(traceMs), static_cast<long long>(startPts90k), frames,
                    static_cast<long>(delayFrames));
        }
        if (dacRunning) {
            if (const int64_t traceMs = startTrace.Fire(TRACE_DAC_RUNNING); traceMs >= 0) {
                tsyslog("vaapivideo/audio: trace +%lldms DAC running -- pts=%lld ring=%ldms, clock anchored",
                        static_cast<long long>(traceMs), static_cast<long long>(currentPlaybackPts),
                        static_cast<long>(rate > 0 ? static_cast<uint64_t>(delayFrames) * 1000 / rate : 0));
            }
        }
    }

    return true;
}

[[nodiscard]] auto cAudioProcessor::WriteToAlsa(std::span<const uint8_t> data) -> bool {
    if (!alsaHandle || data.empty()) {
        return false;
    }

    const int currentVolume = volume.load(std::memory_order_relaxed);
    const bool passthrough = alsaPassthroughActive.load(std::memory_order_relaxed);
    std::vector<uint8_t> scaledBuffer;

    if (currentVolume == 0) {
        // Mute: digital silence of the same length on both paths (a zeroed burst is silence to the receiver), so
        // ALSA stays clocked and the playback clock keeps advancing.
        scaledBuffer.assign(data.size(), 0);
        data = std::span<const uint8_t>(scaledBuffer.data(), scaledBuffer.size());
    } else if (!passthrough && currentVolume != 255) {
        // PCM partial attenuation, on a copy: `data` is the caller's. Passthrough is only ever muted (above).
        scaledBuffer.assign(data.begin(), data.end());
        if (alsaFormat.load(std::memory_order_relaxed) == SND_PCM_FORMAT_S32_LE) {
            ScaleSamples<int32_t>(scaledBuffer, currentVolume);
        } else {
            ScaleSamples<int16_t>(scaledBuffer, currentVolume);
        }
        data = std::span<const uint8_t>(scaledBuffer.data(), scaledBuffer.size());
    }

    const size_t bpf = alsaFrameBytes.load(std::memory_order_relaxed);
    if (bpf == 0) {
        return false;
    }

    size_t size = data.size();
    const uint8_t *ptr = data.data();
    std::vector<uint8_t> alignedBuffer;

    // ALSA takes whole frames only. PCM drops the trailing sub-frame bytes (imperceptible); passthrough zero-pads,
    // as truncating a burst that ends mid-frame would corrupt the bitstream.
    if (size % bpf != 0) {
        if (!passthrough) {
            size -= size % bpf;
            if (size == 0) {
                return true;
            }
        } else {
            const size_t aligned = ((size + bpf - 1) / bpf) * bpf;
            alignedBuffer.assign(ptr, ptr + size);
            alignedBuffer.resize(aligned, 0);
            ptr = alignedBuffer.data();
            size = aligned;
        }
    }

    size_t offset = 0;
    int eagainWaits = 0; // consecutive full-ring waits; audio-thread-local, per call

    // Four-tier ALSA error recovery:
    //   1. EAGAIN               -> bounded snd_pcm_wait (ring full, normal under load)
    //   2. EINTR/EPIPE/ESTRPIPE -> snd_pcm_recover (xruns, suspend)
    //   3. other errors         -> drop + prepare; AUDIO_ALSA_ERROR_LIMIT in a row -> OpenAlsaDevice (once per s)
    //   4. drop/prepare failed  -> mark the processor unusable (not Shutdown(): its Cancel(3) would self-join)
    // A burst cut by a reset ring restarts at its preamble: its tail alone is noise to the receiver.
    while (offset < size) {
        const auto frames = static_cast<snd_pcm_sframes_t>((size - offset) / bpf);
        const snd_pcm_sframes_t written =
            snd_pcm_writei(alsaHandle, ptr + offset, static_cast<snd_pcm_uframes_t>(frames));

        if (written > 0) {
            offset += static_cast<size_t>(written) * bpf;
            alsaErrorCount.store(0, std::memory_order_relaxed);
            eagainWaits = 0;
            continue;
        }

        const int err = written == 0 ? -EAGAIN : static_cast<int>(written); // 0 = no room, like EAGAIN

        if (err == -EAGAIN) {
            // Ring full -- normal for a moment after a channel switch (backlog drains faster than 1x). Both the
            // bound and the stopping check matter: an unbounded wait is invisible to the tiers below and deaf to
            // Shutdown(), so a sink that stops draining without erroring would wedge this thread.
            if (stopping.load(std::memory_order_acquire)) [[unlikely]] {
                return false;
            }
            if (eagainWaits < AUDIO_ALSA_EAGAIN_WAIT_LIMIT) [[likely]] {
                ++eagainWaits;
                // A negative return is a state change (xrun, suspend, disconnect), not a full ring: the next
                // writei reports it to the tier that handles it, so it must not count against the full-ring budget.
                if (snd_pcm_wait(alsaHandle, AUDIO_ALSA_EAGAIN_WAIT_MS) < 0) {
                    eagainWaits = 0;
                }
                continue;
            }
            esyslog("vaapivideo/audio: sink freed no ring space in %dms -- handling as a write error",
                    AUDIO_ALSA_EAGAIN_WAIT_LIMIT * AUDIO_ALSA_EAGAIN_WAIT_MS);
            eagainWaits = 0;
        }

        if ((err == -EINTR || err == -EPIPE || err == -ESTRPIPE) && RecoverPcm(alsaHandle, err) >= 0) {
            if (passthrough && err != -EINTR && snd_pcm_state(alsaHandle) == SND_PCM_STATE_PREPARED) {
                offset = 0; // recovered by prepare: the ring is empty (a resumed one keeps its data)
            }
            // Only -EPIPE is an underrun, and only an underrun is audible (the DAC is silent until the start threshold
            // refills); EINTR/ESTRPIPE recover gapless and stay out of the dropout log. Audio-thread-only state.
            if (err == -EPIPE) {
                ++alsaXrunsSinceLog;
                if (lastXrunLog.Elapsed() > 5000) {
                    dsyslog("vaapivideo/audio: ALSA underrun recovered -- xruns=%u cushion=%dms, the ring ran dry",
                            alsaXrunsSinceLog, AUDIO_ALSA_START_MS);
                    alsaXrunsSinceLog = 0;
                    lastXrunLog.Set();
                }
            }
            continue;
        }

        const int errorCount = alsaErrorCount.fetch_add(1, std::memory_order_relaxed) + 1;
        if (errorCount >= AUDIO_ALSA_ERROR_LIMIT) {
            // A reopen ends this write: it empties ring and muxer and may change carrier and frame size, so the rest of
            // this buffer no longer fits.
            if (lastReopenAttempt.Elapsed() > 1000) {
                isyslog("vaapivideo/audio: ALSA write failed: %s -- reopening the device", snd_strerror(err));
                lastReopenAttempt.Set();
                alsaErrorCount.store(0, std::memory_order_relaxed);
                const cMutexLock lock(mutex.get());
                ResetPlaybackClock();
                if (!OpenAlsaDevice()) {
                    esyslog("vaapivideo/audio: failed to reopen the device");
                } else if (passthrough && !alsaPassthroughActive.load(std::memory_order_relaxed)) {
                    needsFlush.store(true, std::memory_order_release); // the decoder's history predates passthrough
                }
            }
            return false;
        }

        if (alsaHandle) {
            const cMutexLock lock(mutex.get());
            if (snd_pcm_drop(alsaHandle) == 0 && PreparePcm(alsaHandle) == 0) {
                if (passthrough) {
                    offset = 0;
                }
                continue;
            }
        }

        {
            const cMutexLock lock(mutex.get());
            ResetPlaybackClock();
            initialized.store(false, std::memory_order_release);
        }
        stopping.store(true, std::memory_order_release);
        packetCondition.Broadcast();

        esyslog("vaapivideo/audio: unrecoverable ALSA error: %s -- device closed", snd_strerror(err));
        return false;
    }

    return true;
}

// ============================================================================
// === PAUSE AND EOS DRAIN ===
// ============================================================================

auto cAudioProcessor::ApplyOutputPause() -> void {
    const cMutexLock lock(mutex.get());
    {
        // The hold may have ended since, or a later hold's packet be in flight. Stable while `mutex` is held:
        // every release takes it, and a held worker pops nothing.
        const cMutexLock queueLock(queueMutex.get());
        if (!outputHeld.load(std::memory_order_acquire) || packetInFlight.load(std::memory_order_acquire)) {
            return;
        }
    }
    // Fallback pin for a ring that is not running: the clock as it stands -- NOPTS below the start threshold,
    // still extrapolating after the EOS tail ran dry, the pin itself on a repeat apply.
    int64_t pinPts = GetClock();
    if (alsaHandle && snd_pcm_state(alsaHandle) == SND_PCM_STATE_RUNNING) {
        // Measured right before the pause: afterward the kernel's status delay reads 0 and plugin delays are
        // unreliable.
        snd_pcm_sframes_t delayFrames = -1;
        if (snd_pcm_delay(alsaHandle, &delayFrames) < 0) {
            delayFrames = -1;
        }
        bool hardwarePaused = false;
        if (alsaCanPause) {
            if (const int err = snd_pcm_pause(alsaHandle, 1); err == 0) [[likely]] {
                hardwarePaused = true;
            } else {
                dsyslog("vaapivideo/audio: snd_pcm_pause(pause) failed: %s -- dropping the ring", snd_strerror(err));
            }
        }
        if (!hardwarePaused) {
            // The ring would play on: lose it, keep the queue behind it.
            DropAndPreparePcm(alsaHandle);
            outputDropped.store(true, std::memory_order_release);
        }
        // Pin at the sample that left the DAC; an implausible delay keeps the fallback rather than pinning a
        // driver artifact for the whole pause.
        const int64_t endPts = pcmNextPts.load(std::memory_order_relaxed);
        const unsigned rate = alsaSampleRate.load(std::memory_order_relaxed);
        if (endPts != AV_NOPTS_VALUE && rate > 0 && delayFrames >= 0 && delayFrames <= MaxSaneDelayFrames(rate)) {
            pinPts = endPts - static_cast<int64_t>((static_cast<uint64_t>(delayFrames) * PTSTICKS) / rate);
        }
    }
    clockSequence.fetch_add(1, std::memory_order_acq_rel);
    playbackPts.store(pinPts, std::memory_order_relaxed);
    lastClockUpdateMs.store(cTimeMs::Now(), std::memory_order_relaxed);
    clockPaused.store(true, std::memory_order_relaxed);
    clockSequence.fetch_add(1, std::memory_order_release);
}

auto cAudioProcessor::PerformDrain(uint32_t generation, bool passthrough) -> void {
    // Worker thread, queue empty. Parser AU, codec and resampler tails (PCM only), then the ring: below
    // its start threshold ALSA never starts on its own, and no further write will push it over.
    const cMutexLock lock(mutex.get());
    if (clearGeneration.load(std::memory_order_acquire) != generation) {
        return; // still requested: the worker retries with the current generation
    }
    {
        // Checked under both locks, so a Clear() (canceled) or a pause (deferred until it ends; started now, the
        // tail would unpin the clock) lands entirely before or after this drain.
        const cMutexLock queueLock(queueMutex.get());
        if (!drainRequested || outputHeld.load(std::memory_order_acquire)) {
            return;
        }
        drainRequested = false; // consumed; packetInFlight carries the depth from here
    }
    if (outputDropped.load(std::memory_order_acquire)) {
        // A drop (pause without hardware pause, trick, mute) since the last write left pcmNextPts past what was
        // heard: anchoring on it would jump the clock ahead and cut the video tail as stale. The clock runs on.
        RecreateParser();
        eosClockHold.store(true, std::memory_order_release);
        tsyslog(
            "vaapivideo/audio: EOS drain -- output dropped since the last write, tail skipped, clock held past EOS");
        return;
    }
    int parserTailBytes = 0;
    if (parserCtx && decoder) {
        uint8_t *parsedData = nullptr;
        int parsedSize = 0;
        const int parsed = av_parser_parse2(parserCtx.get(), parserCodecCtx.get(), &parsedData, &parsedSize, nullptr, 0,
                                            AV_NOPTS_VALUE, AV_NOPTS_VALUE, 0);
        if (parsed >= 0 && parsedSize > 0 && parsedData) {
            parserTailBytes = parsedSize;
            if (passthrough) {
                WritePassthroughUnit({parsedData, static_cast<size_t>(parsedSize)}, parserCtx->pts, generation);
            } else {
                if (parserCtx->pts != AV_NOPTS_VALUE) {
                    pcmNextPts.store(parserCtx->pts, std::memory_order_relaxed);
                }
                (void)DecodeToPcm({parsedData, static_cast<size_t>(parsedSize)}, parserCtx->pts, generation);
            }
        }
        RecreateParser(); // a flushed parser keeps stale framing state
    }
    // Re-read: a coreless DTS-HD tail can have switched passthrough to PCM.
    if (!alsaPassthroughActive.load(std::memory_order_relaxed) && decoder) {
        (void)DecodeToPcm({}, AV_NOPTS_VALUE, generation); // NULL packet: codec + resampler tails
    }
    const long started = StartPreparedTail();
    eosClockHold.store(true, std::memory_order_release);
    tsyslog("vaapivideo/audio: EOS drain -- parser tail %d bytes, %s, unplayed tail %dms, clock held past EOS",
            parserTailBytes, started > 0 ? "DAC started by hand" : "DAC already running or ring empty",
            GetBufferedMs());
}

[[nodiscard]] auto cAudioProcessor::StartPreparedTail() -> long {
    // Publishes the clock WritePcmToAlsa() withheld while the DAC stood still, so the tail counts down in
    // GetPendingWorkSize() and GetSTC() keeps advancing.
    if (!alsaHandle || snd_pcm_state(alsaHandle) != SND_PCM_STATE_PREPARED) {
        return 0;
    }
    // A dropped+prepared ring reports a stale positive delay; the free space is what says "empty".
    const snd_pcm_sframes_t avail = snd_pcm_avail_update(alsaHandle);
    const auto ring = static_cast<snd_pcm_sframes_t>(alsaBufferFrames.load(std::memory_order_relaxed));
    if (avail < 0 || ring <= 0 || avail >= ring) {
        return 0;
    }
    const snd_pcm_sframes_t delayFrames = ring - avail;
    if (const int err = snd_pcm_start(alsaHandle); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_start for the EOS tail failed: %s", snd_strerror(err));
        return 0;
    }
    const unsigned rate = alsaSampleRate.load(std::memory_order_relaxed);
    const int64_t endPts = pcmNextPts.load(std::memory_order_relaxed);
    if (rate == 0 || endPts == AV_NOPTS_VALUE) {
        return delayFrames;
    }
    const auto delay90k = static_cast<int64_t>((static_cast<uint64_t>(delayFrames) * PTSTICKS) / rate);
    clockSequence.fetch_add(1, std::memory_order_acq_rel);
    playbackPts.store(endPts - delay90k, std::memory_order_relaxed);
    lastClockUpdateMs.store(cTimeMs::Now(), std::memory_order_relaxed);
    clockPaused.store(false, std::memory_order_relaxed);
    clockSequence.fetch_add(1, std::memory_order_release);
    return delayFrames;
}

// ============================================================================
// === HDMI CARD LOOKUP ===
// ============================================================================

[[nodiscard]] auto ResolveHdmiAlsaCard(std::string_view alsaDevice) -> int {
    const std::string name{alsaDevice};
    snd_pcm_t *pcmRaw = nullptr;
    if (const int err = snd_pcm_open(&pcmRaw, name.c_str(), SND_PCM_STREAM_PLAYBACK, SND_PCM_NONBLOCK); err < 0) {
        dsyslog("vaapivideo/audio: failed to open '%s' for its card number: %s", name.c_str(), snd_strerror(err));
        return -1;
    }
    const std::unique_ptr<snd_pcm_t, decltype(&snd_pcm_close)> pcm{pcmRaw, snd_pcm_close};

    snd_pcm_info_t *info = nullptr;
    snd_pcm_info_alloca(&info);
    if (const int err = snd_pcm_info(pcm.get(), info); err < 0) {
        dsyslog("vaapivideo/audio: snd_pcm_info('%s') failed: %s", name.c_str(), snd_strerror(err));
        return -1;
    }
    // HDA names its display-audio PCMs "HDMI <n>", DisplayPort ones included.
    const char *pcmId = snd_pcm_info_get_id(info);
    if (pcmId == nullptr || std::strstr(pcmId, "HDMI") == nullptr) {
        return -1;
    }
    return snd_pcm_info_get_card(info);
}
