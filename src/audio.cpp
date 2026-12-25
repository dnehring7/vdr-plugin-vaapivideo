// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file audio.cpp
 * @brief ALSA audio sink: IEC61937 compressed passthrough with decoded-PCM fallback.
 *
 * Threading model:
 *   - Producers: EnqueueData() parses under `mutex`; EnqueuePacket() takes only queueMutex, so the mediaplayer, which
 *     calls it directly, never waits behind the ALSA write.
 *   - Consumer Action(): PCM decode holds `decoderMutex` against codec teardown, released across the ALSA write (which
 *     takes `mutex`); passthrough holds `mutex` across WritePassthroughUnit() against CloseSpdifMuxer().
 *   - GetClock() is lock-free, a seqlock reader of the clock published by WritePcmToAlsa() and the pause paths.
 */

#include "audio.h"
#include "caps.h"
#include "common.h"
#include "config.h"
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

// ALSA
#include <alsa/asoundlib.h>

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

// The derived constant must match VDR's own.
static_assert(PTS_TICKS_PER_MS == PTSTICKS / 1000, "PTS_TICKS_PER_MS must equal VDR PTSTICKS / 1000");

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

/// Requested ring size, which the device may round. Not the running level, which stays at AUDIO_ALSA_START_MS.
constexpr int AUDIO_ALSA_BUFFER_MS = 800;
/// Consecutive full-ring waits (~2 s) before -EAGAIN counts as a write error. A running DAC frees space every slice, so
/// only a sink that stopped draining without an error gets here.
constexpr int AUDIO_ALSA_EAGAIN_WAIT_LIMIT = 400;
constexpr int AUDIO_ALSA_EAGAIN_WAIT_MS = 5; ///< One wait slice while the ring has no room
constexpr int AUDIO_ALSA_ERROR_LIMIT = 5;    ///< Consecutive snd_pcm_writei() failures before a device reopen
/// snd_pcm_open() mode for IEC61937, whose words must reach the link unchanged: a plug PCM would convert or downmix
/// them, softvol scale them.
constexpr int AUDIO_ALSA_OPEN_EXACT =
    SND_PCM_NO_AUTO_RESAMPLE | SND_PCM_NO_AUTO_CHANNELS | SND_PCM_NO_AUTO_FORMAT | SND_PCM_NO_SOFTVOL;
/// Ring room Action() waits for, unlocked, before each packet; covers the usual write (E-AC-3 32 ms, FLAC 93 ms).
constexpr int AUDIO_ALSA_WRITE_ROOM_MS = 200;
static_assert(AUDIO_ALSA_START_MS < AUDIO_ALSA_BUFFER_MS, "the ring must hold the start cushion plus write headroom");
static_assert(AUDIO_ALSA_START_MS + AUDIO_ALSA_WRITE_ROOM_MS <= AUDIO_ALSA_BUFFER_MS,
              "a ring at the start cushion must not wait for room");
/// Recovery cascades without a decoded frame before the PES feed must detect the codec again. Each is
/// AUDIO_DECODER_ERROR_LIMIT failures, so 150 packets yielded nothing: a wrong codec, not a discontinuity.
constexpr int AUDIO_CASCADE_RECOVERY_LIMIT = 3;
/// Age at which GetClock() gives up on a clock without writes (channel switch, dead device): video freeruns instead of
/// following a frozen clock.
constexpr uint64_t AUDIO_CLOCK_STALE_MS = 1000;
constexpr int AUDIO_DECODER_ERROR_LIMIT = 50; ///< Consecutive send failures before flush + parser reset
/// Minimum interval between decode-error log lines.
constexpr int AUDIO_DECODER_ERROR_LOG_MS = 2000;
/// Send errors not logged after a decoder (re)init or flush: the parser's first frames may be garbage.
constexpr int AUDIO_DECODER_GRACE_PACKETS = 3;
/// Consecutive coreless DTS-HD units before passthrough gives up; a single one may be a stray extension after a seek.
constexpr int AUDIO_DTS_CORELESS_LIMIT = 2;
/// TrueHD access units (1/1200 s at 48 kHz) per ~32 ms AC-3 packet, the unit of the audio.h queue limits.
constexpr size_t AUDIO_QUEUE_TRUEHD_SCALE = 38;
/// Carrier frames of one TrueHD access unit (40 samples, 4 frames each) on either HBR carrier.
constexpr int64_t AUDIO_TRUEHD_UNIT_FRAMES = 160;

// --- Stream-start trace ---
// Milestones of cAudioProcessor::startTrace (StreamStartTrace in common.h).
constexpr uint32_t TRACE_FIRST_WRITE = 1U << 0; ///< First ALSA write after the switch
constexpr uint32_t TRACE_DAC_RUNNING = 1U << 1; ///< The ring crossed the start threshold: audible, clock anchored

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
        CloseDevice(); // another device: the processing thread stays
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
    // After the flag writes: a stale stopping=true from a prior Shutdown() would end Action() at once.
    Start();
    return true;
}

[[nodiscard]] auto cAudioProcessor::IsInitialized() const noexcept -> bool {
    return initialized.load(std::memory_order_relaxed);
}

auto cAudioProcessor::Shutdown() -> void {
    // Every caller closes the device, not only the first: after a fatal ALSA error the worker has set stopping itself.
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

namespace {

/// snd_pcm_prepare() outside a display modeset (HdmiModesetMutex()).
[[nodiscard]] auto PreparePcm(snd_pcm_t *handle) -> int {
    const cMutexLock lock(&HdmiModesetMutex());
    return snd_pcm_prepare(handle);
}

/// Empties the ring and prepares the device for new data.
auto DropAndPreparePcm(snd_pcm_t *handle) -> void {
    (void)snd_pcm_drop(handle);
    (void)PreparePcm(handle);
}

/// True for decoders that need the container's stream parameters (OpenDecoder()): raw PCM carries neither layout nor
/// rate, and one without AV_CODEC_CAP_CHANNEL_CONF (WMA, ADPCM, APE) takes layout and framing from the container.
[[nodiscard]] auto NeedsContainerLayout(AVCodecID codecId) -> bool {
    if (codecId >= AV_CODEC_ID_PCM_S16LE && codecId < AV_CODEC_ID_ADPCM_IMA_QT) {
        return true;
    }
    const AVCodec *codec = avcodec_find_decoder(codecId);
    return codec != nullptr && (codec->capabilities & AV_CODEC_CAP_CHANNEL_CONF) == 0;
}

/// IEC61937 carrier for @p params. Only with @p withDtsHd and an HD profile DTS sends more than its core: Master Audio
/// (up to 24.5 Mbit/s) needs the 8-channel HBR carrier, High Resolution (up to 6 Mbit/s) the stereo 192 kHz one.
[[nodiscard]] constexpr auto PassthroughCarrierFor(const AudioStreamParams &params, bool withDtsHd) noexcept
    -> PassthroughCarrier {
    const unsigned streamRate = params.sampleRate > 0 ? static_cast<unsigned>(params.sampleRate) : 48000U;
    // The 44.1 kHz family uses the 176.4 kHz carriers, every other rate the 192 kHz ones.
    const unsigned hbrRate = streamRate % 44100 == 0 ? 176400U : 192000U;
    switch (params.codecId) {
        case AV_CODEC_ID_TRUEHD:
            // A 61440-byte MAT frame (24 access units) plays in real time only on 8 channels.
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
            // The core stays at 48 kHz (44.1) even when the stream decodes at 96 or 192 kHz (X96, XLL).
            return {.rate = std::min(streamRate, hbrRate / 4)};
        case AV_CODEC_ID_EAC3:
        case AV_CODEC_ID_AC4:
        case AV_CODEC_ID_MPEGH_3D_AUDIO:
            // IEC61937 carries E-AC-3, AC-4 and MPEG-H at 4x the stream rate.
            return {.rate = streamRate * 4};
        default:
            return {.rate = streamRate}; // AC-3
    }
}

} // namespace

[[nodiscard]] auto cAudioProcessor::ApplyStreamParams(const AudioStreamParams &params) -> bool {
    if (params.sampleRate <= 0 || params.channels <= 0) [[unlikely]] {
        esyslog("vaapivideo/audio: invalid stream parameters");
        return false;
    }

    const cMutexLock lock(mutex.get());

    if (!initialized.load(std::memory_order_relaxed)) [[unlikely]] {
        return false; // after a fatal ALSA error the worker is gone: a reopened device would only stay silent
    }

    // First, so WantsPassthrough() and the fast path below see the current ELD.
    ProbeSinkCaps();

    const bool wantsPassthrough = WantsPassthrough(params);
    const bool currentlyPassthrough = alsaPassthroughActive.load(std::memory_order_relaxed);

    // Against the owned copy: the previous caller's buffer may be gone.
    const auto storedSize = static_cast<int>(storedExtradata.size());
    bool extradataMatches = storedSize == params.extradataSize;
    if (extradataMatches && params.extradataSize > 0) {
        extradataMatches = params.extradata != nullptr && std::memcmp(storedExtradata.data(), params.extradata,
                                                                      static_cast<size_t>(params.extradataSize)) == 0;
    }
    // parserCtx does not count: PCM has none.
    const bool hasActivePipeline = alsaHandle != nullptr && decoder != nullptr;
    // Such a decoder keeps the format it was opened with, so another one needs a new decoder even when codec and ALSA
    // geometry stay (5.1 after stereo on a stereo sink). The codec lookup comes last, as live TV gets here often.
    const bool containerFormatChanged =
        (streamParams.channels != params.channels || streamParams.channelMask != params.channelMask ||
         streamParams.sampleRate != params.sampleRate || streamParams.blockAlign != params.blockAlign ||
         streamParams.bitsPerCodedSample != params.bitsPerCodedSample || streamParams.bitRate != params.bitRate) &&
        NeedsContainerLayout(params.codecId);
    // An ELD that arrives late (AVR woke up) can change the PCM format of an unchanged stream.
    const bool pcmFormatStale = !wantsPassthrough && !currentlyPassthrough && alsaHandle != nullptr &&
                                WantsS32Pcm(alsaChannels.load(std::memory_order_relaxed)) !=
                                    (alsaFormat.load(std::memory_order_relaxed) == SND_PCM_FORMAT_S32_LE);

    // Fast path: nothing changed. The passthrough decision may differ for the same stream (setup menu), and without
    // hasActivePipeline a failed open would report success.
    if (streamParams.codecId == params.codecId && streamParams.profile == params.profile &&
        streamParams.sampleRate == params.sampleRate && streamParams.channels == params.channels && extradataMatches &&
        !containerFormatChanged && wantsPassthrough == currentlyPassthrough && !pcmFormatStale && hasActivePipeline) {
        // OpenDecoder() is skipped, so clear the recovery evidence here: a leftover redetect flag would fire.
        cascadeRecoveryCount.store(0, std::memory_order_relaxed);
        codecRedetectPending.store(false, std::memory_order_relaxed);
        return true;
    }

    // PassthroughMode::On ignores the ELD by design; the log explains a silent receiver.
    if (wantsPassthrough && vaapiConfig.passthroughMode.load(std::memory_order_relaxed) == PassthroughMode::On &&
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

    // The producer's hint; DecodeToPcm() stores the true layout.
    inputChannels.store(params.channels, std::memory_order_relaxed);

    // A missing decoder alone (first OpenCodec() after Initialize()) needs no ALSA reopen: the branch below builds it.
    const unsigned currentAlsaRate = alsaSampleRate.load(std::memory_order_relaxed);
    const unsigned currentAlsaChannels = alsaChannels.load(std::memory_order_relaxed);
    // The geometry tells every carrier apart, DTS core from DTS-HD included. For PCM the output count matters: 5.1
    // mixed down to stereo is no change on a 2ch handle.
    const PassthroughCarrier carrier = PassthroughCarrierFor(params, sinkCaps.dtshd);
    const unsigned targetRate = wantsPassthrough ? carrier.rate : static_cast<unsigned>(params.sampleRate);
    const unsigned targetChannels = wantsPassthrough ? carrier.channels : SelectOutputChannels(params.channels);
    // The muxer is bound to its codec: a swap on the same carrier (AC-3 to DTS at 48 kHz 2ch) needs the reopen too, or
    // every burst fails to wrap.
    const bool needsReconfig = alsaHandle == nullptr || currentlyPassthrough != wantsPassthrough ||
                               targetRate != currentAlsaRate || targetChannels != currentAlsaChannels ||
                               pcmFormatStale || (wantsPassthrough && decoderConfigChanged);

    // Before the teardown: Action() may hold a packet of the old codec era, which must not reach the new decoder. Not
    // every caller ran Clear() first.
    if (needsReconfig || decoderConfigChanged) {
        // A channel reopen the old era asked for would run against the new stream.
        channelChangePending.store(false, std::memory_order_release);
        clearGen.fetch_add(1, std::memory_order_release);
    }

    if (needsReconfig) {
        if (oldCodecId != AV_CODEC_ID_NONE && !currentlyPassthrough) {
            CloseDecoder();
        }
        ResetPlaybackClock(); // the reopen drops the ring the clock was measured on

        if (!OpenAlsaDevice()) {
            esyslog("vaapivideo/audio: failed to reopen the device for the new stream");
            return false;
        }
        OpenDecoder();
        return alsaHandle != nullptr && decoder != nullptr;
    }

    if (decoderConfigChanged || !hasActivePipeline) {
        // Same ALSA geometry, but no fitting decoder. Without the drop GetClock() counts the previous codec's samples.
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
    return IsPassthroughCapable(codecId); // STREAM_AUDIO_PASSTHROUGH_TABLE
}

[[nodiscard]] auto cAudioProcessor::IsSupportedBySink(AVCodecID codecId) const -> bool {
    // True for the DTS core on a DTS-HD sink too; PassthroughCarrierFor() decides whether the HD extension goes along.
    return sinkCaps.Supports(codecId);
}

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

[[nodiscard]] auto cAudioProcessor::SelectOutputChannels(int inChannels) const noexcept -> unsigned {
    const auto in = static_cast<unsigned>(inChannels > 0 ? inChannels : 2);
    const unsigned ceiling = pcmChannelCeiling.load(std::memory_order_relaxed);

    // To an HDMI layout, capped by `in` (downmix only) and by `ceiling`, the width the device has proven to open.
    const auto snap = [in, ceiling](unsigned cap) -> unsigned {
        const unsigned targetChannels = std::min({cap, in, ceiling});
        if (targetChannels >= 8) {
            return 8; // 7.1
        }
        if (targetChannels >= 6) {
            return 6; // 5.1
        }
        return 2; // stereo, also for the odd 3 to 5
    };

    switch (vaapiConfig.pcmChannelMode.load(std::memory_order_relaxed)) {
        case PcmChannelMode::Stereo:
            return 2;
        case PcmChannelMode::Multichannel:
            // The user's override: without an ELD trust the stream's own layout.
            return snap(sinkHasEld.load(std::memory_order_relaxed) ? sinkMaxPcmChannels.load(std::memory_order_relaxed)
                                                                   : 8U);
        case PcmChannelMode::Auto:
            break;
    }
    // More than stereo only if the ELD advertises it.
    return snap(sinkHasEld.load(std::memory_order_relaxed) ? sinkMaxPcmChannels.load(std::memory_order_relaxed) : 2U);
}

[[nodiscard]] auto cAudioProcessor::WantsPassthrough(const AudioStreamParams &params) const -> bool {
    // DTS Express has no core, around which the spdif muxer frames DTS: every burst would fail.
    if (params.codecId == AV_CODEC_ID_DTS && params.profile == AV_PROFILE_DTS_EXPRESS) {
        return false;
    }
    // Codecs that cannot be wrapped (AAC, MP2) fail both tests below.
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
    // An HDMI sink without a valid ELD is unknown (asleep, mid-modeset) and its driver then accepts anything: S16 until
    // the ELD arrives. A device without an ELD control (analog, USB) enforces its own sizes. Per sink, not per stream:
    // S32 costs 16-bit sources nothing, keeps float decoders and volume scaling precise, and saves reopens.
    if (pcmS32Refused) {
        return false;
    }
    return sinkCaps.hasEld ? channels <= sinkCaps.pcmWideChannels : sinkEldAbsent;
}

// ============================================================================
// === PACKET FEED ===
// ============================================================================

auto cAudioProcessor::EnqueueData(const uint8_t *data, size_t size, int64_t pts) -> void {
    if (!data || size == 0) [[unlikely]] {
        return;
    }

    const cMutexLock lock(mutex.get());

    if (!decoder) [[unlikely]] {
        return;
    }

    // Recovery handed over by DecodeToPcm() (parserNeedsReset): the old parser's packets go, queued or in flight.
    if (parserNeedsReset.exchange(false, std::memory_order_acquire)) {
        dsyslog("vaapivideo/audio: cascade recovery -- recreating parser for %s",
                avcodec_get_name(streamParams.codecId));
        RecreateParser();
        ClearPacketQueue();
        clearGen.fetch_add(1, std::memory_order_release);
        // Without a decoded frame in between, the opened codec is wrong, which no parser reset fixes. Stop parsing: the
        // next PlayAudio() takes the verdict first.
        if (cascadeRecoveryCount.fetch_add(1, std::memory_order_relaxed) + 1 >= AUDIO_CASCADE_RECOVERY_LIMIT) {
            dsyslog("vaapivideo/audio: %d recovery cascades without a decoded frame -- requesting codec re-detection",
                    AUDIO_CASCADE_RECOVERY_LIMIT);
            cascadeRecoveryCount.store(0, std::memory_order_relaxed);
            codecRedetectPending.store(true, std::memory_order_release);
            return;
        }
    }

    if (!parserCtx) {
        // PCM: a payload is whole samples, so it is one packet.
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
        pts = AV_NOPTS_VALUE; // only the first unit of a PES payload has the PTS

        if (parsedSize > 0 && parsedData) {
            AVPacket packet{};
            packet.data = parsedData;
            packet.size = parsedSize;
            packet.pts = parserCtx->pts;
            packet.dts = parserCtx->dts;
            (void)EnqueuePacket(&packet);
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
        // Not `mutex`, which the audio thread holds across its blocking ALSA write: on the mediaplayer's single demux
        // cursor a blocked enqueue would stall video reads too.
        const cMutexLock lock(queueMutex.get());

        if (packetQueue.size() >= AUDIO_QUEUE_CAPACITY * queueLimitScale) [[unlikely]] {
            if (lastQueueWarn.Elapsed() > 500) {
                // Depth only: streamParams needs `mutex`.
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
    clearGen.fetch_add(1, std::memory_order_release);
    {
        // One critical section: a packet EnqueuePacket() queued in between would stay queued with queuedSinceClear
        // reset, on which the decoder's no-clock hold relies.
        const cMutexLock queueLock(queueMutex.get());
        ClearPacketQueueLocked();
        drainRequested = false; // the cDevice::Drain() contract; DropOutput() keeps it
        queuedSinceClear.store(false, std::memory_order_relaxed);
        // Ends a pause too: a stop while paused (SetPlayMode() without Play()) must not leave the worker parked.
        outputHeld.store(false, std::memory_order_release);
        packetCondition.Broadcast();
    }
    // RecreateParser() below covers a pending reset.
    parserNeedsReset.store(false, std::memory_order_relaxed);
    // Failure evidence from before a seek or channel change does not count.
    cascadeRecoveryCount.store(0, std::memory_order_relaxed);
    codecRedetectPending.store(false, std::memory_order_relaxed);

    if (decoder && streamParams.codecId == AV_CODEC_ID_PCM_DVD) {
        // FFmpeg's pcm_dvd has no flush callback: a partial 20/24-bit sample group would survive the flush and
        // misalign every group after it.
        OpenDecoder();
    } else if (decoder) {
        needsFlush.store(true, std::memory_order_release);
    }

    RecreateParser();
}

auto cAudioProcessor::DropOutput() -> void {
    // Clear() without the clock reset, so the decoder stays paced. Audio from another timeline (FF/REW exit) trips the
    // >5 s PTS-jump guard in Action(), which resets the clock.
    const cMutexLock lock(mutex.get());
    if (alsaHandle) {
        DropAndPreparePcm(alsaHandle);
    }
    alsaErrorCount.store(0, std::memory_order_relaxed);
    DiscardPartialBurst(); // its units precede the dropped queue
    // pcmNextPts and playbackPts survive: without the flag GetPendingWorkSize() reads them as a draining tail.
    outputDropped.store(true, std::memory_order_release);
    clearGen.fetch_add(1, std::memory_order_release);
    ClearPacketQueue();
    {
        // Ends a pause: VDR enters slow motion from one without Play(), and a held worker would defer the EOS drain, so
        // DrainDevice() would never see the tail end.
        const cMutexLock queueLock(queueMutex.get());
        outputHeld.store(false, std::memory_order_release);
        packetCondition.Broadcast();
    }
}

auto cAudioProcessor::PauseOutput() -> void {
    // Ring and queue survive: if they were dropped, the first write after Play() would anchor ~1 s ahead and the
    // presenter cut that much video as stale. A packet in flight finishes first and FinishPacket() applies the pause:
    // written into a paused ring it would publish NOPTS over the pin, or stall into the write-error recovery.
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
        return; // no worker to consume it: the EOS depth would never reach 0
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
        // The worker may pop again and run a deferred EOS drain.
        const cMutexLock queueLock(queueMutex.get());
        eosTail = eosTail || drainRequested;
        outputHeld.store(false, std::memory_order_release);
        packetCondition.Broadcast();
    }
    // Lift the pin here, as no write follows at EOS. Extrapolation needs a running DAC: over a stopped ring (no
    // hardware pause, failed resume, trick) the clock reads NOPTS until audio restarts, except in the EOS tail, whose
    // video must stay paced.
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

auto cAudioProcessor::SetVolume(int newVolume) -> void {
    const int clampedVolume = std::clamp(newVolume, 0, 255);
    const int prevVolume = volume.exchange(clampedVolume, std::memory_order_relaxed);
    if (prevVolume != clampedVolume) {
        // Audible only after the ring's content (~AUDIO_ALSA_START_MS), as WriteToAlsa() applies it.
        const char *tag = "";
        if (clampedVolume == 0) {
            tag = " -- muted";
        } else if (prevVolume == 0) {
            tag = " -- unmuted";
        }
        dsyslog("vaapivideo/audio: SetVolume(%d)%s", clampedVolume, tag);
    }
}

// ============================================================================
// === CLOCK AND STATUS ===
// ============================================================================

[[nodiscard]] auto cAudioProcessor::GetBufferedMs() const noexcept -> int {
    // pcmNextPts is one past the last sample handed to ALSA, GetClock() is at the DAC. Both survive a drop of the ring.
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
    // Writes arrive in bursts, so extrapolate from the last published snapshot: the DAC plays in real time. When writes
    // stop (channel switch, codec swap), NOPTS after AUDIO_CLOCK_STALE_MS makes video freerun.
    //
    // Seqlock read of (playbackPts, lastClockUpdateMs, clockPaused): a lifted pin paired with the pause-time timestamp
    // would extrapolate across the pause. The acquire on the data loads is needed too: without it the compiler may sink
    // them past sequenceAfter and let a torn snapshot pass. No std::atomic_thread_fence instead, which TSAN does not
    // instrument (false race reports).
    uint64_t lastMs = 0;
    int64_t pts = AV_NOPTS_VALUE;
    bool pinned = false;
    while (true) {
        const uint32_t sequenceBefore = clockSequence.load(std::memory_order_acquire);
        if ((sequenceBefore & 1U) != 0U) {
            continue; // writer mid-update
        }
        lastMs = lastClockUpdateMs.load(std::memory_order_acquire);
        pts = playbackPts.load(std::memory_order_acquire);
        pinned = clockPaused.load(std::memory_order_acquire);

        const uint32_t sequenceAfter = clockSequence.load(std::memory_order_relaxed);
        if (sequenceBefore == sequenceAfter) {
            break;
        }
    }
    if (lastMs == 0 || pts == AV_NOPTS_VALUE) {
        return AV_NOPTS_VALUE; // no write since the reset: an expected freerun, not worth a log
    }
    if (pinned) {
        // Re-arm the stale log, or a long pause mutes a real stall later.
        clockStaleLogged.store(false, std::memory_order_relaxed);
        return pts;
    }
    const uint64_t nowMs = cTimeMs::Now();
    // Unsigned: a negative age (atomic race) wraps to a huge one, which reads as stale.
    const uint64_t ageMs = nowMs - lastMs;
    // After the EOS drain no write follows, yet the video tail past the last sample must stay paced: going stale, the
    // presenter would hold, then freerun.
    if (ageMs > AUDIO_CLOCK_STALE_MS && !eosClockHold.load(std::memory_order_acquire)) {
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
    // The queue is empty while Action() still hands a popped packet to ALSA.
    if (packetInFlight.load(std::memory_order_acquire)) {
        ++depth;
    }
    // Unplayed samples: the DAC clock is short of the end of the written PTS. Both survive a drop of the ring.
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

auto cAudioProcessor::ResetPlaybackClock() -> void {
    // lastClockUpdateMs == 0 means "no clock yet" to GetClock(); a NOPTS pcmNextPts makes the next write anchor anew.
    clockSequence.fetch_add(1, std::memory_order_acq_rel);
    playbackPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    lastClockUpdateMs.store(0, std::memory_order_relaxed);
    clockPaused.store(false, std::memory_order_relaxed);
    clockSequence.fetch_add(1, std::memory_order_release);
    outputDropped.store(false, std::memory_order_release);
    pcmNextPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    DiscardPartialBurst(); // a burst still filling belongs to the old timeline
    eosClockHold.store(false, std::memory_order_release);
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
        // (zapcache splice) would lock out Clear() and with it the next channel switch.
        for (int waits = 0; waits < AUDIO_ALSA_EAGAIN_WAIT_LIMIT && !stopping.load(std::memory_order_acquire) &&
                            GetBufferedMs() > AUDIO_ALSA_BUFFER_MS - AUDIO_ALSA_WRITE_ROOM_MS;
             ++waits) {
            cCondWait::SleepMs(AUDIO_ALSA_EAGAIN_WAIT_MS);
        }

        {
            // Not `mutex`: popping must not hold the producer behind the ALSA write.
            const cMutexLock lock(queueMutex.get());
            // A pause holds packets and an EOS drain alike.
            while ((outputHeld.load(std::memory_order_acquire) || (packetQueue.empty() && !drainRequested)) &&
                   !stopping.load(std::memory_order_acquire)) {
                packetCondition.TimedWait(*queueMutex, 100);
            }

            if (stopping.load(std::memory_order_acquire)) {
                break;
            }

            if (packetQueue.empty()) {
                drainNow = true; // PerformDrain() consumes the request, so a racing pause or Clear() still counts
            } else {
                packet.reset(packetQueue.front());
                packetQueue.pop();
            }
            approxQueueSize.store(packetQueue.size(), std::memory_order_relaxed);
            // Under queueMutex, so GetPendingWorkSize() never sees an empty queue and nothing in flight.
            packetInFlight.store(true, std::memory_order_release);
            passthrough = alsaPassthroughActive.load(std::memory_order_relaxed);
            // clearGen is bumped under `mutex`, so the paths below check it again there.
            generationAtDequeue = clearGen.load(std::memory_order_relaxed);
        }

        // A passthrough change reopens the output here, on the only consumer thread and before this packet, so that it
        // takes the new path. The queue survives, only the ring is lost. An EOS drain keeps its tail; a pause defers
        // the reopen.
        if (!drainNow && passthroughDirty.exchange(false, std::memory_order_acquire)) {
            ReevaluatePassthrough();
            passthrough = alsaPassthroughActive.load(std::memory_order_relaxed);
        }

        // Drop a stale-era packet before it touches pcmNextPts: its PTS would anchor the new timeline.
        if (clearGen.load(std::memory_order_acquire) != generationAtDequeue) {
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
            // Every pcmNextPts writer holds `mutex`, here across read, decision and store: outside it the store could
            // race ResetPlaybackClock() and leave a pre-jump value.
            const cMutexLock lock(mutex.get());
            // The era may have changed while waiting for `mutex`.
            if (clearGen.load(std::memory_order_acquire) != generationAtDequeue) {
                FinishPacket();
                continue;
            }
            const int64_t prevNextPts = pcmNextPts.load(std::memory_order_relaxed);
            if (prevNextPts != AV_NOPTS_VALUE) {
                const int64_t diff = (pts > prevNextPts) ? (pts - prevNextPts) : (prevNextPts - pts);
                if (diff > (int64_t{5} * PTSTICKS)) {
                    // A channel switch, seek or FF/REW exit: the ring belongs to the old timeline.
                    if (alsaHandle) {
                        DropAndPreparePcm(alsaHandle);
                    }
                    ResetPlaybackClock();
                }
            }
            if (!passthrough) { // passthrough keeps the end of the written bursts here
                pcmNextPts.store(pts, std::memory_order_relaxed);
            }
        }

        if (passthrough) {
            // CloseSpdifMuxer() would free spdifMuxCtx mid-write. cMutex is recursive, so WritePcmToAlsa() nests.
            const cMutexLock lock(mutex.get());
            if (clearGen.load(std::memory_order_acquire) != generationAtDequeue) {
                FinishPacket();
                continue;
            }
            WritePassthroughUnit(std::span(packet->data, static_cast<size_t>(packet->size)), pts, generationAtDequeue);
        } else {
            // The packet, not its payload: its side data trims the encoder delay and tail.
            (void)DecodeToPcm(packet.get(), generationAtDequeue);
            // Not inside DecodeToPcm(): the reopen takes `mutex`, which must not be waited for under decoderMutex.
            if (channelChangePending.exchange(false, std::memory_order_acquire)) {
                ReconfigurePcmOutput();
            }
        }
        FinishPacket();
    }

    hasExited.store(true, std::memory_order_release);
}

// ============================================================================
// === SINK CAPABILITIES ===
// ============================================================================

namespace {

/// ELD indices to scan: multi-port HDMI cards expose one ELD per physical port.
constexpr unsigned AUDIO_ELD_SCAN_LIMIT = 8;

/// Log text for the sink's ELD.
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
                       FormatSpeakers(caps.speakerAllocation));
}

} // namespace

auto cAudioProcessor::ProbeSinkCaps() -> void {
    if (sinkCapsCached && sinkCapsDevice == alsaDeviceName) {
        return;
    }

    sinkCaps = AudioSinkCaps{};
    // Defaults first: after a failed probe the decode thread must not trust the previous sink's ELD.
    sinkHasEld.store(false, std::memory_order_release);
    sinkMaxPcmChannels.store(sinkCaps.pcmMaxChannels, std::memory_order_release);
    sinkEldAbsent = false; // unknown until the control scan below
    const bool deviceNameChanged = sinkCapsDevice != alsaDeviceName;
    const int prevCardId = alsaCardId;
    sinkCapsDevice = alsaDeviceName;
    sinkCapsCached = true;
    if (deviceNameChanged) {
        // A failed re-probe of the same device (AVR asleep) keeps the IEC958 element: without it the next PCM open
        // could not clear the non-audio bit, and the sink would stay in IEC61937 mode.
        alsaCardId = -1;
        alsaIec958CtlDevice = 0;
        alsaIec958CtlIndex = UINT_MAX;
        alsaIec958CtlMatched = false;
        alsaIec958CtlMixer = false;
    }

    // Use the open handle when there is one: a second open of an exclusive HDMI PCM gets -EBUSY, so no re-probe would
    // ever succeed, and passthrough could not light up without a VDR restart.
    snd_pcm_t *probeHandle = nullptr;

    if (alsaHandle == nullptr) {
        // A fast device swap may still hold the PCM: wait 100, then 200 ms.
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
            sinkCapsCached = false; // transient: probe again next time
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
        sinkCapsCached = false; // probe again next time
        return;
    }

    const int cardId = snd_pcm_info_get_card(info);
    const int deviceId = static_cast<int>(snd_pcm_info_get_device(info));

    // A hotplug can renumber cards under an unchanged name ("hw:0,3" is an index): the cached control is void.
    if (!deviceNameChanged && prevCardId >= 0 && prevCardId != cardId) {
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
        sinkCapsCached = false; // probe again next time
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
        constexpr unsigned kEldFixedHeader = 20; ///< ELD fixed header, as ELD_HEADER_BYTES in caps.cpp
        if (eldSize < kEldFixedHeader) {
            continue; // empty while the sink is off or its link still trains
        }

        std::vector<uint8_t> eldBuffer(eldSize);
        for (unsigned i = 0; i < eldSize; ++i) {
            eldBuffer.at(i) = static_cast<uint8_t>(snd_ctl_elem_value_get_byte(elemValue, i));
        }

        // data() + size(), as IntelliSense misparses span's range constructor.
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
        // The receiver is often just off or asleep: probing again on the next call finds the ELD without a VDR restart.
        sinkCapsCached = false;
    }

    // For the decode thread: sinkCaps itself needs `mutex`.
    sinkHasEld.store(sinkCaps.hasEld, std::memory_order_release);
    sinkMaxPcmChannels.store(sinkCaps.pcmMaxChannels, std::memory_order_release);

    ResolveIec958Control(ctl.get(), deviceId);

    // Once per verdict: without an ELD every open probes again, each seek included.
    std::string report;
    if (sinkCaps.hasEld) {
        report = std::format("sink capabilities on '{}' -- {}", alsaDeviceName, SinkCapsLabel(sinkCaps));
    } else if (sinkEldAbsent) {
        report = std::format("no sink capabilities on '{}' -- the device has no ELD, passthrough 'auto' uses PCM",
                             alsaDeviceName);
    } else {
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

// ============================================================================
// === IEC958 CONTROL ===
// ============================================================================

[[nodiscard]] auto cAudioProcessor::AccessIec958NonAudio(std::optional<bool> enable) const -> std::optional<bool> {
    if (alsaCardId < 0 || alsaIec958CtlIndex == UINT_MAX) {
        return std::nullopt; // never probed, or no IEC958 control (such as ALSA `default` via dmix)
    }

    // No std::format: the noexcept destructor gets here (CloseDevice()), and it can throw bad_alloc.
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

    snd_ctl_elem_value_t *elemValue = nullptr;
    snd_ctl_elem_value_alloca(&elemValue);
    snd_ctl_elem_value_set_id(elemValue, id);

    if (const int err = snd_ctl_elem_read(ctl, elemValue); err < 0) {
        dsyslog("vaapivideo/audio: failed to read the IEC958 control of 'hw:%d' at index %u: %s", alsaCardId,
                alsaIec958CtlIndex, snd_strerror(err));
        return std::nullopt;
    }
    snd_aes_iec958_t status{};
    snd_ctl_elem_value_get_iec958(elemValue, &status);
    const unsigned char aes0 = status.status[0];
    const bool nonAudio = (aes0 & IEC958_AES0_NONAUDIO) != 0;
    if (!enable) {
        return nonAudio;
    }

    // Always write: the kernel's cached value drifts from the link across AVR power cycles, hotplug and other writers.
    // Log only a change, as every device open gets here.
    const auto newAes0 = *enable ? static_cast<unsigned char>(aes0 | IEC958_AES0_NONAUDIO)
                                 : static_cast<unsigned char>(aes0 & ~IEC958_AES0_NONAUDIO);
    status.status[0] = newAes0;
    snd_ctl_elem_value_set_iec958(elemValue, &status);
    if (const int err = snd_ctl_elem_write(ctl, elemValue); err < 0) {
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

namespace {

/// Element name of the consumer channel-status word, the same in every ALSA driver.
constexpr const char *AUDIO_IEC958_CTL_NAME = "IEC958 Playback Default";
/// Control indices to scan; no consumer card has 16 digital converters.
constexpr unsigned AUDIO_IEC958_CTL_SCAN_LIMIT = 16;

/// True if the card has control @p name at @p device / @p index.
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

/// True if a PCM's name marks a digital output, for cards without an ELD control.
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

/// Position of @p deviceId among the card's digital playback PCMs; UINT_MAX if it is none. snd_hda_intel numbers its
/// "IEC958 Playback Default" controls card-wide in PCM-device order (hda_codec.c find_empty_mixer_ctl_idx()), so this
/// is the control index of the pin.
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
            continue; // no playback stream
        }
        // An ELD proves an HDMI/DP pin whatever the PCM's name says. Scan every index ProbeSinkCaps() reads: a pin
        // missed here would shift the ordinals after it and arm the wrong port's control.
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

} // namespace

auto cAudioProcessor::FillIec958CtlId(snd_ctl_elem_id_t *id) const noexcept -> void {
    snd_ctl_elem_id_set_interface(id, alsaIec958CtlMixer ? SND_CTL_ELEM_IFACE_MIXER : SND_CTL_ELEM_IFACE_PCM);
    snd_ctl_elem_id_set_name(id, AUDIO_IEC958_CTL_NAME);
    snd_ctl_elem_id_set_device(id, alsaIec958CtlDevice);
    snd_ctl_elem_id_set_index(id, alsaIec958CtlIndex);
}

auto cAudioProcessor::ResolveIec958Control(snd_ctl_t *ctl, int deviceId) -> void {
    // Published only on success: a transient miss on a re-probe must not disarm a control in use.
    bool mixer = false;
    unsigned device = 0;
    unsigned index = UINT_MAX;

    // 1. Drivers that key the channel status by PCM device (USB, cards with a single digital output).
    for (unsigned i = 0; i < AUDIO_IEC958_CTL_SCAN_LIMIT && index == UINT_MAX; ++i) {
        if (HasCtlElem(ctl, SND_CTL_ELEM_IFACE_PCM, AUDIO_IEC958_CTL_NAME, static_cast<unsigned>(deviceId), i)) {
            device = static_cast<unsigned>(deviceId);
            index = i;
        }
    }

    // 2. snd_hda_intel (HDMI/DP): iface=MIXER, no device field, indexed in PCM-device order. Index 0 can be another
    //    port's pin.
    if (index == UINT_MAX) {
        if (const unsigned ordinal = FindDigitalPcmOrdinal(ctl, deviceId);
            ordinal != UINT_MAX && HasCtlElem(ctl, SND_CTL_ELEM_IFACE_MIXER, AUDIO_IEC958_CTL_NAME, 0, ordinal)) {
            index = ordinal;
            mixer = true;
        }
    }

    // 3. The card's only such control, whatever the scheme; as it may serve another output, it does not allow HBR
    //    (ConfigurePassthrough()).
    const bool matched = index != UINT_MAX;
    unsigned candidates = 0;
    if (index == UINT_MAX) {
        bool onlyMixer = false;
        unsigned onlyIndex = 0;
        for (const bool wantsMixer : {false, true}) {
            const auto iface = wantsMixer ? SND_CTL_ELEM_IFACE_MIXER : SND_CTL_ELEM_IFACE_PCM;
            for (unsigned i = 0; i < AUDIO_IEC958_CTL_SCAN_LIMIT; ++i) {
                if (HasCtlElem(ctl, iface, AUDIO_IEC958_CTL_NAME, 0, i)) {
                    onlyMixer = wantsMixer;
                    onlyIndex = i;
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
            return; // keep the element resolved earlier for this sink
        }
        // No control (dmix `default`) or several, none tied to this device: a guess could arm the wrong port.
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
    if (!unchanged) { // re-probes of an ELD-less sink get here repeatedly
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
    // Beside the worker on a device swap (Initialize()): it finds no decoder until the next OpenCodec().
    const cMutexLock lock(mutex.get());

    {
        // First: a worker parked in WritePcmToAlsa() would otherwise go on with the freed decoder.
        const cMutexLock queueLock(queueMutex.get());
        clearGen.fetch_add(1, std::memory_order_release);
        ClearPacketQueueLocked();
    }
    CloseSpdifMuxer();
    CloseDecoder();
    CloseAlsaHandle(alsaHandle);

    alsaErrorCount.store(0, std::memory_order_relaxed);
    ResetPlaybackClock();
    parserNeedsReset.store(false, std::memory_order_relaxed); // CloseDecoder() destroyed the parser
    cascadeRecoveryCount.store(0, std::memory_order_relaxed); // wrong-codec evidence is void
    codecRedetectPending.store(false, std::memory_order_relaxed);
    alsaPassthroughActive.store(false, std::memory_order_release);
    alsaFormat.store(SND_PCM_FORMAT_UNKNOWN, std::memory_order_relaxed);
    alsaFrameBytes.store(0, std::memory_order_release);
    alsaChannels.store(0, std::memory_order_relaxed);
    alsaSampleRate.store(0, std::memory_order_relaxed);
    channelChangePending.store(false, std::memory_order_relaxed);
    pcmChannelCeiling.store(8, std::memory_order_relaxed); // another device may take the full width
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

    // The strict set_rate gets the exact rate or fails, so it needs no check afterward.
    unsigned actualRate = rate;
    if (const int err = allowResample ? snd_pcm_hw_params_set_rate_near(handle, hwParams, &actualRate, nullptr)
                                      : snd_pcm_hw_params_set_rate(handle, hwParams, actualRate, 0);
        err < 0) {
        dsyslog("vaapivideo/audio: %uHz sample rate not supported: %s", rate, snd_strerror(err));
        return false;
    }

    // The period is also the avail_min wake-up of a full-ring wait; 25 ms keep the interrupt load low.
    auto bufferSize = static_cast<snd_pcm_uframes_t>(static_cast<uint64_t>(actualRate) * AUDIO_ALSA_BUFFER_MS / 1000);
    auto periodSize = static_cast<snd_pcm_uframes_t>(actualRate / 40);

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

    // Capped at 3/4 of the granted ring: if the device rounded it down, the threshold must stay reachable.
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

    // What the device granted: the set_*_near() calls may round.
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

    // Decoded PCM (allowResample) above stereo only: IEC61937 words stay in wire order.
    channelReorder.store(0, std::memory_order_release);
    if (allowResample && configuredChannels > 2) {
        ProbeChannelOrder(handle, configuredChannels);
    }

    return true;
}

[[nodiscard]] auto cAudioProcessor::ConfigurePassthrough(snd_pcm_t *handle, const PassthroughCarrier &carrier) -> bool {
    // The kernel enables HBR only for a non-audio stream. Without that bit (no control, another output's, a failed
    // write, an ALSA hook rewriting it) the bursts go out as 8ch LPCM, full-scale noise. On a stereo carrier sinks find
    // the IEC61937 preamble.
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
    // Up front, so that no early return leaves WriteToAlsa() treating the next data as IEC61937.
    alsaPassthroughActive.store(false, std::memory_order_release);

    CloseSpdifMuxer();

    // A failed open leaves the non-audio bit alone: on -EBUSY another process owns the device, and clearing the
    // card-wide control would break its passthrough.
    const bool wantsPassthrough = allowPassthrough && WantsPassthrough(streamParams);
    snd_pcm_t *handle = nullptr;
    // Each attempt takes a fresh handle: a failed configuration leaves the old one unusable.
    if (wantsPassthrough) {
        PassthroughCarrier carrier = PassthroughCarrierFor(streamParams, sinkCaps.dtshd);
        bool opened = ReopenAlsaHandle(handle, AUDIO_ALSA_OPEN_EXACT) && ConfigurePassthrough(handle, carrier);
        if (!opened && carrier.dtshdRate != 0) {
            // Every DTS-HD decoder plays the core, and its stereo carrier may open where the HD one does not.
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
    const unsigned pcmChannels = SelectOutputChannels(inputChannels.load(std::memory_order_relaxed));
    for (const unsigned channels : {pcmChannels, 2U}) {
        const bool wantsS32 = WantsS32Pcm(channels);
        for (const snd_pcm_format_t format : {SND_PCM_FORMAT_S32_LE, SND_PCM_FORMAT_S16_LE}) {
            if (format == SND_PCM_FORMAT_S32_LE && !wantsS32) {
                continue;
            }
            // S32 without format conversion: a plug PCM would take it for any device and cut it to 16 bits.
            if (!ReopenAlsaHandle(handle, format == SND_PCM_FORMAT_S32_LE ? SND_PCM_NO_AUTO_FORMAT : 0)) {
                return false;
            }
            SetIec958NonAudio(false);
            if (!ConfigureAlsaParams(handle, format, channels, streamRate, true)) {
                continue;
            }
            alsaHandle = handle;
            if (channels < pcmChannels) {
                // Pin what the device accepts, or the next decoded frame asks for more again: a reopen loop.
                pcmChannelCeiling.store(channels, std::memory_order_release);
            }
            // Pinned for the same reason.
            pcmS32Refused = pcmS32Refused || (wantsS32 && format == SND_PCM_FORMAT_S16_LE);
            isyslog("vaapivideo/audio: opened '%s' -- %s %uHz %uch %s", alsaDeviceName.c_str(),
                    wantsPassthrough ? "PCM fallback" : "PCM", alsaSampleRate.load(std::memory_order_relaxed), channels,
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

namespace {

/// FFmpeg channel of an ALSA chmap position in the 2.0, 5.1 and 7.1 layouts; AV_CHAN_NONE for any other, so the caller
/// does not reorder on a guess.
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

auto cAudioProcessor::ProbeChannelOrder(snd_pcm_t *handle, unsigned channels) -> void {
    channelReorder.store(0, std::memory_order_release); // identity until the device's order is known
    if (handle == nullptr || channels < 2 || channels > 8) {
        return;
    }

    // Software mixers such as `default` may return NULL: an unknown order.
    snd_pcm_chmap_t *rawMap = snd_pcm_get_chmap(handle);
    if (rawMap == nullptr) {
        dsyslog("vaapivideo/audio: snd_pcm_get_chmap unavailable -- using swr's channel order");
        return;
    }
    // Copied out and freed at once, so no early return owes a free. pos[] has exactly mapChannels entries.
    const unsigned mapChannels = rawMap->channels;
    std::array<unsigned, 8> pos{};
    for (unsigned i = 0; i < mapChannels && i < pos.size(); ++i) {
        pos.at(i) = rawMap->pos[i];
    }
    std::free(rawMap); // NOLINT(cppcoreguidelines-no-malloc): free() is the documented release
    if (mapChannels != channels) {
        return;
    }

    // Per device slot, the index of the swr channel (FFmpeg's default order) that feeds it.
    AVChannelLayout swrOrder{};
    av_channel_layout_default(&swrOrder, static_cast<int>(channels));
    uint64_t packed = channels & 0xFU;
    bool identity = true;
    for (unsigned slot = 0; slot < channels; ++slot) {
        const AVChannel ch = AlsaToAvChannel(pos.at(slot));
        const int src = (ch != AV_CHAN_NONE) ? av_channel_layout_index_from_channel(&swrOrder, ch) : -1;
        if (src < 0) {
            av_channel_layout_uninit(&swrOrder);
            return; // unknown position: keep swr's order rather than risk a wrong permutation
        }
        packed |= static_cast<uint64_t>(src & 0xF) << (4U * (slot + 1U));
        identity = identity && std::cmp_equal(src, slot);
    }
    av_channel_layout_uninit(&swrOrder);

    if (identity) {
        return; // typical for raw hw:
    }
    channelReorder.store(packed, std::memory_order_release);
    dsyslog("vaapivideo/audio: %uch device channel order differs from swr's -- remapping", channels);
}

auto cAudioProcessor::ReconfigurePcmOutput() -> void {
    const cMutexLock lock(mutex.get());

    // A passthrough carrier depends on stream and sink only.
    if (alsaPassthroughActive.load(std::memory_order_relaxed) || alsaHandle == nullptr) {
        return;
    }

    const unsigned targetChannels = SelectOutputChannels(inputChannels.load(std::memory_order_relaxed));
    if (targetChannels == alsaChannels.load(std::memory_order_relaxed)) {
        return; // the mode flipped back, or a producer's reopen came first
    }

    isyslog("vaapivideo/audio: switching PCM output to %uch -- decoded input is %dch", targetChannels,
            inputChannels.load(std::memory_order_relaxed));

    // No clearGen bump: the queued packets belong to this stream.
    ResetResampler(); // the next frame rebuilds it
    ResetPlaybackClock();
    // PCM only: passthrough has already failed for this stream.
    if (!OpenAlsaDevice(false)) {
        esyslog("vaapivideo/audio: failed to reopen the device at %uch", targetChannels);
    }
}

auto cAudioProcessor::ReevaluatePassthrough() -> void {
    const cMutexLock lock(mutex.get());
    if (alsaHandle == nullptr || streamParams.codecId == AV_CODEC_ID_NONE) {
        return; // the next open reads the mode anyway
    }
    ProbeSinkCaps(); // retries an ELD read that failed at the open (AVR asleep)
    const bool wantsPassthrough = WantsPassthrough(streamParams);
    if (wantsPassthrough == alsaPassthroughActive.load(std::memory_order_relaxed)) {
        return;
    }

    isyslog("vaapivideo/audio: passthrough mode %s -- reopening %s as %s",
            PassthroughModeName(vaapiConfig.passthroughMode.load(std::memory_order_relaxed)),
            avcodec_get_name(streamParams.codecId), wantsPassthrough ? "passthrough" : "PCM");

    // As in ReconfigurePcmOutput(), no clearGen bump. The decoder is open in both modes and needs no rebuild.
    ResetResampler();
    ResetPlaybackClock();
    if (!wantsPassthrough) {
        needsFlush.store(true, std::memory_order_release); // the decoder's history predates passthrough
    }
    if (!OpenAlsaDevice()) {
        esyslog("vaapivideo/audio: failed to reopen the device after the passthrough change");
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
// === PACKET QUEUE ===
// ============================================================================

auto cAudioProcessor::ClearPacketQueue() -> void {
    const cMutexLock lock(queueMutex.get());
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
    (void)EnqueuePacket(packet.get()); // refcounted: the queued clone shares the buffer
}

auto cAudioProcessor::FinishPacket() -> void {
    bool held = false;
    {
        const cMutexLock queueLock(queueMutex.get());
        packetInFlight.store(false, std::memory_order_release);
        held = outputHeld.load(std::memory_order_acquire);
    }
    if (held) [[unlikely]] {
        ApplyOutputPause(); // PauseOutput() came while this packet was in flight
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

[[nodiscard]] auto cAudioProcessor::DecodeToPcm(std::span<const uint8_t> data, int64_t pts, uint32_t expectedGen)
    -> bool {
    if (data.empty()) {
        return DecodeToPcm(nullptr, expectedGen);
    }
    const std::unique_ptr<AVPacket, FreeAVPacket> packet{av_packet_alloc()};
    if (!packet || av_new_packet(packet.get(), static_cast<int>(data.size())) < 0) [[unlikely]] {
        return false;
    }
    std::memcpy(packet->data, data.data(), data.size());
    packet->pts = pts;
    return DecodeToPcm(packet.get(), expectedGen);
}

[[nodiscard]] auto cAudioProcessor::DecodeToPcm(const AVPacket *packet, uint32_t expectedGen) -> bool {
    const cMutexLock decoderLock(&decoderMutex);
    if (!decoder || clearGen.load(std::memory_order_acquire) != expectedGen) {
        return false;
    }

    if (needsFlush.exchange(false, std::memory_order_acquire)) {
        FlushDecoderState();
    }

    const bool flush = packet == nullptr;
    int sendRet = avcodec_send_packet(decoder.get(), packet);
    if (flush && sendRet == AVERROR_EOF) {
        sendRet = 0; // already draining: still collect the tail below
    }

    if (sendRet < 0 && sendRet != AVERROR(EAGAIN)) [[unlikely]] {
        if (decoderGracePackets > 0) {
            --decoderGracePackets;
        } else if (lastDecodeErrorLog.Elapsed() > AUDIO_DECODER_ERROR_LOG_MS) {
            dsyslog("vaapivideo/audio: avcodec_send_packet failed: %s -- %d in a row", AvErr(sendRet).data(),
                    decodeErrorCount);
            lastDecodeErrorLog.Set();
        }

        ++decodeErrorCount;
        if (decodeErrorCount >= AUDIO_DECODER_ERROR_LIMIT) {
            dsyslog("vaapivideo/audio: %d consecutive decode failures -- flushing", decodeErrorCount);
            FlushDecoderState();
            // The producer's parser is stuck on a partial frame from a PES discontinuity and keeps producing garbage.
            parserNeedsReset.store(true, std::memory_order_release);
        }

        return true; // the decoder may recover on a later packet
    }

    decodeErrorCount = 0;

    const std::unique_ptr<AVFrame, FreeAVFrame> frame{av_frame_alloc()};
    if (!frame) {
        return false;
    }

    while (avcodec_receive_frame(decoder.get(), frame.get()) == 0) {
        // Only here: a wrong codec can accept packets without ever decoding one, which must still end in re-detection.
        cascadeRecoveryCount.store(0, std::memory_order_relaxed);
        if (frame->nb_samples <= 0) [[unlikely]] {
            av_frame_unref(frame.get());
            continue;
        }

        const auto frameFormat = static_cast<AVSampleFormat>(frame->format);
        const int frameChannels = frame->ch_layout.nb_channels;

        // The decoded layout is authoritative, the producer only guessed (stereo before the first AAC 5.1 frame).
        // Action() reopens, as `mutex` must not be waited for under decoderMutex; this frame is dropped.
        inputChannels.store(frameChannels, std::memory_order_relaxed);
        const unsigned outChannels = SelectOutputChannels(frameChannels);
        if (outChannels != alsaChannels.load(std::memory_order_relaxed)) {
            channelChangePending.store(true, std::memory_order_release);
            av_frame_unref(frame.get());
            return true;
        }

        // At the device rate, or 44.1 kHz radio would play fast on a 48 kHz device. A reopen may have changed the
        // format.
        const unsigned deviceRate = alsaSampleRate.load(std::memory_order_relaxed);
        const int outRate = deviceRate > 0 ? static_cast<int>(deviceRate) : frame->sample_rate;
        const AVSampleFormat outFormat =
            alsaFormat.load(std::memory_order_relaxed) == SND_PCM_FORMAT_S32_LE ? AV_SAMPLE_FMT_S32 : AV_SAMPLE_FMT_S16;

        // The whole layout, not the count: quad and 4.0 (or 5.1 and 6.0) mix to different speakers.
        if (swrCtx && (frameFormat != swrFormat || av_channel_layout_compare(&frame->ch_layout, &swrLayout) != 0 ||
                       std::cmp_not_equal(outChannels, swrOutChannels) || frame->sample_rate != swrInRate ||
                       outRate != swrOutRate || outFormat != swrOutFormat)) {
            ResetResampler();
        }

        if (!swrCtx) {
            AVChannelLayout outLayout{};
            av_channel_layout_default(&outLayout, static_cast<int>(outChannels));

            const int ret = swr_alloc_set_opts2(&swrCtx, &outLayout, outFormat, outRate, &frame->ch_layout, frameFormat,
                                                frame->sample_rate, 0, nullptr);

            if (ret < 0 || !swrCtx || swr_init(swrCtx) < 0) {
                esyslog("vaapivideo/audio: swr_alloc_set_opts2 failed for %dHz %dch %s -> %dHz %uch %s",
                        frame->sample_rate, frameChannels, av_get_sample_fmt_name(frameFormat), outRate, outChannels,
                        av_get_sample_fmt_name(outFormat));
                ResetResampler();
                return false;
            }

            swrFormat = frameFormat;
            if (av_channel_layout_copy(&swrLayout, &frame->ch_layout) < 0) [[unlikely]] {
                ResetResampler();
                return false;
            }
            swrInRate = frame->sample_rate;
            swrOutChannels = static_cast<int>(outChannels);
            swrOutFormat = outFormat;
            swrOutRate = outRate;
            dsyslog("vaapivideo/audio: decoded audio -- %dHz %dch %s, output %dHz %uch %s", frame->sample_rate,
                    frameChannels, av_get_sample_fmt_name(frameFormat), outRate, outChannels,
                    av_get_sample_fmt_name(outFormat));
        }

        const auto sampleBytes = static_cast<size_t>(av_get_bytes_per_sample(outFormat));
        const int estimatedOut = swr_get_out_samples(swrCtx, frame->nb_samples);
        const int maxOutSamples = std::max(estimatedOut, frame->nb_samples) + 128;
        std::vector<uint8_t> convertedBuffer(static_cast<size_t>(maxOutSamples) * outChannels * sampleBytes);

        const std::array<uint8_t *, 1> outPlanes{convertedBuffer.data()};
        // extended_data: a planar layout with more than eight channels has more planes than data[] holds.
        const int converted =
            swr_convert(swrCtx, outPlanes.data(), maxOutSamples, frame->extended_data, frame->nb_samples);

        if (converted < 0) [[unlikely]] {
            esyslog("vaapivideo/audio: swr_convert failed: %s", AvErr(converted).data());
            return false;
        }

        if (converted == 0) {
            // A resampler being primed returns 0, and WriteToAlsa() rejects an empty span.
            av_frame_unref(frame.get());
            continue;
        }

        // The loop can run for many ms, in which ApplyStreamParams() or Clear() may have ended this era.
        if (clearGen.load(std::memory_order_acquire) != expectedGen) [[unlikely]] {
            return true;
        }

        const bool writeOk = EmitConvertedPcm(std::span<uint8_t>(convertedBuffer), static_cast<unsigned>(converted),
                                              outChannels, sampleBytes, expectedGen);
        av_frame_unref(frame.get());

        if (!writeOk) {
            return false;
        }
    }

    if (flush) {
        // Only a NULL input releases the resampler's last samples.
        if (swrCtx && swrOutChannels > 0) {
            if (const int pendingOut = swr_get_out_samples(swrCtx, 0); pendingOut > 0) {
                const auto outChannels = static_cast<unsigned>(swrOutChannels);
                const auto sampleBytes = static_cast<size_t>(av_get_bytes_per_sample(swrOutFormat));
                std::vector<uint8_t> tail(static_cast<size_t>(pendingOut + 128) * outChannels * sampleBytes);
                const std::array<uint8_t *, 1> outPlanes{tail.data()};
                const int converted = swr_convert(swrCtx, outPlanes.data(), pendingOut + 128, nullptr, 0);
                if (converted > 0 && clearGen.load(std::memory_order_acquire) == expectedGen) {
                    (void)EmitConvertedPcm(std::span<uint8_t>(tail), static_cast<unsigned>(converted), outChannels,
                                           sampleBytes, expectedGen);
                }
            }
        }
        // EmitConvertedPcm() released decoderMutex: the decoder may be gone.
        if (clearGen.load(std::memory_order_acquire) != expectedGen) {
            return true;
        }
        // The codec is at EOF now, but data can follow without a Clear() (a growing recording).
        FlushDecoderState();
    }

    return true;
}

namespace {

/// PCM bytes as samples of type T (int16_t or int32_t, the device format), in place; vector storage is aligned for
/// both.
template <typename T> [[nodiscard]] auto PcmSamples(std::span<uint8_t> pcm) noexcept -> std::span<T> {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- the device format by contract
    return {reinterpret_cast<T *>(pcm.data()), pcm.size() / sizeof(T)};
}

/// Reorders each interleaved frame of @p outChannels samples: device slot s takes the sample at nibble s+1 of
/// channelReorder (@p packed).
template <typename T>
auto PermuteChannels(std::span<uint8_t> pcm, unsigned outChannels, uint64_t packed) noexcept -> void {
    const std::span<T> samples = PcmSamples<T>(pcm);
    std::array<T, 8> slotSamples{};
    for (size_t base = 0; base + outChannels <= samples.size(); base += outChannels) {
        for (unsigned slot = 0; slot < outChannels; ++slot) {
            slotSamples.at(slot) = samples[base + ((packed >> (4U * (slot + 1U))) & 0xFU)];
        }
        std::copy_n(slotSamples.begin(), outChannels, samples.begin() + static_cast<std::ptrdiff_t>(base));
    }
}

/// Scales every sample by @p volume / 255; 64-bit, as an S32 sample times 255 overflows.
template <typename T> auto ScaleSamples(std::span<uint8_t> pcm, int volume) noexcept -> void {
    for (T &sample : PcmSamples<T>(pcm)) {
        sample = static_cast<T>((int64_t{sample} * volume) / 255);
    }
}

} // namespace

[[nodiscard]] auto cAudioProcessor::EmitConvertedPcm(std::span<uint8_t> pcm, unsigned frames, unsigned outChannels,
                                                     size_t sampleBytes, uint32_t expectedGen) -> bool {
    // A reopen since the swr build (recovery, late ELD) may have changed the device frame: the samples would be noise.
    const size_t frameBytes = outChannels * sampleBytes;
    if (frameBytes != alsaFrameBytes.load(std::memory_order_relaxed)) [[unlikely]] {
        return false;
    }
    pcm = pcm.first(frames * frameBytes);
    // The count check skips an unset order (0) and one stored for another geometry by a concurrent reopen.
    if (const uint64_t packed = channelReorder.load(std::memory_order_acquire);
        (packed & 0xFU) == outChannels && outChannels > 2) {
        if (sampleBytes == sizeof(int32_t)) {
            PermuteChannels<int32_t>(pcm, outChannels, packed);
        } else {
            PermuteChannels<int16_t>(pcm, outChannels, packed);
        }
    }
    // Released for the write: a teardown holds `mutex` while it waits for decoderMutex, but bumps clearGen first
    // (checked below).
    decoderMutex.Unlock();
    const bool written = WritePcmToAlsa(pcm, pcmNextPts.load(std::memory_order_relaxed), frames, expectedGen);
    decoderMutex.Lock();
    return written && clearGen.load(std::memory_order_acquire) == expectedGen;
}

auto cAudioProcessor::FlushDecoderState() -> void {
    avcodec_flush_buffers(decoder.get());
    // Its delay line would leak samples from before a seek.
    ResetResampler();
    decodeErrorCount = 0;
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

    // The packets' 90 kHz timestamps; libavcodec needs the unit to trim skip samples (encoder delay, end padding).
    ctx->pkt_timebase = AVRational{.num = 1, .den = 90000};
    // Packed instead of planar where a decoder offers both (FLAC up to 16 bits); no decoder drops bits for it.
    ctx->request_sample_fmt = AV_SAMPLE_FMT_S16;
    ctx->sample_rate = std::max(streamParams.sampleRate, 0);
    // Turns on the frame CRC check of AC-3, E-AC-3 and DTS, off by default: a frame damaged in reception is concealed
    // instead of decoded into a burst of noise.
    ctx->err_recognition = AV_EF_CAREFUL;

    // A preset ch_layout would mask the true one (AAC 5.1), so only decoders without in-band configuration get the
    // container's layout and framing.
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
        const size_t allocationSize = static_cast<size_t>(streamParams.extradataSize) + AV_INPUT_BUFFER_PADDING_SIZE;
        ctx->extradata = static_cast<uint8_t *>(av_malloc(allocationSize));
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

    // PCM has no parser: EnqueueData() then feeds each payload whole.
    parserCtx.reset(av_parser_init(streamParams.codecId));
    if (!parserCtx) {
        dsyslog("vaapivideo/audio: no parser for %s -- payloads are fed whole", avcodec_get_name(streamParams.codecId));
    } else {
        parserCodecCtx.reset(avcodec_alloc_context3(nullptr));
        if (!parserCodecCtx) [[unlikely]] {
            // Whole payloads are no fallback: one can end mid-frame, which only the parser reassembles.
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
    // Failure evidence against the previous codec is void.
    cascadeRecoveryCount.store(0, std::memory_order_relaxed);
    codecRedetectPending.store(false, std::memory_order_relaxed);
    // The codec's name, not the decoder's ("mp3float"), as in every other line. The channels are 0 until a frame header
    // carries the layout (DVB MP2, AAC).
    const bool passthroughOpen = alsaPassthroughActive.load(std::memory_order_relaxed);
    const int openChannels = ctx->ch_layout.nb_channels;
    const std::string channelLabel = openChannels > 0 ? std::format(" {}ch", openChannels) : std::string{};
    isyslog("vaapivideo/audio: opened %s decoder -- %s %dHz%s", avcodec_get_name(ctx->codec_id),
            passthroughOpen ? "passthrough" : "PCM", ctx->sample_rate, channelLabel.c_str());
}

auto cAudioProcessor::RecreateParser() -> void {
    av_parser_close(parserCtx.release()); // no flush API: close and init again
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
    spdifOutputBuffer.clear();
    burstPendingFrames = 0; // the partial burst went with the muxer
    burstStartPts = AV_NOPTS_VALUE;
    dtsCorelessUnits = 0;
}

auto cAudioProcessor::DiscardPartialBurst() -> void {
    burstPendingFrames = 0;
    burstStartPts = AV_NOPTS_VALUE;
    if (!spdifMuxFed) {
        return; // closed or fresh: a teardown calls this several times in a row
    }
    // Only TrueHD holds units back, the rest emit a burst per unit. Copied, as the reopen frees the parameters.
    const AVCodecParameters *const par = (*spdifMuxCtx->streams)->codecpar;
    const AVCodecID codecId = par->codec_id;
    const int sampleRate = par->sample_rate;
    if (codecId == AV_CODEC_ID_TRUEHD && !OpenSpdifMuxer(codecId, sampleRate, 0)) {
        esyslog("vaapivideo/audio: spdif muxer restart failed -- passthrough silent until the next open");
    }
}

namespace {
/// AVIO write callback of the spdif muxer: appends the burst bytes to spdifOutputBuffer.
auto SpdifWriteCallback(void *opaque, const uint8_t *data, int bufferSize) -> int {
    auto &output = *static_cast<std::vector<uint8_t> *>(opaque);
    output.insert(output.end(), data, data + bufferSize);
    return bufferSize;
}
} // namespace

auto cAudioProcessor::OpenSpdifMuxer(AVCodecID codecId, int sampleRate, int dtshdRate) -> bool {
    CloseSpdifMuxer();

    if (const int ret = avformat_alloc_output_context2(&spdifMuxCtx, nullptr, "spdif", nullptr);
        ret < 0 || !spdifMuxCtx) {
        dsyslog("vaapivideo/audio: avformat_alloc_output_context2(spdif) failed: %s", AvErr(ret).data());
        return false;
    }

    constexpr int kIoBufferSize = 32768; // AVIO scratch buffer
    auto *ioBuffer = static_cast<uint8_t *>(av_malloc(kIoBufferSize));
    if (!ioBuffer) {
        avformat_free_context(spdifMuxCtx);
        spdifMuxCtx = nullptr;
        return false;
    }

    spdifMuxCtx->pb =
        avio_alloc_context(ioBuffer, kIoBufferSize, 1, &spdifOutputBuffer, nullptr, SpdifWriteCallback, nullptr);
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

    // A frame too big for the rate goes out as its core, and only that one: the muxer's default would strip the
    // extension for the next 60 s.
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
    spdifOutputBuffer.clear();
    if (!spdifMuxCtx || accessUnit.empty()) {
        return false;
    }
    const std::unique_ptr<AVPacket, FreeAVPacket> packet{av_packet_alloc()};
    if (!packet) {
        return false;
    }
    // av_write_frame() only reads packet->data.
    packet->data = const_cast<uint8_t *>(accessUnit.data()); // NOLINT(cppcoreguidelines-pro-type-const-cast)
    packet->size = static_cast<int>(accessUnit.size());
    if (av_write_frame(spdifMuxCtx, packet.get()) < 0) {
        return false;
    }
    spdifMuxFed = true;
    return true;
}

auto cAudioProcessor::WritePassthroughUnit(std::span<const uint8_t> accessUnit, int64_t pts, uint32_t gen) -> void {
    if (!WrapIec61937(accessUnit)) {
        // TrueHD units ahead of the first major sync and a stray DTS-HD extension after a seek are normal. A DTS-HD
        // stream without a core never wraps: decode it instead.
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
                (void)DecodeToPcm(accessUnit, pts, gen);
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
    const auto frames = static_cast<int64_t>(spdifOutputBuffer.size() / bpf);
    // A burst leaves with the unit completing it, whose rest may start the next MAT frame: date each burst from its
    // oldest unit, this one's PTS minus the muxer's backlog.
    if (pts != AV_NOPTS_VALUE) {
        burstStartPts = pts - av_rescale(burstPendingFrames, PTSTICKS, rate);
    } else if (burstStartPts == AV_NOPTS_VALUE) {
        burstStartPts = pcmNextPts.load(std::memory_order_relaxed); // a PES continuation follows the last write
    }
    if (streamParams.codecId == AV_CODEC_ID_TRUEHD) {
        burstPendingFrames = std::max<int64_t>(burstPendingFrames + AUDIO_TRUEHD_UNIT_FRAMES - frames, 0);
    }
    if (frames == 0) {
        return; // still filling
    }
    const int64_t startPts90k = std::exchange(burstStartPts, AV_NOPTS_VALUE);
    (void)WritePcmToAlsa(spdifOutputBuffer, startPts90k, static_cast<unsigned>(frames), gen);
}

// ============================================================================
// === ALSA WRITE ===
// ============================================================================

namespace {

/// Largest believable snd_pcm_delay(), 2x the ring: some drivers report stale delays of several seconds for a few
/// writes after a drop and prepare.
[[nodiscard]] constexpr auto MaxSaneDelayFrames(unsigned rate) noexcept -> snd_pcm_sframes_t {
    return static_cast<snd_pcm_sframes_t>(static_cast<uint64_t>(rate) * AUDIO_ALSA_BUFFER_MS * 2 / 1000);
}

/// snd_pcm_recover() outside a display modeset, as it prepares after an xrun.
[[nodiscard]] auto RecoverPcm(snd_pcm_t *handle, int err) -> int {
    const cMutexLock lock(&HdmiModesetMutex());
    return snd_pcm_recover(handle, err, 1);
}

} // namespace

[[nodiscard]] auto cAudioProcessor::WritePcmToAlsa(std::span<const uint8_t> data, int64_t startPts90k, unsigned frames,
                                                   uint32_t expectedGen) -> bool {
    // Serializes write, clock publish and pcmNextPts advance against CloseDevice() and ResetPlaybackClock(). pcmNextPts
    // advances here, not at the call sites, so an era change or a failed write leaves it intact.
    const cMutexLock lock(mutex.get());

    // No old-era bytes into a freshly prepared ring.
    if (clearGen.load(std::memory_order_acquire) != expectedGen) [[unlikely]] {
        return true;
    }
    if (!WriteToAlsa(data)) {
        return false;
    }
    // The ring has data again, even on the early return below.
    outputDropped.store(false, std::memory_order_release);

    const unsigned rate = alsaSampleRate.load(std::memory_order_relaxed);
    if (startPts90k == AV_NOPTS_VALUE || frames == 0U || rate == 0U) {
        return true;
    }

    // Stable: a truncated tick per write would drift at 176.4 or 44.1 kHz.
    const int64_t endPts =
        av_add_stable(av_make_q(1, PTSTICKS), startPts90k, av_make_q(1, static_cast<int>(rate)), frames);

    // The PTS leaving the DAC is endPts minus the ring backlog. A driver that under-reports snd_pcm_delay() for
    // IEC61937 puts GetClock() ahead (a negative rawDelta offset in the sync log).
    int64_t currentPlaybackPts = endPts;
    snd_pcm_sframes_t delayFrames = 0;
    if (alsaHandle && snd_pcm_delay(alsaHandle, &delayFrames) == 0) {
        delayFrames = std::max<snd_pcm_sframes_t>(delayFrames, 0);
        // A stale delay would pin playbackPts in the past and freeze the video start.
        const snd_pcm_sframes_t maxSaneDelay = MaxSaneDelayFrames(rate);
        if (delayFrames > maxSaneDelay) [[unlikely]] {
            dsyslog("vaapivideo/audio: implausible snd_pcm_delay -- frames=%ld rate=%uHz cap=%ld, clamping",
                    static_cast<long>(delayFrames), rate, static_cast<long>(maxSaneDelay));
            delayFrames = maxSaneDelay;
        }
        const auto delay90k = static_cast<int64_t>((static_cast<uint64_t>(delayFrames) * PTSTICKS) / rate);
        currentPlaybackPts = endPts - delay90k;
    }

    // No clock before the DAC runs: GetClock() would extrapolate through audio nobody hears and snap back on every
    // write. NOPTS keeps the decoder in its no-clock hold, so picture and sound start together after a switch, seek or
    // resume.
    const bool dacRunning = alsaHandle != nullptr && snd_pcm_state(alsaHandle) == SND_PCM_STATE_RUNNING;

    const uint64_t nowMs = cTimeMs::Now();
    clockSequence.fetch_add(1, std::memory_order_acq_rel);
    playbackPts.store(dacRunning ? currentPlaybackPts : AV_NOPTS_VALUE, std::memory_order_relaxed);
    lastClockUpdateMs.store(nowMs, std::memory_order_relaxed);
    // A pause ended by a trick keeps its pin until this write.
    clockPaused.store(false, std::memory_order_relaxed);
    clockSequence.fetch_add(1, std::memory_order_release);
    eosClockHold.store(false, std::memory_order_release);

    // Units without a PTS (the rest of a multi-frame PES) start here.
    pcmNextPts.store(endPts, std::memory_order_relaxed);

    // The first write, then the one that tips the ring over the start threshold.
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
        // Digital silence of the same length on both paths (a zeroed burst is silence to the receiver), so
        // ALSA stays clocked and the playback clock keeps advancing.
        scaledBuffer.assign(data.size(), 0);
        data = std::span<const uint8_t>(scaledBuffer.data(), scaledBuffer.size());
    } else if (!passthrough && currentVolume != 255) {
        // On a copy: `data` is the caller's.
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
    // as truncation would corrupt the burst.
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
    int eagainWaits = 0; // consecutive full-ring waits

    // Error recovery in four tiers:
    //   1. EAGAIN (ring full): bounded snd_pcm_wait()
    //   2. EINTR, EPIPE, ESTRPIPE (xrun, suspend): snd_pcm_recover()
    //   3. Other errors: drop + prepare; AUDIO_ALSA_ERROR_LIMIT in a row: OpenAlsaDevice(), at most once per second
    //   4. Drop or prepare failed: the device is gone, no sound until the next Initialize(). No Shutdown() here, its
    //      Cancel(3) would self-join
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

        const int err = written == 0 ? -EAGAIN : static_cast<int>(written); // 0 = no room

        if (err == -EAGAIN) {
            // Normal for a moment after a channel switch. Without the bound and the stopping check, a sink that stops
            // draining without an error would wedge this thread, deaf even to Shutdown().
            if (stopping.load(std::memory_order_acquire)) [[unlikely]] {
                return false;
            }
            if (eagainWaits < AUDIO_ALSA_EAGAIN_WAIT_LIMIT) [[likely]] {
                ++eagainWaits;
                // Negative is a state change (xrun, suspend, disconnect), not a full ring: the next writei reports it.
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
            // Only an underrun is audible (silence until the start threshold refills); the others recover gapless.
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
            // A reopen ends this write: carrier and frame size may change, so the rest of the buffer no longer fits.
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
            CloseAlsaHandle(alsaHandle);
            ResetPlaybackClock();
            initialized.store(false, std::memory_order_release);
            ClearPacketQueue(); // nobody drains it any more, and a full one holds back the mediaplayer's video too
        }
        stopping.store(true, std::memory_order_release);
        packetCondition.Broadcast();

        esyslog("vaapivideo/audio: unrecoverable ALSA error: %s -- device closed, no sound until DETA and ATTA",
                snd_strerror(err));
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
        // The hold may have ended since, or a later hold's packet be in flight. Stable under `mutex`: every release
        // takes it, and a held worker pops nothing.
        const cMutexLock queueLock(queueMutex.get());
        if (!outputHeld.load(std::memory_order_acquire) || packetInFlight.load(std::memory_order_acquire)) {
            return;
        }
    }
    // Fallback pin for a ring that is not running: the clock as it stands, NOPTS below the start threshold.
    int64_t pinPts = GetClock();
    if (alsaHandle && snd_pcm_state(alsaHandle) == SND_PCM_STATE_RUNNING) {
        // Measured before the pause: afterward the kernel reports 0, and plugin delays are unreliable.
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
            // The ring would play on: lose it, keep the queue.
            DropAndPreparePcm(alsaHandle);
            outputDropped.store(true, std::memory_order_release);
        }
        // Pin at the sample that left the DAC. An implausible delay keeps the fallback, or its error lasts for the
        // pause.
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

auto cAudioProcessor::PerformDrain(uint32_t gen, bool passthrough) -> void {
    // Tails first, then the ring: below its start threshold ALSA never starts on its own, and no write will follow.
    const cMutexLock lock(mutex.get());
    if (clearGen.load(std::memory_order_acquire) != gen) {
        return; // still requested: the worker retries with the current generation
    }
    {
        // Under both locks, so a Clear() (cancels) or a pause (defers; the tail would lift its pin) lands entirely
        // before or after this drain.
        const cMutexLock queueLock(queueMutex.get());
        if (!drainRequested || outputHeld.load(std::memory_order_acquire)) {
            return;
        }
        drainRequested = false; // packetInFlight carries the depth from here
    }
    if (outputDropped.load(std::memory_order_acquire)) {
        // The drop left pcmNextPts past what was heard: anchored on it, the clock would jump ahead and the presenter
        // cut the video tail as stale.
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
                WritePassthroughUnit({parsedData, static_cast<size_t>(parsedSize)}, parserCtx->pts, gen);
            } else {
                if (parserCtx->pts != AV_NOPTS_VALUE) {
                    pcmNextPts.store(parserCtx->pts, std::memory_order_relaxed);
                }
                (void)DecodeToPcm({parsedData, static_cast<size_t>(parsedSize)}, parserCtx->pts, gen);
            }
        }
        RecreateParser(); // a flushed parser keeps stale framing state
    }
    // Read again: a coreless DTS-HD tail can have switched passthrough to PCM.
    if (!alsaPassthroughActive.load(std::memory_order_relaxed) && decoder) {
        (void)DecodeToPcm({}, AV_NOPTS_VALUE, gen); // codec + resampler tails
    }
    const long started = StartPreparedTail();
    eosClockHold.store(true, std::memory_order_release);
    tsyslog("vaapivideo/audio: EOS drain -- parser tail %d bytes, %s, unplayed tail %dms, clock held past EOS",
            parserTailBytes, started > 0 ? "DAC started by hand" : "DAC already running or ring empty",
            GetBufferedMs());
}

[[nodiscard]] auto cAudioProcessor::StartPreparedTail() -> long {
    // Publishes the clock WritePcmToAlsa() withheld while the DAC stood still, so the tail counts down in
    // GetPendingWorkSize() and GetSTC() advances.
    if (!alsaHandle || snd_pcm_state(alsaHandle) != SND_PCM_STATE_PREPARED) {
        return 0;
    }
    // After drop + prepare the delay is stale; the free space tells an empty ring.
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
