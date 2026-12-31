// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file audio.h
 * @brief ALSA audio sink: IEC61937 passthrough and decoded-PCM fallback.
 */

#ifndef VDR_VAAPIVIDEO_AUDIO_H
#define VDR_VAAPIVIDEO_AUDIO_H

#include "caps.h"
#include "common.h"
#include "stream.h"

// C++ Standard Library
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <queue>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// ALSA
#include <alsa/asoundlib.h>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

struct AVFormatContext;
struct AVIOContext;
struct SwrContext;

// ============================================================================
// === CONSTANTS ===
// ============================================================================

/// Ring fill the DAC starts at, and the cushion the stream keeps for good, as a 1x feed never grows it back. It must
/// exceed one audio PES period (DVB packs up to 192 ms of MP2 or 160 ms of AC-3) plus arrival jitter, or a late payload
/// is an audible xrun; every ms of it also delays sound and A/V lock (AVSYNC.md "Ring cushion").
inline constexpr int AUDIO_ALSA_START_MS = 300;

// Bounds of the compressed audio queue. HIGHWATER is the backpressure gate of the PES feed (PlayAudio(), Poll()),
// shallow so that a tail drop cannot open a PTS gap; CAPACITY only bounds the heap should that gate be bypassed.
inline constexpr size_t AUDIO_QUEUE_CAPACITY = 100; ///< ~3.2 s; absorbs the channel-switch + codec-prime burst
inline constexpr size_t AUDIO_QUEUE_HIGHWATER = 10; ///< ~320 ms at AC-3 32 ms framing
static_assert(AUDIO_QUEUE_HIGHWATER < AUDIO_QUEUE_CAPACITY, "the active gate must trip before the backstop");
/// Gate of the mediaplayer, ~1 s of AC-3. Its single demux cursor stops reading video too once the audio queue is full,
/// so this depth bounds the decoded video reserve: AUDIO_QUEUE_HIGHWATER (16 frames at 50 fps) is too shallow for the
/// decode bursts of deinterlaced 4K, while this one lets the reserve reach DECODER_RESERVE_CAPACITY.
inline constexpr size_t AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER = 32;
static_assert(AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER < AUDIO_QUEUE_CAPACITY,
              "the active gate must trip before the backstop");

// ============================================================================
// === TYPES ===
// ============================================================================

/// AudioStreamInfo (stream.h), the stream descriptor of the PES and mediaplayer paths.
using AudioStreamParams = AudioStreamInfo;

/// IEC61937 carrier: the ALSA geometry the bursts play at in real time, and the muxer's DTS framing.
struct PassthroughCarrier {
    unsigned channels{2}; ///< 8 = the high-bitrate (HBR) carrier, which the kernel enables only for a non-audio stream
    int dtshdRate{0};     ///< Muxer `dtshd_rate` (Hz) sending DTS-HD whole as IEC61937 type IV; 0 = the DTS core alone
    unsigned rate{0};     ///< ALSA rate (Hz)
};

// ============================================================================
// === AUDIO PROCESSOR ===
// ============================================================================

/// Threaded ALSA renderer: wraps compressed packets as IEC61937 if WantsPassthrough(), else decodes them to PCM. All
/// public methods are thread-safe; audio.cpp describes the threading model.
class cAudioProcessor : public cThread {
  public:
    cAudioProcessor();                    ///< Idle until Initialize()
    ~cAudioProcessor() noexcept override; ///< Calls Shutdown()
    ///@{
    cAudioProcessor(const cAudioProcessor &) = delete; ///< Owns the playback thread and ALSA PCM: no copies, no moves
    cAudioProcessor(cAudioProcessor &&) noexcept = delete;
    auto operator=(const cAudioProcessor &) -> cAudioProcessor & = delete;
    auto operator=(cAudioProcessor &&) noexcept -> cAudioProcessor & = delete;
    ///@}

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    /// Opens @p alsaDevice and starts the processing thread; a no-op when that device is open already.
    [[nodiscard]] auto Initialize(std::string_view alsaDevice) -> bool;
    [[nodiscard]] auto IsInitialized() const noexcept -> bool; ///< From Initialize() to Shutdown() or a fatal error
    auto Shutdown() -> void; ///< Stops the thread and closes ALSA, decoder and parser; idempotent

    // ========================================================================
    // === STREAM SETUP ===
    // ========================================================================
    /// ApplyStreamParams() with only codec, rate and channel count, all the PES path knows.
    [[nodiscard]] auto OpenCodec(AVCodecID codecId, int sampleRate, int channels) -> bool;
    /// ApplyStreamParams() for the mediaplayer; copies the extradata, so the caller may free its buffer on return.
    [[nodiscard]] auto OpenCodecWithInfo(const AudioStreamInfo &info) -> bool;
    /// PassthroughMode changed: the worker reopens the output before its next packet, not only at the next codec open.
    auto RefreshPassthrough() noexcept -> void { passthroughPending.store(true, std::memory_order_release); }
    /// True once after AUDIO_CASCADE_RECOVERY_LIMIT cascades without a decoded frame: the opened codec is wrong, and
    /// only the PES feed can detect it anew.
    [[nodiscard]] auto TakeCodecRedetect() noexcept -> bool {
        return codecRedetectPending.exchange(false, std::memory_order_acq_rel);
    }

    // ========================================================================
    // === PACKET FEED ===
    // ========================================================================
    /// Parses raw PES payload into access units and enqueues them; PCM goes in as one packet per payload.
    auto EnqueueData(const uint8_t *data, size_t size, int64_t pts) -> void;
    /// Queues a clone of an access unit, from the mediaplayer or EnqueueData(). False when full: the caller retries.
    [[nodiscard]] auto EnqueuePacket(const AVPacket *packet) -> bool;
    /// Approximate queue depth, lock-free for the present thread and status paths; IsQueueFull() is exact.
    [[nodiscard]] auto GetQueueSizeRelaxed() const noexcept -> size_t {
        return publishedQueueSize.load(std::memory_order_relaxed);
    }
    /// True when a packet was queued since the last Clear(), so a clock is on its way. Lock-free (present thread).
    [[nodiscard]] auto HasQueuedSinceClear() const noexcept -> bool {
        return queuedSinceClear.load(std::memory_order_relaxed);
    }
    /// True when the queue holds @p limit packets of ~32 ms (AC-3); 38 TrueHD access units count as one.
    [[nodiscard]] auto IsQueueFull(size_t limit) const -> bool;

    // ========================================================================
    // === PLAYBACK CONTROL ===
    // ========================================================================
    auto Clear() -> void; ///< Drops buffered audio and resets the playback clock, for a seek or channel change
    /// Silence at once, for Mute() and TrickSpeed(). Keeps the clock, as a Clear() would force freerun and underrun the
    /// display. Ends a pause, though its clock pin stays until the next write.
    auto DropOutput() -> void;
    /// Freeze(): pauses the ring, keeps the queue and pins the clock. Without hardware pause the ring is lost.
    auto PauseOutput() -> void;
    /// EOS: plays out the parser, codec, resampler and ring tails after the last packet. Counted by
    /// GetPendingWorkSize(); Clear() cancels it, a pause defers it.
    auto RequestDrain() -> void;
    /// Play() after PauseOutput(): ring and clock go on where they stopped; over a lost ring the clock is NOPTS at
    /// first.
    auto ResumeOutput() -> void;
    /// Volume in [0, 255], 255 = unity. 0 writes digital silence, so ALSA and the clock keep running; other values
    /// scale PCM only.
    auto SetVolume(int newVolume) -> void;

    // ========================================================================
    // === CLOCK AND STATUS ===
    // ========================================================================
    /// Unplayed audio in the ALSA ring in ms, lock-free. 0 while its end or the clock is undefined (pre-roll, dropped
    /// ring); a concurrent re-anchor can make it briefly stale.
    [[nodiscard]] auto GetBufferedMs() const noexcept -> int;
    /// PTS at the DAC output in 90 kHz ticks, extrapolated since the last write, pinned during a pause. AV_NOPTS_VALUE
    /// until the DAC runs and when no write came for AUDIO_CLOCK_STALE_MS.
    [[nodiscard]] auto GetClock() const noexcept -> int64_t;
    /// Queued packets, plus one each for a pending drain, a packet in flight and an unplayed ALSA tail. The EOS drains
    /// need it because the queue is empty while the last packet is still on its way.
    [[nodiscard]] auto GetPendingWorkSize() const -> size_t;
    [[nodiscard]] auto IsPassthrough() const noexcept -> bool; ///< The device is open for IEC61937 passthrough

    // ========================================================================
    // === STREAM-START TRACE ===
    // ========================================================================
    auto ArmStartTrace(uint64_t epochMs) noexcept -> void; ///< Traces first ALSA write and DAC start from @p epochMs
    auto DisarmStartTrace() noexcept -> void;              ///< Drops the pending stream-start milestones

  protected:
    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action() -> void override; ///< Worker: decodes or wraps each packet and writes it; runs the EOS drain

  private:
    // ========================================================================
    // === STREAM SETUP ===
    // ========================================================================
    /// Copies @p params, with the extradata going into storedExtradata. Caller holds mutex.
    auto AdoptStreamParams(const AudioStreamParams &params) -> void;
    /// Reconfigures ALSA and decoder if the stream or the passthrough decision changed. False = no working pipeline.
    [[nodiscard]] auto ApplyStreamParams(const AudioStreamParams &params) -> bool;
    /// True when the spdif muxer can frame the codec. AudioSinkCaps::CanDecode() must mirror this set for Auto mode.
    [[nodiscard]] static auto IsCodecWrappable(AVCodecID codecId) -> bool;
    /// True when the sink's ELD lists the codec for IEC61937.
    [[nodiscard]] auto IsSupportedBySink(AVCodecID codecId) const -> bool;
    /// PCM output channels for @p inChannels per PcmChannelMode and sink: 2, 6 or 8, never an upmix beyond stereo.
    /// Lock-free for the decode thread.
    [[nodiscard]] auto SelectOutputChannels(int inChannels) const noexcept -> unsigned;
    /// The PassthroughMode decision: Auto follows the ELD, On takes any wrappable codec regardless of it, Off none.
    [[nodiscard]] auto WantsPassthrough(const AudioStreamParams &params) const -> bool;
    /// True when decoded PCM of @p channels goes out as S32_LE: the ELD takes more than 16 bits at that width, or there
    /// is no ELD control; false once the device refused. Caller holds mutex.
    [[nodiscard]] auto WantsS32Pcm(unsigned channels) const -> bool;

    // ========================================================================
    // === CLOCK AND STATUS ===
    // ========================================================================
    /// Clears the published clock, pcmNextPts, the pause pin and a partial burst. Caller holds mutex (seqlock writer).
    auto ResetPlaybackClock() -> void;

    // ========================================================================
    // === AUDIO SINK CAPABILITIES ===
    // ========================================================================
    auto ProbeSinkCaps() -> void; ///< Reads the sink's ELD into sinkCaps; a valid one is cached per device name

    // ========================================================================
    // === IEC958 CONTROL ===
    // ========================================================================
    /// Reads IEC 60958-3 AES0 bit 1 ("non-audio") of the sink's IEC958 control, writing @p enable first when given.
    /// Returns the bit the control holds afterward, nullopt when no control is resolved or it cannot be read.
    [[nodiscard]] auto AccessIec958NonAudio(std::optional<bool> enable) const -> std::optional<bool>;
    auto FillIec958CtlId(snd_ctl_elem_id_t *id) const noexcept -> void; ///< Writes the resolved element id into @p id
    /// Finds the sink's "IEC958 Playback Default" element, whose addressing is driver-specific, and keeps its id in the
    /// alsaIec958Ctl members.
    auto ResolveIec958Ctl(snd_ctl_t *ctl, int deviceId) -> void;
    /// Sets the non-audio bit for passthrough, clears it for PCM; the wrong state is noise at the receiver.
    auto SetIec958NonAudio(bool enable) const -> void { (void)AccessIec958NonAudio(enable); }

    // ========================================================================
    // === OUTPUT DEVICE ===
    // ========================================================================
    /// Closes @p handle when open and clears the non-audio bit, which HDMI drivers keep past the close. That comes
    /// after hw_free: ALSA hooks (the `hdmi:` alias) lock the control until then and restore its old value.
    auto CloseAlsaHandle(snd_pcm_t *&handle) const -> void;
    /// Closes ALSA, decoder and spdif muxer and resets all device state. Leaves the processing thread alone: it has
    /// exited (Shutdown()) or is kept (device swap in Initialize()).
    auto CloseDevice() -> void;
    /// Applies hardware and software parameters to @p handle. IEC61937 needs @p allowResample false: its rate is exact.
    [[nodiscard]] auto ConfigureAlsaParams(snd_pcm_t *handle, snd_pcm_format_t format, unsigned channels, unsigned rate,
                                           bool allowResample) -> bool;
    /// Configures @p handle for @p carrier and opens the spdif muxer. After false, @p handle fits no other geometry.
    [[nodiscard]] auto ConfigurePassthrough(snd_pcm_t *handle, const PassthroughCarrier &carrier) -> bool;
    /// Opens alsaDeviceName for passthrough when allowed and wanted, else for PCM (stereo if the layout is refused).
    [[nodiscard]] auto OpenAlsaDevice(bool allowPassthrough = true) -> bool;
    /// Derives channelReorder from the device's channel order. The output adapts to the device, as plug and `default`
    /// reject snd_pcm_set_chmap(); otherwise HDA's default order would swap FC and LFE.
    auto ProbeChannelOrder(snd_pcm_t *handle, unsigned channels) -> void;
    /// Worker: reopens ALSA at the channel count the decoded frames need. Takes mutex; a no-op in passthrough mode.
    auto ReconfigurePcmOutput() -> void;
    /// Worker: reopens ALSA if the current PassthroughMode flips the decision for the open codec. Takes mutex.
    auto ReevaluatePassthrough() -> void;
    /// Closes @p handle when open and reopens alsaDeviceName with the snd_pcm_open() flags @p mode; null on failure.
    [[nodiscard]] auto ReopenAlsaHandle(snd_pcm_t *&handle, int mode) const -> bool;

    // ========================================================================
    // === PACKET QUEUE ===
    // ========================================================================
    auto ClearPacketQueue() -> void;       ///< Frees every queued packet; takes queueMutex
    auto ClearPacketQueueLocked() -> void; ///< ClearPacketQueue() for a caller holding queueMutex
    /// Queues @p payload as one packet: the path of EnqueueData() for codecs without a parser (PCM).
    auto EnqueuePayload(std::span<const uint8_t> payload, int64_t pts) -> void;
    auto FinishPacket() -> void; ///< Worker: clears packetInFlight and applies a pause that arrived meanwhile

    // ========================================================================
    // === PCM DECODE ===
    // ========================================================================
    auto CloseDecoder() -> void; ///< Frees decoder, parser and swr once a running DecodeToPcm() is done
    /// Decodes one packet and writes the PCM in the device format; a null @p packet flushes the codec and resampler
    /// tails (EOS). The packet's skip-samples side data trims the encoder delay and end padding. @p expectedGen is
    /// clearGen at dequeue: a packet of an earlier codec era is dropped, as it would cause an INVALIDDATA cascade.
    [[nodiscard]] auto DecodeToPcm(const AVPacket *packet, uint32_t expectedGen) -> bool;
    /// DecodeToPcm() of a bare payload (parser output) stamped with @p pts; an empty @p data is the EOS flush.
    [[nodiscard]] auto DecodeToPcm(std::span<const uint8_t> data, int64_t pts, uint32_t expectedGen) -> bool;
    /// Permutes swr output into the device's channel order and writes it, with DecodeToPcm()'s decoderMutex released
    /// meanwhile. False = the write failed, the device frame changed or the decoder may be gone.
    [[nodiscard]] auto EmitConvertedPcm(std::span<uint8_t> pcm, unsigned frames, unsigned outChannels,
                                        size_t sampleBytes, uint32_t expectedGen) -> bool;
    auto FlushDecoderState() -> void;       ///< Flushes codec and resampler; resets the error count and log grace
    auto OpenDecoder() -> void;             ///< Opens the FFmpeg decoder and parser for streamParams
    auto RecreateParser() -> void;          ///< Restarts the parser, which has no flush; caller holds mutex
    auto ResetResampler() noexcept -> void; ///< Frees swrCtx with its geometry; DecodeToPcm() rebuilds it

    // ========================================================================
    // === IEC61937 PASSTHROUGH ===
    // ========================================================================
    auto CloseSpdifMuxer() -> void;     ///< Frees the spdif muxer, its AVIO buffer and the burst state
    auto DiscardPartialBurst() -> void; ///< Discontinuity: restarts a TrueHD muxer, whose MAT frame gathers 24 units
    /// Opens the FFmpeg spdif muxer. @p dtshdRate > 0 frames DTS whole as type IV at that rate, 0 its core alone.
    [[nodiscard]] auto OpenSpdifMuxer(AVCodecID codecId, int sampleRate, int dtshdRate) -> bool;
    /// Feeds one access unit to the spdif muxer; false = rejected. A burst it completes is in spdifOutputBuffer.
    [[nodiscard]] auto WrapIec61937(std::span<const uint8_t> accessUnit) -> bool;
    /// Wraps one access unit and writes the burst it completes, dated from @p pts; @p gen gates the write as in
    /// WritePcmToAlsa(). Caller holds mutex.
    auto WritePassthroughUnit(std::span<const uint8_t> accessUnit, int64_t pts, uint32_t gen) -> void;

    // ========================================================================
    // === ALSA WRITE ===
    // ========================================================================
    /// Writes PCM or a burst and publishes the clock for it. A write of another era than @p expectedGen is skipped
    /// (true): it would revive a stale playbackPts after a Clear() or codec swap.
    [[nodiscard]] auto WritePcmToAlsa(std::span<const uint8_t> data, int64_t startPts, unsigned frames,
                                      uint32_t expectedGen) -> bool;
    /// Raw ALSA write loop: volume scaling, frame alignment and four-tier error recovery.
    [[nodiscard]] auto WriteToAlsa(std::span<const uint8_t> data) -> bool;

    // ========================================================================
    // === PAUSE AND EOS DRAIN ===
    // ========================================================================
    /// Pauses (or drops) the ring and pins the clock, only while held with nothing in flight; idempotent.
    auto ApplyOutputPause() -> void;
    /// Worker, queue empty: writes the parser, codec and resampler tails, then calls StartPreparedTail().
    auto PerformDrain(uint32_t gen, bool passthrough) -> void;
    /// EOS: starts a ring stuck below its start threshold and publishes its clock. Returns the frames started or 0.
    /// Caller holds mutex.
    [[nodiscard]] auto StartPreparedTail() -> long;

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    mutable std::unique_ptr<cMutex> mutex; ///< Serializes the ALSA handle, decoder state and clock writes
    /// Serializes DecodeToPcm() with codec teardown and rebuild (decoder, parsers, swrCtx). Lock order: mutex, then
    /// decoderMutex; DecodeToPcm() releases it across the ALSA write, which takes mutex.
    cMutex decoderMutex;
    /// Guards packetQueue, packetCondition and the queue-side flags, apart from mutex so that a producer never waits
    /// behind the ALSA write. Lock order: mutex, then queueMutex.
    mutable std::unique_ptr<cMutex> queueMutex;
    cCondVar packetCondition; ///< Wakes Action() on enqueue

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited{false};   ///< Set by Action() just before it returns; Shutdown() polls it
    std::atomic<bool> initialized{false}; ///< Set by Initialize(), cleared by CloseDevice() and a fatal ALSA error
    std::atomic<bool> stopping{false};    ///< Ends Action(); also set on a fatal ALSA error

    // ========================================================================
    // === STREAM SETUP ===
    // ========================================================================
    std::atomic<bool> codecRedetectPending{false}; ///< The opened codec is wrong; see TakeCodecRedetect()
    std::vector<uint8_t> storedExtradata; ///< Owned copy of the active extradata, as the caller may free its buffer
    AudioStreamParams streamParams;       ///< Active codec and format; its extradata points into storedExtradata

    // ========================================================================
    // === CLOCK AND STATUS ===
    // ========================================================================
    std::atomic<uint32_t> clearGen{0}; ///< Era of packets and writes; bumped on Clear(), drops and codec swaps
    /// Pause pin: GetClock() returns playbackPts as it is instead of extrapolating through the pause. Set by
    /// ApplyOutputPause(), cleared by every other clock publish, under the clockSequence seqlock.
    std::atomic<bool> clockPaused{false};
    std::atomic<uint32_t> clockSequence{0};            ///< Seqlock for (playbackPts, lastClockUpdateMs, clockPaused)
    mutable std::atomic<bool> clockStaleLogged{false}; ///< The current stall is logged; the next valid read clears it
    std::atomic<uint64_t> lastClockUpdateMs{0};        ///< cTimeMs::Now() at last publish; 0 = never written
    std::atomic<int64_t> pcmNextPts{AV_NOPTS_VALUE};   ///< PTS the next ALSA write starts at, 90 kHz
    std::atomic<int64_t> playbackPts{AV_NOPTS_VALUE};  ///< PTS at the DAC output as of lastClockUpdateMs

    // ========================================================================
    // === STREAM-START TRACE ===
    // ========================================================================
    StreamStartTrace startTrace; ///< First write and DAC running

    // ========================================================================
    // === AUDIO SINK CAPABILITIES ===
    // ========================================================================
    std::string lastSinkReport; ///< Last logged probe verdict: an unchanged one is not repeated
    AudioSinkCaps sinkCaps;     ///< What the sink's ELD advertises; the defaults without one
    bool sinkCapsCached{false}; ///< sinkCaps holds the ELD of sinkCapsDevice (a miss is probed again)
    std::string sinkCapsDevice; ///< Device name of the last probe
    bool sinkEldAbsent{false};  ///< The last probe found no ELD control (analog, USB, loopback): no HDMI sink to obey
    std::atomic<bool> sinkHasEld{false};         ///< Lock-free sinkCaps.hasEld for SelectOutputChannels()
    std::atomic<unsigned> sinkMaxPcmChannels{2}; ///< Lock-free sinkCaps.pcmMaxChannels for SelectOutputChannels()

    // ========================================================================
    // === IEC958 CONTROL ===
    // ========================================================================
    unsigned alsaIec958CtlDevice{0};       ///< Device field of the resolved IEC958 control (0 on iface=MIXER)
    unsigned alsaIec958CtlIndex{UINT_MAX}; ///< Its index; UINT_MAX = unresolved
    bool alsaIec958CtlMatched{false};      ///< The control is this output's, not just the card's only one
    bool alsaIec958CtlMixer{false};        ///< It sits on iface=MIXER (HDA) instead of PCM

    // ========================================================================
    // === OUTPUT DEVICE ===
    // ========================================================================
    std::atomic<snd_pcm_uframes_t> alsaBufferFrames{0}; ///< Negotiated ring size in frames
    bool alsaCanPause{false};                           ///< The device supports snd_pcm_pause() (mutex)
    int alsaCardId{-1};                                 ///< ALSA card number from ProbeSinkCaps(); -1 = unknown
    std::atomic<unsigned> alsaChannels{0};              ///< Negotiated channel count
    std::string alsaDeviceName;                         ///< ALSA PCM name, such as "plughw:0,3"
    /// Negotiated sample format: S16_LE, or S32_LE for decoded PCM that the sink takes wider.
    std::atomic<snd_pcm_format_t> alsaFormat{SND_PCM_FORMAT_UNKNOWN};
    std::atomic<size_t> alsaFrameBytes{0};          ///< Bytes per interleaved frame
    snd_pcm_t *alsaHandle{nullptr};                 ///< Open PCM device; nullptr when closed
    std::atomic<bool> alsaPassthroughActive{false}; ///< The device is open for IEC61937 passthrough
    std::atomic<unsigned> alsaSampleRate{0};        ///< Negotiated sample rate (Hz)
    std::string lastBufferReport;                   ///< Last logged buffer geometry: an unchanged one is not repeated
    cTimeMs reopenTimer;                            ///< Limits device reopens to one per 1000 ms

    // --- Channel layout and reconfiguration ---
    std::atomic<bool> channelChangePending{false}; ///< The stream needs another channel count: Action() reopens
    /// Packed permutation from swr's channel order to the device's, lock-free for EmitConvertedPcm(): nibble 0 is the
    /// channel count (0 = no reorder), nibble n the swr index that feeds device slot n - 1.
    std::atomic<uint64_t> channelReorder{0};
    std::atomic<int> inputChannels{2}; ///< Decoder input channels: the producer's hint, then the decoded layout
    std::atomic<bool> passthroughPending{false}; ///< RefreshPassthrough() asks for ReevaluatePassthrough()
    /// Widest PCM layout the device is known to take: lowered when a wider open fails, so SelectOutputChannels()
    /// converges instead of reopening in a loop. Reset by CloseDevice().
    std::atomic<unsigned> pcmChannelCeiling{8};
    /// The device refused S32_LE where S16_LE opened, so WantsS32Pcm() stops asking. Reset by CloseDevice() (mutex).
    bool pcmS32Refused{false};

    // ========================================================================
    // === PACKET QUEUE ===
    // ========================================================================
    /// Action() popped a packet that has not reached ALSA yet, so an empty queue is not the end for the EOS drain.
    std::atomic<bool> packetInFlight{false};
    std::queue<std::unique_ptr<AVPacket, FreeAVPacket>> packetQueue; ///< Compressed packets awaiting decode
    std::atomic<size_t> publishedQueueSize{0};                       ///< packetQueue.size() for GetQueueSizeRelaxed()
    std::atomic<bool> queuedSinceClear{false}; ///< A packet was queued since the last Clear() (queueMutex writes)
    cTimeMs queueFullLogTimer;                 ///< Limits the "queue full" log to one line per 500 ms
    size_t queueLimitScale{1};                 ///< Packets per AC-3-sized queue slot: 38 for TrueHD (queueMutex)

    // ========================================================================
    // === PCM DECODE ===
    // ========================================================================
    std::atomic<int> cascadeRecoveryCount{0};                     ///< Recovery cascades since the last decoded frame
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> codecCtx; ///< FFmpeg decoder context
    int decodeErrorCount{};                                       ///< Consecutive avcodec_send_packet failures
    cTimeMs decodeErrorLogTimer;           ///< Limits the decode-error log to one line per AUDIO_DECODER_ERROR_LOG_MS
    int decoderGracePackets{0};            ///< Send errors left unlogged after a (re)init or flush
    std::atomic<bool> flushPending{false}; ///< Clear() or a switch to PCM: DecodeToPcm() flushes the codec first
    /// Scratch context of parserCtx, never the decoder's: the MP2 and AC-3 parsers reset ch_layout per frame, and a
    /// decode reading it half-reset loses the frame (EINVAL).
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> parserCodecCtx;
    /// Splits payloads into access units; null for PCM.
    std::unique_ptr<AVCodecParserContext, FreeAVCodecParserContext> parserCtx;
    std::vector<uint8_t> parserInput; ///< EnqueueData() input + padding (mutex)
    /// Action() saw an INVALIDDATA cascade: EnqueueData() recreates parserCtx under mutex, which Action() must not wait
    /// for under decoderMutex.
    std::atomic<bool> parserResetPending{false};

    // --- Resampler ---
    SwrContext *swrCtx{nullptr};                     ///< Converts to the device format (alsaFormat)
    AVSampleFormat swrFormat{AV_SAMPLE_FMT_NONE};    ///< Input sample format
    int swrInRate{};                                 ///< Input sample rate (Hz)
    AVChannelLayout swrLayout{};                     ///< Input layout, an owned copy
    int swrOutChannels{};                            ///< Output channel count
    AVSampleFormat swrOutFormat{AV_SAMPLE_FMT_NONE}; ///< Output sample format: S16 or S32, packed
    int swrOutRate{};                                ///< Output sample rate, the device's

    // ========================================================================
    // === IEC61937 PASSTHROUGH ===
    // ========================================================================
    int64_t burstPendingFrames{0};          ///< TrueHD: carrier frames held by the muxer (mutex)
    int64_t burstStartPts{AV_NOPTS_VALUE};  ///< PTS of the oldest unit in the burst being filled (mutex)
    int dtsCorelessUnits{0};                ///< Consecutive coreless DTS-HD units the muxer rejected (mutex)
    AVFormatContext *spdifMuxCtx{nullptr};  ///< FFmpeg spdif output context
    bool spdifMuxFed{false};                ///< The muxer took a unit since it was opened (mutex)
    std::vector<uint8_t> spdifOutputBuffer; ///< IEC61937 burst bytes; valid until the next WrapIec61937()

    // ========================================================================
    // === ALSA WRITE ===
    // ========================================================================
    std::atomic<int> alsaErrorCount{0}; ///< Consecutive snd_pcm_writei failures
    unsigned alsaXrunsSinceLog{};       ///< XRUNs since the last report (audio thread only)
    std::atomic<int> volume{255};       ///< 255 = unity, 0 = mute; see SetVolume()
    cTimeMs xrunLogTimer;               ///< Limits the xrun report to once per 5 s

    // ========================================================================
    // === PAUSE AND EOS DRAIN ===
    // ========================================================================
    bool drainPending{false}; ///< RequestDrain() is pending (queueMutex)
    /// The EOS drain ran: GetClock() extrapolates past AUDIO_CLOCK_STALE_MS, so the video tail after the last sample
    /// stays paced. Cleared by the next write or clock reset.
    std::atomic<bool> eosClockHold{false};
    /// The ring was dropped but the clock kept (mute, trick, pause without hardware pause): GetPendingWorkSize() must
    /// not take the two for an unplayed tail. Cleared by the next write or clock reset.
    std::atomic<bool> outputDropped{false};
    /// From PauseOutput() to ResumeOutput(), DropOutput() or Clear(): the worker pops nothing, so the queue survives.
    /// Changed under queueMutex like packetInFlight, so that exactly one side applies the pause.
    std::atomic<bool> outputHeld{false};
};

// ============================================================================
// === HDMI CARD LOOKUP ===
// ============================================================================

/// The ALSA card behind @p alsaDevice if that is an HDMI or DisplayPort output, else -1. Opens the PCM briefly, so call
/// it only while nothing else holds the device.
[[nodiscard]] auto ResolveHdmiAlsaCard(std::string_view alsaDevice) -> int;

#endif // VDR_VAAPIVIDEO_AUDIO_H
