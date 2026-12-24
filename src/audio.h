// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file audio.h
 * @brief ALSA audio sink: IEC61937 passthrough and decoded-PCM fallback
 */

#ifndef VDR_VAAPIVIDEO_AUDIO_H
#define VDR_VAAPIVIDEO_AUDIO_H

#include "caps.h"
#include "common.h"
#include "stream.h"

// Platform
#include <alsa/asoundlib.h>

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

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// FFmpeg (forward declarations: IEC61937 spdif muxer, resampler)
struct AVFormatContext;
struct AVIOContext;
struct SwrContext;

// ============================================================================
// === CONSTANTS ===
// ============================================================================

/// Ring fill the DAC starts at = the cushion the stream keeps for good (the 1x feed never grows it back). It must
/// clear one audio PES period plus arrival jitter -- DVB packs up to 192 ms of MP2 or 160 ms of AC-3 per PES -- or
/// the level grazes zero every PES cycle and any late payload is an audible xrun. 300 ms leaves ~100 ms margin at
/// ~150 ms more audible-start and A/V-lock latency (AVSYNC.md "Ring cushion").
inline constexpr int AUDIO_ALSA_START_MS = 300;

// Compressed audio packet-queue bounds, shared by the sink and the device feed. HIGHWATER is the backpressure
// gate the PES feed honors (dvbplayer PlayAudio/Poll); CAPACITY is the heap backstop should that gate be bypassed.
// HIGHWATER stays shallow so a tail-drop can't open a PTS gap; end-to-end resilience is HIGHWATER x packet duration
// plus the ALSA ring's running level (~620 ms).
inline constexpr size_t AUDIO_QUEUE_CAPACITY = 100; ///< ~3.2 s; absorbs the channel-switch + codec-prime burst.
inline constexpr size_t AUDIO_QUEUE_HIGHWATER = 10; ///< ~320 ms at AC-3 32 ms framing.
static_assert(AUDIO_QUEUE_HIGHWATER < AUDIO_QUEUE_CAPACITY, "the active gate must trip before the backstop");
/// Mediaplayer-only audio packet highwater (~1 s at AC-3 32 ms framing). The mediaplayer demux is a single cursor:
/// a full audio queue stops it reading video too, so the audio depth bounds the decoded video reserve. The shared
/// 10-packet gate (~320 ms, 16 frames at 50 fps) is too shallow for the decode bursts of deinterlaced 4K, which
/// then plays choppy. This one lets the reserve reach DECODER_RESERVE_CAPACITY (~1.3 s at 50 fps), as on the PES
/// path, where video and audio arrive through separate calls. IsMediaplayerBackpressured() and SubmitAudioPacket()
/// gate on it.
inline constexpr size_t AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER = 32;
static_assert(AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER < AUDIO_QUEUE_CAPACITY,
              "the active gate must trip before the backstop");

// ============================================================================
// === STRUCTURES ===
// ============================================================================

/// Alias for AudioStreamInfo (stream.h), the one stream descriptor of the PES and mediaplayer paths; kept for
/// readability.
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

/// Threaded ALSA audio renderer with IEC61937 passthrough and FFmpeg PCM decode fallback. Action() dequeues
/// compressed packets and either wraps them as IEC61937 (the sink's ELD advertises the codec, or PassthroughMode::On)
/// or decodes them to PCM (S32LE where the sink takes more than 16 bits, else S16LE). All public methods are
/// thread-safe; audio.cpp describes the threading model.
class cAudioProcessor : public cThread {
  public:
    cAudioProcessor();                    ///< Idle until Initialize() opens the device and starts the thread.
    ~cAudioProcessor() noexcept override; ///< Calls Shutdown().
    ///@{
    cAudioProcessor(const cAudioProcessor &) = delete; ///< Owns the playback thread and ALSA PCM: no copies, no moves.
    cAudioProcessor(cAudioProcessor &&) noexcept = delete;
    auto operator=(const cAudioProcessor &) -> cAudioProcessor & = delete;
    auto operator=(cAudioProcessor &&) noexcept -> cAudioProcessor & = delete;
    ///@}

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    [[nodiscard]] auto Initialize(std::string_view alsaDevice)
        -> bool; ///< Opens the ALSA device and starts the processing thread; idempotent for the same device name
    [[nodiscard]] auto IsInitialized() const noexcept
        -> bool;             ///< True after Initialize() succeeds and before Shutdown()
    auto Shutdown() -> void; ///< Stops the processing thread and closes ALSA, decoder and parser. Idempotent;
                             ///< called by the destructor. A device swap in Initialize() calls CloseDevice()
                             ///< instead and keeps the thread.

    // ========================================================================
    // === STREAM SETUP ===
    // ========================================================================
    [[nodiscard]] auto OpenCodec(AVCodecID codecId, int sampleRate, int channels)
        -> bool; ///< Convenience wrapper around ApplyStreamParams() for simple codec+rate+channels changes
    [[nodiscard]] auto OpenCodecWithInfo(const AudioStreamInfo &info)
        -> bool; ///< Mediaplayer path: ApplyStreamParams() with extradata, which AdoptStreamParams() deep-copies,
                 ///< so the caller may free its buffer on return.
    auto RequestPassthroughRecheck() noexcept -> void {
        passthroughRecheckPending.store(true, std::memory_order_release);
    } ///< PassthroughMode changed at runtime: the worker reopens the output in the new mode before its next packet,
      ///< so the change applies to the running stream instead of at the next codec open.
    [[nodiscard]] auto TakeCodecRedetectRequest() noexcept -> bool {
        return codecRedetectRequested.exchange(false, std::memory_order_acq_rel);
    } ///< Consumes the sink's "wrong codec" verdict (true once, after AUDIO_CASCADE_RECOVERY_LIMIT
      ///< cascades with no decoded frame). Only the PES feed can reset audioCodecId and re-detect.

    // ========================================================================
    // === PACKET INPUT ===
    // ========================================================================
    auto EnqueueData(const uint8_t *data, size_t size, int64_t pts)
        -> void; ///< Parses raw PES payload into access units (PCM: one per payload) and enqueues them
    [[nodiscard]] auto EnqueuePacket(const AVPacket *packet)
        -> bool; ///< Clones a pre-demuxed AU onto the audio queue (mediaplayer path, and EnqueueData()'s output).
                 ///< False on overflow: the caller backs off and retries.
    [[nodiscard]] auto GetQueueSizeRelaxed() const noexcept -> size_t {
        return approxQueueSize.load(std::memory_order_relaxed);
    } ///< Lock-free approximate queue depth for the present thread and status paths; IsQueueFull() is exact but
      ///< takes queueMutex.
    [[nodiscard]] auto HasQueuedSinceClear() const noexcept -> bool {
        return queuedSinceClear.load(std::memory_order_relaxed);
    } ///< True when a packet was queued since the last Clear(), so a clock is on its way. Lock-free for the present
      ///< thread's no-clock hold.
    /// True when the queue holds @p limit packets of ~32 ms (AC-3); 38 TrueHD access units count as one.
    [[nodiscard]] auto IsQueueFull(size_t limit) const -> bool;

    // ========================================================================
    // === PLAYBACK CONTROL ===
    // ========================================================================
    auto Clear() -> void;        ///< Drops buffered audio and resets the playback clock; call on seek or channel change
    auto DropOutput() -> void;   ///< Silence now (snd_pcm_drop + queue flush) but keep the clock, for Mute() and
                                 ///< TrickSpeed(): a Clear() would force freerun and underrun the display. The >5 s
                                 ///< PTS-jump guard re-anchors after FF/REW. Ends a pause; the pin stays.
    auto PauseOutput() -> void;  ///< Freeze(): the player resumes from its read position, so nothing is lost --
                                 ///< snd_pcm_pause keeps the ring, the queue waits, the clock is pinned at the DAC.
                                 ///< An in-flight packet finishes first; without hardware pause the ring is lost.
    auto RequestDrain() -> void; ///< EOS: after the last packet, play out parser, codec, resampler and ring tails.
                                 ///< Counted by GetPendingWorkSize(); Clear() cancels it, a pause defers it.
    auto ResumeOutput() -> void; ///< Play() after PauseOutput(): ring and clock go on where they stopped; a stopped
                                 ///< ring reads NOPTS until audio restarts (not over the EOS tail).
    auto SetVolume(int vol) -> void; ///< Volume in [0, 255]; 255 = unity, 0 = mute. Applied per write in WriteToAlsa():
                                     ///< 0 writes digital silence on both paths, other values scale PCM only. ALSA
                                     ///< stays clocked, so the playback clock does not freerun while muted.

    // ========================================================================
    // === CLOCK AND STATUS ===
    // ========================================================================
    [[nodiscard]] auto GetBufferedMs() const noexcept
        -> int; ///< Unplayed audio already handed to ALSA, in ms (end-of-queued PTS minus the DAC clock).
                ///< Lock-free and diagnostic-only: 0 whenever the tail or the clock is undefined (pre-roll,
                ///< a dropped ring), and a concurrent re-anchor can make it momentarily stale.
    [[nodiscard]] auto GetClock() const noexcept
        -> int64_t; ///< Estimated PTS at the DAC output in 90 kHz ticks, pinned during a pause; AV_NOPTS_VALUE
                    ///< before the DAC runs (ring below its start threshold), when stale, or uninitialized
    [[nodiscard]] auto GetPendingWorkSize() const
        -> size_t; ///< Queue + pending drain request + consumer-held packet + unplayed ALSA tail. The EOS drains
                   ///< need this, not the queue depth: the queue hits 0 while the last packet is still in flight.
    [[nodiscard]] auto IsPassthrough() const noexcept
        -> bool; ///< True when the device is currently in IEC61937 passthrough mode

    // ========================================================================
    // === STREAM-START TRACE ===
    // ========================================================================
    auto ArmStartTrace(uint64_t epochMs) noexcept
        -> void; ///< Stream-start trace: first ALSA write (clock anchor) + DAC start, vs the switch epoch.
    auto DisarmStartTrace() noexcept -> void; ///< Drop pending stream-start milestones.

  protected:
    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action()
        -> void override; ///< Processing thread: DecodeToPcm() or WritePassthroughUnit() per packet; the EOS drain

  private:
    // ========================================================================
    // === STREAM CONFIGURATION ===
    // ========================================================================
    auto AdoptStreamParams(const AudioStreamParams &params)
        -> void; ///< Copies @p params into streamParams, with extradata deep-copied into storedExtradata. Caller
                 ///< holds mutex.
    [[nodiscard]] auto ApplyStreamParams(const AudioStreamParams &params)
        -> bool; ///< Reconfigures ALSA and the FFmpeg decoder when the stream or the passthrough decision changes.
                 ///< Returns false if the pipeline could not be established.
    [[nodiscard]] static auto IsCodecWrappable(AVCodecID codecId)
        -> bool; ///< True iff the spdif muxer can frame this codec as IEC61937; delegates to IsPassthroughCapable()
                 ///< (stream.h). AudioSinkCaps::Supports() must mirror this set for Auto mode.
    [[nodiscard]] auto IsSupportedBySink(AVCodecID codecId) const
        -> bool; ///< True iff the HDMI sink's ELD advertises IEC61937 support for this codec
    [[nodiscard]] auto SelectOutputChannels(int inChannels) const noexcept
        -> unsigned; ///< PCM output channel count for an input of @p inChannels, per PcmChannelMode and the sink caps.
                     ///< Never upmixes; snaps to a standard HDMI layout (2 / 5.1 / 7.1). Lock-free (reads only
                     ///< atomics such as sinkHasEld and pcmChannelCeiling), so the decode thread may call it.
    [[nodiscard]] auto ShouldUsePassthrough(const AudioStreamParams &params) const
        -> bool; ///< True when IEC61937 passthrough should be used; honors PassthroughMode
                 ///< (Auto = ELD-driven, On = any wrappable codec regardless of ELD, Off = never)
    /// True when decoded PCM of @p channels goes out as S32_LE: the ELD takes more than 16 bits at that width, or
    /// the device has no ELD control; false once the device refused. Caller holds mutex.
    [[nodiscard]] auto WantsS32Pcm(unsigned channels) const -> bool;

    // ========================================================================
    // === SINK PROBE AND IEC958 CONTROL ===
    // ========================================================================
    /// Reads IEC 60958-3 AES0 bit 1 ("non-audio") on the sink's IEC958 control, writing @p enable first when
    /// given. Returns the bit as the control holds it afterward, nullopt when no control is resolved or the
    /// access failed.
    [[nodiscard]] auto AccessIec958NonAudio(std::optional<bool> enable) const -> std::optional<bool>;
    auto FillIec958CtlId(snd_ctl_elem_id_t *id) const noexcept
        -> void; ///< Stamps the resolved element id (iface/name/device/index) so read and write agree
    auto ProbeSinkCaps()
        -> void; ///< Reads the HDMI ELD through the ALSA control interface into sinkCaps; cached per device name
    auto ResolveIec958Control(snd_ctl_t *ctl, int deviceId)
        -> void; ///< Locates the sink's "IEC958 Playback Default" element and caches its id in alsaIec958Ctl*.
                 ///< Runs on every ProbeSinkCaps() that opens the card's controls; the naming scheme is
                 ///< driver-specific (see impl).
    /// Sets the non-audio bit before passthrough writes and clears it on a PCM open (noise on the receiver).
    auto SetIec958NonAudio(bool enable) const -> void { (void)AccessIec958NonAudio(enable); }

    // ========================================================================
    // === OUTPUT DEVICE ===
    // ========================================================================
    /// Drops and closes @p handle when open and clears the non-audio bit, which HDMI drivers keep past the close.
    /// Cleared after hw_free: ALSA hooks (the `hdmi:` alias) lock the control until then and restore its old value.
    auto CloseAlsaHandle(snd_pcm_t *&handle) const -> void;
    auto CloseDevice() -> void; ///< Closes ALSA, decoder and spdif muxer and resets all device state. Leaves
                                ///< the processing thread alone: called from Shutdown() (thread exited) and
                                ///< from Initialize() during a device swap (thread kept).
    [[nodiscard]] auto ConfigureAlsaParams(snd_pcm_t *handle, snd_pcm_format_t format, unsigned channels, unsigned rate,
                                           bool allowResample)
        -> bool; ///< Applies hardware and software ALSA parameters to an open PCM handle;
                 ///< allowResample=false is required for IEC61937 passthrough (rate must be exact)
    /// Configures @p handle for @p carrier and opens the spdif muxer for streamParams. False leaves @p handle unusable
    /// for another geometry: reopen it.
    [[nodiscard]] auto ConfigurePassthrough(snd_pcm_t *handle, const PassthroughCarrier &carrier) -> bool;
    /// Opens alsaDeviceName for passthrough when allowed and wanted, else for PCM (stereo if the layout is refused).
    [[nodiscard]] auto OpenAlsaDevice(bool allowPassthrough = true) -> bool;
    auto PerformPassthroughRecheck()
        -> void; ///< Action()-thread: reopens the ALSA output when the current PassthroughMode flips the passthrough
                 ///< decision for the open codec. Keeps the packet queue; takes the mutex.
    auto ProbeDeviceChannelOrder(snd_pcm_t *handle, unsigned channels)
        -> void; ///< Reads the device order (snd_pcm_get_chmap) and publishes the swr->device permutation into
                 ///< channelReorder. plug/`default` reject snd_pcm_set_chmap, so we adapt our output to the device
                 ///< instead of forcing it -- otherwise HDA's default order swaps FC/LFE (dialogue into the LFE).
    auto ReconfigurePcmOutput() -> void; ///< Action()-thread: reopens the ALSA PCM device at the channel count
                                         ///< DecodeToPcm() chose from the stream's true layout and frees the swr
                                         ///< context of the old geometry. Takes the mutex; no-op in passthrough mode.
    /// Closes @p handle when open and opens alsaDeviceName afresh into it with the snd_pcm_open() @p mode flags
    /// (the SND_PCM_NO_AUTO_* conversions it disables); false (logged) leaves it null.
    [[nodiscard]] auto ReopenAlsaHandle(snd_pcm_t *&handle, int mode) const -> bool;

    // ========================================================================
    // === PACKET QUEUE OPERATIONS ===
    // ========================================================================
    auto ClearPacketQueue() -> void;       ///< Pops and frees every queued packet. Takes queueMutex internally.
    auto ClearPacketQueueLocked() -> void; ///< ClearPacketQueue() for a caller already holding queueMutex.
    auto EnqueuePayload(std::span<const uint8_t> payload, int64_t pts)
        -> void;                 ///< Queue @p payload as one packet: the parser-less (PCM) path of EnqueueData().
    auto FinishPacket() -> void; ///< Worker: clears packetInFlight; applies a pause that arrived meanwhile.

    // ========================================================================
    // === PCM DECODE ===
    // ========================================================================
    auto CloseDecoder() -> void; ///< Frees decoder, parser and swr once an in-flight DecodeToPcm() is done
    /// Decodes one compressed packet and forwards PCM in the device format to WritePcmToAlsa(); a null @p packet
    /// flushes the codec and resampler tails (EOS). The packet's skip-samples side data trims the encoder delay and end
    /// padding.
    /// @p expectedGeneration is clearGeneration at dequeue: a mismatch marks an earlier codec era's packet, dropped to
    /// avoid an INVALIDDATA cascade.
    [[nodiscard]] auto DecodeToPcm(const AVPacket *packet, uint32_t expectedGeneration) -> bool;
    /// DecodeToPcm() of a bare payload (parser output) stamped with @p pts; an empty @p data is the EOS flush.
    [[nodiscard]] auto DecodeToPcm(std::span<const uint8_t> data, int64_t pts, uint32_t expectedGeneration) -> bool;
    [[nodiscard]] auto EmitConvertedPcm(std::span<uint8_t> pcm, unsigned frames, unsigned outCh, size_t sampleBytes,
                                        uint32_t expectedGeneration)
        -> bool; ///< Device channel-order permute + WritePcmToAlsa() of swr output, with DecodeToPcm()'s
                 ///< decoderMutex released (held again on return); false = write failed, the device frame changed
                 ///< or the decoder may be gone.
    auto FlushDecoderState() -> void;       ///< avcodec_flush_buffers + resampler, error-counter and log-grace reset
    auto OpenDecoder() -> void;             ///< Allocates and opens the FFmpeg decoder + parser for streamParams
    auto RecreateParser() -> void;          ///< Close + re-init parser for the current codec; caller holds mutex.
    auto ResetResampler() noexcept -> void; ///< Frees swrCtx + clears its geometry, the one owner of that
                                            ///< teardown (a partial reset pairs stale geometry with a null
                                            ///< context). The next DecodeToPcm() rebuilds it.

    // ========================================================================
    // === IEC61937 PASSTHROUGH ===
    // ========================================================================
    auto CloseSpdifMuxer() -> void;     ///< Closes the spdif muxer and frees the AVIO buffer
    auto DiscardPartialBurst() -> void; ///< Discontinuity: restarts a TrueHD muxer, whose MAT frame gathers 24 units
    [[nodiscard]] auto OpenSpdifMuxer(AVCodecID codecId, int sampleRate, int dtshdRate)
        -> bool; ///< Opens the FFmpeg spdif muxer for IEC61937 burst framing. @p dtshdRate > 0 frames DTS whole
                 ///< as type IV at that rate, 0 its core alone
    /// Feeds one access unit to the spdif muxer; false = rejected. A burst it completes is in spdifOutputBuf.
    [[nodiscard]] auto WrapIec61937(std::span<const uint8_t> accessUnit) -> bool;
    /// Wraps one access unit and writes the burst it completes, dated from @p pts. Caller holds mutex; @p generation
    /// gates the write like WritePcmToAlsa().
    auto WritePassthroughUnit(std::span<const uint8_t> accessUnit, int64_t pts, uint32_t generation) -> void;

    // ========================================================================
    // === ALSA WRITE AND CLOCK ===
    // ========================================================================
    auto ResetPlaybackClock() -> void; ///< Clears playbackPts, lastClockUpdateMs, pcmNextPts and the pause pin;
                                       ///< caller holds mutex (seqlock single-writer invariant).
    [[nodiscard]] auto WritePcmToAlsa(std::span<const uint8_t> data, int64_t startPts90k, unsigned frames,
                                      uint32_t expectedGeneration)
        -> bool; ///< Writes PCM/burst to ALSA and publishes the updated playbackPts under the seqlock.
                 ///< Gated by @p expectedGeneration: old-era writes are skipped so they cannot resurrect a
                 ///< stale playbackPts after a Clear() or codec swap.
    [[nodiscard]] auto WriteToAlsa(std::span<const uint8_t> data)
        -> bool; ///< Raw ALSA write loop: volume scaling, frame alignment, four-tier error recovery

    // ========================================================================
    // === PAUSE AND EOS DRAIN ===
    // ========================================================================
    auto ApplyOutputPause() -> void; ///< snd_pcm_pause (or drop) + clock pin, only while held and nothing is in
                                     ///< flight; idempotent. From PauseOutput() or the worker's FinishPacket().
    auto PerformDrain(uint32_t generation, bool passthrough)
        -> void; ///< Worker only, queue empty: flushes parser + codec + resampler tails to ALSA, then
                 ///< StartPreparedTail().
    [[nodiscard]] auto StartPreparedTail() -> long; ///< EOS: snd_pcm_start() a ring stuck below its start threshold
                                                    ///< and publish the clock for it; returns the frames started
                                                    ///< (0 = nothing to start). Caller holds mutex.

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    mutable std::unique_ptr<cMutex> mutex; ///< Serializes ALSA handle, decoder state, and seqlock writes
    /// Serializes DecodeToPcm() with codec teardown and rebuild (decoder, parsers, swrCtx). Lock order:
    /// mutex -> decoderMutex; DecodeToPcm() releases it across the ALSA write, which takes `mutex`.
    cMutex decoderMutex;
    mutable std::unique_ptr<cMutex> queueMutex; ///< Guards packetQueue + packetCondition and the queue-side flags,
                                                ///< apart from `mutex` so the producer (EnqueuePacket(), on the
                                                ///< mediaplayer demux cursor) never blocks behind the mutex-held
                                                ///< ALSA write. Lock order: mutex -> queueMutex, never the reverse.
    cCondVar packetCondition;                   ///< Wakes Action() on enqueue

    // ========================================================================
    // === ALSA DEVICE ===
    // ========================================================================
    std::atomic<snd_pcm_uframes_t> alsaBufferFrames{0}; ///< Negotiated ring size in frames
    bool alsaCanPause{false};                           ///< snd_pcm_pause supported (hw params; under mutex)
    int alsaCardId{-1};                                 ///< ALSA card number; cached by ProbeSinkCaps()
    std::atomic<unsigned> alsaChannels{0};              ///< Negotiated channel count
    std::string alsaDeviceName;                         ///< ALSA PCM device name, such as "plughw:0,3"
    std::atomic<int> alsaErrorCount{0};                 ///< Consecutive snd_pcm_writei failures
    /// Negotiated sample format: S16_LE, or S32_LE for decoded PCM that the sink takes wider
    std::atomic<snd_pcm_format_t> alsaFormat{SND_PCM_FORMAT_UNKNOWN};
    std::atomic<size_t> alsaFrameBytes{0};          ///< Bytes per interleaved frame
    snd_pcm_t *alsaHandle{nullptr};                 ///< Open PCM device handle; nullptr when closed
    std::atomic<bool> alsaPassthroughActive{false}; ///< True in IEC61937 passthrough mode
    std::atomic<unsigned> alsaSampleRate{0};        ///< Negotiated sample rate (Hz)
    std::string lastBufferReport;                   ///< Last logged buffer geometry: an unchanged one is not repeated
    std::atomic<int> volume{255}; ///< Volume applied in WriteToAlsa(); 255 = unity, 0 = mute (zero-filled output on
                                  ///< both PCM and passthrough), intermediate values scale PCM samples only

    // --- IEC958 status control ---
    unsigned alsaIec958CtlDevice{0};       ///< Device field of the resolved IEC958 control (0 on iface=MIXER)
    unsigned alsaIec958CtlIndex{UINT_MAX}; ///< "IEC958 Playback Default" control index; UINT_MAX = unresolved
    bool alsaIec958CtlMatched{false};      ///< The control is this output's, not just the card's only one
    bool alsaIec958CtlMixer{false};        ///< Resolved control sits on iface=MIXER (HDA) instead of PCM

    // --- Channel layout and output reconfiguration ---
    std::atomic<uint64_t> channelReorder{0}; ///< Packed swr->device channel permutation (ProbeDeviceChannelOrder):
                                             ///< nibble 0 = channel count (0 = identity/no reorder), nibbles 1..N =
                                             ///< the swr-order source index for each device slot. Lock-free: written
                                             ///< on the ALSA-open path, read per frame in EmitConvertedPcm().
    std::atomic<int> inputChannels{2};       ///< Last known decoder input channel count: the producer's hint,
                                             ///< then the authoritative frame->ch_layout once decoding starts
    std::atomic<bool> outputChannelsChangePending{false}; ///< DecodeToPcm() saw the stream's true layout imply a
                                                          ///< different PCM output count; Action() reopens ALSA
    std::atomic<bool> passthroughRecheckPending{false}; ///< RequestPassthroughRecheck() -> PerformPassthroughRecheck()
    std::atomic<unsigned> pcmChannelCeiling{8};         ///< Learned PCM channel ceiling: dropped to the count the
                                                        ///< device actually accepts if a wider reopen fails, so
                                                        ///< SelectOutputChannels() converges and never reopen-loops.
                                                        ///< Reset on device change (CloseDevice()).
    bool pcmS32Refused{false}; ///< The device refused S32_LE where S16_LE opened: WantsS32Pcm() stops asking, so the
                               ///< format converges like pcmChannelCeiling. Reset on device change (mutex).

    // ========================================================================
    // === IEC61937 SPDIF MUXER ===
    // ========================================================================
    int64_t burstPendingFrames{0};         ///< TrueHD: carrier frames accepted by the muxer, not yet emitted (mutex)
    int64_t burstStartPts{AV_NOPTS_VALUE}; ///< PTS of the first access unit in the burst being filled (mutex)
    int dtsCorelessUnits{0};               ///< Consecutive DTS-HD units without a core the muxer rejected (mutex)
    AVFormatContext *spdifMuxCtx{nullptr}; ///< FFmpeg spdif output context
    bool spdifMuxFed{false};               ///< The muxer took a unit since it was opened: a restart discards it (mutex)
    std::vector<uint8_t> spdifOutputBuf;   ///< IEC61937 burst bytes; valid until the next WrapIec61937()

    // ========================================================================
    // === DECODER ===
    // ========================================================================
    std::atomic<int> cascadeRecoveryCount{0}; ///< Parser-recreate cascades since the last decoded frame; written by
                                              ///< EnqueueData() (producer) and DecodeToPcm() (Action thread)
    std::atomic<bool> codecRedetectRequested{false}; ///< Set at the cascade limit (opened codec != bitstream); consumed
                                                     ///< by the PES feed via TakeCodecRedetectRequest()
    int consecutiveDecodeErrors{};                   ///< Consecutive avcodec_send_packet failures
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> decoder; ///< FFmpeg decoder context
    int decoderGracePackets{0};                                  ///< Send-error logs to skip after a (re)init/flush
    /// Set by Clear() and passthrough-to-PCM switches; DecodeToPcm() consumes it and flushes the codec.
    std::atomic<bool> needsFlush{false};
    /// parserCtx's scratch context, never the decoder's: the MP2/AC-3 parsers reset ch_layout per frame, and a
    /// concurrent decode reading it half-reset loses the frame (EINVAL).
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> parserCodecCtx;
    std::unique_ptr<AVCodecParserContext, FreeAVCodecParserContext> parserCtx; ///< AU-framing parser
    std::vector<uint8_t> parserInput; ///< EnqueueData() input + padding (mutex)
    /// Action() flags an INVALIDDATA cascade; EnqueueData() recreates parserCtx under `mutex`, which Action() must not
    /// wait for under decoderMutex.
    std::atomic<bool> parserNeedsReset{false};

    // --- Resampler ---
    SwrContext *swrCtx{nullptr};                     ///< Conversion context to the device format (alsaFormat)
    AVSampleFormat swrFormat{AV_SAMPLE_FMT_NONE};    ///< swrCtx sample format
    int swrInRate{};                                 ///< swrCtx input sample rate (Hz)
    AVChannelLayout swrLayout{};                     ///< swrCtx input layout, an owned copy (ResetResampler() frees it)
    int swrOutChannels{};                            ///< swrCtx output channel count
    AVSampleFormat swrOutFormat{AV_SAMPLE_FMT_NONE}; ///< swrCtx output sample format: S16 or S32, packed
    int swrOutRate{};                                ///< swrCtx output sample rate (= device rate)

    // ========================================================================
    // === PACKET QUEUE ===
    // ========================================================================
    std::atomic<size_t> approxQueueSize{0};  ///< packetQueue.size() mirror, stored under queueMutex at every push/pop,
                                             ///< read lock-free by GetQueueSizeRelaxed() (present-thread diagnostic).
    bool drainRequested{false};              ///< RequestDrain() pending (queueMutex); consumed after the last packet
    std::atomic<bool> packetInFlight{false}; ///< Action() popped a packet but hasn't finished handing it to ALSA.
                                             ///< Closes the EOS-drain false-zero gap between pop and ALSA write.
    std::queue<AVPacket *> packetQueue;      ///< Compressed packets awaiting decode
    std::atomic<bool> queuedSinceClear{false}; ///< A packet was queued since the last Clear() (queueMutex writes)
    size_t queueLimitScale{1};                 ///< Packets per AC-3-sized queue slot: 38 for TrueHD (queueMutex)

    // ========================================================================
    // === PCM CLOCK ===
    // ========================================================================
    std::atomic<uint32_t> clearGeneration{0};          ///< Bumped on Clear(), drops and codec swaps; tags packet era
    std::atomic<bool> clockPaused{false};              ///< Pause pin: set by ApplyOutputPause(), cleared by every
                                                       ///< other clock publish. While set, GetClock() returns
                                                       ///< playbackPts verbatim instead of extrapolating through
                                                       ///< the pause. Written under the clockSequence seqlock.
    std::atomic<uint32_t> clockSequence{0};            ///< Seqlock for (playbackPts, lastClockUpdateMs, clockPaused)
    mutable std::atomic<bool> clockStaleLogged{false}; ///< Edge trigger for the GetClock() stale-age log: set on the
                                                       ///< first stale NOPTS, cleared by the next valid read, so
                                                       ///< 50 Hz polling logs a stall once.
    std::atomic<bool> eosClockHold{false};             ///< Set once the EOS drain ran: GetClock() keeps extrapolating
                                                       ///< past AUDIO_CLOCK_STALE_MS so the video tail after the last
                                                       ///< sample stays paced. Cleared by the next write / reset.
    std::atomic<uint64_t> lastClockUpdateMs{0};        ///< cTimeMs::Now() at last publish; 0 = never written
    std::atomic<bool> outputDropped{false};            ///< snd_pcm_drop emptied ALSA but pcmNextPts/playbackPts were
                                                       ///< kept (mute, trick, pause without hardware pause), so
                                                       ///< GetPendingWorkSize() must not read them as a phantom tail.
                                                       ///< Cleared by ResetPlaybackClock() / next WritePcmToAlsa().
    std::atomic<bool> outputHeld{false};             ///< From PauseOutput() to ResumeOutput(), DropOutput() or Clear():
                                                     ///< the worker pops nothing, so the queue survives the pause
                                                     ///< (under queueMutex, like packetInFlight's clear, so
                                                     ///< PauseOutput() and FinishPacket() agree who applies it).
    std::atomic<int64_t> pcmNextPts{AV_NOPTS_VALUE}; ///< DVB-anchored 90 kHz PTS for next ALSA write
    std::atomic<int64_t> playbackPts{AV_NOPTS_VALUE}; ///< Estimated PTS at DAC output
    StreamStartTrace startTrace;                      ///< Stream-start milestones (first write / DAC running)

    // ========================================================================
    // === SINK CAPABILITIES ===
    // ========================================================================
    std::string lastSinkReport; ///< Last logged probe verdict: an unchanged one is not repeated
    AudioSinkCaps sinkCaps;     ///< Compressed-audio formats + PCM caps the HDMI sink advertises (from ELD)
    bool sinkCapsCached{false}; ///< True when sinkCaps holds the ELD of sinkCapsDevice (a miss is re-probed)
    std::string sinkCapsDevice; ///< Device name for which sinkCaps was last probed; invalidated on device change
    bool sinkEldAbsent{false};  ///< The last probe found no ELD control (analog, USB, loopback): no HDMI sink to obey
    std::atomic<bool> sinkHasEld{false};         ///< Lock-free mirror of sinkCaps.hasEld for SelectOutputChannels()
    std::atomic<unsigned> sinkMaxPcmChannels{2}; ///< Lock-free sinkCaps.pcmMaxChannels for SelectOutputChannels()

    // ========================================================================
    // === STREAM ===
    // ========================================================================
    std::vector<uint8_t> storedExtradata; ///< Owning copy of the active stream's extradata: AudioStreamInfo::extradata
                                          ///< is non-owning, and the caller may free its buffer between calls.
    AudioStreamParams streamParams;       ///< Active codec and format; a non-null extradata points into
                                          ///< storedExtradata, never at caller memory (AdoptStreamParams())

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited{false};   ///< Set by Action() just before it returns; Shutdown() polls this
    std::atomic<bool> initialized{false}; ///< True after Initialize() succeeds and before Shutdown()/CloseDevice()
    std::atomic<bool> stopping{false}; ///< Signals Action() to exit; also set on fatal ALSA errors (processor unusable)

    // ========================================================================
    // === TIMING ===
    // ========================================================================
    unsigned alsaXrunsSinceLog{}; ///< xruns recovered since the last report (audio thread only)
    cTimeMs lastDecodeErrorLog;   ///< Rate-limits decode-error syslog to once per AUDIO_DECODER_ERROR_LOG_INTERVAL_MS
    cTimeMs lastQueueWarn;        ///< Rate-limits "queue full" syslog to once per 500 ms
    cTimeMs lastReopenAttempt;    ///< Rate-limits ALSA device-reopen attempts to once per 1000 ms
    cTimeMs lastXrunLog;          ///< Rate-limits the xrun report to once per 5 s
};

// ============================================================================
// === HDMI CARD LOOKUP ===
// ============================================================================

/// The ALSA card number behind @p alsaDevice when that is an HDMI/DisplayPort output, else -1 (another output, a
/// sound server, or not openable). Opens the PCM briefly, so call it only while nothing else holds the device.
[[nodiscard]] auto ResolveHdmiAlsaCard(std::string_view alsaDevice) -> int;

#endif // VDR_VAAPIVIDEO_AUDIO_H
