// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file device.h
 * @brief VDR device integration, PES routing, and lifecycle
 */

#ifndef VDR_VAAPIVIDEO_DEVICE_H
#define VDR_VAAPIVIDEO_DEVICE_H

#include "caps.h"
#include "common.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/device.h>
#include <vdr/osd.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

class cAudioProcessor;
class cHyperionClient;
class cStatus;
class cVaapiDecoder;
class cVaapiDisplay;
class cVaapiSpuDecoder;
struct AudioStreamInfo;
struct StillImage;
struct VideoStreamInfo;

// ============================================================================
// === STRUCTURES ===
// ============================================================================

/// Shared VAAPI hardware context passed to the decoder and display subsystems.
/// @ref caps is filled once per attach by ProbeGpuCaps().
struct VaapiContext {
    GpuCaps caps{};             ///< GPU decode + VPP capability snapshot (see caps.h)
    int drmFd{-1};              ///< DRM file descriptor (borrowed -- owned by cVaapiDevice)
    AVBufferRef *hwDeviceRef{}; ///< VAAPI hardware device (owned, freed via av_buffer_unref())
};

// ============================================================================
// === DISPLAY MODE MATCHING ===
// ============================================================================

// The device owns the connector's mode inventory and the policy (this section); the display applies the
// winner (cVaapiDisplay::RequestDisplayMode). Off unless the operator enables it (DISPLAY MODE SWITCHING
// in config.h).

/// One connector mode that survived the usability filter, pre-digested for matching.
/// Built once per attach by BuildModeCandidates(); indices stay valid for cVaapiDevice::connectorModes.
struct DisplayModeCandidate {
    uint32_t height{};         ///< vdisplay (px)
    uint16_t index{};          ///< Index into cVaapiDevice::connectorModes
    bool preferred{};          ///< Mode carries DRM_MODE_TYPE_PREFERRED (the sink's native timing)
    uint32_t refreshMilliHz{}; ///< Exact rate from ModeRefreshMilliHz(); never the truncated vrefresh
    uint32_t width{};          ///< hdisplay (px)
};

/// Outcome of SelectDisplayMode(): an index into the candidate list plus a human rationale.
struct DisplayModeMatch {
    int index{-1};      ///< Candidate index; < 0 means "no usable candidate, keep the current mode"
    std::string reason; ///< One-line explanation for the decision log / SVDRP MODE
};

/// Snapshot of the mode-switching policy, taken from vaapiConfig per evaluation so none sees a half-applied
/// setup change.
struct DisplayModePolicy {
    uint32_t defaultHeight{};         ///< Fallback mode (the --resolution one) height
    uint32_t defaultRefreshMilliHz{}; ///< Fallback mode refresh
    uint32_t defaultWidth{};          ///< Fallback mode width
    bool matchRefresh{};              ///< Track the source frame rate
    bool matchResolution{};           ///< Track the source coded size
    uint32_t maxRefreshMilliHz{};     ///< Ceiling for the k*source search (k==1 may exceed it)
    uint32_t minHeight{};             ///< Floor for the resolution search
};

/// Playback path a request came from; selects which of the three scope switches gates it.
enum class PlaybackSource : uint8_t {
    LiveTv = 0,      ///< Transfer Mode (cTransferControl)
    Replay = 1,      ///< Recording replay (cDvbPlayer)
    Mediaplayer = 2, ///< The plugin's own mediaplayer
};

/// What the stream currently playing wants from the output.
struct StreamModeRequest {
    uint32_t height{}; ///< Coded frame height (px)
    /// VPP *output* rate: the field rate when the chain deinterlaces, so 1080i25 arrives as 50000 and lands
    /// on 50 Hz.
    uint32_t rateMilliHz{};
    uint32_t width{}; ///< Coded frame width (px)

    /// Field-wise equality; the stability gate uses it to recognize an unchanged request.
    [[nodiscard]] auto operator==(const StreamModeRequest &other) const noexcept -> bool = default;
    /// False while any field is unknown; an unmatchable rate is published as 0.
    [[nodiscard]] auto IsValid() const noexcept -> bool { return width > 0 && height > 0 && rateMilliHz > 0; }
};

/// Digest a connector's raw mode list into the matchable subset.
///
/// Drops interlaced modes (the VPP emits progressive frames and scanout has no field interleaving), 3D
/// twins, and modes whose picture aspect differs from @p defaultMode's by more than 2%, so a stray 4:3
/// timing can never stretch the picture. Then keeps one candidate per distinct output (CEA/DMT duplicates)
/// and drops pixel-repetition rasters such as 1440x576.
[[nodiscard]] auto BuildModeCandidates(std::span<const drmModeModeInfo> modes, const drmModeModeInfo &defaultMode)
    -> std::vector<DisplayModeCandidate>;

/// Human label for a PlaybackSource, for the decision log and the SVDRP MODE reply.
[[nodiscard]] constexpr auto PlaybackSourceName(PlaybackSource source) noexcept -> const char * {
    switch (source) {
        case PlaybackSource::LiveTv:
            return "live";
        case PlaybackSource::Replay:
            return "replay";
        case PlaybackSource::Mediaplayer:
            return "mediaplayer";
    }
    return "?"; // unreachable for a valid value; silences the control-reaches-end warning
}

/// Pick the connector mode that best serves @p request under @p policy.
///
/// Resolution first: the smallest candidate at or above the stream's coded size, never below
/// policy.minHeight (set to the panel's native height, that pins the resolution). Then refresh at that
/// resolution: the HIGHEST integer multiple k*source at or below policy.maxRefreshMilliHz, matched exactly or
/// else within 0.5%, so 25p lands on 50 Hz and 29.97 on 59.94 Hz while 24p stays at 24 unless the panel
/// offers 48. k==1 is allowed even above the cap. Exported so SVDRP MODE can explain the current decision.
[[nodiscard]] auto SelectDisplayMode(std::span<const DisplayModeCandidate> candidates, const StreamModeRequest &request,
                                     const DisplayModePolicy &policy) -> DisplayModeMatch;

// ============================================================================
// === DRM DEVICES ===
// ============================================================================

/// Enumerates the system's DRM devices via libdrm, to pick a primary node when no device path is configured.
/// Range-for iterable.
class DrmDevices {
  public:
    DrmDevices() = default; ///< Empty until Enumerate().
    ~DrmDevices() noexcept; ///< Frees the libdrm device list.
    ///@{
    DrmDevices(const DrmDevices &) = delete; ///< Owns the libdrm device list: no copies, no moves.
    DrmDevices(DrmDevices &&) noexcept = delete;
    auto operator=(const DrmDevices &) -> DrmDevices & = delete;
    auto operator=(DrmDevices &&) noexcept -> DrmDevices & = delete;
    ///@}

    // ========================================================================
    // === ENUMERATION ===
    // ========================================================================
    [[nodiscard]] auto begin() -> std::vector<drmDevicePtr>::iterator; ///< First enumerated DRM device
    [[nodiscard]] auto end() -> std::vector<drmDevicePtr>::iterator;   ///< Past-the-end of the device list
    [[nodiscard]] auto Enumerate() -> bool;                 ///< Fill the list via drmGetDevices2(); false if none found
    [[nodiscard]] auto HasDevices() const noexcept -> bool; ///< True if Enumerate() found at least one device

  private:
    // ========================================================================
    // === STATE ===
    // ========================================================================
    std::vector<drmDevicePtr> deviceList; ///< Enumerated DRM device descriptors (freed in the destructor)
};

// ============================================================================
// === VAAPI DEVICE ===
// ============================================================================

/// Primary VDR output device: demuxes PES, decodes via VAAPI, and renders over DRM/KMS.
/// Initialize() latches the device arguments and attaches the hardware, or with --detached waits for the first
/// primary promotion or Attach(); Detach() and pmExtern release it again.
class cVaapiDevice : public cDevice {
  public:
    cVaapiDevice(); ///< No hardware yet: Initialize() opens it (--detached: primary promotion or Attach()).
    /// Unhooks the switch attacher, then demotes itself so VDR routes nothing into a half-destroyed device; then frees
    /// subsystems and hardware.
    ~cVaapiDevice() noexcept override;
    ///@{
    cVaapiDevice(const cVaapiDevice &) = delete; ///< VDR's device registry owns it by address: no copies, no moves.
    cVaapiDevice(cVaapiDevice &&) noexcept = delete;
    auto operator=(const cVaapiDevice &) -> cVaapiDevice & = delete;
    auto operator=(cVaapiDevice &&) noexcept -> cVaapiDevice & = delete;
    ///@}

    // ========================================================================
    // === cDevice OVERRIDES (public in cDevice) ===
    // ========================================================================
    [[nodiscard]] auto CanScaleVideo(const cRect &rect, int alignment = taCenter)
        -> cRect override;         ///< The VPP-normalized rect; an off-screen one is returned as asked
    auto Clear() -> void override; ///< Flush decoder and audio queues without releasing hardware
    [[nodiscard]] auto DeviceName() const
        -> cString override; ///< Descriptive name (DRM path + connector) for SVDRP PRIM/LSTD replies
    [[nodiscard]] auto DeviceType() const -> cString override; ///< Returns "VAAPI"
    [[nodiscard]] auto Flush(int TimeoutMs = 0)
        -> bool override;           ///< Wait until the decoder packet queue drains; true when empty
    auto Freeze() -> void override; ///< Pause output, keeping every queued packet and the ALSA ring
    auto GetOsdSize(int &Width, int &Height, double &PixelAspect)
        -> void override; ///< Output size and pixel aspect for OSD allocation
    [[nodiscard]] auto GetSpuDecoder()
        -> cSpuDecoder * override; ///< DVD subpictures (dvd plugin subtitles and menu buttons); primary device only
    [[nodiscard]] auto GetSTC() -> int64_t override; ///< Playback position in 90 kHz ticks (video PTS, else audio)
    auto GetVideoSize(int &Width, int &Height, double &VideoAspect)
        -> void override; ///< Active video stream resolution; 0x0 until a frame decodes
    /// SVDRP GRAB: snapshot the displayed video + OSD as PNM (Jpeg=false) or JPEG.
    /// Returns a malloc()'d buffer of @p Size bytes; the caller (VDR core) free()s it.
    [[nodiscard]] auto GrabImage(int &Size, bool Jpeg = true, int Quality = -1, int SizeX = -1, int SizeY = -1)
        -> uchar * override;
    [[nodiscard]] auto HasDecoder() const -> bool override; ///< True when a VAAPI codec context is open and ready
    /// True while the replay carries video: every I/B/P frame is fed in trick mode and the decoder paces them.
    /// False for an audio-only replay, which PlayTrickAudio() paces on VDR's seeking path.
    [[nodiscard]] auto HasIBPTrickSpeed() -> bool override;
    /// Drop the queued audio tail (DropOutput). Persistent mute is VDR's SetVolumeDevice(0), not this
    /// rarely invoked override.
    auto Mute() -> void override;
    auto Play() -> void override; ///< Resume normal playback: clear trick speed and unpause
    [[nodiscard]] auto PlayTs(const uchar *Data, int Length, bool VideoOnly = false)
        -> int override; ///< Live switch with zapcache: its buffered TS first
    /// True when the decoder (and, in normal replay, the audio queue) can take more data; spins up to
    /// @p TimeoutMs.
    [[nodiscard]] auto Poll(cPoller &Poller, int TimeoutMs = 0) -> bool override;
    auto ScaleVideo(const cRect &rect = cRect::Null)
        -> void override; ///< Stage the target rect; the VPP rebuilds on a size change, scanout stays 1:1
    auto SetVideoDisplayFormat(eVideoDisplayFormat VideoDisplayFormat)
        -> void override; ///< DVD subpicture variant for the display's own shape, not for Setup.VideoFormat's TV
    auto StillPicture(const uchar *Data, int Length)
        -> void override;                                      ///< Decode and hold a single PES frame as a still image
    auto TrickSpeed(int Speed, bool Forward) -> void override; ///< Enter trick mode at the given VDR speed

    // ========================================================================
    // === HARDWARE LIFECYCLE ===
    // ========================================================================
    /// Open DRM/VAAPI and start the decoder/display/audio threads with the latched arguments: the first attach
    /// after a detached startup, or a resume after Detach().
    [[nodiscard]] auto Attach() -> bool;
    /// Stop all threads and release DRM/VAAPI hardware; Attach() resumes. False when yielding VDR's VT to the
    /// text console failed: the hardware IS released, but the user must press `Ctrl+Alt+F<n>` (or add
    /// CAP_SYS_TTY_CONFIG to the systemd drop-in; see README).
    auto Detach() -> bool;
    /// Latch the device arguments and, unless @p deferred, attach the hardware now. Deferred, the device stays
    /// detached until the first primary promotion (MakePrimaryDevice()) or SVDRP ATTA.
    [[nodiscard]] auto Initialize(std::string_view drmDevicePath, std::string_view audioDevicePath,
                                  std::string_view connectorNameFilter = {}, bool deferred = false) -> bool;
    /// True once the hardware is attached and decoder/display/audio are live: the plugin's real "usable" gate
    /// and the acquire for those subsystem pointers. Distinct from the Ready() override.
    [[nodiscard]] auto IsHardwareReady() const noexcept -> bool {
        return initState.load(std::memory_order_acquire) == 2;
    }
    /// Called by the plugin once VDR startup has finished. Enables MakePrimaryDevice()'s deferred attach, so
    /// setup.conf's primary promotion during bring-up does not defeat --detached.
    auto MarkStartupComplete() noexcept -> void;
    auto SetPrimary(bool On) -> void { MakePrimaryDevice(On); } ///< Public accessor for protected MakePrimaryDevice()

    // ========================================================================
    // === PLUGIN SERVICES ===
    // ========================================================================
    /// The FirstPicture service value; 0 while no live picture can come (detached or not primary).
    [[nodiscard]] auto GetFirstPicture() const noexcept -> uint64_t;
    auto LookupZapCache() -> void; ///< Fetch zapcache's splice service; called from Start()

    // ========================================================================
    // === ZOOM AND VIDEO FILTERS ===
    // ========================================================================
    // Manual zoom is transient: it resets to Off on every content change.
    [[nodiscard]] auto CycleZoom() -> int; ///< Advance Off->1->..->N->Off, skipping disabled presets; the new stop
    auto RefreshVideoFilters() -> void;    ///< Rebuild the VPP for a post-processing policy change; keeps zoom/rect
    auto RefreshZoom() -> void;            ///< Rebuild the VPP for edited crop values without changing the stop
    static auto ResetZoom() -> void;       ///< Back to Off; the new stream's graph build picks it up
    [[nodiscard]] auto SetZoom(int stop)
        -> int; ///< Apply a stop (0=Off, 1..N=preset); returns the clamped stop, rebuilds the VPP on change
    [[nodiscard]] static auto ZoomStatusLabel(bool localized = true)
        -> std::string; ///< Active-zoom label such as "Zoom 2: +12.5%"; translated for the OSD, English for SVDRP

    // ========================================================================
    // === AUDIO PASSTHROUGH ===
    // ========================================================================
    // Runtime only: setup.conf keeps the startup default.
    [[nodiscard]] static auto PassthroughStatusLabel() -> std::string; ///< Translated, such as "Audio passthrough: off"
    auto RefreshPassthrough(PassthroughMode previous)
        -> void; ///< Apply a changed PassthroughMode to the running stream; @p previous feeds the toggle's memory
    [[nodiscard]] auto TogglePassthrough()
        -> PassthroughMode; ///< Off <-> the last other mode (Auto if the session started Off); applies now

    // ========================================================================
    // === DISPLAY MODE SWITCHING ===
    // ========================================================================
    // All entry points are cheap and non-blocking: they evaluate the policy and at most stage a request for
    // the display thread. Safe from the decode, player and VDR main threads. Inert until a scope switch is on.

    /// Playback stopped: arm a deadline that hands a non-default mode back. Deferred because VDR emits pmNone
    /// right before pmAudioVideo on a zap; anything that decodes disarms it, so it fires only when playback
    /// ended into a source that decodes nothing (radio, scrambled, no tuner).
    auto ArmIdleModeRestore() -> void;
    /// Multi-line human-readable mode inventory, active mode, and current decision (SVDRP MODE).
    [[nodiscard]] auto BuildDisplayModeReport() const -> std::string;
    /// Drop a stability-gate candidate at a stream boundary (Clear(), SetPlayMode(), trick entry).
    /// The gate ages on wall-clock time, so a format armed just before a zap would mature afterward and
    /// reprogram the CRTC for a stream that is gone; a stable format is republished by the next graph build.
    auto DisarmModeCandidate() -> void;
    /// Run @p request through the policy and stage the winning mode if it differs. @p immediate skips the
    /// stability gate (mediaplayer: the container gives the authoritative rate before the first frame).
    auto EvaluateDisplayMode(const StreamModeRequest &request, PlaybackSource source, bool immediate) -> void;

    /// Refresh rate programmed on the CRTC, in millihertz (SVDRP STAT). The --resolution rate while the
    /// display is unavailable.
    [[nodiscard]] auto GetActiveRefreshMilliHz() const noexcept -> uint32_t;
    /// Which playback path is feeding the device right now; picks the governing scope switch.
    [[nodiscard]] auto GetCurrentPlaybackSource() const noexcept -> PlaybackSource;
    /// Decoder hook: publish the stream format seen after a filter-graph build. Resolves the playback source
    /// itself and always goes through the stability gate.
    auto NotifyStreamFormat(const StreamModeRequest &request) -> void;
    /// Decode-loop tick hook: mature a candidate armed by NotifyStreamFormat() once its window elapsed.
    /// Needed because a steady stream publishes only once per graph build, never a confirming second time.
    auto PollPendingDisplayMode() -> void;
    /// Re-run the last published request through the (possibly just edited) policy. Called from the setup
    /// menu so a changed option acts without waiting for the next stream event.
    auto ReevaluateDisplayMode() -> void;
    /// Return to the mode selected at attach (the --resolution one) and forget the debounce state. Called at
    /// mediaplayer teardown, and by ReevaluateDisplayMode() when no stream format is known.
    auto ResetDisplayModeToDefault() -> void;

    // ========================================================================
    // === MEDIAPLAYER FEED SURFACE ===
    // ========================================================================
    // Entry points for the libavformat mediaplayer (src/mediaplayer.{h,cpp}), so it never touches the private
    // decoder/audioProcessor; PES data still enters only through PlayVideo/PlayAudio. DrainDevice() runs on the
    // same EOS pair (RequestEosDrain/GetPendingPlayoutDepth).

    /// Heavy flush: drops the queues AND tears down the filter chain. Used when an entry closes or fails to open.
    auto ClearForMediaplayer() -> void;
    /// Light flush: drops the queues but keeps the filter chain (unless it holds an fps filter). Used at seek.
    auto FlushForSeek() -> void;
    /// Audio master clock in 90 kHz ticks; AV_NOPTS_VALUE until audio anchors and after Clear(). The mediaplayer
    /// demux paces against it.
    [[nodiscard]] auto GetAudioClock() const noexcept -> int64_t;
    /// Un-presented work: decode queue + decoded reserve + pending codec drain + display backlog + unplayed audio.
    /// EOS drains wait for 0: only then is the final frame on screen.
    [[nodiscard]] auto GetPendingPlayoutDepth() const noexcept -> size_t;
    /// True when the mediaplayer demux must pause: the video queue is full, audio is at the mediaplayer
    /// high-water, or the decoded reserve is deep before the clock anchors (and audio cannot anchor it).
    [[nodiscard]] auto IsMediaplayerBackpressured() const noexcept -> bool;
    /// Trick-feed gate for the mediaplayer demux (what HasFeedSpace() is for Poll() on the PES path). Paced trick
    /// submits must gate here, not on IsMediaplayerBackpressured(): the trick queue is 1 deep and drops overflow.
    [[nodiscard]] auto IsMediaplayerTrickReady() const noexcept -> bool;
    /// Open the video and audio codecs from the demuxer's stream descriptors. False when the hardware is not
    /// attached or the video codec fails; an audio codec failure degrades to video-only.
    [[nodiscard]] auto OpenForMediaplayer(const VideoStreamInfo &video, const AudioStreamInfo &audio) -> bool;
    /// Switch only the audio path to a new stream mid-playback; video is untouched. Demux thread only; the
    /// caller re-anchors (seek, so FlushForSeek()). False on codec/ALSA failure.
    [[nodiscard]] auto ReopenMediaplayerAudio(const AudioStreamInfo &audio) -> bool;
    /// Flush the parser's held AU, the codec reorder buffer and the temporal-filter hold into the present
    /// reserve, and drain the audio tails. Safe with packets still queued: the decode thread runs the flush
    /// once its queue is empty.
    auto RequestEosDrain() -> void;
    /// Clone a pre-demuxed audio AU onto the audio queue. False (retry later) when the hardware is not attached
    /// or the queue is at the mediaplayer high-water; swallowed (true) in trick play or without an audio codec.
    [[nodiscard]] auto SubmitAudioPacket(const AVPacket *packet) -> bool;
    /// Clone a pre-demuxed video AU onto the decoder queue. False when the hardware is not attached, the queue
    /// is full or the decoder is still leaving trick mode; the caller must keep the packet and retry, or the
    /// lookahead throttle would advance past an AU that was never queued.
    [[nodiscard]] auto SubmitVideoPacket(const AVPacket *packet) -> bool;

    // ========================================================================
    // === STILL PICTURES ===
    // ========================================================================
    // Pictures and the audio entry's now-playing screen bypass the decoder: rendered in software, uploaded and
    // queued like a black frame, and held so the decoder tick can repaint them after a mode change.

    auto ClearStill() -> void; ///< Stop holding the still: it stays on screen until replaced, but is not repainted
    /// Show @p image (nullptr: none) letterboxed, with @p caption (`'\n'`-separated lines) below it, or centered
    /// alone. HDR goes out as HDR where the setting and the sink allow, else tone-mapped; a captioned still is SDR.
    /// Held until ClearStill() or ClearForMediaplayer(). False when it never reached the display queue. CPU work:
    /// not the VDR main thread.
    [[nodiscard]] auto PresentStill(std::shared_ptr<const StillImage> image, std::string caption) -> bool;
    /// Have the decoder tick repaint the held still: the HDR setting changed, which decides between HDR and a tone
    /// map, but not the mode generation that triggers a repaint.
    auto RepaintHeldStill() -> void;

  protected:
    // ========================================================================
    // === cDevice OVERRIDES (protected in cDevice) ===
    // ========================================================================
    [[nodiscard]] auto CanReplay() const -> bool override; ///< True when hardware is ready and decoder is open
#if APIVERSNUM >= 30014
    [[nodiscard]] auto DrainDevice()
        -> bool override; ///< EOS, via cDevice::Drain(): true once all buffered A/V has played out; never blocks.
#endif
    /// On promotion: run a --detached device's deferred attach, then register (or reattach) the OSD provider.
    /// Leaving primary keeps the provider; VDR frees it at exit.
    auto MakePrimaryDevice(bool On) -> void override;
    [[nodiscard]] auto PlayAudio(const uchar *Data, int Length, uchar Id)
        -> int override; ///< Demux one audio PES packet and enqueue for decoding
    [[nodiscard]] auto PlayVideo(const uchar *Data, int Length)
        -> int override; ///< Demux one video PES packet and enqueue for decoding
    /// VDR startup readiness, polled only by WaitForAllDevicesReady() (30 s cap). Not ready only while an attach
    /// is in progress, so a --detached device does not pin startup. Hardware state is IsHardwareReady().
    [[nodiscard]] auto Ready() -> bool override;
    /// Track-change hook, reached only while no cPlayer is attached (live and replay both attach one). Fires
    /// after currentAudioTrack is assigned.
    auto SetAudioTrackDevice(eTrackType Type) -> void override;
    /// Track-change hook fired by cDevice::SetCurrentAudioTrack() in live and replay; the one that fires with
    /// a player attached. On=true (dolby entry) fires BEFORE currentAudioTrack is assigned
    /// (vdr/device.c:1172-1180), so HandleAudioTrackChange() works around it by walking the dolby slots.
    auto SetDigitalAudioDevice(bool On) -> void override;
    [[nodiscard]] auto SetPlayMode(ePlayMode PlayMode)
        -> bool override; ///< Reset state machine and flush on mode transitions
    /// Forward VDR's volume [0..255] to the ALSA renderer (cached for a later attach). 0 writes digital silence
    /// on PCM and passthrough; other values scale PCM only.
    auto SetVolumeDevice(int Volume) -> void override;

  private:
    // ========================================================================
    // === HARDWARE SETUP AND TEARDOWN ===
    // ========================================================================
    /// Open DRM/VAAPI and start decoder/display/audio; shared by Initialize(), Attach() and MakePrimaryDevice()'s
    /// deferred attach. The initState CAS rejects a double attach.
    [[nodiscard]] auto AttachHardware() -> bool;
    auto CloseHardware() -> void;     ///< Close VAAPI device reference and DRM file descriptor
    auto DestroySubsystems() -> void; ///< Shut down decoder, display, and audio in dependency order
    /// Release DRM/VAAPI/ALSA/OSD without touching cControl or the VT; shared by Detach() (SVDRP DETA) and
    /// SetPlayMode(pmExtern).
    auto DetachHardware() -> void;
    [[nodiscard]] auto OpenHardware() -> bool; ///< Open DRM fd, create VAAPI hw device context, find render node
    [[nodiscard]] auto ProbeGpuCapabilities(std::string_view renderNode)
        -> bool; ///< Query VAAPI decode profiles and VPP filter capabilities
    /// Before the audio opens: switch the CRTC off and wait, bounded, until the sound card powers down. Intel HDMI
    /// audio can get stuck sending every bitstream as silent PCM after a TrueHD/DTS-HD stop, and only that power
    /// cycle clears it. The display's first modeset lights the CRTC again.
    auto ResetHdmiAudio() -> void;
    [[nodiscard]] auto SelectDrmConnector()
        -> bool; ///< Scan connectors, pick a display mode, and store crtcId/connectorId
    /// SelectDrmConnector() helper: validate one connector, pick its mode (exact; else, with @p allowModeFallback,
    /// PREFERRED then first) and latch activeMode/crtcId/connectorId/connectorName.
    [[nodiscard]] auto TryAcceptConnector(drmModeConnector *connector, bool allowModeFallback, drmModeRes *resources)
        -> bool;

    // ========================================================================
    // === DISPLAY MODE STATE (caller holds displayModeMutex) ===
    // ========================================================================
    /// Run the matcher and stage the winner. Caller holds displayModeMutex and has cleared the
    /// scope/policy/stability gates; this applies only the rate limit.
    auto ApplyDisplayModePolicyLocked(StreamModeRequest request, PlaybackSource source, uint64_t nowMs) -> void;
    /// Arm @p request, due for PollPendingDisplayMode() at @p dueMs (non-zero): the end of its stability window,
    /// or the cooldown boundary of a throttled switch. Caller holds displayModeMutex.
    auto ArmModeCandidateLocked(const StreamModeRequest &request, uint64_t nowMs, uint64_t dueMs) -> void;
    /// Disarm the stability window. Caller holds displayModeMutex. Arm/disarm are the only writers, so
    /// modeCandidateDueMs never drifts from modeCandidate.
    auto DisarmModeCandidateLocked() -> void;
    /// Hand the output back to defaultMode when mode switching is not in charge of the current source. Caller
    /// holds displayModeMutex.
    auto RestoreDefaultModeLocked(uint64_t nowMs) -> void;
    [[nodiscard]] auto SelectStereoTwinLocked(const drmModeModeInfo &mode) const
        -> drmModeModeInfo; ///< @p mode's 3D twin for mediaStereo3d if the connector has one, else @p mode

    // ========================================================================
    // === AUDIO CODEC DETECTION ===
    // ========================================================================
    /// Log and re-detect audio on a track change. @p enteringDolby: the SetDigitalAudioDevice(true) hook,
    /// which VDR fires BEFORE assigning currentAudioTrack.
    auto HandleAudioTrackChange(bool enteringDolby) -> void;
    /// Drop the cached audio codec id and any in-flight 2-of-2 confirmation, so the next PlayAudio() packet
    /// re-runs codec detection.
    auto ResetAudioCodecState() -> void;

    // ========================================================================
    // === PES TIMELINE ===
    // ========================================================================
    /// Map @p pts back to the 33-bit domain VDR and the stream count in. Mediaplayer positions pass unchanged.
    [[nodiscard]] auto ToPesDomain(int64_t pts) const noexcept -> int64_t;
    /// Place a 33-bit PES @p pts next to the last PES of either stream, so the 26.5 h wrap is no jump downstream.
    /// May go below 0 right after a wrap; NOPTS passes.
    [[nodiscard]] auto UnwrapPesPts(int64_t pts) noexcept -> int64_t;

    // ========================================================================
    // === PLAYBACK ===
    // ========================================================================
    /// Drop everything queued and the codec state, keep the hardware. Clear() without its log line, which would bury
    /// the unexpected callers under one per channel change.
    auto FlushPlayback() -> void;

    // ========================================================================
    // === REPLAY FEED ===
    // ========================================================================
#if APIVERSNUM >= 30014
    /// Clear() / SetPlayMode(): end the draining state (DrainDevice() contract); logs if a drain was pending.
    auto CancelEosDrain(const char *by) noexcept -> void;
#endif
    /// Poll() gate: true when the decoder can take another packet. Trick mode (@p currentSpeed != 0) also waits
    /// for the per-frame pacing timer; normal play also checks the audio high-water and the trick-exit grace.
    [[nodiscard]] auto HasFeedSpace(int currentSpeed) const -> bool;
    /// Replay data after DrainDevice() finished: reset the drain state, so the real EOF requests its own codec
    /// drain (a growing recording can resume without a Clear()).
    auto NoteDataAfterEosDrain() noexcept -> void;
    /// PlayAudio()'s trick branch for an audio-only replay: paces cDvbPlayer's feed and latches the step PTS for
    /// GetSTC(); audio stays dropped. Returns as PlayAudio() does (0 = not due yet).
    [[nodiscard]] auto PlayTrickAudio(const uchar *Data, int Length) -> int;
    /// Clear the replay EOF-repeat baseline; call on every replay-audio timeline reset (API < 30014).
    auto ResetReplayAudioEofBaseline() noexcept -> void;

    // ========================================================================
    // === BLACK FRAMES AND NO-VIDEO SCREENS ===
    // ========================================================================
    /// Compose the radio splash text (channel name + present EPG title) and report the present event id
    /// (0 = none). Live only; takes VDR's Channels/Schedules read locks. Empty text means plain black.
    [[nodiscard]] auto BuildRadioSplashText(uint32_t &presentEventId) const -> std::string;
    /// True iff the current channel carries a CA id, so the radio path leaves it to the encrypted watchdog
    /// instead of painting a silent radio splash.
    [[nodiscard]] static auto IsCurrentChannelEncrypted() -> bool;
    /// Decode-loop tick (it runs even when a scrambled channel delivers no PES): once the grace elapses on a live
    /// channel with nothing decoding, show the encrypted notice. A cheap no-op until a play mode arms it.
    auto PollEncryptedNotice() -> void;
    /// Decoder-tick half of radio detection: resolves radio versus encrypted and refreshes the splash.
    /// PlayAudio() only raises radioCheckPending: on the receiver thread it holds cDevice::mutexReceiver, and
    /// taking the Channels lock there inverts against GetDevice()->Priority() (mutexReceiver under Channels).
    auto PollRadioSplash() -> void;
    /// Paint the radio splash and record the depicted EPG event. @p force paints always (channel entry);
    /// otherwise only when the present event changed.
    auto RefreshRadioSplash(bool force) -> void;
    auto ResetNoVideoMonitors() noexcept
        -> void; ///< Clear all radio-splash + encrypted-notice state; call on every lifecycle boundary.
    /// Paint "Channel N - <name> / encrypted" over black, only when the current channel has a CA id and nothing
    /// (neither video nor audio) decodes; no-op otherwise.
    auto ShowEncryptedNotice() -> void;
    /// Submit a VAAPI NV12 black surface, optionally with centered text baked into the luma plane. False means
    /// it never reached the display queue (the caller may retry).
    [[nodiscard]] auto SubmitBlackFrame(std::string_view centerText = {}) -> bool;
    /// Upload @p swFrame (output-size NV12 or P010) to a one-shot VAAPI surface and queue it with @p hdr staged
    /// for the same commit. False when it never reached the display queue.
    [[nodiscard]] auto SubmitSoftwareFrame(const AVFrame *swFrame, const HdrStreamInfo &hdr) -> bool;

    // ========================================================================
    // === STILL PICTURES ===
    // ========================================================================
    /// The decoder's HDR gate for a still of @p kind: hdrMode, the KMS prerequisites and (Auto) the sink's EDID.
    [[nodiscard]] auto IsHdrStillOutputAllowed(StreamHdrKind kind) const noexcept -> bool;
    /// Render and queue the held still for the current output mode; records the mode generation it fits.
    /// stillMutex held.
    [[nodiscard]] auto PaintHeldStillLocked() -> bool;
    auto PollHeldStill() -> void; ///< Decoder tick: repaint the held still and radio splash a mode change dropped

    // ========================================================================
    // === STREAM-START TRACE ===
    // ========================================================================
    /// Arm the stream-start trace (SetPlayMode()); a no-op unless IsTraceEnabled(). @p withDisplay is false for
    /// audio-only modes, which never produce a video frame for the display milestone.
    auto ArmStartTrace(uint64_t epochMs, bool withDisplay) -> void;
    auto DisarmStartTrace() noexcept -> void; ///< Drop pending milestones (pmNone, detach).

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    cMutex audioVolumeMutex; ///< Orders SetVolumeDevice() against attach publication
    /// Serializes the display-mode debounce state and the connector mode lists: EvaluateDisplayMode() is
    /// reached from the decode, player and main threads, SVDRP MODE from its own.
    mutable cMutex displayModeMutex;
    /// Serializes still renders (the demux thread's PresentStill() against the tick's repaint, so an older still
    /// never lands over a newer one) and guards the held still (STILL PICTURES). Before vaDriverMutex.
    cMutex stillMutex;

    // ========================================================================
    // === HARDWARE ===
    // ========================================================================
    drmModeModeInfo activeMode{}; ///< Selected DRM display mode
    uint32_t connectorId{};       ///< DRM connector ID
    /// Full mode list of the selected connector, captured by the attach scan and not re-enumerated while
    /// attached: a fresh drmModeGetConnector() forces DDC and costs 100-500 ms per port (seconds on a
    /// CEC-standby sink).
    std::vector<drmModeModeInfo> connectorModes;
    std::string connectorName; ///< Selected connector: -c or auto-latched; empty = auto
    /// connectorName came from -c (sticky); an auto-latched name is cleared by DetachHardware() so the next
    /// attach re-selects.
    bool connectorUserSupplied{false};
    uint32_t crtcId{};             ///< DRM CRTC ID
    drmModeModeInfo defaultMode{}; ///< Mode chosen at attach: matcher fallback, ResetDisplayModeToDefault() target
    int drmFd{-1};                 ///< DRM primary node fd
    std::string drmPath;           ///< DRM primary device path
    std::vector<DisplayModeCandidate> modeCandidates; ///< connectorModes digested for matching
    VaapiContext vaapi{};                             ///< Shared VAAPI context

    // ========================================================================
    // === ATTACH STATE ===
    // ========================================================================
    /// True from a hardware-releasing SetPlayMode(pmExtern) to the next SetPlayMode(), which then re-attaches.
    std::atomic<bool> externActive{false};
    std::atomic<int> initState{0};            ///< 0=detached, 1=pending, 2=ready
    std::atomic<bool> startupComplete{false}; ///< Gates deferred-attach against --detached

    // ========================================================================
    // === OSD SIZE ===
    // ========================================================================
    int osdHeight{}; ///< Cached display height (px)
    /// Display mode generation of the osdWidth/osdHeight cache; a mismatch invalidates it, so VDR's 1 Hz
    /// UpdateOsdSize() poll sees the new size after a modeset.
    uint64_t osdModeGeneration{};
    int osdWidth{}; ///< Cached display width (px)

    // ========================================================================
    // === AUDIO ===
    // ========================================================================
    std::atomic<AVCodecID> audioCodecId{AV_CODEC_ID_NONE}; ///< Active audio codec
    std::string audioDevice;                               ///< ALSA device name
    std::atomic<int> audioVolume{255}; ///< Last SetVolumeDevice() value; survives DETA for the next renderer
    /// Turns HandleAudioTrackChange() off while the mediaplayer owns audio (its track switches go through
    /// cVaapiPlayer::SetAudioTrack).
    std::atomic<bool> mediaplayerAudioActive{false};
    /// What TogglePassthrough() turns back on: the mode it last left.
    std::atomic<PassthroughMode> passthroughResumeMode{PassthroughMode::Auto};
    /// Set by MakePrimaryDevice(true): SetPrimaryDevice()'s next SetVolumeDevice() carries the raw volume.
    std::atomic<bool> rawVolumePending{false};

    // ========================================================================
    // === AUDIO CODEC DETECTION ===
    // ========================================================================
    /// Deadline (walltime ms, 0 = inactive) until which PlayAudio() drops non-private_stream_1 audio PES. Armed
    /// by the dolby-ENTRY hook, which VDR fires BEFORE assigning currentAudioTrack: until then PlayTs() still
    /// routes the OLD PID, whose decisive PES would win the codec vote for the codec being left. Cleared by the
    /// first private_stream_1 PES or the deadline, so an unusual mux costs a hiccup, not the audio.
    std::atomic<uint64_t> audioAwaitDolbyUntilMs{0};
    std::atomic<AVCodecID> audioCodecCandidate{AV_CODEC_ID_NONE}; ///< Pending 2-of-2 audio codec confirm
    std::atomic<int> audioCodecCandidateCount{0};                 ///< Confirmation count for audioCodecCandidate
    /// AAC-LATM fallback window for DetectAudioCodec() (see DEVICE_AUDIO_DETECT_WINDOW_BYTES). Owned by the
    /// PlayAudio feed thread; reset paths invalidate it through audioDetectGen instead of touching it.
    std::vector<uint8_t> audioDetectBuffer;
    /// Bumped by ResetAudioCodecState() to invalidate the window across threads without racing the vector.
    std::atomic<uint32_t> audioDetectGen{0};
    uint32_t audioDetectGenSeen{}; ///< PlayAudio's last-seen audioDetectGen; a mismatch clears the window
    /// Detection runs against a FRESH stream: set by SetPlayMode(); cleared by the first codec confirm, an
    /// in-session track change or Clear(), and a sink-forced re-detect. Nothing stale precedes a fresh stream's
    /// first PES, so PlayAudio() may confirm a chained detection from one payload and hold the 1-of-2 candidate.
    /// In-session the first PES may still be the OLD PID's: full 2-of-2 across payloads, candidate dropped.
    std::atomic<bool> audioFreshStart{false};
    /// The 1-of-2 candidate PES, held until its codec confirms and then fed ahead of the confirming PES, so
    /// detection costs no audio. Feed-thread-owned; invalidated through audioDetectGen.
    std::vector<uint8_t> audioHeldPayload;
    int64_t audioHeldPts{AV_NOPTS_VALUE}; ///< PTS of audioHeldPayload
    /// This stream has delivered an audio PES. A track hook before it is the stream's initial track assignment
    /// (the fresh-start fast paths survive); any later hook is an in-session switch, even one inside the
    /// detection window, which a "codec already confirmed" test would miss.
    std::atomic<bool> audioPesSeen{false};
    bool dolbyEntryUnresolved{false};         ///< Last hook was a dolby entry that found no dolby track registered
    uint16_t lastHandledAudioPid{};           ///< PID of the last handled hook; dedups PMT-churn repeats
    eTrackType lastHandledAudioTrack{ttNone}; ///< Track of the last handled hook; dedups PMT-churn repeats
    /// Last confirmed audio codec; survives Clear() so a same-codec re-detect after a scrub seek logs nothing. A track
    /// change clears it: the codec line names the new track.
    std::atomic<AVCodecID> previousAudioCodec{AV_CODEC_ID_NONE};

    // ========================================================================
    // === DISPLAY MODE SWITCHING ===
    // ========================================================================
    // The plain members are guarded by displayModeMutex.
    uint64_t lastModeChangeMs{};     ///< Wall clock of the last applied change; enforces the minimum interval
    StreamModeRequest lastRequest{}; ///< Most recently published format; replayed by ReevaluateDisplayMode()
    PlaybackSource lastRequestSource{PlaybackSource::LiveTv}; ///< Source that published lastRequest
    std::atomic<uint32_t> mediaStereo3d{0}; ///< 3D layout the open mediaplayer file declares (DRM_MODE_FLAG_3D_*)
    StreamModeRequest modeCandidate{};      ///< Format currently accumulating toward the stability gate
    /// When modeCandidate is due (stability window end, or a throttled switch's cooldown boundary); 0 = nothing
    /// armed. Atomic because PollPendingDisplayMode() runs every decode-loop iteration, and the common
    /// no-candidate case must not cost a mutex acquisition.
    std::atomic<uint64_t> modeCandidateDueMs{0};
    uint64_t modeCandidateSinceMs{}; ///< When modeCandidate was first observed (0 = none pending)
    /// Wall clock at which an idle output on a non-default mode is handed back to defaultMode; 0 = disarmed.
    /// Covers playback ending into a source that decodes nothing (radio, scrambled, no free tuner), where no
    /// format is published to drive the restore.
    std::atomic<uint64_t> modeIdleRestoreDueMs{0};

    // ========================================================================
    // === PLAYBACK ===
    // ========================================================================
    std::atomic<unsigned> clearsSinceLog{0}; ///< Clear()s coalesced since the last burst log
#if APIVERSNUM >= 30014
    /// DrainDevice() cycle: 0 = none, DEVICE_EOS_DRAIN_REPORTED = requested and drained, else cTimeMs::Now() of
    /// the request. One RequestEosDrain() per cycle; Clear() and SetPlayMode() cancel it. One atomic, so no
    /// thread sees a torn request/start pair.
    std::atomic<uint64_t> eosDrainSinceMs{0};
#endif
    /// One-shot (PlayVideo feed thread; reset on mode changes): a live stream's first keyframe AU is released as
    /// soon as its last PES chunk lands, instead of waiting for the next picture's start code. See PlayVideo().
    std::atomic<bool> firstAuReleasePending{false};
    std::atomic<uint64_t> lastClearLogMs{0}; ///< Walltime of the last Clear() diagnostic log (rate-limit)
    std::atomic<uint64_t> lastFlushMs{0};    ///< Walltime of the last FlushPlayback() (diagnostic)
#if APIVERSNUM < 30014
    /// PTS of the last replay audio PES queued, 90 kHz. At EOF cDvbPlayer re-pushes the last PES; decoding the
    /// repeats keeps the DAC clock alive, so radio replay never hits VDR's StuckAtEof, while dropping an exact
    /// repeat lets the clock stall. Reset via ResetReplayAudioEofBaseline() on every replay-audio timeline
    /// break. From API 30014 on Drain() plays the tail out and nothing is re-pushed.
    std::atomic<int64_t> lastReplayAudioPts{AV_NOPTS_VALUE};
#endif
    std::atomic<bool> liveMode{false}; ///< True in Transfer Mode (live TV)
    std::atomic<bool> paused{false};   ///< True while frozen via Freeze()
    /// Last PES PTS on the unwrapped timeline (feed threads), 90 kHz; AV_NOPTS_VALUE = the next PES starts it.
    /// Reset by Clear() and DetachHardware().
    std::atomic<int64_t> pesPtsReference{AV_NOPTS_VALUE};
    /// PTS of the last step PlayTrickAudio() let through, 90 kHz; AV_NOPTS_VALUE = none. The audio-only replay's
    /// trick STC (read only while trickSpeed != 0) and the pacing hold's previous-step reference. Reset by
    /// Clear(), TrickSpeed(), SetPlayMode(pmNone) and DetachHardware().
    std::atomic<int64_t> trickAudioPts{AV_NOPTS_VALUE};
    std::atomic<int> trickSpeed{0};                        ///< VDR trick speed; 0 = normal
    std::atomic<AVCodecID> videoCodecId{AV_CODEC_ID_NONE}; ///< Active video codec
    /// zapcache's SpliceArmed(), null without zapcache. Plain pointers: set once in Start(), before any live switch.
    bool (*zapCacheArmed)(){nullptr};
    /// zapcache's Splice(): plays what it buffered since the last I-frame ahead of the new channel's first packet.
    int (*zapCacheSplice)(const uchar *, int, int (*)(void *, const uchar *, int), void *){nullptr};

    // ========================================================================
    // === STREAM-START TRACE ===
    // ========================================================================
    StreamStartTrace startTrace; ///< Device-side stream-start milestones; decoder, audio and display share its epoch
    /// Video PES since Arm: how deep into a GOP the switch landed (the first keyframe PES is the N-th).
    /// Counted only while that milestone is pending, so steady state pays nothing.
    std::atomic<uint32_t> traceVideoPesCount{0};

    // ========================================================================
    // === BLACK FRAMES AND NO-VIDEO SCREENS ===
    // ========================================================================
    /// Encrypted-notice grace deadline (cTimeMs::Now() clock; 0 = disarmed), armed by SetPlayMode(). ONE word on
    /// purpose: the decoder tick outlives play modes, so it disarms/claims by CAS against the deadline it saw. A
    /// concurrent re-arm stores a strictly later value an expired observation never matches, so a fresh arm is
    /// never canceled (see PollEncryptedNotice()).
    std::atomic<uint64_t> encryptedDeadlineMs{0};
    bool inStillPicture{false};                 ///< Re-entry guard for cDevice::StillPicture
    std::atomic<bool> radioBlackPending{false}; ///< Awaiting radio-only channel detection
    cTimeMs radioBlackTimer;                    ///< Radio-mode detection timeout
    std::atomic<bool> radioCheckPending{false}; ///< PlayAudio saw no video after the grace; PollRadioSplash resolves it
    std::atomic<bool> radioSplashActive{false}; ///< A refreshable radio (no-video) splash is on screen
    std::atomic<uint32_t> radioSplashEventId{0}; ///< EPG id last queued into the radio splash; top values = empty/dirty
    std::atomic<uint64_t> radioSplashGeneration{0}; ///< Mode generation the radio splash was last painted for
    cTimeMs radioSplashPoll; ///< Next EPG re-check; touched only on the decoder tick thread (PollRadioSplash)

    // ========================================================================
    // === STILL PICTURES ===
    // ========================================================================
    std::string stillCaption;                     ///< Caption of the held still
    std::atomic<uint64_t> stillGeneration{0};     ///< Mode generation the held still was painted for
    std::atomic<bool> stillHeld{false};           ///< A still is held for repainting
    std::shared_ptr<const StillImage> stillImage; ///< Picture of the held still; null for a caption on black
    uint64_t stillPaintAttemptGeneration{0};      ///< Mode generation stillPaintAttempts counts for
    int stillPaintAttempts{0};                    ///< Paints of the held still in stillPaintAttemptGeneration

    // ========================================================================
    // === SUBSYSTEMS ===
    // ========================================================================
    // Declared last, so the members they use outlive them.
    std::unique_ptr<cAudioProcessor> audioProcessor; ///< Threaded ALSA renderer
    std::unique_ptr<cVaapiDecoder> decoder;          ///< Threaded VAAPI decoder
    std::unique_ptr<cVaapiDisplay> display;          ///< DRM page-flip display manager
    /// Ambient-light sender (hyperion.h); reads the display, so DestroySubsystems() stops it first.
    std::unique_ptr<cHyperionClient> hyperion;
    /// DVD subpicture decoder (subtitle.h); draws through the OSD provider like any OSD. Created in the ctor so
    /// players on any thread share one instance without a creation race.
    std::unique_ptr<cVaapiSpuDecoder> spuDecoder;
    /// Attaches VDR's transfer player at the channel switch instead of on the next main-loop pass
    /// (cVaapiSwitchAttacher in device.cpp). Created in the ctor, unregistered first thing in the dtor.
    std::unique_ptr<cStatus> switchAttacher;
};

#endif // VDR_VAAPIVIDEO_DEVICE_H
