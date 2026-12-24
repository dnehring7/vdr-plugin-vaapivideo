// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file display.h
 * @brief Zero-copy VAAPI->DRM display: PRIME import, atomic mode-setting, and page-flip pacing.
 */

#ifndef VDR_VAAPIVIDEO_DISPLAY_H
#define VDR_VAAPIVIDEO_DISPLAY_H

#include "caps.h"
#include "common.h"
#include "config.h"
#include "filter.h" // FilterGraphToken (DrmFramebuffer keeps the producing VPP graph alive)

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/osd.h>
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

struct VaapiFrame;

// ============================================================================
// === ATOMIC REQUEST ===
// ============================================================================

/// RAII wrapper around a DRM atomic request: accumulates (object, property, value) triples for one commit.
class AtomicRequest {
  public:
    AtomicRequest();           ///< Allocates; if that fails, AddProperty() sets HasFailed().
    ~AtomicRequest() noexcept; ///< Frees the request.
    ///@{
    AtomicRequest(const AtomicRequest &) = delete; ///< Owns the libdrm request: no copies, no moves.
    AtomicRequest(AtomicRequest &&) noexcept = delete;
    auto operator=(const AtomicRequest &) -> AtomicRequest & = delete;
    auto operator=(AtomicRequest &&) noexcept -> AtomicRequest & = delete;
    ///@}

    // ========================================================================
    // === STAGING ===
    // ========================================================================
    /// Append (objId, propId, value); propId 0 (an optional property this driver lacks) is skipped silently.
    auto AddProperty(uint32_t objId, uint32_t propId, uint64_t value) -> void;
    /// Borrowed libdrm handle for drmModeAtomicCommit(); valid only while this object lives.
    [[nodiscard]] auto GetHandle() const noexcept -> drmModeAtomicReq *;
    [[nodiscard]] auto GetPropertyCount() const noexcept -> int; ///< Staged triples; 0 = the commit is a no-op
    [[nodiscard]] auto HasFailed() const noexcept -> bool;       ///< True if any requested property could not be staged

  private:
    // ========================================================================
    // === STATE ===
    // ========================================================================
    bool failed{};               ///< True once alloc or a property append failed (request incomplete)
    int propCount{};             ///< Triples staged so far
    drmModeAtomicReq *request{}; ///< Owned DRM atomic request handle
};

// ============================================================================
// === PLACEMENT HELPER ===
// ============================================================================

/// FitVideoToRect() result, in viewport coordinates. All fields are zero on invalid input (test `width == 0`).
struct VideoPlacement {
    uint32_t destX{};  ///< Top-left X in viewport coordinates (even).
    uint32_t destY{};  ///< Top-left Y in viewport coordinates (even).
    uint32_t height{}; ///< Scaled height (even, >= 2).
    uint32_t width{};  ///< Scaled width (even, >= 2).
};

/// DAR-preserving fit of (srcWidth x srcHeight) into @p rect, centered, 2-px aligned for
/// NV12/P010 chroma. Returns an empty placement on invalid input or a rect smaller than 2x2.
[[nodiscard]] auto FitVideoToRect(uint32_t srcWidth, uint32_t srcHeight, const cRect &rect) noexcept -> VideoPlacement;

// ============================================================================
// === VAAPI DISPLAY ===
// ============================================================================

/// Zero-copy VAAPI->DRM display: imports decoded surfaces as PRIME framebuffers and flips them at the
/// refresh rate, with the OSD plane in the same atomic commit (both planes switch on one vblank).
///
/// SubmitFrame(), SetOsd(), BeginStreamSwitch() and EndStreamSwitch() are safe from any thread; Initialize()
/// and Shutdown() must run on the same thread. Lock order: importMutex -> vaDriverMutex; importMutex ->
/// bufferMutex -> vaDriverMutex (a framebuffer released under bufferMutex may free a retired VPP graph).
/// bufferMutex and vaDriverMutex may precede the leaf mutexes videoRectMutex, osdMutex, hdrStateMutex and
/// modeRequestMutex, which are never nested with each other. See display.cpp.
class cVaapiDisplay : public cThread {
  public:
    cVaapiDisplay();                    ///< No DRM and no thread until Initialize().
    ~cVaapiDisplay() noexcept override; ///< Calls Shutdown().
    ///@{
    cVaapiDisplay(const cVaapiDisplay &) = delete; ///< Owns the KMS state and page-flip thread: no copies, no moves.
    cVaapiDisplay(cVaapiDisplay &&) noexcept = delete;
    auto operator=(const cVaapiDisplay &) -> cVaapiDisplay & = delete;
    auto operator=(cVaapiDisplay &&) noexcept -> cVaapiDisplay & = delete;
    ///@}

    // ========================================================================
    // === NESTED TYPES ===
    // ========================================================================
    /// OSD plane geometry, staged by SetOsd() and committed with the next frame (same vblank as the video).
    struct OsdOverlay {
        uint32_t fbId{};   ///< KMS FB object ID; 0 = plane hidden
        uint32_t height{}; ///< Overlay height in pixels
        uint32_t width{};  ///< Overlay width in pixels
        int32_t x{};       ///< Left edge relative to display origin
        int32_t y{};       ///< Top edge relative to display origin
    };

    /// RefShownSurface() result.
    struct ShownSurface {
        /// Keeps the producing VPP graph alive while `frame` is held (see FilterGraphToken). Declared first, so
        /// it is released after the frame.
        FilterGraphToken graphToken;
        std::unique_ptr<AVFrame, FreeAVFrame> frame; ///< VAAPI surface ref; null when unchanged or no video
        StreamHdrKind hdrKind{StreamHdrKind::Sdr};   ///< Connector HDR state the frame is shown with
        uint64_t serial{};                           ///< Commit serial of the video picture; 0 = no video
    };

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    /// Set up planes, cache DRM property IDs, program the initial display mode, start the thread.
    [[nodiscard]] auto Initialize(int fileDescriptor, AVBufferRef *hwDevice, uint32_t crtcIdentifier,
                                  uint32_t connectorIdentifier, const drmModeModeInfo &displayMode) -> bool;
    [[nodiscard]] auto IsInitialized() const noexcept -> bool; ///< True once Initialize() has the planes and thread up
    auto Shutdown() -> void; ///< Stop the thread, blank both planes, deactivate the CRTC, release all; idempotent

    // ========================================================================
    // === SHARED RESOURCES ===
    // ========================================================================
    /// Borrowed DRM fd (cVaapiDevice owns it); callers must not close it.
    [[nodiscard]] auto GetDrmFd() const noexcept -> int { return drmFd; }
    /// Mutex serializing VA-driver calls between display and decoder: one VADisplay may not be driven
    /// from two threads at once.
    [[nodiscard]] auto GetVaDriverMutex() noexcept -> cMutex & { return vaDriverMutex; }

    // ========================================================================
    // === FRAMES ===
    // ========================================================================
    /// Time until Action() next takes a frame from the queue (90 kHz): right after the coming page flip once the
    /// next vblank is reserved, 0 while the pick is due. std::nullopt without a recent flip (no picks to predict).
    [[nodiscard]] auto EstimateNextPickDelay90k() const noexcept -> std::optional<int64_t>;
    /// Time until a frame submitted now is on screen (90 kHz), from the last page flip: the next vblank,
    /// or the one after once the display has picked a frame or repeat for it. 0 without a flip in the last
    /// refresh period.
    [[nodiscard]] auto EstimateScanoutDelay90k() const noexcept -> int64_t;
    /// Lock-free pendingFrames depth. The decoder releases only at 0: deeper queueing is lag the sync
    /// cannot see.
    [[nodiscard]] auto GetPendingDepth() const noexcept -> size_t {
        return pendingDepth.load(std::memory_order_acquire);
    }
    /// Download the surface on screen (the last committed one once its flip has landed) as an NV12/P010
    /// AVFrame, with the connector HDR state it is shown with in @p hdrKind. Returns nullptr, and logs why,
    /// when no frame is on screen (none yet, mode change, window off-screen) or the download fails.
    [[nodiscard]] auto GrabDisplayedFrame(StreamHdrKind &hdrKind) -> std::unique_ptr<AVFrame, FreeAVFrame>;
    /// True from the pop of a submitted frame until its flip has landed (import, commit, VSync wait). EOS
    /// drains count it so the last picture is not cut; the re-presents that follow are not counted.
    [[nodiscard]] auto HasFrameInFlight() const noexcept -> bool {
        return frameInFlight.load(std::memory_order_acquire);
    }
    /// True from RequestDisplayMode() until the display thread has serviced it. Meanwhile the queue is dropped
    /// and SubmitFrame() refuses frames, so the decoder holds them.
    [[nodiscard]] auto IsModeChangePending() const noexcept -> bool {
        return modeRequestPending.load(std::memory_order_acquire) || modesetActive.load(std::memory_order_acquire);
    }
    /// Reference the latest committed video picture for the Hyperion client; `frame` stays null while the serial is
    /// still @p lastSerial. No download and no log, unlike GrabDisplayedFrame(), so polling is cheap. A picture kept
    /// up over a stream switch, a notice or black frame, a modeset and an off-screen window count as no video.
    [[nodiscard]] auto RefShownSurface(uint64_t lastSerial) -> ShownSurface;
    /// Hand a decoded frame to the display thread (DISPLAY_PRERENDER_CAPACITY-deep queue).
    /// timeoutMs: -1 = block until a slot opens (VSync backpressure), 0 = non-blocking, >0 = ms.
    [[nodiscard]] auto SubmitFrame(std::unique_ptr<VaapiFrame> frame, int timeoutMs = -1) -> bool;

    // ========================================================================
    // === UNDERRUN HINTS ===
    // ========================================================================
    /// Device paused (cVaapiDevice::Freeze()/Play()): the drain holds on purpose, so the underrun detector
    /// ignores re-presents rather than logging "no new frame for" until its idle catch-all.
    auto SetDevicePaused(bool enable) noexcept -> void { devicePaused.store(enable, std::memory_order_relaxed); }
    /// Decoder is inside a sync-correction sleep (set and cleared around each SleepMs): the underrun
    /// detector ignores the re-presents it causes.
    auto SetSyncSleeping(bool enable) noexcept -> void { syncSleeping.store(enable, std::memory_order_relaxed); }
    /// Decoder paces trick play slowly (cleared when trick mode ends): the underrun detector ignores the
    /// re-presents it causes.
    auto SetTrickActive(bool enable) noexcept -> void { trickActive.store(enable, std::memory_order_relaxed); }

    // ========================================================================
    // === STREAM SWITCH ===
    // ========================================================================
    /// Arm the stream-start trace: the first fresh frame committed to the CRTC, relative to @p epochMs.
    auto ArmStartTrace(uint64_t epochMs) noexcept -> void;
    /// Gate frame delivery and hold importMutex while the codec is torn down; pair with EndStreamSwitch().
    auto BeginStreamSwitch() -> void;
    auto DisarmStartTrace() noexcept -> void; ///< Drop the pending stream-start milestone.
    auto EndStreamSwitch() -> void;           ///< Release importMutex and resume frame delivery after a channel switch.
    /// The FirstPicture service value: stream count << 1, bit 0 once that stream's first picture is committed.
    [[nodiscard]] static auto GetFirstPicture() noexcept -> uint64_t {
        return firstPicture.load(std::memory_order_acquire);
    }

    // ========================================================================
    // === DISPLAY MODE ===
    // ========================================================================
    /// The mode programmed on the CRTC, read under modeRequestMutex (the display thread writes it).
    [[nodiscard]] auto GetActiveMode() const -> drmModeModeInfo;
    /// Bumped once per successful runtime mode change. Consumers cache against it to detect that
    /// the output geometry moved under them (see cVaapiDevice::GetOsdSize).
    [[nodiscard]] auto GetModeGeneration() const noexcept -> uint64_t {
        return modeGeneration.load(std::memory_order_acquire);
    }
    /// The latest RequestDisplayMode() mode, whether queued, programmed or rejected. The device's mode
    /// policy compares against it, so neither an in-flight nor a rejected switch is requested again.
    [[nodiscard]] auto GetRequestedMode() const -> drmModeModeInfo;
    /// Refresh rate (millihertz) the next VPP build should pace for: the latest RequestDisplayMode() rate,
    /// queued or programmed, or the active one after the driver rejected it.
    [[nodiscard]] auto GetTargetRefreshMilliHz() const noexcept -> uint32_t;
    /// Stage @p mode for the display thread to program on its next loop iteration. Non-blocking
    /// and safe from any thread; a second request before the first is serviced replaces it.
    auto RequestDisplayMode(const drmModeModeInfo &mode) -> void;
    /// Consume the "rebuild for the output mode" edge (new geometry, or a rate to re-target). The decoder
    /// polls it once per decode iteration and rebuilds the VPP graph when it fires.
    [[nodiscard]] auto TakeGeometryChange() noexcept -> bool {
        return geometryChanged.exchange(false, std::memory_order_acq_rel);
    }

    // ========================================================================
    // === OUTPUT PROPERTIES ===
    // ========================================================================
    /// Picture aspect the active mode is shown at (16/9 = 1.778), which on the anamorphic SD
    /// timings is NOT hdisplay/vdisplay. Use GetOutputPixelAspect() for the fit math.
    [[nodiscard]] auto GetAspectRatio() const noexcept -> double;
    /// Both dimensions from one load of the packed atomic: separate GetOutputWidth()/GetOutputHeight()
    /// calls can pair a new width with an old height across a mode change.
    auto GetOutputGeometry(uint32_t &width, uint32_t &height) const noexcept -> void;
    /// Active scanout height (px); use GetOutputGeometry() when both dimensions must agree.
    [[nodiscard]] auto GetOutputHeight() const noexcept -> uint32_t;
    /// Scanout pixel aspect: 1:1 on square-pixel timings, 64:45 on a 720x576 flagged 16:9. KMS
    /// scanout is 1:1, so the VPP-fitted framebuffer is the last chance to compensate for it.
    [[nodiscard]] auto GetOutputPixelAspect() const noexcept -> AspectRatio {
        const uint64_t packed = outputPixelAspect.load(std::memory_order_acquire);
        return {.den = static_cast<uint32_t>(packed & 0xFFFFFFFFULL), .num = static_cast<uint32_t>(packed >> 32)};
    }
    /// Active refresh rate rounded to whole Hz. Use GetOutputRefreshMilliHz() wherever 59.94 must
    /// stay distinguishable from 60 (mode matching, fps-filter decision).
    [[nodiscard]] auto GetOutputRefreshHz() const noexcept -> uint32_t;
    /// Active refresh rate in millihertz, computed from the mode timings (not the integer-truncated
    /// drmModeModeInfo::vrefresh, which reports both 59.94 and 60 as 60).
    [[nodiscard]] auto GetOutputRefreshMilliHz() const noexcept -> uint32_t {
        return outputRefreshMilliHz.load(std::memory_order_acquire);
    }
    [[nodiscard]] auto GetOutputWidth() const noexcept -> uint32_t; ///< Scanout width (px); see GetOutputHeight().

    // ========================================================================
    // === VIDEO RECT ===
    // ========================================================================
    /// Thread-safe snapshot of the rect the next VPP build should target (differs from videoRect
    /// only between a ScaleVideo() call and the first fb of the new size).
    [[nodiscard]] auto GetTargetVideoRect() const -> cRect;
    [[nodiscard]] auto GetVideoRect() const -> cRect; ///< Thread-safe snapshot of the active scanout rect.
    /// True when @p rect lies entirely outside the output, so SetVideoRect() detaches the plane rather than
    /// clamp the window to a 2-px sliver. An empty rect means full-screen.
    [[nodiscard]] auto IsVideoRectOffScreen(const cRect &rect) const -> bool;
    /// Rect SetVideoRect() will store: full-screen for empty, otherwise clipped + 2-px aligned.
    [[nodiscard]] auto NormalizeVideoRect(const cRect &rect) const -> cRect;
    /// Stage the target video rect (empty = full-screen; off-screen hides the video). Returns true when
    /// the size changed, so the caller rebuilds the VPP graph.
    [[nodiscard]] auto SetVideoRect(const cRect &rect) -> bool;

    // ========================================================================
    // === OSD ===
    // ========================================================================
    /// Hide the OSD plane only if @p fbId is the staged overlay: destroying a background OSD must not
    /// hide the one that replaced it.
    auto ClearOsdIfActive(uint32_t fbId) -> void;
    /// FB ID of the OSD in scanout after the last landed commit, or 0 when none. GrabImage composites
    /// only that one (several OSDs may be allocated).
    [[nodiscard]] auto GetActiveOsdFbId() const noexcept -> uint32_t;
    /// Stage new OSD geometry; applied on the next video commit (same vblank). Always marks
    /// dirty even for an unchanged fbId: VDR may repaint in-place, requiring FBC/PSR invalidation.
    auto SetOsd(const OsdOverlay &osd) -> void;
    /// Block (up to 500 ms) until @p fbId is no longer in scanout. Called before an OSD dumb buffer is
    /// freed: returning early would let KMS scan freed memory.
    auto WaitForOsdHidden(uint32_t fbId) -> void;

    // ========================================================================
    // === HDR AND 10-BIT OUTPUT ===
    // ========================================================================
    /// True iff every KMS prerequisite for an HDR commit is present: P010 plane, BT.709 and BT.2020
    /// COLOR_ENCODING enums, HDR_OUTPUT_METADATA, a BT2020_YCC Colorspace and max bpc >= 10.
    /// HdrMode::On uses this to bypass the sink EDID gate.
    [[nodiscard]] auto CanDriveHdrPlane() const noexcept -> bool;
    /// HDR classification of the stream currently programmed for scanout. GrabImage tonemaps by it:
    /// the AVFrame's color_trc is unreliable, as av_hwframe_transfer_data strips it on download.
    [[nodiscard]] auto GetActiveHdrKind() const noexcept -> StreamHdrKind;
    /// Request a 10 bpc link for SDR (DeepColorMode::Auto) where the active mode can carry it. A change rides the next
    /// video commit with one link retrain. Thread-safe (hdrStateMutex); callable before Initialize(), whose first
    /// modeset then programs it.
    auto SetDeepColorLink(bool enable) -> void;
    /// Stage HDR signaling for the next atomic commit. Thread-safe (hdrStateMutex).
    auto SetHdrOutputState(const HdrStreamInfo &info) -> void;
    /// True iff P010 improves SDR in the active mode: the link carries 10 bpc, or the driver dithers down to 8.
    [[nodiscard]] auto SupportsDeepColorOutput() const -> bool;
    /// True iff the KMS stack and the sink EDID both support @p kind (HdrMode::Auto). False for Sdr,
    /// which needs no passthrough.
    [[nodiscard]] auto SupportsHdrPassthrough(StreamHdrKind kind) const noexcept -> bool;

  protected:
    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action() -> void override; ///< Display thread: drain DRM events -> map frame -> atomic commit -> wait for flip

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// Owns a KMS framebuffer backed by a VAAPI PRIME surface. Move-only.
    /// Destructor release order: AVFrame -> FB -> GEM (reversing this is a kernel use-after-free),
    /// then graphToken with the rest of the members (a VA-driver use-after-free if reversed).
    struct DrmFramebuffer {
        DrmFramebuffer() = default;                      ///< Empty; owns nothing.
        ~DrmFramebuffer() noexcept;                      ///< Releases in the order above.
        DrmFramebuffer(const DrmFramebuffer &) = delete; ///< Single owner: move only.
        DrmFramebuffer(DrmFramebuffer &&other) noexcept; ///< Steals fb/GEM ownership; @p other is left invalid
        auto operator=(const DrmFramebuffer &) -> DrmFramebuffer & = delete; ///< Single owner: move only.
        /// Releases our own fb in destructor order first, then steals @p other's.
        auto operator=(DrmFramebuffer &&other) noexcept -> DrmFramebuffer &;

        // ====================================================================
        // === QUERIES ===
        // ====================================================================
        /// True once the FB is registered with KMS (safe to reference from a commit).
        [[nodiscard]] auto IsValid() const noexcept -> bool { return fbId != 0; }

        // ====================================================================
        // === DATA ===
        // ====================================================================
        bool deep{};          ///< P010 (10-bit) layout: the OSD bandwidth rule keys on it, not on HDR
        int drmFd{-1};        ///< Borrowed DRM fd (cVaapiDevice owns it)
        uint32_t fbId{};      ///< KMS FB object ID; 0 = invalid/unregistered
        AVFrame *frame{};     ///< Owned AVFrame keeping the VA surface ref alive for KMS scanout
        uint32_t gemHandle{}; ///< GEM BO handle imported from the PRIME fd
        /// Moved in from the VaapiFrame with `frame`: keeps the producing VPP graph alive while we
        /// hold its surface (see FilterGraphToken). Released after `frame` (dtor body order).
        FilterGraphToken graphToken;
        uint32_t height{};   ///< Full surface height (may include codec padding beyond crop)
        uint64_t modifier{}; ///< DRM format modifier (tiling/compression layout)
        uint32_t width{};    ///< Full surface width (may include codec padding beyond crop)
    };

    /// Cached DRM atomic property IDs for a single display plane. Populated once by
    /// BindDrmPlane(); IDs are stable for the lifetime of the DRM device fd.
    struct DrmPlaneProps {
        uint32_t colorEncoding{};              ///< COLOR_ENCODING prop ID (YUV colorimetry override)
        uint64_t colorEncodingBt2020{};        ///< "ITU-R BT.2020 YCbCr" enum value
        bool colorEncodingBt2020Valid{};       ///< True when BT.2020 enum was resolved
        uint64_t colorEncodingBt709{};         ///< "ITU-R BT.709 YCbCr" enum value
        bool colorEncodingBt709Valid{};        ///< True when BT.709 enum was resolved
        uint32_t colorRange{};                 ///< COLOR_RANGE prop ID
        uint64_t colorRangeLimited{};          ///< "YCbCr limited range" enum value
        bool colorRangeValid{};                ///< True when limited-range enum was resolved
        uint32_t crtcH{};                      ///< CRTC_H prop ID (dest rect height, pixels)
        uint32_t crtcId{};                     ///< CRTC_ID prop ID
        uint32_t crtcW{};                      ///< CRTC_W prop ID (dest rect width, pixels)
        uint32_t crtcX{};                      ///< CRTC_X prop ID (dest rect X offset, pixels)
        uint32_t crtcY{};                      ///< CRTC_Y prop ID (dest rect Y offset, pixels)
        uint32_t fbId{};                       ///< FB_ID prop ID
        uint32_t pixelBlendMode{};             ///< "pixel blend mode" prop ID; 1=Coverage (straight ARGB from VDR)
        uint32_t srcH{};                       ///< SRC_H prop ID (source crop height, 16.16 fixed-point)
        uint32_t srcW{};                       ///< SRC_W prop ID (source crop width, 16.16 fixed-point)
        uint32_t srcX{};                       ///< SRC_X prop ID (source crop X, 16.16 fixed-point)
        uint32_t srcY{};                       ///< SRC_Y prop ID (source crop Y, 16.16 fixed-point)
        bool supportsP010{};                   ///< IN_FORMATS blob lists DRM_FORMAT_P010 (required for HDR passthrough)
        uint32_t type{DRM_PLANE_TYPE_OVERLAY}; ///< DRM_PLANE_TYPE_PRIMARY / _OVERLAY / _CURSOR
        uint32_t zpos{};                       ///< zpos prop ID; never written at commit time (see AppendOsdPlane)
    };

    /// Connector property IDs and enum values for HDR output signaling, from ProbeHdrCapabilities().
    /// A zero ID means the driver lacks that property, and commits skip it (SDR still works).
    struct HdrConnectorProps {
        uint32_t colorFormat{};         ///< "color format" enum prop ID; 0 unless both values below exist
        uint64_t colorFormatAuto{};     ///< "AUTO" enum value
        uint64_t colorFormatYuv420{};   ///< "YUV 4:2:0" enum value
        uint32_t colorspace{};          ///< "Colorspace" enum prop ID
        uint64_t colorspaceBt2020Ycc{}; ///< "BT2020_YCC" enum value
        uint64_t colorspaceDefault{};   ///< "Default" enum value
        bool colorspaceValid{};         ///< True iff both enums resolved AND are distinct (same value -> unusable)
        uint32_t hdrOutputMetadata{};   ///< "HDR_OUTPUT_METADATA" blob prop ID
        uint32_t maxBpc{};    ///< "max bpc" range prop ID; 0 when range has < 2 values (clamp(10,0,0)=0 rejected)
        uint64_t maxBpcMax{}; ///< Maximum bpc from the range property
        uint64_t maxBpcMin{}; ///< Minimum bpc from the range property
    };

    /// What the connector is asked to put on the wire.
    struct LinkFormat {
        uint64_t bpc{}; ///< "max bpc"; 0 = the property is absent or not written yet
        bool yuv420{};  ///< YCbCr 4:2:0 instead of the driver's choice

        [[nodiscard]] auto operator==(const LinkFormat &) const -> bool = default; ///< Same request: no retrain
    };

    /// Cached CRTC and connector property IDs needed for ALLOW_MODESET commits.
    /// Populated once by LoadDrmProperties().
    struct ModesetProps {
        uint32_t connectorCrtcId{}; ///< Connector CRTC_ID prop ID
        uint32_t crtcActive{};      ///< CRTC ACTIVE prop ID
        uint32_t crtcCtm{};         ///< CRTC CTM blob prop ID; 0 = absent
        uint32_t crtcDegammaLut{};  ///< CRTC DEGAMMA_LUT blob prop ID; 0 = absent
        uint32_t crtcGammaLut{};    ///< CRTC GAMMA_LUT blob prop ID; 0 = absent
        uint32_t crtcModeId{};      ///< CRTC MODE_ID blob prop ID
        bool isValid{};             ///< True once CRTC_ID, ACTIVE and MODE_ID are resolved
    };

    // ========================================================================
    // === DRM SETUP ===
    // ========================================================================
    /// Find the planeIndex-th plane supporting @p format on the active CRTC; cache its property IDs.
    /// Prefers HDR-capable planes (P010 + both BT.709 and BT.2020 COLOR_ENCODING) for the NV12 video slot, which on
    /// amdgpu is always the primary plane.
    [[nodiscard]] auto BindDrmPlane(int planeIndex, uint32_t format) -> bool;
    /// Opt in to UNIVERSAL_PLANES + ATOMIC client caps, then cache CRTC and connector prop IDs.
    [[nodiscard]] auto LoadDrmProperties() -> bool;
    /// Populate hdrProps and displayCaps from the connector and EDID. Best-effort: failure
    /// disables HDR only; SDR playback is never affected.
    auto ProbeHdrCapabilities() -> void;

    // ========================================================================
    // === MODE SETTING ===
    // ========================================================================
    /// Add @p link to @p req.
    auto AppendLinkFormat(AtomicRequest &req, const LinkFormat &link) const -> void;
    /// Add the CRTC enable with mode blob @p blobId and no color tables to @p req; @p blankPlanes also clears
    /// both planes.
    auto AppendModeset(AtomicRequest &req, uint32_t blobId, bool blankPlanes) const -> void;
    /// Add @p link and SDR signaling to @p req.
    auto AppendSdrOutput(AtomicRequest &req, const LinkFormat &link) const -> void;
    /// Take the video off the screen: detach its plane, or show blankFb on it where there is one.
    auto AppendVideoBlank(AtomicRequest &req) const -> void;
    /// Program a new display mode via an ALLOW_MODESET commit; resets HDR state to SDR.
    /// @p blankPlanes also detaches both planes in the SAME commit, mandatory for a runtime change:
    /// a framebuffer larger than the incoming mode makes the kernel reject the whole request (EINVAL).
    [[nodiscard]] auto ApplyDisplayMode(const drmModeModeInfo &mode, bool blankPlanes) -> bool;
    /// Service a pending RequestDisplayMode() on the display thread (never any other): drop the frame
    /// queue, run the ALLOW_MODESET commit and invalidate the cached plane properties; on success, also
    /// drop both framebuffers and republish the output geometry.
    auto PerformDisplayModeChange() -> void;
    /// A black framebuffer of @p width x @p height; invalid (and logged) when the driver refuses one.
    [[nodiscard]] auto CreateBlankFb(uint32_t width, uint32_t height) const -> DrmFramebuffer;
    /// Publish @p mode's geometry to the lock-free getters and remap the scanout rects into the
    /// new mode. Shared by Initialize() and PerformDisplayModeChange().
    auto PublishOutputGeometry(const drmModeModeInfo &mode) -> void;
    /// Display thread only: re-commit our mode blob after another client replaced it. True after a restore.
    [[nodiscard]] auto RestoreDisplayMode() -> bool;
    /// The link request for a mode that carries 10 bpc as @p deepLink. SDR (not @p hdr) gets 10 bpc only when
    /// @p deepRequested.
    [[nodiscard]] auto SelectLinkFormat(DeepLink deepLink, bool hdr, bool deepRequested) const noexcept -> LinkFormat;

    // ========================================================================
    // === PRESENTATION ===
    // ========================================================================
    /// If staged HDR state differs from applied, append HDR_OUTPUT_METADATA + Colorspace + link format
    /// to @p req. Returns true when properties were appended. Sets @p failed on blob-alloc error
    /// (caller must abort the commit -- partial HDR metadata produces a green-cast image).
    [[nodiscard]] auto AppendHdrOutputState(AtomicRequest &req, bool &failed) -> bool;
    /// Add OSD plane properties to @p req, clipped to the screen. Returns true iff the commit attaches
    /// @p osd.fbId: false without an OSD plane, or when clipping leaves nothing (a hide is staged then).
    [[nodiscard]] auto AppendOsdPlane(AtomicRequest &req, const OsdOverlay &osd) const -> bool;
    /// Commit the staged OSD alone, for when no video framebuffer exists to carry it (after a mode
    /// change, or on an audio-only stream). Returns true when a commit was submitted.
    [[nodiscard]] auto CommitOsdOnly() -> bool;
    /// Submit an atomic commit. flags==0 selects the nonblocking page-flip path; pass
    /// DRM_MODE_ATOMIC_ALLOW_MODESET for a synchronous transition. EBUSY fails without a log.
    /// @p osdDeepCommit marks a commit touching the OSD plane over a P010 video plane: a NONBLOCK EINVAL
    /// retries under ALLOW_MODESET (CDCLK bump) and latches; if the modeset also fails (or the commit was
    /// already ALLOW_MODESET, such as an HDR transition) it suppresses OSD enables while the plane is P010.
    [[nodiscard]] auto CommitRequest(AtomicRequest &req, uint32_t flags, bool osdDeepCommit = false) -> bool;
    /// Export a VAAPI surface as a KMS framebuffer via PRIME. Takes ownership of vaapiFrame;
    /// the AVFrame ref is transferred to the returned DrmFramebuffer to keep the surface alive.
    [[nodiscard]] auto MapVaapiFrame(std::unique_ptr<VaapiFrame> vaapiFrame) const -> DrmFramebuffer;
    /// Submit a page-flip for @p fb, bundling any pending OSD and HDR change into the same atomic commit.
    [[nodiscard]] auto PresentBuffer(const DrmFramebuffer &fb) -> bool;
    /// Reset the last-committed plane property caches (video plane, OSD blend mode) to their sentinel so
    /// the next commit rewrites them. Shared by Initialize() and PerformDisplayModeChange(). Leaves
    /// lastCommittedOsdFbId alone: it is what KMS scans out and what WaitForOsdHidden() blocks on, so
    /// only a landed commit that detached the OSD plane may clear it (under osdMutex).
    auto ResetPlaneStateCaches() -> void;

    // ========================================================================
    // === PAGE-FLIP EVENTS ===
    // ========================================================================
    /// Poll the DRM fd for up to @p timeoutMs and dispatch what is pending; returns true when events were handled.
    [[nodiscard]] auto DrainDrmEvents(int timeoutMs) -> bool;
    /// libdrm page-flip callback. @p data is the commit serial CommitRequest() passed as user_data.
    static auto HandlePageFlipEvent(int fd, unsigned int seq, unsigned int sec, unsigned int usec, void *data) -> void;
    /// Wait until the consumer drains the in-flight flip or @p timeoutMs elapses. Returns false
    /// only when a stream-switch wait timed out with the flip still pending (teardown returns true:
    /// the result no longer matters). Observe-only: never touches the DRM fd (see the definition).
    [[nodiscard]] auto WaitForPageFlip(int timeoutMs) -> bool;

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    // Lock order first (see the class comment), then the leaf mutexes. Declared before the members they
    // guard, so they outlive them: a framebuffer's graph token takes vaDriverMutex when it is released.
    /// Spans frame import and commit; BeginStreamSwitch() holds it across codec teardown so MapVaapiFrame()
    /// cannot race it.
    mutable cMutex importMutex;
    mutable cMutex bufferMutex; ///< Guards pendingFrames, pendingBuffer, displayedBuffer
    /// Serializes VA-driver calls (display map and grab download, decoder VPP, retired-graph teardown in
    /// FreeFilterGraphLocked on any thread): one VADisplay may not be driven from two threads at once.
    /// Precedes only the leaf mutexes (see the class lock order); the token deleter takes it alone.
    mutable cMutex vaDriverMutex;
    /// Guards stagedHdrState, appliedHdrState, appliedLink, activeDeepLink and deepColorLinkRequested.
    mutable cMutex hdrStateMutex;
    /// Guards modeRequest, modeRequestRejected, modeRequestPending and activeMode (written by the display
    /// thread).
    mutable cMutex modeRequestMutex;
    mutable cMutex osdMutex;       ///< Guards currentOsd, osdDirty, osdGeneration and lastCommittedOsdFbId
    mutable cMutex videoRectMutex; ///< Guards targetVideoRect, videoRect and videoHidden.
    cCondVar frameSlotCond;        ///< Broadcast on every pendingFrames push, pop and clear

    // ========================================================================
    // === DRM OBJECTS ===
    // ========================================================================
    uint32_t connectorId{};         ///< DRM connector object ID
    uint32_t crtcId{};              ///< DRM CRTC object ID
    int drmFd{-1};                  ///< Borrowed DRM fd; lifetime owned by cVaapiDevice
    drmEventContext eventContext{}; ///< libdrm event dispatch table; only page_flip_handler is wired
    AVBufferRef *hwDeviceRef{};     ///< Owned VAAPI hw-device context ref (av_buffer_ref of hwDevice)
    bool isAmdgpu{};                ///< The driver is amdgpu, which differs where no property tells
    uint32_t modeBlobId{};          ///< KMS MODE_ID blob; must outlive CRTC enable, freed in Shutdown()
    ModesetProps modesetProps{};    ///< Cached CRTC + connector prop IDs for modeset commits
    uint32_t osdPlaneId{};          ///< DRM plane object ID for OSD (0 = no overlay plane on this hardware)
    DrmPlaneProps osdProps{};       ///< Cached atomic prop IDs for the OSD plane
    uint32_t videoPlaneId{};        ///< DRM plane object ID for the video plane
    DrmPlaneProps videoProps{};     ///< Cached atomic prop IDs for the video plane

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited{false};   ///< Set by Action() just before return; Shutdown() polls this
    std::atomic<bool> initialized{false}; ///< True after Initialize() succeeds; cleared first in Shutdown()
    std::atomic<bool> isClearing{false};  ///< Set in a stream switch: gates frame imports (Action(), SubmitFrame())
    std::atomic<bool> stopping{false};    ///< Tells Action() to exit; set after isClearing to avoid import/exit race

    // ========================================================================
    // === UNDERRUN HINTS ===
    // ========================================================================
    std::atomic<bool> devicePaused{false}; ///< Mirrors cVaapiDevice::Freeze()/Play(); suppresses the underrun log
    /// cTimeMs::Now() of the latest fresh-frame commit; 0 = none since the last stream switch. Gates the
    /// underrun tracker.
    std::atomic<uint64_t> lastFrameCommitMs{0};
    std::atomic<bool> syncSleeping{false}; ///< Decoder is in a sync-correction sleep; suppresses the underrun log
    std::atomic<bool> trickActive{false};  ///< Decoder in trick play (slow commits expected): no underrun log

    // ========================================================================
    // === DISPLAY MODE ===
    // ========================================================================
    drmModeModeInfo activeMode{}; ///< Currently programmed display mode (guarded by modeRequestMutex)
    /// Holds the video plane dark after a mode change until an fb sized for the new mode arrives (display
    /// thread only): KMS never scales, so a stale-sized fb would be cropped, not shrunk. Cleared by the
    /// first fitting fb or the DISPLAY_MODE_RESIZE_WAIT_MS watchdog.
    bool awaitingResizedFb{};
    /// Foreign MODE_ID (0: CRTC off) RestoreDisplayMode() failed on, so it is not retried (display thread only).
    std::optional<uint64_t> foreignModeBlobId;
    /// Set by PerformDisplayModeChange() when the decoder must rebuild its VPP graph for the output mode (new
    /// size, or a rate to re-target); consumed by TakeGeometryChange().
    std::atomic<bool> geometryChanged{false};
    cTimeMs modeCheckTimer{0};               ///< Paces RestoreDisplayMode() (display thread only)
    std::atomic<uint64_t> modeGeneration{0}; ///< Incremented after every successful runtime mode change
    drmModeModeInfo modeRequest{}; ///< Latest RequestDisplayMode() mode, kept once serviced (modeRequestMutex)
    std::atomic<bool> modeRequestPending{false}; ///< True while modeRequest awaits the display thread
    /// The driver rejected modeRequest: the VPP target rate falls back to activeMode until a new request
    /// (guarded by modeRequestMutex).
    bool modeRequestRejected{false};
    /// Set while the display thread is inside PerformDisplayModeChange(); gates SubmitFrame(). Separate from
    /// isClearing, which BeginStreamSwitch() owns: with one shared flag, whichever finished first would open a
    /// gate it never armed.
    std::atomic<bool> modesetActive{false};
    /// Active display size, packed as (width << 32) | height so GetOutputGeometry() takes both from one
    /// load and never sees a new width beside an old height. The single-value getters load separately.
    std::atomic<uint64_t> outputGeometry{(static_cast<uint64_t>(CONFIG_DISPLAY_WIDTH_DEFAULT) << 32) |
                                         CONFIG_DISPLAY_HEIGHT_DEFAULT};
    /// Scanout pixel aspect of the active mode, packed as (num << 32) | den; 1:1 on every square-pixel
    /// timing. GetAspectRatio() derives the picture aspect from it and the geometry. Published before the
    /// geometry (see PublishOutputGeometry()).
    std::atomic<uint64_t> outputPixelAspect{(1ULL << 32) | 1ULL};
    /// Active refresh rate in millihertz, derived from the mode timings; falls back to 50000 when the mode
    /// reports no clock.
    std::atomic<uint32_t> outputRefreshMilliHz{CONFIG_DISPLAY_REFRESH_DEFAULT_HZ * 1000};
    uint64_t resizeWaitSince{}; ///< cTimeMs::Now() when awaitingResizedFb was set; arms that watchdog.

    // ========================================================================
    // === FRAMES AND PAGE FLIPS ===
    // ========================================================================
    cTimeMs atomicFailureLogCooldown{0}; ///< Rate-limits commit-failure logs; display-thread-only like CommitRequest
    uint64_t commitSerial{}; ///< Bumped per frame made pendingBuffer (bufferMutex); RefShownSurface() reports it
    /// Black, sized for the active mode; amdgpu only, which refuses a CRTC without its primary plane.
    DrmFramebuffer blankFb;
    DrmFramebuffer displayedBuffer; ///< Previous fb: still scanned out until pendingBuffer's flip lands
    /// GetFirstPicture()'s value; written under importMutex. Static, so a display rebuilt by ATTA counts on and
    /// a consumer's snapshot from before cannot match a later stream.
    static inline std::atomic<uint64_t> firstPicture{2};
    /// cTimeMs::Now() when isFlipPending was set, 0 = not pending. Action() force-clears the flag when no event
    /// arrives within DISPLAY_PAGE_FLIP_STUCK_MS (the kernel can swallow one on the first plane attach).
    std::atomic<uint64_t> flipPendingSinceMs{0};
    uintptr_t flipSerial{}; ///< Newest event-bearing commit; only its event confirms pendingBuffer (display thread)
    /// A popped frame has not flipped yet: set before pendingDepth drops, cleared once the flip gate passes
    /// (see HasFrameInFlight()).
    std::atomic<bool> frameInFlight{false};
    std::atomic<bool> isFlipPending{false}; ///< True between commit and page-flip event; Action() waits on this
    /// Last committed fb, on screen once its flip lands; becomes displayedBuffer when the next commit succeeds.
    DrmFramebuffer pendingBuffer;
    /// pendingBuffer is on screen: set by its flip event (at once for a synchronous commit, or when the
    /// watchdog gives up on a lost event), cleared by the next commit. Tells GrabDisplayedFrame() which
    /// buffer is scanned out.
    std::atomic<bool> pendingBufferShown{false};
    /// Lock-free mirror of pendingFrames.size(), stored under bufferMutex on every push, pop and clear (see
    /// GetPendingDepth()).
    std::atomic<size_t> pendingDepth{0};
    /// Up to DISPLAY_PRERENDER_CAPACITY frames awaiting MapVaapiFrame (guarded by bufferMutex).
    std::deque<std::unique_ptr<VaapiFrame>> pendingFrames;
    bool pendingSynthetic{}; ///< pendingBuffer is a painted notice or black frame (guarded by bufferMutex)
    /// Vblank of the last confirmed page flip (CLOCK_MONOTONIC us, cTimeMs's clock), negated once Action() has
    /// picked a frame or a repeat for the next vblank; 0 = unknown (mode change, synchronous commit). One word, so
    /// EstimateScanoutDelay90k() reads time and reservation together. Written by the display thread only.
    std::atomic<int64_t> scanoutPhaseUs{0};
    StreamStartTrace startTrace; ///< Stream-start milestone: first fresh commit after a switch

    // ========================================================================
    // === OSD ===
    // ========================================================================
    OsdOverlay currentOsd{}; ///< OSD staged for the next commit (guarded by osdMutex)
    bool osdDirty{};         ///< currentOsd not yet committed; cleared by the commit that lands its generation
    /// Bumped on every staged OSD change (guarded by osdMutex). A commit clears osdDirty only for the
    /// generation it staged, so a SetOsd() racing the commit stays queued.
    uint64_t osdGeneration{};

    // ========================================================================
    // === VIDEO RECT ===
    // ========================================================================
    /// Requested rect (next VPP build target).
    cRect targetVideoRect{0, 0, static_cast<int>(CONFIG_DISPLAY_WIDTH_DEFAULT),
                          static_cast<int>(CONFIG_DISPLAY_HEIGHT_DEFAULT)};
    /// The requested window lies entirely off-screen: the video plane stays detached until one shows again. Both
    /// rects keep the last visible window, so hiding needs no VPP rebuild.
    bool videoHidden{false};
    /// videoHidden as the last landed commit applied it: no video on screen, so GRAB has no frame to return.
    std::atomic<bool> videoPlaneDetached{false};
    /// Active scanout rect; matches the current fb 1:1. Advances to targetVideoRect once a matching fb arrives,
    /// so old frames keep painting during a rebuild.
    cRect videoRect{0, 0, static_cast<int>(CONFIG_DISPLAY_WIDTH_DEFAULT),
                    static_cast<int>(CONFIG_DISPLAY_HEIGHT_DEFAULT)};

    // ========================================================================
    // === PLANE CACHES ===
    // ========================================================================
    // Last-committed plane property caches: the ~0 sentinel forces a write, and a cache advances only on a
    // landed commit, so a failed one retries next frame.
    uint32_t lastCommittedOsdFbId{};               ///< OSD fbId in scanout after the last landed commit; 0 = none
    uint64_t lastOsdPixelBlendMode{~uint64_t{0}};  ///< OSD plane pixel blend mode last committed
    uint64_t lastVideoColorEncoding{~uint64_t{0}}; ///< Video plane COLOR_ENCODING last committed
    uint64_t lastVideoColorRange{~uint64_t{0}};    ///< Video plane COLOR_RANGE last committed
    uint64_t lastVideoCrtcH{~uint64_t{0}};         ///< Video plane CRTC_H last committed (px)
    uint64_t lastVideoCrtcW{~uint64_t{0}};         ///< Video plane CRTC_W last committed (px)
    uint64_t lastVideoCrtcX{~uint64_t{0}};         ///< Video plane CRTC_X last committed (px)
    uint64_t lastVideoCrtcY{~uint64_t{0}};         ///< Video plane CRTC_Y last committed (px)
    uint64_t lastVideoSrcH{~uint64_t{0}};          ///< Video plane SRC_H last committed (16.16 fixed point)
    uint64_t lastVideoSrcW{~uint64_t{0}};          ///< Video plane SRC_W last committed (16.16 fixed point)

    // ========================================================================
    // === HDR STATE ===
    // ========================================================================
    DeepLink activeDeepLink{};   ///< How the active mode carries 10 bpc, kernel-checked at its modeset (hdrStateMutex)
    uint32_t appliedHdrBlobId{}; ///< HDR_OUTPUT_METADATA blob ID currently held by the kernel (0 = none)
    /// HDR state of the latest commit: promoted when staged, rolled back if the commit fails (guarded by
    /// hdrStateMutex). AppendHdrOutputState() compares it with stagedHdrState.
    HdrStreamInfo appliedHdrState{};
    LinkFormat appliedLink{};           ///< Link request of the latest commit (hdrStateMutex)
    bool deepColorLinkRequested{};      ///< SetDeepColorLink() request (hdrStateMutex)
    DisplayCaps displayCaps{};          ///< KMS + EDID capability snapshot; set by ProbeHdrCapabilities()
    HdrConnectorProps hdrProps{};       ///< Connector HDR and link-format prop IDs
    uint32_t pendingDestroyHdrBlobId{}; ///< Previous blob ID to destroy on the next successful flip
    HdrStreamInfo stagedHdrState{};     ///< HDR state staged by SetHdrOutputState(); consumed by AppendHdrOutputState

    // --- OSD over a 10-bit video plane ---
    // OSD-over-P010 commit policy (display thread only; see CommitRequest()). On bandwidth-limited GPUs the OSD
    // plane beside a 4K P010 video plane (HDR or 10-bit SDR) forces a clock-bump modeset; no static cap predicts
    // it, so it is detected at runtime. Reset on Initialize() and every mode change.
    bool osdDeepNeedsModeset{}; ///< OSD-over-P010 commits must use ALLOW_MODESET (CDCLK bump needed).
    bool osdDeepSuppressed{};   ///< Modeset fails too (bandwidth ceiling): block OSD enables over P010.
    bool videoPlaneDeep{};      ///< The video plane scans out a P010 fb; read by CommitOsdOnly()
};

#endif // VDR_VAAPIVIDEO_DISPLAY_H
