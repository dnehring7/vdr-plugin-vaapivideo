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
#include "filter.h" // FilterGraphToken

// C++ Standard Library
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

/// RAII wrapper around a DRM atomic request: (object, property, value) triples for one commit.
class cAtomicRequest {
  public:
    cAtomicRequest();           ///< Allocates; if that fails, AddProp() sets HasFailed()
    ~cAtomicRequest() noexcept; ///< Frees the request
    ///@{
    cAtomicRequest(const cAtomicRequest &) = delete; ///< Owns the libdrm request: no copies, no moves
    cAtomicRequest(cAtomicRequest &&) noexcept = delete;
    auto operator=(const cAtomicRequest &) -> cAtomicRequest & = delete;
    auto operator=(cAtomicRequest &&) noexcept -> cAtomicRequest & = delete;
    ///@}

    // ========================================================================
    // === STAGING ===
    // ========================================================================
    /// Append (objectId, propId, value); propId 0 is an optional property this driver lacks and is skipped.
    auto AddProp(uint32_t objectId, uint32_t propId, uint64_t value) -> void;
    /// Borrowed libdrm handle for drmModeAtomicCommit().
    [[nodiscard]] auto GetHandle() const noexcept -> drmModeAtomicReq *;
    [[nodiscard]] auto GetPropCount() const noexcept -> int; ///< Staged triples; 0 = nothing to commit
    [[nodiscard]] auto HasFailed() const noexcept -> bool;   ///< A requested property could not be staged

  private:
    // ========================================================================
    // === STATE ===
    // ========================================================================
    bool failed{};               ///< See HasFailed()
    int propCount{};             ///< See GetPropCount()
    drmModeAtomicReq *request{}; ///< Owned libdrm request
};

// ============================================================================
// === VIDEO PLACEMENT ===
// ============================================================================

/// FitVideoToRect() result; all fields are zero on invalid input.
struct VideoPlacement {
    uint32_t dstX{};   ///< Top-left X in viewport coordinates (even)
    uint32_t dstY{};   ///< Top-left Y in viewport coordinates (even)
    uint32_t height{}; ///< Scaled height (even, >= 2)
    uint32_t width{};  ///< Scaled width (even, >= 2)
};

/// DAR-preserving fit of (srcWidth x srcHeight) into @p rect, centered and 2-px aligned for 4:2:0 chroma. Empty on
/// invalid input or a rect smaller than 2x2.
[[nodiscard]] auto FitVideoToRect(uint32_t srcWidth, uint32_t srcHeight, const cRect &rect) noexcept -> VideoPlacement;

// ============================================================================
// === VAAPI DISPLAY ===
// ============================================================================

/// Zero-copy VAAPI->DRM display: imports decoded surfaces as PRIME framebuffers and flips them at the refresh rate,
/// with the OSD plane in the same atomic commit, so both planes switch on one vblank.
///
/// SubmitFrame(), SetOsd(), BeginStreamSwitch() and EndStreamSwitch() are safe from any thread; Initialize() and
/// Shutdown() must run on the same thread.
///
/// Lock order: importMutex -> bufferMutex -> vaDriverMutex, as releasing a framebuffer or a queued frame can drop the
/// last FilterGraphToken. videoRectMutex, osdMutex, hdrStateMutex, modeRequestMutex and HdmiModesetMutex() are leaves:
/// allowed under each of these, never nested with each other.
class cVaapiDisplay : public cThread {
  public:
    cVaapiDisplay();                    ///< No DRM and no thread until Initialize()
    ~cVaapiDisplay() noexcept override; ///< Calls Shutdown()
    ///@{
    cVaapiDisplay(const cVaapiDisplay &) = delete; ///< Owns KMS state and a thread: no copies, no moves
    cVaapiDisplay(cVaapiDisplay &&) noexcept = delete;
    auto operator=(const cVaapiDisplay &) -> cVaapiDisplay & = delete;
    auto operator=(cVaapiDisplay &&) noexcept -> cVaapiDisplay & = delete;
    ///@}

    // ========================================================================
    // === NESTED TYPES ===
    // ========================================================================
    /// OSD plane geometry in pixels, staged by SetOsd() and committed with the next frame.
    struct OsdOverlay {
        uint32_t fbId{};   ///< KMS framebuffer ID; 0 = plane hidden
        uint32_t height{}; ///< Overlay height
        uint32_t width{};  ///< Overlay width
        int32_t x{};       ///< Left edge on the display; may be negative
        int32_t y{};       ///< Top edge on the display; may be negative
    };

    /// One picture of the picture-in-picture window, already in its size on screen.
    struct PipPicture {
        int64_t dueMs{};                           ///< cTimeMs::Now() at which it replaces the previous one
        std::unique_ptr<VaapiFrame> frame;         ///< NV12 or P010 surface
        StreamHdrKind hdrKind{StreamHdrKind::Sdr}; ///< Output it was converted for; hidden over any other
        PipPosition position{};                    ///< Corner of the screen
    };

    /// RefShownSurface() result.
    struct ShownSurface {
        std::unique_ptr<VaapiFrame> frame;         ///< Null when unchanged or no video
        StreamHdrKind hdrKind{StreamHdrKind::Sdr}; ///< HDR state the frame is shown with
        uint64_t serial{};                         ///< Serial of the picture; 0 = no video
    };

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    /// Bind the planes, cache the DRM property IDs, program @p displayMode and start the thread.
    [[nodiscard]] auto Initialize(int drmFdArg, AVBufferRef *hwDeviceArg, uint32_t crtcIdArg, uint32_t connectorIdArg,
                                  const drmModeModeInfo &displayMode) -> bool;
    [[nodiscard]] auto IsInitialized() const noexcept -> bool; ///< True from Initialize() to Shutdown()
    auto Shutdown() -> void; ///< Stop the thread, disable the CRTC and release everything; idempotent

    // ========================================================================
    // === SHARED RESOURCES ===
    // ========================================================================
    /// Borrowed DRM fd; cVaapiDevice owns it.
    [[nodiscard]] auto GetDrmFd() const noexcept -> int { return drmFd; }
    /// Serializes VPP, export, transfer and teardown on the shared VADisplay: iHD fails or crashes when a filter pass
    /// races a surface sync. Decoding stays outside, so the display never waits for it.
    [[nodiscard]] auto GetVaDriverMutex() noexcept -> cMutex & { return vaDriverMutex; }

    // ========================================================================
    // === FRAMES ===
    // ========================================================================
    /// Queued frames, lock-free. The decoder releases a frame only at 0, as deeper queueing is lag the sync cannot see.
    [[nodiscard]] auto GetPendingDepth() const noexcept -> size_t {
        return pendingDepth.load(std::memory_order_acquire);
    }
    /// Time until Action() next takes a frame from the queue (90 kHz): 0 while the pick is due, else until right after
    /// the coming page flip. std::nullopt without a recent flip.
    [[nodiscard]] auto GetPickDelay90k() const noexcept -> std::optional<int64_t>;
    /// Time until a frame submitted now is on screen (90 kHz): the next vblank, or the one after once the display has
    /// picked a frame for it. 0 without a flip in the last refresh period.
    [[nodiscard]] auto GetScanoutDelay90k() const noexcept -> int64_t;
    /// Download the surface on screen as an NV12/P010/X2RGB10 AVFrame; @p hdrKind receives the HDR state it is shown
    /// with. nullptr, and logged, when no frame is on screen (none yet, mode change, window off-screen) or the download
    /// fails.
    [[nodiscard]] auto GrabDisplayedFrame(StreamHdrKind &hdrKind) -> std::unique_ptr<AVFrame, FreeAVFrame>;
    /// True from the pop of a submitted frame until its flip has landed; repeats do not count. EOS drains wait for it,
    /// so the last picture is not cut.
    [[nodiscard]] auto HasFrameInFlight() const noexcept -> bool {
        return frameInFlight.load(std::memory_order_acquire);
    }
    /// Reference the latest committed video picture for the Hyperion client, without a download; `frame` stays null
    /// while the serial is still @p lastSerial. A picture kept up over a stream switch, a notice or black frame, a
    /// modeset and an off-screen window count as no video.
    [[nodiscard]] auto RefShownSurface(uint64_t lastSerial) -> ShownSurface;
    /// Queue a decoded frame for the display thread. @p timeoutMs: -1 blocks until a slot opens (VSync backpressure), 0
    /// does not block. False when the frame was refused.
    [[nodiscard]] auto SubmitFrame(std::unique_ptr<VaapiFrame> frame, int timeoutMs = -1) -> bool;

    // ========================================================================
    // === UNDERRUN HINTS ===
    // ========================================================================
    /// Device paused: the underrun detector ignores the repeats, which are deliberate.
    auto SetDevicePaused(bool enable) noexcept -> void { devicePaused.store(enable, std::memory_order_relaxed); }
    /// Decoder inside a sync-correction sleep: the underrun detector ignores the repeats it causes.
    auto SetSyncSleeping(bool enable) noexcept -> void { syncSleeping.store(enable, std::memory_order_relaxed); }
    /// Decoder paces trick play: the underrun detector ignores the repeats it causes.
    auto SetTrickActive(bool enable) noexcept -> void { trickActive.store(enable, std::memory_order_relaxed); }

    // ========================================================================
    // === STREAM SWITCH ===
    // ========================================================================
    /// Stop frame delivery and hold importMutex for the codec teardown; pair with EndStreamSwitch().
    auto BeginStreamSwitch() -> void;
    auto EndStreamSwitch() -> void; ///< Release importMutex and resume frame delivery
    /// Value of the FirstPicture service: stream count << 1, with bit 0 set once the stream's first picture is
    /// committed.
    [[nodiscard]] static auto GetFirstPicture() noexcept -> uint64_t {
        return firstPicture.load(std::memory_order_acquire);
    }

    // ========================================================================
    // === DISPLAY MODE ===
    // ========================================================================
    /// The mode programmed on the CRTC.
    [[nodiscard]] auto GetActiveMode() const -> drmModeModeInfo;
    /// Bumped on every runtime mode change, so consumers notice that the output geometry moved
    /// (cVaapiDevice::GetOsdSize()).
    [[nodiscard]] auto GetModeGen() const noexcept -> uint64_t { return modeGen.load(std::memory_order_acquire); }
    /// The latest RequestDisplayMode() mode, whether queued, programmed or rejected: the device's mode policy compares
    /// against it, so neither an in-flight nor a rejected switch is requested again.
    [[nodiscard]] auto GetRequestedMode() const -> drmModeModeInfo;
    /// Refresh rate the next VPP build should pace for: the requested mode's, or the active one's after a rejection.
    [[nodiscard]] auto GetTargetRefreshMilliHz() const noexcept -> uint32_t;
    /// True from RequestDisplayMode() until the display thread has serviced it. SubmitFrame() refuses frames meanwhile,
    /// so the decoder holds them.
    [[nodiscard]] auto IsModeChangePending() const noexcept -> bool {
        return modeRequestPending.load(std::memory_order_acquire) || modesetActive.load(std::memory_order_acquire);
    }
    /// Stage @p mode for the display thread, replacing a request not serviced yet. Non-blocking, safe from any thread.
    auto RequestDisplayMode(const drmModeModeInfo &mode) -> void;
    /// Consume the request to rebuild the VPP graph for the output mode (new geometry or rate). The decoder polls it
    /// once per iteration.
    [[nodiscard]] auto TakeGeometryChange() noexcept -> bool {
        return geometryChangePending.exchange(false, std::memory_order_acq_rel);
    }

    // ========================================================================
    // === OUTPUT PROPERTIES ===
    // ========================================================================
    /// Picture aspect the active mode is shown at, which on anamorphic SD timings is not width/height.
    [[nodiscard]] auto GetAspectRatio() const noexcept -> double;
    /// Both dimensions of the active mode from one load: separate calls can pair a new width with an old height across
    /// a mode change.
    auto GetOutputGeometry(uint32_t &width, uint32_t &height) const noexcept -> void;
    /// Scanout height (px); see GetOutputGeometry().
    [[nodiscard]] auto GetOutputHeight() const noexcept -> uint32_t;
    /// Pixel aspect of the active mode: 1:1 on square-pixel timings, 64:45 on a 720x576 flagged 16:9.
    [[nodiscard]] auto GetOutputPixelAspect() const noexcept -> AspectRatio {
        const uint64_t packed = outputPixelAspect.load(std::memory_order_acquire);
        return {.den = static_cast<uint32_t>(packed & 0xFFFFFFFFULL), .num = static_cast<uint32_t>(packed >> 32)};
    }
    /// Active refresh rate in whole Hz, where 59.94 and 60 look alike.
    [[nodiscard]] auto GetOutputRefreshHz() const noexcept -> uint32_t;
    /// Active refresh rate, computed from the mode timings.
    [[nodiscard]] auto GetOutputRefreshMilliHz() const noexcept -> uint32_t {
        return outputRefreshMilliHz.load(std::memory_order_acquire);
    }
    [[nodiscard]] auto GetOutputWidth() const noexcept -> uint32_t; ///< Scanout width (px); see GetOutputGeometry()

    // ========================================================================
    // === VIDEO RECT ===
    // ========================================================================
    /// Rect the next VPP build should target; ahead of GetVideoRect() from SetVideoRect() until the first framebuffer
    /// of the new size.
    [[nodiscard]] auto GetTargetVideoRect() const -> cRect;
    [[nodiscard]] auto GetVideoRect() const -> cRect; ///< Active scanout rect
    /// True when @p rect lies entirely outside the output. An empty rect means full-screen.
    [[nodiscard]] auto IsVideoRectOffScreen(const cRect &rect) const -> bool;
    /// The rect SetVideoRect() stores: full-screen for an empty one, otherwise clipped and 2-px aligned.
    [[nodiscard]] auto NormalizeVideoRect(const cRect &rect) const -> cRect;
    /// Stage the target video rect (empty = full-screen); an off-screen one hides the video. True when the size
    /// changed, so the caller rebuilds the VPP graph.
    [[nodiscard]] auto SetVideoRect(const cRect &rect) -> bool;

    // ========================================================================
    // === PICTURE IN PICTURE ===
    // ========================================================================
    // Drawn into the main picture by the VPP, as many GPUs have no plane left for it. Hidden without a main picture,
    // while a skin scales the video, and in 3D modes.
    auto ClearPip() -> void; ///< Close the window and drop its pictures
    /// Queue a picture; the first one opens the window. Drops the oldest rather than wait for the display thread.
    auto SubmitPip(std::unique_ptr<PipPicture> picture) -> void;
    /// While a window is open, wait until @p frame is decoded; call it before the filter, without vaDriverMutex. Mesa
    /// runs all VPP work in one queue, so scaling an undecoded frame would make the blend behind it miss its VSync.
    auto WaitForDecode(const AVFrame *frame) const -> void;

    // ========================================================================
    // === OSD ===
    // ========================================================================
    /// Hide the OSD plane only if @p fbId is the staged overlay: destroying a background OSD must not hide the one that
    /// replaced it.
    auto ClearOsdIfActive(uint32_t fbId) -> void;
    /// Framebuffer ID of the OSD in scanout, or 0. GRAB composites only that one, as several OSDs may be allocated.
    [[nodiscard]] auto GetActiveOsdFbId() const noexcept -> uint32_t;
    /// Stage an OSD for the next commit, even an unchanged one: VDR may have repainted the same buffer.
    auto SetOsd(const OsdOverlay &osd) -> void;
    /// Block (up to 500 ms) until @p fbId is no longer in scanout. Called before an OSD dumb buffer is freed: removing
    /// a framebuffer in scanout makes the kernel disable its plane.
    auto WaitForOsdHidden(uint32_t fbId) -> void;

    // ========================================================================
    // === HDR AND 10-BIT OUTPUT ===
    // ========================================================================
    /// True if every KMS prerequisite for an HDR commit is present; see DisplayCaps::CanDriveHdrPlane().
    [[nodiscard]] auto CanDriveHdrPlane() const noexcept -> bool;
    /// HDR state of the latest commit. GRAB tonemaps by it, as av_hwframe_transfer_data() strips the AVFrame's
    /// color_trc.
    [[nodiscard]] auto GetActiveHdrKind() const noexcept -> StreamHdrKind;
    /// True if 10 bits improve SDR in the active mode: the link carries 10 bpc, or the driver dithers down to 8.
    [[nodiscard]] auto HasDeepColor() const -> bool;
    /// True if KMS stack and sink EDID both support @p kind (HdrMode::Auto); false for Sdr, which needs no passthrough.
    [[nodiscard]] auto HasHdrPassthrough(StreamHdrKind kind) const noexcept -> bool;
    /// Request a 10 bpc link for SDR (DeepColorMode::Auto) where the active mode can carry it. A change rides the next
    /// video commit and retrains the link once. Callable before Initialize(), whose first modeset then programs it.
    auto SetDeepColorLink(bool enable) -> void;
    /// Stage HDR signaling for the next commit.
    auto SetHdrOutputState(const HdrStreamInfo &info) -> void;
    /// True if the video plane takes 10-bit SDR only as XRGB2101010.
    [[nodiscard]] auto WantsDeepRgb() const noexcept -> bool;

    // ========================================================================
    // === STREAM-START TRACE ===
    // ========================================================================
    /// Arm the stream-start trace: it logs the first fresh frame committed, relative to @p epochMs.
    auto ArmStartTrace(uint64_t epochMs) noexcept -> void;
    auto DisarmStartTrace() noexcept -> void; ///< Drop the pending trace

  protected:
    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action() -> void override; ///< Display thread: event drain, mode service, frame import and commit

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// Owns a KMS framebuffer backed by a VAAPI PRIME surface or a dumb buffer. Move-only.
    struct DrmFramebuffer {
        DrmFramebuffer() = default;                                          ///< Empty; owns nothing
        ~DrmFramebuffer() noexcept;                                          ///< Releases in the order FB, GEM, frame
        DrmFramebuffer(const DrmFramebuffer &) = delete;                     ///< Single owner: move only
        DrmFramebuffer(DrmFramebuffer &&other) noexcept;                     ///< Leaves @p other empty
        auto operator=(const DrmFramebuffer &) -> DrmFramebuffer & = delete; ///< Single owner: move only
        /// Releases its own framebuffer first, in destructor order.
        auto operator=(DrmFramebuffer &&other) noexcept -> DrmFramebuffer &;

        // ====================================================================
        // === QUERIES ===
        // ====================================================================
        /// True once registered with KMS.
        [[nodiscard]] auto IsValid() const noexcept -> bool { return fbId != 0; }

        // ====================================================================
        // === STATE ===
        // ====================================================================
        bool deep{};                       ///< P010 or 10-bit RGB: the OSD bandwidth rule keys on it, not on HDR
        int drmFd{-1};                     ///< Borrowed DRM fd
        uint32_t fbId{};                   ///< KMS framebuffer ID; 0 = none
        std::unique_ptr<VaapiFrame> frame; ///< The picture, kept alive for the scanout; null for a dumb buffer
        uint32_t gemHandle{};              ///< GEM handle of the imported PRIME fd or the dumb buffer
        uint32_t height{};                 ///< Surface height
        /// The main picture alone, when `frame` has the window drawn in; else null.
        std::unique_ptr<VaapiFrame> mainPicture;
        uint32_t width{}; ///< Surface width
    };

    /// Cached atomic property IDs of one plane, from BindDrmPlane(); stable for the lifetime of the DRM fd.
    struct DrmPlaneProps {
        uint32_t colorEncoding{};              ///< COLOR_ENCODING prop ID
        uint64_t colorEncodingBt2020{};        ///< "ITU-R BT.2020 YCbCr" enum value
        uint64_t colorEncodingBt709{};         ///< "ITU-R BT.709 YCbCr" enum value
        uint32_t colorRange{};                 ///< COLOR_RANGE prop ID
        uint64_t colorRangeLimited{};          ///< "YCbCr limited range" enum value
        uint32_t crtcH{};                      ///< CRTC_H prop ID (dest height, pixels)
        uint32_t crtcId{};                     ///< CRTC_ID prop ID
        uint32_t crtcW{};                      ///< CRTC_W prop ID (dest width, pixels)
        uint32_t crtcX{};                      ///< CRTC_X prop ID (dest X, pixels)
        uint32_t crtcY{};                      ///< CRTC_Y prop ID (dest Y, pixels)
        uint32_t fbId{};                       ///< FB_ID prop ID
        bool hasEncodingBt2020{};              ///< The BT.2020 enum value exists
        bool hasEncodingBt709{};               ///< The BT.709 enum value exists
        bool hasLimitedRange{};                ///< The limited-range enum value exists
        uint32_t pixelBlendMode{};             ///< "pixel blend mode" prop ID
        uint32_t srcH{};                       ///< SRC_H prop ID (source height, 16.16 fixed point)
        uint32_t srcW{};                       ///< SRC_W prop ID (source width, 16.16 fixed point)
        uint32_t srcX{};                       ///< SRC_X prop ID (source X, 16.16 fixed point)
        uint32_t srcY{};                       ///< SRC_Y prop ID (source Y, 16.16 fixed point)
        bool supportsP010{};                   ///< IN_FORMATS lists DRM_FORMAT_P010
        bool supportsXrgb2101010{};            ///< IN_FORMATS lists DRM_FORMAT_XRGB2101010
        bool supportsXvyu2101010{};            ///< IN_FORMATS lists DRM_FORMAT_XVYU2101010
        uint32_t type{DRM_PLANE_TYPE_OVERLAY}; ///< DRM_PLANE_TYPE_*
        uint32_t zpos{};                       ///< zpos prop ID; never written (see AppendOsdPlane())
    };

    /// Connector property IDs and enum values for HDR signaling and link format, from ProbeHdrCaps(). ID 0 = the driver
    /// lacks the property, and commits skip it.
    struct HdrConnectorProps {
        uint32_t colorFormat{};         ///< "color format" enum prop ID; 0 unless both values below exist
        uint64_t colorFormatAuto{};     ///< "AUTO" enum value
        uint64_t colorFormatYuv420{};   ///< "YUV 4:2:0" enum value
        uint32_t colorspace{};          ///< "Colorspace" enum prop ID
        uint64_t colorspaceBt2020Ycc{}; ///< "BT2020_YCC" enum value
        uint64_t colorspaceDefault{};   ///< "Default" enum value
        bool hasColorspace{};           ///< Both enum values exist and differ
        uint32_t hdrOutputMetadata{};   ///< "HDR_OUTPUT_METADATA" blob prop ID
        uint32_t maxBpc{};              ///< "max bpc" range prop ID; 0 without both bounds
        uint64_t maxBpcMax{};           ///< Upper bound of "max bpc"
        uint64_t maxBpcMin{};           ///< Lower bound of "max bpc"
    };

    /// What the connector is asked to put on the wire.
    struct LinkFormat {
        uint64_t bpc{}; ///< "max bpc"; 0 = property absent or not written yet
        bool yuv420{};  ///< YCbCr 4:2:0 instead of the driver's choice

        [[nodiscard]] auto operator==(const LinkFormat &) const -> bool = default; ///< Equal requests need no retrain
    };

    /// CRTC and connector property IDs for ALLOW_MODESET commits, from LoadDrmProps().
    struct ModesetProps {
        uint32_t connectorCrtcId{}; ///< Connector CRTC_ID prop ID
        uint32_t crtcActive{};      ///< CRTC ACTIVE prop ID
        uint32_t crtcCtm{};         ///< CRTC CTM blob prop ID; 0 = absent
        uint32_t crtcDegammaLut{};  ///< CRTC DEGAMMA_LUT blob prop ID; 0 = absent
        uint32_t crtcGammaLut{};    ///< CRTC GAMMA_LUT blob prop ID; 0 = absent
        uint32_t crtcModeId{};      ///< CRTC MODE_ID blob prop ID
        bool valid{};               ///< CRTC_ID, ACTIVE and MODE_ID all exist
    };

    struct PipCanvas; ///< VPP context and output surfaces of BlendPip()

    // ========================================================================
    // === DISPLAY MODE ===
    // ========================================================================
    /// Add @p link to @p request.
    auto AppendLinkFormat(cAtomicRequest &request, const LinkFormat &link) const -> void;
    /// Add the CRTC enable with mode blob @p blobId and no color tables to @p request; @p blankPlanes also clears both
    /// planes.
    auto AppendModeset(cAtomicRequest &request, uint32_t blobId, bool blankPlanes) const -> void;
    /// Add @p link and SDR signaling to @p request.
    auto AppendSdrOutput(cAtomicRequest &request, const LinkFormat &link) const -> void;
    /// Take the video off the screen: detach its plane, or show blankFb where there is one.
    auto AppendVideoBlank(cAtomicRequest &request) const -> void;
    /// Program a display mode with an ALLOW_MODESET commit that resets HDR to SDR. @p blankPlanes is mandatory for a
    /// runtime change: the kernel rejects the whole request (EINVAL) for a framebuffer larger than the new mode.
    [[nodiscard]] auto ApplyDisplayMode(const drmModeModeInfo &mode, bool blankPlanes) -> bool;
    /// A black framebuffer of @p width x @p height; invalid, and logged, when the driver refuses one.
    [[nodiscard]] auto CreateBlankFb(uint32_t width, uint32_t height) const -> DrmFramebuffer;
    /// Service a pending RequestDisplayMode() on the display thread.
    auto PerformModeChange() -> void;
    /// Publish @p mode's geometry to the lock-free getters and remap the video rects into it.
    auto PublishOutputGeometry(const drmModeModeInfo &mode) -> void;
    /// Display thread only: commit the plugin's mode again after another client replaced it. True after a restore.
    [[nodiscard]] auto RestoreDisplayMode() -> bool;
    /// The link request in a mode that carries 10 bpc as @p deepLink; SDR (not @p hdr) gets 10 bpc only with
    /// @p deepRequested.
    [[nodiscard]] auto SelectLinkFormat(DeepLink deepLink, bool hdr, bool deepRequested) const noexcept -> LinkFormat;

    // ========================================================================
    // === PICTURE IN PICTURE ===
    // ========================================================================
    /// Make the newest due picture the shown one (bufferMutex held). The tolerance lets it come early only once its
    /// predecessor has had its time: a due time near a vblank would otherwise jitter between two of them.
    auto AdvancePipLocked() -> void;
    /// Draw the main picture and the window into one surface; null when the window is hidden or the GPU refuses.
    [[nodiscard]] auto BlendPip(const VaapiFrame &mainPicture) -> std::unique_ptr<VaapiFrame>;
    /// Set up the VPP and its output surfaces; null, and logged, when the driver refuses.
    [[nodiscard]] auto CreatePipCanvas(int width, int height, AVPixelFormat swFormat) -> std::shared_ptr<PipCanvas>;
    /// MapVaapiFrame() for @p blended, or for @p mainPicture when that is null.
    [[nodiscard]] auto MapWithPip(std::unique_ptr<VaapiFrame> mainPicture, std::unique_ptr<VaapiFrame> blended) const
        -> DrmFramebuffer;
    /// Show a changed window in a vblank without a new main picture (pause, trick play, radio); true if committed.
    [[nodiscard]] auto PresentPipChange() -> bool;
    /// PresentBuffer() for a main picture not on screen alone yet. When only the window is refused, @p fb becomes the
    /// picture alone, which must not miss its VSync (importMutex and bufferMutex held).
    [[nodiscard]] auto PresentWithPipLocked(DrmFramebuffer &fb) -> bool;
    /// Reference the main picture on screen, without the window; null without one (bufferMutex held).
    [[nodiscard]] auto RefMainPictureLocked() const -> std::unique_ptr<VaapiFrame>;
    /// Hide the window for DISPLAY_PIP_RETRY_MS, as @p what failed with @p why; logged once per run of failures.
    auto SuspendPip(const char *what, const char *why) -> void;

    // ========================================================================
    // === HDR AND 10-BIT OUTPUT ===
    // ========================================================================
    /// Append the staged HDR state and link format to @p request if they differ from the applied ones; true when
    /// something was appended. @p failed tells the caller to drop the commit, as partial HDR metadata gives a green
    /// picture.
    [[nodiscard]] auto AppendHdrOutputState(cAtomicRequest &request, bool &failed) -> bool;
    /// Fill hdrProps and displayCaps from connector and EDID. A failure disables HDR only.
    auto ProbeHdrCaps() -> void;

    // ========================================================================
    // === DRM OBJECTS ===
    // ========================================================================
    /// Bind the planeIndex-th plane of the CRTC that takes @p format as video plane, or as OSD plane once that is
    /// bound. The video plane is preferably HDR-capable, and on amdgpu always the primary one.
    [[nodiscard]] auto BindDrmPlane(int planeIndex, uint32_t format) -> bool;
    /// Enable the UNIVERSAL_PLANES and ATOMIC client caps and cache the CRTC and connector property IDs.
    [[nodiscard]] auto LoadDrmProps() -> bool;

    // ========================================================================
    // === PRESENTATION ===
    // ========================================================================
    /// Take @p fb as pendingBuffer, once the commit that shows it was accepted (bufferMutex held).
    auto AdoptBufferLocked(DrmFramebuffer fb) -> void;
    /// Add the OSD plane to @p request, clipped to the screen. True if the commit shows @p osd; false without an OSD
    /// plane, or when clipping leaves nothing and the plane is hidden instead.
    [[nodiscard]] auto AppendOsdPlane(cAtomicRequest &request, const OsdOverlay &osd) const -> bool;
    /// Commit the staged OSD alone, for when no video framebuffer can carry it (after a mode change, audio-only
    /// stream). True when a commit was submitted.
    [[nodiscard]] auto CommitOsdOnly() -> bool;
    /// Submit an atomic commit: @p flags 0 is a nonblocking page flip, DRM_MODE_ATOMIC_ALLOW_MODESET a synchronous
    /// transition. EBUSY fails without a log. @p osdDeepCommit marks an OSD change over a P010 video plane, where
    /// EINVAL can mean missing bandwidth (see osdDeepNeedsModeset).
    [[nodiscard]] auto CommitRequest(cAtomicRequest &request, uint32_t flags, bool osdDeepCommit = false) -> bool;
    /// Export a VAAPI surface as a KMS framebuffer via PRIME; the result takes over the AVFrame reference.
    [[nodiscard]] auto MapVaapiFrame(std::unique_ptr<VaapiFrame> vaapiFrame) const -> DrmFramebuffer;
    /// Commit a page flip to @p fb, with any pending OSD and HDR change.
    [[nodiscard]] auto PresentBuffer(const DrmFramebuffer &fb) -> bool;
    /// Reset the plane caches to their sentinel, so the next commit rewrites the properties. Leaves
    /// lastCommittedOsdFbId alone: it is what KMS scans out, so only a landed commit that detached the OSD plane may
    /// clear it.
    auto ResetPlaneStateCaches() -> void;

    // ========================================================================
    // === PAGE FLIPS ===
    // ========================================================================
    /// Poll the DRM fd for up to @p timeoutMs and dispatch what is pending; true when events were handled.
    [[nodiscard]] auto DrainDrmEvents(int timeoutMs) -> bool;
    /// libdrm page-flip callback; @p data is the commit serial from CommitRequest().
    static auto HandlePageFlipEvent(int fd, unsigned int seq, unsigned int sec, unsigned int usec, void *data) -> void;
    /// Wait until the display thread has drained the flip in flight; false when @p timeoutMs elapsed first.
    [[nodiscard]] auto WaitForPageFlip(int timeoutMs) -> bool;

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    // In lock order (see the class comment), then the leaves. Declared before the members they guard, so they outlive
    // them: a framebuffer's graph token locks vaDriverMutex on release.
    /// Spans frame import and commit; BeginStreamSwitch() holds it across the codec teardown.
    mutable cMutex importMutex;
    mutable cMutex bufferMutex; ///< Guards pendingFrames, pendingBuffer, displayedBuffer and the PIP pictures
    /// Serializes VA-driver calls of display, decoder and FreeFilterGraphLocked; see GetVaDriverMutex().
    mutable cMutex vaDriverMutex;
    /// Guards stagedHdrState, appliedHdrState, appliedLink, activeDeepLink and deepLinkRequested.
    mutable cMutex hdrStateMutex;
    /// Guards modeRequest, modeRequestRejected, modeRequestPending and activeMode.
    mutable cMutex modeRequestMutex;
    mutable cMutex osdMutex;       ///< Guards currentOsd, osdDirty, osdGen and lastCommittedOsdFbId
    mutable cMutex videoRectMutex; ///< Guards targetVideoRect, videoRect and videoHidden
    cCondVar frameSlotCondition;   ///< Broadcast on every push, pop and clear of pendingFrames

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited{false};   ///< Set by Action() just before it returns; Shutdown() polls it
    std::atomic<bool> initialized{false}; ///< See IsInitialized()
    std::atomic<bool> stopping{false};    ///< Tells Action() to exit

    // ========================================================================
    // === FRAMES ===
    // ========================================================================
    uint64_t commitSerial{}; ///< Counts the pictures committed (bufferMutex); see ShownSurface::serial
    /// See HasFrameInFlight(); set before pendingDepth drops.
    std::atomic<bool> frameInFlight{false};
    /// Mirror of pendingFrames.size(), stored under bufferMutex; see GetPendingDepth().
    std::atomic<size_t> pendingDepth{0};
    /// Up to DISPLAY_PRERENDER_CAPACITY frames awaiting import (bufferMutex).
    std::deque<std::unique_ptr<VaapiFrame>> pendingFrames;

    // ========================================================================
    // === UNDERRUN HINTS ===
    // ========================================================================
    std::atomic<bool> devicePaused{false}; ///< See SetDevicePaused()
    /// cTimeMs::Now() of the latest fresh-frame commit; 0 = none since the last stream switch.
    std::atomic<uint64_t> lastFrameCommitMs{0};
    std::atomic<bool> syncSleeping{false}; ///< See SetSyncSleeping()
    std::atomic<bool> trickActive{false};  ///< See SetTrickActive()

    // ========================================================================
    // === STREAM SWITCH ===
    // ========================================================================
    std::atomic<bool> clearing{false}; ///< Stream switch or shutdown: no frame may be imported or queued
    /// See GetFirstPicture(); written under importMutex. Static, so a display rebuilt by ATTA counts on and a
    /// consumer's old snapshot cannot match a later stream.
    static inline std::atomic<uint64_t> firstPicture{2};

    // ========================================================================
    // === DISPLAY MODE ===
    // ========================================================================
    drmModeModeInfo activeMode{}; ///< Mode programmed on the CRTC (modeRequestMutex)
    /// Keeps the video plane dark after a mode change until a framebuffer of the new size arrives, as KMS crops a stale
    /// one instead of scaling it; at most DISPLAY_MODE_RESIZE_WAIT_MS (display thread only).
    bool awaitingResizedFb{};
    /// Black, sized for the active mode; only on amdgpu, which refuses a CRTC without its primary plane.
    DrmFramebuffer blankFb;
    /// Foreign MODE_ID (0 = CRTC off) that RestoreDisplayMode() failed on, so it is not retried (display thread only).
    std::optional<uint64_t> foreignModeBlobId;
    /// See TakeGeometryChange().
    std::atomic<bool> geometryChangePending{false};
    uint32_t modeBlobId{};            ///< KMS MODE_ID blob; must outlive the CRTC enable
    cTimeMs modeCheckTimer{0};        ///< Paces RestoreDisplayMode() (display thread only)
    std::atomic<uint64_t> modeGen{0}; ///< See GetModeGen()
    drmModeModeInfo modeRequest{};    ///< Latest RequestDisplayMode() mode, kept once serviced (modeRequestMutex)
    std::atomic<bool> modeRequestPending{false}; ///< modeRequest awaits the display thread
    /// The driver rejected modeRequest, so GetTargetRefreshMilliHz() reports the active mode (modeRequestMutex).
    bool modeRequestRejected{false};
    /// PerformModeChange() is running, so SubmitFrame() refuses frames. Separate from clearing, as whichever of mode
    /// change and stream switch finished first would open the other's gate.
    std::atomic<bool> modesetActive{false};
    uint64_t resizeWaitSinceMs{}; ///< cTimeMs::Now() when awaitingResizedFb was set

    // ========================================================================
    // === OUTPUT PROPERTIES ===
    // ========================================================================
    /// Active display size as (width << 32) | height, so GetOutputGeometry() takes both from one load.
    std::atomic<uint64_t> outputGeometry{(static_cast<uint64_t>(CONFIG_DISPLAY_WIDTH_DEFAULT) << 32) |
                                         CONFIG_DISPLAY_HEIGHT_DEFAULT};
    /// Pixel aspect of the active mode as (num << 32) | den; published before the geometry (see
    /// PublishOutputGeometry()).
    std::atomic<uint64_t> outputPixelAspect{(1ULL << 32) | 1ULL};
    /// Active refresh rate; 50000 when the mode reports no clock.
    std::atomic<uint32_t> outputRefreshMilliHz{CONFIG_DISPLAY_REFRESH_DEFAULT_HZ * 1000};

    // ========================================================================
    // === VIDEO RECT ===
    // ========================================================================
    /// See GetTargetVideoRect().
    cRect targetVideoRect{0, 0, static_cast<int>(CONFIG_DISPLAY_WIDTH_DEFAULT),
                          static_cast<int>(CONFIG_DISPLAY_HEIGHT_DEFAULT)};
    /// The requested window lies off-screen, so the video plane stays detached. Both rects keep the last visible
    /// window, so hiding needs no VPP rebuild.
    bool videoHidden{false};
    /// videoHidden as the last landed commit applied it: GRAB has no frame to return.
    std::atomic<bool> videoPlaneDetached{false};
    /// Active scanout rect; advances to targetVideoRect once a framebuffer of that size arrives.
    cRect videoRect{0, 0, static_cast<int>(CONFIG_DISPLAY_WIDTH_DEFAULT),
                    static_cast<int>(CONFIG_DISPLAY_HEIGHT_DEFAULT)};

    // ========================================================================
    // === PICTURE IN PICTURE ===
    // ========================================================================
    std::shared_ptr<PipCanvas> pipCanvas;                ///< Null while no window is open (display thread only)
    bool pipDirty{};                                     ///< The window changed since the last blend (bufferMutex)
    bool pipFailureLogged{};                             ///< Until the window is on screen again (display thread only)
    std::deque<std::unique_ptr<PipPicture>> pipPictures; ///< Not due yet (bufferMutex)
    cTimeMs pipRetryTimer{0};                            ///< Runs while SuspendPip() hides the window (display thread)
    std::shared_ptr<const PipPicture> pipShown;          ///< Picture in the window; null = closed (bufferMutex)
    int64_t pipShownSinceMs{};                           ///< When pipShown was picked (bufferMutex)

    // ========================================================================
    // === OSD ===
    // ========================================================================
    OsdOverlay currentOsd{}; ///< OSD staged for the next commit (osdMutex)
    bool osdDirty{};         ///< currentOsd is not committed yet (osdMutex)
    /// Bumped on every staged OSD change (osdMutex). A commit clears osdDirty only for the generation it staged, so a
    /// racing SetOsd() stays queued.
    uint64_t osdGen{};

    // ========================================================================
    // === HDR AND 10-BIT OUTPUT ===
    // ========================================================================
    DeepLink activeDeepLink{};   ///< How the active mode carries 10 bpc, kernel-checked at its modeset (hdrStateMutex)
    uint32_t appliedHdrBlobId{}; ///< HDR_OUTPUT_METADATA blob the kernel holds; 0 = none
    /// HDR state of the latest commit, set when staged and rolled back if the commit fails (hdrStateMutex).
    HdrStreamInfo appliedHdrState{};
    LinkFormat appliedLink{};       ///< Link request of the latest commit (hdrStateMutex)
    bool deepLinkRequested{};       ///< SetDeepColorLink() request (hdrStateMutex)
    DisplayCaps displayCaps{};      ///< KMS and EDID capabilities, from ProbeHdrCaps()
    HdrConnectorProps hdrProps{};   ///< Connector HDR and link-format prop IDs
    HdrStreamInfo stagedHdrState{}; ///< Staged by SetHdrOutputState() (hdrStateMutex)
    uint32_t staleHdrBlobId{};      ///< Previous blob, destroyed after the next successful commit

    // --- OSD over a 10-bit video plane ---
    // On GPUs with little bandwidth the OSD plane beside a 4K P010 video plane needs a clock-bump modeset. No static
    // cap predicts that, so CommitRequest() detects it; reset by every mode change. Display thread only.
    bool osdDeepNeedsModeset{}; ///< Commits that switch an OSD over P010 must use ALLOW_MODESET
    bool osdDeepSuppressed{};   ///< The modeset fails too: no OSD while the video plane is P010
    bool videoPlaneDeep{};      ///< The video plane scans out a P010 framebuffer

    // ========================================================================
    // === STREAM-START TRACE ===
    // ========================================================================
    StreamStartTrace startTrace; ///< Milestone: first fresh commit after a switch

    // ========================================================================
    // === DRM OBJECTS ===
    // ========================================================================
    uint32_t connectorId{};                                    ///< DRM connector object ID
    uint32_t crtcId{};                                         ///< DRM CRTC object ID
    int drmFd{-1};                                             ///< Borrowed DRM fd; cVaapiDevice owns it
    drmEventContext eventContext{};                            ///< libdrm event dispatch table
    std::unique_ptr<AVBufferRef, FreeAVBufferRef> hwDeviceRef; ///< Own reference of the VAAPI device
    bool isAmdgpu{};                                           ///< The driver is amdgpu, for quirks no property tells
    ModesetProps modesetProps{};                               ///< CRTC and connector prop IDs for modesets
    uint32_t osdPlaneId{};                                     ///< OSD plane object ID; 0 = the hardware has none
    DrmPlaneProps osdProps{};                                  ///< Prop IDs of the OSD plane
    uint32_t videoPlaneId{};                                   ///< Video plane object ID
    DrmPlaneProps videoProps{};                                ///< Prop IDs of the video plane

    // ========================================================================
    // === PRESENTATION ===
    // ========================================================================
    cTimeMs commitFailLogTimer{0}; ///< Rate limit of the commit-failure log (display thread only)

    // --- Plane caches ---
    // Property values of the last landed commit, so a failed one retries; the ~0 sentinel forces a write.
    uint32_t lastCommittedOsdFbId{};               ///< OSD framebuffer in scanout; 0 = none (osdMutex)
    uint64_t lastOsdPixelBlendMode{~uint64_t{0}};  ///< OSD plane pixel blend mode
    uint64_t lastVideoColorEncoding{~uint64_t{0}}; ///< Video plane COLOR_ENCODING
    uint64_t lastVideoColorRange{~uint64_t{0}};    ///< Video plane COLOR_RANGE
    uint64_t lastVideoCrtcH{~uint64_t{0}};         ///< Video plane CRTC_H (px)
    uint64_t lastVideoCrtcW{~uint64_t{0}};         ///< Video plane CRTC_W (px)
    uint64_t lastVideoCrtcX{~uint64_t{0}};         ///< Video plane CRTC_X (px)
    uint64_t lastVideoCrtcY{~uint64_t{0}};         ///< Video plane CRTC_Y (px)
    uint64_t lastVideoSrcH{~uint64_t{0}};          ///< Video plane SRC_H (16.16 fixed point)
    uint64_t lastVideoSrcW{~uint64_t{0}};          ///< Video plane SRC_W (16.16 fixed point)

    // ========================================================================
    // === PAGE FLIPS ===
    // ========================================================================
    DrmFramebuffer displayedBuffer;       ///< Previous framebuffer, scanned out until pendingBuffer's flip lands
    std::atomic<bool> flipPending{false}; ///< Between a commit and its page-flip event
    /// cTimeMs::Now() when flipPending was set, for the DISPLAY_FLIP_STUCK_MS watchdog; 0 = not pending.
    std::atomic<uint64_t> flipPendingSinceMs{0};
    uintptr_t flipSerial{}; ///< Newest commit with an event; only its event confirms pendingBuffer (display thread)
    /// Last committed framebuffer; becomes displayedBuffer when the next commit succeeds.
    DrmFramebuffer pendingBuffer;
    /// pendingBuffer is on screen: set by its flip event, by a synchronous commit or by the watchdog.
    std::atomic<bool> pendingBufferShown{false};
    bool pendingSynthetic{}; ///< pendingBuffer is a painted notice or black frame (bufferMutex)
    /// Vblank of the last page flip (CLOCK_MONOTONIC us, cTimeMs's clock), negated once Action() has picked a frame or
    /// a repeat for the next vblank; 0 = unknown (mode change, synchronous commit). One word, so readers get time and
    /// reservation together. Written by the display thread only.
    std::atomic<int64_t> scanoutPhaseUs{0};
};

#endif // VDR_VAAPIVIDEO_DISPLAY_H
