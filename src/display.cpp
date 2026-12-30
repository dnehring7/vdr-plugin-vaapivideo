// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file display.cpp
 * @brief DRM atomic-modeset display: VAAPI->PRIME import and page-flip pacing.
 *
 * Threading model (lock order: see cVaapiDisplay):
 * - Decoder: SubmitFrame() pushes onto pendingFrames under bufferMutex.
 * - Display thread (Action()): import, commit, drain of the page-flip event.
 * - Stream switch: BeginStreamSwitch() holds importMutex while the codec is torn down.
 * - OSD (any thread): SetOsd() stages under osdMutex; the next commit carries it.
 *
 * DRM fd rule: while Action() runs, only the display thread may call drmHandleEvent(); WaitForPageFlip() merely
 * observes flipPending. On i915 at UHD a second reader permanently halves the present cadence after a stream switch.
 */

#include "display.h"
#include "caps.h"
#include "common.h"
#include "config.h"
#include "decoder.h"
#include "filter.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

// POSIX
#include <sys/poll.h>

// DRM/KMS
#include <libdrm/drm.h>
#include <libdrm/drm_fourcc.h>
#include <libdrm/drm_mode.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_drm.h>
#include <libavutil/hwcontext_vaapi.h>
#include <libavutil/imgutils.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>
}
#pragma GCC diagnostic pop

// VAAPI
#include <va/va.h>
#include <va/va_vpp.h>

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

/// The display whose events drmHandleEvent() dispatches on this thread, as user_data holds the commit serial.
thread_local cVaapiDisplay *dispatchDisplay{};

// --- Prerender queue ---
/// Decoder->display queue depth. Synced play keeps at most one frame, as more would be lag the sync cannot see; the
/// rest serves freerun, no-clock and trick play, paced by SubmitFrame()'s blocking.
constexpr size_t DISPLAY_PRERENDER_CAPACITY = 8;

// --- Page flip ---
constexpr int DISPLAY_COMMIT_FAIL_LOG_MS = 1000;  ///< Rate limit of the commit-failure log
constexpr int DISPLAY_DRAIN_ITERATION_LIMIT = 10; ///< Bound on the event drain in Shutdown()
/// Every page-flip commit: nonblocking, with the event the display thread waits for.
constexpr uint32_t DISPLAY_FLIP_COMMIT_FLAGS = DRM_MODE_PAGE_FLIP_EVENT | DRM_MODE_ATOMIC_NONBLOCK;
/// Force-clears flipPending when the kernel swallowed the page-flip event.
constexpr uint64_t DISPLAY_FLIP_STUCK_MS = 200;
/// BeginStreamSwitch()'s flip wait: tolerates one missed flip. In VSyncs, as one flip takes 41.7 ms at 23.976 Hz.
constexpr uint32_t DISPLAY_FLIP_TIMEOUT_VSYNCS = 2;
/// Display-loop round that counts as a freeze: above the longest modeset, below the ~10 s for which a GPU hang blocks a
/// VA call on i915.
constexpr uint64_t DISPLAY_FREEZE_LOG_MIN_MS = 3000;

// --- Display mode ---
/// RestoreDisplayMode() cadence; polled, as nothing signals the console taking the CRTC.
constexpr int DISPLAY_MODE_CHECK_INTERVAL_MS = 1000;
/// Limit on awaitingResizedFb, so a filter chain that never delivers the new size cannot leave the screen black.
constexpr uint64_t DISPLAY_MODE_RESIZE_WAIT_MS = 2000;

// --- Underrun tracking ---
// Display thread only.
/// Empty-VSync streak that logs an underrun: the queue's slack, one VSync for the decoder to catch up and one to rule
/// out a transient. The +2 does not scale with the queue: a 1-slot one would want +3.
constexpr auto DISPLAY_UNDERRUN_MIN_VSYNCS = static_cast<unsigned>(DISPLAY_PRERENDER_CAPACITY + 2);
/// Gap beyond which repeats count as paused or stopped, not as an underrun: the catch-all behind the trick, sync-sleep
/// and pause hints, for a radio or suspended stream.
constexpr uint64_t DISPLAY_UNDERRUN_IDLE_MAX_MS = 10000;
constexpr int DISPLAY_UNDERRUN_LOG_MS = 2000; ///< Min interval between underrun logs
/// No underrun logs for this long after a resume, while the pipeline re-anchors.
constexpr int DISPLAY_WARMUP_GRACE_MS = 3000;
/// Idle gap ahead of a fresh commit that starts the warmup grace.
constexpr int DISPLAY_WARMUP_WINDOW_MS = 500;

// --- Picture in picture ---
/// Surfaces of the canvas: on screen, waiting for its flip, being drawn, and one each for GRAB and Hyperion.
constexpr int DISPLAY_PIP_CANVAS_SURFACES = 5;
constexpr int64_t DISPLAY_PIP_DUE_TOLERANCE_MS = 4; ///< See AdvancePipLocked()
constexpr size_t DISPLAY_PIP_QUEUE_CAPACITY = 16;   ///< Bound while the display thread stands still (mode change)
constexpr int DISPLAY_PIP_RETRY_MS = 1000;          ///< Not every frame, as a try may allocate the whole canvas

// --- Stream-start trace ---
// See StreamStartTrace in common.h.
constexpr uint32_t TRACE_FIRST_COMMIT = 1U << 0; ///< First fresh frame committed after the switch

} // namespace

// ============================================================================
// === ATOMIC REQUEST ===
// ============================================================================

cAtomicRequest::cAtomicRequest() : request(drmModeAtomicAlloc()) {}

cAtomicRequest::~cAtomicRequest() noexcept {
    if (request) {
        drmModeAtomicFree(request);
    }
}

// ============================================================================
// === STAGING ===
// ============================================================================

auto cAtomicRequest::AddProp(uint32_t objectId, uint32_t propId, uint64_t value) -> void {
    if (propId == 0) {
        return;
    }
    // A property that cannot be staged poisons the request: a partial commit would apply a torn plane state.
    if (!request) [[unlikely]] {
        failed = true;
        return;
    }
    if (drmModeAtomicAddProperty(request, objectId, propId, value) >= 0) {
        propCount++;
    } else {
        failed = true;
    }
}

[[nodiscard]] auto cAtomicRequest::GetHandle() const noexcept -> drmModeAtomicReq * { return request; }

[[nodiscard]] auto cAtomicRequest::GetPropCount() const noexcept -> int { return propCount; }

[[nodiscard]] auto cAtomicRequest::HasFailed() const noexcept -> bool { return failed; }

// ============================================================================
// === VIDEO PLACEMENT ===
// ============================================================================

[[nodiscard]] auto FitVideoToRect(uint32_t srcWidth, uint32_t srcHeight, const cRect &rect) noexcept -> VideoPlacement {
    if (srcWidth == 0 || srcHeight == 0 || rect.Width() < 2 || rect.Height() < 2) [[unlikely]] {
        return {};
    }
    const auto rectWidth = static_cast<uint32_t>(rect.Width());
    const auto rectHeight = static_cast<uint32_t>(rect.Height());
    uint32_t w = 0;
    uint32_t h = 0;
    if (static_cast<uint64_t>(srcWidth) * rectHeight >= static_cast<uint64_t>(srcHeight) * rectWidth) {
        w = rectWidth;
        h = static_cast<uint32_t>(static_cast<uint64_t>(rectWidth) * srcHeight / srcWidth);
    } else {
        h = rectHeight;
        w = static_cast<uint32_t>(static_cast<uint64_t>(rectHeight) * srcWidth / srcHeight);
    }
    w = std::max(2U, w & ~1U);
    h = std::max(2U, h & ~1U);
    const int32_t cx = rect.X() + ((static_cast<int32_t>(rectWidth) - static_cast<int32_t>(w)) / 2);
    const int32_t cy = rect.Y() + ((static_cast<int32_t>(rectHeight) - static_cast<int32_t>(h)) / 2);
    return {.dstX = static_cast<uint32_t>(std::max(0, cx) & ~1),
            .dstY = static_cast<uint32_t>(std::max(0, cy) & ~1),
            .height = h,
            .width = w};
}

// ============================================================================
// === VAAPI DISPLAY ===
// ============================================================================

cVaapiDisplay::cVaapiDisplay()
    // Without a description cThread neither names the thread nor logs its start and end.
    : cThread("vaapivideo/display"),
      // Null handlers make libdrm skip every event but the page flip.
      eventContext{.version = DRM_EVENT_CONTEXT_VERSION,
                   .vblank_handler = nullptr,
                   .page_flip_handler = HandlePageFlipEvent,
                   .page_flip_handler2 = nullptr,
                   .sequence_handler = nullptr} {}

cVaapiDisplay::~cVaapiDisplay() noexcept { Shutdown(); }

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::Initialize(int drmFdArg, AVBufferRef *hwDeviceArg, uint32_t crtcIdArg,
                                             uint32_t connectorIdArg, const drmModeModeInfo &displayMode) -> bool {
    if (drmFdArg < 0 || !hwDeviceArg) [[unlikely]] {
        esyslog("vaapivideo/display: invalid parameters");
        return false;
    }

    if (initialized.load(std::memory_order_acquire)) [[unlikely]] {
        esyslog("vaapivideo/display: Initialize() called twice");
        return false;
    }

    // Wipe the probe state of a failed attempt: with a stale videoPlaneId, BindDrmPlane() would put the NV12 plane into
    // the OSD slot.
    displayCaps = {};
    hdrProps = {};
    modesetProps = {};
    osdPlaneId = 0;
    osdProps = {};
    videoPlaneId = 0;
    videoProps = {};
    {
        const cMutexLock lock(&osdMutex);
        currentOsd = {};
        osdDirty = false;
        osdGen = 0;
        // Nothing is on screen on a fresh CRTC; a stale id would make WaitForOsdHidden() block for its full timeout.
        lastCommittedOsdFbId = 0;
    }

    drmFd = drmFdArg;
    crtcId = crtcIdArg;
    connectorId = connectorIdArg;
    {
        const cMutexLock lock(&modeRequestMutex);
        activeMode = displayMode;
        modeRequest = displayMode;
        modeRequestRejected = false;
    }
    modeRequestPending.store(false, std::memory_order_release);
    modesetActive.store(false, std::memory_order_release);
    modeGen.store(0, std::memory_order_release);
    scanoutPhaseUs.store(0, std::memory_order_relaxed);
    geometryChangePending.store(false, std::memory_order_release);
    awaitingResizedFb = false;
    resizeWaitSinceMs = 0;
    PublishOutputGeometry(displayMode);
    // The first commit must rewrite every property, whatever an earlier session left in the kernel.
    ResetPlaneStateCaches();
    // Probe OSD over P010 anew (see CommitRequest()).
    osdDeepNeedsModeset = false;
    osdDeepSuppressed = false;
    videoPlaneDeep = false;
    // Shutdown() leaves these flags latched, which would make a new display thread exit at once.
    hasExited.store(false, std::memory_order_release);
    clearing.store(false, std::memory_order_release);
    flipPending.store(false, std::memory_order_release);
    flipPendingSinceMs.store(0, std::memory_order_release);
    stopping.store(false, std::memory_order_release);

    // A local guard until init succeeds: Shutdown(), which drops the reference, returns early after a failed init.
    std::unique_ptr<AVBufferRef, FreeAVBufferRef> hwDeviceGuard{av_buffer_ref(hwDeviceArg)};
    if (!hwDeviceGuard) {
        esyslog("vaapivideo/display: failed to reference the VAAPI device");
        return false;
    }

    // The order matters:
    //   1. LoadDrmProps(): every commit needs the CRTC and connector property IDs.
    //   2. BindDrmPlane(NV12): mandatory; records the P010 and COLOR_ENCODING support for step 4.
    //   3. BindDrmPlane(ARGB): the optional OSD plane.
    //   4. ProbeHdrCaps(): needs the video plane.
    //   5. ApplyDisplayMode(): the first modeset, with the SDR connector state.
    //   6. Start(): the display thread must not run before step 5 is done.
    if (!LoadDrmProps()) {
        esyslog("vaapivideo/display: failed to read the DRM properties");
        return false;
    }

    if (!BindDrmPlane(0, DRM_FORMAT_NV12)) {
        return false;
    }

    (void)BindDrmPlane(0, DRM_FORMAT_ARGB8888); // without an OSD plane, playback is unaffected

    ProbeHdrCaps();

    // Nothing is attached yet, and properties of planes the kernel has never seen only risk a rejected first commit. No
    // log, as ApplyDisplayMode() names the rejected mode.
    if (!ApplyDisplayMode(displayMode, /*blankPlanes=*/false)) {
        return false;
    }

    hwDeviceRef = hwDeviceGuard.release();
    initialized.store(true, std::memory_order_release);
    Start();
    return true;
}

[[nodiscard]] auto cVaapiDisplay::IsInitialized() const noexcept -> bool {
    return initialized.load(std::memory_order_acquire);
}

auto cVaapiDisplay::Shutdown() -> void {
    const bool wasInitialized = initialized.exchange(false, std::memory_order_acq_rel);
    if (!wasInitialized) {
        return;
    }
    dsyslog("vaapivideo/display: shutting down");

    // clearing before stopping: the other way round the display thread could start one more import between the two
    // stores.
    clearing.store(true, std::memory_order_release);
    stopping.store(true, std::memory_order_release);

    // If the CRTC was disabled from outside (display disconnect, TTY switch), the page-flip event never arrives and the
    // display thread would spin forever.
    flipPending.store(false, std::memory_order_release);

    frameSlotCondition.Broadcast();
    Cancel(1);

    const cTimeMs timeout(500);
    while (!hasExited.load(std::memory_order_acquire) && !timeout.TimedOut()) {
        frameSlotCondition.Broadcast();
        flipPending.store(false, std::memory_order_release);
        cCondWait::SleepMs(10);
    }

    if (!hasExited.load(std::memory_order_acquire)) {
        isyslog("vaapivideo/display: display thread still running after 500ms -- waiting longer");
        const cTimeMs drainTimeout(2000);
        while (!hasExited.load(std::memory_order_acquire) && !drainTimeout.TimedOut()) {
            frameSlotCondition.Broadcast();
            flipPending.store(false, std::memory_order_release);
            cCondWait::SleepMs(50);
        }
    }

    if (!hasExited.load(std::memory_order_acquire)) {
        esyslog("vaapivideo/display: display thread did not exit -- its resources may leak");
    }

    // Residual page-flip events would stay pending on the fd for its next user. Not while the display thread still
    // runs: it may be inside drmHandleEvent() (see the DRM fd rule in the file header).
    if (hasExited.load(std::memory_order_acquire)) {
        for (int i = 0; i < DISPLAY_DRAIN_ITERATION_LIMIT && DrainDrmEvents(0); ++i) {
        }
    } else {
        dsyslog("vaapivideo/display: residual DRM events left pending -- display thread still running");
    }

    // One commit clears planes, HDR state and CRTC, so fbcon or the next DRM client finds no BT.2020, 10 bpc or 4:2:0
    // still set.
    if (drmFd >= 0) {
        cAtomicRequest request;
        AppendSdrOutput(request, SelectLinkFormat(DeepLink::None, /*hdr=*/false, /*deepRequested=*/false));
        if (videoPlaneId != 0) {
            request.AddProp(videoPlaneId, videoProps.fbId, 0);
            request.AddProp(videoPlaneId, videoProps.crtcId, 0);
        }
        if (osdPlaneId != 0) {
            request.AddProp(osdPlaneId, osdProps.fbId, 0);
            request.AddProp(osdPlaneId, osdProps.crtcId, 0);
        }
        if (modesetProps.valid) {
            request.AddProp(crtcId, modesetProps.crtcActive, 0);
            request.AddProp(crtcId, modesetProps.crtcModeId, 0);
            request.AddProp(connectorId, modesetProps.connectorCrtcId, 0);
        }
        (void)CommitRequest(request, DRM_MODE_ATOMIC_ALLOW_MODESET);
    }

    {
        const cMutexLock lock(&bufferMutex);
        pendingFrames.clear();
        pendingDepth.store(0, std::memory_order_release);
        displayedBuffer = DrmFramebuffer{};
        pendingBuffer = DrmFramebuffer{};
        pipPictures.clear();
        pipShown.reset();
    }
    pipCanvas.reset();
    blankFb = DrmFramebuffer{};

    // Blobs only now that the CRTC is disabled: the kernel references the mode blob while ACTIVE=1.
    if (hwDeviceRef) {
        av_buffer_unref(&hwDeviceRef);
    }
    if (modeBlobId != 0 && drmFd >= 0) {
        drmModeDestroyPropertyBlob(drmFd, modeBlobId);
        modeBlobId = 0;
    }
    if (appliedHdrBlobId != 0 && drmFd >= 0) {
        if (drmModeDestroyPropertyBlob(drmFd, appliedHdrBlobId) != 0) [[unlikely]] {
            esyslog("vaapivideo/display: failed to destroy applied HDR blob: %s", std::strerror(errno));
        }
        appliedHdrBlobId = 0;
    }
    if (staleHdrBlobId != 0 && drmFd >= 0) {
        if (drmModeDestroyPropertyBlob(drmFd, staleHdrBlobId) != 0) [[unlikely]] {
            esyslog("vaapivideo/display: failed to destroy pending HDR blob: %s", std::strerror(errno));
        }
        staleHdrBlobId = 0;
    }
    // SDR baseline for a new Initialize(). Locked, as SVDRP may still read or stage HDR state meanwhile.
    {
        const cMutexLock lock(&hdrStateMutex);
        appliedHdrState = {};
        stagedHdrState = {};
    }
}

// ============================================================================
// === FRAMES ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::GetPickDelay90k() const noexcept -> std::optional<int64_t> {
    const uint32_t refreshMilliHz = GetOutputRefreshMilliHz();
    const int64_t phaseUs = scanoutPhaseUs.load(std::memory_order_relaxed);
    if (phaseUs == 0 || refreshMilliHz == 0) [[unlikely]] {
        return std::nullopt;
    }
    const int64_t periodUs = 1'000'000'000LL / refreshMilliHz;
    const int64_t elapsedUs = std::max<int64_t>((static_cast<int64_t>(cTimeMs::Now()) * 1000) - std::abs(phaseUs), 0);
    // Unreserved, the pick is under way; reserved, it follows the coming flip, whose event may be up to a period late.
    // Older still, no picks run (stream switch, mode change).
    const int64_t pickUs = phaseUs < 0 ? periodUs : 0;
    if (elapsedUs >= pickUs + periodUs) {
        return std::nullopt;
    }
    return std::max<int64_t>(pickUs - elapsedUs, 0) * PTS_TICKS_PER_MS / 1000;
}

[[nodiscard]] auto cVaapiDisplay::GetScanoutDelay90k() const noexcept -> int64_t {
    const uint32_t refreshMilliHz = GetOutputRefreshMilliHz();
    const int64_t phaseUs = scanoutPhaseUs.load(std::memory_order_relaxed);
    if (phaseUs == 0 || refreshMilliHz == 0) [[unlikely]] {
        return 0;
    }
    const int64_t periodUs = 1'000'000'000LL / refreshMilliHz;
    // cTimeMs truncates to ms: a flip in this millisecond can lie ahead of it.
    const int64_t elapsedUs = (static_cast<int64_t>(cTimeMs::Now()) * 1000) - std::abs(phaseUs);
    if (std::abs(elapsedUs) >= periodUs) {
        return 0; // no flip within a period (start, pause, stream switch): the grid may have moved
    }
    // Reserved: the next vblank shows what the display already chose, this frame the one after.
    const int64_t slots = phaseUs < 0 ? 2 : 1;
    return ((slots * periodUs) - std::max<int64_t>(elapsedUs, 0)) * PTS_TICKS_PER_MS / 1000;
}

[[nodiscard]] auto cVaapiDisplay::GrabDisplayedFrame(StreamHdrKind &hdrKind) -> std::unique_ptr<AVFrame, FreeAVFrame> {
    if (!initialized.load(std::memory_order_acquire)) [[unlikely]] {
        dsyslog("vaapivideo/display: cannot grab -- display not running");
        return nullptr;
    }

    // bufferMutex covers only the new references, never the slow download. The download syncs the surface through the
    // producing VPP context, which the token keeps alive; declared before `source`, so it is released after it.
    FilterGraphToken sourceGraphToken;
    std::unique_ptr<AVFrame, FreeAVFrame> source;
    {
        const cMutexLock lock(&bufferMutex);
        // A modeset blanks the planes before it drops both buffers.
        if (modesetActive.load(std::memory_order_acquire)) [[unlikely]] {
            dsyslog("vaapivideo/display: cannot grab -- mode change in progress");
            return nullptr;
        }
        // Frames still flow while the video window is off-screen.
        if (videoPlaneDetached.load(std::memory_order_acquire)) [[unlikely]] {
            dsyslog("vaapivideo/display: cannot grab -- video window off-screen");
            return nullptr;
        }
        // pendingBuffer is on screen once its flip has landed; displayedBuffer would then be the previous picture, for
        // a still the black frame ahead of it.
        const DrmFramebuffer &onScreen =
            pendingBufferShown.load(std::memory_order_acquire) ? pendingBuffer : displayedBuffer;
        if (!onScreen.frame) [[unlikely]] {
            dsyslog("vaapivideo/display: cannot grab -- no frame on screen yet");
            return nullptr;
        }
        source.reset(av_frame_clone(onScreen.frame));
        sourceGraphToken = onScreen.graphToken;
        // Under the lock as well: the next commit may change the HDR state.
        hdrKind = GetActiveHdrKind();
    }

    std::unique_ptr<AVFrame, FreeAVFrame> target{av_frame_alloc()};
    if (!source || !target) [[unlikely]] {
        esyslog("vaapivideo/display: cannot grab -- out of memory");
        return nullptr;
    }

    // A download racing the VPP on one VADisplay hangs the driver.
    const cMutexLock vaLock(&vaDriverMutex);
    if (const int ret = av_hwframe_transfer_data(target.get(), source.get(), 0); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/display: av_hwframe_transfer_data failed for the grab: %s", AvErr(ret).data());
        return nullptr;
    }
    return target;
}

[[nodiscard]] auto cVaapiDisplay::RefShownSurface(uint64_t lastSerial) -> ShownSurface {
    ShownSurface shown;
    if (!initialized.load(std::memory_order_acquire)) [[unlikely]] {
        return shown;
    }
    // pendingBuffer even before its flip: it is on screen by the next VSync, and the LEDs lag the TV anyway.
    // lastFrameCommitMs is 0 after a stream switch, whose old picture stays up until a commit that may never come
    // (stop, radio).
    const cMutexLock lock(&bufferMutex);
    if (clearing.load(std::memory_order_acquire) || lastFrameCommitMs.load(std::memory_order_acquire) == 0 ||
        modesetActive.load(std::memory_order_acquire) || videoPlaneDetached.load(std::memory_order_acquire) ||
        !pendingBuffer.frame || pendingSynthetic) {
        return shown;
    }
    shown.serial = commitSerial;
    if (commitSerial != lastSerial) {
        shown.frame.reset(av_frame_clone(pendingBuffer.frame));
        shown.graphToken = pendingBuffer.graphToken;
        shown.hdrKind = GetActiveHdrKind();
    }
    return shown;
}

[[nodiscard]] auto cVaapiDisplay::SubmitFrame(std::unique_ptr<VaapiFrame> frame, int timeoutMs) -> bool {
    // Relaxed pre-checks, repeated under bufferMutex below.
    if (!frame || !initialized.load(std::memory_order_relaxed) || clearing.load(std::memory_order_relaxed) ||
        modesetActive.load(std::memory_order_relaxed)) [[unlikely]] {
        return false;
    }

    const cMutexLock lock(&bufferMutex);

    if (pendingFrames.size() >= DISPLAY_PRERENDER_CAPACITY) {
        if (timeoutMs == 0) {
            return false;
        }

        // The gates are checked per slice, so an unbounded wait cannot outlive a stream switch, modeset or shutdown.
        const cTimeMs timeout(timeoutMs > 0 ? timeoutMs : 0);
        while (pendingFrames.size() >= DISPLAY_PRERENDER_CAPACITY && initialized.load(std::memory_order_relaxed)) {
            if (clearing.load(std::memory_order_relaxed) || modesetActive.load(std::memory_order_relaxed)) {
                return false;
            }
            if (timeoutMs > 0 && timeout.TimedOut()) {
                break;
            }
            frameSlotCondition.TimedWait(bufferMutex, 10);
        }

        if (pendingFrames.size() >= DISPLAY_PRERENDER_CAPACITY) [[unlikely]] {
            return false;
        }
    }

    // Every teardown path sets its flag before it takes bufferMutex to drop the queue: either the flag is visible here
    // or the clear sweeps this push, so no stale frame survives.
    if (!initialized.load(std::memory_order_relaxed) || clearing.load(std::memory_order_relaxed) ||
        modesetActive.load(std::memory_order_relaxed)) [[unlikely]] {
        return false;
    }

    pendingFrames.push_back(std::move(frame));
    pendingDepth.store(pendingFrames.size(), std::memory_order_release);
    frameSlotCondition.Broadcast(); // an idle display thread waits for its first frame
    return true;
}

// ============================================================================
// === STREAM SWITCH ===
// ============================================================================

auto cVaapiDisplay::BeginStreamSwitch() -> void {
    // The order matters: gate the display thread, drop the queue (unblocks SubmitFrame()), let the flip in flight land,
    // then hold importMutex. Both framebuffers stay, so the last picture stays up.
    clearing.store(true, std::memory_order_release);
    {
        const cMutexLock lock(&bufferMutex);
        pendingFrames.clear();
        pendingDepth.store(0, std::memory_order_release);
        frameSlotCondition.Broadcast();
    }
    // Best effort: after a timeout only the drain is unconfirmed (see WaitForPageFlip()).
    const uint32_t refreshMilliHz = std::max(outputRefreshMilliHz.load(std::memory_order_acquire), 1U);
    const auto flipTimeoutMs =
        static_cast<int>(((DISPLAY_FLIP_TIMEOUT_VSYNCS * 1'000'000U) + refreshMilliHz - 1) / refreshMilliHz);
    if (!WaitForPageFlip(flipTimeoutMs)) [[unlikely]] {
        esyslog("vaapivideo/display: page flip still pending at the stream switch -- timed out");
    }
    importMutex.Lock();
    // Under importMutex, or a commit in flight could still store its old timestamp.
    lastFrameCommitMs.store(0, std::memory_order_release);
    firstPicture.store((firstPicture.load(std::memory_order_relaxed) | 1) + 1, std::memory_order_release);
}

auto cVaapiDisplay::EndStreamSwitch() -> void {
    // Unlocked before the gate opens: the display thread re-checks clearing under importMutex, so it never sees it
    // false during a teardown.
    importMutex.Unlock();
    clearing.store(false, std::memory_order_release);
}

// ============================================================================
// === DISPLAY MODE ===
// ============================================================================

auto cVaapiDisplay::AppendLinkFormat(cAtomicRequest &request, const LinkFormat &link) const -> void {
    // AUTO is written as well, to clear a format an earlier client left.
    request.AddProp(connectorId, hdrProps.colorFormat,
                    link.yuv420 ? hdrProps.colorFormatYuv420 : hdrProps.colorFormatAuto);
    request.AddProp(connectorId, hdrProps.maxBpc, link.bpc);
}

auto cVaapiDisplay::AppendModeset(cAtomicRequest &request, uint32_t blobId, bool blankPlanes) const -> void {
    if (videoPlaneId != 0 && (blankPlanes || blankFb.IsValid())) {
        AppendVideoBlank(request);
    }
    if (osdPlaneId != 0 && blankPlanes) {
        request.AddProp(osdPlaneId, osdProps.fbId, 0);
        request.AddProp(osdPlaneId, osdProps.crtcId, 0);
    }
    request.AddProp(crtcId, modesetProps.crtcActive, 1);
    request.AddProp(crtcId, modesetProps.crtcModeId, blobId);
    request.AddProp(connectorId, modesetProps.connectorCrtcId, crtcId);
    // The console or boot splash leaves a gamma table on the CRTC. Even a linear one ruins video: amdgpu then decodes
    // sRGB ahead of the YUV matrix (green picture), i915 cuts 10 bits to its 8-bit palette.
    request.AddProp(crtcId, modesetProps.crtcCtm, 0);
    request.AddProp(crtcId, modesetProps.crtcDegammaLut, 0);
    request.AddProp(crtcId, modesetProps.crtcGammaLut, 0);
}

auto cVaapiDisplay::AppendSdrOutput(cAtomicRequest &request, const LinkFormat &link) const -> void {
    request.AddProp(connectorId, hdrProps.hdrOutputMetadata, 0);
    if (hdrProps.hasColorspace) {
        request.AddProp(connectorId, hdrProps.colorspace, hdrProps.colorspaceDefault);
    }
    AppendLinkFormat(request, link);
}

auto cVaapiDisplay::AppendVideoBlank(cAtomicRequest &request) const -> void {
    request.AddProp(videoPlaneId, videoProps.fbId, blankFb.fbId);
    request.AddProp(videoPlaneId, videoProps.crtcId, blankFb.IsValid() ? crtcId : 0);
    if (!blankFb.IsValid()) {
        return;
    }
    request.AddProp(videoPlaneId, videoProps.srcX, 0);
    request.AddProp(videoPlaneId, videoProps.srcY, 0);
    request.AddProp(videoPlaneId, videoProps.srcW, static_cast<uint64_t>(blankFb.width) << 16);
    request.AddProp(videoPlaneId, videoProps.srcH, static_cast<uint64_t>(blankFb.height) << 16);
    request.AddProp(videoPlaneId, videoProps.crtcX, 0);
    request.AddProp(videoPlaneId, videoProps.crtcY, 0);
    request.AddProp(videoPlaneId, videoProps.crtcW, blankFb.width);
    request.AddProp(videoPlaneId, videoProps.crtcH, blankFb.height);
}

namespace {

/// Log text for how a mode of @p modeClockKhz carries 10 bpc, or what prevents it. @p refused420: the kernel test ruled
/// 4:2:0 out.
[[nodiscard]] auto DeepLinkLabel(DeepLink link, const DisplayCaps &caps, uint32_t modeClockKhz, bool refused420)
    -> std::string {
    switch (link) {
        case DeepLink::Rgb:
            return "possible as RGB";
        case DeepLink::Yuv420:
            return "possible as YCbCr 4:2:0";
        case DeepLink::None:
            break;
    }
    if (!caps.CanDriveDeepPlane()) {
        return std::format("none: the video plane has no {}", caps.planeSupportsP010 ? "BT.709 encoding" : "P010");
    }
    const char *const none = caps.linkDithers ? "none, the GPU dithers 10-bit frames" : "none";
    if (!caps.hasMaxBpc || caps.maxBpcSupported < 10) {
        return std::format("{}: the driver offers no 10 bits on this connector", none);
    }
    const std::string rgb = caps.sinkDeepColor30 ? std::format("10-bit RGB needs {:.1f}MHz, the display takes {}MHz",
                                                               modeClockKhz / 800.0, caps.sinkMaxTmdsKhz / 1000U)
                                                 : "the display takes no 10-bit RGB";
    const char *yuv420 = "4:2:0 does not fit either";
    if (refused420) {
        yuv420 = "the driver refused 4:2:0";
    } else if (!caps.hasYuv420Format) {
        yuv420 = "the driver offers no 4:2:0";
    } else if (!caps.sinkDeepColor30Yuv420) {
        yuv420 = "the display takes no 10-bit 4:2:0";
    }
    return std::format("{}: {}, {}", none, rgb, yuv420);
}

} // namespace

[[nodiscard]] auto cVaapiDisplay::ApplyDisplayMode(const drmModeModeInfo &mode, bool blankPlanes) -> bool {
    const double refreshHz = static_cast<double>(ModeRefreshMilliHz(mode)) / 1000.0;

    // The old mode blob stays alive across the commit: the kernel references it while ACTIVE=1, and it is the fallback
    // when the new mode is rejected.
    const uint32_t prevBlobId = modeBlobId;
    uint32_t newBlobId = 0;
    if (drmModeCreatePropertyBlob(drmFd, &mode, sizeof(mode), &newBlobId) < 0) {
        esyslog("vaapivideo/display: failed to create mode blob for %ux%u@%.3fHz: %s", mode.hdisplay, mode.vdisplay,
                refreshHz, std::strerror(errno));
        return false;
    }

    // The old framebuffer must outlive the commit, as RmFB switches off a plane that still shows it.
    DrmFramebuffer prevBlankFb;
    const bool resizeBlankFb =
        isAmdgpu && (!blankFb.IsValid() || blankFb.width != mode.hdisplay || blankFb.height != mode.vdisplay);
    if (resizeBlankFb) {
        prevBlankFb = std::exchange(blankFb, CreateBlankFb(mode.hdisplay, mode.vdisplay));
    }

    // The EDID allows 4:2:0 in some modes only, so the kernel tests the modeset below.
    DeepLink deepLink = displayCaps.SelectDeepLink(mode.clock);
    bool refused420 = false;
    if (deepLink == DeepLink::Yuv420) {
        cAtomicRequest test;
        AppendModeset(test, newBlobId, blankPlanes);
        AppendSdrOutput(test, SelectLinkFormat(deepLink, /*hdr=*/false, /*deepRequested=*/true));
        if (test.HasFailed() ||
            drmModeAtomicCommit(drmFd, test.GetHandle(), DRM_MODE_ATOMIC_TEST_ONLY | DRM_MODE_ATOMIC_ALLOW_MODESET,
                                nullptr) != 0) {
            dsyslog("vaapivideo/display: 4:2:0 test commit failed at %ux%u@%.3fHz: %s", mode.hdisplay, mode.vdisplay,
                    refreshHz, test.HasFailed() ? "incomplete atomic request" : std::strerror(errno));
            deepLink = DeepLink::None;
            refused420 = true;
        }
    }

    cAtomicRequest request;
    AppendModeset(request, newBlobId, blankPlanes);
    // SDR baseline and link depth in the same commit: a second ALLOW_MODESET would retrain the HDMI link again, and an
    // AVR locked onto an IEC61937 bitstream then plays it as PCM noise.
    bool deepRequested = false;
    {
        const cMutexLock lock(&hdrStateMutex);
        deepRequested = deepLinkRequested;
    }
    const LinkFormat sdrLink = SelectLinkFormat(deepLink, /*hdr=*/false, deepRequested);
    AppendSdrOutput(request, sdrLink);

    if (!CommitRequest(request, DRM_MODE_ATOMIC_ALLOW_MODESET)) {
        esyslog("vaapivideo/display: driver rejected mode %ux%u@%.3fHz", mode.hdisplay, mode.vdisplay, refreshHz);
        // Only the rejected blob: the live CRTC still references the previous one.
        if (drmModeDestroyPropertyBlob(drmFd, newBlobId) != 0) [[unlikely]] {
            esyslog("vaapivideo/display: failed to destroy rejected mode blob: %s", std::strerror(errno));
        }
        if (resizeBlankFb) {
            blankFb = std::move(prevBlankFb);
        }
        return false;
    }

    modeBlobId = newBlobId;
    foreignModeBlobId.reset(); // blob IDs are reused: the next takeover may bring this one back
    if (prevBlobId != 0 && drmModeDestroyPropertyBlob(drmFd, prevBlobId) != 0) [[unlikely]] {
        esyslog("vaapivideo/display: failed to destroy previous mode blob: %s", std::strerror(errno));
    }

    {
        const cMutexLock lock(&modeRequestMutex);
        activeMode = mode;
    }
    // An SDR first frame then matches the applied state, so its flip needs no ALLOW_MODESET, which could retrain an AVR
    // during its IEC61937 lock-in.
    {
        const cMutexLock lock(&hdrStateMutex);
        appliedHdrState = HdrStreamInfo{};
        appliedLink = sdrLink;
        activeDeepLink = deepLink;
    }
    // "max bpc" is only a ceiling: the driver may run fewer bits.
    const std::string sdrLabel = sdrLink.bpc != 0 ? std::format("; SDR asks for {} bits", sdrLink.bpc) : std::string{};
    isyslog("vaapivideo/display: 10-bit link at %ux%u@%.3fHz -- %s%s", mode.hdisplay, mode.vdisplay, refreshHz,
            DeepLinkLabel(deepLink, displayCaps, mode.clock, refused420).c_str(), sdrLabel.c_str());
    // The commit dropped the kernel's reference to the HDR blobs; not destroyed here, they leak on every mode change.
    for (uint32_t *blobId : {&appliedHdrBlobId, &staleHdrBlobId}) {
        if (*blobId != 0) {
            if (drmModeDestroyPropertyBlob(drmFd, *blobId) != 0) [[unlikely]] {
                esyslog("vaapivideo/display: failed to destroy HDR blob on mode change: %s", std::strerror(errno));
            }
            *blobId = 0;
        }
    }
    // The new mode has its own bandwidth headroom: probe OSD over P010 anew.
    osdDeepNeedsModeset = false;
    osdDeepSuppressed = false;
    if (blankPlanes) {
        videoPlaneDeep = false;
    }
    return true;
}

[[nodiscard]] auto cVaapiDisplay::CreateBlankFb(uint32_t width, uint32_t height) const -> DrmFramebuffer {
    drm_mode_create_dumb request{};
    request.width = width;
    request.height = height;
    request.bpp = 32;
    if (drmIoctl(drmFd, DRM_IOCTL_MODE_CREATE_DUMB, &request) != 0) [[unlikely]] {
        esyslog("vaapivideo/display: DRM_IOCTL_MODE_CREATE_DUMB failed: %s", std::strerror(errno));
        return {};
    }
    // Black already: the kernel hands out dumb buffers zeroed.
    DrmFramebuffer fb;
    fb.drmFd = drmFd;
    fb.gemHandle = request.handle;
    fb.height = height;
    fb.width = width;
    const std::array<uint32_t, 4> handles{request.handle, 0, 0, 0};
    const std::array<uint32_t, 4> pitches{request.pitch, 0, 0, 0};
    const std::array<uint32_t, 4> offsets{};
    if (drmModeAddFB2(drmFd, width, height, DRM_FORMAT_XRGB8888, handles.data(), pitches.data(), offsets.data(),
                      &fb.fbId, 0) != 0) [[unlikely]] {
        esyslog("vaapivideo/display: drmModeAddFB2 failed for the blank picture: %s", std::strerror(errno));
    }
    return fb;
}

[[nodiscard]] auto cVaapiDisplay::GetActiveMode() const -> drmModeModeInfo {
    const cMutexLock lock(&modeRequestMutex);
    return activeMode;
}

[[nodiscard]] auto cVaapiDisplay::GetRequestedMode() const -> drmModeModeInfo {
    const cMutexLock lock(&modeRequestMutex);
    return modeRequest;
}

[[nodiscard]] auto cVaapiDisplay::GetTargetRefreshMilliHz() const noexcept -> uint32_t {
    // The latest request, so a graph built during the modeset already paces for the new rate: with fps=50 a 24p file
    // drops frames on the new mode. Derived under the lock, as a finished modeset could overwrite a separately
    // published rate while a newer request is queued.
    const cMutexLock lock(&modeRequestMutex);
    const uint32_t rateMilliHz = ModeRefreshMilliHz(modeRequestRejected ? activeMode : modeRequest);
    return rateMilliHz > 0 ? rateMilliHz : CONFIG_DISPLAY_REFRESH_DEFAULT_HZ * 1000U;
}

auto cVaapiDisplay::PerformModeChange() -> void {
    drmModeModeInfo wanted{};
    bool alreadyActive = false;
    {
        // Cleared under the lock RequestDisplayMode() publishes under, so no request gets lost in between.
        const cMutexLock lock(&modeRequestMutex);
        wanted = modeRequest;
        alreadyActive = IsSameOutputMode(wanted, activeMode);
        // Keeps frames sized for the outgoing mode out of the queue. Set before modeRequestPending clears, so
        // IsModeChangePending() sees no gap.
        modesetActive.store(!alreadyActive, std::memory_order_release);
        modeRequestPending.store(false, std::memory_order_release);
    }
    // Skipping the commit spares the sink a link retrain. The canceled request may already have set the rate of a VPP
    // build, so the decoder rebuilds for the programmed one.
    if (alreadyActive) {
        geometryChangePending.store(true, std::memory_order_release);
        return;
    }

    scanoutPhaseUs.store(0, std::memory_order_relaxed); // the old mode's vblank grid is void
    {
        const cMutexLock lock(&bufferMutex);
        pendingFrames.clear();
        pendingDepth.store(0, std::memory_order_release);
        frameSlotCondition.Broadcast();
    }

    const bool applied = ApplyDisplayMode(wanted, /*blankPlanes=*/true);
    // The blank commit cleared what the caches describe; after a rejected one the next commit merely rewrites the full
    // state.
    ResetPlaneStateCaches();

    if (applied) {
        // Only once the commit detached them, as drmModeRmFB() switches off a plane that still shows the framebuffer,
        // and before Action() repeats one sized for the old mode.
        {
            const cMutexLock lock(&bufferMutex);
            displayedBuffer = DrmFramebuffer{};
            pendingBuffer = DrmFramebuffer{};
        }
        PublishOutputGeometry(wanted);
        // The commit detached the OSD plane; a stale id would stall WaitForOsdHidden() for its full timeout. currentOsd
        // is staged again, so a skin that never repaints gets its overlay back, clipped to the new mode.
        {
            const cMutexLock lock(&osdMutex);
            lastCommittedOsdFbId = 0;
            osdDirty = true;
            ++osdGen;
        }
        awaitingResizedFb = true;
        resizeWaitSinceMs = cTimeMs::Now();
        // Last: the decoder rebuilds on this flag and must see the new geometry.
        geometryChangePending.store(true, std::memory_order_release);
        modeGen.fetch_add(1, std::memory_order_acq_rel);
        isyslog("vaapivideo/display: switched display mode to %ux%u@%.3fHz%s", GetOutputWidth(), GetOutputHeight(),
                static_cast<double>(GetOutputRefreshMilliHz()) / 1000.0, Stereo3dLabel(wanted.flags));
    } else {
        // The old mode and the old OSD are still in place, so lastCommittedOsdFbId stays. No retry, as the mode would
        // be rejected again.
        esyslog("vaapivideo/display: keeping the current mode %ux%u@%.3fHz", GetOutputWidth(), GetOutputHeight(),
                static_cast<double>(GetOutputRefreshMilliHz()) / 1000.0);
        // The decoder may have built its graph for the rejected rate: without a rebuild a 24p file runs without its fps
        // filter on 50 Hz. The rate of a newer queued request takes precedence.
        {
            const cMutexLock lock(&modeRequestMutex);
            if (!modeRequestPending.load(std::memory_order_relaxed)) {
                modeRequestRejected = true;
            }
        }
        geometryChangePending.store(true, std::memory_order_release);
    }

    modesetActive.store(false, std::memory_order_release);
}

auto cVaapiDisplay::PublishOutputGeometry(const drmModeModeInfo &mode) -> void {
    const uint64_t prevGeometry = outputGeometry.load(std::memory_order_acquire);
    const auto prevWidth = static_cast<uint32_t>(prevGeometry >> 32);
    const auto prevHeight = static_cast<uint32_t>(prevGeometry & 0xFFFFFFFFULL);

    // Pixel aspect before geometry, modeGen (bumped by the caller) after both: no reader can load the pair coherently,
    // so GetOsdSize() brackets its reads with the generation and retries.
    const AspectRatio pixelAspect = ModePixelAspectRatio(mode);
    outputPixelAspect.store((static_cast<uint64_t>(pixelAspect.num) << 32) | static_cast<uint64_t>(pixelAspect.den),
                            std::memory_order_release);
    outputGeometry.store((static_cast<uint64_t>(mode.hdisplay) << 32) | static_cast<uint64_t>(mode.vdisplay),
                         std::memory_order_release);
    // A degenerate mode yields 0. The 50 Hz fallback is coupled to the frame-rate fallback in
    // cVideoFilterChain::Build(): changing only one desyncs the A/V controllers.
    const uint32_t rateMilliHz = ModeRefreshMilliHz(mode);
    outputRefreshMilliHz.store(rateMilliHz > 0 ? rateMilliHz : 50000U, std::memory_order_release);

    const cRect fullRect(0, 0, static_cast<int>(mode.hdisplay), static_cast<int>(mode.vdisplay));
    const cMutexLock lock(&videoRectMutex);
    // A skin may hold a scaled video window via ScaleVideo(), of which the device keeps no copy. So the rects are
    // mapped proportionally, and only a full-screen one (or an unknown old size) becomes full-screen.
    const auto remap = [&](const cRect &rect) -> cRect {
        if (prevWidth == 0 || prevHeight == 0) {
            return fullRect;
        }
        if (rect.X() == 0 && rect.Y() == 0 && rect.Width() == static_cast<int>(prevWidth) &&
            rect.Height() == static_cast<int>(prevHeight)) {
            return fullRect;
        }
        const auto scale = [](int value, uint32_t from, uint32_t to) -> int {
            return static_cast<int>((static_cast<int64_t>(value) * to) / from);
        };
        return NormalizeVideoRect(
            {scale(rect.X(), prevWidth, mode.hdisplay), scale(rect.Y(), prevHeight, mode.vdisplay),
             scale(rect.Width(), prevWidth, mode.hdisplay), scale(rect.Height(), prevHeight, mode.vdisplay)});
    };
    videoRect = remap(videoRect);
    targetVideoRect = remap(targetVideoRect);
}

auto cVaapiDisplay::RequestDisplayMode(const drmModeModeInfo &mode) -> void {
    if (!initialized.load(std::memory_order_acquire) || mode.hdisplay == 0 || mode.vdisplay == 0) [[unlikely]] {
        return;
    }
    const cMutexLock lock(&modeRequestMutex);
    // A repeat of the latest request changes nothing: it is queued, programmed, or was rejected and would be again.
    if (IsSameOutputMode(modeRequest, mode)) {
        return;
    }
    modeRequest = mode;
    modeRequestRejected = false;
    modeRequestPending.store(true, std::memory_order_release);
}

[[nodiscard]] auto cVaapiDisplay::RestoreDisplayMode() -> bool {
    // fbcon restores its mode by force, DRM master or not, when the foreground VT returns to text mode: it takes every
    // plane and swaps the mode blob or disables the CRTC. Flips that still fit keep landing, so nothing else would
    // bring the mode back.
    const std::unique_ptr<drmModeObjectProperties, FreeDrmObjectProperties> crtcProps{
        drmModeObjectGetProperties(drmFd, crtcId, DRM_MODE_OBJECT_CRTC)};
    if (!crtcProps) [[unlikely]] {
        return false;
    }
    uint64_t liveBlobId = modeBlobId;
    for (uint32_t i = 0; i < crtcProps->count_props; ++i) {
        if (crtcProps->props[i] == modesetProps.crtcModeId) {
            liveBlobId = crtcProps->prop_values[i];
            break;
        }
    }
    if (liveBlobId == modeBlobId || liveBlobId == foreignModeBlobId) [[likely]] {
        return false;
    }

    // fbcon leaves the connector alone, so HDR and link depth stay out of the commit (no second retrain). The planes
    // are blanked, as the console's framebuffer may not fit the mode.
    cAtomicRequest request;
    AppendModeset(request, modeBlobId, /*blankPlanes=*/true);
    commitFailLogTimer.Set(0); // one try per foreign mode: always log its cause
    const bool restored = CommitRequest(request, DRM_MODE_ATOMIC_ALLOW_MODESET);
    // Either way fbcon took every plane.
    ResetPlaneStateCaches();
    {
        const cMutexLock lock(&osdMutex);
        lastCommittedOsdFbId = 0;
        osdDirty = true;
        ++osdGen;
    }
    drmModeModeInfo mode{};
    {
        const cMutexLock lock(&modeRequestMutex);
        mode = activeMode;
    }
    const double refreshHz = static_cast<double>(ModeRefreshMilliHz(mode)) / 1000.0;
    if (!restored) {
        foreignModeBlobId = liveBlobId; // or this would retry every second
        esyslog("vaapivideo/display: cannot restore %ux%u@%.3fHz%s after another DRM client set a mode -- not retried "
                "until the mode changes",
                mode.hdisplay, mode.vdisplay, refreshHz, Stereo3dLabel(mode.flags));
        return false;
    }
    foreignModeBlobId.reset(); // see ApplyDisplayMode()
    videoPlaneDetached.store(true, std::memory_order_release);
    isyslog("vaapivideo/display: another DRM client set a mode -- restored %ux%u@%.3fHz%s", mode.hdisplay,
            mode.vdisplay, refreshHz, Stereo3dLabel(mode.flags));
    return true;
}

[[nodiscard]] auto cVaapiDisplay::SelectLinkFormat(DeepLink deepLink, bool hdr, bool deepRequested) const noexcept
    -> LinkFormat {
    // HDR always asks for 10, as the driver lowers it where needed; SDR only where it fits, to save a retrain. The
    // clamp serves HDR-only displays with a minimum above 8.
    const bool deep = hdr || (deepRequested && deepLink != DeepLink::None);
    // The driver signals BT.2020 in the link's format, and this sink does not list it for Y'CbCr.
    const bool rgbOnly = hdr && displayCaps.sinkBt2020Rgb && !displayCaps.sinkBt2020Ycc;
    return {.bpc = hdrProps.maxBpc != 0 ? std::clamp<uint64_t>(deep ? 10U : 8U, hdrProps.maxBpcMin, hdrProps.maxBpcMax)
                                        : 0,
            .yuv420 = deep && !rgbOnly && deepLink == DeepLink::Yuv420};
}

// ============================================================================
// === OUTPUT PROPERTIES ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::GetAspectRatio() const noexcept -> double {
    // Derived, so a mode change has one atomic less to keep coherent.
    uint32_t width = 0;
    uint32_t height = 0;
    GetOutputGeometry(width, height);
    const AspectRatio par = GetOutputPixelAspect();
    if (height == 0 || par.den == 0) [[unlikely]] {
        return CONFIG_DISPLAY_ASPECT_DEFAULT;
    }
    return (static_cast<double>(width) * par.num) / (static_cast<double>(height) * par.den);
}

auto cVaapiDisplay::GetOutputGeometry(uint32_t &width, uint32_t &height) const noexcept -> void {
    const uint64_t packed = outputGeometry.load(std::memory_order_acquire);
    width = static_cast<uint32_t>(packed >> 32);
    height = static_cast<uint32_t>(packed & 0xFFFFFFFFULL);
}

[[nodiscard]] auto cVaapiDisplay::GetOutputHeight() const noexcept -> uint32_t {
    return static_cast<uint32_t>(outputGeometry.load(std::memory_order_acquire) & 0xFFFFFFFFULL);
}

[[nodiscard]] auto cVaapiDisplay::GetOutputRefreshHz() const noexcept -> uint32_t {
    return (outputRefreshMilliHz.load(std::memory_order_acquire) + 500U) / 1000U;
}

[[nodiscard]] auto cVaapiDisplay::GetOutputWidth() const noexcept -> uint32_t {
    return static_cast<uint32_t>(outputGeometry.load(std::memory_order_acquire) >> 32);
}

// ============================================================================
// === VIDEO RECT ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::GetTargetVideoRect() const -> cRect {
    const cMutexLock lock(&videoRectMutex);
    return targetVideoRect;
}

[[nodiscard]] auto cVaapiDisplay::GetVideoRect() const -> cRect {
    const cMutexLock lock(&videoRectMutex);
    return videoRect;
}

[[nodiscard]] auto cVaapiDisplay::IsVideoRectOffScreen(const cRect &rect) const -> bool {
    const int outputWidth = static_cast<int>(GetOutputWidth());
    const int outputHeight = static_cast<int>(GetOutputHeight());
    if (rect.IsEmpty() || outputWidth < 2 || outputHeight < 2) {
        return false;
    }
    return !rect.Intersects(cRect(0, 0, outputWidth, outputHeight));
}

[[nodiscard]] auto cVaapiDisplay::NormalizeVideoRect(const cRect &rect) const -> cRect {
    const int outputWidth = static_cast<int>(GetOutputWidth());
    const int outputHeight = static_cast<int>(GetOutputHeight());
    // std::clamp() with lo > hi is undefined.
    if (outputWidth < 2 || outputHeight < 2) [[unlikely]] {
        return cRect::Null;
    }
    if (rect.IsEmpty()) {
        return {0, 0, outputWidth, outputHeight};
    }
    // 2-px alignment for 4:2:0 chroma.
    const int x = std::clamp(rect.X(), 0, outputWidth - 2) & ~1;
    const int y = std::clamp(rect.Y(), 0, outputHeight - 2) & ~1;
    const int w = std::clamp(rect.Width() & ~1, 2, (outputWidth - x) & ~1);
    const int h = std::clamp(rect.Height() & ~1, 2, (outputHeight - y) & ~1);
    return {x, y, w, h};
}

[[nodiscard]] auto cVaapiDisplay::SetVideoRect(const cRect &rect) -> bool {
    // Clamping an off-screen window would leave a 2x2 sliver at the edge.
    if (IsVideoRectOffScreen(rect)) {
        bool wasHidden = false;
        {
            const cMutexLock lock(&videoRectMutex);
            wasHidden = std::exchange(videoHidden, true);
        }
        if (!wasHidden) {
            dsyslog("vaapivideo/display: video window (%d,%d %dx%d) off-screen -- video plane detached", rect.X(),
                    rect.Y(), rect.Width(), rect.Height());
        }
        return false;
    }
    const cRect normalized = NormalizeVideoRect(rect);
    if (normalized.IsEmpty()) [[unlikely]] {
        return false;
    }
    // PresentBuffer() promotes videoRect with the first framebuffer of the new size.
    bool sizeChanged = false;
    bool wasHidden = false;
    {
        const cMutexLock lock(&videoRectMutex);
        sizeChanged = normalized.Width() != targetVideoRect.Width() || normalized.Height() != targetVideoRect.Height();
        targetVideoRect = normalized;
        wasHidden = std::exchange(videoHidden, false);
    }
    if (wasHidden) {
        dsyslog("vaapivideo/display: video window back on screen");
    }
    return sizeChanged;
}

// ============================================================================
// === PICTURE IN PICTURE ===
// ============================================================================

/// Shared by the display thread and, as their graphToken, the surfaces it drew: the last one frees it.
struct cVaapiDisplay::PipCanvas {
    explicit PipCanvas(cMutex &driverMutex) : vaDriverMutex(&driverMutex) {} ///< CreatePipCanvas() fills in the rest
    ~PipCanvas() noexcept; ///< Frees context, config and surfaces under vaDriverMutex
    ///@{
    PipCanvas(const PipCanvas &) = delete; ///< Owns VA objects: no copies, no moves
    PipCanvas(PipCanvas &&) noexcept = delete;
    auto operator=(const PipCanvas &) -> PipCanvas & = delete;
    auto operator=(PipCanvas &&) noexcept -> PipCanvas & = delete;
    ///@}

    bool alphaSupported{};                                   ///< The VPP blends a layer with a global alpha
    std::unique_ptr<AVFrame, FreeAVFrame> black;             ///< Small surface for the bars around the main picture
    std::unique_ptr<AVBufferRef, FreeAVBufferRef> framesRef; ///< Pool of the output surfaces
    VAConfigID vaConfig{VA_INVALID_ID};                      ///< VideoProc config of vaContext
    VAContextID vaContext{VA_INVALID_ID};                    ///< VPP context
    VADisplay vaDisplay{};                                   ///< The device's VADisplay (from framesRef)
    cMutex *vaDriverMutex;                                   ///< Borrowed from cVaapiDisplay
};

cVaapiDisplay::PipCanvas::~PipCanvas() noexcept {
    const cMutexLock vaLock(vaDriverMutex);
    if (vaContext != VA_INVALID_ID) {
        if (const VAStatus status = vaDestroyContext(vaDisplay, vaContext); status != VA_STATUS_SUCCESS) {
            esyslog("vaapivideo/display: vaDestroyContext failed: %s", vaErrorStr(status));
        }
    }
    if (vaConfig != VA_INVALID_ID) {
        if (const VAStatus status = vaDestroyConfig(vaDisplay, vaConfig); status != VA_STATUS_SUCCESS) {
            esyslog("vaapivideo/display: vaDestroyConfig failed: %s", vaErrorStr(status));
        }
    }
    black.reset(); // the last references destroy the surfaces, which needs the lock too
    framesRef.reset();
}

auto cVaapiDisplay::AdvancePipLocked() -> void {
    const auto nowMs = static_cast<int64_t>(cTimeMs::Now());
    // More than one when the window's rate is above the display's, or after a delay.
    while (!pipPictures.empty()) {
        const auto dueMs = static_cast<int64_t>(pipPictures.front()->dueMs);
        int64_t toleranceMs = 0;
        if (pipShown) {
            const int64_t durationMs = dueMs - static_cast<int64_t>(pipShown->dueMs);
            const int64_t heldMs = nowMs - static_cast<int64_t>(pipShownSinceMs);
            const int64_t halfVsyncMs = 500'000 / std::max(GetOutputRefreshMilliHz(), 1U);
            toleranceMs =
                heldMs >= durationMs - halfVsyncMs ? DISPLAY_PIP_DUE_TOLERANCE_MS : -DISPLAY_PIP_DUE_TOLERANCE_MS;
        }
        if (dueMs > nowMs + toleranceMs) {
            return;
        }
        pipShown = std::move(pipPictures.front());
        pipPictures.pop_front();
        pipShownSinceMs = static_cast<uint64_t>(nowMs);
        pipDirty = true;
    }
}

[[nodiscard]] auto cVaapiDisplay::BlendPip(const VaapiFrame &mainPicture) -> std::unique_ptr<VaapiFrame> {
    std::shared_ptr<const PipPicture> pip;
    {
        // Taken over here, not with the commit: a ClearPip() in between must not get lost.
        const cMutexLock lock(&bufferMutex);
        pip = pipShown;
        pipDirty = false;
    }
    if (!pip) [[likely]] {
        pipCanvas.reset(); // several full-screen surfaces
        return nullptr;
    }
    if (!pipRetryTimer.TimedOut()) [[unlikely]] {
        return nullptr;
    }

    const AVFrame *mainFrame = mainPicture.avFrame;
    const AVFrame *pipFrame = pip->frame->avFrame;
    if (mainFrame == nullptr || mainFrame->format != AV_PIX_FMT_VAAPI || mainFrame->hw_frames_ctx == nullptr)
        [[unlikely]] {
        return nullptr;
    }
    uint32_t width = 0;
    uint32_t height = 0;
    GetOutputGeometry(width, height);
    VideoPlacement placement;
    {
        const cMutexLock lock(&videoRectMutex);
        // The canvas fills the screen, so it would cover the skin around a scaled video.
        if (videoHidden || targetVideoRect != cRect(0, 0, static_cast<int>(width), static_cast<int>(height))) {
            return nullptr;
        }
        placement = FitVideoToRect(static_cast<uint32_t>(mainFrame->width), static_cast<uint32_t>(mainFrame->height),
                                   targetVideoRect);
    }
    {
        // The window's samples have to fit the transfer function this commit goes out with.
        const cMutexLock lock(&hdrStateMutex);
        if (pip->hdrKind != stagedHdrState.kind) {
            return nullptr;
        }
    }
    // PresentBuffer() deals with a main picture from before a mode change.
    if (std::cmp_not_equal(placement.width, mainFrame->width) ||
        std::cmp_not_equal(placement.height, mainFrame->height) ||
        (GetActiveMode().flags & DRM_MODE_FLAG_3D_MASK) != 0) {
        return nullptr;
    }

    const AspectRatio pixelAspect = GetOutputPixelAspect();
    // Of the width on all sides, so that the distances look the same.
    const uint32_t marginX = width * static_cast<uint32_t>(vaapiConfig.pipMargin.load(std::memory_order_relaxed)) / 100;
    const uint32_t marginY = marginX * pixelAspect.num / std::max(pixelAspect.den, 1U);
    const auto pipWidth = static_cast<uint32_t>(pipFrame->width);
    const auto pipHeight = static_cast<uint32_t>(pipFrame->height);
    if (pipWidth + marginX > width || pipHeight + marginY > height) [[unlikely]] {
        return nullptr; // made for a bigger display mode
    }
    const bool atLeft = pip->position == PipPosition::TopLeft || pip->position == PipPosition::BottomLeft;
    const bool atTop = pip->position == PipPosition::TopLeft || pip->position == PipPosition::TopRight;
    // Even, for 4:2:0 chroma.
    const uint32_t pipX = (atLeft ? marginX : width - marginX - pipWidth) & ~1U;
    const uint32_t pipY = (atTop ? marginY : height - marginY - pipHeight) & ~1U;

    const AVPixelFormat swFormat = HwFramesContextOf(mainFrame->hw_frames_ctx)->sw_format;
    if (const auto *frames = pipCanvas ? HwFramesContextOf(pipCanvas->framesRef.get()) : nullptr;
        frames == nullptr || std::cmp_not_equal(frames->width, width) || std::cmp_not_equal(frames->height, height) ||
        frames->sw_format != swFormat) {
        pipCanvas = CreatePipCanvas(static_cast<int>(width), static_cast<int>(height), swFormat);
        if (!pipCanvas) [[unlikely]] {
            return nullptr;
        }
    }

    auto blended = std::make_unique<VaapiFrame>();
    blended->graphToken = pipCanvas;
    blended->avFrame = av_frame_alloc();
    if (blended->avFrame == nullptr) [[unlikely]] {
        return nullptr;
    }

    // Neither picture is scaled, and the same color standard in and out leaves their samples alone.
    struct Layer {
        VARectangle dst{};
        VARectangle src{};
        VASurfaceID surface{VA_INVALID_SURFACE};
    };
    const auto rect = [](uint32_t x, uint32_t y, uint32_t w, uint32_t h) -> VARectangle {
        return {.x = static_cast<int16_t>(x),
                .y = static_cast<int16_t>(y),
                .width = static_cast<uint16_t>(w),
                .height = static_cast<uint16_t>(h)};
    };
    // FFmpeg VAAPI ABI: data[3] carries the VASurfaceID as pointer bits, not an address.
    const auto surfaceOf = [](const AVFrame *frame) -> VASurfaceID {
        return static_cast<VASurfaceID>(std::bit_cast<uintptr_t>(frame->data[3]));
    };
    // Bars need a layer of their own: Mesa ignores output_background_color, and its new surfaces are green.
    const bool hasBars = placement.width < width || placement.height < height;
    const std::array<Layer, 3> layers{{
        {.dst = rect(0, 0, width, height),
         .src = rect(0, 0, static_cast<uint32_t>(pipCanvas->black->width),
                     static_cast<uint32_t>(pipCanvas->black->height)),
         .surface = surfaceOf(pipCanvas->black.get())},
        {.dst = rect(placement.dstX, placement.dstY, placement.width, placement.height),
         .src = rect(0, 0, placement.width, placement.height),
         .surface = surfaceOf(mainFrame)},
        {.dst = rect(pipX, pipY, pipWidth, pipHeight),
         .src = rect(0, 0, pipWidth, pipHeight),
         .surface = surfaceOf(pipFrame)},
    }};
    // HDR not as VAProcColorStandardBT2020: older iHD (Gen9) then draws all layers but the first black. It goes by the
    // primaries alone, Mesa by the matrix, which must be the true one, as Mesa clips on its way through RGB.
    const VAProcColorStandardType standard =
        pip->hdrKind == StreamHdrKind::Sdr ? VAProcColorStandardBT709 : VAProcColorStandardExplicit;
    VAProcColorProperties colors{}; // all but the range only count for Explicit
    colors.color_range = VA_SOURCE_RANGE_REDUCED;
    colors.colour_primaries = AVCOL_PRI_BT709;
    colors.transfer_characteristics = AVCOL_TRC_BT709;
    colors.matrix_coefficients = AVCOL_SPC_BT2020_NCL;
    // The GPU blends it in the pass that draws the window anyway. Must outlive vaEndPicture().
    const int opacity = vaapiConfig.pipOpacity.load(std::memory_order_relaxed);
    VABlendState blendState{};
    blendState.flags = VA_BLEND_GLOBAL_ALPHA;
    blendState.global_alpha = static_cast<float>(opacity) / 100.0F;
    const bool translucent = opacity < CONFIG_PIP_OPACITY_MAX && pipCanvas->alphaSupported;

    const cMutexLock vaLock(&vaDriverMutex);
    if (const int ret = av_hwframe_get_buffer(pipCanvas->framesRef.get(), blended->avFrame, 0); ret < 0) [[unlikely]] {
        SuspendPip("av_hwframe_get_buffer", AvErr(ret).data());
        return nullptr;
    }
    VADisplay va = pipCanvas->vaDisplay;
    std::array<VABufferID, layers.size()> buffers{VA_INVALID_ID, VA_INVALID_ID, VA_INVALID_ID};
    VAStatus status = vaBeginPicture(va, pipCanvas->vaContext, surfaceOf(blended->avFrame));
    if (status == VA_STATUS_SUCCESS) {
        // One call per layer, as va_vpp.h wants it.
        for (size_t i = hasBars ? 0 : 1; i < layers.size() && status == VA_STATUS_SUCCESS; ++i) {
            VAProcPipelineParameterBuffer params{};
            params.surface = layers.at(i).surface;
            params.surface_region = &layers.at(i).src;
            params.output_region = &layers.at(i).dst;
            params.surface_color_standard = standard;
            params.output_color_standard = standard;
            params.input_color_properties = colors;
            params.output_color_properties = colors;
            if (translucent && i == layers.size() - 1) { // the window
                params.blend_state = &blendState;
            }
            status = vaCreateBuffer(va, pipCanvas->vaContext, VAProcPipelineParameterBufferType, sizeof(params), 1,
                                    &params, &buffers.at(i));
            if (status == VA_STATUS_SUCCESS) {
                status = vaRenderPicture(va, pipCanvas->vaContext, &buffers.at(i), 1);
            }
        }
        const VAStatus endStatus = vaEndPicture(va, pipCanvas->vaContext);
        status = status == VA_STATUS_SUCCESS ? endStatus : status;
    }
    for (const VABufferID buffer : buffers) {
        if (buffer != VA_INVALID_ID) {
            (void)vaDestroyBuffer(va, buffer);
        }
    }
    if (status != VA_STATUS_SUCCESS) [[unlikely]] {
        SuspendPip("VPP blend", vaErrorStr(status));
        return nullptr;
    }
    return blended;
}

auto cVaapiDisplay::ClearPip() -> void {
    const cMutexLock lock(&bufferMutex);
    pipPictures.clear();
    pipDirty = pipDirty || pipShown != nullptr;
    pipShown.reset();
}

namespace {

/// Uploads a small black picture, which the VPP stretches. Caller holds vaDriverMutex.
[[nodiscard]] auto CreateBlackSurface(AVBufferRef *hwDeviceRef, AVPixelFormat swFormat,
                                      std::unique_ptr<AVFrame, FreeAVFrame> &surface) -> int {
    constexpr int kSize = 64;
    const std::unique_ptr<AVBufferRef, FreeAVBufferRef> framesRef{av_hwframe_ctx_alloc(hwDeviceRef)};
    const std::unique_ptr<AVFrame, FreeAVFrame> samples{av_frame_alloc()};
    surface.reset(av_frame_alloc());
    if (!framesRef || !samples || !surface) [[unlikely]] {
        return AVERROR(ENOMEM);
    }
    samples->format = swFormat;
    samples->width = kSize;
    samples->height = kSize;
    if (const int ret = av_frame_get_buffer(samples.get(), 0); ret < 0) [[unlikely]] {
        return ret;
    }
    std::array<ptrdiff_t, 4> linesizes{};
    std::ranges::copy(samples->linesize, samples->linesize + linesizes.size(), linesizes.begin());
    if (const int ret = av_image_fill_black(samples->data, linesizes.data(), swFormat, AVCOL_RANGE_MPEG, kSize, kSize);
        ret < 0) [[unlikely]] {
        return ret;
    }
    auto *frames = HwFramesContextOf(framesRef.get());
    frames->format = AV_PIX_FMT_VAAPI;
    frames->sw_format = swFormat;
    frames->width = kSize;
    frames->height = kSize;
    frames->initial_pool_size = 1;
    if (const int ret = av_hwframe_ctx_init(framesRef.get()); ret < 0) [[unlikely]] {
        return ret;
    }
    if (const int ret = av_hwframe_get_buffer(framesRef.get(), surface.get(), 0); ret < 0) [[unlikely]] {
        return ret;
    }
    return av_hwframe_transfer_data(surface.get(), samples.get(), 0);
}

} // namespace

[[nodiscard]] auto cVaapiDisplay::CreatePipCanvas(int width, int height, AVPixelFormat swFormat)
    -> std::shared_ptr<PipCanvas> {
    auto canvas = std::make_shared<PipCanvas>(vaDriverMutex);
    canvas->framesRef.reset(av_hwframe_ctx_alloc(hwDeviceRef));
    const std::unique_ptr<AVFrame, FreeAVFrame> surface{av_frame_alloc()};
    if (!canvas->framesRef || !surface) [[unlikely]] {
        SuspendPip("VPP setup", "out of memory");
        return nullptr;
    }
    auto *frames = HwFramesContextOf(canvas->framesRef.get());
    frames->format = AV_PIX_FMT_VAAPI;
    frames->sw_format = swFormat;
    frames->width = width;
    frames->height = height;
    frames->initial_pool_size = DISPLAY_PIP_CANVAS_SURFACES;
    canvas->vaDisplay = static_cast<AVVAAPIDeviceContext *>(frames->device_ctx->hwctx)->display;

    // Frames pool, config, context on one of its surfaces: a VPP context made otherwise on the shared VADisplay breaks
    // later contexts on iHD (see ProbeGpuCaps()).
    const cMutexLock vaLock(&vaDriverMutex);
    if (const int ret = av_hwframe_ctx_init(canvas->framesRef.get()); ret < 0) [[unlikely]] {
        SuspendPip("surface pool", AvErr(ret).data());
        return nullptr;
    }
    if (const int ret = av_hwframe_get_buffer(canvas->framesRef.get(), surface.get(), 0); ret < 0) [[unlikely]] {
        SuspendPip("surface", AvErr(ret).data());
        return nullptr;
    }
    if (const VAStatus status =
            vaCreateConfig(canvas->vaDisplay, VAProfileNone, VAEntrypointVideoProc, nullptr, 0, &canvas->vaConfig);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        canvas->vaConfig = VA_INVALID_ID;
        SuspendPip("VPP config", vaErrorStr(status));
        return nullptr;
    }
    auto target = static_cast<VASurfaceID>(std::bit_cast<uintptr_t>(surface->data[3]));
    if (const VAStatus status = vaCreateContext(canvas->vaDisplay, canvas->vaConfig, width, height, VA_PROGRESSIVE,
                                                &target, 1, &canvas->vaContext);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        canvas->vaContext = VA_INVALID_ID;
        SuspendPip("VPP context", vaErrorStr(status));
        return nullptr;
    }
    // Without it, as in Mesa before 26.2, the window stays opaque.
    VAProcPipelineCaps caps{};
    if (const VAStatus status = vaQueryVideoProcPipelineCaps(canvas->vaDisplay, canvas->vaContext, nullptr, 0, &caps);
        status == VA_STATUS_SUCCESS) {
        canvas->alphaSupported = (caps.blend_flags & VA_BLEND_GLOBAL_ALPHA) != 0;
    } else {
        dsyslog("vaapivideo/display: vaQueryVideoProcPipelineCaps failed: %s", vaErrorStr(status));
    }
    if (const int ret = CreateBlackSurface(hwDeviceRef, swFormat, canvas->black); ret < 0) [[unlikely]] {
        SuspendPip("black surface", AvErr(ret).data());
        return nullptr;
    }
    dsyslog("vaapivideo/display: PIP canvas ready -- %s %dx%d alpha=%s", av_get_pix_fmt_name(swFormat), width, height,
            YesNo(canvas->alphaSupported));
    return canvas;
}

[[nodiscard]] auto cVaapiDisplay::MapWithPip(std::unique_ptr<VaapiFrame> mainPicture,
                                             std::unique_ptr<VaapiFrame> blended) const -> DrmFramebuffer {
    if (!blended) [[likely]] {
        return MapVaapiFrame(std::move(mainPicture));
    }
    DrmFramebuffer fb = MapVaapiFrame(std::move(blended));
    fb.mainPicture = std::move(mainPicture);
    return fb;
}

[[nodiscard]] auto cVaapiDisplay::PresentPipChange() -> bool {
    {
        // Before importMutex, which a stream switch can hold for long.
        const cMutexLock lock(&bufferMutex);
        if (!pipDirty) [[likely]] {
            return false;
        }
    }
    // Keeps the codec alive, whose surface the main picture may be.
    const cMutexLock importLock(&importMutex);
    std::unique_ptr<VaapiFrame> mainPicture;
    bool windowUp = false;
    if (!clearing.load(std::memory_order_acquire)) {
        const cMutexLock lock(&bufferMutex);
        mainPicture = RefMainPictureLocked();
        windowUp = pendingBuffer.mainPicture != nullptr;
    }
    if (!mainPicture) {
        return false;
    }
    auto blended = BlendPip(*mainPicture);
    if (!blended && !windowUp) {
        return false; // the main picture alone is up already, and a second import would share its GEM handle
    }
    DrmFramebuffer fb = MapWithPip(std::move(mainPicture), std::move(blended));
    const cMutexLock lock(&bufferMutex);
    if (windowUp ? PresentWithPipLocked(fb) : PresentBuffer(fb)) {
        AdoptBufferLocked(std::move(fb));
        return true;
    }
    // The picture alone is mapped already here, and tells whether the window is at fault.
    if (!windowUp && PresentBuffer(pendingBuffer)) {
        SuspendPip("scan-out", "only the main picture is accepted");
        return true;
    }
    pipDirty = true; // try again
    return false;
}

[[nodiscard]] auto cVaapiDisplay::PresentWithPipLocked(DrmFramebuffer &fb) -> bool {
    // Mapping is slow, so a stream switch may have begun.
    if (!clearing.load(std::memory_order_acquire)) {
        if (PresentBuffer(fb)) [[likely]] {
            return true;
        }
        if (fb.mainPicture) {
            fb = MapVaapiFrame(std::move(fb.mainPicture));
            if (PresentBuffer(fb)) {
                SuspendPip("scan-out", "only the main picture is accepted");
                return true;
            }
        }
    }
    pipDirty = true; // BlendPip() took the change over, but it is not on screen
    return false;
}

[[nodiscard]] auto cVaapiDisplay::RefMainPictureLocked() const -> std::unique_ptr<VaapiFrame> {
    const VaapiFrame *unblended = pendingBuffer.mainPicture.get();
    const AVFrame *source = unblended != nullptr ? unblended->avFrame : pendingBuffer.frame;
    if (source == nullptr) {
        return nullptr;
    }
    auto picture = std::make_unique<VaapiFrame>();
    picture->avFrame = av_frame_clone(source);
    if (picture->avFrame == nullptr) [[unlikely]] {
        return nullptr;
    }
    picture->graphToken = unblended != nullptr ? unblended->graphToken : pendingBuffer.graphToken;
    return picture;
}

auto cVaapiDisplay::SubmitPip(std::unique_ptr<PipPicture> picture) -> void {
    const cMutexLock lock(&bufferMutex);
    if (!picture || !picture->frame || !initialized.load(std::memory_order_relaxed)) [[unlikely]] {
        return;
    }
    if (pipPictures.size() >= DISPLAY_PIP_QUEUE_CAPACITY) [[unlikely]] {
        pipPictures.pop_front();
    }
    pipPictures.push_back(std::move(picture));
}

auto cVaapiDisplay::SuspendPip(const char *what, const char *why) -> void {
    pipRetryTimer.Set(DISPLAY_PIP_RETRY_MS);
    if (!pipFailureLogged) {
        esyslog("vaapivideo/display: %s failed: %s -- picture in picture hidden", what, why);
        pipFailureLogged = true;
    }
}

auto cVaapiDisplay::WaitForDecode(const AVFrame *frame) const -> void {
    if (frame->format != AV_PIX_FMT_VAAPI || frame->hw_frames_ctx == nullptr) {
        return; // decoded in software
    }
    {
        const cMutexLock lock(&bufferMutex);
        if (!pipShown) [[likely]] {
            return;
        }
    }
    VADisplay va =
        static_cast<AVVAAPIDeviceContext *>(HwFramesContextOf(frame->hw_frames_ctx)->device_ctx->hwctx)->display;
    const auto surface = static_cast<VASurfaceID>(std::bit_cast<uintptr_t>(frame->data[3])); // as in BlendPip()
    if (const VAStatus status = vaSyncSurface(va, surface); status != VA_STATUS_SUCCESS) [[unlikely]] {
        tsyslog("vaapivideo/display: vaSyncSurface failed: %s", vaErrorStr(status)); // the filter waits by itself then
    }
}

// ============================================================================
// === OSD ===
// ============================================================================

auto cVaapiDisplay::ClearOsdIfActive(uint32_t fbId) -> void {
    if (fbId == 0) {
        return;
    }

    const cMutexLock lock(&osdMutex);
    if (currentOsd.fbId == fbId) {
        dsyslog("vaapivideo/display: hiding OSD -- fb=%u", fbId);
        currentOsd = {};
        osdDirty = true;
        ++osdGen;
    }
}

[[nodiscard]] auto cVaapiDisplay::GetActiveOsdFbId() const noexcept -> uint32_t {
    const cMutexLock lock(&osdMutex);
    return lastCommittedOsdFbId;
}

auto cVaapiDisplay::SetOsd(const OsdOverlay &osd) -> void {
    const cMutexLock lock(&osdMutex);

    const bool wasHidden = (currentOsd.fbId == 0);
    const bool nowHidden = (osd.fbId == 0);
    const bool showing = wasHidden && !nowHidden;
    const bool hiding = !wasHidden && nowHidden;

    if (showing) {
        dsyslog("vaapivideo/display: showing OSD -- fb=%u pos=%d,%d size=%ux%u", osd.fbId, osd.x, osd.y, osd.width,
                osd.height);
    } else if (hiding) {
        dsyslog("vaapivideo/display: hiding OSD -- fb=%u", currentOsd.fbId);
    }

    // Dirty even when nothing changed: VDR may repaint the buffer in place, and only a commit that touches the plane
    // invalidates the FBC/PSR compression.
    currentOsd = osd;
    osdDirty = true;
    ++osdGen;
}

auto cVaapiDisplay::WaitForOsdHidden(uint32_t fbId) -> void {
    // An fbId that never reached the kernel returns at once.
    if (fbId == 0 || !initialized.load(std::memory_order_relaxed)) {
        return;
    }
    constexpr int kTimeoutMs = 500;
    const cTimeMs timeout(kTimeoutMs);
    while (!timeout.TimedOut()) {
        {
            const cMutexLock lock(&osdMutex);
            if (lastCommittedOsdFbId != fbId) {
                return;
            }
        }
        cCondWait::SleepMs(5);
    }
    esyslog("vaapivideo/display: OSD fb=%u still shown after %dms -- timed out", fbId, kTimeoutMs);
}

// ============================================================================
// === HDR AND 10-BIT OUTPUT ===
// ============================================================================

namespace {

// HDMI EOTF codes per CTA-861.3 / HDMI 2.0a.
constexpr uint8_t HDMI_EOTF_SMPTE_ST_2084 = 2; ///< HDR10 (PQ)
constexpr uint8_t HDMI_EOTF_ARIB_STD_B67 = 3;  ///< HLG

/// Round @p d to uint16_t, clamped to [0, 0xFFFF]; NaN and non-positive values give 0.
[[nodiscard]] auto RoundU16(double d) noexcept -> uint16_t {
    if (!(d > 0.0)) { // also for NaN
        return 0;
    }
    if (d >= 65535.0) {
        return 0xFFFF;
    }
    return static_cast<uint16_t>(std::lround(d));
}

/// Encode a chromaticity coordinate in [0, 1] in the EDID/HDMI unit of 0.00002, clamped to [0, 0xFFFF].
[[nodiscard]] auto EncodePrimary(AVRational r) noexcept -> uint16_t {
    if (r.den == 0) {
        return 0;
    }
    return RoundU16(av_q2d(r) * 50000.0);
}

/// Build a Static Metadata Type 1 infoframe from a stream's HDR side data. Missing parts stay zero, which the sink
/// reads as "unknown" (HDMI 2.1 section 7.6.1).
[[nodiscard]] auto BuildHdrInfoframe(const HdrStreamInfo &info) noexcept -> hdr_output_metadata {
    hdr_output_metadata metadata{};
    metadata.metadata_type = 0; // HDMI_STATIC_METADATA_TYPE1
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) -- DRM ABI union
    auto &infoframe = metadata.hdmi_metadata_type1;
    infoframe.metadata_type = 0;
    infoframe.eotf = (info.kind == StreamHdrKind::Hlg) ? HDMI_EOTF_ARIB_STD_B67 : HDMI_EOTF_SMPTE_ST_2084;
    if (info.hasMastering) {
        if (info.mastering.has_primaries) {
            // Both use (r, g, b) order: FFmpeg's HEVC decoder already reorders the SEI's (g, b, r).
            for (int i = 0; i < 3; ++i) {
                infoframe.display_primaries[i].x = EncodePrimary(info.mastering.display_primaries[i][0]);
                infoframe.display_primaries[i].y = EncodePrimary(info.mastering.display_primaries[i][1]);
            }
            infoframe.white_point.x = EncodePrimary(info.mastering.white_point[0]);
            infoframe.white_point.y = EncodePrimary(info.mastering.white_point[1]);
        }
        if (info.mastering.has_luminance) {
            // Units per drm_mode.h: max in cd/m^2, min in 0.0001 cd/m^2.
            infoframe.max_display_mastering_luminance = RoundU16(av_q2d(info.mastering.max_luminance));
            infoframe.min_display_mastering_luminance = RoundU16(av_q2d(info.mastering.min_luminance) * 10000.0);
        }
    }
    if (info.hasContentLight) {
        // The infoframe holds u16 values.
        constexpr unsigned int kLightMax = 0xFFFFU;
        infoframe.max_cll = static_cast<uint16_t>(std::min(info.contentLight.MaxCLL, kLightMax));
        infoframe.max_fall = static_cast<uint16_t>(std::min(info.contentLight.MaxFALL, kLightMax));
    }
    return metadata;
}

/// True if num and den match; unreduced, as only a change of the metadata matters.
[[nodiscard]] auto IsSameRational(AVRational x, AVRational y) noexcept -> bool {
    return x.num == y.num && x.den == y.den;
}

/// True if both chromaticity xy pairs match.
[[nodiscard]] auto IsSameChromaticity(std::span<const AVRational, 2> a, std::span<const AVRational, 2> b) noexcept
    -> bool {
    return IsSameRational(a[0], b[0]) && IsSameRational(a[1], b[1]);
}

/// True if both describe the same mastering display. Field-wise, as memcmp() would read padding that assignment does
/// not copy.
[[nodiscard]] auto IsSameMastering(const AVMasteringDisplayMetadata &a, const AVMasteringDisplayMetadata &b) noexcept
    -> bool {
    if (a.has_primaries != b.has_primaries || a.has_luminance != b.has_luminance) {
        return false;
    }
    if (a.has_primaries) {
        for (int i = 0; i < 3; ++i) {
            if (!IsSameChromaticity(a.display_primaries[i], b.display_primaries[i])) {
                return false;
            }
        }
        if (!IsSameChromaticity(a.white_point, b.white_point)) {
            return false;
        }
    }
    if (a.has_luminance &&
        (!IsSameRational(a.max_luminance, b.max_luminance) || !IsSameRational(a.min_luminance, b.min_luminance))) {
        return false;
    }
    return true;
}

/// True if @p a and @p b program the same HDR infoframe.
[[nodiscard]] auto IsSameHdrOutputState(const HdrStreamInfo &a, const HdrStreamInfo &b) noexcept -> bool {
    if (a.kind != b.kind || a.hasMastering != b.hasMastering || a.hasContentLight != b.hasContentLight) {
        return false;
    }
    if (a.hasMastering && !IsSameMastering(a.mastering, b.mastering)) {
        return false;
    }
    if (a.hasContentLight &&
        (a.contentLight.MaxCLL != b.contentLight.MaxCLL || a.contentLight.MaxFALL != b.contentLight.MaxFALL)) {
        return false;
    }
    return true;
}

} // namespace

[[nodiscard]] auto cVaapiDisplay::AppendHdrOutputState(cAtomicRequest &request, bool &failed) -> bool {
    failed = false;
    // A snapshot, so the blob ioctl below runs outside the lock and cannot stall the decoder's SetHdrOutputState().
    HdrStreamInfo staged;
    HdrStreamInfo applied;
    bool wantsActive = false;
    LinkFormat link;
    bool shallowHdrLink = false; // "max bpc" is only a ceiling: the driver falls back to 8 bits
    bool sameLink = false;
    {
        const cMutexLock lock(&hdrStateMutex);
        staged = stagedHdrState;
        applied = appliedHdrState;
        wantsActive = staged.kind != StreamHdrKind::Sdr;
        link = SelectLinkFormat(activeDeepLink, wantsActive, deepLinkRequested);
        shallowHdrLink = wantsActive && activeDeepLink == DeepLink::None;
        sameLink = link == appliedLink;
    }
    // A changed 10-bit setting moves only the link format. An SDR first frame is unchanged too, as ApplyDisplayMode()
    // programmed the baseline.
    if (sameLink && IsSameHdrOutputState(staged, applied)) {
        return false;
    }
    uint32_t newBlobId = 0;

    if (wantsActive && hdrProps.hdrOutputMetadata != 0) {
        const hdr_output_metadata meta = BuildHdrInfoframe(staged);
        if (drmModeCreatePropertyBlob(drmFd, &meta, sizeof(meta), &newBlobId) != 0) [[unlikely]] {
            // BT.2020 at 10 bpc without an EOTF blob shows a crushed green picture on most sinks: abort the commit and
            // retry with the next frame.
            esyslog("vaapivideo/display: drmModeCreatePropertyBlob(HDR_OUTPUT_METADATA) failed: %s",
                    std::strerror(errno));
            failed = true;
            return false;
        }
    }

    bool appended = false;
    if (hdrProps.hdrOutputMetadata != 0) {
        request.AddProp(connectorId, hdrProps.hdrOutputMetadata, newBlobId);
        appended = true;
    }
    if (hdrProps.hasColorspace) {
        request.AddProp(connectorId, hdrProps.colorspace,
                        wantsActive ? hdrProps.colorspaceBt2020Ycc : hdrProps.colorspaceDefault);
        appended = true;
    }
    if (hdrProps.maxBpc != 0) {
        AppendLinkFormat(request, link);
        appended = true;
    }

    // Promoted optimistically; PresentBuffer() rolls back when the commit fails. The blob IDs belong to the display
    // thread.
    staleHdrBlobId = appliedHdrBlobId;
    appliedHdrBlobId = newBlobId;
    {
        const cMutexLock lock(&hdrStateMutex);
        appliedHdrState = staged;
        appliedLink = link;
    }
    if (appended) {
        dsyslog("vaapivideo/display: committing HDR state -- kind=%s blob=%u max_bpc=%llu format=%s%s",
                StreamHdrKindName(staged.kind), newBlobId, static_cast<unsigned long long>(link.bpc),
                link.yuv420 ? "4:2:0" : "auto", shallowHdrLink ? ", the link carries 8 bits in this mode" : "");
    }
    return appended;
}

[[nodiscard]] auto cVaapiDisplay::CanDriveHdrPlane() const noexcept -> bool { return displayCaps.CanDriveHdrPlane(); }

[[nodiscard]] auto cVaapiDisplay::GetActiveHdrKind() const noexcept -> StreamHdrKind {
    const cMutexLock lock(&hdrStateMutex);
    return appliedHdrState.kind;
}

[[nodiscard]] auto cVaapiDisplay::HasDeepColor() const -> bool {
    const cMutexLock lock(&hdrStateMutex);
    return displayCaps.CanDriveDeepPlane() && (activeDeepLink != DeepLink::None || displayCaps.linkDithers);
}

[[nodiscard]] auto cVaapiDisplay::HasHdrPassthrough(StreamHdrKind kind) const noexcept -> bool {
    // DisplayCaps::HasHdrKind() reports Sdr as supported whenever the plane is drivable.
    if (kind == StreamHdrKind::Sdr) {
        return false;
    }
    return displayCaps.HasHdrKind(kind);
}

auto cVaapiDisplay::ProbeHdrCaps() -> void {
    // Cleared first: a re-probe must not inherit bits from the previous sink.
    hdrProps = HdrConnectorProps{};
    displayCaps = DisplayCaps{};

    auto connectorProps = std::unique_ptr<drmModeObjectProperties, decltype(&drmModeFreeObjectProperties)>(
        drmModeObjectGetProperties(drmFd, connectorId, DRM_MODE_OBJECT_CONNECTOR), drmModeFreeObjectProperties);

    std::vector<uint8_t> edidBlob;
    bool hasBt2020Ycc = false;
    bool hasDefault = false;
    if (connectorProps) {
        for (uint32_t i = 0; i < connectorProps->count_props; ++i) {
            auto prop = std::unique_ptr<drmModePropertyRes, decltype(&drmModeFreeProperty)>(
                drmModeGetProperty(drmFd, connectorProps->props[i]), drmModeFreeProperty);
            if (!prop) {
                continue;
            }
            const char *name = prop->name;
            if (std::strcmp(name, "HDR_OUTPUT_METADATA") == 0) {
                hdrProps.hdrOutputMetadata = prop->prop_id;
            } else if (std::strcmp(name, "Colorspace") == 0) {
                hdrProps.colorspace = prop->prop_id;
                for (int e = 0; e < prop->count_enums; ++e) {
                    if (std::strcmp(prop->enums[e].name, "BT2020_YCC") == 0) {
                        hdrProps.colorspaceBt2020Ycc = prop->enums[e].value;
                        hasBt2020Ycc = true;
                    } else if (std::strcmp(prop->enums[e].name, "Default") == 0) {
                        hdrProps.colorspaceDefault = prop->enums[e].value;
                        hasDefault = true;
                    }
                }
                // With equal values SDR and HDR commits would be indistinguishable.
                hdrProps.hasColorspace =
                    hasBt2020Ycc && hasDefault && hdrProps.colorspaceBt2020Ycc != hdrProps.colorspaceDefault;
            } else if (std::strcmp(name, "color format") == 0) {
                std::optional<uint64_t> automatic;
                std::optional<uint64_t> yuv420;
                for (const auto &e : std::span{prop->enums, static_cast<size_t>(std::max(prop->count_enums, 0))}) {
                    if (std::strcmp(e.name, "AUTO") == 0) {
                        automatic = e.value;
                    } else if (std::strcmp(e.name, "YUV 4:2:0") == 0) {
                        yuv420 = e.value;
                    }
                }
                if (automatic && yuv420) {
                    hdrProps.colorFormat = prop->prop_id;
                    hdrProps.colorFormatAuto = *automatic;
                    hdrProps.colorFormatYuv420 = *yuv420;
                }
            } else if (std::strcmp(name, "max bpc") == 0 && prop->count_values >= 2) {
                // Both bounds are required, or clamp(10, 0, 0) would yield a rejected 0 bpc.
                hdrProps.maxBpc = prop->prop_id;
                hdrProps.maxBpcMin = prop->values[0];
                hdrProps.maxBpcMax = prop->values[1];
            } else if (std::strcmp(name, "EDID") == 0) {
                const auto blobId = static_cast<uint32_t>(connectorProps->prop_values[i]);
                if (blobId != 0) {
                    auto blob = std::unique_ptr<drmModePropertyBlobRes, decltype(&drmModeFreePropertyBlob)>(
                        drmModeGetPropertyBlob(drmFd, blobId), drmModeFreePropertyBlob);
                    if (blob && blob->data && blob->length > 0) {
                        const auto *src = static_cast<const uint8_t *>(blob->data);
                        edidBlob.assign(src, src + blob->length);
                    }
                }
            }
        }
    }

    if (!edidBlob.empty()) {
        ParseEdidSinkCaps(std::span<const uint8_t>{edidBlob.data(), edidBlob.size()}, displayCaps);
    }
    // From BindDrmPlane(NV12).
    displayCaps.planeSupportsP010 = (videoPlaneId != 0) && videoProps.supportsP010;
    displayCaps.planeEncodingBt709 = videoProps.hasEncodingBt709;
    displayCaps.planeEncodingBt2020 = videoProps.hasEncodingBt2020;
    displayCaps.hasHdrOutputMetadata = (hdrProps.hdrOutputMetadata != 0);
    displayCaps.hasColorspaceEnum = hdrProps.hasColorspace;
    displayCaps.colorspaceBt2020Ycc = hdrProps.hasColorspace; // validated above
    displayCaps.hasMaxBpc = (hdrProps.maxBpc != 0);
    displayCaps.hasYuv420Format = (hdrProps.colorFormat != 0);
    displayCaps.maxBpcSupported = static_cast<uint8_t>(std::clamp<uint64_t>(hdrProps.maxBpcMax, 8U, 16U));
    // No property tells: amdgpu's output stage dithers to the link depth, i915 does so only at 6 bpc.
    displayCaps.linkDithers = isAmdgpu;

    const std::string maxBpc =
        displayCaps.hasMaxBpc ? std::format("{}..{}", hdrProps.maxBpcMin, hdrProps.maxBpcMax) : std::string{"no"};
    isyslog("vaapivideo/display: HDR caps -- connector: metadata=%s colorspace=%s max_bpc=%s yuv420=%s "
            "dither=%s; sink: pq=%s hlg=%s bt2020rgb=%s bt2020ycc=%s deepcolor30=%s deepcolor30_420=%s tmds=%uMHz; "
            "plane: p010=%s bt2020enc=%s",
            YesNo(displayCaps.hasHdrOutputMetadata), YesNo(displayCaps.hasColorspaceEnum), maxBpc.c_str(),
            YesNo(displayCaps.hasYuv420Format), YesNo(displayCaps.linkDithers), YesNo(displayCaps.sinkHdr10Pq),
            YesNo(displayCaps.sinkHlg), YesNo(displayCaps.sinkBt2020Rgb), YesNo(displayCaps.sinkBt2020Ycc),
            YesNo(displayCaps.sinkDeepColor30), YesNo(displayCaps.sinkDeepColor30Yuv420),
            displayCaps.sinkMaxTmdsKhz / 1000U, YesNo(displayCaps.planeSupportsP010),
            YesNo(displayCaps.planeEncodingBt2020));
}

auto cVaapiDisplay::SetDeepColorLink(bool enable) -> void {
    const cMutexLock lock(&hdrStateMutex);
    deepLinkRequested = enable;
}

auto cVaapiDisplay::SetHdrOutputState(const HdrStreamInfo &info) -> void {
    const cMutexLock lock(&hdrStateMutex);
    stagedHdrState = info;
}

// ============================================================================
// === STREAM-START TRACE ===
// ============================================================================

auto cVaapiDisplay::ArmStartTrace(uint64_t epochMs) noexcept -> void { startTrace.Arm(epochMs, TRACE_FIRST_COMMIT); }

auto cVaapiDisplay::DisarmStartTrace() noexcept -> void { startTrace.Disarm(); }

// ============================================================================
// === cThread OVERRIDES ===
// ============================================================================

auto cVaapiDisplay::Action() -> void {
    // Underrun tracker: elapsed time of consecutive empty VSyncs during playback. A count times the refresh period lies
    // when the loop is preempted or flip events arrive late.
    /// First repeat of the current gap; 0 = none yet. Reset by every commit and deliberate hold: measured from
    /// lastFrameCommitMs, a hold would be logged as an underrun.
    uint64_t gapStartMs = 0;
    uint64_t peakGapMs = 0;       ///< Length of the current gap
    unsigned emptyVsyncCount = 0; ///< Empty VSyncs since the thread started
    // cTimeMs(0) starts timed out: the first underrun log fires undelayed, and the first fresh commit arms the warmup
    // grace.
    cTimeMs underrunLogTimer(0);
    cTimeMs warmupGraceTimer(0);
    cTimeMs roundTimer;

    while (!stopping.load(std::memory_order_relaxed) && initialized.load(std::memory_order_relaxed)) {
        // The gap tracker misses a freeze: it counts rounds that repeat a frame, and here none ran.
        if (const uint64_t roundMs = roundTimer.Elapsed(); roundMs >= DISPLAY_FREEZE_LOG_MIN_MS) [[unlikely]] {
            esyslog("vaapivideo/display: picture frozen for %llums -- GPU driver blocked or VDR stopped, see the "
                    "kernel log for a hang",
                    static_cast<unsigned long long>(roundMs));
        }
        roundTimer.Set();

        // Per iteration, as a mode change moves the refresh rate.
        const auto refreshHz = GetOutputRefreshHz();
        const auto vsyncMs = refreshHz > 0 ? 1000U / refreshHz : 20U;
        const uint64_t thresholdMs = uint64_t{DISPLAY_UNDERRUN_MIN_VSYNCS} * vsyncMs;

        // Brings flipPending up to date for the gate below.
        while (DrainDrmEvents(0)) {
        }

        // VSync gate: no new flip until the previous one's event has arrived (the 5 ms poll avoids busy-spinning). On
        // the first plane attach over HDMI the kernel can swallow that event (link renegotiation, sink probe failure).
        if (flipPending.load(std::memory_order_relaxed)) {
            (void)DrainDrmEvents(5);
            const uint64_t sinceMs = flipPendingSinceMs.load(std::memory_order_acquire);
            if (sinceMs != 0 && cTimeMs::Now() - sinceMs > DISPLAY_FLIP_STUCK_MS &&
                flipPending.load(std::memory_order_relaxed)) {
                esyslog("vaapivideo/display: page-flip event missing after %llums -- forcing recovery",
                        static_cast<unsigned long long>(cTimeMs::Now() - sinceMs));
                flipPendingSinceMs.store(0, std::memory_order_release);
                flipPending.store(false, std::memory_order_release);
                // The kernel accepted the commit, so the flip happens; only its event was lost. Otherwise a grab of a
                // still would return the frame before it.
                pendingBufferShown.store(true, std::memory_order_release);
            }
            continue;
        }
        // Past the gate, whatever was popped is on screen.
        frameInFlight.store(false, std::memory_order_release);

        // Serviced here only: this thread owns every DRM commit and event, so the modeset needs no extra lock and
        // cannot stall the VDR main loop. Behind the flip gate, so the previous flip has completed before the CRTC is
        // reprogrammed.
        if (modeRequestPending.load(std::memory_order_acquire)) [[unlikely]] {
            PerformModeChange();
            gapStartMs = 0;
            peakGapMs = 0;
            warmupGraceTimer.Set(DISPLAY_WARMUP_GRACE_MS);
            continue;
        }
        if (modeCheckTimer.TimedOut()) [[unlikely]] {
            modeCheckTimer.Set(DISPLAY_MODE_CHECK_INTERVAL_MS);
            if (RestoreDisplayMode()) {
                gapStartMs = 0;
                peakGapMs = 0;
                warmupGraceTimer.Set(DISPLAY_WARMUP_GRACE_MS);
                continue;
            }
        }

        // Leaves importMutex to BeginStreamSwitch(); the reset keeps the switch out of the underrun log.
        if (clearing.load(std::memory_order_relaxed)) {
            gapStartMs = 0;
            peakGapMs = 0;
            cCondWait::SleepMs(5);
            continue;
        }

        // These holds repeat frames on purpose.
        const bool inTrick = trickActive.load(std::memory_order_relaxed);
        const bool inSyncSleep = syncSleeping.load(std::memory_order_relaxed);
        const bool inPause = devicePaused.load(std::memory_order_relaxed);
        if (inTrick || inSyncSleep || inPause) {
            gapStartMs = 0;
            peakGapMs = 0;
        }

        // importMutex spans import and commit: released in between, BeginStreamSwitch() could free the codec while its
        // surface is still in use.
        bool frameCommitted = false;
        {
            const cMutexLock importLock(&importMutex);

            // Checked again under the lock.
            if (!clearing.load(std::memory_order_acquire) && !stopping.load(std::memory_order_acquire) &&
                initialized.load(std::memory_order_acquire)) {
                std::unique_ptr<VaapiFrame> frameToShow;
                {
                    const cMutexLock lock(&bufferMutex);
                    // Under bufferMutex with the pick: a frame queued after it waits for the vblank after next.
                    if (const int64_t phaseUs = scanoutPhaseUs.load(std::memory_order_relaxed); phaseUs > 0) {
                        scanoutPhaseUs.store(-phaseUs, std::memory_order_relaxed);
                    }
                    AdvancePipLocked();
                    if (!pendingFrames.empty()) {
                        frameToShow = std::move(pendingFrames.front());
                        pendingFrames.pop_front();
                        // Before the depth drops: an EOS poll between the two must not read 0.
                        frameInFlight.store(true, std::memory_order_release);
                        pendingDepth.store(pendingFrames.size(), std::memory_order_release);
                        frameSlotCondition.Broadcast();
                    }
                }

                if (frameToShow && !clearing.load(std::memory_order_acquire)) {
                    const bool syntheticFrame = frameToShow->synthetic;
                    auto blended = BlendPip(*frameToShow);
                    DrmFramebuffer newFb = MapWithPip(std::move(frameToShow), std::move(blended));
                    const cMutexLock lock(&bufferMutex);
                    if (PresentWithPipLocked(newFb)) {
                        AdoptBufferLocked(std::move(newFb));
                        pendingSynthetic = syntheticFrame;
                        // The decoder resumes from idle, after a stream switch (prevCommitMs == 0) or without one
                        // (track switch, trick re-anchor). Under importMutex, so the store cannot land after the
                        // reset in BeginStreamSwitch().
                        const uint64_t prevCommitMs = lastFrameCommitMs.load(std::memory_order_relaxed);
                        const uint64_t nowMs = cTimeMs::Now();
                        if (prevCommitMs == 0 || nowMs - prevCommitMs > DISPLAY_WARMUP_WINDOW_MS) {
                            warmupGraceTimer.Set(DISPLAY_WARMUP_GRACE_MS);
                        }
                        lastFrameCommitMs.store(nowMs, std::memory_order_release);
                        // A painted notice or black frame is not the new stream's first picture, so it leaves the
                        // milestone armed.
                        if (!syntheticFrame) {
                            // A commit with the video plane detached shows nothing.
                            if (const uint64_t state = firstPicture.load(std::memory_order_relaxed);
                                (state & 1) == 0 && !videoPlaneDetached.load(std::memory_order_relaxed)) {
                                firstPicture.store(state | 1, std::memory_order_release);
                            }
                            if (const int64_t traceMs = startTrace.Fire(TRACE_FIRST_COMMIT); traceMs >= 0)
                                [[unlikely]] {
                                tsyslog("vaapivideo/display: trace +%lldms first frame committed to CRTC -- size=%ux%u",
                                        static_cast<long long>(traceMs), pendingBuffer.width, pendingBuffer.height);
                            }
                        }
                        // The onset log fires at the threshold; this one reports the full length of the gap.
                        if (peakGapMs >= thresholdMs) {
                            dsyslog("vaapivideo/display: new frames again after %llums -- empty_vsyncs=%u",
                                    static_cast<unsigned long long>(peakGapMs), emptyVsyncCount);
                        }
                        gapStartMs = 0;
                        peakGapMs = 0;
                        frameCommitted = true;
                    }
                }
            }
        }

        // No new frame: repeat the previous one, to keep flip cadence and OSD updates alive.
        if (!frameCommitted && !clearing.load(std::memory_order_relaxed)) {
            bool didPresent = false;
            bool hasVideoBuffer = false;
            bool holdingSynthetic = false;
            const bool pipPresented = PresentPipChange();
            {
                const cMutexLock lock(&bufferMutex);
                hasVideoBuffer = pendingBuffer.IsValid();
                holdingSynthetic = pendingSynthetic;
                if (hasVideoBuffer) {
                    // A failure falls through to the wait below: an immediate retry would busy-spin while the kernel
                    // keeps rejecting the plane state.
                    didPresent = pipPresented || PresentBuffer(pendingBuffer);
                }
            }
            // Without a framebuffer to ride on, a staged overlay, typically a menu, would never show.
            if (!hasVideoBuffer) {
                (void)CommitOsdOnly();
            }
            // bufferMutex is free from here on, and the wait below releases it while blocked: pthread mutexes are not
            // FIFO, so holding it across a sleep starves SubmitFrame() and delays the first picture by seconds.
            if (didPresent) {
                const uint64_t nowMs = cTimeMs::Now();
                const uint64_t lastCommitMs = lastFrameCommitMs.load(std::memory_order_acquire);
                // A painted frame (still picture, notice) is held on purpose.
                if (!holdingSynthetic && !inTrick && !inSyncSleep && !inPause && lastCommitMs != 0 &&
                    warmupGraceTimer.TimedOut()) {
                    if (gapStartMs == 0) {
                        gapStartMs = nowMs;
                    }
                    const uint64_t currentGapMs = nowMs - gapStartMs;
                    if (currentGapMs < DISPLAY_UNDERRUN_IDLE_MAX_MS) {
                        ++emptyVsyncCount;
                        peakGapMs = std::max(peakGapMs, currentGapMs);
                        if (currentGapMs >= thresholdMs && underrunLogTimer.TimedOut()) {
                            dsyslog("vaapivideo/display: no new frame for %llums -- empty_vsyncs=%u",
                                    static_cast<unsigned long long>(currentGapMs), emptyVsyncCount);
                            underrunLogTimer.Set(DISPLAY_UNDERRUN_LOG_MS);
                        }
                    } else {
                        // Paused or stopped, not an underrun: the cleared peak keeps the recovery log silent, while
                        // gapStartMs stays, or every iteration would start a new gap.
                        peakGapMs = 0;
                    }
                } else {
                    gapStartMs = 0;
                    peakGapMs = 0;
                }
            } else {
                // Nothing presented: the next vblank is free again, unless an OSD-only commit took it.
                if (!flipPending.load(std::memory_order_relaxed)) {
                    scanoutPhaseUs.store(std::abs(scanoutPhaseUs.load(std::memory_order_relaxed)),
                                         std::memory_order_relaxed);
                }
                // Waits for SubmitFrame()'s broadcast, so a first picture is not held back.
                const cMutexLock lock(&bufferMutex);
                if (pendingFrames.empty() && !stopping.load(std::memory_order_acquire)) {
                    frameSlotCondition.TimedWait(bufferMutex, 5);
                }
            }
        }
    }

    hasExited.store(true, std::memory_order_release);
}

// ============================================================================
// === INTERNAL TYPES ===
// ============================================================================

cVaapiDisplay::DrmFramebuffer::DrmFramebuffer(DrmFramebuffer &&other) noexcept
    : deep(other.deep), drmFd(other.drmFd), fbId(other.fbId), frame(other.frame), gemHandle(other.gemHandle),
      graphToken(std::move(other.graphToken)), height(other.height), mainPicture(std::move(other.mainPicture)),
      modifier(other.modifier), width(other.width) {
    other.drmFd = -1; // or the moved-from destructor releases them again
    other.fbId = 0;
    other.gemHandle = 0;
    other.frame = nullptr;
}

auto cVaapiDisplay::DrmFramebuffer::operator=(DrmFramebuffer &&other) noexcept -> DrmFramebuffer & {
    if (this != &other) {
        if (frame) {
            av_frame_free(&frame);
        }
        if (fbId != 0 && drmFd >= 0) {
            drmModeRmFB(drmFd, fbId);
        }
        if (gemHandle != 0 && drmFd >= 0) {
            drm_gem_close closeArgs{.handle = gemHandle, .pad = 0};
            drmIoctl(drmFd, DRM_IOCTL_GEM_CLOSE, &closeArgs);
        }
        deep = other.deep;
        drmFd = other.drmFd;
        fbId = other.fbId;
        frame = other.frame;
        gemHandle = other.gemHandle;
        graphToken = std::move(other.graphToken); // after the releases above: the old token may free its graph
        height = other.height;
        mainPicture = std::move(other.mainPicture);
        modifier = other.modifier;
        width = other.width;
        other.drmFd = -1;
        other.fbId = 0;
        other.gemHandle = 0;
        other.frame = nullptr;
    }
    return *this;
}

cVaapiDisplay::DrmFramebuffer::~DrmFramebuffer() noexcept {
    // The order matters: the AVFrame drops the VA surface behind the DMA-BUF, drmModeRmFB() stops the scanout,
    // GEM_CLOSE frees the imported buffer. Reversed, the scanout reads freed GPU memory. graphToken goes with the
    // members after this body, as the VPP graph must outlive the surface it rendered into.
    if (frame) {
        av_frame_free(&frame);
    }
    if (fbId != 0 && drmFd >= 0) {
        drmModeRmFB(drmFd, fbId);
    }
    if (gemHandle != 0 && drmFd >= 0) {
        drm_gem_close closeArgs{.handle = gemHandle, .pad = 0};
        drmIoctl(drmFd, DRM_IOCTL_GEM_CLOSE, &closeArgs);
    }
}

// ============================================================================
// === DRM OBJECTS ===
// ============================================================================

namespace {

/// Log label for a DRM plane type.
[[nodiscard]] auto PlaneTypeName(uint32_t type) -> const char * {
    switch (type) {
        case DRM_PLANE_TYPE_OVERLAY:
            return "OVL";
        case DRM_PLANE_TYPE_PRIMARY:
            return "PRI";
        case DRM_PLANE_TYPE_CURSOR:
            return "CUR";
        default:
            return "???";
    }
}

} // namespace

[[nodiscard]] auto cVaapiDisplay::BindDrmPlane(int planeIndex, uint32_t format) -> bool {
    // Format support comes from the IN_FORMATS blob: the legacy plane->formats array carries no modifiers, and VAAPI
    // surfaces are always tiled.
    auto planeResources = std::unique_ptr<drmModePlaneRes, decltype(&drmModeFreePlaneResources)>(
        drmModeGetPlaneResources(drmFd), drmModeFreePlaneResources);
    if (!planeResources) [[unlikely]] {
        esyslog("vaapivideo/display: drmModeGetPlaneResources failed: %s", std::strerror(errno));
        return false;
    }
    auto resources =
        std::unique_ptr<drmModeRes, decltype(&drmModeFreeResources)>(drmModeGetResources(drmFd), drmModeFreeResources);
    if (!resources) [[unlikely]] {
        esyslog("vaapivideo/display: drmModeGetResources failed: %s", std::strerror(errno));
        return false;
    }

    // possible_crtcs is a bitmask of positions in resources->crtcs[], not of object IDs.
    int crtcIndex = -1;
    for (int i = 0; i < resources->count_crtcs; ++i) {
        if (resources->crtcs[i] == crtcId) {
            crtcIndex = i;
            break;
        }
    }
    if (crtcIndex < 0) [[unlikely]] {
        esyslog("vaapivideo/display: CRTC %u is not among the device's CRTCs", crtcId);
        return false;
    }

    // Some GPUs list an SDR-only plane first, and taking it would silently disable HDR. The first SDR-only plane is the
    // fallback.
    const bool preferHdrCapable = (videoPlaneId == 0 && planeIndex == 0 && format == DRM_FORMAT_NV12);
    int found = 0;
    uint32_t fallbackPlaneId = 0;
    uint32_t fallbackPlaneType = DRM_PLANE_TYPE_OVERLAY;
    DrmPlaneProps fallbackProps{};
    for (uint32_t i = 0; i < planeResources->count_planes; ++i) {
        auto plane = std::unique_ptr<drmModePlane, decltype(&drmModeFreePlane)>(
            drmModeGetPlane(drmFd, planeResources->planes[i]), drmModeFreePlane);
        if (!plane) {
            continue;
        }

        // The OSD pass skips the video plane.
        if (videoPlaneId != 0 && plane->plane_id == videoPlaneId) {
            continue;
        }

        if (!(plane->possible_crtcs & (1U << crtcIndex))) {
            continue;
        }

        auto planeProps = std::unique_ptr<drmModeObjectProperties, decltype(&drmModeFreeObjectProperties)>(
            drmModeObjectGetProperties(drmFd, plane->plane_id, DRM_MODE_OBJECT_PLANE), drmModeFreeObjectProperties);
        if (!planeProps) {
            continue;
        }

        bool hasFormatSupport = false;
        uint32_t planeType = DRM_PLANE_TYPE_OVERLAY;
        DrmPlaneProps candidateProps{};

        for (uint32_t j = 0; j < planeProps->count_props; ++j) {
            auto prop = std::unique_ptr<drmModePropertyRes, decltype(&drmModeFreeProperty)>(
                drmModeGetProperty(drmFd, planeProps->props[j]), drmModeFreeProperty);
            if (!prop) {
                continue;
            }

            const char *name = prop->name;

            // The fourcc suffices, although IN_FORMATS lists (format, modifier) pairs: KMS validates the modifier at
            // commit time.
            if (!hasFormatSupport && std::strcmp(name, "IN_FORMATS") == 0) {
                const auto blobId = static_cast<uint32_t>(planeProps->prop_values[j]);
                if (blobId != 0) {
                    auto blob = std::unique_ptr<drmModePropertyBlobRes, decltype(&drmModeFreePropertyBlob)>(
                        drmModeGetPropertyBlob(drmFd, blobId), drmModeFreePropertyBlob);
                    if (blob && blob->data && blob->length >= sizeof(drm_format_modifier_blob)) {
                        const auto *modBlob = static_cast<const drm_format_modifier_blob *>(blob->data);
                        const auto *base = static_cast<const uint8_t *>(blob->data);
                        // The bounds keep a buggy blob from causing an out-of-bounds read or passing header fields off
                        // as fourccs; memcpy, as its offset may be unaligned.
                        const auto formatsBegin = static_cast<uint64_t>(modBlob->formats_offset);
                        const uint64_t formatsEnd =
                            formatsBegin + (static_cast<uint64_t>(modBlob->count_formats) * sizeof(uint32_t));
                        if (formatsBegin >= sizeof(*modBlob) && formatsEnd <= blob->length) {
                            for (uint32_t k = 0; k < modBlob->count_formats; ++k) {
                                uint32_t planeFormat = 0;
                                const size_t formatOffset =
                                    static_cast<size_t>(formatsBegin) + (static_cast<size_t>(k) * sizeof(planeFormat));
                                std::memcpy(&planeFormat, base + formatOffset, sizeof(planeFormat));
                                if (planeFormat == DRM_FORMAT_P010) {
                                    candidateProps.supportsP010 = true;
                                }
                                if (planeFormat == format) {
                                    hasFormatSupport = true;
                                }
                            }
                        }
                    }
                }
            } else if ((prop->flags & DRM_MODE_PROP_IMMUTABLE) && std::strcmp(name, "type") == 0) {
                planeType = static_cast<uint32_t>(planeProps->prop_values[j]);
                candidateProps.type = planeType;
            } else if (std::strcmp(name, "CRTC_ID") == 0) {
                candidateProps.crtcId = prop->prop_id;
            } else if (std::strcmp(name, "FB_ID") == 0) {
                candidateProps.fbId = prop->prop_id;
            } else if (std::strcmp(name, "SRC_X") == 0) {
                candidateProps.srcX = prop->prop_id;
            } else if (std::strcmp(name, "SRC_Y") == 0) {
                candidateProps.srcY = prop->prop_id;
            } else if (std::strcmp(name, "SRC_W") == 0) {
                candidateProps.srcW = prop->prop_id;
            } else if (std::strcmp(name, "SRC_H") == 0) {
                candidateProps.srcH = prop->prop_id;
            } else if (std::strcmp(name, "CRTC_X") == 0) {
                candidateProps.crtcX = prop->prop_id;
            } else if (std::strcmp(name, "CRTC_Y") == 0) {
                candidateProps.crtcY = prop->prop_id;
            } else if (std::strcmp(name, "CRTC_W") == 0) {
                candidateProps.crtcW = prop->prop_id;
            } else if (std::strcmp(name, "CRTC_H") == 0) {
                candidateProps.crtcH = prop->prop_id;
            } else if (std::strcmp(name, "zpos") == 0) {
                candidateProps.zpos = prop->prop_id;
            } else if (std::strcmp(name, "pixel blend mode") == 0) {
                candidateProps.pixelBlendMode = prop->prop_id;
            } else if (std::strcmp(name, "COLOR_ENCODING") == 0) {
                candidateProps.colorEncoding = prop->prop_id;
                for (int e = 0; e < prop->count_enums; ++e) {
                    const char *enumName = prop->enums[e].name;
                    if (std::strcmp(enumName, "ITU-R BT.709 YCbCr") == 0) {
                        candidateProps.colorEncodingBt709 = prop->enums[e].value;
                        candidateProps.hasEncodingBt709 = true;
                    } else if (std::strcmp(enumName, "ITU-R BT.2020 YCbCr") == 0) {
                        candidateProps.colorEncodingBt2020 = prop->enums[e].value;
                        candidateProps.hasEncodingBt2020 = true;
                    }
                }
            } else if (std::strcmp(name, "COLOR_RANGE") == 0) {
                candidateProps.colorRange = prop->prop_id;
                for (int e = 0; e < prop->count_enums; ++e) {
                    if (std::strcmp(prop->enums[e].name, "YCbCr limited range") == 0) {
                        candidateProps.colorRangeLimited = prop->enums[e].value;
                        candidateProps.hasLimitedRange = true;
                        break;
                    }
                }
            }
        }

        if (!hasFormatSupport) {
            continue;
        }

        if (planeType == DRM_PLANE_TYPE_CURSOR) {
            continue;
        }

        // amdgpu keeps no CRTC on without its primary plane, so P010 on an overlay must not lure the video away (Raven
        // Ridge overlays claim it wrongly on kernels 6.3 to 6.5).
        if (isAmdgpu && preferHdrCapable && planeType != DRM_PLANE_TYPE_PRIMARY) {
            continue;
        }

        if (candidateProps.fbId == 0 || candidateProps.crtcId == 0 || candidateProps.srcX == 0 ||
            candidateProps.srcY == 0 || candidateProps.srcW == 0 || candidateProps.srcH == 0 ||
            candidateProps.crtcX == 0 || candidateProps.crtcY == 0 || candidateProps.crtcW == 0 ||
            candidateProps.crtcH == 0) {
            dsyslog("vaapivideo/display: plane %u lacks required atomic properties -- skipped", plane->plane_id);
            continue;
        }

        if (preferHdrCapable) {
            const bool hdrCapable =
                candidateProps.supportsP010 && candidateProps.hasEncodingBt709 && candidateProps.hasEncodingBt2020;
            if (!hdrCapable) {
                if (fallbackPlaneId == 0) {
                    fallbackPlaneId = plane->plane_id;
                    fallbackPlaneType = planeType;
                    fallbackProps = candidateProps;
                }
                continue;
            }
        } else if (found != planeIndex) {
            found++;
            continue;
        }

        if (videoPlaneId == 0) {
            videoPlaneId = plane->plane_id;
            videoProps = candidateProps;
            dsyslog("vaapivideo/display: selected video plane %u -- type=%s p010=%s bt709=%s bt2020=%s "
                    "limited_range=%s",
                    videoPlaneId, PlaneTypeName(planeType), YesNo(videoProps.supportsP010),
                    YesNo(videoProps.hasEncodingBt709), YesNo(videoProps.hasEncodingBt2020),
                    YesNo(videoProps.hasLimitedRange));
        } else {
            osdPlaneId = plane->plane_id;
            osdProps = candidateProps;
            dsyslog("vaapivideo/display: selected OSD plane %u -- type=%s zpos=%s blend_mode=%s", osdPlaneId,
                    PlaneTypeName(planeType), YesNo(osdProps.zpos != 0), YesNo(osdProps.pixelBlendMode != 0));
        }
        return true;
    }

    if (fallbackPlaneId != 0) {
        videoPlaneId = fallbackPlaneId;
        videoProps = fallbackProps;
        isyslog("vaapivideo/display: selected video plane %u -- type=%s, no plane takes 10-bit BT.2020 frames: no HDR",
                videoPlaneId, PlaneTypeName(fallbackPlaneType));
        return true;
    }

    esyslog("vaapivideo/display: no plane for the %s on CRTC %u", videoPlaneId == 0 ? "video" : "OSD", crtcId);
    return false;
}

[[nodiscard]] auto cVaapiDisplay::LoadDrmProps() -> bool {
    // UNIVERSAL_PLANES also exposes primary and cursor planes, ATOMIC enables the atomic uAPI; both are per-fd opt-ins.
    (void)drmSetClientCap(drmFd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1);
    (void)drmSetClientCap(drmFd, DRM_CLIENT_CAP_ATOMIC, 1);

    if (drmVersionPtr v = drmGetVersion(drmFd); v != nullptr) {
        isAmdgpu = v->name != nullptr && std::strcmp(v->name, "amdgpu") == 0;
        dsyslog("vaapivideo/display: DRM driver %.*s %d.%d.%d", v->name_len, v->name ? v->name : "?", v->version_major,
                v->version_minor, v->version_patchlevel);
        drmFreeVersion(v);
    }

    auto crtcProps = std::unique_ptr<drmModeObjectProperties, decltype(&drmModeFreeObjectProperties)>(
        drmModeObjectGetProperties(drmFd, crtcId, DRM_MODE_OBJECT_CRTC), drmModeFreeObjectProperties);

    if (crtcProps) {
        for (uint32_t i = 0; i < crtcProps->count_props; ++i) {
            auto prop = std::unique_ptr<drmModePropertyRes, decltype(&drmModeFreeProperty)>(
                drmModeGetProperty(drmFd, crtcProps->props[i]), drmModeFreeProperty);
            if (!prop) {
                continue;
            }
            if (std::strcmp(prop->name, "ACTIVE") == 0) {
                modesetProps.crtcActive = prop->prop_id;
            } else if (std::strcmp(prop->name, "CTM") == 0) {
                modesetProps.crtcCtm = prop->prop_id;
            } else if (std::strcmp(prop->name, "DEGAMMA_LUT") == 0) {
                modesetProps.crtcDegammaLut = prop->prop_id;
            } else if (std::strcmp(prop->name, "GAMMA_LUT") == 0) {
                modesetProps.crtcGammaLut = prop->prop_id;
            } else if (std::strcmp(prop->name, "MODE_ID") == 0) {
                modesetProps.crtcModeId = prop->prop_id;
            }
        }
    }

    auto connectorProps = std::unique_ptr<drmModeObjectProperties, decltype(&drmModeFreeObjectProperties)>(
        drmModeObjectGetProperties(drmFd, connectorId, DRM_MODE_OBJECT_CONNECTOR), drmModeFreeObjectProperties);

    if (connectorProps) {
        for (uint32_t i = 0; i < connectorProps->count_props; ++i) {
            auto prop = std::unique_ptr<drmModePropertyRes, decltype(&drmModeFreeProperty)>(
                drmModeGetProperty(drmFd, connectorProps->props[i]), drmModeFreeProperty);
            if (!prop) {
                continue;
            }
            if (std::strcmp(prop->name, "CRTC_ID") == 0) {
                modesetProps.connectorCrtcId = prop->prop_id;
            }
        }
    }

    modesetProps.valid =
        (modesetProps.crtcActive != 0 && modesetProps.crtcModeId != 0 && modesetProps.connectorCrtcId != 0);
    return modesetProps.valid;
}

// ============================================================================
// === PRESENTATION ===
// ============================================================================

auto cVaapiDisplay::AdoptBufferLocked(DrmFramebuffer fb) -> void {
    // Only after a successful commit: removing the framebuffer in scanout makes the kernel disable the plane.
    displayedBuffer = std::move(pendingBuffer);
    pendingBuffer = std::move(fb);
    if (pendingBuffer.mainPicture) {
        pipFailureLogged = false; // the window is on screen
    }
    ++commitSerial;
    // A synchronous commit (HDR change, OSD over P010) is on screen already and sends no event.
    pendingBufferShown.store(!flipPending.load(std::memory_order_acquire), std::memory_order_release);
}

auto cVaapiDisplay::AppendOsdPlane(cAtomicRequest &request, const OsdOverlay &osd) const -> bool {
    if (osd.fbId == 0 || osdPlaneId == 0) {
        return false;
    }

    // An OSD partly off-screen at the left or top: crop the source by the negative offset and place the rest at zero.
    // int64_t avoids the undefined -INT32_MIN.
    const auto srcOffsetX = static_cast<uint32_t>(std::clamp<int64_t>(-static_cast<int64_t>(osd.x), 0, osd.width));
    const auto srcOffsetY = static_cast<uint32_t>(std::clamp<int64_t>(-static_cast<int64_t>(osd.y), 0, osd.height));
    const auto dstX = static_cast<uint32_t>(std::max(0, osd.x));
    const auto dstY = static_cast<uint32_t>(std::max(0, osd.y));

    // KMS rejects a plane that reaches beyond the CRTC, which would fail the whole commit; right after a mode change
    // the OSD is still sized for the old mode. When nothing is left the plane is hidden, or the old OSD would stay
    // scanned out.
    const auto screenWidth = GetOutputWidth();
    const auto screenHeight = GetOutputHeight();
    const bool offScreen =
        srcOffsetX >= osd.width || srcOffsetY >= osd.height || dstX >= screenWidth || dstY >= screenHeight;
    const auto clippedWidth = offScreen ? 0U : std::min(osd.width - srcOffsetX, screenWidth - dstX);
    const auto clippedHeight = offScreen ? 0U : std::min(osd.height - srcOffsetY, screenHeight - dstY);
    if (clippedWidth == 0 || clippedHeight == 0) {
        request.AddProp(osdPlaneId, osdProps.fbId, 0);
        request.AddProp(osdPlaneId, osdProps.crtcId, 0);
        return false;
    }

    request.AddProp(osdPlaneId, osdProps.crtcId, crtcId);
    request.AddProp(osdPlaneId, osdProps.fbId, osd.fbId);
    request.AddProp(osdPlaneId, osdProps.srcX, static_cast<uint64_t>(srcOffsetX) << 16);
    request.AddProp(osdPlaneId, osdProps.srcY, static_cast<uint64_t>(srcOffsetY) << 16);
    // SRC_* are 16.16 fixed point.
    request.AddProp(osdPlaneId, osdProps.srcW, static_cast<uint64_t>(clippedWidth) << 16);
    request.AddProp(osdPlaneId, osdProps.srcH, static_cast<uint64_t>(clippedHeight) << 16);
    request.AddProp(osdPlaneId, osdProps.crtcX, dstX);
    request.AddProp(osdPlaneId, osdProps.crtcY, dstY);
    request.AddProp(osdPlaneId, osdProps.crtcW, clippedWidth);
    request.AddProp(osdPlaneId, osdProps.crtcH, clippedHeight);

    // VDR's tColor is straight (non-premultiplied) ARGB: "Coverage" (enum 1) applies alpha correctly,
    // "Pre-multiplied" (enum 0) would apply it twice (dark translucent edges). Written only on change, as it is sticky.
    if (osdProps.pixelBlendMode != 0 && lastOsdPixelBlendMode != 1) {
        request.AddProp(osdPlaneId, osdProps.pixelBlendMode, 1);
    }
    // zpos is not written: i915 fails the commit (immutable on overlay planes), and amdgpu already puts the OSD above
    // the video. Re-verify on new hardware before adding it.
    return true;
}

[[nodiscard]] auto cVaapiDisplay::CommitOsdOnly() -> bool {
    if (osdPlaneId == 0) {
        return false;
    }

    cAtomicRequest request;
    bool osdCommitted = false;
    uint32_t osdFbId = 0;
    uint64_t osdCommitGen = 0;
    {
        const cMutexLock lock(&osdMutex);
        if (!osdDirty) {
            return false;
        }
        // As in PresentBuffer(): hides always land, enables wait while osdDeepSuppressed is latched over P010.
        if (currentOsd.fbId != 0 && osdDeepSuppressed && videoPlaneDeep) {
            return false;
        }
        osdCommitGen = osdGen;
        if (currentOsd.fbId != 0) {
            osdFbId = AppendOsdPlane(request, currentOsd) ? currentOsd.fbId : 0;
        } else {
            request.AddProp(osdPlaneId, osdProps.fbId, 0);
            request.AddProp(osdPlaneId, osdProps.crtcId, 0);
        }
        osdCommitted = true;
    }
    // ACTIVE=1, its current value, pulls the CRTC into the request: the kernel derives the page-flip event from the
    // request's CRTCs, and an already-detached plane names none. Without the event flipPending would stay set until
    // the DISPLAY_FLIP_STUCK_MS watchdog.
    request.AddProp(crtcId, modesetProps.crtcActive, 1);
    if (!osdCommitted || request.GetPropCount() == 0) {
        return false;
    }

    if (!CommitRequest(request, 0, /*osdDeepCommit=*/videoPlaneDeep)) {
        return false;
    }
    const cMutexLock lock(&osdMutex);
    lastCommittedOsdFbId = osdFbId;
    if (osdGen == osdCommitGen) {
        osdDirty = false;
    }
    if (osdFbId != 0) {
        lastOsdPixelBlendMode = 1; // written by AppendOsdPlane()
    }
    return true;
}

namespace {

/// Run drmModeAtomicCommit(); a modeset holds HdmiModesetMutex(), as it switches the link's audio off and on.
[[nodiscard]] auto CommitAtomic(int fd, drmModeAtomicReq *request, uint32_t flags, void *userData) -> int {
    const cMutexLock lock((flags & DRM_MODE_ATOMIC_ALLOW_MODESET) != 0 ? &HdmiModesetMutex() : nullptr);
    return drmModeAtomicCommit(fd, request, flags, userData);
}

} // namespace

[[nodiscard]] auto cVaapiDisplay::CommitRequest(cAtomicRequest &request, uint32_t flags, bool osdDeepCommit) -> bool {
    if (!request.GetHandle() || request.HasFailed()) [[unlikely]] {
        // Reporting success would let PresentBuffer() release the framebuffer KMS still scans out. No errno, as the
        // request failed while it was built.
        if (commitFailLogTimer.TimedOut()) {
            esyslog("vaapivideo/display: drmModeAtomicAlloc failed");
            commitFailLogTimer.Set(DISPLAY_COMMIT_FAIL_LOG_MS);
        }
        return false;
    }
    if (request.GetPropCount() == 0) {
        return true; // nothing to do
    }

    // flags 0: a nonblocking page flip, whose event clears flipPending. Frames, plane moves, color encoding and OSD
    //   changes all qualify, as scale_vaapi emits the final size and no plane scaler is involved.
    // DRM_MODE_ATOMIC_ALLOW_MODESET: synchronous, sends no event and blocks the display thread. For mode changes, the
    //   shutdown, HDR connector changes that may retrain the link, and the osdDeepCommit fallback below.
    // The async page-flip flag is unused: it requires linear buffers, and VAAPI surfaces are tiled.
    const uint32_t commitFlags = (flags == 0) ? DISPLAY_FLIP_COMMIT_FLAGS : flags;
    // The serial lets the event name its commit, as one the watchdog gave up on can still deliver late.
    const bool wantsEvent = (commitFlags & DRM_MODE_PAGE_FLIP_EVENT) != 0;
    const uintptr_t serial = wantsEvent ? flipSerial + 1 : 0;
    if (!wantsEvent) {
        scanoutPhaseUs.store(0, std::memory_order_relaxed); // a synchronous commit reports no vblank
    }
    if (CommitAtomic(drmFd, request.GetHandle(), commitFlags, std::bit_cast<void *>(serial)) == 0) {
        if (wantsEvent) {
            flipSerial = serial;
            flipPendingSinceMs.store(cTimeMs::Now(), std::memory_order_release);
            flipPending.store(true, std::memory_order_release);
        }
        return true;
    }
    const int commitErrno = errno;
    // The previous flip event is not consumed yet; Action() retries.
    if (commitErrno == EBUSY) {
        return false;
    }

    // OSD over P010 on a GPU with little bandwidth: the OSD plane needs a clock bump only a modeset can apply, so every
    // nonblocking flip is rejected. The same request, which a failed commit leaves intact, goes out again under
    // ALLOW_MODESET; GPUs without cdclk squash may briefly retrain the link then, but the menu is otherwise unusable.
    // The latch makes later frames skip the nonblocking try.
    if (commitErrno == EINVAL && osdDeepCommit) [[unlikely]] {
        if ((commitFlags & DRM_MODE_ATOMIC_ALLOW_MODESET) == 0) {
            if (!osdDeepNeedsModeset) {
                isyslog("vaapivideo/display: OSD over 10-bit video needs a modeset on this GPU -- synchronous commits "
                        "while the OSD is shown (brief A/V interruptions possible)");
                osdDeepNeedsModeset = true;
            }
            scanoutPhaseUs.store(0, std::memory_order_relaxed);
            if (CommitAtomic(drmFd, request.GetHandle(), DRM_MODE_ATOMIC_ALLOW_MODESET, nullptr) == 0) {
                return true; // no page-flip event, so flipPending stays clear
            }
            if (errno != EINVAL) {
                return false; // a transient failure says nothing about the bandwidth
            }
        }
        // The modeset failed too: the bandwidth does not suffice, which no flag can fix. The OSD stays hidden
        // (PresentBuffer() honors the latch) instead of stalling the video with doomed synchronous commits.
        if (!osdDeepSuppressed) {
            isyslog("vaapivideo/display: OSD over 10-bit video exceeds the display bandwidth on this GPU -- OSD "
                    "hidden while the video is 10-bit");
            osdDeepSuppressed = true;
        }
        return false;
    }

    // Any other EINVAL is an invalid plane state: no retry here. Rate-limited, as Action() repeats the commit at up to
    // 200 Hz.
    if (commitFailLogTimer.TimedOut()) {
        if (commitErrno == EACCES) {
            // This fd lost DRM master to another client; no mode is at fault, whatever the caller reports.
            esyslog("vaapivideo/display: atomic commit refused (flags=0x%x) -- not DRM master, another client holds "
                    "the display",
                    commitFlags);
        } else {
            esyslog("vaapivideo/display: atomic commit failed (flags=0x%x): %s", commitFlags,
                    std::strerror(commitErrno));
        }
        commitFailLogTimer.Set(DISPLAY_COMMIT_FAIL_LOG_MS);
    }
    return false;
}

[[nodiscard]] auto cVaapiDisplay::MapVaapiFrame(std::unique_ptr<VaapiFrame> vaapiFrame) const -> DrmFramebuffer {
    if (!vaapiFrame || !vaapiFrame->avFrame || vaapiFrame->avFrame->format != AV_PIX_FMT_VAAPI) [[unlikely]] {
        return {};
    }

    const AVFrame *srcFrame = vaapiFrame->avFrame;

    AVFrame *mappedFrame = av_frame_alloc();
    if (!mappedFrame) [[unlikely]] {
        return {};
    }

    mappedFrame->format = AV_PIX_FMT_DRM_PRIME;
    // MAP_DIRECT: the PRIME fd is the VA surface's own memory, without a copy. vaDriverMutex: racing the decoder's VPP
    // fails sporadically with VA_STATUS_ERROR_OPERATION_FAILED.
    int ret = 0;
    {
        const cMutexLock vaLock(&vaDriverMutex);
        ret = av_hwframe_map(mappedFrame, srcFrame, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_DIRECT);
    }
    if (ret < 0) [[unlikely]] {
        // The VA surface went away in a teardown race, as expected on channel switches.
        if (ret != AVERROR(EIO) && !clearing.load(std::memory_order_relaxed)) {
            dsyslog("vaapivideo/display: av_hwframe_map failed: %s", AvErr(ret).data());
        }
        av_frame_free(&mappedFrame);
        return {};
    }

    // FFmpeg ABI: an AV_PIX_FMT_DRM_PRIME frame's data[0] is the AVDRMFrameDescriptor pointer.
    const auto *desc =
        reinterpret_cast<const AVDRMFrameDescriptor *>( // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            mappedFrame->data[0]);
    // Every known stack exports one DMA-BUF object with both planes. Split objects would need a GEM import each, so
    // they are rejected rather than scanned out with one object's handle and another's offset.
    if (!desc || desc->nb_objects == 0 || desc->nb_layers == 0 || desc->nb_objects != 1) [[unlikely]] {
        av_frame_free(&mappedFrame);
        return {};
    }

    if (desc->objects[0].fd < 0) [[unlikely]] {
        esyslog("vaapivideo/display: invalid PRIME FD %d", desc->objects[0].fd);
        av_frame_free(&mappedFrame);
        return {};
    }

    uint32_t gemHandle = 0;
    if (drmPrimeFDToHandle(drmFd, desc->objects[0].fd, &gemHandle) != 0) [[unlikely]] {
        esyslog("vaapivideo/display: drmPrimeFDToHandle failed: %s", std::strerror(errno));
        av_frame_free(&mappedFrame);
        return {};
    }

    // The fourcc comes from sw_format, the layout the surface was allocated with. The descriptor's layer[0].format is
    // not reliable: a driver can report one that KMS rejects with the exported modifier (iHD 25.x), even for plain
    // NV12.
    uint32_t format = DRM_FORMAT_NV12;
    if (srcFrame->hw_frames_ctx && HwFramesContextOf(srcFrame->hw_frames_ctx)->sw_format == AV_PIX_FMT_P010) {
        format = DRM_FORMAT_P010;
    }
    const auto width = static_cast<uint32_t>(srcFrame->width);
    const auto height = static_cast<uint32_t>(srcFrame->height);

    std::array<uint32_t, 4> handles{};
    std::array<uint32_t, 4> pitches{};
    std::array<uint32_t, 4> offsets{};
    std::array<uint64_t, 4> modifiers{};

    size_t planeIndex = 0;
    for (int i = 0; i < desc->nb_layers && planeIndex < handles.size(); ++i) {
        const auto &layer = desc->layers[i];
        for (int j = 0; j < layer.nb_planes && planeIndex < handles.size(); ++j) {
            const auto &plane = layer.planes[j];
            handles.at(planeIndex) = gemHandle;
            pitches.at(planeIndex) = static_cast<uint32_t>(plane.pitch);
            offsets.at(planeIndex) = static_cast<uint32_t>(plane.offset);
            modifiers.at(planeIndex) = desc->objects[plane.object_index].format_modifier;
            planeIndex++;
        }
    }

    // NV12 and P010 have one Y plane and one interleaved UV plane.
    if (planeIndex != 2) [[unlikely]] {
        esyslog("vaapivideo/display: unexpected plane count %zu -- NV12/P010 has 2", planeIndex);
        drm_gem_close closeArgs{.handle = gemHandle, .pad = 0};
        drmIoctl(drmFd, DRM_IOCTL_GEM_CLOSE, &closeArgs);
        av_frame_free(&mappedFrame);
        return {};
    }

    uint32_t fbId = 0;
    if (drmModeAddFB2WithModifiers(drmFd, width, height, format, handles.data(), pitches.data(), offsets.data(),
                                   modifiers.data(), &fbId, DRM_MODE_FB_MODIFIERS) != 0) {
        esyslog("vaapivideo/display: drmModeAddFB2WithModifiers failed: %s", std::strerror(errno));
        drm_gem_close closeArgs{.handle = gemHandle, .pad = 0};
        drmIoctl(drmFd, DRM_IOCTL_GEM_CLOSE, &closeArgs);
        av_frame_free(&mappedFrame);
        return {};
    }

    DrmFramebuffer fb;
    fb.deep = (format == DRM_FORMAT_P010);
    fb.drmFd = drmFd;
    fb.fbId = fbId;
    fb.gemHandle = gemHandle;
    fb.width = width;
    fb.height = height;
    fb.modifier = modifiers.front();
    // The framebuffer takes the AVFrame, so the VA surface outlives the scanout; dropped earlier, the driver would
    // recycle it while the kernel still reads it (garbled frames).
    fb.frame = vaapiFrame->avFrame;
    fb.graphToken = std::move(vaapiFrame->graphToken);
    vaapiFrame->avFrame = nullptr;
    vaapiFrame->ownsFrame = false;

    av_frame_free(&mappedFrame);

    return fb;
}

[[nodiscard]] auto cVaapiDisplay::PresentBuffer(const DrmFramebuffer &fb) -> bool {
    if (!fb.IsValid()) {
        return false;
    }

    // The filter chain fits every framebuffer to targetVideoRect. One of another size is from before a rebuild and
    // keeps painting at the old rect. videoRect advances only with the commit, as it must not run ahead of KMS.
    cRect fitRect;
    cRect promoteRect;
    bool promoteVideoRect = false;
    bool hidden = false;
    {
        const cMutexLock lock(&videoRectMutex);
        hidden = videoHidden;
        const auto fitTarget = FitVideoToRect(fb.width, fb.height, targetVideoRect);
        if (fitTarget.width == fb.width && fitTarget.height == fb.height) {
            fitRect = targetVideoRect;
            promoteRect = targetVideoRect;
            promoteVideoRect = (fitRect.Width() != videoRect.Width() || fitRect.Height() != videoRect.Height() ||
                                fitRect.X() != videoRect.X() || fitRect.Y() != videoRect.Y());
        } else {
            fitRect = videoRect;
        }
    }
    const auto placement = FitVideoToRect(fb.width, fb.height, fitRect);
    if (placement.width == 0) [[unlikely]] {
        return false;
    }

    // KMS does not scale: after a modeset the plane stays dark until a framebuffer fits (see awaitingResizedFb).
    if (awaitingResizedFb) [[unlikely]] {
        if (placement.width == fb.width && placement.height == fb.height) {
            awaitingResizedFb = false;
        } else if (cTimeMs::Now() - resizeWaitSinceMs > DISPLAY_MODE_RESIZE_WAIT_MS) {
            esyslog("vaapivideo/display: no fb matching %ux%u after %llums -- resuming with mismatched geometry",
                    fitRect.Width(), fitRect.Height(),
                    static_cast<unsigned long long>(cTimeMs::Now() - resizeWaitSinceMs));
            awaitingResizedFb = false;
        } else {
            return false; // Action() waits up to 5 ms and retries with the next one
        }
    }

    const uint32_t dstX = placement.dstX;
    const uint32_t dstY = placement.dstY;
    const uint32_t planeWidth = placement.width;
    const uint32_t planeHeight = placement.height;

    cAtomicRequest request;
    if (hidden) [[unlikely]] {
        // Off-screen window: every frame is still committed, as its flip event paces this thread and OSD and HDR state
        // ride along. ACTIVE=1 is there for the event (see CommitOsdOnly()).
        if (!videoPlaneDetached.load(std::memory_order_relaxed)) {
            AppendVideoBlank(request);
        }
        request.AddProp(crtcId, modesetProps.crtcActive, 1);
    } else {
        request.AddProp(videoPlaneId, videoProps.crtcId, crtcId);
        request.AddProp(videoPlaneId, videoProps.fbId, fb.fbId);
    }

    // A snapshot, to roll back when the commit fails.
    HdrStreamInfo prevHdrState;
    LinkFormat prevLink;
    {
        const cMutexLock lock(&hdrStateMutex);
        prevHdrState = appliedHdrState;
        prevLink = appliedLink;
    }
    const uint32_t prevHdrBlobId = appliedHdrBlobId;
    bool hdrStateFailed = false;
    const bool hdrStateChanged = AppendHdrOutputState(request, hdrStateFailed);
    if (hdrStateFailed) [[unlikely]] {
        return false;
    }

    // Each property is written only on change: some drivers take a redundant rewrite for a transition and reject it on
    // the page-flip path. The HDR kind is read after AppendHdrOutputState(), as the plane's encoding must match the
    // connector state of this commit.
    const bool hdrActive = GetActiveHdrKind() != StreamHdrKind::Sdr;
    const uint64_t stagedColorEncoding =
        (hdrActive && videoProps.hasEncodingBt2020) ? videoProps.colorEncodingBt2020 : videoProps.colorEncodingBt709;
    const uint64_t stagedSrcW = static_cast<uint64_t>(planeWidth) << 16;
    const uint64_t stagedSrcH = static_cast<uint64_t>(planeHeight) << 16;
    if (!hidden) [[likely]] {
        if (videoProps.hasEncodingBt709 && stagedColorEncoding != lastVideoColorEncoding) {
            request.AddProp(videoPlaneId, videoProps.colorEncoding, stagedColorEncoding);
        }
        if (videoProps.hasLimitedRange && videoProps.colorRangeLimited != lastVideoColorRange) {
            request.AddProp(videoPlaneId, videoProps.colorRange, videoProps.colorRangeLimited);
        }
        // SRC_X/Y are always 0; they ride with the size.
        if (stagedSrcW != lastVideoSrcW || stagedSrcH != lastVideoSrcH) {
            request.AddProp(videoPlaneId, videoProps.srcX, 0);
            request.AddProp(videoPlaneId, videoProps.srcY, 0);
            request.AddProp(videoPlaneId, videoProps.srcW, stagedSrcW);
            request.AddProp(videoPlaneId, videoProps.srcH, stagedSrcH);
        }
        if (dstX != lastVideoCrtcX) {
            request.AddProp(videoPlaneId, videoProps.crtcX, dstX);
        }
        if (dstY != lastVideoCrtcY) {
            request.AddProp(videoPlaneId, videoProps.crtcY, dstY);
        }
        if (planeWidth != lastVideoCrtcW) {
            request.AddProp(videoPlaneId, videoProps.crtcW, planeWidth);
        }
        if (planeHeight != lastVideoCrtcH) {
            request.AddProp(videoPlaneId, videoProps.crtcH, planeHeight);
        }
    }

    // The OSD rides in the same commit: with separate ones a plane could lag a vblank and tear over moving video.
    // osdDeepSuppressed blocks enables and detaches an OSD still attached, as an omitted plane keeps scanning out;
    // hides always land. Blocked enables stay dirty and land once the video plane leaves P010.
    const bool deepScanout = fb.deep && !hidden;
    const bool osdHidden = osdDeepSuppressed && deepScanout;
    bool osdCommitted = false;
    uint32_t osdFbId = 0; // in scanout once this commit lands
    uint64_t osdCommitGen = 0;
    uint32_t prevOsdFbId = 0;
    {
        const cMutexLock lock(&osdMutex);
        prevOsdFbId = lastCommittedOsdFbId;
        osdFbId = prevOsdFbId;
        const bool detach = osdHidden && prevOsdFbId != 0;
        if (detach || (osdDirty && (currentOsd.fbId == 0 || !osdHidden))) {
            osdCommitted = true;
            osdCommitGen = osdGen;
            if (!osdHidden && currentOsd.fbId != 0) {
                osdFbId = AppendOsdPlane(request, currentOsd) ? currentOsd.fbId : 0;
            } else if (osdPlaneId != 0) {
                request.AddProp(osdPlaneId, osdProps.fbId, 0);
                request.AddProp(osdPlaneId, osdProps.crtcId, 0);
                osdFbId = 0;
            }
        }
    }

    // ALLOW_MODESET only for HDR and link-depth changes, which may retrain the link, and, once osdDeepNeedsModeset is
    // latched, for OSD transitions over P010. OSD repaints keep their data rate and stay on the flip path; the first
    // P010 frame under a shown OSD raises the load like an OSD enable. Connector changes carry osdDeepCommit as well,
    // so a GPU at its bandwidth ceiling gets suppressed instead of retrying forever.
    const bool enteringDeepWithOsd = deepScanout && !videoPlaneDeep && osdFbId != 0;
    const bool osdDeepCommit = enteringDeepWithOsd || (deepScanout && osdCommitted);
    const bool osdTransition = enteringDeepWithOsd || osdFbId != prevOsdFbId;
    const uint32_t commitFlags = (hdrStateChanged || (osdDeepCommit && osdTransition && osdDeepNeedsModeset))
                                     ? DRM_MODE_ATOMIC_ALLOW_MODESET
                                     : 0U;
    const bool success = CommitRequest(request, commitFlags, osdDeepCommit);
    if (success) {
        videoPlaneDeep = deepScanout;
        if (promoteVideoRect) {
            const cMutexLock lock(&videoRectMutex);
            videoRect = promoteRect;
        }
        if (hidden) [[unlikely]] {
            // Re-attaching must write the whole plane state again.
            constexpr uint64_t kCacheSentinel = ~uint64_t{0};
            lastVideoColorEncoding = lastVideoColorRange = kCacheSentinel;
            lastVideoSrcW = lastVideoSrcH = kCacheSentinel;
            lastVideoCrtcX = lastVideoCrtcY = lastVideoCrtcW = lastVideoCrtcH = kCacheSentinel;
        } else {
            lastVideoColorEncoding = stagedColorEncoding;
            lastVideoColorRange = videoProps.colorRangeLimited;
            lastVideoSrcW = stagedSrcW;
            lastVideoSrcH = stagedSrcH;
            lastVideoCrtcX = dstX;
            lastVideoCrtcY = dstY;
            lastVideoCrtcW = planeWidth;
            lastVideoCrtcH = planeHeight;
        }
        videoPlaneDetached.store(hidden, std::memory_order_release);
        if (osdCommitted) {
            // Only a landed commit clears osdDirty, and only for its own generation (see osdGen).
            const cMutexLock lock(&osdMutex);
            lastCommittedOsdFbId = osdFbId;
            if (osdGen == osdCommitGen) {
                osdDirty = osdHidden && currentOsd.fbId != 0; // a detached OSD returns once P010 ends
            }
            if (osdFbId != 0) {
                lastOsdPixelBlendMode = 1; // written by AppendOsdPlane()
            }
        }
    }

    // On success the kernel holds the new HDR blob and the previous one goes. On failure the new one goes and the
    // previous state returns, so the next frame retries.
    if (hdrStateChanged) {
        if (success) {
            if (staleHdrBlobId != 0) {
                if (drmModeDestroyPropertyBlob(drmFd, staleHdrBlobId) != 0) [[unlikely]] {
                    esyslog("vaapivideo/display: failed to free previous HDR blob: %s", std::strerror(errno));
                }
                staleHdrBlobId = 0;
            }
        } else {
            if (appliedHdrBlobId != 0 && drmModeDestroyPropertyBlob(drmFd, appliedHdrBlobId) != 0) [[unlikely]] {
                esyslog("vaapivideo/display: failed to free rejected HDR blob: %s", std::strerror(errno));
            }
            appliedHdrBlobId = prevHdrBlobId;
            staleHdrBlobId = 0;
            {
                const cMutexLock lock(&hdrStateMutex);
                appliedHdrState = prevHdrState;
                appliedLink = prevLink;
            }
        }
    }

    return success;
}

auto cVaapiDisplay::ResetPlaneStateCaches() -> void {
    constexpr uint64_t kCacheSentinel = ~uint64_t{0};
    lastOsdPixelBlendMode = kCacheSentinel;
    lastVideoColorEncoding = kCacheSentinel;
    lastVideoColorRange = kCacheSentinel;
    lastVideoSrcW = lastVideoSrcH = kCacheSentinel;
    lastVideoCrtcX = lastVideoCrtcY = lastVideoCrtcW = lastVideoCrtcH = kCacheSentinel;
}

// ============================================================================
// === PAGE FLIPS ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::DrainDrmEvents(int timeoutMs) -> bool {
    // Only the display thread may call this while Action() runs (see the DRM fd rule in the file header).
    if (drmFd < 0) [[unlikely]] {
        return false;
    }
    pollfd pfd{.fd = drmFd, .events = POLLIN, .revents = 0};
    const int ret = poll(&pfd, 1, timeoutMs);

    // After POLLERR/POLLHUP (device gone, TTY switch) drmHandleEvent would get a dead fd.
    if (ret <= 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 || (pfd.revents & POLLIN) == 0) {
        return false;
    }
    dispatchDisplay = this;
    const bool handled = drmHandleEvent(drmFd, &eventContext) == 0;
    dispatchDisplay = nullptr;
    return handled;
}

auto cVaapiDisplay::HandlePageFlipEvent([[maybe_unused]] int fd, [[maybe_unused]] unsigned int seq, unsigned int sec,
                                        unsigned int usec, void *data) -> void {
    // A late event of a commit the watchdog gave up on must not mark the newer frame shown.
    auto *display = dispatchDisplay;
    if (display && display->flipPending.load(std::memory_order_relaxed) &&
        std::bit_cast<uintptr_t>(data) == display->flipSerial) {
        display->scanoutPhaseUs.store((static_cast<int64_t>(sec) * 1'000'000) + usec, std::memory_order_relaxed);
        display->pendingBufferShown.store(true, std::memory_order_release);
        display->flipPendingSinceMs.store(0, std::memory_order_release);
        display->flipPending.store(false, std::memory_order_release);
    }
}

[[nodiscard]] auto cVaapiDisplay::WaitForPageFlip(int timeoutMs) -> bool {
    // The display thread drains even during a stream switch, as its flip gate runs ahead of its clearing check; never
    // drain the fd here (see the DRM fd rule in the file header). Best effort: a commit racing importMutex.Lock() can
    // leave a flip in flight.
    const cTimeMs timeout(timeoutMs);
    while (flipPending.load(std::memory_order_acquire) && !timeout.TimedOut()) {
        if (stopping.load(std::memory_order_relaxed) || !initialized.load(std::memory_order_relaxed)) {
            return true; // teardown: the result no longer matters
        }
        cCondWait::SleepMs(1);
    }
    return !flipPending.load(std::memory_order_acquire);
}
