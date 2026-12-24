// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file display.cpp
 * @brief DRM atomic-modeset display: VAAPI->PRIME import and page-flip pacing.
 *
 * Threading model:
 * - Producer (decoder): SubmitFrame() pushes onto pendingFrames under bufferMutex.
 * - Consumer (Action()): map -> commit -> drain page-flip event.
 * - Stream switch (main): BeginStreamSwitch() holds importMutex while the codec tears down.
 * - OSD (any thread): SetOsd() stages under osdMutex; the next commit carries it.
 *
 * Lock order: importMutex -> vaDriverMutex (frame import); importMutex -> bufferMutex ->
 * vaDriverMutex (releasing a DrmFramebuffer or clearing pendingFrames can drop the last
 * FilterGraphToken, whose deleter locks vaDriverMutex and nothing else). vaDriverMutex precedes
 * only the leaf mutexes {videoRectMutex, osdMutex, hdrStateMutex, modeRequestMutex}, since decoder
 * rebuilds query geometry, HDR state and target rate under it; the leaves have no outgoing edges, so
 * the graph stays acyclic. PresentBuffer() may run under bufferMutex; its leaf locks are never nested
 * with each other. A modeset commit takes the leaf HdmiModesetMutex() (common.h).
 *
 * DRM fd rule: the consumer thread is the ONLY drmHandleEvent dispatcher while Action() runs;
 * WaitForPageFlip() observes isFlipPending without touching the fd. A second reader permanently
 * halves the post-switch present cadence on i915/UHD.
 */

#include "display.h"
#include "caps.h"
#include "common.h"
#include "config.h"
#include "decoder.h"
#include "filter.h"

// POSIX
#include <sys/poll.h>

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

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
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>
}
#pragma GCC diagnostic pop

// DRM
#include <libdrm/drm.h>
#include <libdrm/drm_fourcc.h>
#include <libdrm/drm_mode.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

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

/// The display drmHandleEvent() dispatches for: it calls back on this thread, and user_data holds the commit serial.
thread_local cVaapiDisplay *dispatchDisplay{};

// --- Prerender queue ---
/// Decoder->display queue depth. Synced play keeps at most one frame (more would be lag the sync cannot see); the
/// rest serve freerun, no-clock and trick play, paced by SubmitFrame()'s blocking. Coupled to
/// DISPLAY_UNDERRUN_THRESHOLD_VSYNCS.
constexpr size_t DISPLAY_PRERENDER_CAPACITY = 8;

// --- Page flip ---
constexpr int DISPLAY_ATOMIC_FAILURE_LOG_INTERVAL_MS = 1000; ///< Commit-failure log rate limit (retry path ~200 Hz)
constexpr int DISPLAY_DRAIN_ITERATION_LIMIT = 10;            ///< Bound on the residual DRM event drain in Shutdown()
/// Every page-flip commit: nonblocking, with the event the display thread waits for.
constexpr uint32_t DISPLAY_PAGE_FLIP_COMMIT_FLAGS = DRM_MODE_PAGE_FLIP_EVENT | DRM_MODE_ATOMIC_NONBLOCK;
/// Stuck-flip watchdog: force-clear isFlipPending if the kernel swallows the page-flip event.
constexpr uint64_t DISPLAY_PAGE_FLIP_STUCK_MS = 200;
/// BeginStreamSwitch()'s flip wait: tolerates one missed flip. In VSyncs, as one flip takes 41.7 ms at 23.976 Hz.
constexpr uint32_t DISPLAY_PAGE_FLIP_TIMEOUT_VSYNCS = 2;

// --- Runtime mode change ---
/// RestoreDisplayMode() cadence: nothing signals the console taking the CRTC.
constexpr int DISPLAY_MODE_CHECK_INTERVAL_MS = 1000;
/// Watchdog on awaitingResizedFb: past it the video plane shows again even without an fb of the new size,
/// so a filter chain that never delivers that size cannot strand the screen on black.
constexpr uint64_t DISPLAY_MODE_RESIZE_WAIT_MS = 2000;

// --- Underrun / warmup-grace tracking (display consumer thread) ---
/// Gap beyond which a re-present streak counts as paused or stopped, not an underrun. A paused, radio or
/// suspended stream can leave lastFrameCommitMs hours old, and the recovery log would report a multi-hour
/// "queue refilled"; the trick, sync-sleep and pause hints cover the explicit holds, this is the catch-all.
constexpr uint64_t DISPLAY_UNDERRUN_IDLE_MAX_MS = 10000;
constexpr int DISPLAY_UNDERRUN_LOG_INTERVAL_MS = 2000; ///< Min interval between underrun-onset dsyslog lines.
/// Empty-VSync streak that trips an underrun log (thresholdMs = this * vsyncMs): the CAPACITY term matches
/// the queue's slack, +1 grants the decoder a grace VSync to catch up, +1 requires a sustained gap rather
/// than a transient. Revisit the +2 if DISPLAY_PRERENDER_CAPACITY changes: it does not scale linearly (a
/// 1-slot queue would want +3).
constexpr auto DISPLAY_UNDERRUN_THRESHOLD_VSYNCS = static_cast<unsigned>(DISPLAY_PRERENDER_CAPACITY + 2);
/// Min idle gap on a fresh commit that arms the warmup grace (does not gate the underrun log).
constexpr int DISPLAY_WARMUP_ACTIVE_WINDOW_MS = 500;
/// Post-idle grace suppressing underrun logs while the pipeline re-anchors after a resume.
constexpr int DISPLAY_WARMUP_GRACE_MS = 3000;

// --- Stream-start trace milestone (cVaapiDisplay::startTrace; see StreamStartTrace in common.h) ---
constexpr uint32_t TRACE_FIRST_COMMIT = 1U << 0; ///< First fresh frame committed to the CRTC after the switch

} // namespace

// ============================================================================
// === ATOMIC REQUEST ===
// ============================================================================

AtomicRequest::AtomicRequest() : request(drmModeAtomicAlloc()) {}

AtomicRequest::~AtomicRequest() noexcept {
    if (request) {
        drmModeAtomicFree(request);
    }
}

// ============================================================================
// === STAGING ===
// ============================================================================

auto AtomicRequest::AddProperty(uint32_t objId, uint32_t propId, uint64_t value) -> void {
    // Optional properties (zpos, blend mode, COLOR_RANGE on older kernels) have ID 0 when absent; skipping
    // them here spares every caller a per-driver branch.
    if (propId == 0) {
        return;
    }
    // A requested property that can't be staged poisons the request: a partial commit would
    // apply a torn plane state.
    if (!request) [[unlikely]] {
        failed = true;
        return;
    }
    if (drmModeAtomicAddProperty(request, objId, propId, value) >= 0) {
        propCount++;
    } else {
        failed = true;
    }
}

[[nodiscard]] auto AtomicRequest::GetHandle() const noexcept -> drmModeAtomicReq * { return request; }

[[nodiscard]] auto AtomicRequest::GetPropertyCount() const noexcept -> int { return propCount; }

[[nodiscard]] auto AtomicRequest::HasFailed() const noexcept -> bool { return failed; }

// ============================================================================
// === PLACEMENT HELPER ===
// ============================================================================

[[nodiscard]] auto FitVideoToRect(uint32_t srcWidth, uint32_t srcHeight, const cRect &rect) noexcept -> VideoPlacement {
    if (srcWidth == 0 || srcHeight == 0 || rect.Width() < 2 || rect.Height() < 2) [[unlikely]] {
        return {};
    }
    const auto rectW = static_cast<uint32_t>(rect.Width());
    const auto rectH = static_cast<uint32_t>(rect.Height());
    uint32_t w = 0;
    uint32_t h = 0;
    if (static_cast<uint64_t>(srcWidth) * rectH >= static_cast<uint64_t>(srcHeight) * rectW) {
        w = rectW;
        h = static_cast<uint32_t>(static_cast<uint64_t>(rectW) * srcHeight / srcWidth);
    } else {
        h = rectH;
        w = static_cast<uint32_t>(static_cast<uint64_t>(rectH) * srcWidth / srcHeight);
    }
    w = std::max(2U, w & ~1U);
    h = std::max(2U, h & ~1U);
    const int32_t cx = rect.X() + ((static_cast<int32_t>(rectW) - static_cast<int32_t>(w)) / 2);
    const int32_t cy = rect.Y() + ((static_cast<int32_t>(rectH) - static_cast<int32_t>(h)) / 2);
    return {.destX = static_cast<uint32_t>(std::max(0, cx) & ~1),
            .destY = static_cast<uint32_t>(std::max(0, cy) & ~1),
            .height = h,
            .width = w};
}

// ============================================================================
// === VAAPI DISPLAY ===
// ============================================================================

cVaapiDisplay::cVaapiDisplay()
    // Without a description cThread logs no start/end line, skips prctl(PR_SET_NAME), and its
    // "thread won't end" error names nothing.
    : cThread("vaapivideo/display"),
      // Only page_flip_handler (v1) is wired; null slots keep libdrm from dispatching unexpected
      // event types (vblank, sequence, page_flip2) to stale pointers.
      eventContext{.version = DRM_EVENT_CONTEXT_VERSION,
                   .vblank_handler = nullptr,
                   .page_flip_handler = HandlePageFlipEvent,
                   .page_flip_handler2 = nullptr,
                   .sequence_handler = nullptr} {
    dsyslog("vaapivideo/display: created");
}

cVaapiDisplay::~cVaapiDisplay() noexcept {
    dsyslog("vaapivideo/display: destroying (ready=%d)", initialized.load(std::memory_order_relaxed));
    Shutdown();
}

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::Initialize(int fileDescriptor, AVBufferRef *hwDevice, uint32_t crtcIdentifier,
                                             uint32_t connectorIdentifier, const drmModeModeInfo &displayMode) -> bool {
    // Rate from the timings, not the whole-Hz drmModeModeInfo::vrefresh, to match every other mode log line.
    dsyslog("vaapivideo/display: initializing %ux%u@%.3fHz", displayMode.hdisplay, displayMode.vdisplay,
            static_cast<double>(ModeRefreshMilliHz(displayMode)) / 1000.0);

    if (fileDescriptor < 0 || !hwDevice) [[unlikely]] {
        esyslog("vaapivideo/display: invalid parameters");
        return false;
    }

    if (initialized.load(std::memory_order_acquire)) [[unlikely]] {
        esyslog("vaapivideo/display: Initialize() called twice");
        return false;
    }

    // Wipe probe state from a failed prior attempt: BindDrmPlane assigns the video slot only
    // while videoPlaneId==0, so a stale ID would route NV12 to the OSD slot on retry.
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
        osdGeneration = 0;
        // Nothing is on screen on a fresh CRTC (ResetPlaneStateCaches() must not touch this field). A stale
        // id would make WaitForOsdHidden() block its full timeout on the first OSD destroyed after a re-attach.
        lastCommittedOsdFbId = 0;
    }

    drmFd = fileDescriptor;
    crtcId = crtcIdentifier;
    connectorId = connectorIdentifier;
    {
        const cMutexLock lock(&modeRequestMutex);
        activeMode = displayMode;
        modeRequest = displayMode;
        modeRequestRejected = false;
    }
    modeRequestPending.store(false, std::memory_order_release);
    modesetActive.store(false, std::memory_order_release);
    modeGeneration.store(0, std::memory_order_release);
    scanoutPhaseUs.store(0, std::memory_order_relaxed);
    geometryChanged.store(false, std::memory_order_release);
    awaitingResizedFb = false;
    resizeWaitSince = 0;
    PublishOutputGeometry(displayMode);
    // The first commit must rewrite every stateful property, whatever a prior session left in the kernel.
    ResetPlaneStateCaches();
    // Re-arm the OSD-over-P010 commit-path probe (see CommitRequest).
    osdDeepNeedsModeset = false;
    osdDeepSuppressed = false;
    videoPlaneDeep = false;
    // Re-arm lifecycle flags: Shutdown() leaves stopping/isClearing latched and hasExited set,
    // so a re-Initialize()'d consumer thread would otherwise exit immediately.
    hasExited.store(false, std::memory_order_release);
    isClearing.store(false, std::memory_order_release);
    isFlipPending.store(false, std::memory_order_release);
    flipPendingSinceMs.store(0, std::memory_order_release);
    stopping.store(false, std::memory_order_release);

    // Local guard until init succeeds: failure paths never set initialized, so Shutdown() -- the
    // usual owner of the unref -- would early-return and leak a member ref.
    std::unique_ptr<AVBufferRef, FreeAVBufferRef> hwDeviceGuard{av_buffer_ref(hwDevice)};
    if (!hwDeviceGuard) {
        esyslog("vaapivideo/display: failed to reference the VAAPI device");
        return false;
    }

    // Init order is load-bearing:
    //   1. LoadDrmProperties: every atomic commit needs CRTC/connector prop IDs.
    //   2. BindDrmPlane(NV12): mandatory; also records P010 and COLOR_ENCODING support for step 4.
    //   3. BindDrmPlane(ARGB): optional OSD plane; playback continues without it.
    //   4. ProbeHdrCapabilities: needs the video plane from step 2.
    //   5. ApplyDisplayMode: ALLOW_MODESET commit; also initializes SDR connector state.
    //   6. initialized=true + Start(): consumer thread must not run before step 5 completes.
    if (!LoadDrmProperties()) {
        esyslog("vaapivideo/display: failed to read the DRM properties");
        return false;
    }

    if (!BindDrmPlane(0, DRM_FORMAT_NV12)) {
        esyslog("vaapivideo/display: no video plane found");
        return false;
    }

    (void)BindDrmPlane(0, DRM_FORMAT_ARGB8888); // best-effort: no OSD plane -> no overlays, playback unaffected

    ProbeHdrCapabilities();

    // blankPlanes=false: nothing is attached yet, and properties for planes the kernel has never seen
    // only widen the surface for a rejected first commit. No log: ApplyDisplayMode() names the rejected
    // mode and the attach path reports the failure.
    if (!ApplyDisplayMode(displayMode, /*blankPlanes=*/false)) {
        return false;
    }

    hwDeviceRef = hwDeviceGuard.release();
    initialized.store(true, std::memory_order_release);
    Start();

    dsyslog("vaapivideo/display: initialized %ux%u@%.3fHz", GetOutputWidth(), GetOutputHeight(),
            static_cast<double>(GetOutputRefreshMilliHz()) / 1000.0);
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

    // isClearing before stopping: if reversed, the consumer could observe (stopping=false,
    // isClearing=false) and start one more import between the two stores.
    isClearing.store(true, std::memory_order_release);
    stopping.store(true, std::memory_order_release);

    // Force-clear isFlipPending: if the CRTC was disabled externally (display disconnect,
    // TTY switch), the page-flip event never arrives and the consumer would spin forever.
    isFlipPending.store(false, std::memory_order_release);

    frameSlotCond.Broadcast();
    Cancel(1);

    const cTimeMs timeout(500);
    while (!hasExited.load(std::memory_order_acquire) && !timeout.TimedOut()) {
        frameSlotCond.Broadcast();
        isFlipPending.store(false, std::memory_order_release);
        cCondWait::SleepMs(10);
    }

    if (!hasExited.load(std::memory_order_acquire)) {
        isyslog("vaapivideo/display: display thread still running after 500ms -- waiting longer");
        const cTimeMs timeout2(2000);
        while (!hasExited.load(std::memory_order_acquire) && !timeout2.TimedOut()) {
            frameSlotCond.Broadcast();
            isFlipPending.store(false, std::memory_order_release);
            cCondWait::SleepMs(50);
        }
    }

    if (!hasExited.load(std::memory_order_acquire)) {
        esyslog("vaapivideo/display: display thread did not exit -- its resources may leak");
    }

    // Drain residual page-flip events, which would otherwise stay pending on the fd for its next user.
    // Only once the consumer has exited: a wedged one may still be inside drmHandleEvent, and a second
    // concurrent reader is forbidden (see the file-header DRM fd rule).
    if (hasExited.load(std::memory_order_acquire)) {
        for (int i = 0; i < DISPLAY_DRAIN_ITERATION_LIMIT && DrainDrmEvents(0); ++i) {
        }
    } else {
        dsyslog("vaapivideo/display: residual DRM events left pending -- display thread still running");
    }

    // Blank planes, reset HDR state and deactivate the CRTC in one commit, so fbcon or the next DRM
    // client takes over a cleanly disabled CRTC without BT.2020, 10 bpc or 4:2:0 still set.
    if (drmFd >= 0) {
        AtomicRequest req;
        AppendSdrOutput(req, SelectLinkFormat(DeepLink::None, /*hdr=*/false, /*deepRequested=*/false));
        if (videoPlaneId != 0) {
            req.AddProperty(videoPlaneId, videoProps.fbId, 0);
            req.AddProperty(videoPlaneId, videoProps.crtcId, 0);
        }
        if (osdPlaneId != 0) {
            req.AddProperty(osdPlaneId, osdProps.fbId, 0);
            req.AddProperty(osdPlaneId, osdProps.crtcId, 0);
        }
        if (modesetProps.isValid) {
            req.AddProperty(crtcId, modesetProps.crtcActive, 0);
            req.AddProperty(crtcId, modesetProps.crtcModeId, 0);
            req.AddProperty(connectorId, modesetProps.connectorCrtcId, 0);
        }
        (void)CommitRequest(req, DRM_MODE_ATOMIC_ALLOW_MODESET);
    }

    {
        const cMutexLock lock(&bufferMutex);
        pendingFrames.clear();
        pendingDepth.store(0, std::memory_order_release);
        displayedBuffer = DrmFramebuffer{};
        pendingBuffer = DrmFramebuffer{};
    }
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
    if (pendingDestroyHdrBlobId != 0 && drmFd >= 0) {
        if (drmModeDestroyPropertyBlob(drmFd, pendingDestroyHdrBlobId) != 0) [[unlikely]] {
            esyslog("vaapivideo/display: failed to destroy pending HDR blob: %s", std::strerror(errno));
        }
        pendingDestroyHdrBlobId = 0;
    }
    // SDR baseline for a re-Initialize(). Under hdrStateMutex: SVDRP may still reach GetActiveHdrKind() /
    // SetHdrOutputState() while the destructor runs Shutdown().
    {
        const cMutexLock lock(&hdrStateMutex);
        appliedHdrState = {};
        stagedHdrState = {};
    }
}

// ============================================================================
// === FRAMES ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::EstimateNextPickDelay90k() const noexcept -> std::optional<int64_t> {
    const uint32_t milliHz = GetOutputRefreshMilliHz();
    const int64_t phaseUs = scanoutPhaseUs.load(std::memory_order_relaxed);
    if (phaseUs == 0 || milliHz == 0) [[unlikely]] {
        return std::nullopt;
    }
    const int64_t periodUs = 1'000'000'000LL / milliHz;
    const int64_t elapsedUs = std::max<int64_t>((static_cast<int64_t>(cTimeMs::Now()) * 1000) - std::abs(phaseUs), 0);
    // Unreserved, the pick is under way; reserved, it follows the coming flip (overdue once that vblank passed:
    // event in delivery). Older still, no picks run (clearing, mode change).
    const int64_t pickUs = phaseUs < 0 ? periodUs : 0;
    if (elapsedUs >= pickUs + periodUs) {
        return std::nullopt;
    }
    return std::max<int64_t>(pickUs - elapsedUs, 0) * PTS_TICKS_PER_MS / 1000;
}

[[nodiscard]] auto cVaapiDisplay::EstimateScanoutDelay90k() const noexcept -> int64_t {
    const uint32_t milliHz = GetOutputRefreshMilliHz();
    // One load: read apart, flip time and reservation can mismatch by a vblank.
    const int64_t phaseUs = scanoutPhaseUs.load(std::memory_order_relaxed);
    if (phaseUs == 0 || milliHz == 0) [[unlikely]] {
        return 0;
    }
    const int64_t periodUs = 1'000'000'000LL / milliHz;
    // cTimeMs truncates to ms: a flip this millisecond reads up to 1 ms ahead.
    const int64_t elapsedUs = (static_cast<int64_t>(cTimeMs::Now()) * 1000) - std::abs(phaseUs);
    if (std::abs(elapsedUs) >= periodUs) {
        return 0; // no flip within a period (start, pause, clearing): the grid may have moved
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

    // Clone under bufferMutex so the VA-surface ref outlives the unlock; the mutex covers only the ref
    // bump, never the GPU download. The token rides along: the download syncs the surface through the
    // producing VPP context, which a rebuild must not free mid-grab (see FilterGraphToken). Declared
    // before `source` so it is released after it.
    FilterGraphToken sourceGraphToken;
    std::unique_ptr<AVFrame, FreeAVFrame> source;
    {
        const cMutexLock lock(&bufferMutex);
        // A modeset blanks the planes and then drops both buffers: what they hold is no longer on screen.
        if (modesetActive.load(std::memory_order_acquire)) [[unlikely]] {
            dsyslog("vaapivideo/display: cannot grab -- mode change in progress");
            return nullptr;
        }
        // The frames still flow while the video window is off-screen, but none of them is on screen.
        if (videoPlaneDetached.load(std::memory_order_acquire)) [[unlikely]] {
            dsyslog("vaapivideo/display: cannot grab -- video window off-screen");
            return nullptr;
        }
        // pendingBuffer, the last committed frame, is on screen once its flip has landed (displayedBuffer
        // until then). Grabbing displayedBuffer after that would return the previous picture: for a still,
        // the black frame ahead of it.
        const DrmFramebuffer &onScreen =
            pendingBufferShown.load(std::memory_order_acquire) ? pendingBuffer : displayedBuffer;
        if (!onScreen.frame) [[unlikely]] {
            dsyslog("vaapivideo/display: cannot grab -- no frame on screen yet");
            return nullptr;
        }
        source.reset(av_frame_clone(onScreen.frame));
        sourceGraphToken = onScreen.graphToken;
        // With the frame: the connector's HDR state changes with the commit that stages the next one.
        hdrKind = GetActiveHdrKind();
    }

    std::unique_ptr<AVFrame, FreeAVFrame> dest{av_frame_alloc()};
    if (!source || !dest) [[unlikely]] {
        esyslog("vaapivideo/display: cannot grab -- out of memory");
        return nullptr;
    }

    // Serialize against VPP: a download racing filter execution on one VADisplay hangs the driver.
    const cMutexLock vaLock(&vaDriverMutex);
    if (const int ret = av_hwframe_transfer_data(dest.get(), source.get(), 0); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/display: av_hwframe_transfer_data failed for the grab: %s", AvErr(ret).data());
        return nullptr;
    }
    return dest;
}

[[nodiscard]] auto cVaapiDisplay::RefShownSurface(uint64_t lastSerial) -> ShownSurface {
    ShownSurface shown;
    if (!initialized.load(std::memory_order_acquire)) [[unlikely]] {
        return shown;
    }
    // pendingBuffer, not the landed flip: it is on screen by the next VSync, and the LEDs lag the TV anyway. After a
    // stream switch the old last picture stays up until a commit that may never come (stop, radio); lastFrameCommitMs
    // is 0 then, unlike during a pause.
    const cMutexLock lock(&bufferMutex);
    if (isClearing.load(std::memory_order_acquire) || lastFrameCommitMs.load(std::memory_order_acquire) == 0 ||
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
    // Relaxed pre-checks; bufferMutex below provides the ordering. Two independent gates that can overlap:
    // isClearing (BeginStreamSwitch()) and modesetActive (PerformDisplayModeChange()); each owner clears its own.
    if (!frame || !initialized.load(std::memory_order_relaxed) || isClearing.load(std::memory_order_relaxed) ||
        modesetActive.load(std::memory_order_relaxed)) [[unlikely]] {
        return false;
    }

    const cMutexLock lock(&bufferMutex);

    // VSync-paced backpressure.
    if (pendingFrames.size() >= DISPLAY_PRERENDER_CAPACITY) {
        if (timeoutMs == 0) {
            return false;
        }

        // Per-slice gate and initialized checks keep an unbounded wait (timeoutMs < 0) from outliving a stream
        // switch, modeset or shutdown.
        const cTimeMs deadline(timeoutMs > 0 ? timeoutMs : 0);
        while (pendingFrames.size() >= DISPLAY_PRERENDER_CAPACITY && initialized.load(std::memory_order_relaxed)) {
            if (isClearing.load(std::memory_order_relaxed) || modesetActive.load(std::memory_order_relaxed)) {
                return false;
            }
            if (timeoutMs > 0 && deadline.TimedOut()) {
                break;
            }
            frameSlotCond.TimedWait(bufferMutex, 10);
        }

        if (pendingFrames.size() >= DISPLAY_PRERENDER_CAPACITY) [[unlikely]] {
            return false;
        }
    }

    // Re-check under bufferMutex: every teardown path sets its flag before taking bufferMutex to drop the
    // queue, so either the flag is visible here or the clear sweeps this push. No stale frame survives
    // into the new stream or mode.
    if (!initialized.load(std::memory_order_relaxed) || isClearing.load(std::memory_order_relaxed) ||
        modesetActive.load(std::memory_order_relaxed)) [[unlikely]] {
        return false;
    }

    pendingFrames.push_back(std::move(frame));
    pendingDepth.store(pendingFrames.size(), std::memory_order_release);
    frameSlotCond.Broadcast(); // an idle display thread waits on this for its first frame
    return true;
}

// ============================================================================
// === STREAM SWITCH ===
// ============================================================================

auto cVaapiDisplay::ArmStartTrace(uint64_t epochMs) noexcept -> void { startTrace.Arm(epochMs, TRACE_FIRST_COMMIT); }

auto cVaapiDisplay::BeginStreamSwitch() -> void {
    // Order matters: gate the consumer, drop the queue (unblocks submitters), let the consumer drain the
    // in-flight flip, then hold importMutex for codec teardown. Both fbs stay alive: the last frame stays up.
    isClearing.store(true, std::memory_order_release);
    {
        const cMutexLock lock(&bufferMutex);
        pendingFrames.clear();
        pendingDepth.store(0, std::memory_order_release);
        frameSlotCond.Broadcast();
    }
    // Best-effort (see WaitForPageFlip()): on timeout the old buffers stay alive and the consumer keeps
    // owning event dispatch; only the drain is unconfirmed.
    const uint32_t refreshMilliHz = std::max(outputRefreshMilliHz.load(std::memory_order_acquire), 1U);
    const auto flipTimeoutMs =
        static_cast<int>(((DISPLAY_PAGE_FLIP_TIMEOUT_VSYNCS * 1'000'000U) + refreshMilliHz - 1) / refreshMilliHz);
    if (!WaitForPageFlip(flipTimeoutMs)) [[unlikely]] {
        esyslog("vaapivideo/display: page flip still pending at the stream switch -- timed out");
    }
    importMutex.Lock();
    // Reset under importMutex so an in-flight fresh commit cannot republish a pre-switch timestamp.
    lastFrameCommitMs.store(0, std::memory_order_release);
    firstPicture.store((firstPicture.load(std::memory_order_relaxed) | 1) + 1, std::memory_order_release);
}

auto cVaapiDisplay::DisarmStartTrace() noexcept -> void { startTrace.Disarm(); }

auto cVaapiDisplay::EndStreamSwitch() -> void {
    // Unlock first, then clear isClearing: the consumer re-checks it under importMutex, so it can't see
    // "false" mid-teardown.
    importMutex.Unlock();
    isClearing.store(false, std::memory_order_release);
}

// ============================================================================
// === DISPLAY MODE ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::GetActiveMode() const -> drmModeModeInfo {
    const cMutexLock lock(&modeRequestMutex);
    return activeMode;
}

[[nodiscard]] auto cVaapiDisplay::GetRequestedMode() const -> drmModeModeInfo {
    const cMutexLock lock(&modeRequestMutex);
    return modeRequest;
}

[[nodiscard]] auto cVaapiDisplay::GetTargetRefreshMilliHz() const noexcept -> uint32_t {
    // The latest request, so the decoder paces for it at once: a graph built for the outgoing rate during the
    // modeset (fps=50 for a 24p file) drops frames on the new mode. Derived under the lock: a separately
    // published rate could be overwritten by a finished modeset while a newer request is still queued.
    const cMutexLock lock(&modeRequestMutex);
    const uint32_t rateMilliHz = ModeRefreshMilliHz(modeRequestRejected ? activeMode : modeRequest);
    return rateMilliHz > 0 ? rateMilliHz : CONFIG_DISPLAY_REFRESH_DEFAULT_HZ * 1000U;
}

auto cVaapiDisplay::RequestDisplayMode(const drmModeModeInfo &mode) -> void {
    if (!initialized.load(std::memory_order_acquire) || mode.hdisplay == 0 || mode.vdisplay == 0) [[unlikely]] {
        return;
    }
    const cMutexLock lock(&modeRequestMutex);
    // A repeat of the latest request changes nothing: it is queued, programmed, or was rejected and would be
    // rejected again.
    if (IsSameOutputMode(modeRequest, mode)) {
        return;
    }
    modeRequest = mode;
    modeRequestRejected = false;
    modeRequestPending.store(true, std::memory_order_release);
}

// ============================================================================
// === OUTPUT PROPERTIES ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::GetAspectRatio() const noexcept -> double {
    // Raster shape times pixel aspect, NOT width/height: an anamorphic CEA timing (720x576 flagged
    // 16:9) is shown 42% wider than its raster. Derived rather than stored so there is one fewer
    // atomic to keep coherent with the geometry across a mode change.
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
    const int outW = static_cast<int>(GetOutputWidth());
    const int outH = static_cast<int>(GetOutputHeight());
    if (rect.IsEmpty() || outW < 2 || outH < 2) {
        return false;
    }
    return !rect.Intersects(cRect(0, 0, outW, outH));
}

[[nodiscard]] auto cVaapiDisplay::NormalizeVideoRect(const cRect &rect) const -> cRect {
    const int outW = static_cast<int>(GetOutputWidth());
    const int outH = static_cast<int>(GetOutputHeight());
    // Guard invalid modes; std::clamp() with lo > hi is UB.
    if (outW < 2 || outH < 2) [[unlikely]] {
        return cRect::Null;
    }
    if (rect.IsEmpty()) {
        return {0, 0, outW, outH};
    }
    // 2-px alignment: NV12/P010 chroma is 4:2:0 (same constraint for 8- and 10-bit).
    const int x = std::clamp(rect.X(), 0, outW - 2) & ~1;
    const int y = std::clamp(rect.Y(), 0, outH - 2) & ~1;
    const int w = std::clamp(rect.Width() & ~1, 2, (outW - x) & ~1);
    const int h = std::clamp(rect.Height() & ~1, 2, (outH - y) & ~1);
    return {x, y, w, h};
}

[[nodiscard]] auto cVaapiDisplay::SetVideoRect(const cRect &rect) -> bool {
    // A window with nothing on screen hides the video. Clamping it would leave a 2x2 sliver at the edge, and
    // the rects keep the last visible window so coming back costs no VPP rebuild either.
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
    // Stage the target only; PresentBuffer() promotes videoRect once an fb of the new size arrives, so
    // old-sized jitterBuf frames keep painting at the old rect during the VPP rebuild (no underrun, no crop).
    bool dimsChanged = false;
    bool wasHidden = false;
    {
        const cMutexLock lock(&videoRectMutex);
        dimsChanged = normalized.Width() != targetVideoRect.Width() || normalized.Height() != targetVideoRect.Height();
        targetVideoRect = normalized;
        wasHidden = std::exchange(videoHidden, false);
    }
    if (wasHidden) {
        dsyslog("vaapivideo/display: video window back on screen");
    }
    return dimsChanged;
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
        dsyslog("vaapivideo/display: OSD hide (conditional) -- fbId=%u", fbId);
        currentOsd = {};
        osdDirty = true;
        ++osdGeneration;
    }
}

[[nodiscard]] auto cVaapiDisplay::GetActiveOsdFbId() const noexcept -> uint32_t {
    // What KMS scans out, not the staged currentOsd.fbId.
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
        dsyslog("vaapivideo/display: OSD show -- fbId=%u pos=(%d,%d) size=%ux%u", osd.fbId, osd.x, osd.y, osd.width,
                osd.height);
    } else if (hiding) {
        dsyslog("vaapivideo/display: OSD hide -- fbId=%u", currentOsd.fbId);
    }

    // Dirty even for an unchanged (fbId, geometry): VDR may repaint the same dumb buffer in place, and the
    // FBC/PSR compression caches are invalidated only when a commit touches the plane.
    currentOsd = osd;
    osdDirty = true;
    ++osdGeneration;
}

auto cVaapiDisplay::WaitForOsdHidden(uint32_t fbId) -> void {
    // lastCommittedOsdFbId is the fbId of the last landed OSD commit, so an fbId that never reached the
    // kernel returns at once.
    if (fbId == 0 || !initialized.load(std::memory_order_relaxed)) {
        return;
    }
    constexpr int kTimeoutMs = 500;
    const cTimeMs deadline(kTimeoutMs);
    while (!deadline.TimedOut()) {
        {
            const cMutexLock lock(&osdMutex);
            if (lastCommittedOsdFbId != fbId) {
                return;
            }
        }
        cCondWait::SleepMs(5);
    }
    esyslog("vaapivideo/display: OSD fbId=%u still shown after %dms -- timed out", fbId, kTimeoutMs);
}

// ============================================================================
// === HDR AND 10-BIT OUTPUT ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::CanDriveHdrPlane() const noexcept -> bool { return displayCaps.CanDriveHdrPlane(); }

[[nodiscard]] auto cVaapiDisplay::GetActiveHdrKind() const noexcept -> StreamHdrKind {
    const cMutexLock lock(&hdrStateMutex);
    return appliedHdrState.kind;
}

auto cVaapiDisplay::SetDeepColorLink(bool enable) -> void {
    const cMutexLock lock(&hdrStateMutex);
    deepColorLinkRequested = enable;
}

auto cVaapiDisplay::SetHdrOutputState(const HdrStreamInfo &info) -> void {
    // The lock keeps the display thread from reading a torn mastering / content-light struct.
    const cMutexLock lock(&hdrStateMutex);
    stagedHdrState = info;
}

[[nodiscard]] auto cVaapiDisplay::SupportsDeepColorOutput() const -> bool {
    const cMutexLock lock(&hdrStateMutex);
    return displayCaps.CanDriveDeepPlane() && (activeDeepLink != DeepLink::None || displayCaps.linkDithers);
}

[[nodiscard]] auto cVaapiDisplay::SupportsHdrPassthrough(StreamHdrKind kind) const noexcept -> bool {
    // DisplayCaps::SupportsHdrKind() reports Sdr as supported whenever the plane is drivable; Sdr needs no
    // passthrough, so it is answered here.
    if (kind == StreamHdrKind::Sdr) {
        return false;
    }
    return displayCaps.SupportsHdrKind(kind);
}

// ============================================================================
// === cThread OVERRIDES ===
// ============================================================================

auto cVaapiDisplay::Action() -> void {
    // Queue-underrun tracker: elapsed time of consecutive empty VSyncs during active playback, never
    // vsyncCount * nominal vsyncMs (counts lie when the loop is preempted or flip events arrive late).
    // The warmup grace suppresses spurious counts after a stream switch or cold start while the filter
    // graph and audio anchor.
    /// Baseline of the current gap; 0 = anchor on the next re-present. Reset on commit and on every
    /// deliberate hold, so a hold does not surface its duration as a fake underrun.
    uint64_t gapStartMs = 0;
    uint64_t peakGapMs = 0;       ///< Peak duration of the current gap; reset on commit.
    unsigned emptyVSyncTotal = 0; ///< Cumulative empty-VSync count since the display thread started.
    // cTimeMs(0) starts timed out: the first underrun log fires undelayed, and there is no warmup grace
    // until the first fresh commit arms it (lastFrameCommitMs == 0 keeps the counter off until then).
    cTimeMs underrunLogCooldown(0);
    cTimeMs warmupGraceUntil(0);

    while (!stopping.load(std::memory_order_relaxed) && initialized.load(std::memory_order_relaxed)) {
        // Re-derived every iteration: a runtime mode change moves the refresh rate under this thread.
        const auto refreshHz = GetOutputRefreshHz();
        const auto vsyncMs = refreshHz > 0 ? 1000U / refreshHz : 20U;
        const uint64_t thresholdMs = uint64_t{DISPLAY_UNDERRUN_THRESHOLD_VSYNCS} * vsyncMs;

        // Non-blocking drain so isFlipPending is up to date for the gate below.
        while (DrainDrmEvents(0)) {
        }

        // VSync gate: no new flip until the previous one's event has arrived (the 5 ms poll avoids
        // busy-spinning). On the first plane attach over HDMI the kernel occasionally swallows the event
        // (link renegotiation, sink probe failure); after DISPLAY_PAGE_FLIP_STUCK_MS force-clear it.
        if (isFlipPending.load(std::memory_order_relaxed)) {
            (void)DrainDrmEvents(5);
            const uint64_t since = flipPendingSinceMs.load(std::memory_order_acquire);
            if (since != 0 && cTimeMs::Now() - since > DISPLAY_PAGE_FLIP_STUCK_MS &&
                isFlipPending.load(std::memory_order_relaxed)) {
                esyslog("vaapivideo/display: page-flip event missing after %llums -- forcing recovery",
                        static_cast<unsigned long long>(cTimeMs::Now() - since));
                flipPendingSinceMs.store(0, std::memory_order_release);
                isFlipPending.store(false, std::memory_order_release);
                // The kernel accepted the commit, so the flip happens; only its event was lost. Without this a
                // grab of a still (typically that first attach) would return the frame before it.
                pendingBufferShown.store(true, std::memory_order_release);
            }
            continue;
        }
        // Past the gate the last commit has flipped (or its event was given up on): whatever was
        // popped is on screen. Cleared before the pop below may set it again for the next frame.
        frameInFlight.store(false, std::memory_order_release);

        // Runtime mode change and RestoreDisplayMode(), serviced here only: this thread owns every DRM commit
        // and event, so the inline ALLOW_MODESET needs no extra lock and cannot stall the VDR main loop. After
        // the flip gate, so the previous flip has completed before the CRTC is reprogrammed.
        if (modeRequestPending.load(std::memory_order_acquire)) [[unlikely]] {
            PerformDisplayModeChange();
            gapStartMs = 0;
            peakGapMs = 0;
            warmupGraceUntil.Set(DISPLAY_WARMUP_GRACE_MS);
            continue;
        }
        if (modeCheckTimer.TimedOut()) [[unlikely]] {
            modeCheckTimer.Set(DISPLAY_MODE_CHECK_INTERVAL_MS);
            if (RestoreDisplayMode()) {
                gapStartMs = 0;
                peakGapMs = 0;
                warmupGraceUntil.Set(DISPLAY_WARMUP_GRACE_MS);
                continue;
            }
        }

        // Yield importMutex to BeginStreamSwitch(). The counter reset keeps post-switch pre-roll re-presents
        // from logging and makes the next counted re-present re-anchor instead of measuring the switch.
        if (isClearing.load(std::memory_order_relaxed)) {
            gapStartMs = 0;
            peakGapMs = 0;
            cCondWait::SleepMs(5);
            continue;
        }

        // Trick hold, sync-correction sleep and pause re-present deliberately. Reset both counters so the
        // hold's duration doesn't surface as a fake underrun the moment it ends.
        const bool inTrick = trickActive.load(std::memory_order_relaxed);
        const bool inSyncSleep = syncSleeping.load(std::memory_order_relaxed);
        const bool inPause = devicePaused.load(std::memory_order_relaxed);
        if (inTrick || inSyncSleep || inPause) {
            gapStartMs = 0;
            peakGapMs = 0;
        }

        // importMutex spans both map AND commit: releasing between them lets BeginStreamSwitch()
        // free the codec while a pointer to its surface is still held.
        bool frameCommitted = false;
        {
            const cMutexLock importLock(&importMutex);

            // Re-check: isClearing may have been set since the unlocked check above.
            if (!isClearing.load(std::memory_order_acquire) && !stopping.load(std::memory_order_acquire) &&
                initialized.load(std::memory_order_acquire)) {
                std::unique_ptr<VaapiFrame> frameToShow;
                {
                    const cMutexLock lock(&bufferMutex);
                    // Under bufferMutex with the pick: a frame queued after it waits for the vblank after next.
                    if (const int64_t phaseUs = scanoutPhaseUs.load(std::memory_order_relaxed); phaseUs > 0) {
                        scanoutPhaseUs.store(-phaseUs, std::memory_order_relaxed);
                    }
                    if (!pendingFrames.empty()) {
                        frameToShow = std::move(pendingFrames.front());
                        pendingFrames.pop_front();
                        // In flight before the depth drops: an EOS poll between the two must not read 0.
                        frameInFlight.store(true, std::memory_order_release);
                        pendingDepth.store(pendingFrames.size(), std::memory_order_release);
                        frameSlotCond.Broadcast();
                    }
                }

                if (frameToShow && !isClearing.load(std::memory_order_acquire)) {
                    const bool syntheticFrame = frameToShow->synthetic;
                    DrmFramebuffer newFb = MapVaapiFrame(std::move(frameToShow));

                    // MapVaapiFrame is slow (PRIME export + GEM import + AddFB2): re-check before committing.
                    if (newFb.IsValid() && !isClearing.load(std::memory_order_acquire)) {
                        const cMutexLock lock(&bufferMutex);
                        if (PresentBuffer(newFb)) {
                            // The chain advances only on success: releasing an fb the CRTC still scans
                            // is a kernel use-after-free.
                            displayedBuffer = std::move(pendingBuffer);
                            pendingBuffer = std::move(newFb);
                            pendingSynthetic = syntheticFrame;
                            ++commitSerial;
                            // A synchronous commit (OSD over HDR) is on screen already and sends no event.
                            pendingBufferShown.store(!isFlipPending.load(std::memory_order_acquire),
                                                     std::memory_order_release);
                            // Arm the warmup grace when the decoder resumes from idle: after a stream switch
                            // (prevCommitMs == 0) or a gap over DISPLAY_WARMUP_ACTIVE_WINDOW_MS, which covers
                            // transitions without BeginStreamSwitch() (track switch, post-trick re-anchor).
                            // Under importMutex, so the store cannot land after a racing BeginStreamSwitch()
                            // has reset it.
                            const uint64_t prevCommitMs = lastFrameCommitMs.load(std::memory_order_relaxed);
                            const uint64_t nowMs = cTimeMs::Now();
                            if (prevCommitMs == 0 || nowMs - prevCommitMs > DISPLAY_WARMUP_ACTIVE_WINDOW_MS) {
                                warmupGraceUntil.Set(DISPLAY_WARMUP_GRACE_MS);
                            }
                            lastFrameCommitMs.store(nowMs, std::memory_order_release);
                            // The new stream's first picture is on its way (the flip lands next VSync). A painted
                            // notice or black frame is not that picture: it leaves the milestone armed.
                            if (!syntheticFrame) {
                                // Not while the video plane is detached: that commit shows nothing.
                                if (const uint64_t state = firstPicture.load(std::memory_order_relaxed);
                                    (state & 1) == 0 && !videoPlaneDetached.load(std::memory_order_relaxed)) {
                                    firstPicture.store(state | 1, std::memory_order_release);
                                }
                                if (const int64_t traceMs = startTrace.Fire(TRACE_FIRST_COMMIT); traceMs >= 0)
                                    [[unlikely]] {
                                    tsyslog("vaapivideo/display: trace +%lldms first frame committed to CRTC (%ux%u)",
                                            static_cast<long long>(traceMs), pendingBuffer.width, pendingBuffer.height);
                                }
                            }
                            // Recovery log: the onset fires at the threshold; the peak is the gap's real length.
                            if (peakGapMs >= thresholdMs) {
                                dsyslog("vaapivideo/display: queue refilled after %llums; total=%u",
                                        static_cast<unsigned long long>(peakGapMs), emptyVSyncTotal);
                            }
                            gapStartMs = 0;
                            peakGapMs = 0;
                            frameCommitted = true;
                        }
                    }
                }
            }
        }

        // No new frame: re-present the previous buffer to keep flip cadence + OSD updates alive.
        if (!frameCommitted && !isClearing.load(std::memory_order_relaxed)) {
            bool didPresent = false;
            bool haveVideoBuffer = false;
            bool holdingSynthetic = false;
            {
                const cMutexLock lock(&bufferMutex);
                haveVideoBuffer = pendingBuffer.IsValid();
                holdingSynthetic = pendingSynthetic;
                if (haveVideoBuffer) {
                    // Failure falls through to the 5 ms wait below: an immediate retry would busy-spin
                    // while the kernel keeps rejecting the plane state.
                    didPresent = PresentBuffer(pendingBuffer);
                }
            }
            // No framebuffer for the OSD to ride on (after a mode change, or on an audio-only stream):
            // without this the staged overlay, typically the menu the user is looking at, never shows.
            if (!haveVideoBuffer) {
                (void)CommitOsdOnly();
            }
            // bufferMutex is released before the tracking below, and the wait releases it while blocked:
            // pthread mutexes are not FIFO, and holding it across a sleep starves SubmitFrame() and delays
            // the first picture by seconds.
            if (didPresent) {
                // Count only when the decoder was active and past warmup grace. Gaps anchor on gapStartMs
                // (first re-present), not lastFrameCommitMs, so a deliberate hold doesn't surface its own
                // duration as a fake underrun. Past DISPLAY_UNDERRUN_IDLE_MAX_MS stop accumulating.
                const uint64_t nowMs = cTimeMs::Now();
                const uint64_t lastCommitMs = lastFrameCommitMs.load(std::memory_order_acquire);
                // A painted frame (a still picture, a notice) is held on purpose: no decoder queue to run dry.
                if (!holdingSynthetic && !inTrick && !inSyncSleep && !inPause && lastCommitMs != 0 &&
                    warmupGraceUntil.TimedOut()) {
                    if (gapStartMs == 0) {
                        gapStartMs = nowMs; // anchor: first re-present of the current gap
                    }
                    const uint64_t currentGapMs = nowMs - gapStartMs;
                    if (currentGapMs < DISPLAY_UNDERRUN_IDLE_MAX_MS) {
                        ++emptyVSyncTotal;
                        peakGapMs = std::max(peakGapMs, currentGapMs);
                        if (currentGapMs >= thresholdMs && underrunLogCooldown.TimedOut()) {
                            dsyslog("vaapivideo/display: queue empty %llums; total=%u",
                                    static_cast<unsigned long long>(currentGapMs), emptyVSyncTotal);
                            underrunLogCooldown.Set(DISPLAY_UNDERRUN_LOG_INTERVAL_MS);
                        }
                    } else {
                        // Paused or stopped, not an underrun: clear the peak so the recovery log stays
                        // silent on resume. gapStartMs stays put, or every iteration would re-anchor.
                        peakGapMs = 0;
                    }
                } else {
                    gapStartMs = 0;
                    peakGapMs = 0;
                }
            } else {
                // Nothing presented (no fb yet, or the commit failed): the next vblank is free again, unless an
                // OSD-only commit took it.
                if (!isFlipPending.load(std::memory_order_relaxed)) {
                    scanoutPhaseUs.store(std::abs(scanoutPhaseUs.load(std::memory_order_relaxed)),
                                         std::memory_order_relaxed);
                }
                // Wait up to 5 ms for SubmitFrame()'s broadcast rather than sleeping blind, so a first picture is
                // not held back.
                const cMutexLock lock(&bufferMutex);
                if (pendingFrames.empty() && !stopping.load(std::memory_order_acquire)) {
                    frameSlotCond.TimedWait(bufferMutex, 5);
                }
            }
        }
    }

    hasExited.store(true, std::memory_order_release);
}

// ============================================================================
// === DRM FRAMEBUFFER ===
// ============================================================================

cVaapiDisplay::DrmFramebuffer::DrmFramebuffer(DrmFramebuffer &&other) noexcept
    : deep(other.deep), drmFd(other.drmFd), fbId(other.fbId), frame(other.frame), gemHandle(other.gemHandle),
      graphToken(std::move(other.graphToken)), height(other.height), modifier(other.modifier), width(other.width) {
    other.drmFd = -1; // prevents double-release in moved-from destructor
    other.fbId = 0;
    other.gemHandle = 0;
    other.frame = nullptr;
}

cVaapiDisplay::DrmFramebuffer::~DrmFramebuffer() noexcept {
    // (1) The AVFrame drops the VA surface ref behind the DMA-BUF; (2) drmModeRmFB stops scanout and drops
    // the kernel DMA-BUF ref; (3) GEM_CLOSE frees the imported BO; reversing (1)/(2) makes the next
    // scanout read freed GPU memory. (4) graphToken goes with the members after this body: the VPP graph
    // must outlive the surface it rendered into (see FilterGraphToken).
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
        graphToken = std::move(other.graphToken); // after our releases above: old token may free its graph
        height = other.height;
        modifier = other.modifier;
        width = other.width;
        other.drmFd = -1;
        other.fbId = 0;
        other.gemHandle = 0;
        other.frame = nullptr;
    }
    return *this;
}

// ============================================================================
// === DRM SETUP ===
// ============================================================================

namespace {

/// Read a DRM device cap, 0 if unsupported (for the one-time init diagnostic).
[[nodiscard]] auto GetDrmCap(int drmFd, uint64_t cap) noexcept -> uint64_t {
    uint64_t value = 0;
    return drmGetCap(drmFd, cap, &value) == 0 ? value : uint64_t{0};
}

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
    // The match becomes the video plane while that is unbound, else the OSD plane. Format support comes
    // from the IN_FORMATS blob: the legacy plane->formats array carries no modifiers, and VAAPI surfaces
    // are always tiled.
    auto planeRes = std::unique_ptr<drmModePlaneRes, decltype(&drmModeFreePlaneResources)>(
        drmModeGetPlaneResources(drmFd), drmModeFreePlaneResources);
    auto res =
        std::unique_ptr<drmModeRes, decltype(&drmModeFreeResources)>(drmModeGetResources(drmFd), drmModeFreeResources);

    if (!planeRes || !res) {
        return false;
    }

    // possible_crtcs is a position bitmask into res->crtcs[], not a CRTC object-ID bitmask.
    int crtcIndex = -1;
    for (int i = 0; i < res->count_crtcs; ++i) {
        if (res->crtcs[i] == crtcId) {
            crtcIndex = i;
            break;
        }
    }
    if (crtcIndex < 0) {
        return false;
    }

    // A fourcc is four little-endian ASCII bytes: print "NV12", not 0x3231564e.
    dsyslog("vaapivideo/display: searching for plane index %d (format %c%c%c%c)", planeIndex,
            static_cast<char>(format & 0xFFU), static_cast<char>((format >> 8U) & 0xFFU),
            static_cast<char>((format >> 16U) & 0xFFU), static_cast<char>((format >> 24U) & 0xFFU));

    // For the NV12 video plane prefer an HDR-capable plane (P010 + both COLOR_ENCODING enums): some GPUs
    // list an SDR-only plane first, and taking it would silently disable HDR. The first SDR-only plane
    // is the fallback.
    const bool preferHdrCapable = (videoPlaneId == 0 && planeIndex == 0 && format == DRM_FORMAT_NV12);
    int found = 0;
    uint32_t fallbackPlaneId = 0;
    uint32_t fallbackPlaneType = DRM_PLANE_TYPE_OVERLAY;
    DrmPlaneProps fallbackProps{};
    for (uint32_t i = 0; i < planeRes->count_planes; ++i) {
        auto plane = std::unique_ptr<drmModePlane, decltype(&drmModeFreePlane)>(
            drmModeGetPlane(drmFd, planeRes->planes[i]), drmModeFreePlane);
        if (!plane) {
            continue;
        }

        // OSD pass: skip the claimed video plane.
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

        // One sweep collects format support, plane type and every atomic prop ID needed later.
        bool hasFormatSupport = false;
        uint32_t planeType = DRM_PLANE_TYPE_OVERLAY;
        DrmPlaneProps tempProps{};

        for (uint32_t j = 0; j < planeProps->count_props; ++j) {
            auto prop = std::unique_ptr<drmModePropertyRes, decltype(&drmModeFreeProperty)>(
                drmModeGetProperty(drmFd, planeProps->props[j]), drmModeFreeProperty);
            if (!prop) {
                continue;
            }

            const char *name = prop->name;

            // IN_FORMATS lists the (format, modifier) pairs the plane accepts. Record P010 support in the
            // same pass, sparing ProbeHdrCapabilities a re-parse. Matching the fourcc suffices: KMS
            // validates the modifier at commit time.
            if (!hasFormatSupport && std::strcmp(name, "IN_FORMATS") == 0) {
                const auto blobId = static_cast<uint32_t>(planeProps->prop_values[j]);
                if (blobId != 0) {
                    auto blob = std::unique_ptr<drmModePropertyBlobRes, decltype(&drmModeFreePropertyBlob)>(
                        drmModeGetPropertyBlob(drmFd, blobId), drmModeFreePropertyBlob);
                    if (blob && blob->data && blob->length >= sizeof(drm_format_modifier_blob)) {
                        const auto *modBlob = static_cast<const drm_format_modifier_blob *>(blob->data);
                        const auto *base = static_cast<const uint8_t *>(blob->data);
                        // formats_offset is a byte offset to the uint32_t format[] array (DRM ABI). Bound it
                        // to [header end, blob length] so a buggy blob can't cause an OOB read or alias header
                        // fields as fourccs; memcpy because a malformed offset may be unaligned.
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
                                    tempProps.supportsP010 = true;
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
                tempProps.type = planeType;
            } else if (std::strcmp(name, "CRTC_ID") == 0) {
                tempProps.crtcId = prop->prop_id;
            } else if (std::strcmp(name, "FB_ID") == 0) {
                tempProps.fbId = prop->prop_id;
            } else if (std::strcmp(name, "SRC_X") == 0) {
                tempProps.srcX = prop->prop_id;
            } else if (std::strcmp(name, "SRC_Y") == 0) {
                tempProps.srcY = prop->prop_id;
            } else if (std::strcmp(name, "SRC_W") == 0) {
                tempProps.srcW = prop->prop_id;
            } else if (std::strcmp(name, "SRC_H") == 0) {
                tempProps.srcH = prop->prop_id;
            } else if (std::strcmp(name, "CRTC_X") == 0) {
                tempProps.crtcX = prop->prop_id;
            } else if (std::strcmp(name, "CRTC_Y") == 0) {
                tempProps.crtcY = prop->prop_id;
            } else if (std::strcmp(name, "CRTC_W") == 0) {
                tempProps.crtcW = prop->prop_id;
            } else if (std::strcmp(name, "CRTC_H") == 0) {
                tempProps.crtcH = prop->prop_id;
            } else if (std::strcmp(name, "zpos") == 0) {
                tempProps.zpos = prop->prop_id;
            } else if (std::strcmp(name, "pixel blend mode") == 0) {
                tempProps.pixelBlendMode = prop->prop_id;
            } else if (std::strcmp(name, "COLOR_ENCODING") == 0) {
                tempProps.colorEncoding = prop->prop_id;
                for (int e = 0; e < prop->count_enums; ++e) {
                    const char *enumName = prop->enums[e].name;
                    if (std::strcmp(enumName, "ITU-R BT.709 YCbCr") == 0) {
                        tempProps.colorEncodingBt709 = prop->enums[e].value;
                        tempProps.colorEncodingBt709Valid = true;
                    } else if (std::strcmp(enumName, "ITU-R BT.2020 YCbCr") == 0) {
                        tempProps.colorEncodingBt2020 = prop->enums[e].value;
                        tempProps.colorEncodingBt2020Valid = true;
                    }
                }
                dsyslog("vaapivideo/display: plane %u COLOR_ENCODING prop=%u bt709=%lu(%s) bt2020=%lu(%s)",
                        plane->plane_id, tempProps.colorEncoding, (unsigned long)tempProps.colorEncodingBt709,
                        tempProps.colorEncodingBt709Valid ? "yes" : "no", (unsigned long)tempProps.colorEncodingBt2020,
                        tempProps.colorEncodingBt2020Valid ? "yes" : "no");
            } else if (std::strcmp(name, "COLOR_RANGE") == 0) {
                tempProps.colorRange = prop->prop_id;
                for (int e = 0; e < prop->count_enums; ++e) {
                    if (std::strcmp(prop->enums[e].name, "YCbCr limited range") == 0) {
                        tempProps.colorRangeLimited = prop->enums[e].value;
                        tempProps.colorRangeValid = true;
                        break;
                    }
                }
                dsyslog("vaapivideo/display: plane %u COLOR_RANGE prop=%u limited_value=%lu found=%d", plane->plane_id,
                        tempProps.colorRange, (unsigned long)tempProps.colorRangeLimited, tempProps.colorRangeValid);
            }
        }

        if (!hasFormatSupport) {
            continue;
        }

        if (planeType == DRM_PLANE_TYPE_CURSOR) {
            dsyslog("vaapivideo/display: skipping cursor plane %u", plane->plane_id);
            continue;
        }

        // amdgpu keeps no CRTC on without its primary plane, so P010 on an overlay must not lure the video away
        // (Raven Ridge, whose overlays claim it wrongly on kernels 6.3 to 6.5).
        if (isAmdgpu && preferHdrCapable && planeType != DRM_PLANE_TYPE_PRIMARY) {
            continue;
        }

        if (tempProps.fbId == 0 || tempProps.crtcId == 0 || tempProps.srcX == 0 || tempProps.srcY == 0 ||
            tempProps.srcW == 0 || tempProps.srcH == 0 || tempProps.crtcX == 0 || tempProps.crtcY == 0 ||
            tempProps.crtcW == 0 || tempProps.crtcH == 0) {
            dsyslog("vaapivideo/display: plane %u lacks required atomic properties -- skipped", plane->plane_id);
            continue;
        }

        dsyslog("vaapivideo/display: candidate plane %u type=%s (match #%d, want #%d)", plane->plane_id,
                PlaneTypeName(planeType), found, planeIndex);

        if (preferHdrCapable) {
            const bool hdrCapable =
                tempProps.supportsP010 && tempProps.colorEncodingBt709Valid && tempProps.colorEncodingBt2020Valid;
            if (!hdrCapable) {
                if (fallbackPlaneId == 0) {
                    fallbackPlaneId = plane->plane_id;
                    fallbackPlaneType = planeType;
                    fallbackProps = tempProps;
                }
                continue;
            }
        } else if (found != planeIndex) {
            found++;
            continue;
        }

        const uint32_t planeId = plane->plane_id;
        const bool isVideo = (videoPlaneId == 0);
        DrmPlaneProps &props = isVideo ? videoProps : osdProps;
        props = tempProps;

        if (isVideo) {
            videoPlaneId = planeId;
            dsyslog("vaapivideo/display: video plane %u type=%s", videoPlaneId, PlaneTypeName(props.type));
        } else {
            osdPlaneId = planeId;
            dsyslog("vaapivideo/display: OSD plane %u type=%s zpos=%s", osdPlaneId, PlaneTypeName(props.type),
                    props.zpos ? "yes" : "no");
        }
        // *Found: the enum value was located (the probe lines above print the values).
        dsyslog("vaapivideo/display: plane %u props: fbId=%u crtcId=%u srcX/Y/W/H=%u/%u/%u/%u "
                "crtcX/Y/W/H=%u/%u/%u/%u zpos=%u blend=%u colorEncoding=%u(bt709Found=%d,bt2020Found=%d) "
                "colorRange=%u(limitedFound=%d) supportsP010=%d",
                planeId, props.fbId, props.crtcId, props.srcX, props.srcY, props.srcW, props.srcH, props.crtcX,
                props.crtcY, props.crtcW, props.crtcH, props.zpos, props.pixelBlendMode, props.colorEncoding,
                props.colorEncodingBt709Valid ? 1 : 0, props.colorEncodingBt2020Valid ? 1 : 0, props.colorRange,
                props.colorRangeValid ? 1 : 0, props.supportsP010 ? 1 : 0);
        return true;
    }

    if (fallbackPlaneId != 0) {
        videoPlaneId = fallbackPlaneId;
        videoProps = fallbackProps;
        isyslog("vaapivideo/display: video plane %u type=%s -- no HDR-capable plane, HDR unavailable", videoPlaneId,
                PlaneTypeName(fallbackPlaneType));
        return true;
    }

    esyslog("vaapivideo/display: no suitable plane for index %d format 0x%08x", planeIndex, format);
    return false;
}

[[nodiscard]] auto cVaapiDisplay::LoadDrmProperties() -> bool {
    // UNIVERSAL_PLANES also exposes primary and cursor planes (by default only overlays); ATOMIC enables the
    // atomic uAPI used everywhere below. Both are per-fd opt-ins, no-ops when already set.
    (void)drmSetClientCap(drmFd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1);
    (void)drmSetClientCap(drmFd, DRM_CLIENT_CAP_ATOMIC, 1);

    // Log the driver and the caps that shape atomic-commit behavior, so every field syslog carries them.
    if (drmVersionPtr v = drmGetVersion(drmFd); v != nullptr) {
        isAmdgpu = v->name != nullptr && std::strcmp(v->name, "amdgpu") == 0;
        dsyslog("vaapivideo/display: DRM driver=%.*s %d.%d.%d caps: addfb2_modifiers=%lu async_flip=%lu "
                "vblank_event=%lu prime=%lu dumb=%lu",
                v->name_len, v->name ? v->name : "?", v->version_major, v->version_minor, v->version_patchlevel,
                static_cast<unsigned long>(GetDrmCap(drmFd, DRM_CAP_ADDFB2_MODIFIERS)),
                static_cast<unsigned long>(GetDrmCap(drmFd, DRM_CAP_ASYNC_PAGE_FLIP)),
                static_cast<unsigned long>(GetDrmCap(drmFd, DRM_CAP_CRTC_IN_VBLANK_EVENT)),
                static_cast<unsigned long>(GetDrmCap(drmFd, DRM_CAP_PRIME)),
                static_cast<unsigned long>(GetDrmCap(drmFd, DRM_CAP_DUMB_BUFFER)));
        drmFreeVersion(v);
    }

    // CRTC ACTIVE / MODE_ID and the color tables: every modeset commit needs them.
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

    // Connector CRTC_ID: needed to bind/unbind the connector during enable/disable.
    auto connProps = std::unique_ptr<drmModeObjectProperties, decltype(&drmModeFreeObjectProperties)>(
        drmModeObjectGetProperties(drmFd, connectorId, DRM_MODE_OBJECT_CONNECTOR), drmModeFreeObjectProperties);

    if (connProps) {
        for (uint32_t i = 0; i < connProps->count_props; ++i) {
            auto prop = std::unique_ptr<drmModePropertyRes, decltype(&drmModeFreeProperty)>(
                drmModeGetProperty(drmFd, connProps->props[i]), drmModeFreeProperty);
            if (!prop) {
                continue;
            }
            if (std::strcmp(prop->name, "CRTC_ID") == 0) {
                modesetProps.connectorCrtcId = prop->prop_id;
            }
        }
    }

    modesetProps.isValid =
        (modesetProps.crtcActive != 0 && modesetProps.crtcModeId != 0 && modesetProps.connectorCrtcId != 0);
    return modesetProps.isValid;
}

auto cVaapiDisplay::ProbeHdrCapabilities() -> void {
    // The DRM I/O lives here because hdrProps belongs to cVaapiDisplay; the pure EDID parse is
    // ParseEdidSinkCaps() (caps.cpp). Clear first: a re-probe must not inherit bits from the previous sink.
    hdrProps = HdrConnectorProps{};
    displayCaps = DisplayCaps{};

    auto connProps = std::unique_ptr<drmModeObjectProperties, decltype(&drmModeFreeObjectProperties)>(
        drmModeObjectGetProperties(drmFd, connectorId, DRM_MODE_OBJECT_CONNECTOR), drmModeFreeObjectProperties);

    std::vector<uint8_t> edidBlob;
    bool haveBt2020Ycc = false;
    bool haveDefault = false;
    if (connProps) {
        for (uint32_t i = 0; i < connProps->count_props; ++i) {
            auto prop = std::unique_ptr<drmModePropertyRes, decltype(&drmModeFreeProperty)>(
                drmModeGetProperty(drmFd, connProps->props[i]), drmModeFreeProperty);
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
                        haveBt2020Ycc = true;
                    } else if (std::strcmp(prop->enums[e].name, "Default") == 0) {
                        hdrProps.colorspaceDefault = prop->enums[e].value;
                        haveDefault = true;
                    }
                }
                // BT2020_YCC equal to Default would make SDR and HDR commits indistinguishable.
                hdrProps.colorspaceValid =
                    haveBt2020Ycc && haveDefault && hdrProps.colorspaceBt2020Ycc != hdrProps.colorspaceDefault;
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
                // Range [min, max]: both bounds are required, or clamp(10, 0, 0) would yield a rejected 0 bpc.
                hdrProps.maxBpc = prop->prop_id;
                hdrProps.maxBpcMin = prop->values[0];
                hdrProps.maxBpcMax = prop->values[1];
            } else if (std::strcmp(name, "EDID") == 0) {
                const auto blobId = static_cast<uint32_t>(connProps->prop_values[i]);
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
    // P010 and COLOR_ENCODING flags come from BindDrmPlane(NV12).
    displayCaps.planeSupportsP010 = (videoPlaneId != 0) && videoProps.supportsP010;
    displayCaps.planeColorEncodingBt709 = videoProps.colorEncodingBt709Valid;
    displayCaps.planeColorEncodingBt2020 = videoProps.colorEncodingBt2020Valid;
    displayCaps.hasHdrOutputMetadata = (hdrProps.hdrOutputMetadata != 0);
    displayCaps.hasColorspaceEnum = hdrProps.colorspaceValid;
    displayCaps.colorspaceBt2020Ycc = hdrProps.colorspaceValid; // distinct from Default (validated above)
    displayCaps.hasMaxBpc = (hdrProps.maxBpc != 0);
    displayCaps.hasYuv420Format = (hdrProps.colorFormat != 0);
    displayCaps.maxBpcSupported = static_cast<uint8_t>(std::clamp<uint64_t>(hdrProps.maxBpcMax, 8U, 16U));
    // No property tells: amdgpu's output stage dithers to the link depth, i915 does so only at 6 bpc.
    displayCaps.linkDithers = isAmdgpu;

    const auto yesNo = [](bool value) -> const char * { return value ? "yes" : "no"; };
    isyslog("vaapivideo/display: HDR caps -- connector: metadata=%s colorspace=%s max_bpc=%s[%lu..%lu] yuv420=%s "
            "dither=%s; sink: pq=%s hlg=%s bt2020rgb=%s bt2020ycc=%s deepcolor30=%s deepcolor30_420=%s tmds=%uMHz; "
            "plane: p010=%s bt2020enc=%s",
            yesNo(displayCaps.hasHdrOutputMetadata), yesNo(displayCaps.hasColorspaceEnum), yesNo(displayCaps.hasMaxBpc),
            static_cast<unsigned long>(hdrProps.maxBpcMin), static_cast<unsigned long>(hdrProps.maxBpcMax),
            yesNo(displayCaps.hasYuv420Format), yesNo(displayCaps.linkDithers), yesNo(displayCaps.sinkHdr10Pq),
            yesNo(displayCaps.sinkHlg), yesNo(displayCaps.sinkBt2020Rgb), yesNo(displayCaps.sinkBt2020Ycc),
            yesNo(displayCaps.sinkDeepColor30), yesNo(displayCaps.sinkDeepColor30Yuv420),
            displayCaps.sinkMaxTmdsKhz / 1000U, yesNo(displayCaps.planeSupportsP010),
            yesNo(displayCaps.planeColorEncodingBt2020));
}

// ============================================================================
// === MODE SETTING ===
// ============================================================================

auto cVaapiDisplay::AppendLinkFormat(AtomicRequest &req, const LinkFormat &link) const -> void {
    // AUTO is written too: it clears a format the previous client left.
    req.AddProperty(connectorId, hdrProps.colorFormat,
                    link.yuv420 ? hdrProps.colorFormatYuv420 : hdrProps.colorFormatAuto);
    req.AddProperty(connectorId, hdrProps.maxBpc, link.bpc);
}

auto cVaapiDisplay::AppendModeset(AtomicRequest &req, uint32_t blobId, bool blankPlanes) const -> void {
    if (videoPlaneId != 0 && (blankPlanes || blankFb.IsValid())) {
        AppendVideoBlank(req);
    }
    if (osdPlaneId != 0 && blankPlanes) {
        req.AddProperty(osdPlaneId, osdProps.fbId, 0);
        req.AddProperty(osdPlaneId, osdProps.crtcId, 0);
    }
    req.AddProperty(crtcId, modesetProps.crtcActive, 1);
    req.AddProperty(crtcId, modesetProps.crtcModeId, blobId);
    req.AddProperty(connectorId, modesetProps.connectorCrtcId, crtcId);
    // The console or boot splash leaves its 256-entry gamma table on the CRTC. Even a linear one ruins video:
    // amdgpu then decodes sRGB ahead of the YUV matrix (green picture), i915 cuts 10 bits to its 8-bit palette.
    req.AddProperty(crtcId, modesetProps.crtcCtm, 0);
    req.AddProperty(crtcId, modesetProps.crtcDegammaLut, 0);
    req.AddProperty(crtcId, modesetProps.crtcGammaLut, 0);
}

auto cVaapiDisplay::AppendSdrOutput(AtomicRequest &req, const LinkFormat &link) const -> void {
    req.AddProperty(connectorId, hdrProps.hdrOutputMetadata, 0);
    if (hdrProps.colorspaceValid) {
        req.AddProperty(connectorId, hdrProps.colorspace, hdrProps.colorspaceDefault);
    }
    AppendLinkFormat(req, link);
}

auto cVaapiDisplay::AppendVideoBlank(AtomicRequest &req) const -> void {
    req.AddProperty(videoPlaneId, videoProps.fbId, blankFb.fbId);
    req.AddProperty(videoPlaneId, videoProps.crtcId, blankFb.IsValid() ? crtcId : 0);
    if (!blankFb.IsValid()) {
        return;
    }
    req.AddProperty(videoPlaneId, videoProps.srcX, 0);
    req.AddProperty(videoPlaneId, videoProps.srcY, 0);
    req.AddProperty(videoPlaneId, videoProps.srcW, static_cast<uint64_t>(blankFb.width) << 16);
    req.AddProperty(videoPlaneId, videoProps.srcH, static_cast<uint64_t>(blankFb.height) << 16);
    req.AddProperty(videoPlaneId, videoProps.crtcX, 0);
    req.AddProperty(videoPlaneId, videoProps.crtcY, 0);
    req.AddProperty(videoPlaneId, videoProps.crtcW, blankFb.width);
    req.AddProperty(videoPlaneId, videoProps.crtcH, blankFb.height);
}

namespace {

/// Log text for how a mode carries 10 bpc; @p dithered when a 10-bit plane still helps an 8 bpc link.
[[nodiscard]] auto DeepLinkLabel(DeepLink link, bool dithered) noexcept -> const char * {
    switch (link) {
        case DeepLink::Rgb:
            return "RGB";
        case DeepLink::Yuv420:
            return "YCbCr 4:2:0";
        case DeepLink::None:
            break;
    }
    return dithered ? "none, dithered to 8 bits" : "none, 8 bits";
}

} // namespace

[[nodiscard]] auto cVaapiDisplay::ApplyDisplayMode(const drmModeModeInfo &mode, bool blankPlanes) -> bool {
    const double rateHz = static_cast<double>(ModeRefreshMilliHz(mode)) / 1000.0;

    // The mode is a property blob, freed by hand. The old one stays alive across the commit: the kernel
    // references it while ACTIVE=1, and it is the fallback if the new mode is rejected. It is freed once
    // the new blob is live; a rejected new blob is freed at once.
    const uint32_t previousBlobId = modeBlobId;
    uint32_t newBlobId = 0;
    if (drmModeCreatePropertyBlob(drmFd, &mode, sizeof(mode), &newBlobId) < 0) {
        esyslog("vaapivideo/display: failed to create mode blob for %ux%u@%.3fHz: %s", mode.hdisplay, mode.vdisplay,
                rateHz, std::strerror(errno));
        return false;
    }

    // The old fb must outlive the commit: RmFB switches off a plane that still shows it.
    DrmFramebuffer previousBlankFb;
    const bool resizeBlankFb =
        isAmdgpu && (!blankFb.IsValid() || blankFb.width != mode.hdisplay || blankFb.height != mode.vdisplay);
    if (resizeBlankFb) {
        previousBlankFb = std::exchange(blankFb, CreateBlankFb(mode.hdisplay, mode.vdisplay));
    }

    // The EDID allows 4:2:0 in some modes only: ask the kernel, with the request the modeset below makes.
    DeepLink deepLink = displayCaps.SelectDeepLink(mode.clock);
    if (deepLink == DeepLink::Yuv420) {
        AtomicRequest test;
        AppendModeset(test, newBlobId, blankPlanes);
        AppendSdrOutput(test, SelectLinkFormat(deepLink, /*hdr=*/false, /*deepRequested=*/true));
        if (test.HasFailed() ||
            drmModeAtomicCommit(drmFd, test.GetHandle(), DRM_MODE_ATOMIC_TEST_ONLY | DRM_MODE_ATOMIC_ALLOW_MODESET,
                                nullptr) != 0) {
            dsyslog("vaapivideo/display: 4:2:0 link rejected at %ux%u@%.3fHz: %s", mode.hdisplay, mode.vdisplay, rateHz,
                    std::strerror(errno));
            deepLink = DeepLink::None;
        }
    }

    AtomicRequest req;
    // On a runtime switch the attached fbs are sized for the outgoing mode, and a plane larger than the
    // incoming CRTC makes the kernel reject the whole request (EINVAL).
    AppendModeset(req, newBlobId, blankPlanes);
    // SDR baseline in this same commit, clearing what a previous client left. A second ALLOW_MODESET would retrain the
    // HDMI link again, and an AVR locked onto an IEC61937 bitstream then plays it as PCM noise; hence also the 10-bit
    // setting's depth right away.
    bool deepRequested = false;
    {
        const cMutexLock lock(&hdrStateMutex);
        deepRequested = deepColorLinkRequested;
    }
    const LinkFormat sdrLink = SelectLinkFormat(deepLink, /*hdr=*/false, deepRequested);
    AppendSdrOutput(req, sdrLink);

    if (!CommitRequest(req, DRM_MODE_ATOMIC_ALLOW_MODESET)) {
        esyslog("vaapivideo/display: driver rejected mode %ux%u@%.3fHz", mode.hdisplay, mode.vdisplay, rateHz);
        // Drop only the rejected blob; the previous one is still referenced by the live CRTC.
        if (drmModeDestroyPropertyBlob(drmFd, newBlobId) != 0) [[unlikely]] {
            esyslog("vaapivideo/display: failed to destroy rejected mode blob: %s", std::strerror(errno));
        }
        if (resizeBlankFb) {
            blankFb = std::move(previousBlankFb);
        }
        return false;
    }

    modeBlobId = newBlobId;
    foreignModeBlobId.reset(); // freed blob IDs are reused: the next takeover may bring it back
    if (previousBlobId != 0 && drmModeDestroyPropertyBlob(drmFd, previousBlobId) != 0) [[unlikely]] {
        esyslog("vaapivideo/display: failed to destroy previous mode blob: %s", std::strerror(errno));
    }

    {
        const cMutexLock lock(&modeRequestMutex);
        activeMode = mode;
    }
    // Applied = Sdr, so AppendHdrOutputState() skips the write for an SDR first frame (staged == applied):
    // its flip stays off the ALLOW_MODESET path and cannot retrain an AVR during IEC61937 lock-in.
    {
        const cMutexLock lock(&hdrStateMutex);
        appliedHdrState = HdrStreamInfo{};
        appliedLink = sdrLink;
        activeDeepLink = deepLink;
    }
    isyslog("vaapivideo/display: 10-bit link at %ux%u@%.3fHz -- %s", mode.hdisplay, mode.vdisplay, rateHz,
            DeepLinkLabel(deepLink, displayCaps.linkDithers));
    // The commit wrote HDR_OUTPUT_METADATA=0, so the kernel dropped its infoframe blob reference: destroy
    // the blobs, as merely zeroing the ids would leak one per mode change during HDR playback.
    for (uint32_t *blobId : {&appliedHdrBlobId, &pendingDestroyHdrBlobId}) {
        if (*blobId != 0) {
            if (drmModeDestroyPropertyBlob(drmFd, *blobId) != 0) [[unlikely]] {
                esyslog("vaapivideo/display: failed to destroy HDR blob on mode change: %s", std::strerror(errno));
            }
            *blobId = 0;
        }
    }
    // Fresh CDCLK headroom: re-probe so a smaller P010 mode isn't needlessly forced onto sync commits.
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

auto cVaapiDisplay::PerformDisplayModeChange() -> void {
    drmModeModeInfo wanted{};
    bool alreadyActive = false;
    {
        // Take the request and clear the flag under the lock RequestDisplayMode() publishes under:
        // clearing it afterward would swallow a request that landed in between.
        const cMutexLock lock(&modeRequestMutex);
        wanted = modeRequest;
        alreadyActive = IsSameOutputMode(wanted, activeMode);
        // Gate the producer so nothing sized for the outgoing mode queues up. Not isClearing: a modeset
        // finishing inside a stream switch would clear a gate it never armed and let pre-switch frames through.
        // Set first, so IsModeChangePending() sees no gap.
        modesetActive.store(!alreadyActive, std::memory_order_release);
        modeRequestPending.store(false, std::memory_order_release);
    }
    // A request back to the programmed mode (canceling one still queued): skipping the commit spares the
    // sink a pointless link retrain. The canceled request may already have set the rate of a VPP build
    // (GetTargetRefreshMilliHz()), so have the decoder rebuild for the programmed one.
    if (alreadyActive) {
        geometryChanged.store(true, std::memory_order_release);
        return;
    }

    scanoutPhaseUs.store(0, std::memory_order_relaxed); // the old mode's vblank grid is void
    {
        const cMutexLock lock(&bufferMutex);
        pendingFrames.clear();
        pendingDepth.store(0, std::memory_order_release);
        frameSlotCond.Broadcast();
    }

    const bool applied = ApplyDisplayMode(wanted, /*blankPlanes=*/true);
    // The blank commit cleared what the caches describe; after a rejected one the reset merely makes the
    // next commit rewrite the full plane state.
    ResetPlaneStateCaches();

    if (applied) {
        // Only now that the commit detached them: releasing an fb (drmModeRmFB) switches off a plane still
        // scanning it, so a rejected mode would blank the picture it keeps. And before Action() loops on:
        // its re-present must not commit an fb sized for the old mode.
        {
            const cMutexLock lock(&bufferMutex);
            displayedBuffer = DrmFramebuffer{};
            pendingBuffer = DrmFramebuffer{};
        }
        PublishOutputGeometry(wanted);
        // The commit detached the OSD plane: record it, or WaitForOsdHidden() stalls an OSD destructor for
        // its full 500 ms on a stale fbId. currentOsd is kept and re-armed, so a skin that never repaints
        // gets its overlay back, clipped to the new mode.
        {
            const cMutexLock lock(&osdMutex);
            lastCommittedOsdFbId = 0;
            osdDirty = true;
            ++osdGeneration;
        }
        awaitingResizedFb = true;
        resizeWaitSince = cTimeMs::Now();
        // Last: the decoder rebuilds off this edge and must see the new geometry when it does.
        geometryChanged.store(true, std::memory_order_release);
        modeGeneration.fetch_add(1, std::memory_order_acq_rel);
        isyslog("vaapivideo/display: mode changed to %ux%u@%.3fHz%s", GetOutputWidth(), GetOutputHeight(),
                static_cast<double>(GetOutputRefreshMilliHz()) / 1000.0, Stereo3dLabel(wanted.flags));
    } else {
        // An atomic commit is all-or-nothing: the old mode and the old OSD fb are still in place, so
        // lastCommittedOsdFbId stays. No retry, as a rejected mode is rejected again; ApplyDisplayMode()
        // already named it, so report only the consequence.
        esyslog("vaapivideo/display: keeping the current mode %ux%u@%.3fHz", GetOutputWidth(), GetOutputHeight(),
                static_cast<double>(GetOutputRefreshMilliHz()) / 1000.0);
        // The decoder may have built its graph for the rejected rate (GetTargetRefreshMilliHz()): point it
        // back at the active one and rebuild, or a 24p file runs without its fps filter on 50 Hz. Unless a
        // newer request is queued: its rate is the one to build for.
        {
            const cMutexLock lock(&modeRequestMutex);
            if (!modeRequestPending.load(std::memory_order_relaxed)) {
                modeRequestRejected = true;
            }
        }
        geometryChanged.store(true, std::memory_order_release);
    }

    modesetActive.store(false, std::memory_order_release);
}

auto cVaapiDisplay::PublishOutputGeometry(const drmModeModeInfo &mode) -> void {
    const uint64_t previousGeometry = outputGeometry.load(std::memory_order_acquire);
    const auto previousWidth = static_cast<uint32_t>(previousGeometry >> 32);
    const auto previousHeight = static_cast<uint32_t>(previousGeometry & 0xFFFFFFFFULL);

    // Pixel aspect before the geometry, modeGeneration (bumped by the caller) after both. Store order alone
    // cannot make the pair coherent for a reader that loads one before and one after, so GetOsdSize()
    // brackets its reads with the generation and retries; this order makes that bracket sufficient.
    const AspectRatio pixelAspect = ModePixelAspectRatio(mode);
    outputPixelAspect.store((static_cast<uint64_t>(pixelAspect.num) << 32) | static_cast<uint64_t>(pixelAspect.den),
                            std::memory_order_release);
    outputGeometry.store((static_cast<uint64_t>(mode.hdisplay) << 32) | static_cast<uint64_t>(mode.vdisplay),
                         std::memory_order_release);
    // A degenerate mode (no clock / zero totals) yields 0. The 50 Hz fallback is the DVB baseline and is
    // coupled to the framerate fallback in cVideoFilterChain::Build() (filter.cpp): changing one without
    // the other desyncs the A/V controllers.
    const uint32_t rateMilliHz = ModeRefreshMilliHz(mode);
    outputRefreshMilliHz.store(rateMilliHz > 0 ? rateMilliHz : 50000U, std::memory_order_release);

    const cRect fullRect(0, 0, static_cast<int>(mode.hdisplay), static_cast<int>(mode.vdisplay));
    const cMutexLock lock(&videoRectMutex);
    // A skin (e.g. skindesigner) may hold a scaled video window via ScaleVideo(), of which the device keeps
    // no copy: resetting to full-screen would destroy its layout for good. Map the rects proportionally
    // into the new mode; only a full-screen rect (or an unknown old size) becomes full-screen.
    const auto remap = [&](const cRect &rect) -> cRect {
        if (previousWidth == 0 || previousHeight == 0) {
            return fullRect;
        }
        if (rect.X() == 0 && rect.Y() == 0 && rect.Width() == static_cast<int>(previousWidth) &&
            rect.Height() == static_cast<int>(previousHeight)) {
            return fullRect;
        }
        const auto scale = [](int value, uint32_t from, uint32_t to) -> int {
            return static_cast<int>((static_cast<int64_t>(value) * to) / from);
        };
        return NormalizeVideoRect(
            {scale(rect.X(), previousWidth, mode.hdisplay), scale(rect.Y(), previousHeight, mode.vdisplay),
             scale(rect.Width(), previousWidth, mode.hdisplay), scale(rect.Height(), previousHeight, mode.vdisplay)});
    };
    videoRect = remap(videoRect);
    targetVideoRect = remap(targetVideoRect);
}

[[nodiscard]] auto cVaapiDisplay::RestoreDisplayMode() -> bool {
    // fbcon restores its mode by force, DRM master or not, when the foreground VT returns to text mode: it takes
    // every plane and swaps our blob (kept only for a byte-identical mode) or disables the CRTC. Flips that still
    // fit keep landing, so nothing else brings our mode back before the next mode change.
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

    // Our own blob, still held by this fd. fbcon leaves the connector alone, so HDR and link depth stay out of
    // the commit (no second retrain). Planes blanked: the console's fb may not fit our mode.
    AtomicRequest req;
    AppendModeset(req, modeBlobId, /*blankPlanes=*/true);
    atomicFailureLogCooldown.Set(0); // one try per foreign mode: always log its cause
    const bool restored = CommitRequest(req, DRM_MODE_ATOMIC_ALLOW_MODESET);
    // Either way fbcon took every plane: the next commit rewrites them all.
    ResetPlaneStateCaches();
    {
        const cMutexLock lock(&osdMutex);
        lastCommittedOsdFbId = 0;
        osdDirty = true;
        ++osdGeneration;
    }
    drmModeModeInfo mode{};
    {
        const cMutexLock lock(&modeRequestMutex);
        mode = activeMode;
    }
    const double rateHz = static_cast<double>(ModeRefreshMilliHz(mode)) / 1000.0;
    if (!restored) {
        foreignModeBlobId = liveBlobId; // or this would retry every second
        esyslog("vaapivideo/display: cannot restore %ux%u@%.3fHz%s after another DRM client set a mode -- not retried "
                "until the mode changes",
                mode.hdisplay, mode.vdisplay, rateHz, Stereo3dLabel(mode.flags));
        return false;
    }
    foreignModeBlobId.reset(); // see ApplyDisplayMode()
    videoPlaneDetached.store(true, std::memory_order_release);
    isyslog("vaapivideo/display: another DRM client set a mode -- restored %ux%u@%.3fHz%s", mode.hdisplay,
            mode.vdisplay, rateHz, Stereo3dLabel(mode.flags));
    return true;
}

[[nodiscard]] auto cVaapiDisplay::SelectLinkFormat(DeepLink deepLink, bool hdr, bool deepRequested) const noexcept
    -> LinkFormat {
    // HDR always asks for 10, as the driver lowers it where needed; SDR only where it fits, to save a retrain. The
    // clamp serves HDR-only displays with a minimum above 8.
    const bool deep = hdr || (deepRequested && deepLink != DeepLink::None);
    // The driver signals BT.2020 in the link's format, so over 4:2:0 this sink would get one it does not list.
    const bool rgbOnly = hdr && displayCaps.sinkBt2020Rgb && !displayCaps.sinkBt2020Ycc;
    return {.bpc = hdrProps.maxBpc != 0 ? std::clamp<uint64_t>(deep ? 10U : 8U, hdrProps.maxBpcMin, hdrProps.maxBpcMax)
                                        : 0,
            .yuv420 = deep && !rgbOnly && deepLink == DeepLink::Yuv420};
}

// ============================================================================
// === PRESENTATION ===
// ============================================================================

namespace {

// HDMI EOTF codes per CTA-861.3 / HDMI 2.0a.
constexpr uint8_t HDMI_EOTF_SMPTE_ST_2084 = 2; ///< HDR10 (PQ)
constexpr uint8_t HDMI_EOTF_ARIB_STD_B67 = 3;  ///< HLG

/// Round @p d to uint16_t, clamped to [0, 0xFFFF]; NaN and non-positive values give 0.
[[nodiscard]] auto RoundU16(double d) noexcept -> uint16_t {
    if (!(d > 0.0)) { // covers NaN too
        return 0;
    }
    if (d >= 65535.0) {
        return 0xFFFF;
    }
    return static_cast<uint16_t>(std::lround(d));
}

/// Convert an AVRational in [0, 1] range to the unsigned 16-bit EDID/HDMI primary
/// coordinate (units of 0.00002, so 1.0 == 0xC350). Clamped to [0, 0xFFFF].
[[nodiscard]] auto EncodePrimary(AVRational r) noexcept -> uint16_t {
    if (r.den == 0) {
        return 0;
    }
    return RoundU16(av_q2d(r) * 50000.0);
}

/// Populate a Static Metadata Type 1 infoframe from a stream's HDR side-data. Missing
/// mastering / content-light side-data leaves the corresponding fields zero, which per
/// HDMI 2.1 section 7.6.1 the sink interprets as "unknown" (accepted for HDR10 and HLG alike).
[[nodiscard]] auto BuildHdrMetadataInfoframe(const HdrStreamInfo &info) noexcept -> hdr_output_metadata {
    hdr_output_metadata meta{};
    meta.metadata_type = 0; // HDMI_STATIC_METADATA_TYPE1
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) -- DRM ABI union
    auto &m = meta.hdmi_metadata_type1;
    m.metadata_type = 0;
    m.eotf = (info.kind == StreamHdrKind::Hlg) ? HDMI_EOTF_ARIB_STD_B67 : HDMI_EOTF_SMPTE_ST_2084;
    if (info.hasMasteringDisplay) {
        if (info.mastering.has_primaries) {
            // Both structs use (r, g, b) primary order; FFmpeg's HEVC decoder already reorders the
            // SEI's native (g, b, r).
            for (int i = 0; i < 3; ++i) {
                m.display_primaries[i].x = EncodePrimary(info.mastering.display_primaries[i][0]);
                m.display_primaries[i].y = EncodePrimary(info.mastering.display_primaries[i][1]);
            }
            m.white_point.x = EncodePrimary(info.mastering.white_point[0]);
            m.white_point.y = EncodePrimary(info.mastering.white_point[1]);
        }
        if (info.mastering.has_luminance) {
            // drm_mode.h: max_display_mastering_luminance in cd/m^2, min in 0.0001 cd/m^2.
            m.max_display_mastering_luminance = RoundU16(av_q2d(info.mastering.max_luminance));
            m.min_display_mastering_luminance = RoundU16(av_q2d(info.mastering.min_luminance) * 10000.0);
        }
    }
    if (info.hasContentLight) {
        // AVContentLightMetadata fields are unsigned int; the HDMI infoframe slots are u16.
        constexpr unsigned int kLightMax = 0xFFFFU;
        m.max_cll = static_cast<uint16_t>(std::min(info.contentLight.MaxCLL, kLightMax));
        m.max_fall = static_cast<uint16_t>(std::min(info.contentLight.MaxFALL, kLightMax));
    }
    return meta;
}

/// True if num and den match, unreduced: the question is whether the metadata changed, not its value.
[[nodiscard]] auto IsSameRational(AVRational x, AVRational y) noexcept -> bool {
    return x.num == y.num && x.den == y.den;
}

/// True if both chromaticity xy pairs (AVRational[2] in FFmpeg's ABI) are field-wise equal.
[[nodiscard]] auto IsSameChromaticity(std::span<const AVRational, 2> a, std::span<const AVRational, 2> b) noexcept
    -> bool {
    return IsSameRational(a[0], b[0]) && IsSameRational(a[1], b[1]);
}

/// True if both describe the same mastering display, compared field-wise: memcmp would read padding that
/// assignment does not copy.
[[nodiscard]] auto IsSameMasteringDisplay(const AVMasteringDisplayMetadata &a,
                                          const AVMasteringDisplayMetadata &b) noexcept -> bool {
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

/// True if @p a and @p b program the same HDR infoframe: an unchanged state skips the property commit.
[[nodiscard]] auto IsSameHdrOutputState(const HdrStreamInfo &a, const HdrStreamInfo &b) noexcept -> bool {
    if (a.kind != b.kind || a.hasMasteringDisplay != b.hasMasteringDisplay || a.hasContentLight != b.hasContentLight) {
        return false;
    }
    if (a.hasMasteringDisplay && !IsSameMasteringDisplay(a.mastering, b.mastering)) {
        return false;
    }
    if (a.hasContentLight &&
        (a.contentLight.MaxCLL != b.contentLight.MaxCLL || a.contentLight.MaxFALL != b.contentLight.MaxFALL)) {
        return false;
    }
    return true;
}

} // namespace

[[nodiscard]] auto cVaapiDisplay::AppendHdrOutputState(AtomicRequest &req, bool &failed) -> bool {
    failed = false;
    // Snapshot under hdrStateMutex; the blob-create ioctl below stays outside it so it can't stall the
    // decoder's SetHdrOutputState().
    HdrStreamInfo staged;
    HdrStreamInfo applied;
    bool wantActive = false;
    LinkFormat link;
    bool sameLink = false;
    {
        const cMutexLock lock(&hdrStateMutex);
        staged = stagedHdrState;
        applied = appliedHdrState;
        wantActive = staged.kind != StreamHdrKind::Sdr;
        link = SelectLinkFormat(activeDeepLink, wantActive, deepColorLinkRequested);
        sameLink = link == appliedLink;
    }
    // A changed 10-bit setting moves the link format alone. Unchanged also covers an SDR first frame, whose
    // baseline ApplyDisplayMode() pre-programmed.
    if (sameLink && IsSameHdrOutputState(staged, applied)) {
        return false;
    }
    uint32_t newBlobId = 0;

    if (wantActive && hdrProps.hdrOutputMetadata != 0) {
        const hdr_output_metadata meta = BuildHdrMetadataInfoframe(staged);
        if (drmModeCreatePropertyBlob(drmFd, &meta, sizeof(meta), &newBlobId) != 0) [[unlikely]] {
            // BT.2020 + 10 bpc without an EOTF blob renders crushed green on most sinks: abort the
            // whole commit and retry on the next frame.
            esyslog("vaapivideo/display: drmModeCreatePropertyBlob(HDR_OUTPUT_METADATA) failed: %s",
                    std::strerror(errno));
            failed = true;
            return false;
        }
    }

    bool appended = false;
    if (hdrProps.hdrOutputMetadata != 0) {
        req.AddProperty(connectorId, hdrProps.hdrOutputMetadata, newBlobId);
        appended = true;
    }
    if (hdrProps.colorspaceValid) {
        req.AddProperty(connectorId, hdrProps.colorspace,
                        wantActive ? hdrProps.colorspaceBt2020Ycc : hdrProps.colorspaceDefault);
        appended = true;
    }
    if (hdrProps.maxBpc != 0) {
        AppendLinkFormat(req, link);
        appended = true;
    }

    // Promote optimistically; PresentBuffer() rolls back on commit failure. Blob IDs are display-thread-only;
    // appliedHdrState is touched only under hdrStateMutex.
    pendingDestroyHdrBlobId = appliedHdrBlobId;
    appliedHdrBlobId = newBlobId;
    {
        const cMutexLock lock(&hdrStateMutex);
        appliedHdrState = staged;
        appliedLink = link;
    }
    if (appended) {
        dsyslog("vaapivideo/display: HDR state -- committing kind=%s blob=%u max_bpc=%llu format=%s",
                StreamHdrKindName(staged.kind), newBlobId, static_cast<unsigned long long>(link.bpc),
                link.yuv420 ? "4:2:0" : "auto");
    }
    return appended;
}

auto cVaapiDisplay::AppendOsdPlane(AtomicRequest &req, const OsdOverlay &osd) const -> bool {
    if (osd.fbId == 0 || osdPlaneId == 0) {
        return false;
    }

    // An OSD partly off-screen left/top: crop the source by the negative offset and place the visible
    // part at zero; right/bottom overflow is clipped below. int64_t avoids the -INT32_MIN UB.
    const auto sourceOffsetX = static_cast<uint32_t>(std::clamp<int64_t>(-static_cast<int64_t>(osd.x), 0, osd.width));
    const auto sourceOffsetY = static_cast<uint32_t>(std::clamp<int64_t>(-static_cast<int64_t>(osd.y), 0, osd.height));
    const auto destX = static_cast<uint32_t>(std::max(0, osd.x));
    const auto destY = static_cast<uint32_t>(std::max(0, osd.y));

    // KMS rejects CRTC_X + CRTC_W beyond the CRTC (likewise Y), which would fail the whole commit. Nothing
    // left after clipping stages a hide: a no-op would keep the old OSD scanned out, as the commit still
    // clears osdDirty. One geometry snapshot: a mode change can move it between reads, and right after one
    // the OSD is still sized for the old mode, so this clip keeps it committable.
    const auto screenWidth = GetOutputWidth();
    const auto screenHeight = GetOutputHeight();
    const bool offScreen =
        sourceOffsetX >= osd.width || sourceOffsetY >= osd.height || destX >= screenWidth || destY >= screenHeight;
    const auto clippedW = offScreen ? 0U : std::min(osd.width - sourceOffsetX, screenWidth - destX);
    const auto clippedH = offScreen ? 0U : std::min(osd.height - sourceOffsetY, screenHeight - destY);
    if (clippedW == 0 || clippedH == 0) {
        req.AddProperty(osdPlaneId, osdProps.fbId, 0);
        req.AddProperty(osdPlaneId, osdProps.crtcId, 0);
        return false;
    }

    req.AddProperty(osdPlaneId, osdProps.crtcId, crtcId);
    req.AddProperty(osdPlaneId, osdProps.fbId, osd.fbId);
    req.AddProperty(osdPlaneId, osdProps.srcX, static_cast<uint64_t>(sourceOffsetX) << 16);
    req.AddProperty(osdPlaneId, osdProps.srcY, static_cast<uint64_t>(sourceOffsetY) << 16);
    // SRC_* are 16.16 fixed point.
    req.AddProperty(osdPlaneId, osdProps.srcW, static_cast<uint64_t>(clippedW) << 16);
    req.AddProperty(osdPlaneId, osdProps.srcH, static_cast<uint64_t>(clippedH) << 16);
    req.AddProperty(osdPlaneId, osdProps.crtcX, destX);
    req.AddProperty(osdPlaneId, osdProps.crtcY, destY);
    req.AddProperty(osdPlaneId, osdProps.crtcW, clippedW);
    req.AddProperty(osdPlaneId, osdProps.crtcH, clippedH);

    // VDR's tColor is straight (non-premultiplied) ARGB: "Coverage" (enum 1) applies alpha correctly,
    // "Pre-multiplied" (enum 0) would double-apply it (dark, ringing translucent edges). Written only on
    // change: the value is sticky, and rewriting it every animator frame is wasted validation.
    if (osdProps.pixelBlendMode != 0 && lastOsdPixelBlendMode != 1) {
        req.AddProperty(osdPlaneId, osdProps.pixelBlendMode, 1);
    }
    // zpos is NOT written: i915 fails the commit (immutable on overlay planes), and amdgpu's default
    // z-order already puts the OSD above the video. Empirical; re-verify on new hardware before adding it.
    return true;
}

[[nodiscard]] auto cVaapiDisplay::CommitOsdOnly() -> bool {
    if (osdPlaneId == 0) {
        return false;
    }

    AtomicRequest req;
    bool osdCommitted = false;
    uint32_t osdFbId = 0;
    uint64_t osdCommitGeneration = 0;
    {
        const cMutexLock lock(&osdMutex);
        if (!osdDirty) {
            return false;
        }
        // PresentBuffer()'s rule: hides always land; enables wait while osdDeepSuppressed is latched over P010.
        if (currentOsd.fbId != 0 && osdDeepSuppressed && videoPlaneDeep) {
            return false;
        }
        osdCommitGeneration = osdGeneration;
        if (currentOsd.fbId != 0) {
            osdFbId = AppendOsdPlane(req, currentOsd) ? currentOsd.fbId : 0;
        } else {
            req.AddProperty(osdPlaneId, osdProps.fbId, 0);
            req.AddProperty(osdPlaneId, osdProps.crtcId, 0);
        }
        osdCommitted = true;
    }
    // Pull the CRTC into the atomic state: the kernel derives the page-flip event from the request's
    // CRTCs, and an already-detached plane (what ApplyDisplayMode() leaves) names none, so the commit
    // would send no event and latch isFlipPending until the DISPLAY_PAGE_FLIP_STUCK_MS watchdog. ACTIVE=1
    // is its current value, so this stays on the fast nonblocking path.
    req.AddProperty(crtcId, modesetProps.crtcActive, 1);
    if (!osdCommitted || req.GetPropertyCount() == 0) {
        return false;
    }

    if (!CommitRequest(req, 0, /*osdDeepCommit=*/videoPlaneDeep)) {
        return false;
    }
    const cMutexLock lock(&osdMutex);
    lastCommittedOsdFbId = osdFbId;
    if (osdGeneration == osdCommitGeneration) {
        osdDirty = false;
    }
    if (osdFbId != 0) {
        lastOsdPixelBlendMode = 1; // AppendOsdPlane wrote it iff it differed.
    }
    return true;
}

namespace {

/// Run drmModeAtomicCommit(), holding HdmiModesetMutex() for a modeset: it switches the link's audio off and on.
[[nodiscard]] auto CommitAtomic(int fd, drmModeAtomicReq *req, uint32_t flags, void *userData) -> int {
    const cMutexLock lock((flags & DRM_MODE_ATOMIC_ALLOW_MODESET) != 0 ? &HdmiModesetMutex() : nullptr);
    return drmModeAtomicCommit(fd, req, flags, userData);
}

} // namespace

[[nodiscard]] auto cVaapiDisplay::CommitRequest(AtomicRequest &req, uint32_t flags, bool osdDeepCommit) -> bool {
    if (!req.GetHandle() || req.HasFailed()) [[unlikely]] {
        // Incomplete request: reporting success would let PresentBuffer() release the fb KMS still scans
        // out. No errno: the failure was at build time.
        if (atomicFailureLogCooldown.TimedOut()) {
            esyslog("vaapivideo/display: drmModeAtomicAlloc failed");
            atomicFailureLogCooldown.Set(DISPLAY_ATOMIC_FAILURE_LOG_INTERVAL_MS);
        }
        return false;
    }
    if (req.GetPropertyCount() == 0) {
        return true; // empty commit -- nothing to do, treat as success
    }

    // flags==0: nonblocking page flip whose event clears isFlipPending. Frames, plane moves (ScaleVideo),
    //   color encoding/range and OSD show/hide are all fastset-eligible: scale_vaapi emits the final fb
    //   size, so SRC == CRTC and no plane scaler is involved.
    // flags==DRM_MODE_ATOMIC_ALLOW_MODESET: synchronous, no event, blocks the display thread. For
    //   ApplyDisplayMode(), the shutdown CRTC disable, HDR connector changes that may retrain the link,
    //   and (osdDeepCommit fallback below) OSD-over-P010 frames on GPUs that need a CDCLK bump.
    // The async page-flip flag is unused: it requires linear buffers, and VAAPI surfaces are tiled.
    const uint32_t commitFlags = (flags == 0) ? DISPLAY_PAGE_FLIP_COMMIT_FLAGS : flags;
    // The serial lets the event name its commit: one the watchdog gave up on can still deliver late.
    const bool wantsEvent = (commitFlags & DRM_MODE_PAGE_FLIP_EVENT) != 0;
    const uintptr_t serial = wantsEvent ? flipSerial + 1 : 0;
    if (!wantsEvent) {
        scanoutPhaseUs.store(0, std::memory_order_relaxed); // a synchronous commit reports no vblank
    }
    if (CommitAtomic(drmFd, req.GetHandle(), commitFlags, std::bit_cast<void *>(serial)) == 0) {
        if (wantsEvent) {
            flipSerial = serial;
            flipPendingSinceMs.store(cTimeMs::Now(), std::memory_order_release);
            isFlipPending.store(true, std::memory_order_release);
        }
        return true;
    }
    const int origErrno = errno;
    // EBUSY: previous flip event not yet consumed; Action() retries after DrainDrmEvents().
    if (origErrno == EBUSY) {
        return false;
    }

    // OSD-over-P010 EINVAL on bandwidth-limited GPUs: the OSD plane beside a 4K P010 video plane needs a
    // clock bump only a modeset can apply, so every NONBLOCK flip is rejected. Retry the same req (a failed
    // commit leaves it intact) under ALLOW_MODESET: parts without cdclk squash may briefly retrain the link
    // at OSD show/hide, but the menu is otherwise unusable. Latch so later frames skip NONBLOCK.
    if (origErrno == EINVAL && osdDeepCommit) [[unlikely]] {
        if ((commitFlags & DRM_MODE_ATOMIC_ALLOW_MODESET) == 0) {
            if (!osdDeepNeedsModeset) {
                isyslog("vaapivideo/display: OSD over 10-bit video needs a modeset on this GPU -- synchronous commits "
                        "while the OSD is shown (brief A/V interruptions possible)");
                osdDeepNeedsModeset = true;
            }
            scanoutPhaseUs.store(0, std::memory_order_relaxed);
            if (CommitAtomic(drmFd, req.GetHandle(), DRM_MODE_ATOMIC_ALLOW_MODESET, nullptr) == 0) {
                return true; // sync path carries no PAGE_FLIP_EVENT -> isFlipPending stays clear
            }
            if (errno != EINVAL) {
                return false; // a transient failure says nothing about the bandwidth
            }
        }
        // The modeset failed too: the config exceeds the bandwidth ceiling, which no flag can fix. Drop the
        // OSD plane (PresentBuffer() honors the latch) rather than spin on a doomed sync commit that also
        // stalls video: menu hidden, video plays.
        if (!osdDeepSuppressed) {
            isyslog("vaapivideo/display: OSD over 10-bit video exceeds the display bandwidth on this GPU -- OSD "
                    "hidden while the video is 10-bit");
            osdDeepSuppressed = true;
        }
        return false;
    }

    // Pure-video, SDR and HDR-transition commits are fastset-eligible (scale_vaapi emits the final fb size),
    // so an EINVAL here is a genuinely invalid plane state: log it, no retry. Rate-limited, as the 5 ms
    // re-present retry would emit it at up to 200 Hz.
    if (atomicFailureLogCooldown.TimedOut()) {
        if (origErrno == EACCES) {
            // EACCES on a DRM_MASTER ioctl means this fd lost master to another client; no mode is at
            // fault, whatever the caller reports.
            esyslog("vaapivideo/display: atomic commit refused (flags=0x%x) -- not DRM master, another client holds "
                    "the display",
                    commitFlags);
        } else {
            esyslog("vaapivideo/display: atomic commit failed (flags=0x%x): %s", commitFlags, std::strerror(origErrno));
        }
        atomicFailureLogCooldown.Set(DISPLAY_ATOMIC_FAILURE_LOG_INTERVAL_MS);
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
    // MAP_DIRECT: zero-copy, the PRIME fd is the VA surface's memory (otherwise every frame is duplicated
    // on the GPU heap). vaDriverMutex: one VADisplay driven from two threads at once (this and the
    // decoder's VPP push/pull) fails sporadically with VA_STATUS_ERROR_OPERATION_FAILED.
    int ret = 0;
    {
        const cMutexLock vaLock(&vaDriverMutex);
        ret = av_hwframe_map(mappedFrame, srcFrame, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_DIRECT);
    }
    if (ret < 0) [[unlikely]] {
        // EIO or isClearing: the VA surface went away in a teardown race, expected on channel switches.
        if (ret != AVERROR(EIO) && !isClearing.load(std::memory_order_relaxed)) {
            dsyslog("vaapivideo/display: av_hwframe_map failed: %s", AvErr(ret).data());
        }
        av_frame_free(&mappedFrame);
        return {};
    }

    // FFmpeg ABI: an AV_PIX_FMT_DRM_PRIME frame's data[0] is the AVDRMFrameDescriptor pointer.
    const auto *desc =
        reinterpret_cast<const AVDRMFrameDescriptor *>( // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            mappedFrame->data[0]);
    // Below assumes one DMA-BUF object holding both planes (Y + UV at different offsets), the shape every
    // known stack returns. Split objects would need a per-object GEM import + multi-fd AddFB2: reject them
    // rather than scan out one object's handle with another's offset.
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

    // The fourcc comes from hw_frames_ctx->sw_format, the layout the VPP surface was allocated with. The
    // descriptor's layer[0].format is NOT reliable: a driver can report a fourcc that KMS rejects with the
    // exported modifier (iHD 25.x), failing AddFB2 with EINVAL even on plain SDR NV12.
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

    size_t planeIdx = 0;
    for (int i = 0; i < desc->nb_layers && planeIdx < handles.size(); ++i) {
        const auto &layer = desc->layers[i];
        for (int j = 0; j < layer.nb_planes && planeIdx < handles.size(); ++j) {
            const auto &plane = layer.planes[j];
            handles.at(planeIdx) = gemHandle;
            pitches.at(planeIdx) = static_cast<uint32_t>(plane.pitch);
            offsets.at(planeIdx) = static_cast<uint32_t>(plane.offset);
            modifiers.at(planeIdx) = desc->objects[plane.object_index].format_modifier;
            planeIdx++;
        }
    }

    // NV12 and P010 are one Y plane + one interleaved UV plane; anything else is not that layout.
    if (planeIdx != 2) [[unlikely]] {
        esyslog("vaapivideo/display: unexpected plane count %zu -- NV12/P010 has 2", planeIdx);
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
    // The fb takes the AVFrame so the VA surface ref outlives the scanout; dropping it earlier lets the
    // driver recycle the surface while the kernel still reads it (garbled frames). The token travels
    // along: this fb now keeps its VPP graph alive.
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

    // The filter chain pre-fits the fb to targetVideoRect (KMS scanout is 1:1); videoRect advances only
    // once an fb matching the new target arrives, so old-sized jitterBuf frames keep painting at the old
    // rect during the rebuild. Promotion waits for the commit: videoRect must not run ahead of KMS.
    cRect vr;
    cRect promoteRect;
    bool promoteVideoRect = false;
    bool hidden = false;
    {
        const cMutexLock lock(&videoRectMutex);
        hidden = videoHidden;
        const auto fitTarget = FitVideoToRect(fb.width, fb.height, targetVideoRect);
        if (fitTarget.width == fb.width && fitTarget.height == fb.height) {
            vr = targetVideoRect;
            promoteRect = targetVideoRect;
            promoteVideoRect = (vr.Width() != videoRect.Width() || vr.Height() != videoRect.Height() ||
                                vr.X() != videoRect.X() || vr.Y() != videoRect.Y());
        } else {
            vr = videoRect;
        }
    }
    const auto placement = FitVideoToRect(fb.width, fb.height, vr);
    if (placement.width == 0) [[unlikely]] {
        return false;
    }

    // Post-modeset gate. SRC_W/H equal CRTC_W/H below, which holds only because the VPP pre-fits every fb
    // (KMS does not scale). A frame in flight across the mode change does not fit and would be cropped,
    // not shrunk, so the plane stays dark until the rebuilt chain catches up.
    if (awaitingResizedFb) [[unlikely]] {
        if (placement.width == fb.width && placement.height == fb.height) {
            awaitingResizedFb = false;
        } else if (cTimeMs::Now() - resizeWaitSince > DISPLAY_MODE_RESIZE_WAIT_MS) {
            esyslog("vaapivideo/display: no fb matching %ux%u after %llums -- resuming with mismatched geometry",
                    vr.Width(), vr.Height(), static_cast<unsigned long long>(cTimeMs::Now() - resizeWaitSince));
            awaitingResizedFb = false;
        } else {
            return false; // Action() falls through to its 5 ms wait and retries with the next fb.
        }
    }

    const uint32_t destX = placement.destX;
    const uint32_t destY = placement.destY;
    const uint32_t planeW = placement.width;
    const uint32_t planeH = placement.height;

    AtomicRequest req;
    if (hidden) [[unlikely]] {
        // Off-screen window: the commit still runs every frame (its flip event paces this loop; OSD and HDR
        // state ride along), with the video plane blank. A detached plane names no CRTC, so ACTIVE=1 pulls
        // it in for the event (see CommitOsdOnly()).
        if (!videoPlaneDetached.load(std::memory_order_relaxed)) {
            AppendVideoBlank(req);
        }
        req.AddProperty(crtcId, modesetProps.crtcActive, 1);
    } else {
        req.AddProperty(videoPlaneId, videoProps.crtcId, crtcId);
        req.AddProperty(videoPlaneId, videoProps.fbId, fb.fbId);
    }

    // HDR connector state before the plane color-space write, so each commit is one coherent HDR picture.
    // Snapshot for rollback on commit failure.
    HdrStreamInfo previousHdrState;
    LinkFormat previousLink;
    {
        const cMutexLock lock(&hdrStateMutex);
        previousHdrState = appliedHdrState;
        previousLink = appliedLink;
    }
    const uint32_t previousHdrBlobId = appliedHdrBlobId;
    bool hdrStateFailed = false;
    const bool hdrStateChanged = AppendHdrOutputState(req, hdrStateFailed);
    if (hdrStateFailed) [[unlikely]] {
        return false;
    }

    // Each stateful plane property is written only on change: some drivers treat redundant rewrites as
    // transitions and reject them on the page-flip path. Read AFTER AppendHdrOutputState(): the plane
    // color space must match the connector state staged in this same commit.
    const bool hdrActive = GetActiveHdrKind() != StreamHdrKind::Sdr;
    const uint64_t stagedColorEncoding = (hdrActive && videoProps.colorEncodingBt2020Valid)
                                             ? videoProps.colorEncodingBt2020
                                             : videoProps.colorEncodingBt709;
    const uint64_t stagedSrcW = static_cast<uint64_t>(planeW) << 16;
    const uint64_t stagedSrcH = static_cast<uint64_t>(planeH) << 16;
    if (!hidden) [[likely]] {
        if (videoProps.colorEncodingBt709Valid && stagedColorEncoding != lastVideoColorEncoding) {
            req.AddProperty(videoPlaneId, videoProps.colorEncoding, stagedColorEncoding);
        }
        if (videoProps.colorRangeValid && videoProps.colorRangeLimited != lastVideoColorRange) {
            req.AddProperty(videoPlaneId, videoProps.colorRange, videoProps.colorRangeLimited);
        }
        // SRC_X/Y are always 0 (no source crop); they ride with the SRC_W/H write.
        if (stagedSrcW != lastVideoSrcW || stagedSrcH != lastVideoSrcH) {
            req.AddProperty(videoPlaneId, videoProps.srcX, 0);
            req.AddProperty(videoPlaneId, videoProps.srcY, 0);
            req.AddProperty(videoPlaneId, videoProps.srcW, stagedSrcW);
            req.AddProperty(videoPlaneId, videoProps.srcH, stagedSrcH);
        }
        if (destX != lastVideoCrtcX) {
            req.AddProperty(videoPlaneId, videoProps.crtcX, destX);
        }
        if (destY != lastVideoCrtcY) {
            req.AddProperty(videoPlaneId, videoProps.crtcY, destY);
        }
        if (planeW != lastVideoCrtcW) {
            req.AddProperty(videoPlaneId, videoProps.crtcW, planeW);
        }
        if (planeH != lastVideoCrtcH) {
            req.AddProperty(videoPlaneId, videoProps.crtcH, planeH);
        }
    }

    // The OSD plane rides the same commit: separate commits let one plane lag a vblank and tear over
    // moving video. osdFbId is what the kernel scans out once this commit lands (0 when AppendOsdPlane()
    // hides it). osdDeepSuppressed blocks enables and detaches an OSD still attached (an omitted plane keeps
    // scanning out); hides always land. Blocked enables stay dirty and land once the video plane leaves P010.
    const bool deepScanout = fb.deep && !hidden;
    const bool osdHidden = osdDeepSuppressed && deepScanout;
    bool osdCommitted = false;
    uint32_t osdFbId = 0;
    uint64_t osdCommitGeneration = 0;
    uint32_t prevOsdFbId = 0;
    {
        const cMutexLock lock(&osdMutex);
        prevOsdFbId = lastCommittedOsdFbId;
        osdFbId = prevOsdFbId;
        const bool detach = osdHidden && prevOsdFbId != 0;
        if (detach || (osdDirty && (currentOsd.fbId == 0 || !osdHidden))) {
            osdCommitted = true;
            osdCommitGeneration = osdGeneration;
            if (!osdHidden && currentOsd.fbId != 0) {
                osdFbId = AppendOsdPlane(req, currentOsd) ? currentOsd.fbId : 0;
            } else if (osdPlaneId != 0) {
                req.AddProperty(osdPlaneId, osdProps.fbId, 0);
                req.AddProperty(osdPlaneId, osdProps.crtcId, 0);
                osdFbId = 0;
            }
        }
    }

    // Nonblocking page flip, except ALLOW_MODESET for HDR/link-depth connector changes (they may retrain the
    // link) and, once latched, OSD plane transitions over P010 that need a CDCLK bump (see CommitRequest()).
    // Steady OSD repaints keep their data rate and stay on the flip path. The first P010 frame under a shown
    // OSD raises the plane load like an OSD enable, though the OSD itself is unchanged. Connector-change commits
    // carry osdDeepCommit as well, so a GPU at its bandwidth ceiling gets suppressed instead of spinning forever.
    const bool enteringDeepWithOsd = deepScanout && !videoPlaneDeep && osdFbId != 0;
    const bool osdDeepCommit = enteringDeepWithOsd || (deepScanout && osdCommitted);
    const bool osdTransition = enteringDeepWithOsd || osdFbId != prevOsdFbId;
    const uint32_t commitFlags = (hdrStateChanged || (osdDeepCommit && osdTransition && osdDeepNeedsModeset))
                                     ? DRM_MODE_ATOMIC_ALLOW_MODESET
                                     : 0U;
    const bool success = CommitRequest(req, commitFlags, osdDeepCommit);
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
            lastVideoCrtcX = destX;
            lastVideoCrtcY = destY;
            lastVideoCrtcW = planeW;
            lastVideoCrtcH = planeH;
        }
        videoPlaneDetached.store(hidden, std::memory_order_release);
        if (osdCommitted) {
            // Only a landed commit clears osdDirty (a failed one, such as EBUSY, keeps the update queued),
            // and only for the generation it staged: a racing SetOsd() (an in-place repaint of the same
            // fbId) must stay dirty.
            const cMutexLock lock(&osdMutex);
            lastCommittedOsdFbId = osdFbId;
            if (osdGeneration == osdCommitGeneration) {
                osdDirty = osdHidden && currentOsd.fbId != 0; // a detached OSD returns once P010 ends
            }
            if (osdFbId != 0) {
                lastOsdPixelBlendMode = 1; // AppendOsdPlane wrote it iff it differed.
            }
        }
    }

    // HDR blobs: on success the kernel holds the new one, so destroy the previous one. On failure destroy
    // the new blob and restore the previous state, so the next frame retries cleanly.
    if (hdrStateChanged) {
        if (success) {
            if (pendingDestroyHdrBlobId != 0) {
                if (drmModeDestroyPropertyBlob(drmFd, pendingDestroyHdrBlobId) != 0) [[unlikely]] {
                    esyslog("vaapivideo/display: failed to free previous HDR blob: %s", std::strerror(errno));
                }
                pendingDestroyHdrBlobId = 0;
            }
        } else {
            if (appliedHdrBlobId != 0 && drmModeDestroyPropertyBlob(drmFd, appliedHdrBlobId) != 0) [[unlikely]] {
                esyslog("vaapivideo/display: failed to free rejected HDR blob: %s", std::strerror(errno));
            }
            appliedHdrBlobId = previousHdrBlobId;
            pendingDestroyHdrBlobId = 0;
            {
                const cMutexLock lock(&hdrStateMutex);
                appliedHdrState = previousHdrState;
                appliedLink = previousLink;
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
// === PAGE-FLIP EVENTS ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::DrainDrmEvents(int timeoutMs) -> bool {
    // The consumer thread is the ONLY caller while Action() runs; Shutdown() drains only after hasExited.
    // Never add a second concurrent reader (see WaitForPageFlip()).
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
    // Inside DrainDrmEvents(), on the event reader's thread. A late event of a commit the watchdog gave up on
    // must not mark the newer frame shown.
    auto *display = dispatchDisplay;
    if (display && display->isFlipPending.load(std::memory_order_relaxed) &&
        std::bit_cast<uintptr_t>(data) == display->flipSerial) {
        display->scanoutPhaseUs.store((static_cast<int64_t>(sec) * 1'000'000) + usec, std::memory_order_relaxed);
        display->pendingBufferShown.store(true, std::memory_order_release);
        display->flipPendingSinceMs.store(0, std::memory_order_release);
        display->isFlipPending.store(false, std::memory_order_release);
    }
}

[[nodiscard]] auto cVaapiDisplay::WaitForPageFlip(int timeoutMs) -> bool {
    // The consumer's flip-pending branch runs ahead of its isClearing check, so it drains even mid-switch.
    // NEVER drain the fd from here: a second drmHandleEvent reader permanently halves the post-switch
    // present cadence on i915/UHD. Best-effort: a commit racing importMutex.Lock() can leave a flip in
    // flight; the old buffers stay alive and the consumer keeps owning event dispatch.
    const cTimeMs deadline(timeoutMs);
    while (isFlipPending.load(std::memory_order_acquire) && !deadline.TimedOut()) {
        if (stopping.load(std::memory_order_relaxed) || !initialized.load(std::memory_order_relaxed)) {
            return true; // teardown: the drain result no longer matters
        }
        cCondWait::SleepMs(1);
    }
    return !isFlipPending.load(std::memory_order_acquire);
}
