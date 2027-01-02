// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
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
 * DRM fd rule: only the display thread may call drmHandleEvent(); WaitForPageFlip() merely observes
 * flipPendingSinceMs. On i915 at UHD a second reader permanently halves the present cadence after a stream switch.
 */

#include "display.h"
#include "caps.h"
#include "common.h"
#include "config.h"
#include "decoder.h"
#include "filter.h"
#include "image.h"
#include "kms.h"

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
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

// POSIX
#include <sys/poll.h>

// DRM/KMS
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

// --- Thread control ---
/// Display-loop round that counts as a freeze: above the longest modeset, below the ~10 s for which a GPU hang blocks a
/// VA call on i915.
constexpr uint64_t DISPLAY_FREEZE_LOG_MIN_MS = 3000;
constexpr int DISPLAY_SHUTDOWN_TIMEOUT_S = 3; ///< Wait for the display thread, which may be inside a modeset

// --- Frames ---
/// Decoder->display queue depth. Synced play keeps at most one frame, as more would be lag the sync cannot see; the
/// rest serves freerun, no-clock and trick play, paced by SubmitFrame()'s blocking.
constexpr size_t DISPLAY_PRERENDER_CAPACITY = 8;

// --- Underrun tracking ---
// Display thread only.
/// Gap beyond which repeats count as paused or stopped, not as an underrun: the catch-all behind the trick, sync-sleep
/// and pause hints, for a radio or suspended stream.
constexpr uint64_t DISPLAY_UNDERRUN_IDLE_MAX_MS = 10000;
constexpr int DISPLAY_UNDERRUN_LOG_MS = 2000; ///< Min interval between underrun logs
/// Empty-VSync streak that logs an underrun: the queue's slack, one VSync for the decoder to catch up and one to rule
/// out a transient. The +2 does not scale with the queue: a 1-slot one would want +3.
constexpr auto DISPLAY_UNDERRUN_MIN_VSYNCS = static_cast<unsigned>(DISPLAY_PRERENDER_CAPACITY + 2);
/// No underrun logs for this long after a resume, while the pipeline re-anchors.
constexpr int DISPLAY_WARMUP_GRACE_MS = 3000;
/// Idle gap ahead of a fresh commit that starts the warmup grace.
constexpr int DISPLAY_WARMUP_WINDOW_MS = 500;
/// Gap that counts as an underrun at @p refreshMilliHz.
[[nodiscard]] constexpr auto UnderrunThresholdMs(uint32_t refreshMilliHz) noexcept -> uint64_t {
    return DISPLAY_UNDERRUN_MIN_VSYNCS * 1'000'000ULL / refreshMilliHz;
}

// --- Display mode ---
/// RestoreDisplayMode() cadence; polled, as nothing signals the console taking the CRTC.
constexpr int DISPLAY_MODE_CHECK_INTERVAL_MS = 1000;
/// Limit on resizeWaitSinceMs, so a filter chain that never delivers the new size cannot leave the screen black.
constexpr uint64_t DISPLAY_MODE_RESIZE_WAIT_MS = 2000;

// --- Picture in picture ---
/// Surfaces of the canvas: on screen, waiting for its flip, being drawn, and one each for GRAB and Hyperion.
constexpr int DISPLAY_PIP_CANVAS_SURFACES = 5;
constexpr int64_t DISPLAY_PIP_DUE_TOLERANCE_MS = 4; ///< See AdvancePipLocked()
constexpr size_t DISPLAY_PIP_QUEUE_CAPACITY = 16;   ///< Bound while the display thread stands still (mode change)
constexpr int DISPLAY_PIP_RETRY_MS = 1000;          ///< Not every frame, as a try may allocate the whole canvas

// --- Presentation ---
constexpr int DISPLAY_COMMIT_FAIL_LOG_MS = 1000; ///< Rate limit of the commit-failure log

// --- Page flips ---
/// Every page-flip commit: nonblocking, with the event the display thread waits for.
constexpr uint32_t DISPLAY_FLIP_COMMIT_FLAGS = DRM_MODE_PAGE_FLIP_EVENT | DRM_MODE_ATOMIC_NONBLOCK;
/// Longest single wait for that event: above the 41.7 ms between two flips at 23.976 Hz, so each costs one wakeup, and
/// short enough for Shutdown() and the stuck check.
constexpr int DISPLAY_FLIP_POLL_MS = 50;
/// Gives up on a page-flip event, which the kernel can swallow.
constexpr uint64_t DISPLAY_FLIP_STUCK_MS = 200;
/// BeginStreamSwitch()'s flip wait: tolerates one missed flip. In VSyncs, as one flip takes 41.7 ms at 23.976 Hz.
constexpr uint32_t DISPLAY_FLIP_TIMEOUT_VSYNCS = 2;

// --- Stream-start trace ---
// See StreamStartTrace in common.h.
constexpr uint32_t TRACE_FIRST_COMMIT = 1U << 0; ///< First fresh frame committed after the switch

} // namespace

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
// === DISPLAY ===
// ============================================================================

// Without a description cThread neither names the thread nor logs its start and end.
cVaapiDisplay::cVaapiDisplay() : cThread("vaapivideo/display") {}

cVaapiDisplay::~cVaapiDisplay() noexcept { Shutdown(); }

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::Initialize(int drmFdArg, AVBufferRef *hwDeviceRefArg, uint32_t crtcIdArg,
                                             uint32_t connectorIdArg, const drmModeModeInfo &displayMode) -> bool {
    if (drmFdArg < 0 || !hwDeviceRefArg || IsInitialized()) [[unlikely]] {
        esyslog("vaapivideo/display: Initialize() without a device, or called twice");
        return false;
    }
    drmFd = drmFdArg;
    crtcId = crtcIdArg;
    connectorId = connectorIdArg;
    {
        const cMutexLock lock(&modeMutex);
        modeRequest = displayMode;
    }
    hwDeviceRef.reset(av_buffer_ref(hwDeviceRefArg));
    if (!hwDeviceRef) [[unlikely]] {
        esyslog("vaapivideo/display: failed to reference the VAAPI device");
        return false;
    }

    // In this order: the capabilities need the video plane, the first modeset the capabilities, and the display thread
    // the mode.
    const cDrmProperties connector{drmFd, connectorId, DRM_MODE_OBJECT_CONNECTOR};
    if (!LoadDrmProps(connector) || !BindDrmPlanes()) {
        return false;
    }
    ProbeDisplayCaps(connector);
    if (!ApplyDisplayMode(displayMode)) {
        return false;
    }
    initialized.store(true, std::memory_order_release);
    if (!Start()) [[unlikely]] {
        esyslog("vaapivideo/display: failed to start the display thread");
        hasExited.store(true, std::memory_order_release); // Action() never runs
        Shutdown();
        return false;
    }
    return true;
}

[[nodiscard]] auto cVaapiDisplay::IsInitialized() const noexcept -> bool {
    return initialized.load(std::memory_order_acquire);
}

auto cVaapiDisplay::Shutdown() -> void {
    if (!initialized.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    dsyslog("vaapivideo/display: shutting down");

    // clearing before stopping: the other way round the display thread could start one more import between the two
    // stores.
    clearing.store(true, std::memory_order_release);
    stopping.store(true, std::memory_order_release);
    frameSlotCondition.Broadcast();
    Cancel(DISPLAY_SHUTDOWN_TIMEOUT_S); // Action() looks at `stopping` every DISPLAY_FLIP_POLL_MS at the latest
    if (!hasExited.load(std::memory_order_acquire)) [[unlikely]] {
        esyslog("vaapivideo/display: display thread did not exit -- its resources may leak");
    }

    // One commit clears planes, HDR state and CRTC, so fbcon or the next DRM client finds no BT.2020, 10 bpc or 4:2:0
    // still set.
    cAtomicRequest request;
    AppendColorOutput(request, HdrStreamInfo{},
                      SelectLinkFormat(DeepLink::None, /*isHdr=*/false, /*deepRequested=*/false));
    request.AddPlaneOff(videoPlane);
    request.AddPlaneOff(osdPlane);
    request.AddProp(crtcId, crtcProps.active, 0);
    request.AddProp(crtcId, crtcProps.modeId, 0);
    request.AddProp(connectorId, connectorProps.crtcId, 0);
    (void)CommitRequest(request, /*modeset=*/true);

    {
        const cMutexLock lock(&bufferMutex);
        pendingFrames.clear();
        pendingDepth.store(0, std::memory_order_release);
        displayedBuffer = {};
        pendingBuffer = {};
        pipPictures.clear();
        pipShown.reset();
    }
    pipCanvas.reset();
    blankFb = {};
    modeBlob = {};
    hwDeviceRef.reset();
}

// ============================================================================
// === FRAMES ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::GetPickDelay90k() const noexcept -> std::optional<int64_t> {
    const int64_t phaseUs = scanoutPhaseUs.load(std::memory_order_relaxed);
    if (phaseUs == 0) [[unlikely]] {
        return std::nullopt;
    }
    const int64_t periodUs = 1'000'000'000LL / GetOutput().refreshMilliHz;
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
    const int64_t phaseUs = scanoutPhaseUs.load(std::memory_order_relaxed);
    if (phaseUs == 0) [[unlikely]] {
        return 0;
    }
    const int64_t periodUs = 1'000'000'000LL / GetOutput().refreshMilliHz;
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

    // bufferMutex covers only the new reference, never the slow download.
    std::unique_ptr<VaapiFrame> source;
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
        const ScanoutBuffer &onScreen =
            pendingBufferShown.load(std::memory_order_acquire) ? pendingBuffer : displayedBuffer;
        if (!onScreen.frame) [[unlikely]] {
            dsyslog("vaapivideo/display: cannot grab -- no frame on screen yet");
            return nullptr;
        }
        source = onScreen.frame->Ref();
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
    if (const int ret = av_hwframe_transfer_data(target.get(), source->avFrame.get(), 0); ret < 0) [[unlikely]] {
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
        shown.frame = pendingBuffer.frame->Ref();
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
    const uint32_t refreshMilliHz = GetOutput().refreshMilliHz;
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

auto cVaapiDisplay::AdoptMode(const drmModeModeInfo &mode) -> void {
    const cMutexLock lock(&videoRectMutex);
    const OutputMode prev = GetOutput();
    {
        const cMutexLock modeLock(&modeMutex);
        activeMode = mode;
        ++modeGen;
    }
    const cRect fullRect = GetOutput().GetRect();
    // A skin may hold a scaled video window via ScaleVideo(), of which the device keeps no copy. So the rects are
    // mapped proportionally, and only a full-screen one (or the first mode) becomes full-screen.
    for (cRect *const rect : {&videoRect, &targetVideoRect}) {
        const auto scale = [](int value, uint32_t from, uint32_t to) -> int {
            return static_cast<int>((static_cast<int64_t>(value) * to) / from);
        };
        // At least 2 px: NormalizeVideoRect() takes an empty rect for full-screen.
        *rect = *rect == prev.GetRect()
                    ? fullRect
                    : NormalizeVideoRect({scale(rect->X(), prev.width, mode.hdisplay),
                                          scale(rect->Y(), prev.height, mode.vdisplay),
                                          std::max(2, scale(rect->Width(), prev.width, mode.hdisplay)),
                                          std::max(2, scale(rect->Height(), prev.height, mode.vdisplay))});
    }
}

auto cVaapiDisplay::AppendModeset(cAtomicRequest &request, uint32_t blobId) const -> void {
    AppendVideoBlank(request);
    request.AddPlaneOff(osdPlane);
    request.AddProp(crtcId, crtcProps.active, 1);
    request.AddProp(crtcId, crtcProps.modeId, blobId);
    request.AddProp(connectorId, connectorProps.crtcId, crtcId);
    // The console or boot splash leaves a gamma table on the CRTC. Even a linear one ruins video: amdgpu then decodes
    // sRGB ahead of the YUV matrix (green picture), i915 cuts 10 bits to its 8-bit palette.
    request.AddProp(crtcId, crtcProps.ctm, 0);
    request.AddProp(crtcId, crtcProps.degammaLut, 0);
    request.AddProp(crtcId, crtcProps.gammaLut, 0);
}

auto cVaapiDisplay::AppendVideoBlank(cAtomicRequest &request) const -> void {
    if (blankFb.fbId != 0) {
        request.AddPlane(videoPlane, crtcId, blankFb.fbId, {.height = blankFb.height, .width = blankFb.width});
    } else {
        request.AddPlaneOff(videoPlane);
    }
}

namespace {

/// Log text for how a mode of @p modeClockKhz carries 10 bpc, or what prevents it. @p refused420: the kernel test ruled
/// 4:2:0 out.
[[nodiscard]] auto DeepLinkLabel(DeepLink deepLink, const DisplayCaps &caps, uint32_t modeClockKhz, bool refused420)
    -> std::string {
    switch (deepLink) {
        case DeepLink::Rgb:
            return "possible as RGB";
        case DeepLink::Yuv420:
            return "possible as YCbCr 4:2:0";
        case DeepLink::None:
            break;
    }
    if (!caps.CanDriveDeepPlane()) {
        return std::format("none: the video plane has no {}",
                           caps.planeSupportsP010 ? "BT.709 encoding" : "10-bit format");
    }
    const char *const none = caps.linkDithers ? "none, the GPU dithers 10-bit frames" : "none";
    if (caps.maxBpcSupported < caps.deepBpc) {
        return std::format("{}: the driver offers no 10 bits on this connector", none);
    }
    const std::string rgb = caps.sinkDeepRgb
                                ? std::format("{}-bit RGB needs {:.1f}MHz, the display takes {}MHz", caps.deepBpc,
                                              modeClockKhz * caps.deepBpc / 8000.0, caps.sinkMaxTmdsKhz / 1000U)
                                : std::format("the display takes no {}-bit RGB", caps.deepBpc);
    const char *yuv420 = "4:2:0 does not fit either";
    if (refused420) {
        yuv420 = "the driver refused 4:2:0";
    } else if (!caps.hasYuv420Format) {
        yuv420 = "the driver offers no 4:2:0";
    } else if (!caps.sinkDeepYuv420) {
        yuv420 = "the display takes no deep color in 4:2:0";
    }
    return std::format("{}: {}, {}", none, rgb, yuv420);
}

} // namespace

[[nodiscard]] auto cVaapiDisplay::ApplyDisplayMode(const drmModeModeInfo &mode) -> bool {
    const std::string modeLabel = FormatMode(mode);
    // The old mode and its blank picture stay until the commit, as the driver may reject the new mode, and as removing
    // a framebuffer switches off a plane that still shows it.
    cDrmBlob newBlob{drmFd, std::as_bytes(std::span{&mode, 1})};
    if (newBlob.GetId() == 0) [[unlikely]] {
        esyslog("vaapivideo/display: failed to create the blob of mode %s: %s", modeLabel.c_str(),
                std::strerror(errno));
        return false;
    }
    DrmFramebuffer otherBlankFb;
    const bool resizeBlankFb = isAmdgpu && (blankFb.width != mode.hdisplay || blankFb.height != mode.vdisplay);
    if (resizeBlankFb) {
        otherBlankFb = CreateDumbFramebuffer(drmFd, mode.hdisplay, mode.vdisplay, DRM_FORMAT_XRGB8888).fb;
        std::swap(blankFb, otherBlankFb);
    }

    // The EDID allows 4:2:0 in some modes only, so the kernel tests the modeset below.
    DeepLink deepLink = displayCaps.SelectDeepLink(mode.clock);
    bool refused420 = false;
    if (deepLink == DeepLink::Yuv420) {
        cAtomicRequest test;
        AppendModeset(test, newBlob.GetId());
        AppendColorOutput(test, HdrStreamInfo{}, SelectLinkFormat(deepLink, /*isHdr=*/false, /*deepRequested=*/true));
        if (const int error = test.Commit(drmFd, DRM_MODE_ATOMIC_TEST_ONLY | DRM_MODE_ATOMIC_ALLOW_MODESET);
            error != 0) {
            dsyslog("vaapivideo/display: 4:2:0 test commit failed at %s: %s", modeLabel.c_str(), std::strerror(error));
            deepLink = DeepLink::None;
            refused420 = true;
        }
    }

    cAtomicRequest request;
    AppendModeset(request, newBlob.GetId());
    // SDR and the link depth in the same commit: a second ALLOW_MODESET would retrain the HDMI link again, and an AVR
    // locked onto an IEC61937 bitstream then plays it as PCM noise. An SDR first frame needs no change after it.
    LinkFormat sdrLink;
    {
        const cMutexLock lock(&hdrStateMutex);
        sdrLink = SelectLinkFormat(deepLink, /*isHdr=*/false, deepLinkRequested);
    }
    AppendColorOutput(request, HdrStreamInfo{}, sdrLink);
    if (!CommitRequest(request, /*modeset=*/true)) {
        esyslog("vaapivideo/display: driver rejected mode %s", modeLabel.c_str());
        if (resizeBlankFb) {
            std::swap(blankFb, otherBlankFb);
        }
        return false;
    }

    modeBlob = std::move(newBlob);
    foreignModeBlobId.reset(); // blob IDs are reused: the next takeover may bring this one back
    AdoptMode(mode);
    MarkPlanesBlank();
    {
        const cMutexLock lock(&hdrStateMutex);
        appliedHdrState = {};
        appliedLink = sdrLink;
        activeDeepLink = deepLink;
    }
    // The new mode has its own bandwidth headroom: probe OSD over P010 anew.
    osdDeepNeedsModeset = false;
    osdDeepSuppressed = false;
    // "max bpc" is only a ceiling: the driver may run fewer bits.
    const std::string sdrLabel = sdrLink.bpc != 0 ? std::format("; SDR asks for {} bits", sdrLink.bpc) : std::string{};
    isyslog("vaapivideo/display: 10-bit link at %s -- %s%s", modeLabel.c_str(),
            DeepLinkLabel(deepLink, displayCaps, mode.clock, refused420).c_str(), sdrLabel.c_str());
    return true;
}

[[nodiscard]] auto cVaapiDisplay::GetActiveMode() const -> drmModeModeInfo {
    const cMutexLock lock(&modeMutex);
    return activeMode;
}

[[nodiscard]] auto cVaapiDisplay::GetOutput() const noexcept -> OutputMode {
    const cMutexLock lock(&modeMutex);
    // The 50 Hz fallback for a mode without timings is coupled to the frame-rate fallback in
    // cVideoFilterChain::Build(): changing only one desyncs the A/V controllers.
    const uint32_t rateMilliHz = ModeRefreshMilliHz(activeMode);
    return {.gen = modeGen,
            .height = activeMode.vdisplay,
            .pixelAspect = ModePixelAspectRatio(activeMode),
            .refreshMilliHz = rateMilliHz > 0 ? rateMilliHz : CONFIG_DISPLAY_REFRESH_DEFAULT_HZ * 1000U,
            .stereo3d = activeMode.flags & DRM_MODE_FLAG_3D_MASK,
            .width = activeMode.hdisplay};
}

[[nodiscard]] auto cVaapiDisplay::GetRequestedMode() const -> drmModeModeInfo {
    const cMutexLock lock(&modeMutex);
    return modeRequest;
}

[[nodiscard]] auto cVaapiDisplay::GetTargetRefreshMilliHz() const noexcept -> uint32_t {
    // The latest request, so a graph built during the modeset already paces for the new rate: with fps=50 a 24p file
    // drops frames on the new mode. Derived under the lock, as a finished modeset could overwrite a separately
    // published rate while a newer request is queued.
    const cMutexLock lock(&modeMutex);
    const uint32_t rateMilliHz = ModeRefreshMilliHz(modeRequestRejected ? activeMode : modeRequest);
    return rateMilliHz > 0 ? rateMilliHz : CONFIG_DISPLAY_REFRESH_DEFAULT_HZ * 1000U;
}

auto cVaapiDisplay::MarkPlanesBlank() -> void {
    videoPlaneDeep = false;
    videoPlaneDetached.store(true, std::memory_order_release);
    // A stale ID would make WaitForOsdHidden() wait for its full timeout.
    const cMutexLock lock(&osdMutex);
    shownOsdFbId = 0;
    osdDirty = true;
    ++osdGen;
}

auto cVaapiDisplay::PerformModeChange() -> void {
    drmModeModeInfo wanted{};
    bool alreadyActive = false;
    {
        // Cleared under the lock RequestDisplayMode() publishes under, so no request gets lost in between.
        const cMutexLock lock(&modeMutex);
        wanted = modeRequest;
        alreadyActive = IsSameOutputMode(wanted, activeMode);
        // Keeps frames sized for the outgoing mode out of the queue. Set before modeRequestPending clears, so
        // IsModeChangePending() sees no gap.
        modesetActive.store(!alreadyActive, std::memory_order_release);
        modeRequestPending.store(false, std::memory_order_release);
    }
    // Skipping the commit spares the sink a link retrain.
    if (!alreadyActive) {
        scanoutPhaseUs.store(0, std::memory_order_relaxed); // the old mode's vblank grid is void
        {
            const cMutexLock lock(&bufferMutex);
            pendingFrames.clear();
            pendingDepth.store(0, std::memory_order_release);
            frameSlotCondition.Broadcast();
        }
        if (ApplyDisplayMode(wanted)) {
            // Only now that the commit detached them, as removing a framebuffer switches off a plane that still shows
            // it, and before Action() repeats one sized for the old mode.
            {
                const cMutexLock lock(&bufferMutex);
                displayedBuffer = {};
                pendingBuffer = {};
            }
            resizeWaitSinceMs = cTimeMs::Now();
            isyslog("vaapivideo/display: switched display mode to %s", FormatMode(wanted).c_str());
        } else {
            // The old mode and the old OSD are still in place. No retry, as the mode would be rejected again.
            esyslog("vaapivideo/display: keeping the current mode %s", FormatMode(GetActiveMode()).c_str());
            const cMutexLock lock(&modeMutex);
            modeRequestRejected = !modeRequestPending.load(std::memory_order_relaxed); // unless a newer one is queued
        }
    }
    // Last, as the decoder rebuilds on this flag and must see the new geometry. Without a switch too: it may have built
    // its graph for the rate of the canceled or rejected request, and a 24p file then lacks its fps filter on 50 Hz.
    geometryChangePending.store(true, std::memory_order_release);
    modesetActive.store(false, std::memory_order_release);
}

auto cVaapiDisplay::RequestDisplayMode(const drmModeModeInfo &mode) -> void {
    if (!initialized.load(std::memory_order_acquire) || mode.hdisplay == 0 || mode.vdisplay == 0) [[unlikely]] {
        return;
    }
    const cMutexLock lock(&modeMutex);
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
    const DrmPropertyValuesPtr props{drmModeObjectGetProperties(drmFd, crtcId, DRM_MODE_OBJECT_CRTC)};
    if (!props) [[unlikely]] {
        return false;
    }
    const std::span ids{props->props, props->count_props};
    const auto index = std::ranges::find(ids, crtcProps.modeId) - ids.begin();
    if (std::cmp_equal(index, ids.size())) [[unlikely]] {
        return false;
    }
    const uint64_t liveBlobId = props->prop_values[index];
    if (liveBlobId == modeBlob.GetId() || liveBlobId == foreignModeBlobId) [[likely]] {
        return false;
    }

    // fbcon leaves the connector alone, so HDR and link depth stay out of the commit (no second retrain). The planes go
    // blank, as the console's framebuffer may not fit the mode.
    cAtomicRequest request;
    AppendModeset(request, modeBlob.GetId());
    commitFailLogTimer.Set(0); // one try per foreign mode: always log its cause
    const bool restored = CommitRequest(request, /*modeset=*/true);
    MarkPlanesBlank(); // either way: fbcon took them
    const std::string modeLabel = FormatMode(GetActiveMode());
    if (!restored) {
        foreignModeBlobId = liveBlobId; // or this would retry every second
        esyslog("vaapivideo/display: cannot restore %s after another DRM client set a mode -- not retried until the "
                "mode changes",
                modeLabel.c_str());
        return false;
    }
    foreignModeBlobId.reset(); // see ApplyDisplayMode()
    isyslog("vaapivideo/display: another DRM client set a mode -- restored %s", modeLabel.c_str());
    return true;
}

[[nodiscard]] auto cVaapiDisplay::SelectLinkFormat(DeepLink deepLink, bool isHdr, bool deepRequested) const noexcept
    -> LinkFormat {
    // HDR asks for the deep link even where the mode seems too fast for it, as the driver lowers it then; SDR only
    // where it fits, to save a retrain. Never on a display without deep color: amdgpu goes by the panel depth in the
    // EDID and would send it all the same. The clamp serves HDR-only displays with a minimum above 8.
    const bool deep = deepLink != DeepLink::None ? isHdr || deepRequested : isHdr && displayCaps.sinkDeepRgb;
    // The driver signals BT.2020 in the link's format, and this sink does not list it for Y'CbCr.
    const bool rgbOnly = isHdr && displayCaps.sinkBt2020Rgb && !displayCaps.sinkBt2020Ycc;
    return {.bpc = connectorProps.maxBpc != 0 ? std::clamp<uint64_t>(deep ? displayCaps.deepBpc : 8U,
                                                                     connectorProps.maxBpcMin, connectorProps.maxBpcMax)
                                              : 0,
            .yuv420 = deep && !rgbOnly && deepLink == DeepLink::Yuv420};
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
    return !rect.IsEmpty() && !rect.Intersects(GetOutput().GetRect());
}

[[nodiscard]] auto cVaapiDisplay::NormalizeVideoRect(const cRect &rect) const -> cRect {
    const cRect fullRect = GetOutput().GetRect();
    if (rect.IsEmpty()) {
        return fullRect;
    }
    // 2-px alignment for 4:2:0 chroma.
    const int x = std::clamp(rect.X(), 0, fullRect.Width() - 2) & ~1;
    const int y = std::clamp(rect.Y(), 0, fullRect.Height() - 2) & ~1;
    const int w = std::clamp(rect.Width() & ~1, 2, (fullRect.Width() - x) & ~1);
    const int h = std::clamp(rect.Height() & ~1, 2, (fullRect.Height() - y) & ~1);
    return {x, y, w, h};
}

[[nodiscard]] auto cVaapiDisplay::SetVideoRect(const cRect &rect) -> bool {
    // Throughout: an AdoptMode() in between would leave a rect fitted to the old mode.
    const cMutexLock lock(&videoRectMutex);
    // Clamping an off-screen window would leave a 2x2 sliver at the edge.
    if (IsVideoRectOffScreen(rect)) {
        if (!std::exchange(videoHidden, true)) {
            dsyslog("vaapivideo/display: video window (%d,%d %dx%d) off-screen -- video plane detached", rect.X(),
                    rect.Y(), rect.Width(), rect.Height());
        }
        return false;
    }
    const cRect normalized = NormalizeVideoRect(rect);
    const bool sizeChanged =
        normalized.Width() != targetVideoRect.Width() || normalized.Height() != targetVideoRect.Height();
    targetVideoRect = normalized; // PresentBuffer() promotes videoRect with the first framebuffer of the new size
    if (std::exchange(videoHidden, false)) {
        dsyslog("vaapivideo/display: video window back on screen");
    }
    return sizeChanged;
}

// ============================================================================
// === PICTURE IN PICTURE ===
// ============================================================================

/// Shared by the display thread and, as their graphToken, the surfaces it drew: the last one frees it.
struct cVaapiDisplay::PipCanvas {
    /// Filled in later.
    explicit PipCanvas(cMutex &vaDriverMutexArg) : vaDriverMutex(&vaDriverMutexArg), vpp(vaDriverMutexArg) {}
    /// Frees `black` under vaDriverMutex, which `vpp` takes for itself.
    ~PipCanvas() noexcept {
        const cMutexLock vaLock(vaDriverMutex);
        black.reset();
    }
    ///@{
    PipCanvas(const PipCanvas &) = delete; ///< Owns VA objects: no copies, no moves
    PipCanvas(PipCanvas &&) noexcept = delete;
    auto operator=(const PipCanvas &) -> PipCanvas & = delete;
    auto operator=(PipCanvas &&) noexcept -> PipCanvas & = delete;
    ///@}

    bool alphaSupported{};                       ///< The VPP blends a layer with a global alpha
    std::unique_ptr<AVFrame, FreeAVFrame> black; ///< Small surface for the bars around the main picture
    cMutex *vaDriverMutex;                       ///< Borrowed from cVaapiDisplay
    cVppContext vpp;                             ///< Its output surfaces have the size of the screen
};

auto cVaapiDisplay::AdvancePipLocked() -> void {
    const auto nowMs = static_cast<int64_t>(cTimeMs::Now());
    // More than one when the window's rate is above the display's, or after a delay.
    while (!pipPictures.empty()) {
        const int64_t dueMs = pipPictures.front()->dueMs;
        int64_t toleranceMs = 0;
        if (pipShown) {
            const int64_t halfVsyncMs = 500'000 / GetOutput().refreshMilliHz;
            const bool hadItsTime = nowMs - pipShownSinceMs >= dueMs - pipShown->dueMs - halfVsyncMs;
            toleranceMs = hadItsTime ? DISPLAY_PIP_DUE_TOLERANCE_MS : -DISPLAY_PIP_DUE_TOLERANCE_MS;
        }
        if (dueMs > nowMs + toleranceMs) {
            return;
        }
        pipShown = std::move(pipPictures.front());
        pipPictures.pop_front();
        pipShownSinceMs = nowMs;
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

    const AVFrame *mainFrame = mainPicture.avFrame.get();
    const AVFrame *pipFrame = pip->frame->avFrame.get();
    if (mainFrame == nullptr || mainFrame->format != AV_PIX_FMT_VAAPI || mainFrame->hw_frames_ctx == nullptr)
        [[unlikely]] {
        return nullptr;
    }
    const OutputMode output = GetOutput();
    const uint32_t width = output.width;
    const uint32_t height = output.height;
    VideoPlacement placement;
    {
        const cMutexLock lock(&videoRectMutex);
        // The canvas fills the screen, so it would cover the skin around a scaled video.
        if (videoHidden || targetVideoRect != output.GetRect()) {
            return nullptr;
        }
        placement = FitVideoToRect(static_cast<uint32_t>(mainFrame->width), static_cast<uint32_t>(mainFrame->height),
                                   targetVideoRect);
    }
    // The window's samples have to fit the transfer function this commit goes out with.
    if (pip->hdrKind != mainPicture.hdrInfo.kind) {
        return nullptr;
    }
    // PresentBuffer() deals with a main picture from before a mode change.
    if (std::cmp_not_equal(placement.width, mainFrame->width) ||
        std::cmp_not_equal(placement.height, mainFrame->height) || output.stereo3d != 0) {
        return nullptr;
    }

    // Of the width on all sides, so that the distances look the same.
    const uint32_t marginX = width * static_cast<uint32_t>(vaapiConfig.pipMargin.load(std::memory_order_relaxed)) / 100;
    const uint32_t marginY = marginX * output.pixelAspect.num / output.pixelAspect.den;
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
    if (!pipCanvas || !pipCanvas->vpp.HasFormat(swFormat, static_cast<int>(width), static_cast<int>(height))) {
        pipCanvas = CreatePipCanvas(static_cast<int>(width), static_cast<int>(height), swFormat);
        if (!pipCanvas) [[unlikely]] {
            return nullptr;
        }
    }

    // Neither picture is scaled, and the same color standard in and out leaves their samples alone. Over 10-bit RGB
    // only the window and the bars are converted.
    struct Layer {
        VARectangle dst{};
        const AVFrame *frame{};
        VARectangle src{};
    };
    const auto rect = [](uint32_t x, uint32_t y, uint32_t w, uint32_t h) -> VARectangle {
        return {.x = static_cast<int16_t>(x),
                .y = static_cast<int16_t>(y),
                .width = static_cast<uint16_t>(w),
                .height = static_cast<uint16_t>(h)};
    };
    const AVFrame *black = pipCanvas->black.get();
    const std::array<Layer, 3> layers{{
        {.dst = rect(0, 0, width, height),
         .frame = black,
         .src = rect(0, 0, static_cast<uint32_t>(black->width), static_cast<uint32_t>(black->height))},
        {.dst = rect(placement.dstX, placement.dstY, placement.width, placement.height),
         .frame = mainFrame,
         .src = rect(0, 0, placement.width, placement.height)},
        {.dst = rect(pipX, pipY, pipWidth, pipHeight), .frame = pipFrame, .src = rect(0, 0, pipWidth, pipHeight)},
    }};
    // HDR not as VAProcColorStandardBT2020: older iHD (Gen9) then draws all layers but the first black. It goes by the
    // primaries alone, Mesa by the matrix, which must be the true one, as Mesa clips on its way through RGB.
    const VAProcColorStandardType standard =
        pip->hdrKind == StreamHdrKind::Sdr ? VAProcColorStandardBT709 : VAProcColorStandardExplicit;
    VAProcColorProperties colors{}; // all but the range only count for Explicit
    colors.colour_primaries = AVCOL_PRI_BT709;
    colors.transfer_characteristics = AVCOL_TRC_BT709;
    colors.matrix_coefficients = AVCOL_SPC_BT2020_NCL;
    std::array<VAProcPipelineParameterBuffer, layers.size()> params{};
    for (size_t i = 0; i < layers.size(); ++i) {
        params.at(i).surface = VaSurfaceOf(layers.at(i).frame);
        params.at(i).surface_region = &layers.at(i).src;
        params.at(i).output_region = &layers.at(i).dst;
        params.at(i).surface_color_standard = standard;
        params.at(i).output_color_standard = standard;
        params.at(i).input_color_properties = colors;
        params.at(i).output_color_properties = colors;
        params.at(i).input_color_properties.color_range = VaColorRangeOf(layers.at(i).frame);
        params.at(i).output_color_properties.color_range = VaColorRangeOf(mainFrame);
    }
    // The GPU blends the window in the pass that draws it anyway.
    const int opacity = vaapiConfig.pipOpacity.load(std::memory_order_relaxed);
    VABlendState blendState{};
    blendState.flags = VA_BLEND_GLOBAL_ALPHA;
    blendState.global_alpha = static_cast<float>(opacity) / 100.0F;
    if (opacity < CONFIG_PIP_OPACITY_MAX && pipCanvas->alphaSupported) {
        params.back().blend_state = &blendState;
    }
    // Bars need a layer of their own: Mesa ignores output_background_color, and its new surfaces are green.
    const bool hasBars = placement.width < width || placement.height < height;

    auto blended = std::make_unique<VaapiFrame>();
    blended->graphToken = pipCanvas;
    blended->hdrInfo = mainPicture.hdrInfo;
    blended->avFrame.reset(av_frame_alloc());
    if (!blended->avFrame) [[unlikely]] {
        return nullptr;
    }
    if (const int ret = pipCanvas->vpp.GetSurface(blended->avFrame.get()); ret < 0) [[unlikely]] {
        SuspendPip("VPP surface", AvErr(ret).data());
        return nullptr;
    }
    const auto job = std::span{params}.subspan(hasBars ? 0 : 1);
    VAStatus status = pipCanvas->vpp.Render(blended->avFrame.get(), job);
    if (status != VA_STATUS_SUCCESS && params.back().blend_state != nullptr) [[unlikely]] {
        // Perhaps the driver refused just the opacity.
        dsyslog("vaapivideo/display: VPP blend failed: %s -- trying an opaque window", vaErrorStr(status));
        params.back().blend_state = nullptr;
        status = pipCanvas->vpp.Render(blended->avFrame.get(), job);
        pipCanvas->alphaSupported = status != VA_STATUS_SUCCESS;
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

[[nodiscard]] auto cVaapiDisplay::CreatePipCanvas(int width, int height, AVPixelFormat swFormat)
    -> std::shared_ptr<PipCanvas> {
    auto canvas = std::make_shared<PipCanvas>(vaDriverMutex);
    if (const std::string failure =
            canvas->vpp.Initialize(hwDeviceRef.get(), swFormat, width, height, DISPLAY_PIP_CANVAS_SURFACES);
        !failure.empty()) [[unlikely]] {
        SuspendPip("VPP setup", failure.c_str());
        return nullptr;
    }
    {
        constexpr int kBlackSize = 64; // the VPP stretches it
        const auto black = AllocateBlackCanvas(kBlackSize, kBlackSize,
                                               swFormat == AV_PIX_FMT_P010 ? AV_PIX_FMT_P010 : AV_PIX_FMT_NV12);
        const cMutexLock vaLock(&vaDriverMutex);
        if (const int ret = black ? UploadFrame(hwDeviceRef.get(), black.get(), canvas->black) : AVERROR(ENOMEM);
            ret < 0) [[unlikely]] {
            SuspendPip("black surface", AvErr(ret).data());
            return nullptr;
        }
    }
    canvas->alphaSupported = canvas->vpp.CanBlendAlpha(); // not in Mesa before 26.2: the window stays opaque
    dsyslog("vaapivideo/display: PIP canvas ready -- %s %dx%d alpha=%s", av_get_pix_fmt_name(swFormat), width, height,
            YesNo(canvas->alphaSupported));
    return canvas;
}

[[nodiscard]] auto cVaapiDisplay::MapWithPip(std::unique_ptr<VaapiFrame> mainPicture,
                                             std::unique_ptr<VaapiFrame> blended) const -> ScanoutBuffer {
    if (!blended) [[likely]] {
        return MapVaapiFrame(std::move(mainPicture));
    }
    ScanoutBuffer buffer = MapVaapiFrame(std::move(blended));
    buffer.mainPicture = std::move(mainPicture);
    return buffer;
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
    ScanoutBuffer buffer = MapWithPip(std::move(mainPicture), std::move(blended));
    const cMutexLock lock(&bufferMutex);
    if (windowUp ? PresentWithPipLocked(buffer) : PresentBuffer(buffer)) {
        AdoptBufferLocked(std::move(buffer));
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

[[nodiscard]] auto cVaapiDisplay::PresentWithPipLocked(ScanoutBuffer &buffer) -> bool {
    // Mapping is slow, so a stream switch may have begun.
    if (!clearing.load(std::memory_order_acquire)) {
        if (PresentBuffer(buffer)) [[likely]] {
            return true;
        }
        if (buffer.mainPicture) {
            buffer = MapVaapiFrame(std::move(buffer.mainPicture));
            if (PresentBuffer(buffer)) {
                SuspendPip("scan-out", "only the main picture is accepted");
                return true;
            }
        }
    }
    pipDirty = true; // BlendPip() took the change over, but it is not on screen
    return false;
}

[[nodiscard]] auto cVaapiDisplay::RefMainPictureLocked() const -> std::unique_ptr<VaapiFrame> {
    const auto &picture = pendingBuffer.mainPicture ? pendingBuffer.mainPicture : pendingBuffer.frame;
    return picture ? picture->Ref() : nullptr;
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
    return shownOsdFbId;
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
    if (fbId == 0 || !initialized.load(std::memory_order_relaxed)) {
        return;
    }
    constexpr int kTimeoutMs = 500;
    const cTimeMs timeout(kTimeoutMs);
    while (!timeout.TimedOut()) {
        {
            const cMutexLock lock(&osdMutex);
            if (shownOsdFbId != fbId && committingOsdFbId != fbId) {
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
[[nodiscard]] auto BuildHdrInfoframe(const HdrStreamInfo &hdrInfo) noexcept -> hdr_output_metadata {
    hdr_output_metadata metadata{};
    metadata.metadata_type = 0; // HDMI_STATIC_METADATA_TYPE1
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) -- DRM ABI union
    auto &infoframe = metadata.hdmi_metadata_type1;
    infoframe.metadata_type = 0;
    infoframe.eotf = (hdrInfo.kind == StreamHdrKind::Hlg) ? HDMI_EOTF_ARIB_STD_B67 : HDMI_EOTF_SMPTE_ST_2084;
    if (hdrInfo.hasMastering) {
        if (hdrInfo.mastering.has_primaries) {
            // Both use (r, g, b) order: FFmpeg's HEVC decoder already reorders the SEI's (g, b, r).
            for (int i = 0; i < 3; ++i) {
                infoframe.display_primaries[i].x = EncodePrimary(hdrInfo.mastering.display_primaries[i][0]);
                infoframe.display_primaries[i].y = EncodePrimary(hdrInfo.mastering.display_primaries[i][1]);
            }
            infoframe.white_point.x = EncodePrimary(hdrInfo.mastering.white_point[0]);
            infoframe.white_point.y = EncodePrimary(hdrInfo.mastering.white_point[1]);
        }
        if (hdrInfo.mastering.has_luminance) {
            // Units per drm_mode.h: max in cd/m^2, min in 0.0001 cd/m^2.
            infoframe.max_display_mastering_luminance = RoundU16(av_q2d(hdrInfo.mastering.max_luminance));
            infoframe.min_display_mastering_luminance = RoundU16(av_q2d(hdrInfo.mastering.min_luminance) * 10000.0);
        }
    }
    if (hdrInfo.hasContentLight) {
        // The infoframe holds u16 values.
        constexpr unsigned int kLightMax = 0xFFFFU;
        infoframe.max_cll = static_cast<uint16_t>(std::min(hdrInfo.contentLight.MaxCLL, kLightMax));
        infoframe.max_fall = static_cast<uint16_t>(std::min(hdrInfo.contentLight.MaxFALL, kLightMax));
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

auto cVaapiDisplay::AppendColorOutput(cAtomicRequest &request, const HdrStreamInfo &hdrInfo,
                                      const LinkFormat &link) const -> void {
    const bool isHdr = hdrInfo.kind != StreamHdrKind::Sdr;
    if (isHdr && connectorProps.hdrOutputMetadata != 0) {
        // Without the blob the whole commit fails: BT.2020 at 10 bpc without an EOTF is a crushed green picture on most
        // sinks.
        const hdr_output_metadata metadata = BuildHdrInfoframe(hdrInfo);
        request.AddBlob(connectorId, connectorProps.hdrOutputMetadata,
                        cDrmBlob{drmFd, std::as_bytes(std::span{&metadata, 1})});
    } else {
        request.AddProp(connectorId, connectorProps.hdrOutputMetadata, 0);
    }
    request.AddProp(connectorId, connectorProps.colorspace,
                    isHdr ? connectorProps.colorspaceBt2020Ycc : connectorProps.colorspaceDefault);
    // AUTO is written as well, to clear a format an earlier client left.
    request.AddProp(connectorId, connectorProps.colorFormat,
                    link.yuv420 ? connectorProps.colorFormatYuv420 : connectorProps.colorFormatAuto);
    request.AddProp(connectorId, connectorProps.maxBpc, link.bpc);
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

[[nodiscard]] auto cVaapiDisplay::HasHdrPassthrough(StreamHdrKind hdrKind) const noexcept -> bool {
    // DisplayCaps::HasHdrKind() reports Sdr as supported whenever the plane is drivable.
    if (hdrKind == StreamHdrKind::Sdr) {
        return false;
    }
    return displayCaps.HasHdrKind(hdrKind);
}

auto cVaapiDisplay::ProbeDisplayCaps(const cDrmProperties &connector) -> void {
    connectorProps.hdrOutputMetadata = connector.GetId("HDR_OUTPUT_METADATA");
    const auto bt2020Ycc = connector.FindEnum("Colorspace", "BT2020_YCC");
    const auto defaultColors = connector.FindEnum("Colorspace", "Default");
    if (bt2020Ycc && defaultColors) {
        connectorProps.colorspace = connector.GetId("Colorspace");
        connectorProps.colorspaceBt2020Ycc = *bt2020Ycc;
        connectorProps.colorspaceDefault = *defaultColors;
    }
    const auto automatic = connector.FindEnum("color format", "AUTO");
    const auto yuv420 = connector.FindEnum("color format", "YUV 4:2:0");
    if (automatic && yuv420) {
        connectorProps.colorFormat = connector.GetId("color format");
        connectorProps.colorFormatAuto = *automatic;
        connectorProps.colorFormatYuv420 = *yuv420;
    }
    if (const auto range = connector.GetRange("max bpc")) {
        connectorProps.maxBpc = connector.GetId("max bpc");
        std::tie(connectorProps.maxBpcMin, connectorProps.maxBpcMax) = *range;
    }

    // Before display version 11 (Gemini Lake is the last one), Intel runs HDMI at 8 or 12 bpc but not at 10, and "max
    // bpc" 10 ends at 8. No property tells the version, but XVYU2101010 planes came with it.
    if (const DrmConnectorPtr info{drmModeGetConnectorCurrent(drmFd, connectorId)};
        !isAmdgpu && !videoPlane.HasFormat(DRM_FORMAT_XVYU2101010) && info &&
        info->connector_type == DRM_MODE_CONNECTOR_HDMIA) {
        displayCaps.deepBpc = 12;
    }
    ParseEdidSinkCaps(connector.ReadBlob("EDID"), displayCaps);
    displayCaps.hasBt2020Colorspace = connectorProps.colorspace != 0;
    displayCaps.hasHdrOutputMetadata = connectorProps.hdrOutputMetadata != 0;
    displayCaps.hasYuv420Format = connectorProps.colorFormat != 0;
    // No property tells: amdgpu's output stage dithers to the link depth, i915 does so only at 6 bpc.
    displayCaps.linkDithers = isAmdgpu;
    displayCaps.maxBpcSupported = static_cast<uint8_t>(std::clamp<uint64_t>(connectorProps.maxBpcMax, 8U, 16U));
    displayCaps.planeEncodingBt2020 = videoPlane.colorEncodingBt2020.has_value();
    displayCaps.planeEncodingBt709 = videoPlane.colorEncodingBt709.has_value();
    displayCaps.planeSupportsP010 = videoPlane.HasFormat(DRM_FORMAT_P010);
    displayCaps.planeSupportsRgb10 = videoPlane.HasFormat(DRM_FORMAT_XRGB2101010);

    const std::string maxBpc = connectorProps.maxBpc != 0
                                   ? std::format("{}..{}", connectorProps.maxBpcMin, connectorProps.maxBpcMax)
                                   : std::string{"no"};
    isyslog("vaapivideo/display: HDR caps -- connector: metadata=%s colorspace=%s max_bpc=%s deep_bpc=%u "
            "yuv420=%s dither=%s; sink: pq=%s hlg=%s bt2020rgb=%s bt2020ycc=%s deepcolor=%s deepcolor_420=%s "
            "tmds=%uMHz; plane: p010=%s rgb10=%s bt2020enc=%s",
            YesNo(displayCaps.hasHdrOutputMetadata), YesNo(displayCaps.hasBt2020Colorspace), maxBpc.c_str(),
            displayCaps.deepBpc, YesNo(displayCaps.hasYuv420Format), YesNo(displayCaps.linkDithers),
            YesNo(displayCaps.sinkHdr10Pq), YesNo(displayCaps.sinkHlg), YesNo(displayCaps.sinkBt2020Rgb),
            YesNo(displayCaps.sinkBt2020Ycc), YesNo(displayCaps.sinkDeepRgb), YesNo(displayCaps.sinkDeepYuv420),
            displayCaps.sinkMaxTmdsKhz / 1000U, YesNo(displayCaps.planeSupportsP010),
            YesNo(displayCaps.planeSupportsRgb10), YesNo(displayCaps.planeEncodingBt2020));
}

auto cVaapiDisplay::SetDeepColorLink(bool enable) -> void {
    const cMutexLock lock(&hdrStateMutex);
    deepLinkRequested = enable;
}

[[nodiscard]] auto cVaapiDisplay::WantsDeepRgb() const noexcept -> bool {
    return displayCaps.planeSupportsRgb10 && !(displayCaps.planeSupportsP010 && displayCaps.planeEncodingBt709);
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
    cTimeMs roundTimer;
    while (!stopping.load(std::memory_order_acquire)) {
        // The underrun tracker misses a freeze: it counts rounds that repeat a frame, and here none ran.
        if (const uint64_t roundMs = roundTimer.Elapsed(); roundMs >= DISPLAY_FREEZE_LOG_MIN_MS) [[unlikely]] {
            esyslog("vaapivideo/display: picture frozen for %llums -- GPU driver blocked or VDR stopped, see the "
                    "kernel log for a hang",
                    static_cast<unsigned long long>(roundMs));
        }
        roundTimer.Set();

        // VSync gate: no new flip until the previous one's event has arrived. On the first plane attach over HDMI the
        // kernel can swallow that event (link renegotiation, sink probe failure).
        if (flipPendingSinceMs.load(std::memory_order_relaxed) != 0) {
            DrainDrmEvents(DISPLAY_FLIP_POLL_MS);
            const uint64_t sinceMs = flipPendingSinceMs.load(std::memory_order_relaxed);
            if (sinceMs != 0 && cTimeMs::Now() - sinceMs > DISPLAY_FLIP_STUCK_MS) [[unlikely]] {
                esyslog("vaapivideo/display: page-flip event missing after %llums -- forcing recovery",
                        static_cast<unsigned long long>(cTimeMs::Now() - sinceMs));
                // The kernel accepted the commit, so the flip happens; only its event was lost. Otherwise a grab of a
                // still would return the frame before it.
                pendingBufferShown.store(true, std::memory_order_release);
                flipPendingSinceMs.store(0, std::memory_order_release);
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
            underrun.Restart();
            continue;
        }
        if (modeCheckTimer.TimedOut()) [[unlikely]] {
            modeCheckTimer.Set(DISPLAY_MODE_CHECK_INTERVAL_MS);
            if (RestoreDisplayMode()) {
                underrun.Restart();
                continue;
            }
        }

        // Leaves importMutex to BeginStreamSwitch().
        if (clearing.load(std::memory_order_acquire)) {
            underrun.Reset();
            cCondWait::SleepMs(5);
            continue;
        }
        if (!ShowNextFrame() && !clearing.load(std::memory_order_acquire)) {
            RepeatFrame();
        }
    }

    hasExited.store(true, std::memory_order_release);
}

// ============================================================================
// === INTERNAL TYPES ===
// ============================================================================

auto cVaapiDisplay::UnderrunTracker::CountRepeat(uint64_t thresholdMs) -> void {
    const uint64_t nowMs = cTimeMs::Now();
    if (gapStartMs == 0) {
        gapStartMs = nowMs;
    }
    const uint64_t gapMs = nowMs - gapStartMs;
    if (gapMs >= DISPLAY_UNDERRUN_IDLE_MAX_MS) {
        // Paused or stopped, not an underrun: the cleared peak keeps EndGap() silent, while gapStartMs stays, or every
        // repeat would start a new gap.
        peakGapMs = 0;
        return;
    }
    ++emptyVsyncs;
    peakGapMs = gapMs;
    if (gapMs >= thresholdMs && logTimer.TimedOut()) {
        dsyslog("vaapivideo/display: no new frame for %llums -- empty_vsyncs=%u",
                static_cast<unsigned long long>(gapMs), emptyVsyncs);
        logTimer.Set(DISPLAY_UNDERRUN_LOG_MS);
    }
}

auto cVaapiDisplay::UnderrunTracker::EndGap(uint64_t thresholdMs) -> void {
    // The onset log fires at the threshold; this one has the full length.
    if (peakGapMs >= thresholdMs) {
        dsyslog("vaapivideo/display: new frames again after %llums -- empty_vsyncs=%u",
                static_cast<unsigned long long>(peakGapMs), emptyVsyncs);
    }
    Reset();
}

auto cVaapiDisplay::UnderrunTracker::Reset() -> void {
    gapStartMs = 0;
    peakGapMs = 0;
}

auto cVaapiDisplay::UnderrunTracker::Restart() -> void {
    Reset();
    graceTimer.Set(DISPLAY_WARMUP_GRACE_MS);
}

// ============================================================================
// === DRM OBJECTS ===
// ============================================================================

[[nodiscard]] auto cVaapiDisplay::BindDrmPlanes() -> bool {
    std::vector<DrmPlane> planes = LoadDrmPlanes(drmFd, crtcId);
    // amdgpu keeps no CRTC on without its primary plane, so P010 on an overlay must not lure the video away (Raven
    // Ridge overlays claim it wrongly on kernels 6.3 to 6.5).
    const auto takesVideo = [this](const DrmPlane &plane) -> bool {
        return plane.HasFormat(DRM_FORMAT_NV12) && (!isAmdgpu || plane.type == DRM_PLANE_TYPE_PRIMARY);
    };
    // Some GPUs list an SDR-only plane first, and taking it would silently disable HDR.
    auto video = std::ranges::find_if(planes, [&](const DrmPlane &plane) -> bool {
        return takesVideo(plane) && plane.HasFormat(DRM_FORMAT_P010) && plane.colorEncodingBt709 &&
               plane.colorEncodingBt2020;
    });
    const bool takesHdr = video != planes.end();
    if (!takesHdr) {
        video = std::ranges::find_if(planes, takesVideo);
    }
    if (video == planes.end()) [[unlikely]] {
        esyslog("vaapivideo/display: no plane for the video on CRTC %u", crtcId);
        return false;
    }
    videoPlane = std::move(*video);
    planes.erase(video);
    isyslog("vaapivideo/display: selected video plane %u -- type=%s%s", videoPlane.id, videoPlane.TypeName(),
            takesHdr ? "" : ", no plane takes 10-bit BT.2020 frames: no HDR");

    const auto osd = std::ranges::find_if(
        planes, [](const DrmPlane &plane) -> bool { return plane.HasFormat(DRM_FORMAT_ARGB8888); });
    if (osd == planes.end()) {
        esyslog("vaapivideo/display: no plane for the OSD on CRTC %u -- playback without menus", crtcId);
        return true;
    }
    osdPlane = std::move(*osd);
    dsyslog("vaapivideo/display: selected OSD plane %u -- type=%s blend_mode=%s", osdPlane.id, osdPlane.TypeName(),
            YesNo(osdPlane.blendModeCoverage.has_value()));
    return true;
}

[[nodiscard]] auto cVaapiDisplay::LoadDrmProps(const cDrmProperties &connector) -> bool {
    if (const std::unique_ptr<drmVersion, FreeDrm<drmFreeVersion>> version{drmGetVersion(drmFd)};
        version && version->name != nullptr) {
        const std::string_view name{version->name, static_cast<size_t>(version->name_len)};
        isAmdgpu = name == "amdgpu";
        dsyslog("vaapivideo/display: DRM driver %s", std::string{name}.c_str());
    }
    const cDrmProperties crtc{drmFd, crtcId, DRM_MODE_OBJECT_CRTC};
    crtcProps = {.active = crtc.GetId("ACTIVE"),
                 .ctm = crtc.GetId("CTM"),
                 .degammaLut = crtc.GetId("DEGAMMA_LUT"),
                 .gammaLut = crtc.GetId("GAMMA_LUT"),
                 .modeId = crtc.GetId("MODE_ID")};
    connectorProps.crtcId = connector.GetId("CRTC_ID");
    if (crtcProps.active == 0 || crtcProps.modeId == 0 || connectorProps.crtcId == 0) [[unlikely]] {
        esyslog("vaapivideo/display: failed to read the DRM properties");
        return false;
    }
    return true;
}

// ============================================================================
// === PRESENTATION ===
// ============================================================================

auto cVaapiDisplay::AdoptBufferLocked(ScanoutBuffer buffer) -> void {
    // Only after a successful commit: removing the framebuffer in scanout makes the kernel disable the plane.
    displayedBuffer = std::exchange(pendingBuffer, std::move(buffer));
    if (pendingBuffer.mainPicture) {
        pipFailureLogged = false; // the window is on screen
    }
    ++commitSerial;
    // A synchronous commit (HDR change, OSD over P010) is on screen already and sends no event.
    pendingBufferShown.store(flipPendingSinceMs.load(std::memory_order_relaxed) == 0, std::memory_order_release);
}

[[nodiscard]] auto cVaapiDisplay::AppendOsd(cAtomicRequest &request, bool deepScanout) -> OsdCommit {
    const bool suppressed = osdDeepSuppressed && deepScanout;
    const cMutexLock lock(&osdMutex);
    OsdCommit osd{.fbId = shownOsdFbId, .gen = osdGen, .prevFbId = shownOsdFbId};
    const bool wanted = currentOsd.fbId != 0;
    // A hide always lands. A blocked OSD stays dirty and lands once the video plane leaves P010.
    if (osdPlane.id == 0 || (suppressed && wanted ? shownOsdFbId == 0 : !osdDirty)) {
        return osd;
    }
    osd.staged = true;
    osd.detached = suppressed && wanted;
    osd.fbId = 0;

    // Crop what lies off-screen at the left and top, then what KMS would reject at the right and bottom, and with it
    // the whole commit: right after a mode change the OSD is still sized for the old mode.
    const cRect visible =
        cRect(currentOsd.x, currentOsd.y, static_cast<int>(currentOsd.width), static_cast<int>(currentOsd.height))
            .Intersected(GetOutput().GetRect());
    if (!wanted || suppressed || visible.IsEmpty()) {
        request.AddPlaneOff(osdPlane);
        return osd;
    }
    osd.fbId = currentOsd.fbId;
    committingOsdFbId = osd.fbId;
    request.AddPlane(osdPlane, crtcId, currentOsd.fbId,
                     {.dstX = static_cast<uint32_t>(visible.X()),
                      .dstY = static_cast<uint32_t>(visible.Y()),
                      .height = static_cast<uint32_t>(visible.Height()),
                      .srcX = static_cast<uint32_t>(visible.X() - currentOsd.x),
                      .srcY = static_cast<uint32_t>(visible.Y() - currentOsd.y),
                      .width = static_cast<uint32_t>(visible.Width())});
    // VDR's tColor is straight (non-premultiplied) ARGB; "Pre-multiplied", the default, would apply alpha twice (dark
    // translucent edges). zpos is not written: i915 fails the commit (immutable on overlay planes), and amdgpu already
    // puts the OSD above the video. Re-verify on new hardware before adding it.
    if (osdPlane.blendModeCoverage) {
        request.AddProp(osdPlane.id, osdPlane.blendMode, *osdPlane.blendModeCoverage);
    }
    return osd;
}

auto cVaapiDisplay::CommitOsdOnly() -> void {
    cAtomicRequest request;
    const OsdCommit osd = AppendOsd(request, videoPlaneDeep);
    if (osd.staged) {
        FinishOsd(osd, CommitRequest(request, /*modeset=*/false, /*osdDeepCommit=*/videoPlaneDeep));
    }
}

[[nodiscard]] auto cVaapiDisplay::CommitRequest(cAtomicRequest &request, bool modeset, bool osdDeepCommit) -> bool {
    // A page flip is nonblocking, and its event clears flipPendingSinceMs. It does for frames, plane moves, color
    // encoding and OSD changes, as scale_vaapi emits the final size and no plane scaler is involved. A modeset is
    // synchronous and sends no event: for mode changes, the shutdown, HDR changes, which may retrain the link, and the
    // osdDeepCommit fallback below. The async page-flip flag needs linear buffers, and VAAPI surfaces are tiled.
    const uintptr_t serial = flipSerial + 1; // names the commit, as one the watchdog gave up on can deliver late
    int error = 0;
    if (!modeset) {
        // ACTIVE=1, its current value, pulls the CRTC into the request: the kernel sends the event for the request's
        // CRTCs, and a detached plane names none.
        request.AddProp(crtcId, crtcProps.active, 1);
        error = request.Commit(drmFd, DISPLAY_FLIP_COMMIT_FLAGS, serial);
        // OSD over P010 on a GPU with little bandwidth: the OSD plane needs a clock bump only a modeset can apply, so
        // every page flip is rejected. GPUs without cdclk squash may briefly retrain the link then, but the menu is
        // otherwise unusable. The latch makes later frames skip the page flip.
        if (error == EINVAL && osdDeepCommit) [[unlikely]] {
            if (!osdDeepNeedsModeset) {
                isyslog("vaapivideo/display: OSD over 10-bit video needs a modeset on this GPU -- synchronous commits "
                        "while the OSD is shown (brief A/V interruptions possible)");
                osdDeepNeedsModeset = true;
            }
            modeset = true;
        }
    }
    if (modeset) {
        error = request.Commit(drmFd, DRM_MODE_ATOMIC_ALLOW_MODESET);
    }
    if (error == 0) [[likely]] {
        if (modeset) {
            scanoutPhaseUs.store(0, std::memory_order_relaxed); // a synchronous commit reports no vblank
        } else {
            flipSerial = serial;
            flipPendingSinceMs.store(cTimeMs::Now(), std::memory_order_release);
        }
        return true;
    }
    if (error == EBUSY) {
        return false; // the previous flip event is not consumed yet; Action() retries
    }
    if (error == EINVAL && osdDeepCommit) [[unlikely]] {
        // The bandwidth does not suffice, which no flag can fix. The OSD stays hidden (see AppendOsd()) instead of
        // stalling the video with doomed synchronous commits.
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
        if (error == EACCES) {
            // This fd lost DRM master to another client; no mode is at fault, whatever the caller reports.
            esyslog(
                "vaapivideo/display: atomic commit refused (modeset=%s) -- not DRM master, another client holds the "
                "display",
                YesNo(modeset));
        } else {
            esyslog("vaapivideo/display: atomic commit failed (modeset=%s): %s", YesNo(modeset), std::strerror(error));
        }
        commitFailLogTimer.Set(DISPLAY_COMMIT_FAIL_LOG_MS);
    }
    return false;
}

auto cVaapiDisplay::FinishOsd(const OsdCommit &osd, bool landed) -> void {
    if (!osd.staged) {
        return;
    }
    const cMutexLock lock(&osdMutex);
    committingOsdFbId = 0;
    if (!landed) {
        return;
    }
    shownOsdFbId = osd.fbId;
    // Only for the generation the commit carries (see osdGen).
    if (osdGen == osd.gen) {
        osdDirty = osd.detached;
    }
}

[[nodiscard]] auto cVaapiDisplay::MapVaapiFrame(std::unique_ptr<VaapiFrame> frame) const -> ScanoutBuffer {
    if (!frame || !frame->avFrame || frame->avFrame->format != AV_PIX_FMT_VAAPI) [[unlikely]] {
        return {};
    }
    const AVFrame *surface = frame->avFrame.get();

    const std::unique_ptr<AVFrame, FreeAVFrame> mappedFrame{av_frame_alloc()};
    if (!mappedFrame) [[unlikely]] {
        return {};
    }
    mappedFrame->format = AV_PIX_FMT_DRM_PRIME;
    // MAP_DIRECT: the PRIME fd is the VA surface's own memory, without a copy. vaDriverMutex: racing the decoder's VPP
    // fails sporadically with VA_STATUS_ERROR_OPERATION_FAILED.
    int ret = 0;
    {
        const cMutexLock vaLock(&vaDriverMutex);
        ret = av_hwframe_map(mappedFrame.get(), surface, AV_HWFRAME_MAP_READ | AV_HWFRAME_MAP_DIRECT);
    }
    if (ret < 0) [[unlikely]] {
        // The VA surface went away in a teardown race, as expected on channel switches.
        if (ret != AVERROR(EIO) && !clearing.load(std::memory_order_relaxed)) {
            dsyslog("vaapivideo/display: av_hwframe_map failed: %s", AvErr(ret).data());
        }
        return {};
    }

    // FFmpeg ABI: an AV_PIX_FMT_DRM_PRIME frame's data[0] is the AVDRMFrameDescriptor pointer.
    const auto *descriptor =
        reinterpret_cast<const AVDRMFrameDescriptor *>( // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            mappedFrame->data[0]);

    ScanoutBuffer buffer; // from here it cleans up after a failure
    DrmFramebuffer &fb = buffer.fb;
    fb.drmFd = drmFd;
    // Closed on return, as the framebuffer keeps the memory: two pictures of one surface (25 fps on 50 Hz) share the
    // handle, and the first to go would close it for both.
    DrmFramebuffer gemOwner;
    gemOwner.drmFd = drmFd;
    if (drmPrimeFDToHandle(drmFd, descriptor->objects[0].fd, &gemOwner.gemHandle) != 0) [[unlikely]] {
        esyslog("vaapivideo/display: drmPrimeFDToHandle failed: %s", std::strerror(errno));
        return {};
    }

    std::array<uint32_t, 4> handles{};
    std::array<uint32_t, 4> pitches{};
    std::array<uint32_t, 4> offsets{};
    std::array<uint64_t, 4> modifiers{};
    size_t planeCount = 0;
    for (const auto &layer : std::span{descriptor->layers, static_cast<size_t>(descriptor->nb_layers)}) {
        for (const auto &plane : std::span{layer.planes, static_cast<size_t>(layer.nb_planes)}) {
            if (planeCount < handles.size()) [[likely]] {
                handles.at(planeCount) = gemOwner.gemHandle;
                pitches.at(planeCount) = static_cast<uint32_t>(plane.pitch);
                offsets.at(planeCount) = static_cast<uint32_t>(plane.offset);
                modifiers.at(planeCount) = descriptor->objects[0].format_modifier;
            }
            ++planeCount;
        }
    }
    const AVPixelFormat swFormat = ResolveSwPixelFormat(surface);
    const bool isRgb = swFormat == AV_PIX_FMT_X2RGB10LE;
    // Every known stack exports one DMA-BUF object with the Y plane and the interleaved UV plane, or the RGB plane.
    // Split objects would need a GEM import each, so they are refused rather than scanned out with one object's handle
    // and another's offset.
    if (const size_t expectedPlanes = isRgb ? 1 : 2; descriptor->nb_objects != 1 || planeCount != expectedPlanes)
        [[unlikely]] {
        esyslog("vaapivideo/display: cannot scan out the VA surface -- objects=%d planes=%zu, instead of 1 and %zu",
                descriptor->nb_objects, planeCount, expectedPlanes);
        return {};
    }

    // The fourcc comes from sw_format, the layout the surface was allocated with. The descriptor's layer[0].format is
    // not reliable: a driver can report one that KMS rejects with the exported modifier (iHD 25.x), even for plain
    // NV12.
    buffer.deep = isRgb || swFormat == AV_PIX_FMT_P010;
    const uint32_t deepFormat = isRgb ? DRM_FORMAT_XRGB2101010 : DRM_FORMAT_P010;
    fb.width = static_cast<uint32_t>(surface->width);
    fb.height = static_cast<uint32_t>(surface->height);
    if (drmModeAddFB2WithModifiers(drmFd, fb.width, fb.height, buffer.deep ? deepFormat : DRM_FORMAT_NV12,
                                   handles.data(), pitches.data(), offsets.data(), modifiers.data(), &fb.fbId,
                                   DRM_MODE_FB_MODIFIERS) != 0) [[unlikely]] {
        esyslog("vaapivideo/display: drmModeAddFB2WithModifiers failed: %s", std::strerror(errno));
        return {};
    }
    buffer.frame = std::move(frame);
    return buffer;
}

[[nodiscard]] auto cVaapiDisplay::PresentBuffer(const ScanoutBuffer &buffer) -> bool {
    const DrmFramebuffer &fb = buffer.fb;
    if (fb.fbId == 0) {
        return false;
    }

    // The filter chain fits every framebuffer to targetVideoRect. One of another size is from before a rebuild and
    // keeps painting at the old rect.
    cRect rect;
    bool hidden = false;
    {
        const cMutexLock lock(&videoRectMutex);
        hidden = videoHidden;
        const auto fit = FitVideoToRect(fb.width, fb.height, targetVideoRect);
        rect = fit.width == fb.width && fit.height == fb.height ? targetVideoRect : videoRect;
    }
    const auto placement = FitVideoToRect(fb.width, fb.height, rect);
    if (placement.width == 0) [[unlikely]] {
        return false;
    }
    if (resizeWaitSinceMs != 0) [[unlikely]] {
        const uint64_t waitedMs = cTimeMs::Now() - resizeWaitSinceMs;
        if (placement.width != fb.width || placement.height != fb.height) {
            if (waitedMs <= DISPLAY_MODE_RESIZE_WAIT_MS) {
                return false; // Action() waits up to 5 ms and retries with the next one
            }
            esyslog("vaapivideo/display: no fb matching %ux%u after %llums -- resuming with mismatched geometry",
                    rect.Width(), rect.Height(), static_cast<unsigned long long>(waitedMs));
        }
        resizeWaitSinceMs = 0;
    }

    const HdrStreamInfo &hdrInfo = buffer.frame->hdrInfo;
    const bool isHdr = hdrInfo.kind != StreamHdrKind::Sdr;
    cAtomicRequest request;
    if (hidden) [[unlikely]] {
        // Off-screen window: every frame is still committed, as its flip event paces this thread and OSD and HDR state
        // ride along.
        AppendVideoBlank(request);
    } else {
        request.AddPlane(
            videoPlane, crtcId, fb.fbId,
            {.dstX = placement.dstX, .dstY = placement.dstY, .height = placement.height, .width = placement.width});
        const auto &encoding =
            isHdr && videoPlane.colorEncodingBt2020 ? videoPlane.colorEncodingBt2020 : videoPlane.colorEncodingBt709;
        if (encoding) {
            request.AddProp(videoPlane.id, videoPlane.colorEncoding, *encoding);
        }
        if (videoPlane.colorRangeLimited) {
            request.AddProp(videoPlane.id, videoPlane.colorRange, *videoPlane.colorRangeLimited);
        }
    }

    LinkFormat link;
    bool outputChanged = false; // also by the 10-bit setting, which moves only the link format
    bool deepMode = false;
    {
        const cMutexLock lock(&hdrStateMutex);
        link = SelectLinkFormat(activeDeepLink, isHdr, deepLinkRequested);
        outputChanged = link != appliedLink || !IsSameHdrOutputState(hdrInfo, appliedHdrState);
        deepMode = activeDeepLink != DeepLink::None;
    }
    if (outputChanged) {
        AppendColorOutput(request, hdrInfo, link);
    }

    // The OSD rides in the same commit: with separate ones a plane could lag a vblank and tear over moving video.
    const bool deepScanout = buffer.deep && !hidden;
    const OsdCommit osd = AppendOsd(request, deepScanout);

    // A modeset only for HDR and link-depth changes, which may retrain the link, and, once osdDeepNeedsModeset is
    // latched, for OSD transitions over P010. OSD repaints keep their data rate and stay on the flip path; the first
    // P010 frame under a shown OSD raises the load like an OSD enable. Connector changes carry osdDeepCommit as well,
    // so a GPU at its bandwidth ceiling gets suppressed instead of retrying forever.
    const bool enteringDeepWithOsd = deepScanout && !videoPlaneDeep && osd.fbId != 0;
    const bool osdDeepCommit = enteringDeepWithOsd || (deepScanout && osd.staged);
    const bool osdTransition = enteringDeepWithOsd || osd.fbId != osd.prevFbId;
    const bool landed =
        CommitRequest(request, outputChanged || (osdDeepCommit && osdTransition && osdDeepNeedsModeset), osdDeepCommit);
    FinishOsd(osd, landed);
    if (!landed) {
        return false;
    }

    videoPlaneDeep = deepScanout;
    videoPlaneDetached.store(hidden, std::memory_order_release);
    {
        const cMutexLock lock(&videoRectMutex);
        videoRect = rect;
    }
    if (outputChanged) {
        {
            const cMutexLock lock(&hdrStateMutex);
            appliedHdrState = hdrInfo;
            appliedLink = link;
        }
        // "max bpc" is only a ceiling: the driver falls back to 8 bits.
        dsyslog("vaapivideo/display: switched to %s output -- max_bpc=%llu format=%s%s",
                StreamHdrKindName(hdrInfo.kind), static_cast<unsigned long long>(link.bpc),
                link.yuv420 ? "4:2:0" : "auto", isHdr && !deepMode ? ", the link carries 8 bits in this mode" : "");
    }
    return true;
}

auto cVaapiDisplay::RepeatFrame() -> void {
    const bool pipPresented = PresentPipChange();
    bool hasPicture = false;
    bool onPurpose = false; // a painted frame (still picture, notice) is held
    bool presented = false;
    {
        const cMutexLock lock(&bufferMutex);
        hasPicture = pendingBuffer.fb.fbId != 0;
        onPurpose = pendingSynthetic;
        presented = pipPresented || PresentBuffer(pendingBuffer);
    }
    // Without a framebuffer to ride on, a staged overlay, typically a menu, would never show.
    if (!hasPicture) {
        CommitOsdOnly();
    }
    if (!presented) {
        // The next vblank is free again, unless an OSD-only commit took it.
        if (flipPendingSinceMs.load(std::memory_order_relaxed) == 0) {
            scanoutPhaseUs.store(std::abs(scanoutPhaseUs.load(std::memory_order_relaxed)), std::memory_order_relaxed);
        }
        // An immediate retry would busy-spin while the kernel keeps rejecting the plane state. SubmitFrame()'s
        // broadcast ends the wait, so a first picture is not held back, and the wait releases bufferMutex: pthread
        // mutexes are not FIFO, so holding it across a sleep starves SubmitFrame() and delays the first picture by
        // seconds.
        const cMutexLock lock(&bufferMutex);
        if (pendingFrames.empty() && !stopping.load(std::memory_order_acquire)) {
            frameSlotCondition.TimedWait(bufferMutex, 5);
        }
        return;
    }
    if (onPurpose || trickActive.load(std::memory_order_relaxed) || syncSleeping.load(std::memory_order_relaxed) ||
        devicePaused.load(std::memory_order_relaxed) || lastFrameCommitMs.load(std::memory_order_acquire) == 0 ||
        !underrun.graceTimer.TimedOut()) {
        underrun.Reset();
    } else {
        underrun.CountRepeat(UnderrunThresholdMs(GetOutput().refreshMilliHz));
    }
}

[[nodiscard]] auto cVaapiDisplay::ShowNextFrame() -> bool {
    // importMutex spans import and commit: released in between, BeginStreamSwitch() could free the codec while its
    // surface is still in use.
    const cMutexLock importLock(&importMutex);
    // Checked again under the lock.
    if (clearing.load(std::memory_order_acquire) || stopping.load(std::memory_order_acquire)) {
        return false;
    }
    std::unique_ptr<VaapiFrame> frame;
    {
        const cMutexLock lock(&bufferMutex);
        // Under bufferMutex with the pick: a frame queued after it waits for the vblank after next.
        if (const int64_t phaseUs = scanoutPhaseUs.load(std::memory_order_relaxed); phaseUs > 0) {
            scanoutPhaseUs.store(-phaseUs, std::memory_order_relaxed);
        }
        AdvancePipLocked();
        if (pendingFrames.empty()) {
            return false;
        }
        frame = std::move(pendingFrames.front());
        pendingFrames.pop_front();
        // Before the depth drops: an EOS poll between the two must not read 0.
        frameInFlight.store(true, std::memory_order_release);
        pendingDepth.store(pendingFrames.size(), std::memory_order_release);
        frameSlotCondition.Broadcast();
    }

    const bool synthetic = frame->synthetic;
    auto blended = BlendPip(*frame);
    ScanoutBuffer buffer = MapWithPip(std::move(frame), std::move(blended));
    const cMutexLock lock(&bufferMutex);
    if (!PresentWithPipLocked(buffer)) {
        return false;
    }
    AdoptBufferLocked(std::move(buffer));
    pendingSynthetic = synthetic;
    underrun.EndGap(UnderrunThresholdMs(GetOutput().refreshMilliHz));
    // The decoder resumes from idle, after a stream switch (prevCommitMs == 0) or without one (track switch, trick
    // re-anchor). Under importMutex, so the store cannot land after the reset in BeginStreamSwitch().
    const uint64_t prevCommitMs = lastFrameCommitMs.load(std::memory_order_relaxed);
    const uint64_t nowMs = cTimeMs::Now();
    if (prevCommitMs == 0 || nowMs - prevCommitMs > DISPLAY_WARMUP_WINDOW_MS) {
        underrun.Restart();
    }
    lastFrameCommitMs.store(nowMs, std::memory_order_release);
    // A painted notice or black frame is not the new stream's first picture, so it leaves the milestone armed.
    if (!synthetic) {
        // A commit with the video plane detached shows nothing.
        if (const uint64_t state = firstPicture.load(std::memory_order_relaxed);
            (state & 1) == 0 && !videoPlaneDetached.load(std::memory_order_relaxed)) {
            firstPicture.store(state | 1, std::memory_order_release);
        }
        if (const int64_t traceMs = startTrace.Fire(TRACE_FIRST_COMMIT); traceMs >= 0) [[unlikely]] {
            tsyslog("vaapivideo/display: trace +%lldms first frame committed to CRTC -- size=%ux%u",
                    static_cast<long long>(traceMs), pendingBuffer.fb.width, pendingBuffer.fb.height);
        }
    }
    return true;
}

// ============================================================================
// === PAGE FLIPS ===
// ============================================================================

namespace {
/// The display whose events drmHandleEvent() dispatches on this thread, as user_data holds the commit serial.
thread_local cVaapiDisplay *dispatchDisplay{};
} // namespace

auto cVaapiDisplay::DrainDrmEvents(int timeoutMs) -> void {
    // Only the display thread may call this (see the DRM fd rule in the file header).
    pollfd entry{.fd = drmFd, .events = POLLIN, .revents = 0};
    if (poll(&entry, 1, timeoutMs) <= 0 || (entry.revents & POLLIN) == 0) {
        return;
    }
    // Null handlers make libdrm skip every event but the page flip.
    drmEventContext context{.version = DRM_EVENT_CONTEXT_VERSION,
                            .vblank_handler = nullptr,
                            .page_flip_handler = HandlePageFlipEvent,
                            .page_flip_handler2 = nullptr,
                            .sequence_handler = nullptr};
    dispatchDisplay = this;
    (void)drmHandleEvent(drmFd, &context);
    dispatchDisplay = nullptr;
}

auto cVaapiDisplay::HandlePageFlipEvent([[maybe_unused]] int fd, [[maybe_unused]] unsigned int seq, unsigned int sec,
                                        unsigned int usec, void *data) -> void {
    // A late event of a commit the watchdog gave up on must not mark the newer frame shown.
    auto *display = dispatchDisplay;
    if (display != nullptr && display->flipPendingSinceMs.load(std::memory_order_relaxed) != 0 &&
        std::bit_cast<uintptr_t>(data) == display->flipSerial) {
        display->scanoutPhaseUs.store((static_cast<int64_t>(sec) * 1'000'000) + usec, std::memory_order_relaxed);
        display->pendingBufferShown.store(true, std::memory_order_release);
        display->flipPendingSinceMs.store(0, std::memory_order_release);
    }
}

[[nodiscard]] auto cVaapiDisplay::WaitForPageFlip(int timeoutMs) -> bool {
    // The display thread drains even during a stream switch, as its flip gate runs ahead of its clearing check; never
    // drain the fd here (see the DRM fd rule in the file header). Best effort: a commit racing importMutex.Lock() can
    // leave a flip in flight.
    const cTimeMs timeout(timeoutMs);
    while (flipPendingSinceMs.load(std::memory_order_acquire) != 0 && !timeout.TimedOut()) {
        if (stopping.load(std::memory_order_relaxed) || !initialized.load(std::memory_order_relaxed)) {
            return true; // teardown: the result no longer matters
        }
        cCondWait::SleepMs(1);
    }
    return flipPendingSinceMs.load(std::memory_order_acquire) == 0;
}
