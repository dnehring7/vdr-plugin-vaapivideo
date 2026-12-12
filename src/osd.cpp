// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file osd.cpp
 * @brief OSD overlay backed by DRM dumb buffers, scanned out on the OSD plane.
 *
 * Each cVaapiOsd owns one CPU-mappable (dumb) GEM buffer + KMS framebuffer. Flush() copies VDR's
 * rendered ARGB8888 into the mmap'd buffer, and the display thread picks up the framebuffer id and
 * geometry (cVaapiDisplay::SetOsd()) on its next atomic commit.
 *
 * Threading: Flush() renders under VDR's LOCK_PIXMAPS on the OSD owner's thread (main, subtitle or dvd
 * player) and calls UpdateOsd() only after releasing it, so the global pixmap lock never waits on the display. KMS
 * scans the dumb buffer directly, so a buffer must outlive every commit that referenced its fbId (see ~cVaapiOsd).
 */

#include "osd.h"
#include "display.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>

// POSIX
#include <sys/mman.h>
#include <sys/types.h>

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
// === OSD PROVIDER ===
// ============================================================================

cVaapiOsdProvider::cVaapiOsdProvider(cVaapiDisplay *const display) : display_(display) {
    // display_ is null under --detached: skins probe ProvidesTrueColor() during VDR Start(), before
    // the hardware is up, and AttachDisplay() wires the display later. Every pixel path checks it.
    if (const auto *currentDisplay = GetDisplay()) {
        dsyslog("vaapivideo/osd: provider created %ux%u (TrueColor only)", currentDisplay->GetOutputWidth(),
                currentDisplay->GetOutputHeight());
    } else {
        dsyslog("vaapivideo/osd: provider created detached (no display yet, TrueColor only)");
    }
}

cVaapiOsdProvider::~cVaapiOsdProvider() noexcept {
    dsyslog("vaapivideo/osd: destroying provider (display=%p)", static_cast<void *>(GetDisplay()));

    // Only if it still names this provider: never clear a registered replacement.
    if (instance_ == this) {
        instance_ = nullptr;
    }

    // cVaapiOsd objects may outlive the provider (an open menu when VDR's cOsdProvider ctor deletes
    // it): hide, await and free each framebuffer while a display is still reachable (scanout rule,
    // see ~cVaapiOsd), then orphan the OSD so Flush()/~cVaapiOsd skip the dead provider. The mutex
    // also waits out an in-flight Flush().
    {
        const cMutexLock lock(&state_->mutex);
        for (auto *osd : state_->activeOsds) {
            if (const uint32_t fbId = osd->framebufferId_; fbId != 0) {
                HideOsd(fbId);
                if (auto *display = GetDisplay(); display && display->IsInitialized()) {
                    display->WaitForOsdHidden(fbId);
                }
            }
            osd->DestroyDumbBuffer();
            osd->provider_.store(nullptr, std::memory_order_release);
        }
        if (!state_->activeOsds.empty()) {
            isyslog("vaapivideo/osd: provider destroyed with %zu OSDs still alive -- orphaned",
                    state_->activeOsds.size());
        }
    }

    dsyslog("vaapivideo/osd: provider destroyed");
}

// ============================================================================
// === REGISTRATION ===
// ============================================================================

auto cVaapiOsdProvider::Register(cVaapiDisplay *display) -> void {
    // The new provider's base ctor deletes a previous one, whose dtor still finds itself in instance_.
    instance_ = new cVaapiOsdProvider(display);
}

// ============================================================================
// === DISPLAY ATTACHMENT ===
// ============================================================================

auto cVaapiOsdProvider::AttachDisplay(cVaapiDisplay *display) noexcept -> void {
    const cMutexLock lock(&state_->mutex); // same lock as DetachDisplay: a Flush must not straddle the swap
    auto *oldDisplay = display_.exchange(display, std::memory_order_acq_rel);
    dsyslog("vaapivideo/osd: attaching display %p (was %p)", static_cast<void *>(display),
            static_cast<void *>(oldDisplay));
}

auto cVaapiOsdProvider::DetachDisplay() noexcept -> void {
    // Flush() and ~cVaapiOsd() drive the display under this mutex, so taking it waits out an
    // in-flight flush that DetachHardware() would otherwise free the display under. Bounded: nothing
    // held under that mutex waits on this thread.
    const cMutexLock lock(&state_->mutex);
    auto *oldDisplay = display_.exchange(nullptr, std::memory_order_acq_rel);
    dsyslog("vaapivideo/osd: detaching display (was %p)", static_cast<void *>(oldDisplay));
}

auto cVaapiOsdProvider::ReleaseAllOsdResources() -> void {
    // From cVaapiDevice::DetachHardware() before drmDropMaster: the mappings and GEM handles hold
    // kernel refs that would outlive the fd close. The cVaapiOsd objects stay alive (VDR owns them)
    // as no-ops (pixels_ == nullptr) until VDR destroys them.
    const cMutexLock lock(&state_->mutex);
    for (auto *osd : state_->activeOsds) {
        osd->DestroyDumbBuffer();
    }
    dsyslog("vaapivideo/osd: released DRM resources for %zu active OSDs", state_->activeOsds.size());
}

// ============================================================================
// === SCREEN GRAB ===
// ============================================================================

auto cVaapiOsdProvider::CompositeOntoRgb24(uint8_t *rgb24, const int width, const int height, const int stride,
                                           const uint32_t fbId) -> void {
    // A pitch below width*3 would push row offsets out of the caller's canvas; size_t because
    // width * 3 could overflow int.
    if (!rgb24 || fbId == 0 || width <= 0 || height <= 0 || stride <= 0 ||
        static_cast<size_t>(stride) < static_cast<size_t>(width) * 3U) [[unlikely]] {
        return;
    }

    const cMutexLock lock(&state_->mutex);
    for (auto *osd : state_->activeOsds) {
        // Only the framebuffer in scanout, not background OSDs whose buffers are allocated but
        // hidden; pixels_ is null once ReleaseAllOsdResources() freed the buffer (SVDRP DETA).
        if (osd->framebufferId_ != fbId || !osd->pixels_) {
            continue;
        }

        const int osdLeft = osd->Left();
        const int osdTop = osd->Top();
        const int osdW = static_cast<int>(osd->width_);
        const int osdH = static_cast<int>(osd->height_);
        const uint32_t srcStride = osd->stride_;
        const uint8_t *srcBase = osd->pixels_;

        // Clip to the canvas: an OSD may extend past it (negative origin, or a capture smaller than
        // the screen).
        const int x0 = std::max(osdLeft, 0);
        const int y0 = std::max(osdTop, 0);
        const int x1 = std::min(osdLeft + osdW, width);
        const int y1 = std::min(osdTop + osdH, height);
        if (x0 >= x1 || y0 >= y1) {
            continue;
        }

        for (int y = y0; y < y1; ++y) {
            // DRM_FORMAT_ARGB8888 is little-endian: byte order in memory is B, G, R, A.
            const uint8_t *src =
                srcBase + (static_cast<size_t>(y - osdTop) * srcStride) + (static_cast<size_t>(x0 - osdLeft) * 4);
            uint8_t *dst =
                rgb24 + (static_cast<size_t>(y) * static_cast<size_t>(stride)) + (static_cast<size_t>(x0) * 3);
            for (int x = x0; x < x1; ++x) {
                const uint8_t a = src[3];
                if (a == 0) {
                    // fully transparent: keep the video pixel
                } else if (a == 255) {
                    dst[0] = src[2]; // R
                    dst[1] = src[1]; // G
                    dst[2] = src[0]; // B
                } else {
                    // Straight alpha, as on screen: VDR's pixmaps are not premultiplied and the OSD
                    // plane uses pixel blend mode "Coverage".
                    const uint16_t na = 255U - a;
                    dst[0] = static_cast<uint8_t>(((src[2] * a) + (dst[0] * na) + 127) / 255);
                    dst[1] = static_cast<uint8_t>(((src[1] * a) + (dst[1] * na) + 127) / 255);
                    dst[2] = static_cast<uint8_t>(((src[0] * a) + (dst[2] * na) + 127) / 255);
                }
                src += 4;
                dst += 3;
            }
        }
        return; // exactly one OSD matches fbId
    }
}

// ============================================================================
// === cOsdProvider OVERRIDES ===
// ============================================================================

namespace {

/// No-op OSD that CreateOsd() returns when it cannot make a real one. cOsd's constructor is
/// protected, and its friend cOsdProvider does not extend to subclasses, so `new cOsd(...)` does
/// not compile here; a plain cOsd shows nothing.
class cVaapiDummyOsd : public cOsd {
  public:
    /// Forwards to cOsd's protected constructor.
    cVaapiDummyOsd(int leftArg, int topArg, uint levelArg) : cOsd(leftArg, topArg, levelArg) {}
};

} // namespace

[[nodiscard]] auto cVaapiOsdProvider::CreateOsd(const int left, const int top, const uint level) -> cOsd * {
    // VDR's cOsdProvider::NewOsd() (vdr/osd.c ~2290) returns our result unchecked, nullptr
    // included; its own dummy is only for the no-provider case. So every failure returns a
    // cVaapiDummyOsd, the same kind of no-op.
    const auto *display = GetDisplay();
    if (!display || !display->IsInitialized()) [[unlikely]] {
        dsyslog("vaapivideo/osd: CreateOsd() while detached -- dummy OSD");
        return new cVaapiDummyOsd(left, top, level);
    }

    const int drmFd = display->GetDrmFd();
    if (drmFd < 0) [[unlikely]] {
        esyslog("vaapivideo/osd: cannot create the OSD -- invalid DRM fd, using a dummy");
        return new cVaapiDummyOsd(left, top, level);
    }

    // CreateOsd() gets no size (cOsd's Width()/Height() follow later from SetAreas()), so the FB
    // spans (left, top) to the screen corner. Flush() clips any pixmap that overflows it.
    const auto screenWidth = static_cast<int>(display->GetOutputWidth());
    const auto screenHeight = static_cast<int>(display->GetOutputHeight());
    const int osdWidth = screenWidth - left;
    const int osdHeight = screenHeight - top;

    if (osdWidth <= 0 || osdHeight <= 0) [[unlikely]] {
        esyslog("vaapivideo/osd: cannot create a %dx%d OSD -- invalid size, using a dummy", osdWidth, osdHeight);
        return new cVaapiDummyOsd(left, top, level);
    }

    auto *osd = new cVaapiOsd(left, top, level, drmFd, osdWidth, osdHeight, this);
    if (!osd->Allocate()) [[unlikely]] {
        esyslog("vaapivideo/osd: cannot create the OSD -- out of memory, using a dummy");
        delete osd;
        return new cVaapiDummyOsd(left, top, level);
    }

    dsyslog("vaapivideo/osd: CreateOsd() fbId=%u %dx%d at (%d,%d) level=%u", osd->GetFramebufferId(), osdWidth,
            osdHeight, left, top, level);
    return osd;
}

// ============================================================================
// === OSD PLANE ===
// ============================================================================

[[nodiscard]] auto cVaapiOsdProvider::GetDisplay() const noexcept -> cVaapiDisplay * {
    return display_.load(std::memory_order_acquire);
}

auto cVaapiOsdProvider::HideOsd(const uint32_t fbId) -> void {
    if (auto *display = GetDisplay()) [[likely]] {
        // Several cVaapiOsds can be alive (a menu over the replay display); destroying a background
        // one must not blank the plane.
        display->ClearOsdIfActive(fbId);
    }
}

auto cVaapiOsdProvider::UpdateOsd(cVaapiOsd &osd) const -> void {
    auto *display = GetDisplay();
    if (!display) [[unlikely]] {
        return;
    }

    display->SetOsd({.fbId = osd.GetFramebufferId(),
                     .height = static_cast<uint32_t>(osd.GetFramebufferHeight()),
                     .width = static_cast<uint32_t>(osd.GetFramebufferWidth()),
                     .x = osd.Left(),
                     .y = osd.Top()});
}

// ============================================================================
// === OSD ===
// ============================================================================

cVaapiOsd::cVaapiOsd(const int posX, const int posY, const uint lvl, const int fd, const int fbWidth,
                     const int fbHeight, cVaapiOsdProvider *provider)
    // Not cOsd::Width()/Height(): those are the SetAreas() extent (0 until a skin sets areas).
    // width_/height_ are the dumb-buffer extent (screen minus OSD origin).
    : cOsd(posX, posY, lvl), drmFd_(fd), height_(static_cast<uint32_t>(fbHeight)), provider_(provider),
      providerState_(provider->state_), width_(static_cast<uint32_t>(fbWidth)) {
    const cMutexLock lock(&providerState_->mutex);
    providerState_->activeOsds.push_back(this);
}

cVaapiOsd::~cVaapiOsd() noexcept {
    uint32_t logFbId = 0;
    {
        // The whole teardown under the state mutex: no window where this OSD is untracked yet still
        // touches a provider that ~cVaapiOsdProvider may be freeing.
        const cMutexLock lock(&providerState_->mutex);

        if (auto *provider = provider_.load(std::memory_order_acquire); provider && framebufferId_ != 0) [[likely]] {
            provider->HideOsd(framebufferId_);

            // Strictly hide -> await -> destroy: KMS scans the buffer until the next commit lands,
            // so freeing it before WaitForOsdHidden() returns lets the kernel read freed memory.
            if (cVaapiDisplay *display = provider->GetDisplay(); display && display->IsInitialized()) {
                display->WaitForOsdHidden(framebufferId_);
            }
        }

        std::erase(providerState_->activeOsds, this);
        logFbId = framebufferId_; // capture before DestroyDumbBuffer() zeroes it
        DestroyDumbBuffer();
    }
    dsyslog("vaapivideo/osd: destroyed fbId=%u", logFbId);
}

// ============================================================================
// === cOsd OVERRIDES ===
// ============================================================================

[[nodiscard]] auto cVaapiOsd::CanHandleAreas(const tArea *areas, const int numAreas) -> eOsdError {
    return cOsd::CanHandleAreas(areas, numAreas);
}

auto cVaapiOsd::Flush() -> void {
    // The state mutex spans every pixel write: ReleaseAllOsdResources() (SVDRP DETA thread) unmaps
    // the buffer and ~cVaapiOsdProvider orphans this OSD, both under it, so pixels_/provider_ stay
    // valid for the whole flush. Cheap across UpdateOsd(): only other OSD owners and the rare SVDRP
    // grab/detach contend it, never the display thread.
    const cMutexLock bufferLock(&providerState_->mutex);
    const auto *const provider = provider_.load(std::memory_order_acquire);
    if (!provider || !pixels_) [[unlikely]] {
        return;
    }

    // LOCK_PIXMAPS spans the whole RenderPixmaps() loop, as VDR requires (osd.h): a pixmap changed
    // between calls would be skipped or rendered twice.
    bool rendered = false;
    {
        LOCK_PIXMAPS;
        while (auto *pm = dynamic_cast<cPixmapMemory *>(RenderPixmaps())) {
            const cRect vp = pm->ViewPort();
            const uint8_t *src = pm->Data();
            const size_t srcStride = static_cast<size_t>(vp.Width()) * 4;

            // Skins place pixmaps partly off-screen (animated slides); clamp to the FB or the
            // writes overrun mappedSize_.
            const int dstX = std::max(vp.X(), 0);
            const int dstY = std::max(vp.Y(), 0);
            const int dstRight = std::min(vp.X() + vp.Width(), static_cast<int>(width_));
            const int dstBottom = std::min(vp.Y() + vp.Height(), static_cast<int>(height_));

            if (dstX < dstRight && dstY < dstBottom) [[likely]] {
                const size_t copyBytes = static_cast<size_t>(dstRight - dstX) * 4;
                // Step by stride_, the driver's pitch, which may exceed width_*4 (row padding).
                uint8_t *dst = pixels_ + (static_cast<size_t>(dstY) * stride_) + (static_cast<size_t>(dstX) * 4);
                const uint8_t *srcRow =
                    src + (static_cast<size_t>(dstY - vp.Y()) * srcStride) + (static_cast<size_t>(dstX - vp.X()) * 4);
                for (int y = dstY; y < dstBottom; ++y) {
                    std::memcpy(dst, srcRow, copyBytes);
                    dst += stride_;
                    srcRow += srcStride;
                }
                rendered = true;
            }
            DestroyPixmap(pm);
        }
    }

    // Outside LOCK_PIXMAPS: UpdateOsd() takes the display's osdMutex, which the display thread also
    // takes on every commit, and VDR's global pixmap lock must not wait on that. Only fbId and
    // geometry go over; KMS scans the dumb buffer directly. An inactive OSD (subtitles under a menu) still
    // renders into its own buffer but leaves the plane to the active one; SetActive(true) publishes it.
    if (rendered || IsTrueColor()) {
        if (rendered && Active()) {
            provider->UpdateOsd(*this);
        }
        return;
    }

    // Indexed-color fallback for legacy 4/8bpp skins: a per-pixel palette lookup, slow but unavoidable.
    bool anyDirty = false;
    for (int i = 0; cBitmap *bitmap = GetBitmap(i); ++i) {
        int x1 = 0;
        int y1 = 0;
        int x2 = 0;
        int y2 = 0;
        if (!bitmap->Dirty(x1, y1, x2, y2)) {
            continue;
        }

        // Bitmap-local (x,y) is FB (bmpX0+x, bmpY0+y); clamp the dirty rect to the mapping.
        const int bmpX0 = bitmap->X0();
        const int bmpY0 = bitmap->Y0();
        const int cx1 = std::max(x1, -bmpX0);
        const int cy1 = std::max(y1, -bmpY0);
        const int cx2 = std::min(x2, static_cast<int>(width_) - 1 - bmpX0);
        const int cy2 = std::min(y2, static_cast<int>(height_) - 1 - bmpY0);

        if (cx1 <= cx2 && cy1 <= cy2) {
            for (int y = cy1; y <= cy2; ++y) {
                uint8_t *dstRow =
                    pixels_ + (static_cast<size_t>(bmpY0 + y) * stride_) + (static_cast<size_t>(bmpX0 + cx1) * 4);
                for (int x = cx1; x <= cx2; ++x) {
                    const tColor color = bitmap->GetColor(x, y);
                    std::memcpy(dstRow, &color, sizeof(uint32_t));
                    dstRow += 4;
                }
            }
            anyDirty = true;
        }
        bitmap->Clean();
    }

    if (anyDirty && Active()) {
        provider->UpdateOsd(*this);
    }
}

auto cVaapiOsd::SetActive(const bool on) -> void {
    // VDR calls this from whichever thread opens or closes another OSD. Under Flush()'s mutex, a flush
    // never publishes after the switch, and the owner's thread alone touches the pixmaps.
    const cMutexLock lock(&providerState_->mutex);
    if (on == Active()) {
        return;
    }
    cOsd::SetActive(on);
    if (auto *provider = provider_.load(std::memory_order_acquire); provider && framebufferId_ != 0) {
        if (on) {
            provider->UpdateOsd(*this);
        } else {
            provider->HideOsd(framebufferId_);
        }
    }
}

// ============================================================================
// === DUMB BUFFER ===
// ============================================================================

[[nodiscard]] auto cVaapiOsd::Allocate() -> bool {
    if (!CreateDumbBuffer(width_, height_)) [[unlikely]] {
        esyslog("vaapivideo/osd: failed to allocate the dumb buffer");
        return false;
    }

    dsyslog("vaapivideo/osd: Allocate() %ux%u fbId=%u stride=%u", width_, height_, framebufferId_, stride_);
    return true;
}

[[nodiscard]] auto cVaapiOsd::CreateDumbBuffer(const uint32_t fbWidth, const uint32_t fbHeight) -> bool {
    if (drmFd_ < 0) [[unlikely]] {
        esyslog("vaapivideo/osd: cannot create a dumb buffer -- invalid DRM fd");
        return false;
    }

    // Dumb buffers: CPU-mappable on every KMS driver, no GPU API. Always linear (no tiling or
    // compression), which suits a buffer the CPU paints.
    drm_mode_create_dumb createReq{};
    createReq.width = fbWidth;
    createReq.height = fbHeight;
    createReq.bpp = 32;

    if (drmIoctl(drmFd_, DRM_IOCTL_MODE_CREATE_DUMB, &createReq) < 0) [[unlikely]] {
        esyslog("vaapivideo/osd: DRM_IOCTL_MODE_CREATE_DUMB failed: %s", std::strerror(errno));
        return false;
    }

    gemHandle_ = createReq.handle;
    // The driver's pitch verbatim: fbWidth*4 misses hardware row padding.
    stride_ = createReq.pitch;
    mappedSize_ = createReq.size;

    // Every Flush()/CompositeOntoRgb24() bound rests on pitch >= width*4 and size >= pitch*height;
    // the kernel guarantees both, but check once rather than trust a buggy driver.
    if (stride_ < static_cast<size_t>(fbWidth) * 4U || mappedSize_ < static_cast<size_t>(stride_) * fbHeight)
        [[unlikely]] {
        esyslog("vaapivideo/osd: implausible dumb-buffer geometry stride=%u size=%zu for %ux%u", stride_, mappedSize_,
                fbWidth, fbHeight);
        DestroyDumbBuffer();
        return false;
    }

    // ARGB8888 is single-plane: only handles[0] is set.
    const std::array<uint32_t, 4> handles{gemHandle_, 0, 0, 0};
    const std::array<uint32_t, 4> pitches{stride_, 0, 0, 0};
    const std::array<uint32_t, 4> offsets{};

    if (drmModeAddFB2(drmFd_, fbWidth, fbHeight, DRM_FORMAT_ARGB8888, handles.data(), pitches.data(), offsets.data(),
                      &framebufferId_, 0) < 0) [[unlikely]] {
        esyslog("vaapivideo/osd: drmModeAddFB2 failed: %s", std::strerror(errno));
        DestroyDumbBuffer();
        return false;
    }

    drm_mode_map_dumb mapReq{};
    mapReq.handle = gemHandle_;

    if (drmIoctl(drmFd_, DRM_IOCTL_MODE_MAP_DUMB, &mapReq) < 0) [[unlikely]] {
        esyslog("vaapivideo/osd: DRM_IOCTL_MODE_MAP_DUMB failed: %s", std::strerror(errno));
        DestroyDumbBuffer();
        return false;
    }

    // PROT_READ too: CompositeOntoRgb24() reads the pixels back for screen grabs.
    pixels_ = static_cast<uint8_t *>(
        mmap(nullptr, mappedSize_, PROT_READ | PROT_WRITE, MAP_SHARED, drmFd_, static_cast<off_t>(mapReq.offset)));

    if (pixels_ == MAP_FAILED) [[unlikely]] {
        esyslog("vaapivideo/osd: mmap of the dumb buffer failed: %s", std::strerror(errno));
        pixels_ = nullptr;
        DestroyDumbBuffer();
        return false;
    }

    // Zero = fully transparent ARGB; the dumb-buffer API does not promise zeroed memory.
    std::memset(pixels_, 0, mappedSize_);
    return true;
}

auto cVaapiOsd::DestroyDumbBuffer() -> void {
    // Reverse allocation order. drmModeRmFB MUST precede destroy_dumb: the kernel WARN_ON()s if the
    // GEM handle still has an FB attached. Each step zeroes its handle, so a second call
    // (ReleaseAllOsdResources(), then ~cVaapiOsd) is a no-op.
    if (pixels_) [[likely]] {
        munmap(pixels_, mappedSize_);
        pixels_ = nullptr;
    }

    if (drmFd_ >= 0) [[likely]] {
        if (framebufferId_ != 0) {
            drmModeRmFB(drmFd_, framebufferId_);
            framebufferId_ = 0;
        }
        if (gemHandle_ != 0) {
            drm_mode_destroy_dumb destroyReq{};
            destroyReq.handle = gemHandle_;
            (void)drmIoctl(drmFd_, DRM_IOCTL_MODE_DESTROY_DUMB, &destroyReq);
            gemHandle_ = 0;
        }
    }
}

// ============================================================================
// === FRAMEBUFFER GEOMETRY ===
// ============================================================================

[[nodiscard]] auto cVaapiOsd::GetFramebufferHeight() const noexcept -> int { return static_cast<int>(height_); }

[[nodiscard]] auto cVaapiOsd::GetFramebufferId() const noexcept -> uint32_t { return framebufferId_; }

[[nodiscard]] auto cVaapiOsd::GetFramebufferWidth() const noexcept -> int { return static_cast<int>(width_); }
