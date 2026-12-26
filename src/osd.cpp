// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file osd.cpp
 * @brief OSD overlay backed by DRM dumb buffers, scanned out on the OSD plane.
 *
 * Each cVaapiOsd owns one CPU-mappable (dumb) buffer with a KMS framebuffer. Flush() copies VDR's rendered ARGB8888
 * into it and stages it (cVaapiDisplay::SetOsd()) for the display thread's next commit.
 *
 * Threading: Flush() runs on the OSD owner's thread (main, subtitle or dvd player). KMS scans the buffer directly, so
 * it must outlive every commit that references its framebuffer (see ~cVaapiOsd).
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
#include <utility>

// POSIX
#include <sys/mman.h>
#include <sys/types.h>

// DRM/KMS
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
    // Null while detached: skins probe ProvidesTrueColor() in their Start(), before the hardware is up.
    if (const auto *currentDisplay = GetDisplay()) {
        dsyslog("vaapivideo/osd: created OSD provider -- display %ux%u", currentDisplay->GetOutputWidth(),
                currentDisplay->GetOutputHeight());
    } else {
        dsyslog("vaapivideo/osd: created OSD provider -- no display yet");
    }
}

cVaapiOsdProvider::~cVaapiOsdProvider() noexcept {
    // Never clear a registered replacement.
    if (instance_ == this) {
        instance_ = nullptr;
    }

    // OSDs may outlive the provider (a menu open while VDR replaces it): hide, await and free each framebuffer while
    // the display is reachable, then orphan the OSD so that it skips the dead provider.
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
        dsyslog("vaapivideo/osd: destroyed OSD provider -- open_osds=%zu", state_->activeOsds.size());
    }
}

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

auto cVaapiOsdProvider::Register(cVaapiDisplay *display) -> void {
    // The base ctor deletes the previous provider, whose dtor still finds itself in instance_.
    instance_ = new cVaapiOsdProvider(display);
}

// ============================================================================
// === DISPLAY ATTACHMENT ===
// ============================================================================

auto cVaapiOsdProvider::AttachDisplay(cVaapiDisplay *display) noexcept -> void {
    const cMutexLock lock(&state_->mutex); // a Flush() must not straddle the swap
    if (display_.exchange(display, std::memory_order_acq_rel) != display) {
        dsyslog("vaapivideo/osd: attached display");
    }
}

auto cVaapiOsdProvider::DetachDisplay() noexcept -> void {
    // Flush() and ~cVaapiOsd() drive the display under this mutex, so taking it waits them out before the device frees
    // the display. Bounded: no holder waits on this thread.
    const cMutexLock lock(&state_->mutex);
    if (display_.exchange(nullptr, std::memory_order_acq_rel) != nullptr) {
        dsyslog("vaapivideo/osd: detached display");
    }
}

auto cVaapiOsdProvider::ReleaseAllOsdResources() -> void {
    // The mappings and GEM handles hold kernel references that would outlive the close of the DRM fd. The OSD objects
    // stay, as VDR owns them, and do nothing without pixels_.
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
    // Below width*3 the writes would leave the caller's canvas; size_t, as width * 3 could overflow int.
    if (!rgb24 || fbId == 0 || width <= 0 || height <= 0 || stride <= 0 ||
        static_cast<size_t>(stride) < static_cast<size_t>(width) * 3U) [[unlikely]] {
        return;
    }

    const cMutexLock lock(&state_->mutex);
    for (auto *osd : state_->activeOsds) {
        // Only the framebuffer in scanout: background OSDs have buffers too. ReleaseAllOsdResources() leaves pixels_
        // null.
        if (osd->framebufferId_ != fbId || !osd->pixels_) {
            continue;
        }

        const int osdLeft = osd->Left();
        const int osdTop = osd->Top();
        const int osdWidth = static_cast<int>(osd->width_);
        const int osdHeight = static_cast<int>(osd->height_);
        const uint32_t srcStride = osd->stride_;
        const uint8_t *srcBase = osd->pixels_;

        // An OSD may extend past the canvas: negative origin, or a grab smaller than the screen.
        const int x0 = std::max(osdLeft, 0);
        const int y0 = std::max(osdTop, 0);
        const int x1 = std::min(osdLeft + osdWidth, width);
        const int y1 = std::min(osdTop + osdHeight, height);
        if (x0 >= x1 || y0 >= y1) {
            continue;
        }

        for (int y = y0; y < y1; ++y) {
            // DRM_FORMAT_ARGB8888 is little-endian: B, G, R, A in memory.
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
                    // Straight alpha, as on screen: VDR's pixmaps are not premultiplied and the OSD plane blends with
                    // "Coverage".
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

/// No-op OSD for a CreateOsd() that fails. A plain cOsd would do, but its constructor is protected, and its friend
/// cOsdProvider does not extend that to subclasses.
class cVaapiDummyOsd : public cOsd {
  public:
    /// Forwards to cOsd's protected constructor.
    cVaapiDummyOsd(int leftArg, int topArg, uint levelArg) : cOsd(leftArg, topArg, levelArg) {}
};

} // namespace

[[nodiscard]] auto cVaapiOsdProvider::CreateOsd(const int left, const int top, const uint level) -> cOsd * {
    // VDR's cOsdProvider::NewOsd() uses the result unchecked, so every failure returns a cVaapiDummyOsd, not nullptr.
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

    // The size follows only with SetAreas(), so the framebuffer spans from (left, top) to the screen corner; Flush()
    // clips pixmaps that overflow it.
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

    return osd; // cVaapiDisplay::SetOsd() logs it once visible
}

// ============================================================================
// === OSD PLANE ===
// ============================================================================

[[nodiscard]] auto cVaapiOsdProvider::GetDisplay() const noexcept -> cVaapiDisplay * {
    return display_.load(std::memory_order_acquire);
}

auto cVaapiOsdProvider::HideOsd(const uint32_t fbId) -> void {
    if (auto *display = GetDisplay()) [[likely]] {
        // Several OSDs can be alive (a menu over the replay display): destroying a background one must not blank the
        // plane.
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

cVaapiOsd::cVaapiOsd(const int posX, const int posY, const uint osdLevel, const int fd, const int fbWidth,
                     const int fbHeight, cVaapiOsdProvider *provider)
    // Not cOsd::Width()/Height(), which are the SetAreas() extent: width_/height_ are the dumb buffer's.
    : cOsd(posX, posY, osdLevel), drmFd_(fd), height_(static_cast<uint32_t>(fbHeight)), provider_(provider),
      providerState_(provider->state_), width_(static_cast<uint32_t>(fbWidth)) {
    const cMutexLock lock(&providerState_->mutex);
    providerState_->activeOsds.push_back(this);
}

cVaapiOsd::~cVaapiOsd() noexcept {
    // All under the state mutex: ~cVaapiOsdProvider may be freeing the provider once this OSD is untracked.
    const cMutexLock lock(&providerState_->mutex);

    if (auto *provider = provider_.load(std::memory_order_acquire); provider && framebufferId_ != 0) [[likely]] {
        provider->HideOsd(framebufferId_);

        // Strictly hide, await, destroy: removing a framebuffer that is still in scanout makes the kernel disable its
        // plane, and with some drivers the CRTC.
        if (cVaapiDisplay *display = provider->GetDisplay(); display && display->IsInitialized()) {
            display->WaitForOsdHidden(framebufferId_);
        }
    }

    std::erase(providerState_->activeOsds, this);
    DestroyDumbBuffer();
}

// ============================================================================
// === cOsd OVERRIDES (public) ===
// ============================================================================

[[nodiscard]] auto cVaapiOsd::CanHandleAreas(const tArea *areas, const int areaCount) -> eOsdError {
    return cOsd::CanHandleAreas(areas, areaCount);
}

auto cVaapiOsd::Flush() -> void {
    // ReleaseAllOsdResources() unmaps the buffer and ~cVaapiOsdProvider orphans this OSD under the state mutex, so it
    // spans every pixel write. Only other OSD owners and the rare SVDRP grab or detach contend for it, never the
    // display thread.
    const cMutexLock bufferLock(&providerState_->mutex);
    const auto *const provider = provider_.load(std::memory_order_acquire);
    if (!provider || !pixels_) [[unlikely]] {
        return;
    }

    // Not in SetAreas(): the old areas stay until the new ones are drawn.
    if (std::exchange(clearPending_, false)) {
        std::memset(pixels_, 0, mappedSize_);
    }

    // VDR requires LOCK_PIXMAPS around the whole RenderPixmaps() loop (osd.h): a pixmap changed between calls would be
    // skipped or rendered twice.
    bool rendered = false;
    {
        LOCK_PIXMAPS;
        while (auto *pm = dynamic_cast<cPixmapMemory *>(RenderPixmaps())) {
            const cRect vp = pm->ViewPort();
            const uint8_t *src = pm->Data();
            const size_t srcStride = static_cast<size_t>(vp.Width()) * 4;

            // Skins place pixmaps partly off-screen (animated slides); unclamped, the writes would overrun the mapping.
            const int dstX = std::max(vp.X(), 0);
            const int dstY = std::max(vp.Y(), 0);
            const int dstRight = std::min(vp.X() + vp.Width(), static_cast<int>(width_));
            const int dstBottom = std::min(vp.Y() + vp.Height(), static_cast<int>(height_));

            if (dstX < dstRight && dstY < dstBottom) [[likely]] {
                const size_t copyBytes = static_cast<size_t>(dstRight - dstX) * 4;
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

    // Outside LOCK_PIXMAPS: UpdateOsd() takes the osdMutex the display thread takes on every commit, and VDR's global
    // pixmap lock must not wait on that. An inactive OSD (subtitles under a menu) only renders; SetActive(true)
    // publishes it.
    if (rendered || IsTrueColor()) {
        if (rendered && Active()) {
            provider->UpdateOsd(*this);
        }
        return;
    }

    // Legacy 4/8bpp skins: a palette lookup per pixel.
    bool anyDirty = false;
    for (int i = 0; cBitmap *bitmap = GetBitmap(i); ++i) {
        int x1 = 0;
        int y1 = 0;
        int x2 = 0;
        int y2 = 0;
        if (!bitmap->Dirty(x1, y1, x2, y2)) {
            continue;
        }

        // Clamp the dirty rectangle, in bitmap coordinates, to the mapping.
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

[[nodiscard]] auto cVaapiOsd::SetAreas(const tArea *areas, const int areaCount) -> eOsdError {
    // Clearing for a repeated subtitle page would flicker. True color pixmaps may lie outside their area.
    bool stale = IsTrueColor();
    for (int i = 0; const cBitmap *bitmap = GetBitmap(i); ++i) {
        const cRect oldArea(bitmap->X0(), bitmap->Y0(), bitmap->Width(), bitmap->Height());
        stale = stale || i >= areaCount ||
                !cRect(areas[i].x1, areas[i].y1, areas[i].Width(), areas[i].Height()).Contains(oldArea);
    }

    const eOsdError result = cOsd::SetAreas(areas, areaCount);
    if (stale && result == oeOk) {
        clearPending_ = true;
    }
    return result;
}

// ============================================================================
// === cOsd OVERRIDES (protected) ===
// ============================================================================

auto cVaapiOsd::SetActive(const bool on) -> void {
    // VDR calls this from whichever thread opens or closes another OSD: the mutex keeps a Flush() from publishing after
    // the switch, and the pixmaps stay the owner thread's alone.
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
    return true;
}

[[nodiscard]] auto cVaapiOsd::CreateDumbBuffer(const uint32_t fbWidth, const uint32_t fbHeight) -> bool {
    if (drmFd_ < 0) [[unlikely]] {
        esyslog("vaapivideo/osd: cannot create a dumb buffer -- invalid DRM fd");
        return false;
    }

    // Dumb buffers are CPU-mappable on every KMS driver without a GPU API, and always linear, which suits CPU painting.
    drm_mode_create_dumb createRequest{};
    createRequest.width = fbWidth;
    createRequest.height = fbHeight;
    createRequest.bpp = 32;

    if (drmIoctl(drmFd_, DRM_IOCTL_MODE_CREATE_DUMB, &createRequest) < 0) [[unlikely]] {
        esyslog("vaapivideo/osd: DRM_IOCTL_MODE_CREATE_DUMB failed: %s", std::strerror(errno));
        return false;
    }

    gemHandle_ = createRequest.handle;
    stride_ = createRequest.pitch;
    mappedSize_ = createRequest.size;

    // Every bound in Flush() and CompositeOntoRgb24() rests on these, so a buggy driver must not break them.
    if (stride_ < static_cast<size_t>(fbWidth) * 4U || mappedSize_ < static_cast<size_t>(stride_) * fbHeight)
        [[unlikely]] {
        esyslog("vaapivideo/osd: implausible dumb-buffer geometry -- stride=%u size=%zu for %ux%u", stride_,
                mappedSize_, fbWidth, fbHeight);
        DestroyDumbBuffer();
        return false;
    }

    const std::array<uint32_t, 4> handles{gemHandle_, 0, 0, 0};
    const std::array<uint32_t, 4> pitches{stride_, 0, 0, 0};
    const std::array<uint32_t, 4> offsets{};

    if (drmModeAddFB2(drmFd_, fbWidth, fbHeight, DRM_FORMAT_ARGB8888, handles.data(), pitches.data(), offsets.data(),
                      &framebufferId_, 0) < 0) [[unlikely]] {
        esyslog("vaapivideo/osd: drmModeAddFB2 failed: %s", std::strerror(errno));
        DestroyDumbBuffer();
        return false;
    }

    drm_mode_map_dumb mapRequest{};
    mapRequest.handle = gemHandle_;

    if (drmIoctl(drmFd_, DRM_IOCTL_MODE_MAP_DUMB, &mapRequest) < 0) [[unlikely]] {
        esyslog("vaapivideo/osd: DRM_IOCTL_MODE_MAP_DUMB failed: %s", std::strerror(errno));
        DestroyDumbBuffer();
        return false;
    }

    // CompositeOntoRgb24() reads the pixels back, hence PROT_READ.
    pixels_ = static_cast<uint8_t *>(
        mmap(nullptr, mappedSize_, PROT_READ | PROT_WRITE, MAP_SHARED, drmFd_, static_cast<off_t>(mapRequest.offset)));

    if (pixels_ == MAP_FAILED) [[unlikely]] {
        esyslog("vaapivideo/osd: mmap of the dumb buffer failed: %s", std::strerror(errno));
        pixels_ = nullptr;
        DestroyDumbBuffer();
        return false;
    }

    // Zero is fully transparent; the dumb-buffer API does not promise zeroed memory.
    std::memset(pixels_, 0, mappedSize_);
    return true;
}

auto cVaapiOsd::DestroyDumbBuffer() -> void {
    // Reverse allocation order. Each step zeroes its handle, so a second call (ReleaseAllOsdResources(), then
    // ~cVaapiOsd) is a no-op.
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
            drm_mode_destroy_dumb destroyRequest{};
            destroyRequest.handle = gemHandle_;
            (void)drmIoctl(drmFd_, DRM_IOCTL_MODE_DESTROY_DUMB, &destroyRequest);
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
