// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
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
#include "kms.h"

// C++ Standard Library
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>

// POSIX
#include <sys/mman.h>
#include <sys/types.h>

// DRM/KMS
#include <libdrm/drm.h>
#include <libdrm/drm_fourcc.h>
#include <libdrm/drm_mode.h>
#include <xf86drm.h>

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

cVaapiOsdProvider::cVaapiOsdProvider(cVaapiDisplay *const displayArg) : display(displayArg) {
    // Null while detached: skins probe ProvidesTrueColor() in their Start(), before the hardware is up.
    if (const auto *currentDisplay = GetDisplay()) {
        const auto output = currentDisplay->GetOutput();
        dsyslog("vaapivideo/osd: created OSD provider -- display %ux%u", output.width, output.height);
    } else {
        dsyslog("vaapivideo/osd: created OSD provider -- no display yet");
    }
}

cVaapiOsdProvider::~cVaapiOsdProvider() noexcept {
    // Never clear a registered replacement.
    if (instance == this) {
        instance = nullptr;
    }

    // OSDs may outlive the provider (a menu open while VDR replaces it): hide, await and free each framebuffer while
    // the display is reachable, then orphan the OSD so that it skips the dead provider.
    {
        const cMutexLock lock(&state->mutex);
        for (auto *osd : state->activeOsds) {
            if (const uint32_t fbId = osd->buffer.fb.fbId; fbId != 0) {
                HideOsd(fbId);
                if (auto *currentDisplay = GetDisplay(); currentDisplay && currentDisplay->IsInitialized()) {
                    currentDisplay->WaitForOsdHidden(fbId);
                }
            }
            osd->ReleaseBuffer();
            osd->provider.store(nullptr, std::memory_order_release);
        }
        dsyslog("vaapivideo/osd: destroyed OSD provider -- open_osds=%zu", state->activeOsds.size());
    }
}

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

auto cVaapiOsdProvider::Register(cVaapiDisplay *displayArg) -> void {
    // The base ctor deletes the previous provider, whose dtor still finds itself in instance.
    instance = new cVaapiOsdProvider(displayArg);
}

// ============================================================================
// === DISPLAY ATTACHMENT ===
// ============================================================================

auto cVaapiOsdProvider::AttachDisplay(cVaapiDisplay *displayArg) noexcept -> void {
    const cMutexLock lock(&state->mutex); // a Flush() must not straddle the swap
    if (display.exchange(displayArg, std::memory_order_acq_rel) != displayArg) {
        dsyslog("vaapivideo/osd: attached display");
    }
}

auto cVaapiOsdProvider::DetachDisplay() noexcept -> void {
    // Flush() and ~cVaapiOsd() drive the display under this mutex, so taking it waits them out before the device frees
    // the display. Bounded: no holder waits on this thread.
    const cMutexLock lock(&state->mutex);
    if (display.exchange(nullptr, std::memory_order_acq_rel) != nullptr) {
        dsyslog("vaapivideo/osd: detached display");
    }
}

auto cVaapiOsdProvider::ReleaseAllOsdResources() -> void {
    // The mappings and GEM handles hold kernel references that would outlive the close of the DRM fd. The OSD objects
    // stay, as VDR owns them, and do nothing without pixels.
    const cMutexLock lock(&state->mutex);
    for (auto *osd : state->activeOsds) {
        osd->ReleaseBuffer();
    }
    dsyslog("vaapivideo/osd: released DRM resources for %zu active OSDs", state->activeOsds.size());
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

    const cMutexLock lock(&state->mutex);
    for (auto *osd : state->activeOsds) {
        // Only the framebuffer in scanout: background OSDs have buffers too. ReleaseAllOsdResources() leaves pixels
        // null.
        if (osd->buffer.fb.fbId != fbId || !osd->pixels) {
            continue;
        }

        const int osdLeft = osd->Left();
        const int osdTop = osd->Top();
        const int osdWidth = static_cast<int>(osd->buffer.fb.width);
        const int osdHeight = static_cast<int>(osd->buffer.fb.height);
        const uint32_t srcStride = osd->buffer.pitch;
        const uint8_t *srcBase = osd->pixels;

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
                const uint8_t alpha = src[3];
                if (alpha == 0) {
                    // fully transparent: keep the video pixel
                } else if (alpha == 255) {
                    dst[0] = src[2]; // R
                    dst[1] = src[1]; // G
                    dst[2] = src[0]; // B
                } else {
                    // Straight alpha, as on screen: VDR's pixmaps are not premultiplied and the OSD plane blends with
                    // "Coverage".
                    const uint16_t inverse = 255U - alpha;
                    dst[0] = static_cast<uint8_t>(((src[2] * alpha) + (dst[0] * inverse) + 127) / 255);
                    dst[1] = static_cast<uint8_t>(((src[1] * alpha) + (dst[1] * inverse) + 127) / 255);
                    dst[2] = static_cast<uint8_t>(((src[0] * alpha) + (dst[2] * inverse) + 127) / 255);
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
    // A detach would free the display in use here.
    const cMutexLock lock(&state->mutex);
    // VDR's cOsdProvider::NewOsd() uses the result unchecked, so every failure returns a cVaapiDummyOsd, not nullptr.
    const auto *currentDisplay = GetDisplay();
    if (!currentDisplay || !currentDisplay->IsInitialized()) [[unlikely]] {
        dsyslog("vaapivideo/osd: CreateOsd() while detached -- dummy OSD");
        return new cVaapiDummyOsd(left, top, level);
    }

    // The size follows only with SetAreas(), so the framebuffer spans from (left, top) to the screen corner; Flush()
    // clips pixmaps that overflow it.
    const auto output = currentDisplay->GetOutput();
    const int fbWidth = static_cast<int>(output.width) - left;
    const int fbHeight = static_cast<int>(output.height) - top;
    if (fbWidth <= 0 || fbHeight <= 0) [[unlikely]] {
        esyslog("vaapivideo/osd: cannot create a %dx%d OSD -- invalid size, using a dummy", fbWidth, fbHeight);
        return new cVaapiDummyOsd(left, top, level);
    }

    auto osd = std::make_unique<cVaapiOsd>(left, top, level, this);
    if (!osd->CreateBuffer(currentDisplay->GetDrmFd(), static_cast<uint32_t>(fbWidth), static_cast<uint32_t>(fbHeight)))
        [[unlikely]] {
        esyslog("vaapivideo/osd: cannot create the OSD -- no buffer, using a dummy");
        return new cVaapiDummyOsd(left, top, level);
    }
    return osd.release(); // VDR owns it; cVaapiDisplay::SetOsd() logs it once visible
}

// ============================================================================
// === OSD PLANE ===
// ============================================================================

[[nodiscard]] auto cVaapiOsdProvider::GetDisplay() const noexcept -> cVaapiDisplay * {
    return display.load(std::memory_order_acquire);
}

auto cVaapiOsdProvider::HideOsd(const uint32_t fbId) -> void {
    if (auto *currentDisplay = GetDisplay()) [[likely]] {
        // Several OSDs can be alive (a menu over the replay display): destroying a background one must not blank the
        // plane.
        currentDisplay->ClearOsdIfActive(fbId);
    }
}

auto cVaapiOsdProvider::UpdateOsd(cVaapiOsd &osd) const -> void {
    auto *currentDisplay = GetDisplay();
    if (!currentDisplay) [[unlikely]] {
        return;
    }

    const DrmFramebuffer &fb = osd.buffer.fb;
    currentDisplay->SetOsd({.fbId = fb.fbId, .height = fb.height, .width = fb.width, .x = osd.Left(), .y = osd.Top()});
}

// ============================================================================
// === OSD ===
// ============================================================================

cVaapiOsd::cVaapiOsd(const int leftArg, const int topArg, const uint levelArg, cVaapiOsdProvider *providerArg)
    : cOsd(leftArg, topArg, levelArg), provider(providerArg), providerState(providerArg->state) {
    const cMutexLock lock(&providerState->mutex);
    providerState->activeOsds.push_back(this);
}

cVaapiOsd::~cVaapiOsd() noexcept {
    // All under the state mutex: ~cVaapiOsdProvider may be freeing the provider once this OSD is untracked.
    const cMutexLock lock(&providerState->mutex);

    const uint32_t fbId = buffer.fb.fbId;
    if (auto *currentProvider = provider.load(std::memory_order_acquire); currentProvider && fbId != 0) [[likely]] {
        currentProvider->HideOsd(fbId);

        // Strictly hide, await, destroy: removing a framebuffer that is still in scanout makes the kernel disable its
        // plane, and with some drivers the CRTC.
        if (cVaapiDisplay *display = currentProvider->GetDisplay(); display && display->IsInitialized()) {
            display->WaitForOsdHidden(fbId);
        }
    }

    std::erase(providerState->activeOsds, this);
    ReleaseBuffer();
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
    const cMutexLock bufferLock(&providerState->mutex);
    const auto *const currentProvider = provider.load(std::memory_order_acquire);
    if (!currentProvider || !pixels) [[unlikely]] {
        return;
    }

    // Not in SetAreas(): the old areas stay until the new ones are drawn.
    if (std::exchange(clearPending, false)) {
        std::memset(pixels, 0, buffer.sizeBytes);
    }
    const auto fbWidth = static_cast<int>(buffer.fb.width);
    const auto fbHeight = static_cast<int>(buffer.fb.height);
    const size_t stride = buffer.pitch;

    // VDR requires LOCK_PIXMAPS around the whole RenderPixmaps() loop (osd.h): a pixmap changed between calls would be
    // skipped or rendered twice.
    bool rendered = false;
    {
        LOCK_PIXMAPS;
        while (auto *pixmap = dynamic_cast<cPixmapMemory *>(RenderPixmaps())) {
            const cRect viewport = pixmap->ViewPort();
            const uint8_t *src = pixmap->Data();
            const size_t srcStride = static_cast<size_t>(viewport.Width()) * 4;

            // Skins place pixmaps partly off-screen (animated slides); unclamped, the writes would overrun the mapping.
            const int dstX = std::max(viewport.X(), 0);
            const int dstY = std::max(viewport.Y(), 0);
            const int dstRight = std::min(viewport.X() + viewport.Width(), fbWidth);
            const int dstBottom = std::min(viewport.Y() + viewport.Height(), fbHeight);

            if (dstX < dstRight && dstY < dstBottom) [[likely]] {
                const size_t copyBytes = static_cast<size_t>(dstRight - dstX) * 4;
                uint8_t *dst = pixels + (static_cast<size_t>(dstY) * stride) + (static_cast<size_t>(dstX) * 4);
                const uint8_t *srcRow = src + (static_cast<size_t>(dstY - viewport.Y()) * srcStride) +
                                        (static_cast<size_t>(dstX - viewport.X()) * 4);
                for (int y = dstY; y < dstBottom; ++y) {
                    std::memcpy(dst, srcRow, copyBytes);
                    dst += stride;
                    srcRow += srcStride;
                }
                rendered = true;
            }
            DestroyPixmap(pixmap);
        }
    }

    // Outside LOCK_PIXMAPS: UpdateOsd() takes the osdMutex the display thread takes on every commit, and VDR's global
    // pixmap lock must not wait on that. An inactive OSD (subtitles under a menu) only renders; SetActive(true)
    // publishes it.
    if (rendered || IsTrueColor()) {
        if (rendered && Active()) {
            currentProvider->UpdateOsd(*this);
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
        const int bitmapX0 = bitmap->X0();
        const int bitmapY0 = bitmap->Y0();
        const int cx1 = std::max(x1, -bitmapX0);
        const int cy1 = std::max(y1, -bitmapY0);
        const int cx2 = std::min(x2, fbWidth - 1 - bitmapX0);
        const int cy2 = std::min(y2, fbHeight - 1 - bitmapY0);

        if (cx1 <= cx2 && cy1 <= cy2) {
            for (int y = cy1; y <= cy2; ++y) {
                uint8_t *dstRow =
                    pixels + (static_cast<size_t>(bitmapY0 + y) * stride) + (static_cast<size_t>(bitmapX0 + cx1) * 4);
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
        currentProvider->UpdateOsd(*this);
    }
}

[[nodiscard]] auto cVaapiOsd::SetAreas(const tArea *areas, const int areaCount) -> eOsdError {
    // Clearing for a repeated subtitle page would flicker. True color pixmaps may lie outside their area.
    bool stale = IsTrueColor();
    for (int i = 0; const cBitmap *bitmap = GetBitmap(i); ++i) {
        const cRect prevArea(bitmap->X0(), bitmap->Y0(), bitmap->Width(), bitmap->Height());
        stale = stale || i >= areaCount ||
                !cRect(areas[i].x1, areas[i].y1, areas[i].Width(), areas[i].Height()).Contains(prevArea);
    }

    const eOsdError result = cOsd::SetAreas(areas, areaCount);
    if (stale && result == oeOk) {
        clearPending = true;
    }
    return result;
}

// ============================================================================
// === cOsd OVERRIDES (protected) ===
// ============================================================================

auto cVaapiOsd::SetActive(const bool on) -> void {
    // VDR calls this from whichever thread opens or closes another OSD: the mutex keeps a Flush() from publishing after
    // the switch, and the pixmaps stay the owner thread's alone.
    const cMutexLock lock(&providerState->mutex);
    if (on == Active()) {
        return;
    }
    cOsd::SetActive(on);
    if (auto *currentProvider = provider.load(std::memory_order_acquire); currentProvider && pixels) {
        if (on) {
            currentProvider->UpdateOsd(*this);
        } else {
            currentProvider->HideOsd(buffer.fb.fbId);
        }
    }
}

// ============================================================================
// === DUMB BUFFER ===
// ============================================================================

[[nodiscard]] auto cVaapiOsd::CreateBuffer(int drmFd, uint32_t fbWidth, uint32_t fbHeight) -> bool {
    buffer = CreateDumbFramebuffer(drmFd, fbWidth, fbHeight, DRM_FORMAT_ARGB8888);
    if (buffer.fb.fbId == 0) [[unlikely]] {
        return false;
    }
    drm_mode_map_dumb request{};
    request.handle = buffer.fb.gemHandle;
    if (drmIoctl(drmFd, DRM_IOCTL_MODE_MAP_DUMB, &request) != 0) [[unlikely]] {
        esyslog("vaapivideo/osd: DRM_IOCTL_MODE_MAP_DUMB failed: %s", std::strerror(errno));
        return false;
    }
    // CompositeOntoRgb24() reads the pixels back, hence PROT_READ.
    void *const mapping =
        mmap(nullptr, buffer.sizeBytes, PROT_READ | PROT_WRITE, MAP_SHARED, drmFd, static_cast<off_t>(request.offset));
    if (mapping == MAP_FAILED) [[unlikely]] {
        esyslog("vaapivideo/osd: mmap of the dumb buffer failed: %s", std::strerror(errno));
        return false;
    }
    pixels = static_cast<uint8_t *>(mapping);
    return true;
}

auto cVaapiOsd::ReleaseBuffer() -> void {
    if (pixels != nullptr) [[likely]] {
        munmap(pixels, buffer.sizeBytes);
        pixels = nullptr;
    }
    buffer = {};
}
