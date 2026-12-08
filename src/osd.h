// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file osd.h
 * @brief OSD overlay using DRM dumb buffers on the KMS OSD plane.
 *
 * Flush() has two paths:
 * - TrueColor skins (32bpp): RenderPixmaps() output is memcpy'd row by row into the dumb buffer.
 * - Legacy indexed-color skins (4/8bpp): dirty bitmaps are palette-converted per pixel via
 *   GetColor(); slow, but only old skins get there.
 *
 * Threading and lifetime rules: see the osd.cpp file header.
 */

#ifndef VDR_VAAPIVIDEO_OSD_H
#define VDR_VAAPIVIDEO_OSD_H

#include "display.h"

// C++ Standard Library
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/osd.h>
#include <vdr/thread.h>
#pragma GCC diagnostic pop

class cVaapiOsd;

// ============================================================================
// === PROVIDER SHARED STATE ===
// ============================================================================

/// Shared via shared_ptr between provider and OSDs: VDR's cOsdProvider ctor deletes the old
/// provider while cVaapiOsd objects may still live, so the mutex must not die with it.
struct cVaapiOsdProviderState {
    std::vector<cVaapiOsd *> activeOsds; ///< Live OSDs holding DRM resources; guarded by mutex
    /// Serializes activeOsds, provider_ writes, display swaps and all dumb-buffer pixel access (the OSD owner
    /// threads against each other, SVDRP grab/detach and provider teardown).
    cMutex mutex;
};

// ============================================================================
// === OSD PROVIDER ===
// ============================================================================

/// VDR OSD provider -- allocates cVaapiOsd instances backed by DRM dumb buffers.
class cVaapiOsdProvider : public cOsdProvider {
  public:
    /// The cOsdProvider base ctor installs it as VDR's OSD provider; @p display is borrowed, null while detached.
    explicit cVaapiOsdProvider(cVaapiDisplay *display);
    /// Frees every live OSD buffer while a display is reachable, then orphans those OSDs.
    ~cVaapiOsdProvider() noexcept override;
    ///@{
    /// VDR's single OSD provider, held by pointer: no copies, no moves.
    cVaapiOsdProvider(const cVaapiOsdProvider &) = delete;
    cVaapiOsdProvider(cVaapiOsdProvider &&) noexcept = delete;
    auto operator=(const cVaapiOsdProvider &) -> cVaapiOsdProvider & = delete;
    auto operator=(cVaapiOsdProvider &&) noexcept -> cVaapiOsdProvider & = delete;
    ///@}

    // ========================================================================
    // === REGISTRATION ===
    // ========================================================================
    /// The registered provider, or nullptr before the first Register(). Kept so the device can swap the display
    /// under it across SVDRP DETA/ATTA without re-registering with VDR (which has no detach hook).
    [[nodiscard]] static auto GetInstance() noexcept -> cVaapiOsdProvider * { return instance_; }
    /// Create the provider for @p display (null while detached); VDR's cOsdProvider ctor installs it, and VDR
    /// owns it from then on.
    static auto Register(cVaapiDisplay *display) -> void;

    // ========================================================================
    // === DISPLAY ATTACHMENT ===
    // ========================================================================
    auto AttachDisplay(cVaapiDisplay *display) noexcept -> void; ///< Swap in a new display after SVDRP ATTA
    auto DetachDisplay() noexcept -> void;                       ///< Null the display; Flush() stops signaling it
    auto ReleaseAllOsdResources() -> void; ///< Force-free DRM buffers of all live OSDs before drmDropMaster

    // ========================================================================
    // === SCREEN GRAB ===
    // ========================================================================
    /// Alpha-blend the cVaapiOsd whose framebuffer matches @p fbId onto an RGB24 buffer
    /// (@p width x @p height, row pitch @p stride >= width*3). No-op when @p fbId is 0, nothing
    /// matches, or the geometry is malformed. Lets GrabImage include the OSD in captures.
    auto CompositeOntoRgb24(uint8_t *rgb24, int width, int height, int stride, uint32_t fbId) -> void;

  protected:
    // ========================================================================
    // === cOsdProvider OVERRIDES ===
    // ========================================================================
    /// Returns a cVaapiOsd with its dumb buffer already allocated; on any failure a no-op
    /// cVaapiDummyOsd, never nullptr (VDR would dereference it).
    [[nodiscard]] auto CreateOsd(int left, int top, uint level) -> cOsd * override;
    [[nodiscard]] auto ProvidesTrueColor() -> bool override { return true; } ///< Enables RenderPixmaps() fast path

  private:
    friend class cVaapiOsd; ///< cVaapiOsd ctor copies state_; dtor calls HideOsd/GetDisplay; Flush() calls UpdateOsd

    // ========================================================================
    // === OSD PLANE ===
    // ========================================================================
    /// The borrowed display, or nullptr while detached.
    [[nodiscard]] auto GetDisplay() const noexcept -> cVaapiDisplay *;
    auto HideOsd(uint32_t fbId) -> void;          ///< Hide the OSD plane only if @p fbId is the staged overlay
    auto UpdateOsd(cVaapiOsd &osd) const -> void; ///< Push FB id + geometry to display for the next atomic commit

    // ========================================================================
    // === STATE ===
    // ========================================================================
    /// Borrowed display, null while detached. Atomic: the SVDRP thread swaps it (Attach/Detach) while the
    /// VDR main thread reads it; DetachDisplay() runs before the device frees the display.
    std::atomic<cVaapiDisplay *> display_{nullptr};
    static inline cVaapiOsdProvider *instance_ = nullptr; ///< See GetInstance(); VDR owns the object
    /// Shared with every cVaapiOsd it creates; keeps mutex and list alive past provider destruction.
    std::shared_ptr<cVaapiOsdProviderState> state_{std::make_shared<cVaapiOsdProviderState>()};
};

// ============================================================================
// === OSD ===
// ============================================================================

/// VDR OSD backed by one DRM dumb GEM buffer + KMS framebuffer, mmap'd for direct ARGB writes.
class cVaapiOsd : public cOsd {
  public:
    /// Geometry and the borrowed fd only: the buffer follows in Allocate(), because a constructor
    /// cannot report the allocation failing.
    cVaapiOsd(int posX, int posY, uint lvl, int fd, int fbWidth, int fbHeight, cVaapiOsdProvider *provider);
    ~cVaapiOsd() noexcept override; ///< Hides the buffer and waits for the commit before freeing it.
    ///@{
    /// Owns a framebuffer KMS may be scanning: no copies, no moves.
    cVaapiOsd(const cVaapiOsd &) = delete;
    cVaapiOsd(cVaapiOsd &&) noexcept = delete;
    auto operator=(const cVaapiOsd &) -> cVaapiOsd & = delete;
    auto operator=(cVaapiOsd &&) noexcept -> cVaapiOsd & = delete;
    ///@}

    // ========================================================================
    // === cOsd OVERRIDES ===
    // ========================================================================
    /// Accepts any area config -- the TrueColor pipeline converts palette/depth upstream; only
    /// cOsd's structural validation (count, overlap, dimensions) can reject.
    [[nodiscard]] auto CanHandleAreas(const tArea *areas, int numAreas) -> eOsdError override;
    auto Flush() -> void override; ///< Write dirty pixmaps/bitmaps into the dumb buffer, then signal display

  protected:
    /// Only the active OSD of VDR's stack owns the plane. Re-activated (menu closed over subtitles), it puts
    /// its buffer back, kept current by Flush(), else the subtitle stays dark until the next cue.
    auto SetActive(bool on) -> void override;

  private:
    friend class cVaapiOsdProvider; ///< Calls Allocate()/DestroyDumbBuffer(); reads FB id, geometry and pixels

    // ========================================================================
    // === DUMB BUFFER ===
    // ========================================================================
    [[nodiscard]] auto Allocate() -> bool; ///< Must be called once after construction (CreateOsd does this)
    /// GEM create -> drmModeAddFB2 -> mmap; on any failure it unwinds what it made and returns false.
    [[nodiscard]] auto CreateDumbBuffer(uint32_t fbWidth, uint32_t fbHeight) -> bool;
    auto DestroyDumbBuffer() -> void; ///< Idempotent: munmap -> drmModeRmFB -> destroy GEM (reverse alloc order)

    // ========================================================================
    // === FRAMEBUFFER GEOMETRY ===
    // ========================================================================
    [[nodiscard]] auto GetFramebufferHeight() const noexcept -> int;  ///< Dumb-buffer height (px)
    [[nodiscard]] auto GetFramebufferId() const noexcept -> uint32_t; ///< KMS FB id; 0 until Allocate() succeeds
    [[nodiscard]] auto GetFramebufferWidth() const noexcept -> int;   ///< Dumb-buffer width (px)

    // ========================================================================
    // === STATE ===
    // ========================================================================
    int drmFd_;                ///< Borrowed; DetachHardware() frees the buffers before closing it
    uint32_t framebufferId_{}; ///< KMS FB registered with drmModeAddFB2; 0 = not allocated
    uint32_t gemHandle_{};     ///< GEM dumb-buffer handle; 0 = not allocated
    uint32_t height_{};        ///< FB height = screen height - Top() (not the visible pixmap height)
    size_t mappedSize_{};      ///< Byte length of the mmap region (driver-aligned, >= stride*height)
    uint8_t *pixels_{};        ///< mmap'd ARGB8888 scanout memory; nullptr = released or not yet allocated
    /// Borrowed; nulled by ~cVaapiOsdProvider if it dies first. Read and written only under providerState_->mutex.
    std::atomic<cVaapiOsdProvider *> provider_{nullptr};
    std::shared_ptr<cVaapiOsdProviderState> providerState_; ///< Keeps mutex + OSD list alive past provider death
    uint32_t stride_{}; ///< Row pitch in bytes from DRM_IOCTL_MODE_CREATE_DUMB; may exceed width*4
    uint32_t width_{};  ///< FB width = screen width - Left()
};

#endif // VDR_VAAPIVIDEO_OSD_H
