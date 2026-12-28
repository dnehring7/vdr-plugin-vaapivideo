// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file osd.h
 * @brief OSD overlay using DRM dumb buffers on the KMS OSD plane.
 *
 * Flush() copies the pixmaps of TrueColor skins row by row; legacy indexed-color skins (4/8bpp) go through GetColor()
 * per pixel. Threading and lifetime rules: see the osd.cpp file header.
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
// === TYPES ===
// ============================================================================

/// Shared by shared_ptr: VDR's cOsdProvider ctor deletes the old provider while cVaapiOsd objects may still live, and
/// the mutex must not die with it.
struct OsdProviderState {
    std::vector<cVaapiOsd *> activeOsds; ///< Live OSDs holding DRM resources; guarded by mutex
    /// Guards activeOsds, provider, display swaps and every dumb-buffer pixel between the OSD owner threads, SVDRP
    /// grab/detach and provider teardown.
    cMutex mutex;
};

// ============================================================================
// === OSD PROVIDER ===
// ============================================================================

/// VDR OSD provider: creates cVaapiOsd instances backed by DRM dumb buffers.
class cVaapiOsdProvider : public cOsdProvider {
  public:
    /// The cOsdProvider base ctor installs it as VDR's OSD provider; @p displayArg is borrowed, null while detached.
    explicit cVaapiOsdProvider(cVaapiDisplay *displayArg);
    ~cVaapiOsdProvider() noexcept override; ///< Hides and frees every live OSD buffer, then orphans the OSDs
    ///@{
    cVaapiOsdProvider(const cVaapiOsdProvider &) = delete; ///< VDR holds the provider by pointer: no copies, no moves
    cVaapiOsdProvider(cVaapiOsdProvider &&) noexcept = delete;
    auto operator=(const cVaapiOsdProvider &) -> cVaapiOsdProvider & = delete;
    auto operator=(cVaapiOsdProvider &&) noexcept -> cVaapiOsdProvider & = delete;
    ///@}

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    /// The registered provider, or nullptr. SVDRP DETA/ATTA swaps the display under it, as VDR has no hook to detach a
    /// provider.
    [[nodiscard]] static auto GetInstance() noexcept -> cVaapiOsdProvider * { return instance; }
    /// Create the provider for @p displayArg (null while detached); VDR installs and owns it.
    static auto Register(cVaapiDisplay *displayArg) -> void;

    // ========================================================================
    // === DISPLAY ATTACHMENT ===
    // ========================================================================
    auto AttachDisplay(cVaapiDisplay *displayArg) noexcept -> void; ///< Swap in the display of a new attach
    auto DetachDisplay() noexcept -> void;                          ///< Null the display, once no Flush() uses it
    auto ReleaseAllOsdResources() -> void; ///< Free the DRM buffers of all live OSDs, before drmDropMaster()

    // ========================================================================
    // === SCREEN GRAB ===
    // ========================================================================
    /// Blend the OSD whose framebuffer is @p fbId onto an RGB24 screen grab with row pitch @p stride >= width*3. No-op
    /// when nothing matches or the geometry is malformed.
    auto CompositeOntoRgb24(uint8_t *rgb24, int width, int height, int stride, uint32_t fbId) -> void;

  protected:
    // ========================================================================
    // === cOsdProvider OVERRIDES ===
    // ========================================================================
    /// A cVaapiOsd ready to draw; on any failure a no-op cVaapiDummyOsd, as VDR would dereference a nullptr.
    [[nodiscard]] auto CreateOsd(int left, int top, uint level) -> cOsd * override;
    [[nodiscard]] auto ProvidesTrueColor() -> bool override { return true; } ///< Enables the RenderPixmaps() fast path

  private:
    friend class cVaapiOsd; ///< Its ctor copies state; it calls HideOsd(), UpdateOsd() and GetDisplay()

    // ========================================================================
    // === OSD PLANE ===
    // ========================================================================
    [[nodiscard]] auto GetDisplay() const noexcept -> cVaapiDisplay *; ///< Borrowed display; nullptr while detached
    auto HideOsd(uint32_t fbId) -> void;          ///< Hide the OSD plane only if @p fbId is the staged overlay
    auto UpdateOsd(cVaapiOsd &osd) const -> void; ///< Stage framebuffer id and geometry for the next atomic commit

    // ========================================================================
    // === STATE ===
    // ========================================================================
    /// Borrowed, null while detached. Atomic, as the SVDRP thread swaps it while other threads read it.
    std::atomic<cVaapiDisplay *> display{nullptr};
    static inline cVaapiOsdProvider *instance = nullptr; ///< See GetInstance(); VDR owns the object
    /// Shared with every cVaapiOsd, which may outlive the provider.
    std::shared_ptr<OsdProviderState> state{std::make_shared<OsdProviderState>()};
};

// ============================================================================
// === OSD ===
// ============================================================================

/// VDR OSD drawn into one mapped DRM dumb buffer with its KMS framebuffer.
class cVaapiOsd : public cOsd {
  public:
    /// Geometry and the borrowed fd only: Allocate() makes the buffer, as a constructor cannot report a failure.
    cVaapiOsd(int leftArg, int topArg, uint levelArg, int drmFdArg, int fbWidthArg, int fbHeightArg,
              cVaapiOsdProvider *providerArg);
    ~cVaapiOsd() noexcept override; ///< Hides the buffer and waits for the commit before freeing it
    ///@{
    cVaapiOsd(const cVaapiOsd &) = delete; ///< Owns a framebuffer KMS may be scanning: no copies, no moves
    cVaapiOsd(cVaapiOsd &&) noexcept = delete;
    auto operator=(const cVaapiOsd &) -> cVaapiOsd & = delete;
    auto operator=(cVaapiOsd &&) noexcept -> cVaapiOsd & = delete;
    ///@}

    // ========================================================================
    // === cOsd OVERRIDES (public) ===
    // ========================================================================
    /// Accepts every color depth; only cOsd's structural checks can reject.
    [[nodiscard]] auto CanHandleAreas(const tArea *areas, int areaCount) -> eOsdError override;
    auto Flush() -> void override; ///< Write what changed into the dumb buffer, then stage it for display
    /// cOsd drops its old areas, but the dumb buffer keeps their pixels.
    [[nodiscard]] auto SetAreas(const tArea *areas, int areaCount) -> eOsdError override;

  protected:
    // ========================================================================
    // === cOsd OVERRIDES (protected) ===
    // ========================================================================
    /// Only the active OSD of VDR's stack owns the plane. Re-activated, it puts its buffer back at once: a subtitle
    /// under a closed menu would otherwise stay dark until the next cue.
    auto SetActive(bool on) -> void override;

  private:
    friend class cVaapiOsdProvider; ///< Calls Allocate()/DestroyDumbBuffer(); reads FB id, geometry and pixels

    // ========================================================================
    // === DUMB BUFFER ===
    // ========================================================================
    [[nodiscard]] auto Allocate() -> bool; ///< Call once after construction, as CreateOsd() does
    /// Create, register and map the buffer; false on failure, with nothing left allocated.
    [[nodiscard]] auto CreateDumbBuffer() -> bool;
    auto DestroyDumbBuffer() -> void; ///< Idempotent; undoes CreateDumbBuffer() in reverse order

    // ========================================================================
    // === FRAMEBUFFER GEOMETRY ===
    // ========================================================================
    [[nodiscard]] auto GetFbHeight() const noexcept -> int;  ///< Dumb-buffer height (px)
    [[nodiscard]] auto GetFbId() const noexcept -> uint32_t; ///< KMS framebuffer id; 0 = no buffer
    [[nodiscard]] auto GetFbWidth() const noexcept -> int;   ///< Dumb-buffer width (px)

    // ========================================================================
    // === STATE ===
    // ========================================================================
    bool clearPending{};  ///< Old areas left stale pixels; owner thread only
    int drmFd;            ///< Borrowed; DetachHardware() frees the buffers before closing it
    uint32_t fbHeight{};  ///< Screen height - Top(), not the height of the pixmaps
    uint32_t fbId{};      ///< KMS framebuffer id; 0 = not allocated
    uint32_t fbWidth{};   ///< Screen width - Left()
    uint32_t gemHandle{}; ///< GEM handle; 0 = not allocated
    size_t mappedSize{};  ///< Bytes mapped (driver-aligned, >= stride*fbHeight)
    uint8_t *pixels{};    ///< Mapped ARGB8888 scanout memory; nullptr = released or not yet allocated
    /// Borrowed; nulled by ~cVaapiOsdProvider if it dies first. Accessed only under providerState->mutex.
    std::atomic<cVaapiOsdProvider *> provider{nullptr};
    std::shared_ptr<OsdProviderState> providerState; ///< Keeps mutex and OSD list alive past the provider
    uint32_t stride{};                               ///< Row pitch in bytes, set by the driver; may exceed fbWidth*4
};

#endif // VDR_VAAPIVIDEO_OSD_H
