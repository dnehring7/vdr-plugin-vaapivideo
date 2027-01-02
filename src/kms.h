// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file kms.h
 * @brief libdrm wrapped for the plugin: device nodes, display modes, and the KMS objects of an atomic commit.
 *
 * Mechanism only. Which connector, plane, mode and link to use is decided by cVaapiDevice and cVaapiDisplay.
 */

#ifndef VDR_VAAPIVIDEO_KMS_H
#define VDR_VAAPIVIDEO_KMS_H

#include "common.h"

// C++ Standard Library
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// DRM/KMS
#include <libdrm/drm_mode.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

// ============================================================================
// === RAII DELETERS ===
// ============================================================================

/// Deleter for a libdrm object, by the function that frees it.
template <auto FreeFunction> struct FreeDrm {
    /// Frees @p object; libdrm takes nullptr too.
    template <typename Object> auto operator()(Object *object) const noexcept -> void { FreeFunction(object); }
};

using DrmConnectorPtr = std::unique_ptr<drmModeConnector, FreeDrm<drmModeFreeConnector>>; ///< Connector and its modes
using DrmPropertyPtr = std::unique_ptr<drmModePropertyRes, FreeDrm<drmModeFreeProperty>>; ///< Property description
using DrmPropertyValuesPtr =
    std::unique_ptr<drmModeObjectProperties, FreeDrm<drmModeFreeObjectProperties>>; ///< Property IDs and values
using DrmResourcesPtr = std::unique_ptr<drmModeRes, FreeDrm<drmModeFreeResources>>; ///< Connector, encoder, CRTC IDs

// ============================================================================
// === DEVICE NODES ===
// ============================================================================

/// The first primary node (/dev/dri/cardN) libdrm lists; empty if there is none.
[[nodiscard]] auto FindPrimaryNode() -> std::string;
/// The render node of the card open as @p drmFd; empty, and logged, if there is none.
[[nodiscard]] auto FindRenderNode(int drmFd) -> std::string;

// ============================================================================
// === DISPLAY MODES ===
// ============================================================================

/// @p mode for the log, such as "1920x1080@50.000Hz".
[[nodiscard]] auto FormatMode(const drmModeModeInfo &mode) -> std::string;
/// True iff size, exact rate and 3D layout agree; no other timing difference is worth a modeset's HDMI relink.
[[nodiscard]] auto IsSameOutputMode(const drmModeModeInfo &a, const drmModeModeInfo &b) noexcept -> bool;
/// ModePictureAspectRatio() as a double, for the mode matcher's aspect tolerance test.
[[nodiscard]] auto ModePictureAspect(const drmModeModeInfo &mode) noexcept -> double;
/// Picture aspect a KMS mode is meant to be shown at, as an exact ratio.
///
/// Not hdisplay/vdisplay: the CEA SD timings (720x576, 720x480) are anamorphic and exist in a 4:3 and a 16:9 variant
/// that differ only in the picture-aspect flag. VESA/GTF timings carry none and are square-pixel, so the pixel ratio is
/// the fallback.
///
/// The kernel reports the flag only once DRM_CLIENT_CAP_ATOMIC (or DRM_CLIENT_CAP_ASPECT_RATIO) is taken on the fd. In
/// the mode blob it makes the driver emit the CEA VIC / AVI-InfoFrame aspect that tells the TV to stretch an anamorphic
/// raster back out.
[[nodiscard]] auto ModePictureAspectRatio(const drmModeModeInfo &mode) noexcept -> AspectRatio;
/// Width:height of one framebuffer pixel on the panel: 1:1 on square-pixel timings, 64:45 / 32:27 on a 720x576 /
/// 720x480 flagged 16:9.
///
/// KMS scanout does not scale, so only the VPP fit can compensate the anamorphic stretch. Without that, a 16:9 source
/// is letterboxed into a 1.25:1 raster, which the TV stretches back out: ~30% short vertically.
[[nodiscard]] auto ModePixelAspectRatio(const drmModeModeInfo &mode) noexcept -> AspectRatio;
/// Exact refresh rate of a KMS mode, in millihertz; 0 for a degenerate mode.
///
/// drmModeModeInfo::vrefresh is rounded to whole Hz, so 59.94 and 60 look alike there, and the wrong one costs a
/// duplicated frame every ~1000. Mirrors the kernel's drm_mode_vrefresh(), so the value rounds to what the driver
/// reports.
[[nodiscard]] auto ModeRefreshMilliHz(const drmModeModeInfo &mode) noexcept -> uint32_t;
/// Log suffix naming a DRM_MODE_FLAG_3D_* layout; empty for 2D.
[[nodiscard]] auto Stereo3dLabel(uint32_t flags) noexcept -> const char *;

// ============================================================================
// === PROPERTIES ===
// ============================================================================

/// The kernel's name of a connector, such as "HDMI-A-1".
[[nodiscard]] auto ConnectorName(const drmModeConnector &connector) -> std::string;

/// The properties of one KMS object, read once: IDs, enum values and the values at that time, by name.
class cDrmProperties {
  public:
    /// Read them; an object without readable properties has none. @p objectType is a DRM_MODE_OBJECT_* value.
    cDrmProperties(int drmFdArg, uint32_t objectId, uint32_t objectType);

    // ========================================================================
    // === QUERIES ===
    // ========================================================================
    /// Value of the entry @p entry of the enum property @p name; std::nullopt if either is missing.
    [[nodiscard]] auto FindEnum(std::string_view name, std::string_view entry) const -> std::optional<uint64_t>;
    [[nodiscard]] auto GetId(std::string_view name) const -> uint32_t; ///< 0 if absent, which AddProp() skips
    /// Lower and upper bound of the range property @p name; std::nullopt if absent or not a range.
    [[nodiscard]] auto GetRange(std::string_view name) const -> std::optional<std::pair<uint64_t, uint64_t>>;
    [[nodiscard]] auto GetValue(std::string_view name) const -> uint64_t;             ///< 0 if absent
    [[nodiscard]] auto ReadBlob(std::string_view name) const -> std::vector<uint8_t>; ///< Empty if absent or unset

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// One property with its value.
    struct Entry {
        DrmPropertyPtr prop; ///< ID, name, enum values or range
        uint64_t value{};    ///< The object's value when it was read
    };

    // ========================================================================
    // === QUERIES ===
    // ========================================================================
    [[nodiscard]] auto Find(std::string_view name) const -> const Entry *; ///< nullptr if absent

    // ========================================================================
    // === STATE ===
    // ========================================================================
    int drmFd;                  ///< Borrowed, for ReadBlob()
    std::vector<Entry> entries; ///< All properties of the object
};

// ============================================================================
// === PROPERTY BLOBS ===
// ============================================================================

/// Owns a property blob. The kernel holds its own reference while a committed state uses the blob, so it has to live
/// only until the last commit that names its ID. Move-only.
class cDrmBlob {
  public:
    cDrmBlob() = default; ///< Empty; owns nothing
    /// Copy @p data into a new blob; invalid, with errno set, when the kernel refuses.
    cDrmBlob(int drmFdArg, std::span<const std::byte> data);
    ~cDrmBlob() noexcept;                                    ///< Drops this reference, not the kernel's
    cDrmBlob(const cDrmBlob &) = delete;                     ///< Single owner: move only
    cDrmBlob(cDrmBlob &&other) noexcept;                     ///< Leaves @p other empty
    auto operator=(const cDrmBlob &) -> cDrmBlob & = delete; ///< Single owner: move only
    auto operator=(cDrmBlob &&other) noexcept -> cDrmBlob &; ///< Swaps, so @p other frees the old blob

    // ========================================================================
    // === QUERIES ===
    // ========================================================================
    [[nodiscard]] auto GetId() const noexcept -> uint32_t { return blobId; } ///< 0 = none

  private:
    // ========================================================================
    // === STATE ===
    // ========================================================================
    uint32_t blobId{}; ///< See GetId()
    int drmFd{-1};     ///< Borrowed
};

// ============================================================================
// === FRAMEBUFFERS ===
// ============================================================================

/// Owns a KMS framebuffer and the GEM handle behind it. Move-only. Removing one that is still in scanout makes the
/// kernel switch its plane off.
struct DrmFramebuffer {
    DrmFramebuffer() = default;                                          ///< Empty; owns nothing
    ~DrmFramebuffer() noexcept;                                          ///< Removes the framebuffer, then the handle
    DrmFramebuffer(const DrmFramebuffer &) = delete;                     ///< Single owner: move only
    DrmFramebuffer(DrmFramebuffer &&other) noexcept;                     ///< Leaves @p other empty
    auto operator=(const DrmFramebuffer &) -> DrmFramebuffer & = delete; ///< Single owner: move only
    auto operator=(DrmFramebuffer &&other) noexcept -> DrmFramebuffer &; ///< Releases its own framebuffer first

    int drmFd{-1};        ///< Borrowed DRM fd
    uint32_t fbId{};      ///< KMS framebuffer ID; 0 = none
    uint32_t gemHandle{}; ///< GEM handle of the memory; 0 = none of its own
    uint32_t height{};    ///< Height (px)
    uint32_t width{};     ///< Width (px)
};

/// A linear 32-bit framebuffer in CPU-mappable memory, which every KMS driver offers without a GPU API.
struct DumbFramebuffer {
    DrmFramebuffer fb;  ///< Invalid if the driver refused
    uint32_t pitch{};   ///< Bytes per row, set by the driver; may exceed width * 4
    size_t sizeBytes{}; ///< Bytes to map
};

/// Create a @p width x @p height framebuffer of the 32-bit format @p fourcc; a failure is logged. The kernel hands the
/// memory out zeroed: black, or transparent with an alpha channel.
[[nodiscard]] auto CreateDumbFramebuffer(int drmFd, uint32_t width, uint32_t height, uint32_t fourcc)
    -> DumbFramebuffer;

// ============================================================================
// === PLANES ===
// ============================================================================

/// A KMS plane: its formats and atomic property IDs, where 0 is a property the driver lacks. Valid while the DRM fd is
/// open.
struct DrmPlane {
    uint32_t blendMode{};                        ///< "pixel blend mode" prop ID
    std::optional<uint64_t> blendModeCoverage;   ///< "Coverage" enum value: straight alpha
    uint32_t colorEncoding{};                    ///< COLOR_ENCODING prop ID
    std::optional<uint64_t> colorEncodingBt2020; ///< "ITU-R BT.2020 YCbCr" enum value
    std::optional<uint64_t> colorEncodingBt709;  ///< "ITU-R BT.709 YCbCr" enum value
    uint32_t colorRange{};                       ///< COLOR_RANGE prop ID
    std::optional<uint64_t> colorRangeLimited;   ///< "YCbCr limited range" enum value
    uint32_t crtcH{};                            ///< CRTC_H prop ID (height on screen, pixels)
    uint32_t crtcId{};                           ///< CRTC_ID prop ID
    uint32_t crtcW{};                            ///< CRTC_W prop ID (width on screen, pixels)
    uint32_t crtcX{};                            ///< CRTC_X prop ID (left edge on screen, pixels)
    uint32_t crtcY{};                            ///< CRTC_Y prop ID (top edge on screen, pixels)
    uint32_t fbId{};                             ///< FB_ID prop ID
    std::vector<uint32_t> formats;               ///< Fourccs of IN_FORMATS; the kernel checks modifiers at the commit
    uint32_t id{};                               ///< Object ID; 0 = no plane
    uint32_t srcH{};                             ///< SRC_H prop ID (height in the framebuffer, 16.16 fixed point)
    uint32_t srcW{};                             ///< SRC_W prop ID (width in the framebuffer, 16.16 fixed point)
    uint32_t srcX{};                             ///< SRC_X prop ID (left edge in the framebuffer, 16.16 fixed point)
    uint32_t srcY{};                             ///< SRC_Y prop ID (top edge in the framebuffer, 16.16 fixed point)
    uint32_t type{DRM_PLANE_TYPE_OVERLAY};       ///< DRM_PLANE_TYPE_*

    [[nodiscard]] auto HasFormat(uint32_t fourcc) const noexcept -> bool; ///< True if the plane scans out @p fourcc
    [[nodiscard]] auto TypeName() const noexcept -> const char *;         ///< Log label of #type
};

/// The part of a framebuffer a plane shows, and where. Unscaled, so the size counts for both.
struct PlaneArea {
    uint32_t dstX{};   ///< Left edge on the screen
    uint32_t dstY{};   ///< Top edge on the screen
    uint32_t height{}; ///< Height (px)
    uint32_t srcX{};   ///< Left edge in the framebuffer
    uint32_t srcY{};   ///< Top edge in the framebuffer
    uint32_t width{};  ///< Width (px)
};

/// The planes of @p crtcId that can show a picture, in the driver's order: no cursor plane, and none without the basic
/// atomic properties.
[[nodiscard]] auto LoadDrmPlanes(int drmFd, uint32_t crtcId) -> std::vector<DrmPlane>;

// ============================================================================
// === ATOMIC REQUEST ===
// ============================================================================

/// RAII wrapper around a DRM atomic request: (object, property, value) triples for one commit. Triples the state
/// already holds do no harm, as the kernel compares the values, not what was written.
class cAtomicRequest {
  public:
    cAtomicRequest();           ///< Allocates; if that fails, Commit() does
    ~cAtomicRequest() noexcept; ///< Frees the request and its blobs
    ///@{
    cAtomicRequest(const cAtomicRequest &) = delete; ///< Owns the libdrm request: no copies, no moves
    cAtomicRequest(cAtomicRequest &&) noexcept = delete;
    auto operator=(const cAtomicRequest &) -> cAtomicRequest & = delete;
    auto operator=(cAtomicRequest &&) noexcept -> cAtomicRequest & = delete;
    ///@}

    // ========================================================================
    // === STAGING ===
    // ========================================================================
    /// Append @p blob as a property value and keep it for the commit; an invalid one makes Commit() fail.
    auto AddBlob(uint32_t objectId, uint32_t propId, cDrmBlob blob) -> void;
    /// Show @p area of the framebuffer @p fbId on @p plane of the CRTC @p crtcId.
    auto AddPlane(const DrmPlane &plane, uint32_t crtcId, uint32_t fbId, const PlaneArea &area) -> void;
    auto AddPlaneOff(const DrmPlane &plane) -> void; ///< Detach @p plane from its CRTC; none (ID 0) is skipped
    /// Append (objectId, propId, value); propId 0 is an optional property this driver lacks and is skipped.
    auto AddProp(uint32_t objectId, uint32_t propId, uint64_t value) -> void;

    // ========================================================================
    // === COMMIT ===
    // ========================================================================
    /// Run drmModeAtomicCommit(); @p userData comes back with the page-flip event. Returns 0 or the errno, ENOMEM for
    /// an incomplete request: a part of it would apply a torn state. A modeset holds HdmiModesetMutex(), as it switches
    /// the link's audio off and on.
    [[nodiscard]] auto Commit(int drmFd, uint32_t flags, uintptr_t userData = 0) const -> int;

  private:
    // ========================================================================
    // === STATE ===
    // ========================================================================
    std::vector<cDrmBlob> blobs; ///< Values of this request
    bool failed{};               ///< A triple or a blob is missing
    drmModeAtomicReq *request{}; ///< Owned libdrm request
};

#endif // VDR_VAAPIVIDEO_KMS_H
