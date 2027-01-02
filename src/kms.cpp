// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file kms.cpp
 * @brief libdrm wrapped for the plugin: device nodes, display modes, and the KMS objects of an atomic commit.
 */

#include "kms.h"
#include "common.h"
#include "config.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// DRM/KMS
#include <libdrm/drm.h>
#include <libdrm/drm_mode.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// ============================================================================
// === DEVICE NODES ===
// ============================================================================

[[nodiscard]] auto FindPrimaryNode() -> std::string {
    std::array<drmDevicePtr, 64> devices{}; // real systems have 1-4
    const int count = drmGetDevices2(0, devices.data(), static_cast<int>(devices.size()));
    if (count < 0) [[unlikely]] {
        esyslog("vaapivideo/kms: drmGetDevices2 failed: %s", std::strerror(-count));
        return {};
    }
    const auto found = std::span{devices}.first(std::min(static_cast<size_t>(count), devices.size()));
    std::string path;
    for (const auto *device : found) {
        if (device != nullptr && (device->available_nodes & (1 << DRM_NODE_PRIMARY)) != 0) {
            path = device->nodes[DRM_NODE_PRIMARY];
            break;
        }
    }
    drmFreeDevices(found.data(), static_cast<int>(found.size()));
    return path;
}

[[nodiscard]] auto FindRenderNode(int drmFd) -> std::string {
    drmDevicePtr device = nullptr;
    if (const int ret = drmGetDevice2(drmFd, 0, &device); ret != 0 || device == nullptr) [[unlikely]] {
        esyslog("vaapivideo/kms: drmGetDevice2 failed: %s", std::strerror(-ret));
        return {};
    }
    std::string path;
    if ((device->available_nodes & (1 << DRM_NODE_RENDER)) != 0) [[likely]] {
        path = device->nodes[DRM_NODE_RENDER];
    } else {
        esyslog("vaapivideo/kms: the card has no render node");
    }
    drmFreeDevice(&device);
    return path;
}

// ============================================================================
// === DISPLAY MODES ===
// ============================================================================

[[nodiscard]] auto FormatMode(const drmModeModeInfo &mode) -> std::string {
    return std::format("{}x{}@{:.3f}Hz{}", mode.hdisplay, mode.vdisplay, ModeRefreshMilliHz(mode) / 1000.0,
                       Stereo3dLabel(mode.flags));
}

[[nodiscard]] auto IsSameOutputMode(const drmModeModeInfo &a, const drmModeModeInfo &b) noexcept -> bool {
    return a.hdisplay == b.hdisplay && a.vdisplay == b.vdisplay && ModeRefreshMilliHz(a) == ModeRefreshMilliHz(b) &&
           (a.flags & DRM_MODE_FLAG_3D_MASK) == (b.flags & DRM_MODE_FLAG_3D_MASK);
}

[[nodiscard]] auto ModePictureAspect(const drmModeModeInfo &mode) noexcept -> double {
    const AspectRatio aspect = ModePictureAspectRatio(mode);
    if (aspect.den == 0) [[unlikely]] {
        return CONFIG_DISPLAY_ASPECT_DEFAULT;
    }
    return static_cast<double>(aspect.num) / static_cast<double>(aspect.den);
}

[[nodiscard]] auto ModePictureAspectRatio(const drmModeModeInfo &mode) noexcept -> AspectRatio {
    switch (mode.flags & DRM_MODE_FLAG_PIC_AR_MASK) {
        case DRM_MODE_FLAG_PIC_AR_4_3:
            return {.den = 3, .num = 4};
        case DRM_MODE_FLAG_PIC_AR_16_9:
            return {.den = 9, .num = 16};
        case DRM_MODE_FLAG_PIC_AR_64_27:
            return {.den = 27, .num = 64};
        case DRM_MODE_FLAG_PIC_AR_256_135:
            return {.den = 135, .num = 256};
        default:
            break;
    }
    if (mode.hdisplay == 0 || mode.vdisplay == 0) [[unlikely]] {
        return {.den = 1, .num = 1};
    }
    return {.den = mode.vdisplay, .num = mode.hdisplay};
}

[[nodiscard]] auto ModePixelAspectRatio(const drmModeModeInfo &mode) noexcept -> AspectRatio {
    const AspectRatio picture = ModePictureAspectRatio(mode);
    if (mode.hdisplay == 0 || mode.vdisplay == 0 || picture.num == 0 || picture.den == 0) [[unlikely]] {
        return {.den = 1, .num = 1};
    }
    // par = picture / (hdisplay/vdisplay), reduced so the filter's cross-multiply stays far from overflow and an
    // equality test against 1:1 is exact.
    uint32_t num = picture.num * mode.vdisplay;
    uint32_t den = picture.den * mode.hdisplay;
    if (const uint32_t divisor = std::gcd(num, den); divisor > 1) {
        num /= divisor;
        den /= divisor;
    }
    return {.den = den, .num = num};
}

[[nodiscard]] auto ModeRefreshMilliHz(const drmModeModeInfo &mode) noexcept -> uint32_t {
    if (mode.htotal == 0 || mode.vtotal == 0 || mode.clock == 0) [[unlikely]] {
        return 0;
    }
    // Interlaced modes are quoted at their field rate; doublescan and vscan divide it.
    uint64_t num = static_cast<uint64_t>(mode.clock) * 1000000ULL;
    if ((mode.flags & DRM_MODE_FLAG_INTERLACE) != 0) {
        num *= 2;
    }
    uint64_t den = static_cast<uint64_t>(mode.htotal) * static_cast<uint64_t>(mode.vtotal);
    if ((mode.flags & DRM_MODE_FLAG_DBLSCAN) != 0) {
        den *= 2;
    }
    if (mode.vscan > 1) {
        den *= mode.vscan;
    }
    return static_cast<uint32_t>((num + (den / 2)) / den); // round to nearest
}

[[nodiscard]] auto Stereo3dLabel(uint32_t flags) noexcept -> const char * {
    switch (flags & DRM_MODE_FLAG_3D_MASK) {
        case 0:
            return "";
        case DRM_MODE_FLAG_3D_SIDE_BY_SIDE_HALF:
            return " (3D side-by-side)";
        case DRM_MODE_FLAG_3D_TOP_AND_BOTTOM:
            return " (3D top/bottom)";
        default:
            return " (3D)";
    }
}

// ============================================================================
// === PROPERTIES ===
// ============================================================================

[[nodiscard]] auto ConnectorName(const drmModeConnector &connector) -> std::string {
    const char *const typeName = drmModeGetConnectorTypeName(connector.connector_type);
    return std::format("{}-{}", typeName != nullptr ? typeName : "Unknown", connector.connector_type_id);
}

cDrmProperties::cDrmProperties(int drmFdArg, uint32_t objectId, uint32_t objectType) : drmFd(drmFdArg) {
    const DrmPropertyValuesPtr props{drmModeObjectGetProperties(drmFd, objectId, objectType)};
    if (!props) [[unlikely]] {
        return;
    }
    entries.reserve(props->count_props);
    for (uint32_t i = 0; i < props->count_props; ++i) {
        if (DrmPropertyPtr prop{drmModeGetProperty(drmFd, props->props[i])}) {
            entries.push_back({.prop = std::move(prop), .value = props->prop_values[i]});
        }
    }
}

// ============================================================================
// === QUERIES ===
// ============================================================================

[[nodiscard]] auto cDrmProperties::Find(std::string_view name) const -> const Entry * {
    const auto it = std::ranges::find_if(entries, [&](const Entry &e) -> bool { return name == e.prop->name; });
    return it != entries.end() ? &*it : nullptr;
}

[[nodiscard]] auto cDrmProperties::FindEnum(std::string_view name, std::string_view entry) const
    -> std::optional<uint64_t> {
    if (const Entry *found = Find(name); found != nullptr && found->prop->count_enums > 0) {
        for (const auto &e : std::span{found->prop->enums, static_cast<size_t>(found->prop->count_enums)}) {
            if (entry == e.name) {
                return e.value;
            }
        }
    }
    return std::nullopt;
}

[[nodiscard]] auto cDrmProperties::GetId(std::string_view name) const -> uint32_t {
    const Entry *found = Find(name);
    return found != nullptr ? found->prop->prop_id : 0;
}

[[nodiscard]] auto cDrmProperties::GetRange(std::string_view name) const
    -> std::optional<std::pair<uint64_t, uint64_t>> {
    const Entry *found = Find(name);
    if (found == nullptr || found->prop->count_values < 2) {
        return std::nullopt;
    }
    return std::pair{found->prop->values[0], found->prop->values[1]};
}

[[nodiscard]] auto cDrmProperties::GetValue(std::string_view name) const -> uint64_t {
    const Entry *found = Find(name);
    return found != nullptr ? found->value : 0;
}

[[nodiscard]] auto cDrmProperties::ReadBlob(std::string_view name) const -> std::vector<uint8_t> {
    const auto blobId = static_cast<uint32_t>(GetValue(name));
    if (blobId == 0) {
        return {};
    }
    const std::unique_ptr<drmModePropertyBlobRes, FreeDrm<drmModeFreePropertyBlob>> blob{
        drmModeGetPropertyBlob(drmFd, blobId)};
    if (!blob || blob->data == nullptr) [[unlikely]] {
        return {};
    }
    const std::span bytes{static_cast<const uint8_t *>(blob->data), blob->length};
    return {bytes.begin(), bytes.end()};
}

// ============================================================================
// === PROPERTY BLOBS ===
// ============================================================================

cDrmBlob::cDrmBlob(int drmFdArg, std::span<const std::byte> data) : drmFd(drmFdArg) {
    (void)drmModeCreatePropertyBlob(drmFd, data.data(), data.size(), &blobId); // leaves the ID 0 on failure
}

cDrmBlob::cDrmBlob(cDrmBlob &&other) noexcept : blobId(std::exchange(other.blobId, 0)), drmFd(other.drmFd) {}

auto cDrmBlob::operator=(cDrmBlob &&other) noexcept -> cDrmBlob & {
    std::swap(blobId, other.blobId);
    std::swap(drmFd, other.drmFd);
    return *this;
}

cDrmBlob::~cDrmBlob() noexcept {
    if (blobId != 0) {
        (void)drmModeDestroyPropertyBlob(drmFd, blobId);
    }
}

// ============================================================================
// === FRAMEBUFFERS ===
// ============================================================================

DrmFramebuffer::DrmFramebuffer(DrmFramebuffer &&other) noexcept
    : drmFd(other.drmFd), fbId(std::exchange(other.fbId, 0)), gemHandle(std::exchange(other.gemHandle, 0)),
      height(other.height), width(other.width) {}

auto DrmFramebuffer::operator=(DrmFramebuffer &&other) noexcept -> DrmFramebuffer & {
    if (this != &other) {
        std::destroy_at(this);
        std::construct_at(this, std::move(other));
    }
    return *this;
}

DrmFramebuffer::~DrmFramebuffer() noexcept {
    if (fbId != 0) {
        (void)drmModeRmFB(drmFd, fbId);
    }
    if (gemHandle != 0) {
        drm_gem_close request{.handle = gemHandle, .pad = 0};
        (void)drmIoctl(drmFd, DRM_IOCTL_GEM_CLOSE, &request);
    }
}

[[nodiscard]] auto CreateDumbFramebuffer(int drmFd, uint32_t width, uint32_t height, uint32_t fourcc)
    -> DumbFramebuffer {
    drm_mode_create_dumb request{};
    request.width = width;
    request.height = height;
    request.bpp = 32;
    if (drmIoctl(drmFd, DRM_IOCTL_MODE_CREATE_DUMB, &request) != 0) [[unlikely]] {
        esyslog("vaapivideo/kms: DRM_IOCTL_MODE_CREATE_DUMB failed: %s", std::strerror(errno));
        return {};
    }
    DumbFramebuffer dumb; // from here it cleans up after a failure
    dumb.fb.drmFd = drmFd;
    dumb.fb.gemHandle = request.handle;
    dumb.fb.height = height;
    dumb.fb.width = width;
    dumb.pitch = request.pitch;
    dumb.sizeBytes = request.size;
    const std::array<uint32_t, 4> handles{request.handle, 0, 0, 0};
    const std::array<uint32_t, 4> pitches{request.pitch, 0, 0, 0};
    const std::array<uint32_t, 4> offsets{};
    if (drmModeAddFB2(drmFd, width, height, fourcc, handles.data(), pitches.data(), offsets.data(), &dumb.fb.fbId, 0) !=
        0) [[unlikely]] {
        esyslog("vaapivideo/kms: drmModeAddFB2 failed: %s", std::strerror(errno));
        return {};
    }
    return dumb;
}

// ============================================================================
// === PLANES ===
// ============================================================================

[[nodiscard]] auto DrmPlane::HasFormat(uint32_t fourcc) const noexcept -> bool {
    return std::ranges::find(formats, fourcc) != formats.end();
}

[[nodiscard]] auto DrmPlane::TypeName() const noexcept -> const char * {
    switch (type) {
        case DRM_PLANE_TYPE_OVERLAY:
            return "overlay";
        case DRM_PLANE_TYPE_PRIMARY:
            return "primary";
        case DRM_PLANE_TYPE_CURSOR:
            return "cursor";
        default:
            return "unknown";
    }
}

namespace {

/// The fourccs of an IN_FORMATS @p blob. The bounds keep a buggy one from an out-of-bounds read; memcpy, as its data
/// may be unaligned.
[[nodiscard]] auto ParseInFormats(std::span<const uint8_t> blob) -> std::vector<uint32_t> {
    drm_format_modifier_blob header{};
    if (blob.size() < sizeof(header)) {
        return {};
    }
    std::memcpy(&header, blob.data(), sizeof(header));
    const uint64_t bytes = uint64_t{header.count_formats} * sizeof(uint32_t); // a 32-bit size_t would wrap
    if (header.formats_offset < sizeof(header) || header.formats_offset + bytes > blob.size()) [[unlikely]] {
        return {};
    }
    std::vector<uint32_t> formats(header.count_formats);
    std::memcpy(formats.data(), blob.subspan(header.formats_offset).data(), formats.size() * sizeof(uint32_t));
    return formats;
}

} // namespace

[[nodiscard]] auto LoadDrmPlanes(int drmFd, uint32_t crtcId) -> std::vector<DrmPlane> {
    const DrmResourcesPtr resources{drmModeGetResources(drmFd)};
    const std::unique_ptr<drmModePlaneRes, FreeDrm<drmModeFreePlaneResources>> list{drmModeGetPlaneResources(drmFd)};
    if (!resources || !list) [[unlikely]] {
        esyslog("vaapivideo/kms: failed to read the planes: %s", std::strerror(errno));
        return {};
    }
    // possible_crtcs is a bitmask of positions in this list, not of object IDs.
    const std::span crtcs{resources->crtcs, static_cast<size_t>(resources->count_crtcs)};
    const auto crtcIndex = std::ranges::find(crtcs, crtcId) - crtcs.begin();

    std::vector<DrmPlane> planes;
    for (const uint32_t planeId : std::span{list->planes, list->count_planes}) {
        const std::unique_ptr<drmModePlane, FreeDrm<drmModeFreePlane>> info{drmModeGetPlane(drmFd, planeId)};
        if (!info || ((uint64_t{info->possible_crtcs} >> crtcIndex) & 1U) == 0) {
            continue;
        }
        const cDrmProperties props{drmFd, planeId, DRM_MODE_OBJECT_PLANE};
        DrmPlane plane{.blendMode = props.GetId("pixel blend mode"),
                       .blendModeCoverage = props.FindEnum("pixel blend mode", "Coverage"),
                       .colorEncoding = props.GetId("COLOR_ENCODING"),
                       .colorEncodingBt2020 = props.FindEnum("COLOR_ENCODING", "ITU-R BT.2020 YCbCr"),
                       .colorEncodingBt709 = props.FindEnum("COLOR_ENCODING", "ITU-R BT.709 YCbCr"),
                       .colorRange = props.GetId("COLOR_RANGE"),
                       .colorRangeLimited = props.FindEnum("COLOR_RANGE", "YCbCr limited range"),
                       .crtcH = props.GetId("CRTC_H"),
                       .crtcId = props.GetId("CRTC_ID"),
                       .crtcW = props.GetId("CRTC_W"),
                       .crtcX = props.GetId("CRTC_X"),
                       .crtcY = props.GetId("CRTC_Y"),
                       .fbId = props.GetId("FB_ID"),
                       .formats = ParseInFormats(props.ReadBlob("IN_FORMATS")),
                       .id = planeId,
                       .srcH = props.GetId("SRC_H"),
                       .srcW = props.GetId("SRC_W"),
                       .srcX = props.GetId("SRC_X"),
                       .srcY = props.GetId("SRC_Y"),
                       .type = static_cast<uint32_t>(props.GetValue("type"))};
        const std::array basics{plane.crtcH, plane.crtcId, plane.crtcW, plane.crtcX, plane.crtcY,
                                plane.fbId,  plane.srcH,   plane.srcW,  plane.srcX,  plane.srcY};
        if (plane.type != DRM_PLANE_TYPE_CURSOR && std::ranges::find(basics, 0U) == basics.end()) {
            planes.push_back(std::move(plane));
        }
    }
    return planes;
}

// ============================================================================
// === ATOMIC REQUEST ===
// ============================================================================

cAtomicRequest::cAtomicRequest() : request(drmModeAtomicAlloc()) {}

cAtomicRequest::~cAtomicRequest() noexcept {
    if (request != nullptr) {
        drmModeAtomicFree(request);
    }
}

// ============================================================================
// === STAGING ===
// ============================================================================

auto cAtomicRequest::AddBlob(uint32_t objectId, uint32_t propId, cDrmBlob blob) -> void {
    if (blob.GetId() == 0) [[unlikely]] {
        failed = true;
        return;
    }
    AddProp(objectId, propId, blob.GetId());
    blobs.push_back(std::move(blob));
}

auto cAtomicRequest::AddPlane(const DrmPlane &plane, uint32_t crtcId, uint32_t fbId, const PlaneArea &area) -> void {
    AddProp(plane.id, plane.crtcId, crtcId);
    AddProp(plane.id, plane.fbId, fbId);
    // SRC_* are 16.16 fixed point.
    AddProp(plane.id, plane.srcX, uint64_t{area.srcX} << 16);
    AddProp(plane.id, plane.srcY, uint64_t{area.srcY} << 16);
    AddProp(plane.id, plane.srcW, uint64_t{area.width} << 16);
    AddProp(plane.id, plane.srcH, uint64_t{area.height} << 16);
    AddProp(plane.id, plane.crtcX, area.dstX);
    AddProp(plane.id, plane.crtcY, area.dstY);
    AddProp(plane.id, plane.crtcW, area.width);
    AddProp(plane.id, plane.crtcH, area.height);
}

auto cAtomicRequest::AddPlaneOff(const DrmPlane &plane) -> void {
    AddProp(plane.id, plane.crtcId, 0);
    AddProp(plane.id, plane.fbId, 0);
}

auto cAtomicRequest::AddProp(uint32_t objectId, uint32_t propId, uint64_t value) -> void {
    if (propId == 0) {
        return;
    }
    if (request == nullptr || drmModeAtomicAddProperty(request, objectId, propId, value) < 0) [[unlikely]] {
        failed = true;
    }
}

// ============================================================================
// === COMMIT ===
// ============================================================================

[[nodiscard]] auto cAtomicRequest::Commit(int drmFd, uint32_t flags, uintptr_t userData) const -> int {
    if (request == nullptr || failed) [[unlikely]] {
        return ENOMEM;
    }
    const bool modeset = (flags & DRM_MODE_ATOMIC_ALLOW_MODESET) != 0 && (flags & DRM_MODE_ATOMIC_TEST_ONLY) == 0;
    const cMutexLock lock(modeset ? &HdmiModesetMutex() : nullptr);
    return -drmModeAtomicCommit(drmFd, request, flags, std::bit_cast<void *>(userData));
}
