// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file device.cpp
 * @brief cDevice subclass: PES routing, codec detection, audio-track plumbing, lifecycle.
 *
 * Threading model:
 *   - Main VDR thread: Clear/SetPlayMode/TrickSpeed/Freeze, audio-track hooks, OSD queries.
 *   - Receiver / dvbplayer thread: PlayVideo / PlayAudio / Poll / Flush.
 *   - Decoder/audio/display threads: owned by their subsystems.
 *
 * Subsystem lifetime follows initState (0=detached, 1=in-progress, 2=ready): AttachHardware() claims it by
 * CAS, DetachHardware() parks it at 1 during teardown. The decoder thread holds raw pointers to display and
 * audioProcessor, the Hyperion thread one to display, so DestroySubsystems() tears down hyperion -> decoder ->
 * display -> audioProcessor. Detach() must shut the player down before the hardware (see there).
 */

#include "device.h"
#include "audio.h"
#include "caps.h"
#include "common.h"
#include "config.h"
#include "decoder.h"
#include "display.h"
#include "hyperion.h"
#include "image.h"
#include "mediaplayer.h"
#include "osd.h"
#include "pes.h"
#include "stream.h"
#include "subtitle.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// POSIX
#include <fcntl.h>
#include <linux/vt.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

// DRM/KMS
#include <libdrm/drm.h>
#include <libdrm/drm_mode.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/codec.h>
#include <libavcodec/codec_id.h>
#include <libavcodec/packet.h>
#include <libavutil/avutil.h>
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/pixfmt.h>
}
#pragma GCC diagnostic pop

// VAAPI (only base types; profile/VPP enumeration lives in caps.cpp)
#include <va/va.h>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/channels.h>
#include <vdr/config.h>
#include <vdr/device.h>
#include <vdr/epg.h>
#include <vdr/font.h>
#include <vdr/i18n.h>
#include <vdr/osd.h>
#include <vdr/player.h>
#include <vdr/plugin.h>
#include <vdr/remux.h>
#include <vdr/spu.h>
#include <vdr/status.h>
#include <vdr/thread.h>
#include <vdr/tools.h>
#include <vdr/transfer.h>
#pragma GCC diagnostic pop

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

// AUDIO_QUEUE_HIGHWATER paces dvbplayer/PES replay (PlayAudio/Poll); AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER
// paces the single-cursor mediaplayer demux. MEDIAPLAYER_LOOKAHEAD_MAX_90K is the coarser PTS-distance
// brake (so a TS mux interleave offset can't over-fill the decoder jitterBuf after a seek).

/// Fallback ES window for DetectAudioCodec() when a single payload is inconclusive. Sized for AAC-LATM,
/// whose AudioMuxElements span PES boundaries, so its LOAS sync chains only across payloads (~2 frames,
/// ~1 KB). ADTS/MP2/AC-3 resolve on one payload and must not reach here: the front-erase lands mid-frame
/// and a ~1.5 KB AC-3 frame cannot fit a corroborating pair in 2 KB.
constexpr size_t DEVICE_AUDIO_DETECT_WINDOW_BYTES = 2048;
/// How long PlayAudio() may drop non-private_stream_1 PES after a dolby-entry track switch before it accepts
/// whatever the mux delivers. Two PES periods of headroom (AC-3 ~32 ms per PES, MPEG audio up to ~192 ms),
/// short enough that an unusual mux costs a hiccup, not the audio.
constexpr uint64_t DEVICE_AUDIO_TRACK_SWITCH_GRACE_MS = 500;
/// Grace after a channel switch before a stream that never decodes gets the encrypted notice. Also the
/// radio black-frame delay: SetPlayMode() arms both watchdogs from it so the graces cannot drift apart.
constexpr int DEVICE_ENCRYPTED_NOTICE_DELAY_MS = 3000;
#if APIVERSNUM >= 30014
/// eosDrainSinceMs once the drain has been reported: still latched (no second RequestEosDrain()), no longer pending.
constexpr uint64_t DEVICE_EOS_DRAIN_REPORTED = std::numeric_limits<uint64_t>::max();
#endif
/// Decoded-reserve depth that backpressures the mediaplayer demux, only while the audio clock is NOPTS.
/// With audio, the audio high-water covers that window; for video-only streams this is the sole gate against
/// a demuxer reading at file speed. Once the clock anchors, IsMediaplayerBackpressured() drops it: a video
/// gate on the single demux cursor would starve the audio queue. 3/4 of the reserve cap, so it engages before
/// the drop-oldest runaway guard (which would never throttle the demuxer).
constexpr size_t DEVICE_MEDIAPLAYER_BACKPRESSURE_FRAMES = (DECODER_RESERVE_CAPACITY * 3) / 4;
static_assert(DEVICE_MEDIAPLAYER_BACKPRESSURE_FRAMES < DECODER_RESERVE_CAPACITY,
              "mediaplayer backpressure must engage below the reserve cap");
///@{
/// radioSplashEventId cache sentinels; DVB event ids are 16-bit, so these never collide with one.
/// EMPTY = a blank frame is queued (distinct from event 0, so blank->caption still repaints).
/// DIRTY = repaint on the next poll; published before a forced submit so a failed submit is retried.
constexpr uint32_t DEVICE_RADIO_SPLASH_EVENT_EMPTY = std::numeric_limits<uint32_t>::max();
constexpr uint32_t DEVICE_RADIO_SPLASH_EVENT_DIRTY = DEVICE_RADIO_SPLASH_EVENT_EMPTY - 1;
///@}
/// How often the decoder tick re-checks the present EPG event while a radio splash is on screen.
/// Program boundaries are minutes apart; a few seconds stays responsive without taxing the Schedules lock.
constexpr int DEVICE_RADIO_SPLASH_POLL_MS = 2000;
/// Smallest total length of a non-final PES chunk VDR's cTsToPes makes of an oversized picture (remux.c GetPes:
/// `l = min(remaining, MAXPESLENGTH=0xFFF0)` plus the 6-byte header; a continuation adds a 3-byte extension,
/// so 65529). Only the TOTAL length tells "picture continues": `l` also counts the variable extension header
/// (8 bytes on the first slice with a PTS, 3 on continuations), so a payload-size test would cut the access
/// unit. `Length <` this is conservative: only a final slice of 65526..65529 bytes loses the early release
/// (latency, not correctness).
constexpr int VDR_PES_CHUNK_BYTES = 0xFFF0 + 6;

// --- Runtime display-mode switching (stability / rate-limit / matcher tolerances) ---
/// Tier-A rate tolerance (0.02%): rounding noise only. Keeps 59.94 and 60 distinct.
constexpr uint32_t DEVICE_DISPLAY_MODE_EXACT_TOLERANCE_PPM = 200;
/// No format published for this long after a stop: hand the output back to the default. Playback can end
/// in a source that never decodes (radio, scrambled, no free tuner), where nothing else moves the mode.
constexpr uint64_t DEVICE_DISPLAY_MODE_IDLE_RESTORE_MS = 5000;
/// Minimum gap between two applied changes. Each modeset costs an HDMI link retrain (~0.5-1 s of black),
/// so back-to-back switches must be impossible even if the stability gate passes twice in a row.
constexpr uint64_t DEVICE_DISPLAY_MODE_INTERVAL_MIN_MS = 3000;
/// Tier-B rate tolerance (0.5%), consulted only when tier A finds nothing. Lets 59.94 content land on a
/// 60 Hz-only panel and 23.976 on a 24 Hz-only one.
constexpr uint32_t DEVICE_DISPLAY_MODE_LOOSE_TOLERANCE_PPM = 5000;
constexpr uint32_t DEVICE_DISPLAY_MODE_RATE_MULTIPLE_MAX = 8; ///< Highest k considered in the k*source refresh search.
/// How long a reactively observed format must hold before it may drive a modeset. Live-TV formats churn
/// faster than this while the tuner settles, so only the one the viewer landed on gets through.
constexpr uint64_t DEVICE_DISPLAY_MODE_STABLE_MS = 1500;

// --- Stream-start trace milestones (cVaapiDevice::startTrace; see StreamStartTrace in common.h) ---
constexpr uint32_t TRACE_AUDIO_PES = 1U << 0;   ///< First audio PES reached PlayAudio()
constexpr uint32_t TRACE_AUDIO_CODEC = 1U << 1; ///< Audio codec confirmed and opened
constexpr uint32_t TRACE_VIDEO_PES = 1U << 2;   ///< First video PES reached PlayVideo()
constexpr uint32_t TRACE_VIDEO_KEY = 1U << 3;   ///< First keyframe PES (the first one the codec detector accepts)
constexpr uint32_t TRACE_VIDEO_CODEC = 1U << 4; ///< Video codec opened; the decoder takes over from here
/// All of the above: the milestones a switch arms.
constexpr uint32_t TRACE_DEVICE_ALL =
    TRACE_AUDIO_PES | TRACE_AUDIO_CODEC | TRACE_VIDEO_PES | TRACE_VIDEO_KEY | TRACE_VIDEO_CODEC;

} // namespace

// ============================================================================
// === DISPLAY MODE MATCHING ===
// ============================================================================

namespace {

/// Timing identity, stricter than IsSameOutputMode(): a CEA and a DMT 1080p60 look alike but are
/// different rasters. Compares every programmed field (equal totals can still split into a different
/// porch/sync), not type/name/vrefresh, which are metadata or derived.
[[nodiscard]] auto IsSameRaster(const drmModeModeInfo &a, const drmModeModeInfo &b, uint32_t ignoredFlags = 0) noexcept
    -> bool {
    return a.clock == b.clock && a.hdisplay == b.hdisplay && a.hsync_start == b.hsync_start &&
           a.hsync_end == b.hsync_end && a.htotal == b.htotal && a.hskew == b.hskew && a.vdisplay == b.vdisplay &&
           a.vsync_start == b.vsync_start && a.vsync_end == b.vsync_end && a.vtotal == b.vtotal && a.vscan == b.vscan &&
           (a.flags & ~ignoredFlags) == (b.flags & ~ignoredFlags);
}

/// Relative difference between two rates, in parts per million: fine enough for the exact tier (200 ppm)
/// to keep 59.94 and 60 apart.
[[nodiscard]] auto RateErrorPpm(uint32_t actualMilliHz, uint32_t targetMilliHz) noexcept -> uint32_t {
    if (targetMilliHz == 0) [[unlikely]] {
        return UINT32_MAX;
    }
    const uint64_t delta =
        actualMilliHz > targetMilliHz ? actualMilliHz - targetMilliHz : targetMilliHz - actualMilliHz;
    return static_cast<uint32_t>(std::min<uint64_t>(delta * 1000000ULL / targetMilliHz, UINT32_MAX));
}

/// Refresh stage, restricted to candidates already at the target resolution.
///
/// Two tiers over k = 1..DEVICE_DISPLAY_MODE_RATE_MULTIPLE_MAX. Tier A absorbs rounding only, so a genuine
/// 59.94 mode wins over 60 when the panel has both; tier B is the 0.5% net that lets 59.94 content settle
/// on a 60 Hz-only panel. Within a tier the HIGHEST k at or below the cap wins (25p -> 50 Hz, 29.97 ->
/// 59.94); k==1 is always in play, so a source faster than the cap is never forced down.
[[nodiscard]] auto SelectTargetRefresh(std::span<const DisplayModeCandidate> candidates, uint32_t targetWidth,
                                       uint32_t targetHeight, const StreamModeRequest &request,
                                       const DisplayModePolicy &policy) -> DisplayModeMatch {
    const auto atTargetSize = [&](const DisplayModeCandidate &candidate) noexcept -> bool {
        return candidate.width == targetWidth && candidate.height == targetHeight;
    };
    // Winners stay pointers into the span until the end, so every access dereferences an in-range element.
    const auto indexOf = [&](const DisplayModeCandidate *candidate) noexcept -> int {
        return static_cast<int>(candidate - candidates.data());
    };
    // "<mode picked> (<why>)". Never restate the source: SVDRP MODE and the syslog line already print the
    // stream next to the decision.
    const auto describe = [](std::string_view why, const DisplayModeCandidate &candidate) -> std::string {
        return std::format("{}x{}@{:.3f}Hz ({})", candidate.width, candidate.height,
                           static_cast<double>(candidate.refreshMilliHz) / 1000.0, why);
    };

    // For matching off and for no fitting multiple: the configured rate, else the fastest within the cap,
    // else PREFERRED, else the first.
    const auto pickFallback = [&](std::string_view why) -> DisplayModeMatch {
        const DisplayModeCandidate *exactDefault = nullptr;
        const DisplayModeCandidate *fastestCapped = nullptr;
        const DisplayModeCandidate *preferred = nullptr;
        const DisplayModeCandidate *anyMode = nullptr;
        for (const auto &candidate : candidates) {
            if (!atTargetSize(candidate)) {
                continue;
            }
            if (anyMode == nullptr) {
                anyMode = &candidate;
            }
            if (preferred == nullptr && candidate.preferred) {
                preferred = &candidate;
            }
            if (exactDefault == nullptr && RateErrorPpm(candidate.refreshMilliHz, policy.defaultRefreshMilliHz) <=
                                               DEVICE_DISPLAY_MODE_EXACT_TOLERANCE_PPM) {
                exactDefault = &candidate;
            }
            if (candidate.refreshMilliHz <= policy.maxRefreshMilliHz &&
                (fastestCapped == nullptr || candidate.refreshMilliHz > fastestCapped->refreshMilliHz)) {
                fastestCapped = &candidate;
            }
        }
        for (const auto *candidate : {exactDefault, fastestCapped, preferred, anyMode}) {
            if (candidate != nullptr) {
                return {.index = indexOf(candidate), .reason = describe(why, *candidate)};
            }
        }
        return {.index = -1, .reason = std::format("no mode at {}x{} ({})", targetWidth, targetHeight, why)};
    };

    if (!policy.matchRefresh) {
        return pickFallback("refresh matching off");
    }
    if (request.rateMilliHz == 0) [[unlikely]] {
        return pickFallback("source rate unknown");
    }

    for (const uint32_t tolerancePpm :
         {DEVICE_DISPLAY_MODE_EXACT_TOLERANCE_PPM, DEVICE_DISPLAY_MODE_LOOSE_TOLERANCE_PPM}) {
        const DisplayModeCandidate *best = nullptr;
        uint32_t bestK = 0;
        uint32_t bestErrorPpm = UINT32_MAX;
        for (uint32_t k = 1; k <= DEVICE_DISPLAY_MODE_RATE_MULTIPLE_MAX; ++k) {
            const uint64_t target = static_cast<uint64_t>(request.rateMilliHz) * k;
            if (target > UINT32_MAX) {
                break;
            }
            // k==1 reproduces the source rate, so it stays eligible above the cap; capping it would leave a
            // 120 fps source with no honest option.
            if (k > 1 && target > policy.maxRefreshMilliHz) {
                break;
            }
            for (const auto &candidate : candidates) {
                if (!atTargetSize(candidate)) {
                    continue;
                }
                const uint32_t errorPpm = RateErrorPpm(candidate.refreshMilliHz, static_cast<uint32_t>(target));
                if (errorPpm > tolerancePpm) {
                    continue;
                }
                // Higher k first (the ascending loop lets a later k overwrite), then the closest rate, then
                // the faster mode.
                const bool better =
                    best == nullptr || k > bestK || (k == bestK && errorPpm < bestErrorPpm) ||
                    (k == bestK && errorPpm == bestErrorPpm && candidate.refreshMilliHz > best->refreshMilliHz);
                if (better) {
                    best = &candidate;
                    bestK = k;
                    bestErrorPpm = errorPpm;
                }
            }
        }
        if (best != nullptr) {
            return {.index = indexOf(best),
                    .reason =
                        describe(std::format("{} x{}, {} ppm",
                                             tolerancePpm == DEVICE_DISPLAY_MODE_EXACT_TOLERANCE_PPM ? "exact" : "near",
                                             bestK, bestErrorPpm),
                                 *best)};
        }
    }

    return pickFallback(std::format("no multiple of {:.3f}Hz available", //
                                    static_cast<double>(request.rateMilliHz) / 1000.0));
}

/// Resolution stage: the (width, height) the output should run at.
///
/// Smallest candidate size that still covers the stream's coded frame, so the picture maps 1:1 and the
/// sink upscales; never below policy.minHeight, which pins the resolution when set to the panel's native
/// height. A stream larger than anything the panel offers gets the largest size and the VPP downscales.
[[nodiscard]] auto SelectTargetResolution(std::span<const DisplayModeCandidate> candidates,
                                          const StreamModeRequest &request, const DisplayModePolicy &policy)
    -> std::pair<uint32_t, uint32_t> {
    const std::pair<uint32_t, uint32_t> fallback{policy.defaultWidth, policy.defaultHeight};
    if (!policy.matchResolution) {
        return fallback;
    }

    bool haveFit = false;
    std::pair<uint32_t, uint32_t> best{};
    std::pair<uint32_t, uint32_t> largest{};
    uint64_t bestArea = 0;
    uint64_t largestArea = 0;
    for (const auto &candidate : candidates) {
        if (candidate.height < policy.minHeight) {
            continue;
        }
        const uint64_t area = static_cast<uint64_t>(candidate.width) * candidate.height;
        if (area > largestArea) {
            largestArea = area;
            largest = {candidate.width, candidate.height};
        }
        if (candidate.width < request.width || candidate.height < request.height) {
            continue;
        }
        if (!haveFit || area < bestArea) {
            haveFit = true;
            bestArea = area;
            best = {candidate.width, candidate.height};
        }
    }

    if (haveFit) {
        return best;
    }
    if (largestArea > 0) {
        return largest; // stream exceeds the panel: run native, let the VPP downscale
    }
    return fallback; // minHeight excluded everything
}

} // namespace

[[nodiscard]] auto BuildModeCandidates(std::span<const drmModeModeInfo> modes, const drmModeModeInfo &defaultMode)
    -> std::vector<DisplayModeCandidate> {
    std::vector<DisplayModeCandidate> candidates;
    candidates.reserve(modes.size());

    // Aspect gate: keep only timings shaped like the mode the operator/EDID settled on, so a legacy 4:3
    // entry can never stretch the picture. Compared on the PICTURE aspect, not hdisplay/vdisplay: a pixel
    // ratio test rejects every anamorphic SD mode on a 16:9 panel, making the 576p minimum act like 720p.
    const double referenceAspect = (defaultMode.hdisplay > 0 && defaultMode.vdisplay > 0)
                                       ? ModePictureAspect(defaultMode)
                                       : CONFIG_DISPLAY_ASPECT_DEFAULT;
    constexpr double kAspectTolerance = 0.02;

    uint16_t index = 0;
    for (const auto &mode : modes) {
        const uint16_t modeIndex = index++;
        if (mode.hdisplay == 0 || mode.vdisplay == 0) {
            continue;
        }
        // Interlaced output is unusable: the VPP emits progressive frames and scanout has no field
        // interleaving. A 3D twin (DRM_CLIENT_CAP_STEREO_3D) is never a 2D candidate; SelectStereoTwinLocked()
        // picks it.
        if ((mode.flags & (DRM_MODE_FLAG_INTERLACE | DRM_MODE_FLAG_3D_MASK)) != 0) {
            continue;
        }
        const uint32_t rateMilliHz = ModeRefreshMilliHz(mode);
        if (rateMilliHz == 0) {
            continue;
        }
        if (std::abs(ModePictureAspect(mode) - referenceAspect) > referenceAspect * kAspectTolerance) {
            continue;
        }
        candidates.push_back({.height = mode.vdisplay,
                              .index = modeIndex,
                              .preferred = (mode.type & DRM_MODE_TYPE_PREFERRED) != 0,
                              .refreshMilliHz = rateMilliHz,
                              .width = mode.hdisplay});
    }

    // Second pass: one candidate per distinct output. A connector often lists 1920x1080@60 twice (CEA and
    // DMT rasters); keeping both lets the matcher install the default mode's twin, which IsSameOutputMode()
    // calls "already there", so RestoreDefaultModeLocked() never puts the sink back on its own timing. Keep
    // the default raster, else a PREFERRED one, else the first listed.
    const auto rankOf = [modes, &defaultMode](const DisplayModeCandidate &candidate) noexcept -> int {
        if (IsSameRaster(*std::next(modes.begin(), candidate.index), defaultMode)) {
            return 2;
        }
        return candidate.preferred ? 1 : 0;
    };
    std::vector<DisplayModeCandidate> unique;
    unique.reserve(candidates.size());
    for (const auto &candidate : candidates) {
        const auto twin = std::ranges::find_if(unique, [&candidate](const DisplayModeCandidate &kept) noexcept -> bool {
            return kept.width == candidate.width && kept.height == candidate.height &&
                   kept.refreshMilliHz == candidate.refreshMilliHz;
        });
        if (twin == unique.end()) {
            unique.push_back(candidate);
        } else if (rankOf(candidate) > rankOf(*twin)) {
            *twin = candidate;
        }
    }
    candidates = std::move(unique);

    // Third pass: drop the CEA pixel-repetition rasters (1440x576, 2880x576: 720x576 with each pixel sent
    // two or four times). Same picture at 2x/4x the pixel clock; the VPP would upscale for no detail.
    // Redundant = another candidate shares height, rate and EXACT picture aspect at an integer fraction of
    // the width. The exact aspect keeps distinct near-16:9 timings apart: 1360x768 and 1366x768 differ in
    // aspect and are not multiples, so both survive.
    const auto aspectOf = [modes](const DisplayModeCandidate &candidate) noexcept -> AspectRatio {
        return ModePictureAspectRatio(*std::next(modes.begin(), candidate.index));
    };
    // The default mode is exempt: the matcher falls back to its resolution, so dropping it (--resolution
    // 1440x576 names a repeated raster) would leave the refresh stage nothing at the target size.
    const uint32_t defaultRateMilliHz = ModeRefreshMilliHz(defaultMode);
    const auto isDefaultMode = [&](const DisplayModeCandidate &candidate) noexcept -> bool {
        return candidate.width == defaultMode.hdisplay && candidate.height == defaultMode.vdisplay &&
               candidate.refreshMilliHz == defaultRateMilliHz;
    };
    std::vector<DisplayModeCandidate> distinct;
    distinct.reserve(candidates.size());
    // A separate vector: erasing in place would let the predicate see moved-from candidates.
    for (const auto &candidate : candidates) {
        if (isDefaultMode(candidate)) {
            distinct.push_back(candidate);
            continue;
        }
        const AspectRatio aspect = aspectOf(candidate);
        const bool repeats = std::ranges::any_of(candidates, [&](const DisplayModeCandidate &base) -> bool {
            if (base.height != candidate.height || base.refreshMilliHz != candidate.refreshMilliHz ||
                base.width >= candidate.width || (candidate.width % base.width) != 0) {
                return false;
            }
            const AspectRatio baseAspect = aspectOf(base);
            return baseAspect.num == aspect.num && baseAspect.den == aspect.den;
        });
        if (!repeats) {
            distinct.push_back(candidate);
        }
    }
    return distinct;
}

[[nodiscard]] auto SelectDisplayMode(std::span<const DisplayModeCandidate> candidates, const StreamModeRequest &request,
                                     const DisplayModePolicy &policy) -> DisplayModeMatch {
    if (candidates.empty()) [[unlikely]] {
        return {.index = -1, .reason = "no usable connector modes"};
    }
    const auto [targetWidth, targetHeight] = SelectTargetResolution(candidates, request, policy);
    return SelectTargetRefresh(candidates, targetWidth, targetHeight, request, policy);
}

// ============================================================================
// === DRM DEVICES ===
// ============================================================================

DrmDevices::~DrmDevices() noexcept {
    if (!deviceList.empty()) {
        drmFreeDevices(deviceList.data(), static_cast<int>(deviceList.size()));
    }
}

// ============================================================================
// === ENUMERATION ===
// ============================================================================

[[nodiscard]] auto DrmDevices::begin() -> std::vector<drmDevicePtr>::iterator { return deviceList.begin(); }

[[nodiscard]] auto DrmDevices::end() -> std::vector<drmDevicePtr>::iterator { return deviceList.end(); }

[[nodiscard]] auto DrmDevices::Enumerate() -> bool {
    // Free the previous enumeration's per-entry refs before reuse.
    if (!deviceList.empty()) {
        drmFreeDevices(deviceList.data(), static_cast<int>(deviceList.size()));
        deviceList.clear();
    }

    deviceList.resize(64); // real systems have 1-4 nodes
    const int result = drmGetDevices2(0, deviceList.data(), static_cast<int>(deviceList.size()));

    if (result > 0) {
        deviceList.resize(static_cast<size_t>(result));
        dsyslog("vaapivideo/device: found %d DRM device(s)", result);
    } else {
        if (result < 0) {
            esyslog("vaapivideo/device: drmGetDevices2 failed: %s", std::strerror(-result));
        } else {
            dsyslog("vaapivideo/device: no DRM devices found");
        }
        deviceList.clear();
    }
    return HasDevices();
}

[[nodiscard]] auto DrmDevices::HasDevices() const noexcept -> bool { return !deviceList.empty(); }

// ============================================================================
// === VAAPI DEVICE ===
// ============================================================================

namespace {

/// VDR attaches a launched player only from its main loop, and cTransfer::Receive() discards the TS until
/// then. That pass comes late: after a key zap the skin draws the channel display first (signal bars block
/// in FE_GET_PROPERTY), after an SVDRP/plugin switch the loop sleeps in cRemote::Get(1000). ChannelSwitch()
/// fires right after cControl::Launch() inside SetChannel(), so attaching there lets the stream flow at
/// once; the main loop's Attach() becomes a no-op. Lock order is VDR's own (mutexChannel -> cControl).
class cVaapiSwitchAttacher : public cStatus {
  public:
    /// Registers with VDR's cStatus list; reacts to switches of @p ownerDevice only.
    explicit cVaapiSwitchAttacher(const cVaapiDevice *ownerDevice) : owner(ownerDevice) {}
    ~cVaapiSwitchAttacher() noexcept override = default; ///< cStatus unregisters it.
    ///@{
    /// VDR lists it by address in cStatus: no copies, no moves.
    cVaapiSwitchAttacher(const cVaapiSwitchAttacher &) = delete;
    cVaapiSwitchAttacher(cVaapiSwitchAttacher &&) noexcept = delete;
    auto operator=(const cVaapiSwitchAttacher &) -> cVaapiSwitchAttacher & = delete;
    auto operator=(cVaapiSwitchAttacher &&) noexcept -> cVaapiSwitchAttacher & = delete;
    ///@}

  protected:
    /// Attaches the transfer player launched by a live switch on our primary device, if it is one.
    auto ChannelSwitch(const cDevice *device, int channelNumber, bool liveView) -> void override;

  private:
    const cVaapiDevice *owner; ///< Our device; switches VDR reports for any other device are ignored
};

auto cVaapiSwitchAttacher::ChannelSwitch(const cDevice *device, const int channelNumber, const bool liveView) -> void {
    // Number 0 reports the start of a switch, before anything is launched. A detached device leaves the
    // attach (and its "no decoder" handling) to the main loop.
    if (channelNumber == 0 || !liveView || device != owner || device != cDevice::PrimaryDevice() ||
        !owner->IsHardwareReady()) {
        return;
    }
    // Held across Attach() (recursive), so the control attached is the one checked. By type, not identity:
    // a newer transfer control is what the main loop would attach next anyway; anything else is left to it.
    cMutexLock controlLock;
    if (!dynamic_cast<cTransferControl *>(cControl::Control(controlLock, /*Hidden=*/true))) {
        return;
    }
    dsyslog("vaapivideo/device: channel %d -- attaching the transfer player at the switch (%s thread)", channelNumber,
            cThread::IsMainThread() != 0 ? "main" : "switching");
    cControl::Attach();
}

} // namespace

cVaapiDevice::cVaapiDevice()
    : spuDecoder(std::make_unique<cVaapiSpuDecoder>(*this)),
      switchAttacher(std::make_unique<cVaapiSwitchAttacher>(this)) {
    dsyslog("vaapivideo/device: created");
    SetDescription("VAAPI Video Device");
    SetVideoFormat(true);
}

cVaapiDevice::~cVaapiDevice() noexcept {
    // First, so no later SetChannel() attaches into a half-destroyed device. Removal does not wait for a
    // running callback (VDR walks cStatus unlocked), but SVDRP is stopped before the devices.
    switchAttacher.reset();

    // CheckDecoder=false: the decoder may already be gone (after Detach()), and the HasDecoder() gate would
    // misreport this device as non-primary.
    dsyslog("vaapivideo/device: destroying (isPrimary=%d)", IsPrimaryDevice(/*CheckDecoder=*/false));

    // Demote first, so VDR routes no PlayVideo/OSD calls into a half-destroyed device.
    if (IsPrimaryDevice(/*CheckDecoder=*/false)) {
        cDevice::MakePrimaryDevice(false);
    }

    DetachAllReceivers();

    // The OSD provider outlives this device (VDR frees it in cOsdProvider::Shutdown()), so sever its
    // display pointer first.
    if (auto *vaapiProvider = cVaapiOsdProvider::GetInstance()) {
        vaapiProvider->DetachDisplay();
        dsyslog("vaapivideo/device: OSD provider detached from display");
    }

    if (audioProcessor || decoder || display) {
        DestroySubsystems();
    }

    CloseHardware();

    dsyslog("vaapivideo/device: destroyed");
}

// ============================================================================
// === cDevice OVERRIDES (public in cDevice) ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::CanScaleVideo(const cRect &rect, int /*alignment*/) -> cRect {
    if (!IsHardwareReady() || !display) [[unlikely]] {
        return cRect::Null;
    }
    // An off-screen window is honored as asked (ScaleVideo hides the video); cRect::Null would make a skin
    // fall back to full-screen video.
    return display->IsVideoRectOffScreen(rect) ? rect : display->NormalizeVideoRect(rect);
}

namespace {
/// Min spacing between Clear() diagnostic logs; collapses a scrub/seek Clear() burst to ~1 line/s.
constexpr uint64_t DEVICE_CLEAR_LOG_COOLDOWN_MS = 1000;
} // namespace

auto cVaapiDevice::Clear() -> void {
    // Stream boundary: drop a format still aging in the display-mode stability gate before it matures
    // against a stream that is gone.
    DisarmModeCandidate();

    // Thread + delta log, to trace unexpected callers (expected: cDvbPlayer::Empty() for pause/play/trick/
    // goto, cTransfer::Receive() on live-TV retry exhaustion). A scrub fires one Clear() per jump (~80 in a
    // burst), so a burst logs one line per DEVICE_CLEAR_LOG_COOLDOWN_MS with the coalesced count.

    const auto nowMs = cTimeMs::Now();
    const uint64_t prevMs = lastClearMs.exchange(nowMs, std::memory_order_relaxed);
    clearsSinceLog.fetch_add(1, std::memory_order_relaxed);
    if (prevMs == 0 || nowMs - lastClearLogMs.load(std::memory_order_relaxed) >= DEVICE_CLEAR_LOG_COOLDOWN_MS) {
        std::array<char, 16> threadName{};
        (void)pthread_getname_np(pthread_self(), threadName.data(), threadName.size());
        const unsigned coalesced = clearsSinceLog.exchange(0, std::memory_order_relaxed);
        if (prevMs == 0) {
            dsyslog("vaapivideo/device: Clear() thread='%s' (first call)", threadName.data());
        } else if (coalesced > 1) {
            dsyslog("vaapivideo/device: Clear() thread='%s' delta=%llums (+%u more coalesced)", threadName.data(),
                    static_cast<unsigned long long>(nowMs - prevMs), coalesced - 1);
        } else {
            dsyslog("vaapivideo/device: Clear() thread='%s' delta=%llums", threadName.data(),
                    static_cast<unsigned long long>(nowMs - prevMs));
        }
        lastClearLogMs.store(nowMs, std::memory_order_relaxed);
    }

    cDevice::Clear();

#if APIVERSNUM >= 30014
    CancelEosDrain("Clear()");
#endif

    // trickSpeed is NOT reset: VDR calls Clear() at the start of trick play, and resetting would cancel it.

    // trickAudioPts is position state: kept, it would pin the radio STC where the trick stopped. Safe because
    // cDvbPlayer::Empty() reads GetSTC() for its resume index BEFORE calling DeviceClear().
    trickAudioPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    // A seek jumps the PTS timeline: the first frame at the new position is no EOF repeat of the old one.
    ResetReplayAudioEofBaseline();
    // A seek may cross the wrap, a new channel has its own clock: the next PES starts the timeline.
    pesPtsReference.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    // Same in-session test as HandleAudioTrackChange(): once this stream has delivered audio, the next PES
    // may still be the OLD track's (replay switches tracks without a device hook, see below), so the
    // fresh-stream fast paths must go. SetPlayMode() re-arms the flag after its own Clear().
    if (audioPesSeen.load(std::memory_order_relaxed)) {
        audioFreshStart.store(false, std::memory_order_relaxed);
    }

    // Force audio codec re-detection. The only hook on the replay track switch: "audi N" ->
    // cDvbPlayer::SetAudioTrack -> Goto -> Empty -> DeviceClear -> here. VDR bypasses SetAudioTrackDevice()
    // while a cPlayer is attached, so without this the old decoder is fed the new track's bitstream and audio
    // dies silently. Safe against PlayAudio(): in replay both run under cDvbPlayer's thread lock, and
    // audioDetectGen retires any in-flight detection on other threads.
    ResetAudioCodecState();

    // Keeps the display thread from re-presenting a surface the decoder flush is about to invalidate.
    if (display) [[likely]] {
        display->BeginStreamSwitch();
    }

    if (decoder) [[likely]] {
        decoder->Clear();
    }

    if (display) [[likely]] {
        display->EndStreamSwitch();
    }

    if (audioProcessor) [[likely]] {
        audioProcessor->Clear();
    }
}

[[nodiscard]] auto cVaapiDevice::DeviceName() const -> cString {
    // SVDRP PRIM (no-arg) and LSTD render this. drmPath is latched by Initialize(), connectorName comes from
    // -c or the first attach's TryAcceptConnector(); before that (between the ctor and Initialize(), or
    // --detached before the first attach) show what is known.
    if (drmPath.empty()) {
        return "vaapivideo";
    }
    if (connectorName.empty()) {
        return cString::sprintf("vaapivideo %s", drmPath.c_str());
    }
    return cString::sprintf("vaapivideo %s %s", drmPath.c_str(), connectorName.c_str());
}

[[nodiscard]] auto cVaapiDevice::DeviceType() const -> cString { return "VAAPI"; }

[[nodiscard]] auto cVaapiDevice::Flush(int TimeoutMs) -> bool {
    // Decoder packet queue only: audio drains under its own ALSA backpressure and does not linger past
    // channel switches. Should it ever, wait for the audio queue here too.
    dsyslog("vaapivideo/device: Flush(%d)", TimeoutMs);

    if (!decoder) {
        return true;
    }

    const cTimeMs timeout(TimeoutMs);
    while (!decoder->IsQueueEmpty() && !timeout.TimedOut()) {
        cCondWait::SleepMs(10);
    }

    return decoder->IsQueueEmpty();
}

auto cVaapiDevice::Freeze() -> void {
    cDevice::Freeze();
    paused.store(true, std::memory_order_relaxed);

    // Nothing queued is dropped: both players resume from their read position, so every delivered packet
    // is still to be shown. The sync EMA survives too (a reset would reseed on resume).
    if (decoder) [[likely]] {
        // Hold the drain: presenting on against the stopped clock would drift the head ahead of it.
        decoder->SetDevicePaused(true);
    }
    // Silence the display's underrun ("queue empty Nms") log: with the drain held, re-presenting the last
    // frame is intended, and the log would otherwise run until DISPLAY_UNDERRUN_IDLE_MAX_MS (10 s) gives up.
    if (display) [[likely]] {
        display->SetDevicePaused(true);
    }

    // Pause the ring instead of dropping it (its ~800 ms are part of the stream) and pin the clock at the
    // DAC, so resume continues exactly where the pause began.
    if (audioProcessor) [[likely]] {
        audioProcessor->PauseOutput();
    }
}

auto cVaapiDevice::GetOsdSize(int &Width, int &Height, double &PixelAspect) -> void {
    // Hot (skin repaints). Tiers: cached; live (fills the cache); config before init (NOT cached, the display
    // may still appear). The display tiers are gated on IsHardwareReady(), the acquire paired with
    // AttachHardware()'s publish, so a repaint never races a half-built display.
    //
    // Keying the cache on the mode generation is the whole OSD resize for runtime mode switching: VDR's
    // 1 Hz cOsdProvider::UpdateOsdSize() poll lands here, sees the new size, recomputes Setup.OSDWidth/Height
    // and fonts and bumps osdState, so open menus reopen on a cVaapiOsd sized for the new mode.
    //
    // PixelAspect is VDR's PIXEL aspect hint (cDevice returns 1.0), not the screen shape: 1.0 except on the
    // anamorphic SD timings. VDR core never reads it back; it lands in Setup.OSDAspect for skins.
    if (IsHardwareReady() && display) [[likely]] {
        // Size and pixel aspect are separate atomics: bracket both with the mode generation and retry, or a
        // modeset mid-read CACHES a new size with the old aspect. Cannot spin: a retry needs another modeset.
        uint64_t modeGeneration = display->GetModeGeneration();
        uint32_t outputWidth = 0;
        uint32_t outputHeight = 0;
        double pixelAspect = 1.0;
        for (bool coherent = false; !coherent;) {
            display->GetOutputGeometry(outputWidth, outputHeight);
            const AspectRatio par = display->GetOutputPixelAspect();
            pixelAspect = par.den > 0 ? static_cast<double>(par.num) / static_cast<double>(par.den) : 1.0;
            const uint64_t recheck = display->GetModeGeneration();
            coherent = (recheck == modeGeneration);
            modeGeneration = recheck;
        }

        if (osdWidth > 0 && osdHeight > 0 && osdModeGeneration == modeGeneration) [[likely]] {
            Width = osdWidth;
            Height = osdHeight;
            PixelAspect = pixelAspect;
            return;
        }
        if (display->IsInitialized()) {
            osdWidth = static_cast<int>(outputWidth);
            osdHeight = static_cast<int>(outputHeight);
            osdModeGeneration = modeGeneration;
            Width = osdWidth;
            Height = osdHeight;
            PixelAspect = pixelAspect;
            dsyslog("vaapivideo/device: OSD size %dx%d pixel-aspect=%.3f screen-aspect=%.3f", Width, Height,
                    PixelAspect, display->GetAspectRatio());
            return;
        }
    }

    Width = static_cast<int>(vaapiConfig.display.GetWidth());
    Height = static_cast<int>(vaapiConfig.display.GetHeight());
    PixelAspect = 1.0; // pre-init fallback: --resolution names a square-pixel raster
}

[[nodiscard]] auto cVaapiDevice::GetSpuDecoder() -> cSpuDecoder * {
    // The decoder draws on VDR's one OSD, which belongs to the primary device.
    return IsPrimaryDevice() ? spuDecoder.get() : nullptr;
}

[[nodiscard]] auto cVaapiDevice::GetSTC() -> int64_t {
    // Video PTS outranks the (truer) audio clock: cDvbPlayer only does mark/position math, where one frame
    // is accurate enough, and video is valid during the audio prime window. Not for A/V sync: it is the
    // frame the present thread last released, so it LEADS the screen and the audio clock by the sync wait
    // plus the display queue. 33-bit, as VDR matches it against the recording's PTS.
    if (decoder) [[likely]] {
        if (const int64_t pts = decoder->GetLastPts(); pts != AV_NOPTS_VALUE) {
            return ToPesDomain(pts);
        }
    }

    // Audio-only (radio) replay stamps no video PTS, yet VDR requires a valid STC in normal AND trick modes
    // (vdr/device.h): cDvbPlayer maps it to a frame index for the position display and the post-trick resume.
    // During a trick the output is dropped and the DAC clock goes stale, so the last stepped PTS is the
    // position; at trickSpeed 0 the audio clock wins again (slow-forward exits without a Clear(), so the
    // latch can outlive its trick). Acquire pairs with TrickSpeed()'s release-store, which resets the latch
    // first: a reader seeing a new trick's speed cannot read the previous trick's position.
    if (trickSpeed.load(std::memory_order_acquire) != 0) {
        if (const int64_t trickPts = trickAudioPts.load(std::memory_order_relaxed); trickPts != AV_NOPTS_VALUE) {
            return ToPesDomain(trickPts);
        }
    }
    if (audioProcessor) {
        if (const int64_t clock = audioProcessor->GetClock(); clock != AV_NOPTS_VALUE) {
            return ToPesDomain(clock);
        }
    }
    return -1;
}

auto cVaapiDevice::GetVideoSize(int &Width, int &Height, double &VideoAspect) -> void {
    // Skins repaint on the 0 -> non-zero transition, so report 0x0, not stale dimensions, until a frame decodes.
    if (!HasDecoder()) [[unlikely]] {
        Width = Height = 0;
        VideoAspect = 1.0;
        return;
    }

    Width = decoder->GetStreamWidth();
    Height = decoder->GetStreamHeight();
    VideoAspect = decoder->GetStreamAspect();

    if (Width == 0 || Height == 0) [[unlikely]] {
        VideoAspect = 1.0; // codec open but pre-first-frame; aspect would be NaN
    }
}

// --- GrabImage helpers ---

namespace {

///@{
/// Upper bounds on GRAB's requested output size (DCI-8K width, 8K UHD height). VDR's CmdGRAB forwards
/// SizeX/SizeY with only a numeric check, so an absurd request must not drive a multi-gigabyte scale
/// allocation (remote OOM via an exposed SVDRP port). Oversize is rejected, not clamped: a clamped image
/// is not what the caller asked for. The per-axis caps also bound the pixel count.
constexpr int DEVICE_GRAB_HEIGHT_MAX = 4320;
constexpr int DEVICE_GRAB_WIDTH_MAX = 8192;
///@}

/// GrabImage() buffer: VDR free()s it, hence malloc.
[[nodiscard]] auto AllocGrabBuffer(size_t bytes) noexcept -> uchar * {
    return static_cast<uchar *>(std::malloc(bytes)); // NOLINT(cppcoreguidelines-no-malloc) -- VDR free()s it
}

/// Pad filter that reproduces the on-screen placement inside the grab canvas; empty when none is needed.
/// The VPP has already DAR-fitted the fb to videoRect (no DRM scaler), so only a sub-rect (skin
/// thumbnail mode) needs a pad to the full output size.
[[nodiscard]] auto BuildGrabLayoutChain(const AVFrame *frame, const cVaapiDisplay &display) -> std::string {
    if (!frame || frame->width <= 0 || frame->height <= 0) [[unlikely]] {
        return {};
    }
    const auto placement = FitVideoToRect(static_cast<uint32_t>(frame->width), static_cast<uint32_t>(frame->height),
                                          display.GetVideoRect());
    const uint32_t outW = display.GetOutputWidth();
    const uint32_t outH = display.GetOutputHeight();
    if (placement.width == 0 ||
        (placement.destX == 0 && placement.destY == 0 && placement.width == outW && placement.height == outH)) {
        return {};
    }
    return std::format("pad={}:{}:{}:{}:color=black", outW, outH, placement.destX, placement.destY);
}

/// Encode a single YUV420P AVFrame as a JFIF JPEG via libavcodec MJPEG into a malloc()'d buffer.
/// @p quality is 1..100 (higher = better); <= 0 maps to 95.
[[nodiscard]] auto EncodeMjpeg(const AVFrame *yuv420p, int quality, int &outSize) -> uchar * {
    const AVCodec *codec = avcodec_find_encoder(AV_CODEC_ID_MJPEG);
    if (!codec) [[unlikely]] {
        esyslog("vaapivideo/device: no MJPEG encoder in this FFmpeg build");
        return nullptr;
    }

    std::unique_ptr<AVCodecContext, FreeAVCodecContext> ctx{avcodec_alloc_context3(codec)};
    if (!ctx) [[unlikely]] {
        return nullptr;
    }

    // FFmpeg deprecates the YUVJ formats; yuv420p + color_range=JPEG yields full-range JFIF without warnings.
    ctx->pix_fmt = AV_PIX_FMT_YUV420P;
    ctx->width = yuv420p->width;
    ctx->height = yuv420p->height;
    ctx->time_base = {.num = 1, .den = 25}; // arbitrary; MJPEG is stateless
    ctx->color_range = AVCOL_RANGE_JPEG;

    // FFmpeg's quality scale: smaller global_quality = better. Map 1..100 -> [FF_QP2LAMBDA*100 .. FF_QP2LAMBDA*1].
    const int q = (quality > 0) ? std::clamp(quality, 1, 100) : 95;
    ctx->global_quality = FF_QP2LAMBDA * (101 - q);
    ctx->flags |= AV_CODEC_FLAG_QSCALE;

    if (const int ret = avcodec_open2(ctx.get(), codec, nullptr); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/device: avcodec_open2(mjpeg) failed: %s", AvErr(ret).data());
        return nullptr;
    }

    if (const int ret = avcodec_send_frame(ctx.get(), yuv420p); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/device: avcodec_send_frame(mjpeg) failed: %s", AvErr(ret).data());
        return nullptr;
    }

    std::unique_ptr<AVPacket, FreeAVPacket> pkt{av_packet_alloc()};
    if (!pkt) [[unlikely]] {
        return nullptr;
    }
    if (const int ret = avcodec_receive_packet(ctx.get(), pkt.get()); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/device: avcodec_receive_packet(mjpeg) failed: %s", AvErr(ret).data());
        return nullptr;
    }

    uchar *buf = AllocGrabBuffer(static_cast<size_t>(pkt->size));
    if (!buf) [[unlikely]] {
        return nullptr;
    }
    std::memcpy(buf, pkt->data, static_cast<size_t>(pkt->size));
    outSize = pkt->size;
    return buf;
}

/// Serialize an RGB24 AVFrame as a P6 PNM (text header + raw RGB) into a malloc()'d buffer.
[[nodiscard]] auto EncodePnm(const AVFrame *rgb24, int &outSize) -> uchar * {
    const std::string header = std::format("P6\n{} {}\n255\n", rgb24->width, rgb24->height);
    const size_t rowBytes = static_cast<size_t>(rgb24->width) * 3;
    const size_t pixelBytes = rowBytes * static_cast<size_t>(rgb24->height);
    const size_t total = header.size() + pixelBytes;

    uchar *buf = AllocGrabBuffer(total);
    if (!buf) [[unlikely]] {
        return nullptr;
    }

    uchar *dst = std::ranges::copy(header, buf).out;
    const uint8_t *src = rgb24->data[0];
    for (int y = 0; y < rgb24->height; ++y) {
        std::memcpy(dst, src, rowBytes); // skip linesize padding
        dst += rowBytes;
        src += rgb24->linesize[0];
    }

    outSize = static_cast<int>(total);
    return buf;
}

} // namespace

[[nodiscard]] auto cVaapiDevice::GrabImage(int &Size, bool Jpeg, int Quality, int SizeX, int SizeY) -> uchar * {
    if (!IsHardwareReady() || !display) [[unlikely]] {
        dsyslog("vaapivideo/device: cannot grab -- hardware not attached");
        return nullptr;
    }

    // Before the expensive surface grab and tonemap; see DEVICE_GRAB_WIDTH_MAX for why VDR does not bound these.
    if (SizeX > DEVICE_GRAB_WIDTH_MAX || SizeY > DEVICE_GRAB_HEIGHT_MAX) [[unlikely]] {
        esyslog("vaapivideo/device: cannot grab %dx%d -- exceeds the %dx%d limit", SizeX, SizeY, DEVICE_GRAB_WIDTH_MAX,
                DEVICE_GRAB_HEIGHT_MAX);
        return nullptr;
    }

    // 1. Snapshot the displayed VAAPI surface to host memory (NV12 or P010), with the connector's HDR state.
    StreamHdrKind hdrKind{StreamHdrKind::Sdr};
    auto srcFrame = display->GrabDisplayedFrame(hdrKind);
    if (!srcFrame) [[unlikely]] {
        return nullptr; // GrabDisplayedFrame() logged why
    }

    // 2. HDR from the display's state, NOT srcFrame->color_trc: av_hwframe_transfer_data strips all color
    // metadata. Re-stamp it for zscale/tonemap AND pass colorspace+range as buffersrc options (zscale reads
    // those from the LINK). SDR is what the VPP converts to (scale_vaapi out_color_matrix=bt709, tv range);
    // left unspecified, swscale would decode BT.601 and shift the hues.
    const bool isHdr = (hdrKind != StreamHdrKind::Sdr);
    if (isHdr) {
        srcFrame->color_primaries = AVCOL_PRI_BT2020;
        srcFrame->color_trc = (hdrKind == StreamHdrKind::Hlg) ? AVCOL_TRC_ARIB_STD_B67 : AVCOL_TRC_SMPTE2084;
    }
    srcFrame->colorspace = isHdr ? AVCOL_SPC_BT2020_NCL : AVCOL_SPC_BT709;
    srcFrame->color_range = AVCOL_RANGE_MPEG;
    // HDR-to-SDR tonemap (FFmpeg wiki shape; zscale needs libzimg): PQ/HLG -> linear (npl=200, about
    // BT.2408 graphics white) -> gbrpf32le (linear samples need RGB) -> BT.709 gamut -> hable -> BT.709
    // gamma/matrix, PC range -> yuv420p (RunOneShotFilter appends rgb24).
    //   peak=1 must be EXPLICIT: the default 0 derives the peak from MaxCLL/mastering metadata (~5 for
    //     1000-nit HDR10) and grays the whites. 1 clips >= npl to white, right for an SDR grab. An integer:
    //     FFmpeg's strtod() follows VDR's locale and rejects "1.0" under a decimal comma.
    //   r=pc (not tv) avoids swscale's TV->PC expansion clamping max RGB near Y=235.
    //   desat=1: the default 2 over-desaturates toward white.
    std::string videoChain;
    if (isHdr) {
        videoChain = "zscale=t=linear:npl=200,format=gbrpf32le,zscale=p=bt709,"
                     "tonemap=hable:desat=1:peak=1,"
                     "zscale=t=bt709:m=bt709:r=pc,format=yuv420p";
    }
    if (const std::string layoutChain = BuildGrabLayoutChain(srcFrame.get(), *display); !layoutChain.empty()) {
        if (!videoChain.empty()) {
            videoChain += ',';
        }
        videoChain += layoutChain;
    }
    auto rgb24 =
        RunOneShotFilter(srcFrame.get(), videoChain, AV_PIX_FMT_RGB24, srcFrame->colorspace, srcFrame->color_range);
    if (!rgb24) [[unlikely]] {
        return nullptr;
    }

    // 3. Composite the OSD before any requested resize: its geometry is screen-space.
    if (auto *provider = cVaapiOsdProvider::GetInstance()) {
        provider->CompositeOntoRgb24(rgb24->data[0], rgb24->width, rgb24->height, rgb24->linesize[0],
                                     display->GetActiveOsdFbId());
    }

    // 4. Encode. SizeX/SizeY <= 0 = native, meaning what the viewer sees: an anamorphic SD scanout is
    // 720x576 but shown 16:9, so widen to square pixels or the grab arrives squashed (the live plugin
    // shows these in a browser). An explicit SizeX/SizeY wins.
    const AspectRatio grabPar = display->GetOutputPixelAspect();
    const int squareWidth =
        (grabPar.den > 0 && grabPar.num != grabPar.den)
            ? static_cast<int>((static_cast<int64_t>(rgb24->width) * grabPar.num) / grabPar.den) & ~1
            : rgb24->width;
    const int outW = (SizeX > 0) ? SizeX : std::max(squareWidth, 2);
    const int outH = (SizeY > 0) ? SizeY : rgb24->height;
    const bool needScale = (outW != rgb24->width) || (outH != rgb24->height);

    // The first graph's rgb24 is tagged csp=gbr range=pc; the second buffersrc must declare the same, or
    // libavfilter logs "Changing video frame properties on the fly" and falls back through swscale.
    constexpr AVColorSpace kRgbSrcColorspace = AVCOL_SPC_RGB;
    constexpr AVColorRange kRgbSrcColorRange = AVCOL_RANGE_JPEG;

    if (Jpeg) {
        // The scale rides this pass (no intermediate frame) and must produce what the encoder declares (JFIF:
        // BT.601, full range): a bare format=yuv420p negotiates tv range and shows black as gray.
        const std::string chain = needScale ? std::format("scale={}:{}:out_color_matrix=bt601:out_range=pc", outW, outH)
                                            : std::string{"scale=out_color_matrix=bt601:out_range=pc"};
        const auto yuv = RunOneShotFilter(rgb24.get(), chain, AV_PIX_FMT_YUV420P, kRgbSrcColorspace, kRgbSrcColorRange);
        if (!yuv) [[unlikely]] {
            return nullptr;
        }
        return EncodeMjpeg(yuv.get(), Quality, Size);
    }

    if (needScale) {
        auto scaled = RunOneShotFilter(rgb24.get(), std::format("scale={}:{}", outW, outH), AV_PIX_FMT_RGB24,
                                       kRgbSrcColorspace, kRgbSrcColorRange);
        if (!scaled) [[unlikely]] {
            return nullptr;
        }
        rgb24 = std::move(scaled);
    }
    return EncodePnm(rgb24.get(), Size);
}

[[nodiscard]] auto cVaapiDevice::HasDecoder() const -> bool {
    // IsHardwareReady() first: its acquire makes the `decoder` read safe against an attach published on
    // another thread (VDR and GetVideoSize() poll this from the main thread).
    return IsHardwareReady() && decoder && decoder->IsInitialized();
}

[[nodiscard]] auto cVaapiDevice::HasIBPTrickSpeed() -> bool {
    // True promises cDvbPlayer we pace its contiguous feed, which only the decoder's per-frame pacing can.
    // Audio-only replay has no frame to pace on: false puts cDvbPlayer on its seeking path (~0.4 s of content
    // per frame), which PlayTrickAudio() paces and which is the better radio FF anyway. VDR replays radio
    // under pmAudioVideo too, so this is inferred from the stream: IsPlayingVideo() is VDR's own latch, set
    // on the first video TS packet (before videoCodecId) and the predicate of cDvbPlayer's VideoOnly gate,
    // so player and device agree. A trick started before a video replay's first packet converges once it lands.
    return IsPlayingVideo();
}

auto cVaapiDevice::Mute() -> void {
    cDevice::Mute();

    // DropOutput, not Clear(): the picture holds until the ring refills and re-anchors the clock; Clear()
    // would arm freerun and underrun the display. Persistent mute is SetVolumeDevice(0). Gated on
    // IsHardwareReady(): skins can mute during an in-flight ATTA. Not while paused: the output is silent and
    // the paused ring is what Play() resumes (a trick entered from the pause drops it in TrickSpeed()).
    if (IsHardwareReady() && audioProcessor && !paused.load(std::memory_order_relaxed)) [[likely]] {
        audioProcessor->DropOutput();
    }
}

auto cVaapiDevice::Play() -> void {
    cDevice::Play();

    // VDR fires Play() for a real resume AND as the middle leg of REW->PLAY->REW, so only request the exit:
    // a TrickSpeed() within one frame period cancels it, else the decoder leaves trick mode on the next frame.
    if (trickSpeed.exchange(0, std::memory_order_release) != 0) {
        if (decoder) [[likely]] {
            decoder->RequestTrickExit();
        }
    }

    paused.store(false, std::memory_order_relaxed);
    // Ring and clock first, so the held frames are paced against a clock moving on from the pause position.
    if (IsHardwareReady() && audioProcessor) [[likely]] {
        audioProcessor->ResumeOutput();
    }
    if (decoder) [[likely]] {
        decoder->SetDevicePaused(false);
    }
    if (display) [[likely]] {
        display->SetDevicePaused(false);
    }
}

[[nodiscard]] auto cVaapiDevice::PlayTs(const uchar *Data, int Length, bool VideoOnly) -> int {
    // Live switch: zapcache's Splice() first plays what it buffered since the last I-frame, so the picture need not
    // wait for the next one. Base PlayTs() avoids re-entry; the DAC start fill syncs audio. nullptr = VDR's flush.
    if (zapCacheArmed != nullptr && Data != nullptr && Transferring() && zapCacheArmed()) [[unlikely]] {
        (void)zapCacheSplice(
            Data, AUDIO_ALSA_START_MS,
            [](void *self, const uchar *packet, int size) -> int {
                return static_cast<cVaapiDevice *>(self)->cDevice::PlayTs(packet, size);
            },
            this);
    }
    return cDevice::PlayTs(Data, Length, VideoOnly);
}

[[nodiscard]] auto cVaapiDevice::Poll(cPoller & /*Poller*/, int TimeoutMs) -> bool {
    if (!decoder) [[unlikely]] {
        return true;
    }

    // cTransfer pushes via PlayVideo/PlayAudio directly and never calls Poll().
    if (liveMode.load(std::memory_order_relaxed)) {
        return true;
    }

    const int currentSpeed = trickSpeed.load(std::memory_order_relaxed);

    if (HasFeedSpace(currentSpeed)) {
        return true;
    }

    // Spin here: a false return makes VDR retry from its outer loop, ~100 ms per cycle, which slows start/seek.
    if (TimeoutMs > 0) {
        const cTimeMs timeout(TimeoutMs);
        while (!HasFeedSpace(currentSpeed) && !timeout.TimedOut()) {
            cCondWait::SleepMs(5);
        }
        return HasFeedSpace(currentSpeed);
    }

    return false;
}

auto cVaapiDevice::ScaleVideo(const cRect &rect) -> void {
    // Gated: skindesigner can drive ScaleVideo() (main thread) during an in-flight ATTA.
    if (!IsHardwareReady() || !display) [[unlikely]] {
        return;
    }
    // On a size change the decoder rebuilds the VPP chain to emit fbs pre-sized for the new rect.
    const bool needsFilterRebuild = display->SetVideoRect(rect);
    if (needsFilterRebuild) {
        dsyslog("vaapivideo/device: ScaleVideo rect=(%d,%d %dx%d) (rebuild)", rect.X(), rect.Y(), rect.Width(),
                rect.Height());
    }
    if (needsFilterRebuild && decoder) {
        decoder->RequestFilterRebuild();
    }
}

auto cVaapiDevice::SetVideoDisplayFormat(eVideoDisplayFormat VideoDisplayFormat) -> void {
    // cDevice picks the DVD subpicture variant (and with it the dvd plugin's menu button group) for the TV
    // shape in Setup.VideoFormat, 4:3 by default: pan&scan or letterbox. This device shows every picture in
    // its own shape, so on a wide display the wide variant fits whatever that setting says; pan&scan would put
    // a 16:9 menu's highlights beside their buttons.
    int width = 0;
    int height = 0;
    double pixelAspect = 1.0;
    GetOsdSize(width, height, pixelAspect);
    if (height > 0 && static_cast<double>(width) * pixelAspect >= 1.5 * height) {
        if (cSpuDecoder *spu = GetSpuDecoder()) {
            spu->setScaleMode(cSpuDecoder::eSpuNormal);
        }
        return;
    }
    cDevice::SetVideoDisplayFormat(VideoDisplayFormat);
}

auto cVaapiDevice::StillPicture(const uchar *Data, int Length) -> void {
    if (!Data || Length <= 0) [[unlikely]] {
        return;
    }

    // cDevice::StillPicture() re-enters with PES for TS data; only the outermost call manages state.
    const bool isOuterCall = !inStillPicture;

    bool wasPaused = false;
    if (isOuterCall) {
        inStillPicture = true;
        // Mirror the decoder reset in the device's trick state: cDvbPlayer::Goto(..., Still) calls Play() only
        // when paused, so a mark-jump out of FF/REW would leave PlayVideo/Poll trick-pacing the still frames.
        trickSpeed.store(0, std::memory_order_release);
        if (decoder) [[likely]] {
            decoder->Clear();
            decoder->SetTrickSpeed(0);
            decoder->SetStillPictureMode(true);
        }
        wasPaused = paused.exchange(false, std::memory_order_relaxed);
    }

    if (Data[0] == 0x47) {
        cDevice::StillPicture(Data, Length);
    } else {
        // Raw PES buffer: walk each start-code-prefixed packet (PlayVideo takes one per call).
        int offset = 0;
        while (offset < Length) {
            const int remaining = Length - offset;
            if (remaining < 9 || Data[offset] != 0x00 || Data[offset + 1] != 0x00 || Data[offset + 2] != 0x01)
                [[unlikely]] {
                break;
            }
            const int pesField = (Data[offset + 4] << 8) | Data[offset + 5];
            const int pesLen = (pesField > 0) ? std::min(pesField + 6, remaining) : remaining;
            if (pesLen < 9) [[unlikely]] {
                break;
            }
            (void)PlayVideo(Data + offset, pesLen);
            offset += pesLen;
        }
    }

    if (isOuterCall) {
        if (decoder) [[likely]] {
            decoder->FlushParser();
            decoder->RequestCodecDrain();
        }
        if (wasPaused) {
            paused.store(true, std::memory_order_relaxed);
        }
        inStillPicture = false;
    }
}

auto cVaapiDevice::TrickSpeed(int Speed, bool Forward) -> void {
    dsyslog("vaapivideo/device: TrickSpeed(%d, %s)", Speed, Forward ? "forward" : "backward");

    // VDR calls Freeze() before a slow trick but not before fast FF/REW, so paused implies slow mode.
    const bool isFast = !paused.load(std::memory_order_relaxed);

    // A reference left from an earlier trick would fake the first step's content distance (slow-forward exits
    // without a Clear(); speed/direction changes never see one); NOPTS = free first step. BEFORE the
    // release-store GetSTC() pairs with, so a reader seeing the new speed cannot read the old position.
    trickAudioPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    trickSpeed.store(Speed, std::memory_order_release);

    // Both display-mode entry points bail during trick play, so a candidate armed just before would sit out
    // the whole trick and then apply on the first tick after it, possibly to different content.
    DisarmModeCandidate();

    if (decoder) [[likely]] {
        decoder->SetTrickSpeed(Speed, Forward, isFast);
        // Slow motion from the pause moves the picture again. `paused` stays set (it marks slow mode); the bare
        // Freeze() that pauses slow motion sets the hold again.
        decoder->SetDevicePaused(false);
    }

    // Drop audio here: VDR's Mute() usually follows, but not reliably in time, and ~100-200 ms would play after
    // the trick command. DropOutput keeps the clock; on trick exit the >5 s PTS-jump guard in
    // cAudioProcessor::Action() resets it.
    if (audioProcessor) [[likely]] {
        audioProcessor->DropOutput();
    }
}

// ============================================================================
// === HARDWARE LIFECYCLE ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::Attach() -> bool {
    if (drmPath.empty()) [[unlikely]] {
        esyslog("vaapivideo/device: cannot attach -- Initialize() has not run yet");
        return false;
    }
    dsyslog("vaapivideo/device: attaching -- DRM '%s', audio '%s', connector '%s'", drmPath.c_str(),
            audioDevice.c_str(), connectorName.empty() ? "auto" : connectorName.c_str());

    if (!AttachHardware()) [[unlikely]] {
        return false;
    }

    // Mirrors MakePrimaryDevice()'s OSD branch: a detached primary ran it before the display existed.
    if (IsPrimaryDevice()) {
        if (auto *provider = cVaapiOsdProvider::GetInstance()) {
            provider->AttachDisplay(display.get());
            dsyslog("vaapivideo/device: OSD provider reattached to display");
        } else {
            cVaapiOsdProvider::Register(display.get());
            dsyslog("vaapivideo/device: OSD provider registered");
        }
    }

    return true;
}

namespace {

// --- VT helpers ---
// Startup + ATTA: foreground VDR's VT (stdin) so the kernel delivers keypresses to VDR's KBD and logind
// revokes the DRM master of the previously active VT's session; the card open that follows can take master
// only while none exists. DETA: yield to tty1 so the user lands on getty. Needs the systemd drop-in
// (TTYPath=/dev/ttyN + AmbientCapabilities=CAP_SYS_TTY_CONFIG); failures log once at INFO and leave
// Ctrl+Alt+F<n> to the user. See README. The VT ioctls work on any VT fd, so STDIN_FILENO (set up by
// TTYPath=) is used and /dev/tty0 needs no udev rule.

constexpr int DEVICE_DRM_MASTER_POLL_MS = 50; ///< Reopen cadence while another master is still there.
/// OpenDrmAsMaster() retry window: logind revokes the other session's master asynchronously after the VT switch.
constexpr int DEVICE_DRM_MASTER_TIMEOUT_MS = 1500;
/// Cap on the wait for VT activation. A VT_PROCESS-mode owner that never releases would otherwise block
/// startup until the watchdog fires.
constexpr int DEVICE_VT_SWITCH_TIMEOUT_MS = 1500;

std::atomic<bool> capWarned{false};  ///< VT_ACTIVATE denial logged at INFO once; repeats go to debug
std::atomic<bool> noVtHinted{false}; ///< "stdin is not a VT" logged once

/// VDR's own VT (the tty on stdin), or 0 when stdin is not a VT.
[[nodiscard]] auto GetOwnVt() -> int {
    // /dev/ttyN is major 4, minor N (1..63); minor 0 is the current-VT alias.
    struct stat st{};
    if (fstat(STDIN_FILENO, &st) != 0 || !S_ISCHR(st.st_mode) || major(st.st_rdev) != 4) {
        return 0;
    }
    const auto vt = static_cast<int>(minor(st.st_rdev));
    return (vt >= 1 && vt <= 63) ? vt : 0;
}

/// The foreground VT, or -1 when it cannot be queried.
[[nodiscard]] auto GetActiveVt() -> int {
    vt_stat state{};
    return ioctl(STDIN_FILENO, VT_GETSTATE, &state) == 0 ? static_cast<int>(state.v_active) : -1;
}

/// Bring @p vt to the foreground and wait, bounded, until it is; false when denied or timed out.
[[nodiscard]] auto SwitchToVt(int vt) -> bool {
    if (GetActiveVt() == vt) {
        return true; // already foreground: skip an ioctl needing CAP_SYS_TTY_CONFIG we may not have
    }
    if (ioctl(STDIN_FILENO, VT_ACTIVATE, vt) != 0) {
        const int err = errno;
        if (bool expected = false; capWarned.compare_exchange_strong(expected, true)) {
            isyslog("vaapivideo/device: VT_ACTIVATE(%d) denied: %s -- no VT auto-management, switch with Ctrl+Alt+F<n> "
                    "(README 'Console and keyboard integration')",
                    vt, std::strerror(err));
        } else {
            dsyslog("vaapivideo/device: VT_ACTIVATE(%d) denied: %s", vt, std::strerror(err));
        }
        return false;
    }
    // Poll VT_GETSTATE, not VT_WAITACTIVE: that hangs forever if a VT_PROCESS-mode owner never releases.
    const cTimeMs timeout(DEVICE_VT_SWITCH_TIMEOUT_MS);
    while (!timeout.TimedOut()) {
        if (GetActiveVt() == vt) {
            return true;
        }
        cCondWait::SleepMs(10);
    }

    isyslog("vaapivideo/device: VT%d not active after %dms -- continuing", vt, DEVICE_VT_SWITCH_TIMEOUT_MS);
    return false;
}

/// Startup and ATTA: foreground VDR's VT. Without a VT there is nothing to do, which counts as success.
[[nodiscard]] auto ActivateOwnVt() -> bool {
    const int vt = GetOwnVt();
    if (vt == 0) {
        if (bool expected = false; noVtHinted.compare_exchange_strong(expected, true)) {
            isyslog("vaapivideo/device: stdin is not a VT -- no KBD remote and no VT auto-management (README 'Console "
                    "and keyboard integration')");
        }
        return true;
    }
    if (!SwitchToVt(vt)) {
        return false;
    }
    isyslog("vaapivideo/device: console VT%d activated for keyboard input", vt);
    return true;
}

/// DETA: hand the screen to tty1 (VDR_CONSOLE_TTY overrides), unless the user already switched away.
[[nodiscard]] auto LeaveOwnVt() -> bool {
    const int ownVt = GetOwnVt();
    if (ownVt == 0) {
        return true;
    }
    if (GetActiveVt() != ownVt) {
        return true; // user already switched away (DETA over SVDRP): don't yank them off that console
    }
    int targetVt = (ownVt == 1) ? 2 : 1;
    if (const char *env = std::getenv("VDR_CONSOLE_TTY"); env != nullptr) {
        char *endp = nullptr;
        const long n = std::strtol(env, &endp, 10);
        if (endp != env && *endp == '\0' && n >= 1 && n <= 63 && n != ownVt) {
            targetVt = static_cast<int>(n);
        }
    }
    if (!SwitchToVt(targetVt)) {
        return false;
    }
    isyslog("vaapivideo/device: yielded VT%d -> VT%d for text console (DETA)", ownVt, targetVt);
    return true;
}

/// open() the card node until the kernel grants implicit DRM master. Master is decided at open time
/// (granted iff none exists) and a missed fd cannot be promoted without CAP_SYS_ADMIN
/// (drm_master_check_perm), so a miss is closed and retried while logind revokes the other session's after
/// the VT switch. Names the cause on timeout: left to the first modeset, EACCES reads as a bogus "rejected mode".
[[nodiscard]] auto OpenDrmAsMaster(const std::string &path) -> int {
    const cTimeMs deadline(DEVICE_DRM_MASTER_TIMEOUT_MS);
    while (true) {
        const int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) [[unlikely]] {
            esyslog("vaapivideo/device: failed to open '%s': %s", path.c_str(), std::strerror(errno));
            return -1;
        }
        if (drmIsMaster(fd)) [[likely]] {
            return fd;
        }
        close(fd);
        if (deadline.TimedOut()) {
            break;
        }
        cCondWait::SleepMs(DEVICE_DRM_MASTER_POLL_MS);
    }
    esyslog("vaapivideo/device: '%s' opened, but another DRM client holds the display (an X server or compositor on "
            "the active VT)",
            path.c_str());
    esyslog("vaapivideo/device: find it with 'sudo fuser -v /dev/dri/card*', then stop it or ATTA from another VT "
            "(README 'Console and keyboard integration')");
    if (GetOwnVt() == 0) {
        esyslog("vaapivideo/device: VDR's stdin is not a VT, so it cannot switch consoles -- set TTYPath= in the "
                "systemd drop-in");
    }
    return -1;
}

} // namespace

auto cVaapiDevice::Detach() -> bool {
    // Not attached: no teardown and no spurious VT yield.
    if (initState.load(std::memory_order_acquire) == 0) [[unlikely]] {
        dsyslog("vaapivideo/device: detach requested while not attached -- nothing to do");
        return true;
    }

    dsyslog("vaapivideo/device: detaching");

    // Player first: ~cPlayer fires SetPlayMode(pmNone) -> Clear(), which needs decoder/display/audio alive.
    cControl::Shutdown();
    DetachHardware();
    const bool vtYielded = LeaveOwnVt();
    isyslog("vaapivideo/device: detached");
    return vtYielded;
}

[[nodiscard]] auto cVaapiDevice::Initialize(std::string_view drmDevicePath, std::string_view audioDevicePath,
                                            std::string_view connectorNameFilter, bool deferred) -> bool {
    // Once per device lifetime; later attach cycles reuse the latched arguments.
    if (!drmPath.empty()) [[unlikely]] {
        esyslog("vaapivideo/device: Initialize() called twice -- DRM '%s' already latched", drmPath.c_str());
        return false;
    }

    drmPath = drmDevicePath;
    audioDevice = audioDevicePath;
    connectorName = connectorNameFilter;
    connectorUserSupplied = !connectorNameFilter.empty(); // -c pins the connector; auto-latch is transient per attach

    if (deferred) {
        // Stay in state 0 until the first post-startup primary promotion or SVDRP ATTA.
        isyslog(
            "vaapivideo/device: starting detached -- DRM '%s', audio '%s', connector '%s' (hardware opened on attach)",
            drmPath.c_str(), audioDevice.c_str(), connectorName.empty() ? "auto" : connectorName.c_str());
        return true;
    }

    dsyslog("vaapivideo/device: initializing -- DRM '%s', audio '%s', connector '%s'", drmPath.c_str(),
            audioDevice.c_str(), connectorName.empty() ? "auto" : connectorName.c_str());
    return AttachHardware();
}

auto cVaapiDevice::MarkStartupComplete() noexcept -> void { startupComplete.store(true, std::memory_order_release); }

// ============================================================================
// === PLUGIN SERVICES ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::GetFirstPicture() const noexcept -> uint64_t {
    // Without a picture to come a consumer must not wait for one. No decoder check: none is open mid-zap.
    return IsHardwareReady() && IsPrimaryDevice(/*CheckDecoder=*/false) ? cVaapiDisplay::GetFirstPicture() : 0;
}

namespace {

/// zapcache's "ZapCache-v1.0" service. Its Service() writes all five members, so all are declared; two are used.
struct ZapCacheService {
    bool (*spliceArmed)(); ///< True while a switch may start with buffered packets; cheap enough per TS packet
    /// Plays the packets buffered since the last I-frame through @p play before @p data, the new channel's first.
    int (*splice)(const uchar *data, int startThresholdMs, int (*play)(void *, const uchar *, int), void *context);
    void (*reportSwitchEvent)(int event);                     ///< Unused: switch timing for zapcache's statistics
    void (*reportFrameCorrection)(int dropped, int repeated); ///< Unused: A/V-sync corrections for its statistics
    void (*setOutputAvailable)(bool available);               ///< Unused: lets zapcache release its tuners
};

} // namespace

auto cVaapiDevice::LookupZapCache() -> void {
    ZapCacheService service{};
    if (cPluginManager::CallFirstService("ZapCache-v1.0", &service) != nullptr && service.spliceArmed != nullptr &&
        service.splice != nullptr) {
        zapCacheArmed = service.spliceArmed;
        zapCacheSplice = service.splice;
        isyslog("vaapivideo/device: zapcache found -- live channel switches start with its buffered packets");
    }
}

// ============================================================================
// === ZOOM AND VIDEO FILTERS ===
// ============================================================================

namespace {
/// Next cycle stop after `current`, skipping disabled (level 0) presets. Off (stop 0) is always a stop,
/// so the loop always finds one.
auto NextZoomStop(int current) -> int {
    for (int step = 1; step <= CONFIG_ZOOM_PRESET_COUNT + 1; ++step) {
        const int cand = (current + step) % (CONFIG_ZOOM_PRESET_COUNT + 1);
        if (cand == 0 || vaapiConfig.GetZoomLevelOfStop(cand) > 0) {
            return cand;
        }
    }
    return current; // unreachable: Off is always a stop
}
} // namespace

[[nodiscard]] auto cVaapiDevice::CycleZoom() -> int {
    // CAS: two callers (replay ProcessKey on the main thread, ZOOM next on the SVDRP thread) must not both
    // read the same stop and collapse into one step.
    int current = vaapiConfig.zoomActive.load(std::memory_order_relaxed);
    int next = NextZoomStop(current);
    while (!vaapiConfig.zoomActive.compare_exchange_weak(current, next, std::memory_order_relaxed)) {
        next = NextZoomStop(current); // compare_exchange_weak refreshed `current`
    }
    if (next != current) {
        dsyslog("vaapivideo/device: zoom stop %d -> %d (rebuild)", current, next);
        if (IsHardwareReady() && decoder) { // acquire-gate the decoder read against an in-flight ATTA
            decoder->RequestFilterRebuild();
        }
    }
    return next;
}

auto cVaapiDevice::RefreshVideoFilters() -> void {
    // A policy change applies to the running stream now, not at the next channel/codec change: the rebuild
    // re-reads vaapiConfig.
    if (IsHardwareReady() && decoder) { // acquire-gate the decoder read against an in-flight ATTA
        dsyslog("vaapivideo/device: filter policy refresh (rebuild)");
        // Link depth before the rebuild, so the first P010 frame lands on the deeper link; unchanged is a no-op.
        display->SetDeepColorLink(vaapi.caps.vppP010 &&
                                  vaapiConfig.deepColor.load(std::memory_order_relaxed) == DeepColorMode::Auto);
        decoder->RequestFilterRebuild();
    }
}

auto cVaapiDevice::RefreshZoom() -> void {
    // Leaves zoomActive alone, so a stale snapshot cannot revert a concurrent CycleZoom()/SetZoom().
    const int stop = vaapiConfig.zoomActive.load(std::memory_order_relaxed);
    if (vaapiConfig.GetZoomLevelOfStop(stop) <= 0) {
        return;
    }
    dsyslog("vaapivideo/device: zoom stop %d refresh (rebuild)", stop);
    if (IsHardwareReady() && decoder) { // acquire-gate the decoder read against an in-flight ATTA
        decoder->RequestFilterRebuild();
    }
}

auto cVaapiDevice::ResetZoom() -> void {
    // No RequestFilterRebuild(): the incoming stream builds its own graph, and some callers run while the
    // decoder is mid-teardown.
    const int previous = vaapiConfig.zoomActive.exchange(0, std::memory_order_relaxed);
    if (previous != 0) {
        dsyslog("vaapivideo/device: zoom reset to off (was stop %d)", previous);
    }
}

[[nodiscard]] auto cVaapiDevice::SetZoom(int stop) -> int {
    // The crop lives in the VPP chain, which reads zoomActive on rebuild. A disabled (level 0) preset counts
    // as Off, so label and crop never claim a no-op zoom.
    int clamped = std::clamp(stop, 0, CONFIG_ZOOM_PRESET_COUNT);
    if (clamped > 0 && vaapiConfig.GetZoomLevelOfStop(clamped) <= 0) {
        clamped = 0;
    }
    const int previous = vaapiConfig.zoomActive.exchange(clamped, std::memory_order_relaxed);
    if (previous != clamped) {
        dsyslog("vaapivideo/device: zoom stop %d -> %d (rebuild)", previous, clamped);
        // zoomActive persists regardless; the gate keeps a zoom key during an ATTA off a half-published decoder.
        if (IsHardwareReady() && decoder) {
            decoder->RequestFilterRebuild();
        }
    }
    return clamped;
}

[[nodiscard]] auto cVaapiDevice::ZoomStatusLabel(bool localized) -> std::string {
    // Static: the quick menu shows it without a device. SVDRP stays English: scripts may parse it.
    const char *zoom = localized ? tr("Zoom") : "Zoom";
    const int stop = vaapiConfig.zoomActive.load(std::memory_order_relaxed);
    const int level = vaapiConfig.GetZoomLevelOfStop(stop);
    if (level <= 0) {
        return std::format("{}: {}", zoom, localized ? TrLabel("off") : "off");
    }
    return std::format("{} {}: +{:.1f}%", zoom, stop, static_cast<double>(level) / 10.0);
}

// ============================================================================
// === AUDIO PASSTHROUGH ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::PassthroughStatusLabel() -> std::string {
    return std::format("{}: {}", tr("Audio passthrough"),
                       TrLabel(PassthroughModeName(vaapiConfig.passthroughMode.load(std::memory_order_relaxed))));
}

auto cVaapiDevice::RefreshPassthrough(PassthroughMode previous) -> void {
    // The setup page reports here too, so switching Off there also sets what the toggle restores.
    if (previous != PassthroughMode::Off) {
        passthroughResumeMode.store(previous, std::memory_order_relaxed);
    }
    if (IsHardwareReady() && audioProcessor) { // acquire-gate the audioProcessor read against an in-flight ATTA
        audioProcessor->RequestPassthroughRecheck();
    }
}

[[nodiscard]] auto cVaapiDevice::TogglePassthrough() -> PassthroughMode {
    // Off <-> the mode it was switched off from, so a forced On survives a round trip. CAS like CycleZoom():
    // two callers must not both flip from the same state.
    const auto flipped = [this](PassthroughMode mode) -> PassthroughMode {
        return mode == PassthroughMode::Off ? passthroughResumeMode.load(std::memory_order_relaxed)
                                            : PassthroughMode::Off;
    };
    PassthroughMode current = vaapiConfig.passthroughMode.load(std::memory_order_relaxed);
    PassthroughMode next = flipped(current);
    while (!vaapiConfig.passthroughMode.compare_exchange_weak(current, next, std::memory_order_relaxed)) {
        next = flipped(current); // compare_exchange_weak refreshed `current`
    }
    isyslog("vaapivideo/device: audio passthrough %s -> %s (toggle)", PassthroughModeName(current),
            PassthroughModeName(next));
    RefreshPassthrough(current);
    return next;
}

// ============================================================================
// === DISPLAY MODE SWITCHING ===
// ============================================================================

auto cVaapiDevice::ArmIdleModeRestore() -> void {
    // Anything that starts decoding disarms it (EvaluateDisplayMode(), ahead of every other gate).
    if (!IsHardwareReady() || !display) {
        return;
    }
    // Unconditional: a spurious arm costs one no-op poll (RestoreDefaultModeLocked() returns early when the
    // latest request already is the default).
    modeIdleRestoreDueMs.store(cTimeMs::Now() + DEVICE_DISPLAY_MODE_IDLE_RESTORE_MS, std::memory_order_release);
}

namespace {

/// " [anamorphic 64:45]" for a non-square-pixel candidate, empty otherwise. It explains why a 1.25:1
/// 720x576 raster passed an aspect gate anchored on a 16:9 panel. Used by the attach dump and SVDRP MODE.
[[nodiscard]] auto AnamorphicLabel(std::span<const drmModeModeInfo> modes, const DisplayModeCandidate &candidate)
    -> std::string {
    if (candidate.index >= modes.size()) [[unlikely]] {
        return {};
    }
    const AspectRatio par = ModePixelAspectRatio(*std::next(modes.begin(), candidate.index));
    if (par.num == par.den) {
        return {};
    }
    return std::format(" [anamorphic {}:{}]", par.num, par.den);
}

/// True when the operator has enabled mode switching for @p source.
[[nodiscard]] auto IsModeSwitchEnabledFor(PlaybackSource source) noexcept -> bool {
    switch (source) {
        case PlaybackSource::LiveTv:
            return vaapiConfig.modeSwitchLiveTv.load(std::memory_order_relaxed);
        case PlaybackSource::Replay:
            return vaapiConfig.modeSwitchReplay.load(std::memory_order_relaxed);
        case PlaybackSource::Mediaplayer:
            return vaapiConfig.modeSwitchMediaplayer.load(std::memory_order_relaxed);
    }
    return false;
}

/// Snapshot the live policy, once per evaluation, so a setup edit mid-decision cannot mix old and new settings.
[[nodiscard]] auto SnapshotModePolicy(const drmModeModeInfo &defaultMode) noexcept -> DisplayModePolicy {
    return {.defaultHeight = defaultMode.vdisplay,
            .defaultRefreshMilliHz = ModeRefreshMilliHz(defaultMode),
            .defaultWidth = defaultMode.hdisplay,
            .matchRefresh = vaapiConfig.matchRefreshRate.load(std::memory_order_relaxed),
            .matchResolution = vaapiConfig.matchResolution.load(std::memory_order_relaxed),
            .maxRefreshMilliHz = MaxRefreshModeMilliHz(vaapiConfig.maxRefreshRate.load(std::memory_order_relaxed)),
            .minHeight = MinResolutionModeHeight(vaapiConfig.minResolution.load(std::memory_order_relaxed))};
}

} // namespace

[[nodiscard]] auto cVaapiDevice::BuildDisplayModeReport() const -> std::string {
    if (!IsHardwareReady() || !display) {
        return "display not attached\n";
    }
    const auto programmedMode = display->GetActiveMode();
    // Under displayModeMutex: on the SVDRP thread an attach or detach could reallocate the inventory mid-loop.
    const cMutexLock lock(&displayModeMutex);

    std::string out = std::format(
        "Active:  {}x{}@{:.3f}Hz\nDefault: {}x{}@{:.3f}Hz\n", programmedMode.hdisplay, programmedMode.vdisplay,
        static_cast<double>(ModeRefreshMilliHz(programmedMode)) / 1000.0, defaultMode.hdisplay, defaultMode.vdisplay,
        static_cast<double>(ModeRefreshMilliHz(defaultMode)) / 1000.0);

    if (lastRequest.IsValid()) {
        const auto match = SelectDisplayMode({modeCandidates.data(), modeCandidates.size()}, lastRequest,
                                             SnapshotModePolicy(defaultMode));
        out += std::format("Stream:  {}x{}@{:.3f}Hz ({}, switching {})\nDecision: {}\n", lastRequest.width,
                           lastRequest.height, static_cast<double>(lastRequest.rateMilliHz) / 1000.0,
                           PlaybackSourceName(lastRequestSource),
                           IsModeSwitchEnabledFor(lastRequestSource) ? "enabled" : "disabled", match.reason);
    } else if (lastRequest.width > 0) {
        // Not "none": a stream IS playing; the matcher is inert because a guessed rate could drive the CRTC
        // somewhere bogus.
        out += std::format("Stream:  {}x{}, no declared frame rate -- not matchable\n", lastRequest.width,
                           lastRequest.height);
    } else {
        out += "Stream:  none\n";
    }

    out += std::format("Modes ({} usable of {}):\n", modeCandidates.size(), connectorModes.size());
    for (const auto &candidate : modeCandidates) {
        out += std::format("  {}x{}@{:.3f}Hz{}{}\n", candidate.width, candidate.height,
                           static_cast<double>(candidate.refreshMilliHz) / 1000.0,
                           candidate.preferred ? " (preferred)" : "",
                           AnamorphicLabel({connectorModes.data(), connectorModes.size()}, candidate));
    }
    return out;
}

auto cVaapiDevice::DisarmModeCandidate() -> void {
    // Lock-free fast path: a candidate is armed for 1.5 s (a throttled one up to 3 s), so most calls have nothing
    // to drop.
    if (modeCandidateDueMs.load(std::memory_order_acquire) == 0) {
        return;
    }
    const cMutexLock lock(&displayModeMutex);
    DisarmModeCandidateLocked();
}

auto cVaapiDevice::EvaluateDisplayMode(const StreamModeRequest &request, PlaybackSource source, bool immediate)
    -> void {
    if (!IsHardwareReady() || !display) {
        return;
    }
    // Ahead of every other gate: a publish means something decodes, which is what the idle watchdog waits to
    // rule out (an unmatchable or scrubbed stream decodes too). A zap emits pmNone, arming it, then decodes:
    // this keeps the zap from bouncing the mode.
    modeIdleRestoreDueMs.store(0, std::memory_order_release);
    // Trick play is off-cadence and transient: a modeset would cost a second of black for a rate that
    // reverts when it ends.
    if (trickSpeed.load(std::memory_order_relaxed) != 0) {
        return;
    }

    const cMutexLock lock(&displayModeMutex);
    // All timings interlaced or off-aspect: the matcher can never succeed, nothing to remember or arm.
    if (modeCandidates.empty()) {
        return;
    }
    // Remembered even with the switches off, so enabling one acts on the running stream
    // (ReevaluateDisplayMode()).
    lastRequest = request;
    lastRequestSource = source;

    const uint64_t nowMs = cTimeMs::Now();
    const auto policy = SnapshotModePolicy(defaultMode);
    // No usable format (an unmatchable rate is published as 0, not guessed), source switch off, or neither
    // policy on: this stream cannot drive the mode, so return to the default instead of keeping what a
    // PREVIOUS stream installed. On the first filter build, like any other switch; a no-op by default.
    if (!request.IsValid() || !IsModeSwitchEnabledFor(source) || (!policy.matchRefresh && !policy.matchResolution)) {
        RestoreDefaultModeLocked(nowMs);
        return;
    }

    // No stability gate; the policy re-arms or disarms the candidate on every path.
    if (immediate) {
        ApplyDisplayModePolicyLocked(request, source, nowMs);
        return;
    }

    // Stability gate (see DEVICE_DISPLAY_MODE_STABLE_MS). Armed here, matured by PollPendingDisplayMode():
    // the publish fires once per filter-graph build, so no second identical notification arrives.
    if (modeCandidateSinceMs == 0 || !(modeCandidate == request)) {
        // +1: the theoretical nowMs == 0 tick must not read as disarmed.
        ArmModeCandidateLocked(request, nowMs, nowMs + DEVICE_DISPLAY_MODE_STABLE_MS + 1);
        return;
    }
    if (nowMs - modeCandidateSinceMs < DEVICE_DISPLAY_MODE_STABLE_MS) {
        return;
    }
    ApplyDisplayModePolicyLocked(request, source, nowMs);
}

[[nodiscard]] auto cVaapiDevice::GetActiveRefreshMilliHz() const noexcept -> uint32_t {
    if (IsHardwareReady() && display && display->IsInitialized()) [[likely]] {
        return display->GetOutputRefreshMilliHz();
    }
    return vaapiConfig.display.GetRefreshRate() * 1000U;
}

[[nodiscard]] auto cVaapiDevice::GetCurrentPlaybackSource() const noexcept -> PlaybackSource {
    // mediaplayerAudioActive spans an open mediaplayer entry; liveMode is latched from Transferring() on the
    // first PES. Anything else is cDvbPlayer replay.
    if (mediaplayerAudioActive.load(std::memory_order_acquire)) {
        return PlaybackSource::Mediaplayer;
    }
    return liveMode.load(std::memory_order_relaxed) ? PlaybackSource::LiveTv : PlaybackSource::Replay;
}

auto cVaapiDevice::NotifyStreamFormat(const StreamModeRequest &request) -> void {
    EvaluateDisplayMode(request, GetCurrentPlaybackSource(), /*immediate=*/false);
}

auto cVaapiDevice::PollPendingDisplayMode() -> void {
    // Runs every decode-loop iteration (including the ~100 ms idle ticks): with nothing armed, the steady
    // state, it must cost two loads, not a mutex.
    const uint64_t candidateDueMs = modeCandidateDueMs.load(std::memory_order_acquire);
    const uint64_t idleDueMs = modeIdleRestoreDueMs.load(std::memory_order_acquire);
    if (candidateDueMs == 0 && idleDueMs == 0) {
        return;
    }
    const uint64_t probeMs = cTimeMs::Now();
    const bool candidateDue = candidateDueMs != 0 && probeMs >= candidateDueMs;
    const bool idleDue = idleDueMs != 0 && probeMs >= idleDueMs;
    if (!candidateDue && !idleDue) {
        return;
    }
    if (!IsHardwareReady() || !display) {
        return;
    }
    if (trickSpeed.load(std::memory_order_relaxed) != 0) {
        return;
    }

    const cMutexLock lock(&displayModeMutex);
    if (modeCandidates.empty()) {
        return;
    }
    const uint64_t nowMs = cTimeMs::Now();

    // Re-check under the lock: another thread may have disarmed or re-armed since the probe. The due time,
    // not the age: a throttled switch is due at the cooldown boundary.
    const uint64_t candidateDueNowMs = modeCandidateDueMs.load(std::memory_order_acquire);
    if (candidateDueNowMs != 0 && nowMs >= candidateDueNowMs && modeCandidate.IsValid()) {
        // The operator may have changed a setting while the candidate aged.
        const auto policy = SnapshotModePolicy(defaultMode);
        if (!IsModeSwitchEnabledFor(lastRequestSource) || (!policy.matchRefresh && !policy.matchResolution)) {
            RestoreDefaultModeLocked(nowMs);
            return;
        }
        ApplyDisplayModePolicyLocked(modeCandidate, lastRequestSource, nowMs);
        return;
    }

    // Idle watchdog: playback stopped and nothing decodes since, so hand the mode back before the VDR menu
    // sits at a film rate for the session. The DEADLINE is re-read under the lock: a re-arm between probe and
    // lock (stop, then an immediate zap) judged by the pre-lock snapshot would restore ~5 s early.
    const uint64_t idleDueNowMs = modeIdleRestoreDueMs.load(std::memory_order_acquire);
    if (idleDueNowMs != 0 && nowMs >= idleDueNowMs && modeCandidateSinceMs == 0) {
        // The stream is gone: a later setup confirm (ReevaluateDisplayMode() replays lastRequest) must not
        // resurrect its format.
        lastRequest = {};
        RestoreDefaultModeLocked(nowMs);
    }
}

auto cVaapiDevice::ReevaluateDisplayMode() -> void {
    StreamModeRequest request;
    PlaybackSource source{};
    {
        const cMutexLock lock(&displayModeMutex);
        request = lastRequest;
        source = lastRequestSource;
        DisarmModeCandidateLocked();
        lastModeChangeMs = 0; // an explicit operator action must not be swallowed by the rate limit
    }
    if (request.IsValid()) {
        EvaluateDisplayMode(request, source, /*immediate=*/true);
    } else {
        ResetDisplayModeToDefault();
    }
}

auto cVaapiDevice::ResetDisplayModeToDefault() -> void {
    mediaStereo3d.store(0, std::memory_order_relaxed); // playback over: the default mode is 2D
    if (!IsHardwareReady() || !display) {
        return;
    }
    const cMutexLock lock(&displayModeMutex);
    if (defaultMode.hdisplay == 0) {
        return;
    }
    DisarmModeCandidateLocked();
    modeIdleRestoreDueMs.store(0, std::memory_order_release); // the request below is the restore
    lastRequest = {};
    lastModeChangeMs = 0; // an explicit stop must not be swallowed by the rate limit
    // Ungated: RequestDisplayMode() ignores a repeat of the latest request, so this is free and overrides a
    // still-queued one. Unlogged: it runs for every mediaplayer entry, and a real change logs "mode changed to".
    display->RequestDisplayMode(defaultMode);
}

// ============================================================================
// === MEDIAPLAYER FEED SURFACE ===
// ============================================================================

auto cVaapiDevice::ClearForMediaplayer() -> void {
    // The next frame rebuilds the filter chain with the new entry's parameters; codec contexts stay open.
    // Leaving mediaplayer mode re-enables HandleAudioTrackChange(). A held still stays on screen until the next
    // entry's first picture replaces it, but is no longer repainted.
    ClearStill();
    mediaplayerAudioActive.store(false, std::memory_order_release);
    if (display) [[likely]] {
        display->BeginStreamSwitch();
    }
    if (decoder) [[likely]] {
        decoder->Clear();
    }
    if (display) [[likely]] {
        display->EndStreamSwitch();
    }
    if (audioProcessor) [[likely]] {
        audioProcessor->Clear();
    }
}

auto cVaapiDevice::FlushForSeek() -> void {
    // As ClearForMediaplayer() but keeps the filter graph (unless it holds an fps filter): parameters do not
    // change across a seek inside one file, so the ~100 ms rebuild would be pure overhead.
    if (display) [[likely]] {
        display->BeginStreamSwitch();
    }
    if (decoder) [[likely]] {
        decoder->FlushForSeek();
    }
    if (display) [[likely]] {
        display->EndStreamSwitch();
    }
    if (audioProcessor) [[likely]] {
        audioProcessor->Clear();
    }
}

[[nodiscard]] auto cVaapiDevice::GetAudioClock() const noexcept -> int64_t {
    if (!audioProcessor) {
        return AV_NOPTS_VALUE;
    }
    // Unwrapped: its consumers compare modulo 2^32 (SPU) or run on the mediaplayer's never-wrapping timeline.
    return audioProcessor->GetClock();
}

[[nodiscard]] auto cVaapiDevice::GetPendingPlayoutDepth() const noexcept -> size_t {
    if (!decoder) {
        return 0;
    }
    // The pending-drain flag bridges RequestEosDrain() until the reorder tail lands in the reserve, so the
    // wait cannot read a premature zero. Read first: the drain clears it only after the tail is counted.
    size_t depth = decoder->IsCodecDrainPending() ? 1U : 0U;
    depth += decoder->GetQueueSize() + decoder->GetDecodedReserveSize();
    if (display) {
        // Frames leave the reserve before they are on screen; without these the EOS tail would be cut
        // (audio often ends before the final flip).
        depth += display->GetPendingDepth();
        if (display->HasFrameInFlight()) {
            ++depth;
        }
    }
    if (audioProcessor) {
        depth += audioProcessor->GetPendingWorkSize();
    }
    return depth;
}

[[nodiscard]] auto cVaapiDevice::IsMediaplayerBackpressured() const noexcept -> bool {
    const bool videoFull = decoder && decoder->IsQueueFull();
    // Gates both the audio high-water and the reanchor escape: a video-only stream's audio queue reads empty
    // forever, which would keep the escape open and let the decoder overrun the reserve cap at startup.
    const bool audioOpen = audioCodecId.load(std::memory_order_relaxed) != AV_CODEC_ID_NONE;
    // The PTS lookahead alone is a loose brake: on a TS whose video PTS leads audio at the same cursor, the
    // demuxer keeps audio within the lookahead while video piles up. Pacing on the audio queue depth paces
    // the demuxer to audio consumption. The deeper mediaplayer high-water, because on a single-cursor demux
    // audio depth bounds the video reserve (see AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER).
    const bool audioHighwater =
        audioOpen && audioProcessor && audioProcessor->IsQueueFull(AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER);
    // Reserve depth guards ONLY the pre-anchor window (startup, post-seek), where the clock is NOPTS, the
    // lookahead throttle cannot gate and HW decode would overrun the reserve cap. With a live clock it MUST be
    // off: any throttle on the single-cursor demux stops BOTH streams, so a video-depth gate starves audio ->
    // ALSA underruns -> the clock stalls -> the video drain stalls -> the reserve stays full, for good. The
    // audio-referenced lookahead then suffices, with DECODER_RESERVE_CAPACITY as the backstop.
    //
    // Reanchor escape: with audio open, a full reserve before the clock anchors would block the very audio
    // packets that anchor it (deadlock), so the gate yields while the audio queue is below its high-water;
    // audioHighwater caps the co-pumped burst. Video-only streams never anchor, so for them it stays armed.
    const bool clockAnchored = audioProcessor && audioProcessor->GetClock() != AV_NOPTS_VALUE;
    const bool audioCanReanchor = audioOpen && !audioHighwater;
    const bool jitterFull = !clockAnchored && !audioCanReanchor && decoder &&
                            decoder->GetDecodedReserveSize() >= DEVICE_MEDIAPLAYER_BACKPRESSURE_FRAMES;
    return videoFull || audioHighwater || jitterFull;
}

[[nodiscard]] auto cVaapiDevice::IsMediaplayerTrickReady() const noexcept -> bool {
    if (!IsHardwareReady() || !decoder) [[unlikely]] {
        return false;
    }
    // Not HasFeedSpace(): its IsPlayingVideo() branch keys off VDR's PES state, always false for the
    // mediaplayer, which would skip the depth check and let the slow-motion preroll overflow the 1-deep
    // trick queue (lost reference frames).
    return decoder->IsReadyForNextTrickFrame() && decoder->GetQueueSize() < DECODER_TRICK_QUEUE_CAPACITY;
}

[[nodiscard]] auto cVaapiDevice::OpenForMediaplayer(const VideoStreamInfo &video, const AudioStreamInfo &audio)
    -> bool {
    if (!IsHardwareReady()) [[unlikely]] {
        esyslog("vaapivideo/device: cannot open the media stream -- hardware not attached");
        return false;
    }
    if (!decoder || !audioProcessor) [[unlikely]] {
        esyslog("vaapivideo/device: cannot open the media stream -- subsystems missing");
        return false;
    }

    // Always replay. Drop a prior live channel's no-video monitors so they cannot fire over playback.
    ResetNoVideoMonitors();
    liveMode.store(false, std::memory_order_relaxed);
    decoder->SetLiveMode(false);
    ResetZoom(); // each file/URL starts unzoomed; the codec open below rebuilds the graph
    mediaStereo3d.store(video.stereo3d, std::memory_order_relaxed);

    // No codec detection: the demuxer reported authoritative codec ids.
    firstAuReleasePending.store(false, std::memory_order_relaxed); // pre-framed AUs never go through the parser
    audioCodecCandidate.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
    audioCodecCandidateCount.store(0, std::memory_order_relaxed);
    audioHeldPayload.clear();

    // An audio file has no video: the decoder stays idle, as on a radio channel, and the mediaplayer shows a still.
    if (video.codecId != AV_CODEC_ID_NONE && !decoder->OpenCodecWithInfo(video)) [[unlikely]] {
        esyslog("vaapivideo/device: failed to open video codec %s", avcodec_get_name(video.codecId));
        return false;
    }
    videoCodecId.store(video.codecId, std::memory_order_relaxed);

    // An audio codec FFmpeg cannot open must not block a fine video: degrade to video-only. An audio file has
    // nothing else, so its open fails and the playlist moves on.
    const bool hasVideo = video.codecId != AV_CODEC_ID_NONE;
    bool audioOpened = false;
    if (audio.codecId != AV_CODEC_ID_NONE) {
        if (audioProcessor->OpenCodecWithInfo(audio)) {
            audioCodecId.store(audio.codecId, std::memory_order_relaxed);
            audioOpened = true;
        } else {
            esyslog("vaapivideo/device: failed to open audio codec %s%s", avcodec_get_name(audio.codecId),
                    hasVideo ? " -- playing video-only" : "");
        }
    }
    if (!audioOpened) {
        // No audio: the decoder freeruns and SubmitAudioPacket() swallows the AUs (no demux stall).
        audioCodecId.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
        audioProcessor->Clear();
        if (!hasVideo) {
            return false;
        }
    }
    decoder->NotifyAudioChange();

    // Track switches go through cVaapiPlayer::SetAudioTrack; HandleAudioTrackChange() stands down.
    mediaplayerAudioActive.store(true, std::memory_order_release);

    dsyslog("vaapivideo/device: mediaplayer open -- video=%s%s audio=%s",
            hasVideo ? avcodec_get_name(video.codecId) : "none", Stereo3dLabel(video.stereo3d),
            audioOpened ? avcodec_get_name(audio.codecId) : "none");
    return true;
}

[[nodiscard]] auto cVaapiDevice::ReopenMediaplayerAudio(const AudioStreamInfo &audio) -> bool {
    if (!IsHardwareReady()) [[unlikely]] {
        esyslog("vaapivideo/device: cannot reopen the media audio -- hardware not attached");
        return false;
    }
    if (!audioProcessor || !decoder) [[unlikely]] {
        esyslog("vaapivideo/device: cannot reopen the media audio -- subsystems missing");
        return false;
    }

    if (audio.codecId == AV_CODEC_ID_NONE) {
        // Switching to "no audio": drop the codec/clock state so the decoder freeruns.
        audioCodecId.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
        audioProcessor->Clear();
        decoder->NotifyAudioChange();
        return true;
    }

    // ApplyStreamParams() drains and reconfigures ALSA (PCM<->IEC61937, rate/channels) and reopens the decoder
    // under the audio mutex; the present thread reads audio lock-free, so it cannot stall. The caller
    // re-anchors the clock via FlushForSeek().
    if (!audioProcessor->OpenCodecWithInfo(audio)) [[unlikely]] {
        esyslog("vaapivideo/device: failed to reopen audio codec %s", avcodec_get_name(audio.codecId));
        return false;
    }
    audioCodecId.store(audio.codecId, std::memory_order_relaxed);
    decoder->NotifyAudioChange(); // arm freerun: the new audio clock is NOPTS until it primes
    dsyslog("vaapivideo/device: mediaplayer audio reopen -- %s", avcodec_get_name(audio.codecId));
    return true;
}

auto cVaapiDevice::RequestEosDrain() -> void {
    if (decoder) [[likely]] {
        // The parser withholds the last AU until a start code follows it: queue it before the codec drain,
        // which the decode thread runs only once its queue is empty.
        decoder->ReleasePendingAccessUnit();
        decoder->RequestCodecDrain();
    }
    if (audioProcessor) [[likely]] {
        audioProcessor->RequestDrain();
    }
}

[[nodiscard]] auto cVaapiDevice::SubmitAudioPacket(const AVPacket *packet) -> bool {
    if (!IsHardwareReady() || !audioProcessor) [[unlikely]] {
        return false;
    }
    // Trick modes play no audio (as in PlayAudio()): swallow the AU so a cursor still delivering audio around
    // a trick transition cannot stall retrying it. A backstop; the mediaplayer skips audio during trick.
    if (trickSpeed.load(std::memory_order_acquire) != 0) [[unlikely]] {
        return true;
    }
    // Video-only (no audio codec): swallow, a packet that can never queue must not stall the shared cursor.
    if (audioCodecId.load(std::memory_order_relaxed) == AV_CODEC_ID_NONE) {
        return true;
    }
    if (!audioProcessor->IsInitialized()) [[unlikely]] {
        return false;
    }
    // High-water is pacing, not failure: false keeps the mediaplayer's packetPending, so this packet is
    // retried once a slot frees, and the cursor halts without dropping audio or advancing latestAudioPts90k
    // (cVaapiPlayer::Action() updates it only on a successful submit).
    //
    // The DEEPER mediaplayer high-water: this gate bounds the single-cursor read-ahead, since a held audio
    // packet stops VIDEO reading too. At the PES value (~320 ms) the video reserve would be capped at ~320 ms,
    // which deinterlaced 50 fps content drains to zero on a post-seek catch-up and never rebuilds. The PES
    // path feeds video through its own PlayVideo() calls, so PlayAudio() keeps the shallow gate;
    // AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER (~1 s) lets the reserve fill toward DECODER_RESERVE_CAPACITY likewise.
    if (audioProcessor->IsQueueFull(AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER)) {
        return false;
    }
    if (decoder) [[likely]] {
        decoder->NoteAudioPts(packet->pts); // interleave sample; same as the PES path in PlayAudio()
    }
    return audioProcessor->EnqueuePacket(packet);
}

[[nodiscard]] auto cVaapiDevice::SubmitVideoPacket(const AVPacket *packet) -> bool {
    if (!IsHardwareReady() || !decoder || decoder->IsQueueFull()) [[unlikely]] {
        return false;
    }
    // Trick-exit window: Play() cleared trickSpeed, but the decoder leaves trick mode only after a one-frame
    // cancellation grace. Normal-play packets in that window would hit the depth-1 trick queue and be DROPPED
    // (the post-exit demux is unthrottled, no audio clock yet); backpressure makes the feed retry instead.
    if (trickSpeed.load(std::memory_order_acquire) == 0 && decoder->IsInTrickMode()) [[unlikely]] {
        return false;
    }
    decoder->EnqueuePacket(packet);
    return true;
}

// ============================================================================
// === cDevice OVERRIDES (protected in cDevice) ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::CanReplay() const -> bool {
    return (initState.load(std::memory_order_acquire) == 2) && decoder && decoder->IsInitialized();
}

#if APIVERSNUM >= 30014
[[nodiscard]] auto cVaapiDevice::DrainDevice() -> bool {
    // Never waits: cDvbPlayer polls this every few ms from its loop, holding its thread lock.
    if (!decoder) [[unlikely]] {
        return true;
    }
    uint64_t sinceMs = eosDrainSinceMs.load(std::memory_order_relaxed);
    if (sinceMs == 0) {
        // Once per cycle: a re-request would re-arm the codec drain and hold the depth above 0 forever.
        // cDevice::Drain() has already handed down the PES that PlayTs() held back at EOF.
        sinceMs = std::max<uint64_t>(cTimeMs::Now(), 1);
        eosDrainSinceMs.store(sinceMs, std::memory_order_relaxed);
        RequestEosDrain();
        tsyslog("vaapivideo/device: EOS drain requested -- video queue %zu, reserve %zu, display %zu, audio %zu",
                decoder->GetQueueSize(), decoder->GetDecodedReserveSize(),
                display ? display->GetPendingDepth() : size_t{0},
                audioProcessor ? audioProcessor->GetPendingWorkSize() : size_t{0});
    }
    // Zero once every backlog has played out: the last frame is on screen.
    if (GetPendingPlayoutDepth() != 0) {
        return false;
    }
    if (sinceMs != DEVICE_EOS_DRAIN_REPORTED &&
        eosDrainSinceMs.compare_exchange_strong(sinceMs, DEVICE_EOS_DRAIN_REPORTED, std::memory_order_relaxed)) {
        dsyslog("vaapivideo/device: EOS drained -- last frame on screen %llums after the request",
                static_cast<unsigned long long>(cTimeMs::Now() - sinceMs));
    }
    return true;
}
#endif

auto cVaapiDevice::MakePrimaryDevice(bool On) -> void {
    dsyslog("vaapivideo/device: MakePrimaryDevice(%s)", On ? "true" : "false");
    if (On) {
        rawVolumePending.store(true, std::memory_order_relaxed); // see SetVolumeDevice()
    }

    // --detached: attach on the first post-startup promotion; startupComplete keeps setup.conf's primary
    // restore during VDR bring-up from defeating it. On failure fall through: VDR has already assigned
    // primaryDevice (vdr/device.c:201-202), so bailing would leave the slot dead instead of a "detached
    // primary" that SVDRP ATTA can recover.
    if (On && initState.load(std::memory_order_acquire) == 0 && !drmPath.empty() &&
        startupComplete.load(std::memory_order_acquire)) {
        isyslog("vaapivideo/device: made primary while detached -- attaching");
        if (!AttachHardware()) [[unlikely]] {
            esyslog("vaapivideo/device: deferred attach failed -- staying a detached primary, retry with SVDRP ATTA");
        }
    }

    cDevice::MakePrimaryDevice(On);

    if (On) {
        // CheckDecoder=false: under --detached no decoder is open yet.
        if (IsPrimaryDevice(/*CheckDecoder=*/false)) {
            isyslog("vaapivideo/device: activated as primary device");
            // VDR frees the OSD provider at exit (cOsdProvider::Shutdown()), so create it once and reattach
            // later. Registered even without a display, so skins probing SupportsTrueColor() in Start() find
            // one; the pixel paths tolerate a null display until AttachDisplay().
            if (auto *provider = cVaapiOsdProvider::GetInstance()) {
                if (display) {
                    provider->AttachDisplay(display.get());
                    dsyslog("vaapivideo/device: OSD provider reattached to display");
                }
            } else {
                cVaapiOsdProvider::Register(display.get());
                dsyslog("vaapivideo/device: OSD provider registered%s", display ? "" : " (detached)");
            }
        } else {
            esyslog("vaapivideo/device: failed to activate as primary device");
        }
    } else {
        isyslog("vaapivideo/device: deactivated as primary device");
        // The OSD provider stays: VDR's cOsdProvider::Shutdown() frees it at exit.
    }
}

[[nodiscard]] auto cVaapiDevice::PlayAudio(const uchar *Data, int Length, uchar Id) -> int {
    if (!Data || Length <= 0) [[unlikely]] {
        return Length;
    }

    // Trick audio is dropped; a video replay is paced and positioned by PlayVideo(), an audio-only one by
    // PlayTrickAudio(). Ahead of `paused`, as in PlayVideo(): VDR freezes before a slow trick.
    if (trickSpeed.load(std::memory_order_relaxed) != 0) [[unlikely]] {
        return IsPlayingVideo() ? Length : PlayTrickAudio(Data, Length);
    }

    if (paused.load(std::memory_order_relaxed)) [[unlikely]] {
        return Length;
    }

    if (!audioProcessor || !audioProcessor->IsInitialized()) [[unlikely]] {
        return Length;
    }

    auto pes = ParsePes({Data, static_cast<size_t>(Length)});
    if (!pes.isAudio || pes.payloadSize == 0) [[unlikely]] {
        return Length;
    }

    // Id is a substream id only when VDR parsed a program-stream substream header (DVD); on TS it is the
    // stream id. The header must not reach the decoder; its first byte repeats the id, which checks that
    // ParsePes() found the same payload start as VDR.
    std::span<const uint8_t> payload{pes.payload, pes.payloadSize};
    const bool substream = Data[3] == PES_STREAM_ID_PRIVATE && Id != PES_STREAM_ID_PRIVATE;
    if (substream) {
        if (payload.size() <= PES_DVD_SUBSTREAM_HEADER_BYTES || payload.front() != Id) [[unlikely]] {
            return Length;
        }
        payload = payload.subspan(PES_DVD_SUBSTREAM_HEADER_BYTES);
    }

    // Dolby-entry switch in flight: anything not on private_stream_1 is still the OLD track's PID (see
    // audioAwaitDolbyUntilMs) and would win the vote for the codec being left behind. AFTER ParsePes(): pre-CAM
    // scrambled bytes form PES-shaped garbage whose random stream id must neither time the gate out nor be logged.
    if (const uint64_t awaitUntil = audioAwaitDolbyUntilMs.load(std::memory_order_relaxed); awaitUntil != 0)
        [[unlikely]] {
        if (Data[3] == PES_STREAM_ID_PRIVATE) {
            audioAwaitDolbyUntilMs.store(0, std::memory_order_relaxed); // the switch landed
        } else if (cTimeMs::Now() < awaitUntil) {
            return Length;
        } else {
            // A mux may carry its "dolby" track outside private_stream_1: trust the stream rather than mute it.
            // A recurring line here means an unusual track map.
            audioAwaitDolbyUntilMs.store(0, std::memory_order_relaxed);
            dsyslog("vaapivideo/device: no private_stream_1 within %llums of the dolby track switch -- "
                    "accepting stream id 0x%02x",
                    static_cast<unsigned long long>(DEVICE_AUDIO_TRACK_SWITCH_GRACE_MS), Id);
        }
    }

    pes.pts = UnwrapPesPts(pes.pts);
    if (const int64_t traceMs = startTrace.Fire(TRACE_AUDIO_PES); traceMs >= 0) [[unlikely]] {
        tsyslog("vaapivideo/device: trace +%lldms first audio PES (pts=%lld, %zu bytes)",
                static_cast<long long>(traceMs), static_cast<long long>(pes.pts), payload.size());
    }

    // From here on a track-change hook is an in-session switch (see audioPesSeen).
    audioPesSeen.store(true, std::memory_order_relaxed);

    // A/V interleave sample: the decoder pairs it with the video feed's position at this instant (reported by
    // the A/V-locked trace).
    if (decoder) [[likely]] {
        decoder->NoteAudioPts(pes.pts);
    }

    // NONE triggers detection; reset by Clear() (which SetPlayMode() issues and the replay audi-N path reaches),
    // HandleAudioTrackChange() and the sink escalation below.
    AVCodecID currentCodec = audioCodecId.load(std::memory_order_relaxed);
    bool isLive = liveMode.load(std::memory_order_relaxed);

    // Sink escalation: decode-failure cascades without a decoded frame mean a misdetected codec (or a changed
    // payload). Reset the codec domain like a track change, so no stale clock or wrong-codec packet survives;
    // clearing previousAudioCodec makes even a same-id confirmation log.
    if (currentCodec != AV_CODEC_ID_NONE && audioProcessor->TakeCodecRedetectRequest()) [[unlikely]] {
        isyslog("vaapivideo/device: audio codec %s never produced a frame -- re-detecting",
                avcodec_get_name(currentCodec));
        audioFreshStart.store(false, std::memory_order_relaxed); // bytes of a misdetected era: no fast paths for them
        ResetAudioCodecState();
        ResetReplayAudioEofBaseline();
        previousAudioCodec.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
        audioProcessor->Clear();
        if (decoder) [[likely]] {
            decoder->NotifyAudioChange();
        }
        currentCodec = AV_CODEC_ID_NONE;
    }

    if (currentCodec == AV_CODEC_ID_NONE) {
        // An audio-only stream never reaches PlayVideo(), so latch liveMode on the first audio PES.
        if (!isLive) {
            isLive = Transferring();
            liveMode.store(isLive, std::memory_order_relaxed);
            if (decoder) {
                decoder->SetLiveMode(isLive);
            }
        }

        // A reset elsewhere bumps audioDetectGen. Seen BEFORE this payload: only the accumulated state (LATM
        // window, held PES) is stale; the payload opens the new era. Seen DURING (the genAtEntry re-checks
        // below): the payload predates the reset and is dropped.
        const uint32_t genAtEntry = audioDetectGen.load(std::memory_order_relaxed);
        if (genAtEntry != audioDetectGenSeen) {
            audioDetectGenSeen = genAtEntry;
            audioDetectBuffer.clear();
            audioHeldPayload.clear();
        }

        // Payload first: AC-3/MP2/ADTS carry whole frames per payload, so one is decisive and the window would
        // only hurt them (DEVICE_AUDIO_DETECT_WINDOW_BYTES); only AAC-LATM needs it. A DVD substream id names
        // its codec (DvdSubstreamCodec()); the 2-of-2 below still applies.
        const AVCodecID dvdCodec = substream ? DvdSubstreamCodec(Id) : AV_CODEC_ID_NONE;
        AudioDetection detected =
            dvdCodec != AV_CODEC_ID_NONE ? AudioDetection{.codecId = dvdCodec} : ::DetectAudioCodec(payload);
        bool detectedFromWindow = false;
        if (detected.codecId == AV_CODEC_ID_NONE) {
            audioDetectBuffer.insert(audioDetectBuffer.end(), payload.begin(), payload.end());
            if (audioDetectBuffer.size() > DEVICE_AUDIO_DETECT_WINDOW_BYTES) {
                audioDetectBuffer.erase(
                    audioDetectBuffer.begin(),
                    audioDetectBuffer.begin() +
                        static_cast<std::ptrdiff_t>(audioDetectBuffer.size() - DEVICE_AUDIO_DETECT_WINDOW_BYTES));
            }
            detected = ::DetectAudioCodec({audioDetectBuffer.data(), audioDetectBuffer.size()});
            detectedFromWindow = true;
        }
        const AVCodecID detectedCodec = detected.codecId;

        // A reset landed during the examination: the evidence belongs to the ended era.
        if (audioDetectGen.load(std::memory_order_relaxed) != genAtEntry) [[unlikely]] {
            return Length;
        }

        if (detectedCodec == AV_CODEC_ID_NONE) [[unlikely]] {
            // 2-of-2 means two CONSECUTIVE decisive payloads, or two false positives minutes apart could
            // confirm. TrueHD is exempt: its minor units carry no sync, so PES between two major syncs find
            // nothing, and its 32-bit sync is no short alias.
            if (audioCodecCandidate.load(std::memory_order_relaxed) != AV_CODEC_ID_TRUEHD) {
                audioCodecCandidate.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
                audioCodecCandidateCount.store(0, std::memory_order_relaxed);
            }
            audioHeldPayload.clear();
            return Length;
        }

        // Confirmation policy: (1) certainty needs TWO corroborated frames (one misdetects); (2) an in-session
        // "audi N" switch can deliver ONE complete PES of the OLD PID first, so evidence must then span two
        // payloads. On a FRESH stream (audioFreshStart) (2) is void, so a `chained` detection (two linked frame
        // headers in this payload) confirms at once, ~25-100 ms sooner. Everything else keeps 2-of-2; on a
        // fresh stream the 1-of-2 PES is HELD and fed once confirmed, so the wait costs no audio. A mismatching
        // follow-up discards it with its candidate.
        const bool freshStart = audioFreshStart.load(std::memory_order_relaxed);
        // Window evidence spans payloads: not "chained in one PES", and not worth holding (the bytes ahead of
        // it were never fed, so replaying the last would hand the decoder a mid-frame fragment). Reaching the
        // window already spent the time the fast confirm saves.
        const bool chainedFastConfirm = freshStart && detected.chained && !detectedFromWindow;
        // A scrub re-confirms the same codec on every Clear(), so the logs below fire only on a change from
        // the last confirmed codec: previousAudioCodec survives Clear(); SetPlayMode(pmNone) clears it.
        const bool codecChanged = detectedCodec != previousAudioCodec.load(std::memory_order_relaxed);

        // For EVERY decisive payload (a disagreeing one retires the candidate AND its held PES); a chained
        // fresh-start detection skips only the 2-of-2 WAIT below.
        if (detectedCodec == audioCodecCandidate.load(std::memory_order_relaxed)) {
            audioCodecCandidateCount.fetch_add(1, std::memory_order_relaxed);
        } else {
            audioCodecCandidate.store(detectedCodec, std::memory_order_relaxed);
            audioCodecCandidateCount.store(1, std::memory_order_relaxed);
            audioHeldPayload.clear();
        }
        if (detectedCodec == AV_CODEC_ID_TRUEHD) {
            audioDetectBuffer.clear(); // a major sync the window found must not vote twice
        }

        if (const int candidateCount = audioCodecCandidateCount.load(std::memory_order_relaxed);
            !chainedFastConfirm && candidateCount < 2) {
            if (codecChanged) {
                dsyslog("vaapivideo/device: audio codec %s -- awaiting confirmation (%d/2)",
                        avcodec_get_name(detectedCodec), candidateCount);
            }
            if (freshStart && !detectedFromWindow) {
                audioHeldPayload.assign(payload.begin(), payload.end());
                audioHeldPts = pes.pts;
            }
            return Length;
        }

        audioCodecCandidate.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
        audioCodecCandidateCount.store(0, std::memory_order_relaxed);
        audioDetectBuffer.clear(); // capacity kept for the next stream

        if (!audioProcessor->OpenCodec(detectedCodec, detected.sampleRate, 2)) [[unlikely]] {
            esyslog("vaapivideo/device: failed to open audio codec %s", avcodec_get_name(detectedCodec));
            return Length;
        }

        // Era re-test: OpenCodec() can block tens of ms on an ALSA reopen, and publishing a codec a reset
        // already retired would pin the wrong decoder. The open outlived the resetting thread's Clear(), so
        // undo it here, or the retired codec keeps a decoder and clock until the next payload reopens.
        if (audioDetectGen.load(std::memory_order_relaxed) != genAtEntry) [[unlikely]] {
            audioProcessor->Clear();
            return Length;
        }

        audioCodecId.store(detectedCodec, std::memory_order_relaxed);
        // Fresh-start credit covers the FIRST detection only; every later re-detection is in-session (the
        // paths that reopen it clear the flag too, but the invariant must not depend on them).
        audioFreshStart.store(false, std::memory_order_relaxed);
        previousAudioCodec.store(detectedCodec, std::memory_order_relaxed);
        if (codecChanged) {
            dsyslog("vaapivideo/device: audio codec %s confirmed (%s, %s, %s)", avcodec_get_name(detectedCodec),
                    isLive ? "live" : "replay", audioProcessor->IsPassthrough() ? "passthrough" : "PCM",
                    chainedFastConfirm ? "chained 1-PES" : "2-of-2");
        }
        if (const int64_t traceMs = startTrace.Fire(TRACE_AUDIO_CODEC); traceMs >= 0) [[unlikely]] {
            // A held 1-of-2 payload is fed below ahead of this PES, so its pts anchors the master clock.
            const int64_t firstPts = audioHeldPayload.empty() ? pes.pts : audioHeldPts;
            tsyslog("vaapivideo/device: trace +%lldms audio codec %s opened (%s, %s), first decodable pts=%lld",
                    static_cast<long long>(traceMs), avcodec_get_name(detectedCodec),
                    audioProcessor->IsPassthrough() ? "passthrough" : "PCM",
                    chainedFastConfirm ? "chained 1-PES" : "2-of-2", static_cast<long long>(firstPts));
        }

        // As in HandleAudioTrackChange(): re-arm freerun, so a cold-VPP stall (GPU firmware load on first use)
        // cannot anchor sync to a clock that ran ~5 s ahead.
        if (decoder) [[likely]] {
            decoder->NotifyAudioChange();
        }

        // The held 1-of-2 PES first: it precedes this one and detected as the codec just confirmed.
        if (!audioHeldPayload.empty()) {
            audioProcessor->EnqueueData(audioHeldPayload.data(), audioHeldPayload.size(), audioHeldPts);
            audioHeldPayload.clear(); // capacity kept: the next stream start refills the same one PES
        }
    }

    // Radio detection: SetPlayMode(pmAudioVideo)'s grace expired without video. Only raise the flag: resolving
    // radio-vs-encrypted takes the Channels lock, and this receiver thread runs under cDevice::mutexReceiver,
    // which GetDevice() -> Priority() takes under the Channels lock (inversion). PollRadioSplash() does the
    // locked work. Acquire pairs with SetPlayMode()'s release, publishing radioBlackTimer's deadline.
    if (radioBlackPending.load(std::memory_order_acquire) && radioBlackTimer.TimedOut()) [[unlikely]] {
        radioBlackPending.store(false, std::memory_order_relaxed);
        if (videoCodecId.load(std::memory_order_relaxed) == AV_CODEC_ID_NONE) {
            radioCheckPending.store(true, std::memory_order_release);
        }
    }

#if APIVERSNUM < 30014
    // At EOF cDvbPlayer re-pushes the last PES to drain the device (vdr/dvbplayer.c). Decoding the repeats
    // keeps the DAC clock running, so radio replay (no video PTS to pin the STC) never hits VDR's StuckAtEof.
    // Drop the repeat: the tail is queued, ALSA drains, the clock goes stale, replay stops. Audio PTS rises
    // strictly in normal replay (trick uses PlayTrickAudio()), so an exact repeat is the re-push. From API
    // 30014 on, Drain() drains and nothing is re-pushed.
    if (!isLive && pes.pts != AV_NOPTS_VALUE && pes.pts == lastReplayAudioPts.load(std::memory_order_relaxed))
        [[unlikely]] {
        return Length;
    }
#endif

    // Replay backpressure, so the queue never tail-drops into PTS gaps. Live always accepts.
    if (!isLive && audioProcessor->IsQueueFull(AUDIO_QUEUE_HIGHWATER)) [[unlikely]] {
        return 0;
    }

    if (!isLive) {
        NoteDataAfterEosDrain();
    }
    audioProcessor->EnqueueData(payload.data(), payload.size(), pes.pts);
#if APIVERSNUM < 30014
    if (!isLive && pes.pts != AV_NOPTS_VALUE) {
        lastReplayAudioPts.store(pes.pts, std::memory_order_relaxed);
    }
#endif
    return Length;
}

[[nodiscard]] auto cVaapiDevice::PlayVideo(const uchar *Data, int Length) -> int {
    if (!Data || Length <= 0) [[unlikely]] {
        return Length;
    }

    // Paused + trick is slow motion (VDR freezes before a slow TrickSpeed); paused alone blocks.
    if (paused.load(std::memory_order_relaxed) && trickSpeed.load(std::memory_order_relaxed) == 0) [[unlikely]] {
        return Length;
    }

    if (!decoder || !decoder->IsInitialized()) [[unlikely]] {
        return Length;
    }

    radioBlackPending.store(false, std::memory_order_relaxed);
    // Any video PES (even scrambled) ends radio-splash ownership before the codec opens; else the decoder
    // tick's poll could repaint the splash over a late video stream or the encrypted notice meanwhile.
    radioSplashActive.store(false, std::memory_order_relaxed);

    auto pes = ParsePes({Data, static_cast<size_t>(Length)});
    if (!pes.isVideo || pes.payloadSize == 0) [[unlikely]] {
        return Length;
    }
    pes.pts = UnwrapPesPts(pes.pts);

    if (startTrace.IsPending(TRACE_VIDEO_KEY)) [[unlikely]] {
        traceVideoPesCount.fetch_add(1, std::memory_order_relaxed);
        if (const int64_t traceMs = startTrace.Fire(TRACE_VIDEO_PES); traceMs >= 0) {
            tsyslog("vaapivideo/device: trace +%lldms first video PES (pts=%lld, %zu bytes)",
                    static_cast<long long>(traceMs), static_cast<long long>(pes.pts), pes.payloadSize);
        }
    }

    const AVCodecID currentCodec = videoCodecId.load(std::memory_order_relaxed);
    bool isLive = liveMode.load(std::memory_order_relaxed);

    if (currentCodec == AV_CODEC_ID_NONE) [[unlikely]] {
        // Latched here, not in SetPlayMode(): the cTransfer may not exist yet at that point.
        isLive = Transferring();
        liveMode.store(isLive, std::memory_order_relaxed);
        decoder->SetLiveMode(isLive);

        const AVCodecID detectedCodec = ::DetectVideoCodec({pes.payload, pes.payloadSize});
        if (detectedCodec == AV_CODEC_ID_NONE) [[unlikely]] {
            return Length;
        }

        // The detector fires only on a keyframe PES carrying parameter sets, so this is the first decodable
        // picture; the PES ordinal is the GOP position the switch landed on.
        if (const int64_t traceMs = startTrace.Fire(TRACE_VIDEO_KEY); traceMs >= 0) [[unlikely]] {
            tsyslog("vaapivideo/device: trace +%lldms first keyframe PES (%s, pts=%lld, video PES #%u)",
                    static_cast<long long>(traceMs), avcodec_get_name(detectedCodec), static_cast<long long>(pes.pts),
                    traceVideoPesCount.load(std::memory_order_relaxed));
        }

        // Deliberately NO "await a second detection" guard: it could fire only on the NEXT keyframe with
        // parameter sets, a full GOP per switch (0.6-0.9 s DVB, seconds on long-GOP IPTV), the dominant zap
        // latency. The stale PES it would guard against cannot occur in VDR 2.x transfer mode (detach resets
        // the TS->PES assemblers before the tuner moves; dvb/satip/iptv clear their TS rings in OpenDvr()). A
        // genuine mismatch still surfaces through the decoder's starvation tiers.

        // Wait for in-band config: H.264/HEVC need the SPS bit depth/profile for backend selection (else
        // 10-bit streams land on the 8-bit row); MPEG-2 needs progressive_sequence for the deinterlace verdict
        // (ShouldDeinterlaceFrame()). DVB repeats both every GOP, so the wait is bounded.
        VideoStreamInfo streamInfo;
        streamInfo.codecId = detectedCodec;
        if (detectedCodec == AV_CODEC_ID_MPEG2VIDEO || detectedCodec == AV_CODEC_ID_H264 ||
            detectedCodec == AV_CODEC_ID_HEVC) {
            streamInfo = ::ProbeVideoSps(detectedCodec, {pes.payload, pes.payloadSize});
            if (!streamInfo.hasSps || (detectedCodec == AV_CODEC_ID_MPEG2VIDEO && !streamInfo.hasStreamInterlaceInfo))
                [[unlikely]] {
                return Length;
            }
        }

        if (!decoder->OpenCodecWithInfo(streamInfo)) [[unlikely]] {
            esyslog("vaapivideo/device: failed to open video codec %s", avcodec_get_name(detectedCodec));
            return Length;
        }

        videoCodecId.store(detectedCodec, std::memory_order_relaxed);
        // Live only (see the release block below): in a pre-TS PES recording a PES end is no access-unit end.
        firstAuReleasePending.store(isLive, std::memory_order_relaxed);
        ResetNoVideoMonitors(); // video now decodes: neither no-video screen may repaint over it
        dsyslog("vaapivideo/device: video codec %s confirmed (%s)", avcodec_get_name(detectedCodec),
                isLive ? "live" : "replay");
        if (const int64_t traceMs = startTrace.Fire(TRACE_VIDEO_CODEC); traceMs >= 0) [[unlikely]] {
            // Named as the decoder's first-frame line names it; MPEG-2's sequence header carries no profile.
            const char *profileName = avcodec_profile_name(detectedCodec, streamInfo.profile);
            tsyslog("vaapivideo/device: trace +%lldms video codec %s opened (profile=%s, %d-bit%s), first fed pts=%lld",
                    static_cast<long long>(traceMs), avcodec_get_name(detectedCodec),
                    profileName != nullptr ? profileName : "unknown", streamInfo.bitDepth == BitDepth::k10 ? 10 : 8,
                    streamInfo.streamInterlaced ? ", interlaced" : "", static_cast<long long>(pes.pts));
        }
    }

    // Replay backpressure: 0 makes VDR retry via Poll(); live never blocks. Trick mode caps the queue at
    // DECODER_TRICK_QUEUE_CAPACITY so each keyframe shows at once.
    if (!isLive) [[unlikely]] {
        const int currentSpeed = trickSpeed.load(std::memory_order_relaxed);

        if (currentSpeed != 0) {
            if (!decoder->IsReadyForNextTrickFrame() || decoder->GetQueueSize() >= DECODER_TRICK_QUEUE_CAPACITY) {
                return 0;
            }
        } else if (decoder->IsQueueFull() || decoder->IsInTrickMode()) {
            // Still in trick mode: Play()'s exit grace, where the depth-1 trick queue would drop the resumed
            // feed (pictures lost after slow motion, which never flushes; cf. SubmitVideoPacket()).
            return 0;
        }
        NoteDataAfterEosDrain(); // accepted from here on: every path below enqueues
    }

    // First keyframe after a live codec open: the parser holds an AU until the NEXT AU's start code, for the
    // first picture the next PES (a frame period on DVB, a delivery burst on IPTV). In a TS the PES boundary
    // IS the AU boundary and VDR chunks an oversized picture into VDR_PES_CHUNK_BYTES PES, so a shorter PES
    // ends the picture: release now. A PES with a PTS is already the next picture (the parser emits the
    // keyframe itself): disarm only.
    if (firstAuReleasePending.load(std::memory_order_relaxed)) [[unlikely]] {
        const bool opensAu = pes.pts != AV_NOPTS_VALUE;
        const bool firstAuPes = currentCodec == AV_CODEC_ID_NONE; // the PES that opened the codec above
        if (opensAu && !firstAuPes) {
            firstAuReleasePending.store(false, std::memory_order_relaxed);
        } else {
            decoder->EnqueueData(pes.payload, pes.payloadSize, pes.pts);
            if (Length < VDR_PES_CHUNK_BYTES) {
                firstAuReleasePending.store(false, std::memory_order_relaxed);
                decoder->ReleasePendingAccessUnit();
            }
            return Length;
        }
    }

    decoder->EnqueueData(pes.payload, pes.payloadSize, pes.pts);
    return Length;
}

[[nodiscard]] auto cVaapiDevice::Ready() -> bool {
    // Polled only by cDevice::WaitForAllDevicesReady() (30 s cap), which blocks bring-up. A --detached device
    // never attaches during startup, so gating on initState==2 would pin it for the full timeout; only an
    // in-progress attach (1) is not ready. Hardware paths use IsHardwareReady(), never this.
    return initState.load(std::memory_order_acquire) != 1;
}

auto cVaapiDevice::SetAudioTrackDevice(eTrackType /*Type*/) -> void {
    // Fires AFTER currentAudioTrack is assigned, so the handler's read is reliable. Reached only while no
    // cPlayer is attached (cDevice::SetCurrentAudioTrack()), and live (cTransfer) and replay both attach one.
    HandleAudioTrackChange("SetAudioTrackDevice", /*enteringDolby=*/false);
}

auto cVaapiDevice::SetDigitalAudioDevice(bool On) -> void {
    // Fires on live and replay track changes. On=true (dolby entry) fires BEFORE currentAudioTrack is
    // assigned (vdr/device.c:1172-1180), so the handler walks the dolby slots instead of reading it.
    HandleAudioTrackChange("SetDigitalAudioDevice", /*enteringDolby=*/On);
}

[[nodiscard]] auto cVaapiDevice::SetPlayMode(ePlayMode PlayMode) -> bool {
    static constexpr std::array<const char *, 6> kModeNames{
        "pmNone", "pmAudioVideo", "pmAudioOnly", "pmAudioOnlyBlack", "pmVideoOnly", "pmExtern",
    };
    const auto idx = static_cast<size_t>(PlayMode);
    dsyslog("vaapivideo/device: SetPlayMode(%s)", idx < kModeNames.size() ? kModeNames.at(idx) : "unknown");
    // VDR attaches the new player right after this call: "now" is the switch as the viewer sees it.
    const uint64_t switchMs = cTimeMs::Now();
    bool armStartTrace = false;
    bool armDisplayTrace = true;

    // Stream boundary, as in Clear(). The dolby-entry gate too: the incoming stream's hooks re-arm it.
    DisarmModeCandidate();
    audioAwaitDolbyUntilMs.store(0, std::memory_order_relaxed);

#if APIVERSNUM >= 30014
    CancelEosDrain("SetPlayMode()");
#endif

    // External player (vdr-mpv): release DRM/VAAPI/ALSA for it. DetachHardware(), not Detach(): its control is
    // live, and cControl::Shutdown() would double-free it. externActive only on an actual release; --detached
    // startup goes through MakePrimaryDevice() instead.
    if (PlayMode == pmExtern_THIS_SHOULD_BE_AVOIDED) {
        if (initState.load(std::memory_order_acquire) != 0) {
            isyslog("vaapivideo/device: pmExtern -- releasing the hardware to an external player");
            DetachHardware();
            externActive.store(true, std::memory_order_release);
        }
        return true;
    }

    // Resume before the pmNone branch dereferences `decoder` (DetachHardware() nulled it).
    if (externActive.exchange(false, std::memory_order_acq_rel) && initState.load(std::memory_order_acquire) == 0 &&
        !drmPath.empty()) {
        isyslog("vaapivideo/device: SetPlayMode(%s) -- taking the hardware back after pmExtern",
                idx < kModeNames.size() ? kModeNames.at(idx) : "unknown");
        if (!Attach()) [[unlikely]] {
            esyslog("vaapivideo/device: failed to take the hardware back after pmExtern");
            return false;
        }
    }

    // A stale Freeze() would block PlayVideo() in the new mode. VDR stops a paused playback with
    // SetPlayMode(pmNone) and NO Play(), so the decoder/display drain hold must be released here too, or the
    // next session fills the reserve to DECODER_RESERVE_CAPACITY and overflows every frame with no picture.
    // Audio's pause is released by the Clear() below.
    paused.store(false, std::memory_order_relaxed);
    if (decoder) [[likely]] {
        decoder->SetDevicePaused(false);
    }
    if (display) [[likely]] {
        display->SetDevicePaused(false);
    }

    switch (PlayMode) {
        case pmNone:
            ResetNoVideoMonitors();
            DisarmStartTrace(); // the outgoing stream's milestones must not report against a dead epoch
            videoCodecId.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
            firstAuReleasePending.store(false, std::memory_order_relaxed);
            // The next session logs its codec once (scrub Clear()s keep this, muting per-seek re-confirms).
            previousAudioCodec.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
            liveMode.store(false, std::memory_order_relaxed);
            trickSpeed.store(0, std::memory_order_release);
            trickAudioPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
            ResetReplayAudioEofBaseline(); // fresh session: no stale flush-repeat baseline
            if (decoder) [[likely]] {
                decoder->SetTrickSpeed(0);
                decoder->SetLiveMode(false);
                decoder->RequestCodecReopen();
            }
            // The new channel's first track hook must not dedup against the old one.
            lastHandledAudioTrack = ttNone;
            lastHandledAudioPid = 0;
            dolbyEntryUnresolved = false;
            // Manual zoom is per content. BEFORE Clear(), so any rebuild after it sees Off.
            ResetZoom();
            Clear();
            // Playback ended or a zap started: see ArmIdleModeRestore().
            ArmIdleModeRestore();
            // Opt-in: black during the switch gap instead of the previous channel's last frame.
            if (vaapiConfig.clearOnChannelSwitch.load(std::memory_order_relaxed)) {
                static_cast<void>(SubmitBlackFrame());
            }
            break;
        case pmAudioOnly:
        case pmAudioOnlyBlack:
            // Radio: channel name + present EPG title over black, so scanout does not hold the previous
            // channel's picture; the decoder tick keeps it current.
            ResetNoVideoMonitors(); // RefreshRadioSplash() below re-arms radioSplashActive for this channel
            ResetZoom();            // still a content change
            Clear();
            // A scrambled audio-only channel that never decodes gets the encrypted notice, not a silent splash.
            encryptedDeadlineMs.store(cTimeMs::Now() + DEVICE_ENCRYPTED_NOTICE_DELAY_MS, std::memory_order_relaxed);
            // radioSplashPoll belongs to the decoder tick: its first refresh no-ops on the same event, then
            // arms the DEVICE_RADIO_SPLASH_POLL_MS cadence.
            RefreshRadioSplash(/*force=*/true);
            armStartTrace = true;
            armDisplayTrace = false; // radio has no video frame; the only commit would be a splash repaint
            break;
        case pmAudioVideo:
        case pmVideoOnly:
            // VDR emits pmNone first, so codec state is clean; liveMode latches on the first PES.
            ResetNoVideoMonitors(); // re-armed below for the no-video grace
            ResetZoom();            // before Clear(), in case pmNone was skipped
            Clear();
            // No video within the grace: PlayAudio() flags it and the decoder tick paints the radio splash.
            // The release publishes radioBlackTimer's deadline to that thread.
            radioBlackTimer.Set(DEVICE_ENCRYPTED_NOTICE_DELAY_MS);
            radioBlackPending.store(true, std::memory_order_release);
            // Same grace for the encrypted notice: canceled by any opened codec, painted only on an encrypted
            // channel.
            encryptedDeadlineMs.store(cTimeMs::Now() + DEVICE_ENCRYPTED_NOTICE_DELAY_MS, std::memory_order_relaxed);
            dsyslog("vaapivideo/device: pmAudioVideo -- armed no-video watchdogs (grace %dms)",
                    DEVICE_ENCRYPTED_NOTICE_DELAY_MS);
            armStartTrace = true;
            break;
        default:
            ResetNoVideoMonitors(); // pmExtern / unknown: not our scanout
            break;
    }
    if (armStartTrace) {
        // Fresh stream: nothing stale precedes the first audio PES, so the detection fast paths apply.
        audioFreshStart.store(true, std::memory_order_relaxed);
        audioPesSeen.store(false, std::memory_order_relaxed);
        ArmStartTrace(switchMs, armDisplayTrace);
    }
    return true;
}

namespace {

/// cDevice::SetVolume()'s "Volume linearize" curve, copied verbatim so the next volume key does not jump.
[[nodiscard]] auto VdrDeviceVolume(int volume) -> int {
    const double linearize = (Setup.VolumeLinearize >= 0) ? ((Setup.VolumeLinearize / 10.0) + 1.0)
                                                          : (1.0 / ((-Setup.VolumeLinearize / 10.0) + 1.0));
    const double level = std::pow(1.0 - std::pow(static_cast<double>(volume) / MAXVOLUME, linearize), 1.0 / linearize);
    return MAXVOLUME - static_cast<int>(level * MAXVOLUME);
}

} // namespace

auto cVaapiDevice::SetVolumeDevice(int Volume) -> void {
    // cDevice::SetPrimaryDevice() (also at vdr-mpv's exit) sends the raw Setup.CurrentVolume, without SetVolume()'s
    // curve and mute, so the audio came back too loud. Only that raw value is mapped: a fixed VDR passes untouched.
    if (rawVolumePending.exchange(false, std::memory_order_relaxed) && Volume == Setup.CurrentVolume) {
        Volume = IsMute() ? 0 : VdrDeviceVolume(Volume);
    }
    // Cached: VDR sends the volume only on a change, so a renderer created by a later ATTA would play at unity
    // until the next key. The lock pairs with AttachHardware()'s publish: either it applies this value, or
    // this sees the device ready (and the gate keeps the main thread off a half-built one).
    const cMutexLock volumeLock(&audioVolumeMutex);
    audioVolume.store(Volume, std::memory_order_relaxed);
    if (IsHardwareReady() && audioProcessor) [[likely]] {
        audioProcessor->SetVolume(Volume);
    }
}

// ============================================================================
// === HARDWARE SETUP AND TEARDOWN ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::AttachHardware() -> bool {
    // 0 (detached) -> 1 (in progress) -> 2 (ready); the CAS rejects a double attach. Runs on the main thread
    // (Initialize()), the SVDRP thread (ATTA) or a primary promotion's thread. The subsystem pointers and the
    // OSD size are published by the final initState.store(2, release); non-player main-thread readers
    // (GetOsdSize/HasDecoder/ScaleVideo/Mute/...) take the acquire via IsHardwareReady(). The player path
    // starts only after ATTA returns, through cControl, which supplies its own happens-before. Every rollback
    // stores 0 with release too.
    int expected = 0;
    if (!initState.compare_exchange_strong(expected, 1)) [[unlikely]] {
        esyslog("vaapivideo/device: cannot attach -- already attached (state=%d)", expected);
        return false;
    }

    // A failed attach leaves the auto-latched connector behind (DetachHardware() clears it only on DETA); the
    // retry would treat it like a pinned -c even after the display moved.
    if (!connectorUserSupplied) {
        connectorName.clear();
    }

    // Before OpenHardware(): logind releases the other session's master only once its VT loses focus, and
    // master is taken at open time. Non-fatal: without CAP_SYS_TTY_CONFIG the switch is the operator's job,
    // and the open succeeds whenever nobody else holds the display.
    (void)ActivateOwnVt();

    if (!OpenHardware()) [[unlikely]] {
        esyslog("vaapivideo/device: failed to open the DRM/VAAPI hardware");
        initState.store(0, std::memory_order_release);
        return false;
    }

    ResetHdmiAudio();

    // audioProcessor -> display -> decoder: the decoder thread uses raw pointers to both on every frame.
    // DestroySubsystems() reverses the order.
    audioProcessor = std::make_unique<cAudioProcessor>();
    if (!audioProcessor->Initialize(audioDevice)) [[unlikely]] {
        esyslog("vaapivideo/device: failed to initialize the audio");
        audioProcessor.reset();
        CloseHardware();
        initState.store(0, std::memory_order_release);
        return false;
    }

    display = std::make_unique<cVaapiDisplay>();
    // Before Initialize(): its first modeset already programs the link depth, so 10-bit costs no second retrain.
    display->SetDeepColorLink(vaapi.caps.vppP010 &&
                              vaapiConfig.deepColor.load(std::memory_order_relaxed) == DeepColorMode::Auto);
    if (!display->Initialize(drmFd, vaapi.hwDeviceRef, crtcId, connectorId, activeMode)) [[unlikely]] {
        esyslog("vaapivideo/device: failed to initialize the display");
        display.reset();
        audioProcessor->Shutdown();
        audioProcessor.reset();
        CloseHardware();
        initState.store(0, std::memory_order_release);
        return false;
    }

    // Decoder starts codec-less; PlayVideo() opens the codec on the first PES.
    decoder = std::make_unique<cVaapiDecoder>(display.get(), &vaapi);
    // The decode loop's tick, set before Initialize() starts the thread. It wakes ~every 100 ms even when a
    // fully scrambled channel delivers no PES; PlayAudio() must not take the Channels lock, so the radio
    // splash is resolved here; the display-mode stability gate needs a wall-clock nudge to mature.
    decoder->SetLoopTickCallback([this]() -> void {
        PollEncryptedNotice();
        PollRadioSplash();
        PollHeldStill();
        PollPendingDisplayMode();
    });
    // Live TV and recordings learn the frame rate only once FFmpeg parsed the VUI, so the chain reports it
    // after each build. Also set before Initialize(); inert unless a scope switch is enabled.
    decoder->SetStreamFormatCallback([this](uint32_t width, uint32_t height, uint32_t rateMilliHz) -> void {
        NotifyStreamFormat({.height = height, .rateMilliHz = rateMilliHz, .width = width});
    });
    if (!decoder->Initialize()) [[unlikely]] {
        esyslog("vaapivideo/device: failed to initialize the decoder");
        decoder.reset();
        display->Shutdown();
        display.reset();
        audioProcessor->Shutdown();
        audioProcessor.reset();
        CloseHardware();
        initState.store(0, std::memory_order_release);
        return false;
    }

    decoder->SetAudioProcessor(audioProcessor.get()); // A/V sync clock source

    // Optional: without it the ambient light just stays dark.
    hyperion = std::make_unique<cHyperionClient>(display.get(), vaapi.hwDeviceRef);
    if (!hyperion->Initialize()) [[unlikely]] {
        hyperion.reset();
    }

    // Pre-fill the OSD cache: MakePrimaryDevice() may query GetOsdSize() before any repaint fills it.
    osdWidth = static_cast<int>(display->GetOutputWidth());
    osdHeight = static_cast<int>(display->GetOutputHeight());
    dsyslog("vaapivideo/device: OSD size %dx%d (pre-cached)", osdWidth, osdHeight);

    {
        // Volume and publish under SetVolumeDevice()'s lock: a volume key during the attach either lands in
        // the cache before this read or sees the device ready. Nothing writes audio before the publish.
        const cMutexLock volumeLock(&audioVolumeMutex);
        audioProcessor->SetVolume(audioVolume.load(std::memory_order_relaxed));
        initState.store(2, std::memory_order_release);
    }
    ResetZoom(); // fresh hardware begins at Off
    isyslog("vaapivideo/device: attached -- DRM '%s', audio '%s'", drmPath.c_str(), audioDevice.c_str());

    // Startup splash covers the console at once. Safe: the decoder is codec-less and SubmitBlackFrame()
    // serializes its VAAPI calls under vaDriverMutex.
    const bool splashShown = SubmitBlackFrame(tr("VDR with vaapivideo is getting ready..."));
    dsyslog("vaapivideo/device: startup splash %s", splashShown ? "shown" : "not shown");

    return true;
}

auto cVaapiDevice::CloseHardware() -> void {
    if (vaapi.hwDeviceRef) {
        av_buffer_unref(&vaapi.hwDeviceRef);
        vaapi.drmFd = -1; // borrowed copy; closed below
    }

    if (drmFd >= 0) {
        close(drmFd);
        drmFd = -1;
    }
}

auto cVaapiDevice::DestroySubsystems() -> void {
    // Reverse of AttachHardware(): the Hyperion client and the decoder first, as their threads dereference raw
    // display (decoder: also audioProcessor) pointers. No back-references flow the other way; each Shutdown() is
    // idempotent.
    if (hyperion) {
        hyperion->Shutdown();
        hyperion.reset();
    }
    if (decoder) [[likely]] {
        decoder->Shutdown();
        decoder.reset();
    }
    if (display) [[likely]] {
        display->Shutdown();
        display.reset();
    }
    if (audioProcessor) [[likely]] {
        audioProcessor->Shutdown();
        audioProcessor.reset();
    }
}

auto cVaapiDevice::DetachHardware() -> void {
    // Leave "ready" first, so the main-thread OSD/skin readers stop dereferencing the subsystems before
    // DestroySubsystems() frees them. 1, not 0: a racing AttachHardware() CAS expects 0. The final store(0)
    // ends the teardown.
    initState.store(1, std::memory_order_release);

    // While the components are alive: a detach mid-startup would leave milestones armed for a gone stream.
    DisarmStartTrace();
    DetachAllReceivers();

    if (auto *provider = cVaapiOsdProvider::GetInstance()) {
        provider->DetachDisplay();
        dsyslog("vaapivideo/device: OSD provider detached from display");
    }

    DestroySubsystems();

    // VDR may keep cVaapiOsd objects alive past this point; the kernel refs of their mmap'd dumb buffers
    // would block drmDropMaster()/close().
    if (auto *provider = cVaapiOsdProvider::GetInstance()) {
        provider->ReleaseAllOsdResources();
    }

    // Before close, so another DRM client can take master at once.
    if (drmFd >= 0) {
        drmDropMaster(drmFd);
    }

    CloseHardware();

    // Playback state, so the next Attach() re-detects from scratch.
    videoCodecId.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
    firstAuReleasePending.store(false, std::memory_order_relaxed);
    // Here too: no SetPlayMode() clears them on the DETA path, and a stale flag would fire on the next stream.
    ResetNoVideoMonitors();
    ClearStill(); // the next display starts at mode generation 0, which a held still would take for a change
    ResetAudioCodecState();
    ResetReplayAudioEofBaseline();
    liveMode.store(false, std::memory_order_relaxed);
    trickSpeed.store(0, std::memory_order_relaxed);
    trickAudioPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    pesPtsReference.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    paused.store(false, std::memory_order_relaxed);
    lastHandledAudioTrack = ttNone;
    lastHandledAudioPid = 0;
    dolbyEntryUnresolved = false;
    osdWidth = 0;
    osdHeight = 0;
    osdModeGeneration = 0;

    // The next attach re-enumerates (the sink may have moved); no pre-detach timestamp may carry over.
    {
        const cMutexLock lock(&displayModeMutex);
        connectorModes.clear();
        modeCandidates.clear();
        defaultMode = {};
        DisarmModeCandidateLocked();
        modeIdleRestoreDueMs.store(0, std::memory_order_release);
        lastModeChangeMs = 0;
        lastRequest = {};
    }

    // An auto-detected connector is re-selected on the next attach (a sticky one would hard-fail if the sink
    // moved); a -c connector stays pinned.
    if (!connectorUserSupplied) {
        connectorName.clear();
    }

    // The next attach's first Clear() logs as "(first call)".
    lastClearMs.store(0, std::memory_order_relaxed);
    lastClearLogMs.store(0, std::memory_order_relaxed);
    clearsSinceLog.store(0, std::memory_order_relaxed);

    initState.store(0, std::memory_order_release);
}

[[nodiscard]] auto cVaapiDevice::OpenHardware() -> bool {
    if (drmPath.empty()) [[unlikely]] {
        esyslog("vaapivideo/device: no DRM device specified");
        return false;
    }

    // Resource queries need R, atomic modesetting W; missing 'video'/'render' membership is the usual failure.
    if (access(drmPath.c_str(), R_OK | W_OK) != 0) [[unlikely]] {
        esyslog("vaapivideo/device: DRM device '%s' not accessible: %s", drmPath.c_str(), std::strerror(errno));
        esyslog("vaapivideo/device: the VDR user needs the 'video' and 'render' groups");
        return false;
    }

    drmFd = OpenDrmAsMaster(drmPath);
    if (drmFd < 0) [[unlikely]] {
        return false;
    }
    dsyslog("vaapivideo/device: DRM fd %d opened (master)", drmFd);

    if (!SelectDrmConnector()) [[unlikely]] {
        esyslog("vaapivideo/device: no connected display on '%s'", drmPath.c_str());
        close(drmFd);
        drmFd = -1;
        return false;
    }

    // VAAPI needs the render node; drmGetDevice2() resolves the one matching the open card node.
    ::drmDevicePtr rawDevInfo = nullptr;
    if (const int ret = drmGetDevice2(drmFd, 0, &rawDevInfo); ret != 0 || !rawDevInfo) [[unlikely]] {
        esyslog("vaapivideo/device: drmGetDevice2 failed: %s", std::strerror(-ret));
        close(drmFd);
        drmFd = -1;
        return false;
    }

    std::unique_ptr<::drmDevice, FreeDrmDevice> devInfo{rawDevInfo};

    if (!(devInfo->available_nodes & (1 << DRM_NODE_RENDER)) || !devInfo->nodes[DRM_NODE_RENDER]) [[unlikely]] {
        esyslog("vaapivideo/device: no render node on '%s'", drmPath.c_str());
        close(drmFd);
        drmFd = -1;
        return false;
    }

    const std::string renderNode = devInfo->nodes[DRM_NODE_RENDER];
    dsyslog("vaapivideo/device: render node '%s' (primary '%s')", renderNode.c_str(), drmPath.c_str());

    AVBufferRef *hwDevice = nullptr;
    const int ret = av_hwdevice_ctx_create(&hwDevice, AV_HWDEVICE_TYPE_VAAPI, renderNode.c_str(), nullptr, 0);
    if (ret < 0) [[unlikely]] {
        esyslog("vaapivideo/device: av_hwdevice_ctx_create failed: %s", AvErr(ret).data());
        // FFmpeg reports a failed open() of the node as EINVAL; open it here to log the real cause. vainfo helps only
        // once the open works: run by hand it gets fresh groups and no service device policy.
        if (const int renderFd = open(renderNode.c_str(), O_RDWR | O_CLOEXEC); renderFd < 0) {
            const int error = errno;
            esyslog("vaapivideo/device: failed to open '%s': %s", renderNode.c_str(), std::strerror(error));
            if (error == EACCES) {
                esyslog("vaapivideo/device: the VDR user needs the 'render' group -- active from the next VDR start");
            } else if (error == EPERM) {
                esyslog("vaapivideo/device: the service's device policy denies it -- check systemd's DeviceAllow=");
            }
        } else {
            close(renderFd);
            esyslog("vaapivideo/device: run 'vainfo --display drm --device %s' as the VDR user", renderNode.c_str());
        }
        close(drmFd);
        drmFd = -1;
        return false;
    }

    vaapi.hwDeviceRef = hwDevice;
    vaapi.drmFd = drmFd;

    if (!ProbeGpuCapabilities(renderNode)) [[unlikely]] {
        esyslog("vaapivideo/device: no usable VA-API video processing -- this GPU cannot run the plugin");
        av_buffer_unref(&vaapi.hwDeviceRef);
        close(drmFd);
        drmFd = -1;
        return false;
    }

    return true;
}

[[nodiscard]] auto cVaapiDevice::ProbeGpuCapabilities(std::string_view renderNode) -> bool {
    // std::nullopt (no render node, VADisplay or VPP entrypoint) aborts the attach. Success with every decode
    // flag false means VPP without HW decode profiles: OpenCodecWithInfo() falls back to SW decode per codec.
    auto probed = ProbeGpuCaps(renderNode);
    if (!probed) [[unlikely]] {
        return false;
    }
    vaapi.caps = std::move(*probed);
    return true;
}

namespace {

constexpr int DEVICE_HDMI_AUDIO_IDLE_POLL_MS = 50; ///< Runtime-PM poll cadence during the idle wait.
/// ResetHdmiAudio() wait for the card to power down: snd_hda_intel's usual power_save of 1 s plus the autosuspend
/// delay, with headroom. A card held by another client never gets there and is left as it is.
constexpr uint64_t DEVICE_HDMI_AUDIO_IDLE_TIMEOUT_MS = 4000;

/// Closes a stdio stream; the file is read-only, so a close error loses nothing.
struct CloseFile {
    /// Close @p file and ignore the result.
    auto operator()(std::FILE *file) const noexcept -> void { (void)std::fclose(file); }
};

/// Property id of @p name on DRM object @p objectId, or 0 when the object has no such property.
[[nodiscard]] auto FindDrmPropertyId(int fd, uint32_t objectId, uint32_t objectType, std::string_view name)
    -> uint32_t {
    const std::unique_ptr<drmModeObjectProperties, FreeDrmObjectProperties> props{
        drmModeObjectGetProperties(fd, objectId, objectType)};
    if (!props) {
        return 0;
    }
    for (uint32_t i = 0; i < props->count_props; ++i) {
        const std::unique_ptr<drmModePropertyRes, FreeDrmProperty> prop{drmModeGetProperty(fd, props->props[i])};
        if (prop && name == prop->name) {
            return prop->prop_id;
        }
    }
    return 0;
}

/// First line of a sysfs attribute, without the newline; empty when it cannot be read.
[[nodiscard]] auto ReadSysfsLine(const std::string &path) -> std::string {
    const std::unique_ptr<std::FILE, CloseFile> file{std::fopen(path.c_str(), "re")};
    if (!file) {
        return {};
    }
    std::array<char, 32> buffer{};
    if (std::fgets(buffer.data(), static_cast<int>(buffer.size()), file.get()) == nullptr) {
        return {};
    }
    std::string state{buffer.data()};
    while (!state.empty() && (state.back() == '\n' || state.back() == ' ')) {
        state.pop_back();
    }
    return state;
}

/// Runtime-PM state of the controller behind ALSA card @p card ("active", "suspended", ...); empty when sysfs has
/// none (no runtime PM, or not a device-backed card).
[[nodiscard]] auto ReadCardPowerState(int card) -> std::string {
    return ReadSysfsLine(std::format("/sys/class/sound/card{}/device/power/runtime_status", card));
}

} // namespace

auto cVaapiDevice::ResetHdmiAudio() -> void {
    // Only an HDMI card whose controller runtime-suspends can be reset; with power_save=0 the HDA codecs never
    // power down, and the wait would only add a black screen.
    const int card = ResolveHdmiAlsaCard(audioDevice);
    if (card < 0 || ReadCardPowerState(card).empty()) {
        return;
    }
    if (ReadSysfsLine("/sys/module/snd_hda_intel/parameters/power_save") == "0") {
        dsyslog("vaapivideo/device: HDMI audio reset skipped -- snd_hda_intel power_save is 0");
        return;
    }

    // Off, not just blanked: while the sink is connected, the HDMI codec's silent stream keeps the card awake.
    const uint32_t activePropId = FindDrmPropertyId(drmFd, crtcId, DRM_MODE_OBJECT_CRTC, "ACTIVE");
    AtomicRequest request;
    request.AddProperty(crtcId, activePropId, 0);
    if (activePropId == 0 || request.HasFailed()) [[unlikely]] {
        dsyslog("vaapivideo/device: HDMI audio reset skipped -- CRTC %u has no ACTIVE property", crtcId);
        return;
    }
    {
        const cMutexLock modesetLock(&HdmiModesetMutex());
        if (drmModeAtomicCommit(drmFd, request.GetHandle(), DRM_MODE_ATOMIC_ALLOW_MODESET, nullptr) != 0) [[unlikely]] {
            dsyslog("vaapivideo/device: HDMI audio reset skipped -- CRTC off failed: %s", std::strerror(errno));
            return;
        }
    }

    const cTimeMs elapsed;
    std::string state = ReadCardPowerState(card);
    while (state != "suspended" && elapsed.Elapsed() < DEVICE_HDMI_AUDIO_IDLE_TIMEOUT_MS) {
        cCondWait::SleepMs(DEVICE_HDMI_AUDIO_IDLE_POLL_MS);
        state = ReadCardPowerState(card);
    }
    if (state == "suspended") {
        isyslog("vaapivideo/device: HDMI audio reset -- card %d powered down after %llums", card,
                static_cast<unsigned long long>(elapsed.Elapsed()));
    } else {
        isyslog("vaapivideo/device: HDMI audio reset incomplete -- card %d still %s after %llums (another client holds "
                "it, or power_save is 0)",
                card, state.c_str(), static_cast<unsigned long long>(DEVICE_HDMI_AUDIO_IDLE_TIMEOUT_MS));
    }
}

[[nodiscard]] auto cVaapiDevice::SelectDrmConnector() -> bool {

    if (drmSetClientCap(drmFd, DRM_CLIENT_CAP_ATOMIC, 1) != 0) [[unlikely]] {
        esyslog("vaapivideo/device: failed to enable the DRM atomic capability");
        return false;
    }
    // Before the connector queries: without it the kernel masks DRM_MODE_FLAG_PIC_AR_* out of every mode, so
    // the anamorphic CEA SD timings look like square-pixel 1.25:1 rasters that the aspect gate drops and the
    // VPP mis-fits. ATOMIC implies this cap in every kernel so far; asking keeps the dependency visible. A
    // refusal falls back to pixel ratios.
    (void)drmSetClientCap(drmFd, DRM_CLIENT_CAP_ASPECT_RATIO, 1);
    // Adds a 3D twin of each timing the link can signal 3D on; programming one sends the HDMI 3D infoframe.
    (void)drmSetClientCap(drmFd, DRM_CLIENT_CAP_STEREO_3D, 1);

    std::unique_ptr<drmModeRes, FreeDrmResources> resources{drmModeGetResources(drmFd)};
    if (!resources) [[unlikely]] {
        esyslog("vaapivideo/device: drmModeGetResources failed: %s", std::strerror(errno));
        return false;
    }

    // Existence check only (the display queries planes itself): fail fast without plane resources.
    if (!std::unique_ptr<drmModePlaneRes, FreeDrmPlaneResources>{drmModeGetPlaneResources(drmFd)}) [[unlikely]] {
        esyslog("vaapivideo/device: drmModeGetPlaneResources failed: %s", std::strerror(errno));
        return false;
    }

    // Pass 1: cached state, no DDC. drmModeGetConnector() forces a fresh probe, 100-500 ms per disconnected
    // port and seconds on a CEC-standby sink, which adds up on boxes with 6-8 connectors.
    for (int i = 0; i < resources->count_connectors; ++i) {
        const std::unique_ptr<drmModeConnector, FreeDrmConnector> connector{
            drmModeGetConnectorCurrent(drmFd, resources->connectors[i])};
        if (TryAcceptConnector(connector.get(), false, resources.get())) {
            return true;
        }
    }

    // Pass 2, full DDC probe: cold cache (driver just loaded) or a sink that woke after the boot probe. With a
    // configured name, pre-filter on the cached connector so non-matching ones cost no probe.
    dsyslog("vaapivideo/device: no connector candidate in the cached state -- forcing an EDID probe");
    for (int i = 0; i < resources->count_connectors; ++i) {
        if (!connectorName.empty()) {
            const std::unique_ptr<drmModeConnector, FreeDrmConnector> cached{
                drmModeGetConnectorCurrent(drmFd, resources->connectors[i])};
            if (cached) {
                const char *typeName = drmModeGetConnectorTypeName(cached->connector_type);
                const auto name = std::format("{}-{}", typeName ? typeName : "Unknown", cached->connector_type_id);
                if (name != connectorName) {
                    continue;
                }
            }
        }
        const std::unique_ptr<drmModeConnector, FreeDrmConnector> connector{
            drmModeGetConnector(drmFd, resources->connectors[i])};
        if (TryAcceptConnector(connector.get(), true, resources.get())) {
            return true;
        }
    }

    if (!connectorName.empty()) {
        esyslog("vaapivideo/device: connector '%s' not found, not connected, or no idle CRTC left for it",
                connectorName.c_str());
    } else {
        esyslog("vaapivideo/device: no connected display, or no idle CRTC left for it");
    }
    return false;
}

namespace {

/// An idle CRTC for the unlit @p connector, 0 if none is left: taking one in use would turn another display off.
[[nodiscard]] auto SelectIdleCrtc(int fd, const drmModeRes &resources, const drmModeConnector &connector) -> uint32_t {
    uint32_t possibleCrtcs = 0;
    for (const uint32_t encoderId : std::span{connector.encoders, static_cast<size_t>(connector.count_encoders)}) {
        const std::unique_ptr<drmModeEncoder, FreeDrmEncoder> encoder{drmModeGetEncoder(fd, encoderId)};
        possibleCrtcs |= encoder ? encoder->possible_crtcs : 0U;
    }
    for (int i = 0; i < resources.count_crtcs; ++i) {
        if ((possibleCrtcs & (1U << i)) == 0) {
            continue;
        }
        const std::unique_ptr<drmModeCrtc, FreeDrmCrtc> crtc{drmModeGetCrtc(fd, resources.crtcs[i])};
        if (crtc && crtc->mode_valid == 0) {
            return resources.crtcs[i];
        }
    }
    return 0;
}

} // namespace

// The cached pass (allowModeFallback=false) accepts only an exact --resolution match, so a partial cached
// mode list cannot lock in PREFERRED/first before the full EDID probe finds the operator's mode.
[[nodiscard]] auto cVaapiDevice::TryAcceptConnector(drmModeConnector *connector, bool allowModeFallback,
                                                    drmModeRes *resources) -> bool {
    const auto targetWidth = vaapiConfig.display.GetWidth();
    const auto targetHeight = vaapiConfig.display.GetHeight();
    const auto targetRate = vaapiConfig.display.GetRefreshRate();

    if (!connector || connector->connection != DRM_MODE_CONNECTED || connector->count_modes == 0) {
        return false;
    }

    // Kernel-style name ("HDMI-A-1", "DP-2"): matched against -c, and latched into connectorName below.
    const char *typeName = drmModeGetConnectorTypeName(connector->connector_type);
    const auto name = std::format("{}-{}", typeName ? typeName : "Unknown", connector->connector_type_id);
    if (!connectorName.empty() && name != connectorName) {
        dsyslog("vaapivideo/device: skipping connector '%s' (want '%s')", name.c_str(), connectorName.c_str());
        return false;
    }

    // Match --resolution within its integer-Hz bucket, nearest true rate first: a connector often lists 59.94
    // AND 60.000 at one size, and drm_mode_vrefresh() rounds both to 60, so "@60" could settle on 59.94. The
    // loose tolerance IS the bucket (0.5%, enough for 59.94 and 23.976 to reach their integer neighbors);
    // ties go to a PREFERRED timing.
    const drmModeModeInfo *bestMode = nullptr;
    uint32_t bestErrorPpm = 0;
    for (int modeIdx = 0; modeIdx < connector->count_modes; ++modeIdx) {
        const auto &mode = connector->modes[modeIdx];
        if (mode.hdisplay != targetWidth || mode.vdisplay != targetHeight ||
            (mode.flags & DRM_MODE_FLAG_3D_MASK) != 0) {
            continue;
        }
        const uint32_t errorPpm = RateErrorPpm(ModeRefreshMilliHz(mode), targetRate * 1000U);
        if (errorPpm > DEVICE_DISPLAY_MODE_LOOSE_TOLERANCE_PPM) {
            continue;
        }
        const bool preferred = (mode.type & DRM_MODE_TYPE_PREFERRED) != 0;
        const bool bestPreferred = bestMode != nullptr && (bestMode->type & DRM_MODE_TYPE_PREFERRED) != 0;
        if (bestMode == nullptr || errorPpm < bestErrorPpm ||
            (errorPpm == bestErrorPpm && preferred && !bestPreferred)) {
            bestMode = &mode;
            bestErrorPpm = errorPpm;
        }
    }
    bool modeFound = bestMode != nullptr;
    if (modeFound) {
        activeMode = *bestMode;
    }
    if (!modeFound) {
        if (!allowModeFallback) {
            return false;
        }
        for (int modeIdx = 0; modeIdx < connector->count_modes; ++modeIdx) {
            if (connector->modes[modeIdx].type & DRM_MODE_TYPE_PREFERRED) {
                activeMode = connector->modes[modeIdx];
                modeFound = true;
                break;
            }
        }
        if (!modeFound) {
            activeMode = connector->modes[0];
        }
    }

    uint32_t localCrtc = 0;
    std::unique_ptr<drmModeObjectProperties, FreeDrmObjectProperties> props{
        drmModeObjectGetProperties(drmFd, connector->connector_id, DRM_MODE_OBJECT_CONNECTOR)};
    if (props) {
        for (uint32_t propIdx = 0; propIdx < props->count_props; ++propIdx) {
            std::unique_ptr<drmModePropertyRes, FreeDrmProperty> prop{drmModeGetProperty(drmFd, props->props[propIdx])};
            // The CRTC_ID property, not the legacy encoder_id walk, which can be stale on atomic drivers.
            if (prop && std::strcmp(prop->name, "CRTC_ID") == 0) {
                localCrtc = static_cast<uint32_t>(props->prop_values[propIdx]);
                break;
            }
        }
    }
    if (localCrtc == 0) {
        localCrtc = SelectIdleCrtc(drmFd, *resources, *connector);
    }
    if (localCrtc == 0) {
        return false;
    }

    crtcId = localCrtc;
    connectorId = connector->connector_id;
    // Shown by DeviceName(); DetachHardware() clears an auto-latched name so the next attach re-selects.
    if (connectorName.empty()) {
        connectorName = name;
    }

    // Keep the mode list for runtime switching: re-querying later would cost a fresh DDC probe. Under
    // displayModeMutex, as SVDRP MODE (BuildDisplayModeReport()) iterates these on its own thread.
    {
        const cMutexLock lock(&displayModeMutex);
        defaultMode = activeMode;
        connectorModes.assign(connector->modes, connector->modes + connector->count_modes);
        modeCandidates = BuildModeCandidates({connectorModes.data(), connectorModes.size()}, defaultMode);
    }

    isyslog("vaapivideo/device: display %ux%u@%.3fHz (%s, connector %u, CRTC %u)", activeMode.hdisplay,
            activeMode.vdisplay, static_cast<double>(ModeRefreshMilliHz(activeMode)) / 1000.0, name.c_str(),
            connectorId, crtcId);
    // The primary field diagnostic for mode matching, and the only record of what the filter dropped.
    dsyslog("vaapivideo/device: %zu connector modes, %zu usable for mode matching", connectorModes.size(),
            modeCandidates.size());
    for (const auto &candidate : modeCandidates) {
        dsyslog("vaapivideo/device:   mode %ux%u@%.3fHz%s%s", candidate.width, candidate.height,
                static_cast<double>(candidate.refreshMilliHz) / 1000.0, candidate.preferred ? " (preferred)" : "",
                AnamorphicLabel({connectorModes.data(), connectorModes.size()}, candidate).c_str());
    }
    return true;
}

// ============================================================================
// === DISPLAY MODE STATE (caller holds displayModeMutex) ===
// ============================================================================

auto cVaapiDevice::ApplyDisplayModePolicyLocked(StreamModeRequest request, PlaybackSource source, uint64_t nowMs)
    -> void {
    // @p request is a copy: the poll passes modeCandidate, which the disarm below clears before the log.

    // Rate limit (DEVICE_DISPLAY_MODE_INTERVAL_MIN_MS), also against a playlist of short entries. A throttled
    // switch is deferred, not dropped: armed for the cooldown boundary, replacing any older candidate.
    if (lastModeChangeMs != 0 && nowMs - lastModeChangeMs < DEVICE_DISPLAY_MODE_INTERVAL_MIN_MS) {
        ArmModeCandidateLocked(request, nowMs, lastModeChangeMs + DEVICE_DISPLAY_MODE_INTERVAL_MIN_MS);
        return;
    }

    const auto match =
        SelectDisplayMode({modeCandidates.data(), modeCandidates.size()}, request, SnapshotModePolicy(defaultMode));
    // Disarm before acting: a matcher that found nothing always will, and an armed candidate would re-run it
    // on every decode-loop tick for the rest of the session.
    DisarmModeCandidateLocked();
    if (match.index < 0) {
        return;
    }
    const drmModeModeInfo winner =
        SelectStereoTwinLocked(connectorModes.at(modeCandidates.at(static_cast<size_t>(match.index)).index));
    // Against the latest request, not the programmed mode: one in flight is on its way, and one the driver
    // rejected would be rejected again, each retry a blanking commit.
    if (IsSameOutputMode(winner, display->GetRequestedMode())) {
        // The settled case; it also closes the loop, as the rebuilt graph republishes the same format.
        return;
    }

    // With the stream, so the log tells a tracked resolution from one clamped by the configured minimum.
    isyslog("vaapivideo/device: display mode switch (%s): stream %ux%u@%.3fHz -> %s", PlaybackSourceName(source),
            request.width, request.height, static_cast<double>(request.rateMilliHz) / 1000.0, match.reason.c_str());
    display->RequestDisplayMode(winner);
    lastModeChangeMs = nowMs;
}

auto cVaapiDevice::ArmModeCandidateLocked(const StreamModeRequest &request, uint64_t nowMs, uint64_t dueMs) -> void {
    modeCandidate = request;
    modeCandidateSinceMs = nowMs;
    // The non-zero due time last: PollPendingDisplayMode()'s lock-free probe must not see it before the payload.
    modeCandidateDueMs.store(dueMs, std::memory_order_release);
}

auto cVaapiDevice::DisarmModeCandidateLocked() -> void {
    modeCandidateDueMs.store(0, std::memory_order_release);
    modeCandidate = {};
    modeCandidateSinceMs = 0;
}

auto cVaapiDevice::RestoreDefaultModeLocked(uint64_t nowMs) -> void {
    // Without this a mode installed by a *different* source stays forever: stop a 24p recording with live-TV
    // switching off, and live TV would run at 24 Hz for the session.
    DisarmModeCandidateLocked();
    modeIdleRestoreDueMs.store(0, std::memory_order_release);
    if (defaultMode.hdisplay == 0) {
        return;
    }
    // 3D switches the TV even with matching off, as a Blu-ray player does.
    const drmModeModeInfo target = SelectStereoTwinLocked(defaultMode);
    // The latest request, not the programmed mode: a stop inside an in-flight switch must still undo it.
    if (IsSameOutputMode(target, display->GetRequestedMode())) {
        return; // the overwhelmingly common case: nothing ever moved the mode
    }
    // No rate limit, unlike ApplyDisplayModePolicyLocked(): this edge-driven path has nothing armed to retry
    // it, so a throttle would drop the restore. Returning to the default is idempotent and cannot oscillate.
    isyslog("vaapivideo/device: restoring default display mode %ux%u@%.3fHz", defaultMode.hdisplay,
            defaultMode.vdisplay, static_cast<double>(ModeRefreshMilliHz(defaultMode)) / 1000.0);
    display->RequestDisplayMode(target);
    lastModeChangeMs = nowMs;
}

[[nodiscard]] auto cVaapiDevice::SelectStereoTwinLocked(const drmModeModeInfo &mode) const -> drmModeModeInfo {
    // Twins exist only where the link can signal 3D (native HDMI to a 3D sink). The kernel builds them from the
    // CEA VIC, so their picture aspect may differ from an EDID detailed timing of the same raster.
    const uint32_t wanted = mediaStereo3d.load(std::memory_order_relaxed);
    const auto twin = std::ranges::find_if(connectorModes, [&](const drmModeModeInfo &m) noexcept -> bool {
        return wanted != 0 && (m.flags & DRM_MODE_FLAG_3D_MASK) == wanted &&
               IsSameRaster(m, mode, DRM_MODE_FLAG_3D_MASK | DRM_MODE_FLAG_PIC_AR_MASK);
    });
    return twin != connectorModes.end() ? *twin : mode;
}

// ============================================================================
// === AUDIO CODEC DETECTION ===
// ============================================================================

auto cVaapiDevice::HandleAudioTrackChange(const char *reason, bool enteringDolby) -> void {
    // Resolve the track, dedup against the last (type, PID), and on a real change reset the codec and audio so
    // PlayAudio() re-detects. Both callers (SetAudioTrackDevice, SetDigitalAudioDevice) run inside
    // cDevice::SetCurrentAudioTrack() under mutexCurrentAudioTrack, which serializes the dedup state. The
    // replay track switch bypasses them; Clear() resets the codec for it.

    // In mediaplayer mode cVaapiPlayer::SetAudioTrack owns audio; this PES reset would only fight it.
    if (mediaplayerAudioActive.load(std::memory_order_acquire)) {
        dsyslog("vaapivideo/device: %s ignored -- the mediaplayer drives its own audio", reason);
        return;
    }

    eTrackType type = ttNone;
    const tTrackId *track = nullptr;
    int dolbySlots = 0;

    if (enteringDolby) {
        // GetCurrentAudioTrack() still returns the OLD track: take the unique populated dolby slot. None or
        // several give ttNone; the reset still fires and PlayAudio() re-detects. The casts stay within
        // VDR's IS_DOLBY_TRACK range (vdr/device.h).
        for (int offset = 0; offset <= ttDolbyLast - ttDolbyFirst; ++offset) {
            const auto candidateType = static_cast<eTrackType>(static_cast<int>(ttDolbyFirst) + offset);
            const tTrackId *candidate = GetTrack(candidateType);
            if (candidate == nullptr || candidate->id == 0) {
                continue;
            }
            if (++dolbySlots == 1) {
                type = candidateType;
                track = candidate;
            } else {
                type = ttNone;
                track = nullptr;
            }
        }
        // The dvd plugin selects its dolby track before the packets that register it, so that entry finds no
        // slot. A next entry finding exactly the track VDR assigned then is a re-selection: nothing changes,
        // and a reset would cut the audio mid-title. ttNone alone is no such evidence (an ambiguous entry or a
        // session reset leaves it too).
        if (dolbyEntryUnresolved && track != nullptr && type == GetCurrentAudioTrack()) {
            dolbyEntryUnresolved = false;
            lastHandledAudioTrack = type;
            lastHandledAudioPid = static_cast<uint16_t>(track->id);
            dsyslog("vaapivideo/device: %s re-selected dolby track %d (PID=%u) -- already playing", reason,
                    static_cast<int>(type), lastHandledAudioPid);
            return;
        }
    } else {
        type = GetCurrentAudioTrack();
        track = GetTrack(type);
    }

    const auto pid = static_cast<uint16_t>(track ? track->id : 0);

    // ttNone is exempt, so the ambiguous-dolby fallback always resets. pid==0 is not:
    // EnsureAudioTrack(Force=true) selects an id-less ttAudioFirst slot (vdr/device.c), a real track state.
    if (type != ttNone && type == lastHandledAudioTrack && pid == lastHandledAudioPid) {
        return; // PMT churn: VDR fires this repeatedly per channel switch
    }
    lastHandledAudioTrack = type;
    lastHandledAudioPid = pid;
    dolbyEntryUnresolved = enteringDolby && dolbySlots == 0;

    const char *kind = "unknown";
    if (IS_AUDIO_TRACK(type)) {
        kind = "audio";
    } else if (IS_DOLBY_TRACK(type) || enteringDolby) {
        kind = "dolby"; // enteringDolby covers the ambiguous-dolby fallback
    }

    // In-session switch (the stream has delivered audio): the next PES may still be the OLD PID's, completed
    // in tsToPesAudio before the PID changed, so the fresh-stream fast paths go. A hook BEFORE the first PES
    // is the stream's initial track assignment and keeps them; keying on the PES, not on a confirmed codec,
    // also covers a switch inside the detection window. It names the event too: an encrypted channel's PMT
    // retune replays the whole hook sequence, which is no "switch".
    const bool inSession = audioPesSeen.load(std::memory_order_relaxed);
    if (inSession) {
        audioFreshStart.store(false, std::memory_order_relaxed);
    }
    const char *const event = inSession ? "switched to" : "selected";

    if (track != nullptr && pid == 0) {
        // VDR's interim id-less slot (see above): the hook with the real PID follows once the PMT is in.
        dsyslog("vaapivideo/device: %s %s %s track %d (no PID yet)", reason, event, kind, static_cast<int>(type));
    } else if (track != nullptr) {
        // Only the fields the channel carries: most have no description, some no language.
        std::string detail = std::format("PID={}", pid);
        if (track->description[0] != '\0') {
            detail.insert(0, std::format("desc='{}', ", track->description));
        }
        if (track->language[0] != '\0') {
            detail.insert(0, std::format("lang={}, ", track->language));
        }
        isyslog("vaapivideo/device: %s %s %s track %d (%s)", reason, event, kind, static_cast<int>(type),
                detail.c_str());
    } else {
        // No or several populated dolby slots: the codec log on the next packet names it.
        isyslog("vaapivideo/device: %s %s %s %s track (codec re-detect on next packet)", reason, event,
                dolbySlots == 0 ? "a not yet registered" : "an ambiguous", kind);
    }
    // Dolby entry is the one hook VDR fires BEFORE assigning currentAudioTrack (device.c:1172): PlayTs() keeps
    // routing the OLD PID while this runs (Clear() below can block tens of ms on the ALSA mutex), so arm the
    // stream-id gate. After the assignment at most one stale PES exists, which 2-of-2 covers. In-session only:
    // a fresh stream has no leftovers. Stored before the reset so no PES slips through in between.
    audioAwaitDolbyUntilMs.store(enteringDolby && inSession ? cTimeMs::Now() + DEVICE_AUDIO_TRACK_SWITCH_GRACE_MS : 0,
                                 std::memory_order_relaxed);
    ResetAudioCodecState();
    ResetReplayAudioEofBaseline();
    if (audioProcessor) [[likely]] {
        audioProcessor->Clear();
    }
    if (decoder) [[likely]] {
        decoder->NotifyAudioChange();
    }
}

auto cVaapiDevice::ResetAudioCodecState() -> void {
    // The candidate too: a stale partial 2-of-2 count would let one detection confirm the previous codec.
    audioCodecId.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
    audioCodecCandidate.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
    audioCodecCandidateCount.store(0, std::memory_order_relaxed);
    // The feed thread owns the window and drops it when it sees this move, so old-PID ES never corroborates
    // new-PID ES.
    audioDetectGen.fetch_add(1, std::memory_order_relaxed);
}

// ============================================================================
// === PES TIMELINE ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::ToPesDomain(int64_t pts) const noexcept -> int64_t {
    // The mediaplayer's timeline is rebased and never wraps: masking would only break a file past 26.5 h.
    if (pts == AV_NOPTS_VALUE || mediaplayerAudioActive.load(std::memory_order_acquire)) {
        return pts;
    }
    return pts & MAX33BIT;
}

[[nodiscard]] auto cVaapiDevice::UnwrapPesPts(int64_t pts) noexcept -> int64_t {
    if (pts == AV_NOPTS_VALUE) {
        return pts;
    }
    // One reference for both streams: video runs seconds ahead of its audio in the mux, so the two cross the wrap
    // apart. CAS: a Clear() between load and store must not get the old timeline back.
    int64_t reference = pesPtsReference.load(std::memory_order_relaxed);
    while (true) {
        const int64_t unwrapped = reference == AV_NOPTS_VALUE ? pts : reference + PtsDiff(reference & MAX33BIT, pts);
        if (pesPtsReference.compare_exchange_weak(reference, unwrapped, std::memory_order_relaxed)) {
            return unwrapped;
        }
    }
}

// ============================================================================
// === REPLAY FEED ===
// ============================================================================

#if APIVERSNUM >= 30014
auto cVaapiDevice::CancelEosDrain(const char *by) noexcept -> void {
    if (const uint64_t sinceMs = eosDrainSinceMs.exchange(0, std::memory_order_relaxed);
        sinceMs != 0 && sinceMs != DEVICE_EOS_DRAIN_REPORTED) {
        tsyslog("vaapivideo/device: EOS drain canceled by %s -- depth %zu", by, GetPendingPlayoutDepth());
    }
}
#endif

[[nodiscard]] auto cVaapiDevice::HasFeedSpace(int currentSpeed) const -> bool {
    // Trick: the per-frame pacing timer keeps the feed from bursting past the display rate.
    if (currentSpeed != 0) {
        // Audio-only trick leaves the decoder queue empty; the depth check would only add packetMutex
        // traffic to the Poll() spin.
        if (!IsPlayingVideo()) {
            return decoder->IsReadyForNextTrickFrame();
        }
        return decoder->IsReadyForNextTrickFrame() && decoder->GetQueueSize() < DECODER_TRICK_QUEUE_CAPACITY;
    }
    // Still in trick mode = Play()'s exit grace: wait it out, as PlayVideo() would refuse the data.
    return !decoder->IsQueueFull() && !decoder->IsInTrickMode() &&
           (!audioProcessor || !audioProcessor->IsQueueFull(AUDIO_QUEUE_HIGHWATER));
}

auto cVaapiDevice::NoteDataAfterEosDrain() noexcept -> void {
#if APIVERSNUM >= 30014
    // A growing recording can hit EOF and resume without a Clear() (cIndexFile's catch-up wait outlasts a
    // stalled recorder). Left latched, the real EOF would skip its codec drain and lose the reorder tail.
    // Load first: this runs per PES, the store almost never.
    if (eosDrainSinceMs.load(std::memory_order_relaxed) != 0) [[unlikely]] {
        eosDrainSinceMs.store(0, std::memory_order_relaxed);
        tsyslog("vaapivideo/device: replay data after Drain() -- EOS drain re-armed");
    }
#endif
}

[[nodiscard]] auto cVaapiDevice::PlayTrickAudio(const uchar *Data, int Length) -> int {
    // Without video the decoder paces nothing: this is the only brake on cDvbPlayer's feed and the only
    // position source. Audio stays dropped (TrickSpeed() -> DropOutput).
    auto pes = ParsePes({Data, static_cast<size_t>(Length)});
    if (!pes.isAudio || pes.payloadSize == 0) [[unlikely]] {
        return Length; // nothing to pace on; swallow it so the player moves to the next frame
    }
    pes.pts = UnwrapPesPts(pes.pts); // the step distance must not span a wrap

    // On the seeking path one PES is one ~0.4 s content step, so gating these calls IS the trick speed. A
    // mode's first step has no reference and passes.
    const int64_t prevPts = trickAudioPts.load(std::memory_order_relaxed);
    if (decoder && !decoder->TakeTrickStep(pes.pts, prevPts)) {
        return 0; // hold still running: VDR parks on Poll(), which gates on the same deadline
    }
    if (pes.pts != AV_NOPTS_VALUE) {
        trickAudioPts.store(pes.pts, std::memory_order_relaxed);
    }
    return Length;
}

auto cVaapiDevice::ResetReplayAudioEofBaseline() noexcept -> void {
#if APIVERSNUM < 30014
    lastReplayAudioPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
#endif
}

// ============================================================================
// === BLACK FRAMES AND NO-VIDEO SCREENS ===
// ============================================================================

namespace {

constexpr uint8_t DEVICE_SPLASH_LUMA_BLACK = 16;  ///< NV12 TV-range black (matches SubmitBlackFrame fill).
constexpr uint8_t DEVICE_SPLASH_LUMA_WHITE = 235; ///< NV12 TV-range white for fully-covered glyph pixels.
///@{
/// Captioned still (the audio entry's now-playing screen), in percent of the output height: the picture's box,
/// then the caption below it, with room for three lines at the splash font size.
constexpr int DEVICE_STILL_CAPTION_TOP_PERCENT = 72;
constexpr int DEVICE_STILL_CAPTIONED_HEIGHT_PERCENT = 60;
constexpr int DEVICE_STILL_CAPTIONED_TOP_PERCENT = 8;
///@}
/// stillGeneration of a still not on screen (its paint failed): matches no mode generation, so the tick retries.
constexpr uint64_t DEVICE_STILL_GENERATION_DIRTY = UINT64_MAX;
/// Paints of one still per mode generation: one that keeps failing (an upload the driver refuses) is not rendered
/// again every tick; the next mode change tries again.
constexpr int DEVICE_STILL_PAINT_ATTEMPT_LIMIT = 3;

/// Bake horizontally centered caption text into the NV12 luma plane; chroma stays neutral, so glyphs render gray.
/// `'\n'` splits lines; the block starts at row @p top, or is centered vertically when @p top < 0. Safe off the
/// main thread: cFont::CreateFont() gives a font with its own FreeType state, so never cache or share one. Writes
/// only data[0].
auto DrawCenteredLuma(const AVFrame *nv12, std::string_view text, int top = -1) -> void {
    if (text.empty() || nv12 == nullptr || nv12->data[0] == nullptr) [[unlikely]] {
        return;
    }
    const int w = nv12->width;
    const int h = nv12->height;

    // Scale with output height; SD modes still need a readable floor.
    const int fontHeight = std::max(24, h / 24);
    const std::unique_ptr<cFont> font{cFont::CreateFont(Setup.FontOsd, fontHeight)};
    if (!font) [[unlikely]] {
        esyslog("vaapivideo/device: failed to create the splash font");
        return;
    }
    const int lineHeight = font->Height();
    if (lineHeight <= 0) [[unlikely]] {
        return;
    }

    // DrawText is single-line; count the lines to center the whole block.
    const auto lineCount = static_cast<int>(std::ranges::count(text, '\n')) + 1;
    int lineY = top >= 0 ? top : (h - (lineHeight * lineCount)) / 2;

    for (size_t start = 0;;) {
        const size_t nl = text.find('\n', start);
        const std::string line{text.substr(start, (nl == std::string_view::npos ? text.size() : nl) - start)};
        if (const int fullW = font->Width(line.c_str()); fullW > 0) {
            // Clip an over-long line to the frame; DrawText's Width cap ends on a whole glyph.
            const int drawW = std::min(fullW, w);
            cBitmap bm(drawW, lineHeight, 8); // 8bpp == the full 256-level antialiasing ramp
            // Pre-fill transparent, else DrawText's first Index() claims palette slot 0 for a glyph color and
            // the index-0 background inherits it.
            bm.DrawRectangle(0, 0, drawW - 1, lineHeight - 1, clrTransparent);
            font->DrawText(&bm, 0, 0, line.c_str(), clrWhite, clrTransparent, drawW);

            // startX >= 0 and startX + drawW <= w, so every dstX below is in-frame without clamping.
            const int startX = (w - drawW) / 2;
            for (int gy = 0; gy < lineHeight; ++gy) {
                const int dstY = lineY + gy;
                if (dstY < 0 || dstY >= h) { // a tall multi-line block can overflow the frame
                    continue;
                }
                uint8_t *row = nv12->data[0] + (static_cast<ptrdiff_t>(dstY) * nv12->linesize[0]);
                for (int gx = 0; gx < drawW; ++gx) {
                    // Alpha is the antialiased coverage: the luma weight.
                    const auto alpha = static_cast<uint8_t>((bm.GetColor(gx, gy) >> 24) & 0xFFU);
                    if (alpha == 0) {
                        continue;
                    }
                    row[startX + gx] =
                        static_cast<uint8_t>(DEVICE_SPLASH_LUMA_BLACK +
                                             ((alpha * (DEVICE_SPLASH_LUMA_WHITE - DEVICE_SPLASH_LUMA_BLACK)) / 255));
                }
            }
        }
        lineY += lineHeight;
        if (nl == std::string_view::npos) {
            break;
        }
        start = nl + 1;
    }
}

/// First splash line of the radio and encrypted screens: "Channel N - Name", or "Channel N" without a
/// name. Caller must hold LOCK_CHANNELS_READ.
[[nodiscard]] auto FormatChannelLine(const cChannel &channel) -> std::string {
    const char *name = channel.Name();
    return (name != nullptr && *name != '\0') ? std::format("{} {} - {}", trVDR("Channel"), channel.Number(), name)
                                              : std::format("{} {}", trVDR("Channel"), channel.Number());
}

} // namespace

[[nodiscard]] auto cVaapiDevice::BuildRadioSplashText(uint32_t &presentEventId) const -> std::string {
    // Line 1 "Channel N - Name", line 2 the present event "start-end title". Runs on the caller's thread
    // (SetPlayMode() on the main thread, PollRadioSplash() on the decoder tick); takes the list locks in
    // VDR's order (Channels before Schedules) and copies the strings out before they drop.
    presentEventId = 0;
    std::string text;
    // Live only: during replay CurrentChannel() is a stale live channel. A live-radio entry before liveMode
    // latches gets plain black; PollRadioSplash() fills the caption in once PlayAudio() latched it.
    if (!liveMode.load(std::memory_order_relaxed)) {
        return text;
    }
    LOCK_CHANNELS_READ;
    const cChannel *channel = Channels->GetByNumber(cDevice::CurrentChannel());
    if (channel == nullptr) [[unlikely]] {
        return text;
    }
    text = FormatChannelLine(*channel); // line 1, consistent with the encrypted notice

    LOCK_SCHEDULES_READ;
    if (const cSchedule *schedule = Schedules->GetSchedule(channel); schedule != nullptr) {
        if (const cEvent *present = schedule->GetPresentEvent(); present != nullptr) {
            presentEventId = present->EventID();
            if (const char *title = present->Title(); title != nullptr && *title != '\0') {
                // "11:00-12:00 Title". GetTimeString() honors the user's 12/24 h setting.
                const cString start = present->GetTimeString();
                const cString end = present->GetEndTimeString();
                text += std::format("\n{}-{} {}", *start, *end, title);
            }
        }
    }
    return text;
}

[[nodiscard]] auto cVaapiDevice::IsCurrentChannelEncrypted() -> bool {
    LOCK_CHANNELS_READ;
    const cChannel *channel = Channels->GetByNumber(cDevice::CurrentChannel());
    return channel != nullptr && channel->Ca() != 0;
}

auto cVaapiDevice::PollEncryptedNotice() -> void {
    // Every disarm below is a CAS against the deadline observed here: this decoder thread outlives play
    // modes, and a plain store could cancel a fresh re-arm by SetPlayMode(). A re-arm's deadline lies in the
    // future, so it never matches an observation found expired: the CAS claims exactly the arm it judged.
    uint64_t deadline = encryptedDeadlineMs.load(std::memory_order_relaxed);
    if (deadline == 0) {
        return;
    }
    // Any decoding stream proves the CAM descrambles this service (see ShowEncryptedNotice()): disarm now.
    if (videoCodecId.load(std::memory_order_relaxed) != AV_CODEC_ID_NONE ||
        audioCodecId.load(std::memory_order_relaxed) != AV_CODEC_ID_NONE) {
        encryptedDeadlineMs.compare_exchange_strong(deadline, 0, std::memory_order_relaxed);
        return;
    }
    if (cTimeMs::Now() < deadline) {
        return; // still inside the grace period
    }
    // Only live broadcast: a recording just fails to decode, and CurrentChannel() is stale during replay.
    if (!Transferring()) {
        encryptedDeadlineMs.compare_exchange_strong(deadline, 0, std::memory_order_relaxed);
        return;
    }
    // Claim the one-shot, then paint. Once the stream descrambles, its decoded frames replace the notice.
    if (encryptedDeadlineMs.compare_exchange_strong(deadline, 0, std::memory_order_relaxed)) {
        ShowEncryptedNotice();
    }
}

auto cVaapiDevice::PollRadioSplash() -> void {
    if (radioCheckPending.exchange(false, std::memory_order_acq_rel)) [[unlikely]] {
        if (videoCodecId.load(std::memory_order_relaxed) == AV_CODEC_ID_NONE) {
            // An encrypted channel belongs to the encrypted watchdog; a radio splash would flicker against it.
            if (IsCurrentChannelEncrypted()) {
                dsyslog("vaapivideo/device: no video on an encrypted channel -- deferring to the encrypted watchdog");
            } else {
                isyslog("vaapivideo/device: no video stream -- radio mode, showing a black frame");
                RefreshRadioSplash(/*force=*/true);
                radioSplashPoll.Set(DEVICE_RADIO_SPLASH_POLL_MS);
            }
        }
    }
    // Refresh "now playing" while the splash is up; radioSplashPoll belongs to this thread alone. Video
    // ends radio mode: the decoder then owns the scanout.
    if (radioSplashActive.load(std::memory_order_relaxed) &&
        videoCodecId.load(std::memory_order_relaxed) == AV_CODEC_ID_NONE && radioSplashPoll.TimedOut()) [[unlikely]] {
        radioSplashPoll.Set(DEVICE_RADIO_SPLASH_POLL_MS);
        RefreshRadioSplash(/*force=*/false);
    }
}

auto cVaapiDevice::RefreshRadioSplash(bool force) -> void {
    // Runs on the main thread (radio entry) and the decoder tick; shared state is atomic, and
    // SubmitBlackFrame() serializes under vaDriverMutex.
    uint32_t presentEventId = 0;
    const std::string text = BuildRadioSplashText(presentEventId);
    const uint32_t splashEventId = text.empty() ? DEVICE_RADIO_SPLASH_EVENT_EMPTY : presentEventId;
    if (force) {
        // DIRTY matches no real key, so a failed forced submit is repainted by the next poll.
        radioSplashActive.store(true, std::memory_order_relaxed);
        radioSplashEventId.store(DEVICE_RADIO_SPLASH_EVENT_DIRTY, std::memory_order_relaxed);
    } else if (splashEventId == radioSplashEventId.load(std::memory_order_relaxed)) {
        return; // nothing changed since the last paint
    }
    // The depicted key only once the frame queued, so a failed submit stays DIRTY.
    const uint64_t generation = display ? display->GetModeGeneration() : 0;
    if (SubmitBlackFrame(text)) {
        radioSplashEventId.store(splashEventId, std::memory_order_relaxed);
        radioSplashGeneration.store(generation, std::memory_order_relaxed);
    }
}

auto cVaapiDevice::ResetNoVideoMonitors() noexcept -> void {
    // One funnel, so no lifecycle path forgets a field. DIRTY makes the next radio entry repaint.
    radioBlackPending.store(false, std::memory_order_relaxed);
    radioCheckPending.store(false, std::memory_order_relaxed);
    radioSplashActive.store(false, std::memory_order_relaxed);
    radioSplashEventId.store(DEVICE_RADIO_SPLASH_EVENT_DIRTY, std::memory_order_relaxed);
    // Plain store, not CAS: a lifecycle boundary disarms WHATEVER is armed.
    encryptedDeadlineMs.store(0, std::memory_order_relaxed);
}

auto cVaapiDevice::ShowEncryptedNotice() -> void {
    // "Encrypted" means the CAM cannot descramble the channel at all. ANY decoding stream, video OR audio,
    // proves it can (a DVB service scrambles under one ECM, so clear audio means the video follows): a channel
    // whose video is a beat behind its audio (slow keyframe, CAM just primed after a handover) is not
    // encrypted. So fire only when NOTHING decodes, and never on FTA (Ca 0).
    std::string text;
    int number = 0;
    {
        LOCK_CHANNELS_READ;
        const cChannel *channel = Channels->GetByNumber(cDevice::CurrentChannel());
        if (channel == nullptr) {
            dsyslog("vaapivideo/device: encrypted watchdog -- no current channel, skipping");
            return;
        }
        number = channel->Number();
        const int vpid = channel->Vpid();
        const int caId = channel->Ca();
        if (caId == 0) {
            dsyslog("vaapivideo/device: encrypted watchdog -- channel %d is FTA (ca=0), skipping", number);
            return;
        }
        const bool decoding = videoCodecId.load(std::memory_order_relaxed) != AV_CODEC_ID_NONE ||
                              audioCodecId.load(std::memory_order_relaxed) != AV_CODEC_ID_NONE;
        if (decoding) {
            dsyslog("vaapivideo/device: encrypted watchdog -- channel %d decrypts (vpid=%d), skipping", number, vpid);
            return;
        }
        text = std::format("{}\n{}", FormatChannelLine(*channel), trVDR("encrypted"));
    }
    isyslog("vaapivideo/device: channel %d encrypted or undecodable -- showing a notice", number);
    // Stop the radio poll from repainting its splash over the notice.
    radioSplashActive.store(false, std::memory_order_relaxed);
    static_cast<void>(SubmitBlackFrame(text)); // one-shot notice; a transient submit failure just skips it
}

auto cVaapiDevice::SubmitBlackFrame(std::string_view centerText) -> bool {
    if (!display) [[unlikely]] {
        return false;
    }
    uint32_t outputWidth = 0;
    uint32_t outputHeight = 0;
    display->GetOutputGeometry(outputWidth, outputHeight);
    const auto w = static_cast<int>(outputWidth);
    const auto h = static_cast<int>(outputHeight);
    const auto canvas = AllocBlackCanvas(w, h, AV_PIX_FMT_NV12); // nullptr before a mode is set
    if (!canvas) [[unlikely]] {
        return false;
    }
    DrawCenteredLuma(canvas.get(), centerText);
    const bool queued = SubmitSoftwareFrame(canvas.get(), HdrStreamInfo{});
    // One log line per submission.
    std::string logCaption;
    logCaption.reserve(centerText.size());
    for (const char c : centerText) {
        if (c == '\n' || c == '\r' || c == '\t' || c == ' ') {
            if (!logCaption.empty() && logCaption.back() != ' ') {
                logCaption += ' ';
            }
        } else {
            logCaption += c;
        }
    }
    while (!logCaption.empty() && logCaption.back() == ' ') {
        logCaption.pop_back();
    }
    const std::string captionLabel = logCaption.empty() ? std::string{} : std::format(" caption='{}'", logCaption);
    dsyslog("vaapivideo/device: black frame %dx%d%s %s", w, h, captionLabel.c_str(), queued ? "queued" : "not queued");
    return queued;
}

auto cVaapiDevice::SubmitSoftwareFrame(const AVFrame *swFrame, const HdrStreamInfo &hdr) -> bool {
    // Straight to the display with a one-shot hw_frames_ctx: these paths run before or without the decoder's
    // frame pool.
    if (!display || !vaapi.hwDeviceRef || swFrame == nullptr) [[unlikely]] {
        return false;
    }

    const std::unique_ptr<AVBufferRef, FreeAVBufferRef> framesRef{av_hwframe_ctx_alloc(vaapi.hwDeviceRef)};
    if (!framesRef) [[unlikely]] {
        esyslog("vaapivideo/device: av_hwframe_ctx_alloc failed for the still frame");
        return false;
    }
    auto *ctx = HwFramesContextOf(framesRef.get());
    ctx->format = AV_PIX_FMT_VAAPI;
    ctx->sw_format = static_cast<AVPixelFormat>(swFrame->format);
    ctx->width = swFrame->width;
    ctx->height = swFrame->height;
    ctx->initial_pool_size = 1;

    std::unique_ptr<AVFrame, FreeAVFrame> hwFrame{av_frame_alloc()};
    if (!hwFrame) [[unlikely]] {
        esyslog("vaapivideo/device: av_frame_alloc failed for the still frame");
        return false;
    }

    // vaDriverMutex: surface creation and the upload are VA calls, and one VADisplay may not be driven from two
    // threads at once (the display and the decoder's VPP share it). Released before SubmitFrame(): the display
    // thread needs it to drain the queue.
    {
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        if (av_hwframe_ctx_init(framesRef.get()) < 0) [[unlikely]] {
            esyslog("vaapivideo/device: av_hwframe_ctx_init failed for the still frame");
            return false;
        }
        if (av_hwframe_get_buffer(framesRef.get(), hwFrame.get(), 0) < 0) [[unlikely]] {
            esyslog("vaapivideo/device: av_hwframe_get_buffer failed for the still frame");
            return false;
        }
        if (av_hwframe_transfer_data(hwFrame.get(), swFrame, 0) < 0) [[unlikely]] {
            esyslog("vaapivideo/device: av_hwframe_transfer_data failed for the still frame");
            return false;
        }
    }

    // Through the normal display path, so modeset and plane state behave as for a real frame.
    auto frame = std::make_unique<VaapiFrame>();
    frame->avFrame = hwFrame.release();
    frame->synthetic = true; // not the stream's first picture: the display keeps its start trace armed
    // FFmpeg VAAPI ABI: data[3] carries the VASurfaceID as pointer bits, not an address.
    frame->vaSurfaceId = static_cast<VASurfaceID>(std::bit_cast<uintptr_t>(frame->avFrame->data[3]));
    // Staged now that a frame is ready: this bypasses the decoder's staging, and a connector left in another HDR
    // state would misread the samples. The display applies it atomically with this frame.
    display->SetHdrOutputState(hdr);
    return display->SubmitFrame(std::move(frame), 100);
}

// ============================================================================
// === STILL PICTURES ===
// ============================================================================

auto cVaapiDevice::ClearStill() -> void {
    const cMutexLock lock(&stillMutex);
    stillHeld.store(false, std::memory_order_release);
    stillImage.reset();
    stillCaption.clear();
}

[[nodiscard]] auto cVaapiDevice::IsHdrStillOutputAllowed(StreamHdrKind kind) const noexcept -> bool {
    // The decoder's gate (cVaapiDecoder::ShouldUseHdrPassthrough) minus its VPP requirement: a still is uploaded as
    // P010, the VPP never sees it.
    if (kind == StreamHdrKind::Sdr || !display) {
        return false;
    }
    switch (vaapiConfig.hdrMode.load(std::memory_order_relaxed)) {
        case HdrMode::Off:
            return false;
        case HdrMode::On:
            return display->CanDriveHdrPlane();
        case HdrMode::Auto:
            break;
    }
    return display->SupportsHdrPassthrough(kind);
}

[[nodiscard]] auto cVaapiDevice::PaintHeldStillLocked() -> bool {
    if (!IsHardwareReady() || !display) [[unlikely]] {
        return false;
    }
    // Generation first: a mode change landing during the render is caught by the next tick.
    const uint64_t generation = display->GetModeGeneration();
    uint32_t outputWidth = 0;
    uint32_t outputHeight = 0;
    display->GetOutputGeometry(outputWidth, outputHeight);
    const auto w = static_cast<int>(outputWidth);
    const auto h = static_cast<int>(outputHeight);
    if (w <= 0 || h <= 0) [[unlikely]] {
        return false;
    }
    if (generation != stillPaintAttemptGeneration) {
        stillPaintAttemptGeneration = generation;
        stillPaintAttempts = 0;
    }
    ++stillPaintAttempts;
    const StillImage *image = stillImage.get();
    const bool hasCaption = !stillCaption.empty();
    // A caption is luma-only NV12 text, so a captioned still is SDR.
    const bool hdrOutput = image != nullptr && !hasCaption && IsHdrStillOutputAllowed(image->hdr.kind);
    // Captioned (the audio entry's now-playing screen): the picture in the upper part, the lines below it.
    cRect box{0, 0, w, h};
    int captionTop = -1;
    if (hasCaption && image != nullptr) {
        box =
            cRect{0, h * DEVICE_STILL_CAPTIONED_TOP_PERCENT / 100, w, h * DEVICE_STILL_CAPTIONED_HEIGHT_PERCENT / 100};
        captionTop = h * DEVICE_STILL_CAPTION_TOP_PERCENT / 100;
    }
    const auto canvas = RenderStillCanvas(
        image,
        {.box = box, .hdrOutput = hdrOutput, .height = h, .pixelAspect = display->GetOutputPixelAspect(), .width = w});
    if (!canvas) {
        stillGeneration.store(DEVICE_STILL_GENERATION_DIRTY, std::memory_order_release);
        return false;
    }
    DrawCenteredLuma(canvas.get(), stillCaption, captionTop);
    const bool queued = SubmitSoftwareFrame(canvas.get(), hdrOutput ? image->hdr : HdrStreamInfo{});
    // A failed submit stays dirty, so the next tick retries it.
    stillGeneration.store(queued ? generation : DEVICE_STILL_GENERATION_DIRTY, std::memory_order_release);
    dsyslog("vaapivideo/device: still %dx%d%s%s %s", w, h, image != nullptr ? "" : " (caption only)",
            hdrOutput ? (image->hdr.kind == StreamHdrKind::Hlg ? " HLG" : " PQ") : "",
            queued ? "queued" : "not queued -- retried on the next tick");
    return queued;
}

auto cVaapiDevice::PollHeldStill() -> void {
    // Decoder tick. A mode change drops the framebuffers in scanout, and nothing else repaints a still: the
    // decoder has no stream to rebuild from.
    if (!display) [[unlikely]] {
        return;
    }
    const uint64_t generation = display->GetModeGeneration();
    if (stillHeld.load(std::memory_order_acquire) && stillGeneration.load(std::memory_order_acquire) != generation) {
        const cMutexLock lock(&stillMutex);
        if (stillHeld.load(std::memory_order_acquire) &&
            (stillPaintAttempts < DEVICE_STILL_PAINT_ATTEMPT_LIMIT || stillPaintAttemptGeneration != generation)) {
            (void)PaintHeldStillLocked();
        }
    }
    // The radio splash likewise: the idle restore to the default mode would leave it black.
    if (radioSplashActive.load(std::memory_order_relaxed) &&
        videoCodecId.load(std::memory_order_relaxed) == AV_CODEC_ID_NONE &&
        radioSplashGeneration.load(std::memory_order_relaxed) != generation) [[unlikely]] {
        RefreshRadioSplash(/*force=*/true);
    }
}

auto cVaapiDevice::PresentStill(std::shared_ptr<const StillImage> image, std::string caption) -> bool {
    const cMutexLock lock(&stillMutex);
    stillImage = std::move(image);
    stillCaption = std::move(caption);
    stillPaintAttempts = 0;
    stillHeld.store(true, std::memory_order_release);
    return PaintHeldStillLocked();
}

auto cVaapiDevice::RepaintHeldStill() -> void {
    const cMutexLock lock(&stillMutex);
    if (stillHeld.load(std::memory_order_acquire)) {
        stillPaintAttempts = 0;
        stillGeneration.store(DEVICE_STILL_GENERATION_DIRTY, std::memory_order_release);
    }
}

// ============================================================================
// === STREAM-START TRACE ===
// ============================================================================

auto cVaapiDevice::ArmStartTrace(uint64_t epochMs, bool withDisplay) -> void {
    if (!IsTraceEnabled()) {
        return;
    }
    // One epoch for every component, so the "+N ms" figures line up. Re-arming an undrained trace (a zap
    // mid-startup) is deliberate: leftover milestones would report against a dead epoch.
    traceVideoPesCount.store(0, std::memory_order_relaxed);
    startTrace.Arm(epochMs, TRACE_DEVICE_ALL);
    if (decoder) [[likely]] {
        decoder->ArmStartTrace(epochMs);
    }
    if (audioProcessor) [[likely]] {
        audioProcessor->ArmStartTrace(epochMs);
    }
    if (display && withDisplay) [[likely]] {
        display->ArmStartTrace(epochMs);
    }
}

auto cVaapiDevice::DisarmStartTrace() noexcept -> void {
    startTrace.Disarm();
    if (decoder) [[likely]] {
        decoder->DisarmStartTrace();
    }
    if (audioProcessor) [[likely]] {
        audioProcessor->DisarmStartTrace();
    }
    if (display) [[likely]] {
        display->DisarmStartTrace();
    }
}
