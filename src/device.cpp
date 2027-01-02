// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file device.cpp
 * @brief cDevice subclass: PES routing, codec detection, audio-track plumbing, lifecycle.
 *
 * VDR's main thread calls Clear(), SetPlayMode(), TrickSpeed(), Freeze(), the audio-track hooks and the OSD queries;
 * the receiver or dvbplayer thread calls PlayVideo(), PlayAudio(), Poll() and Flush().
 *
 * Subsystem lifetime follows attachState: AttachHardware() claims it by CAS, DetachHardware() parks it at 1 during
 * teardown. The decoder thread holds raw pointers to display and audioProcessor, the PIP and Hyperion threads one to
 * display, so DestroySubsystems() goes pip, hyperion, decoder, display, audioProcessor.
 */

#include "device.h"
#include "audio.h"
#include "caps.h"
#include "common.h"
#include "config.h"
#include "decoder.h"
#include "display.h"
#include "filter.h"
#include "hyperion.h"
#include "image.h"
#include "mediaplayer.h"
#include "osd.h"
#include "pes.h"
#include "pip.h"
#include "stream.h"
#include "subtitle.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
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

/// Fallback ES window for DetectAudioCodec(), sized for AAC-LATM: its AudioMuxElements span PES boundaries, so the LOAS
/// sync chains only across payloads (~2 frames, ~1 KB). Other codecs must resolve on one payload: the front-erase lands
/// mid-frame, and 2 KB cannot hold two AC-3 frames.
constexpr size_t DEVICE_AUDIO_DETECT_BYTES = 2048;
/// Grace after a channel switch before a stream that never decodes gets the encrypted notice; also the radio
/// black-frame delay, so the two watchdogs cannot drift apart.
constexpr int DEVICE_ENCRYPTED_DELAY_MS = 3000;
#if APIVERSNUM >= 30014
/// eosDrainSinceMs once the drain has been reported: still latched against a second RequestEosDrain(), but not pending.
constexpr uint64_t DEVICE_EOS_DRAIN_REPORTED = std::numeric_limits<uint64_t>::max();
#endif
/// Decoded-reserve depth that holds the mediaplayer demux back while the audio clock is NOPTS (see
/// IsMediaplayerFeedFull()); the only gate a video-only stream has. 3/4 of the cap, to engage before the drop-oldest
/// guard, which never throttles.
constexpr size_t DEVICE_FEED_RESERVE_FRAMES = (DECODER_RESERVE_CAPACITY * 3) / 4;
static_assert(DEVICE_FEED_RESERVE_FRAMES < DECODER_RESERVE_CAPACITY,
              "mediaplayer backpressure must engage below the reserve cap");
/// radioSplashEventId sentinels, outside the 16-bit DVB event ids. EMPTY: a blank frame is queued (distinct from event
/// 0, so a caption still repaints it). DIRTY: repaint on the next poll, which also retries a failed forced submit.
///@{
constexpr uint32_t DEVICE_SPLASH_EVENT_EMPTY = std::numeric_limits<uint32_t>::max();
constexpr uint32_t DEVICE_SPLASH_EVENT_DIRTY = DEVICE_SPLASH_EVENT_EMPTY - 1;
///@}
/// How often the decoder tick re-checks the present EPG event under a radio splash; rare, to spare the Schedules lock.
constexpr int DEVICE_SPLASH_POLL_MS = 2000;
/// How long PlayAudio() may drop non-private_stream_1 PES after a dolby-entry track switch before it accepts whatever
/// the mux delivers; over two PES periods (AC-3 ~32 ms, MPEG audio up to ~192 ms).
constexpr uint64_t DEVICE_TRACK_SWITCH_GRACE_MS = 500;
/// Smallest total length of a non-final PES chunk VDR's cTsToPes makes of an oversized picture (remux.c GetPes():
/// MAXPESLENGTH plus the 6-byte header; a continuation adds 3 bytes). The TOTAL length, as the payload also shrinks by
/// the variable extension header. A final slice of 65526..65529 bytes merely loses the early release.
constexpr int VDR_PES_CHUNK_BYTES = 0xFFF0 + 6;

// --- Display mode ---
/// Tier-A rate tolerance (0.02%): rounding noise only, so 59.94 and 60 stay distinct.
constexpr uint32_t DEVICE_MODE_EXACT_PPM = 200;
/// No format published for this long after a stop: hand the output back to the default, as playback may end in a source
/// that never decodes (radio, scrambled, no free tuner).
constexpr uint64_t DEVICE_MODE_IDLE_RESTORE_MS = 5000;
/// Minimum gap between two applied changes, as each modeset costs an HDMI link retrain (~0.5-1 s of black).
constexpr uint64_t DEVICE_MODE_INTERVAL_MIN_MS = 3000;
/// Tier-B rate tolerance (0.5%), used only when tier A finds nothing: 59.94 content on a 60 Hz-only panel.
constexpr uint32_t DEVICE_MODE_LOOSE_PPM = 5000;
constexpr uint32_t DEVICE_MODE_RATE_MULTIPLE_MAX = 8; ///< Highest k considered in the k*source refresh search
/// How long an observed format must hold before it may drive a modeset: formats churn while a live tuner settles.
constexpr uint64_t DEVICE_MODE_STABLE_MS = 1500;

// --- Stream-start trace ---
// Milestones of cVaapiDevice::startTrace.
constexpr uint32_t TRACE_AUDIO_PES = 1U << 0;   ///< First audio PES reached PlayAudio()
constexpr uint32_t TRACE_AUDIO_CODEC = 1U << 1; ///< Audio codec confirmed and opened
constexpr uint32_t TRACE_VIDEO_PES = 1U << 2;   ///< First video PES reached PlayVideo()
constexpr uint32_t TRACE_VIDEO_KEY = 1U << 3;   ///< First keyframe PES, the first one the codec detector accepts
constexpr uint32_t TRACE_VIDEO_CODEC = 1U << 4; ///< Video codec opened; the decoder takes over from here
/// All milestones a switch arms.
constexpr uint32_t TRACE_DEVICE_ALL =
    TRACE_AUDIO_PES | TRACE_AUDIO_CODEC | TRACE_VIDEO_PES | TRACE_VIDEO_KEY | TRACE_VIDEO_CODEC;

} // namespace

// ============================================================================
// === DISPLAY MODE MATCHING ===
// ============================================================================

namespace {

/// Outcome of SelectDisplayMode().
struct DisplayModeMatch {
    int index{-1};      ///< Candidate index; < 0: no usable candidate, keep the current mode
    std::string reason; ///< One-line explanation for the log and SVDRP MODE
};

/// Snapshot of the mode-switching policy, one per evaluation, so none sees a half-applied setup change.
struct DisplayModePolicy {
    uint32_t defaultHeight{};         ///< Height of the fallback mode, the `--resolution` one
    uint32_t defaultRefreshMilliHz{}; ///< Refresh of the fallback mode
    uint32_t defaultWidth{};          ///< Width of the fallback mode
    bool matchRefresh{};              ///< Track the source frame rate
    bool matchResolution{};           ///< Track the source coded size
    uint32_t maxRefreshMilliHz{};     ///< Ceiling for the k*source search (k==1 may exceed it)
    uint32_t minHeight{};             ///< Floor for the resolution search
};

/// Timing identity, stricter than IsSameOutputMode(): a CEA and a DMT 1080p60 differ. Compares every programmed field,
/// as equal totals can still split into a different porch/sync, but not type/name/vrefresh.
[[nodiscard]] auto IsSameRaster(const drmModeModeInfo &a, const drmModeModeInfo &b, uint32_t ignoredFlags = 0) noexcept
    -> bool {
    return a.clock == b.clock && a.hdisplay == b.hdisplay && a.hsync_start == b.hsync_start &&
           a.hsync_end == b.hsync_end && a.htotal == b.htotal && a.hskew == b.hskew && a.vdisplay == b.vdisplay &&
           a.vsync_start == b.vsync_start && a.vsync_end == b.vsync_end && a.vtotal == b.vtotal && a.vscan == b.vscan &&
           (a.flags & ~ignoredFlags) == (b.flags & ~ignoredFlags);
}

/// Digest a connector's raw mode list into the matchable subset.
///
/// Drops interlaced modes, 3D twins, picture aspects more than 2% off @p defaultMode's (a stray 4:3 timing would
/// stretch the picture), CEA/DMT duplicates and pixel-repetition rasters such as 1440x576.
[[nodiscard]] auto BuildModeCandidates(std::span<const drmModeModeInfo> modes, const drmModeModeInfo &defaultMode)
    -> std::vector<DisplayModeCandidate> {
    std::vector<DisplayModeCandidate> candidates;
    candidates.reserve(modes.size());

    // Aspect gate against stray 4:3 timings. On the PICTURE aspect: a hdisplay/vdisplay test rejects every anamorphic
    // SD mode on a 16:9 panel, making the 576p minimum act like 720p.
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
        // The VPP emits progressive frames, and scanout has no field interleaving. 3D twins: SelectStereoTwinLocked().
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

    // Second pass: one candidate per distinct output. A connector often lists 1920x1080@60 twice (CEA and DMT rasters),
    // and IsSameOutputMode() calls the default mode's twin "already there", so ResetDisplayModeLocked() would never
    // restore the sink's own timing. Keep the default raster, else a PREFERRED one, else the first.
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

    // Third pass: drop the CEA pixel-repetition rasters (1440x576 is 720x576 with each pixel sent twice), the same
    // picture at 2x/4x the pixel clock. Redundant means another candidate shares height, rate and EXACT picture aspect
    // at an integer fraction of the width; the exact aspect keeps 1360x768 and 1366x768 apart.
    const auto aspectOf = [modes](const DisplayModeCandidate &candidate) noexcept -> AspectRatio {
        return ModePictureAspectRatio(*std::next(modes.begin(), candidate.index));
    };
    // The default mode is exempt: with --resolution 1440x576 the refresh stage would find nothing at its fallback size.
    const uint32_t defaultRefreshMilliHz = ModeRefreshMilliHz(defaultMode);
    const auto isDefaultMode = [&](const DisplayModeCandidate &candidate) noexcept -> bool {
        return candidate.width == defaultMode.hdisplay && candidate.height == defaultMode.vdisplay &&
               candidate.refreshMilliHz == defaultRefreshMilliHz;
    };
    std::vector<DisplayModeCandidate> distinct;
    distinct.reserve(candidates.size());
    // A separate vector: erasing in place would show the predicate moved-from candidates.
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

/// Label of a PlaybackSource for the log and SVDRP MODE.
[[nodiscard]] constexpr auto PlaybackSourceName(PlaybackSource source) noexcept -> const char * {
    switch (source) {
        case PlaybackSource::LiveTv:
            return "live";
        case PlaybackSource::Replay:
            return "replay";
        case PlaybackSource::Mediaplayer:
            return "mediaplayer";
    }
    return "?"; // unreachable for a valid value; silences the control-reaches-end warning
}

/// Relative difference between two rates in parts per million; UINT32_MAX for a target of 0.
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
/// Two tiers over k = 1..DEVICE_MODE_RATE_MULTIPLE_MAX: tier A absorbs rounding only, so a genuine 59.94 mode wins over
/// 60; tier B is the 0.5% net for a panel with only one of them. Within a tier the HIGHEST k at or below the cap wins.
[[nodiscard]] auto SelectTargetRefresh(std::span<const DisplayModeCandidate> candidates, uint32_t targetWidth,
                                       uint32_t targetHeight, const StreamModeRequest &request,
                                       const DisplayModePolicy &policy) -> DisplayModeMatch {
    const auto atTargetSize = [&](const DisplayModeCandidate &candidate) noexcept -> bool {
        return candidate.width == targetWidth && candidate.height == targetHeight;
    };
    // Winners stay pointers into the span, so every access dereferences an in-range element.
    const auto indexOf = [&](const DisplayModeCandidate *candidate) noexcept -> int {
        return static_cast<int>(candidate - candidates.data());
    };
    // "<mode picked> (<why>)". The source is left out: SVDRP MODE and the syslog line print it next to the decision.
    const auto describe = [](std::string_view why, const DisplayModeCandidate &candidate) -> std::string {
        return std::format("{}x{}@{:.3f}Hz ({})", candidate.width, candidate.height,
                           static_cast<double>(candidate.refreshMilliHz) / 1000.0, why);
    };

    // Fallback order: the configured rate, the fastest within the cap, PREFERRED, the first.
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
            if (exactDefault == nullptr &&
                RateErrorPpm(candidate.refreshMilliHz, policy.defaultRefreshMilliHz) <= DEVICE_MODE_EXACT_PPM) {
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

    for (const uint32_t tolerancePpm : {DEVICE_MODE_EXACT_PPM, DEVICE_MODE_LOOSE_PPM}) {
        const DisplayModeCandidate *best = nullptr;
        uint32_t bestK = 0;
        uint32_t bestErrorPpm = UINT32_MAX;
        for (uint32_t k = 1; k <= DEVICE_MODE_RATE_MULTIPLE_MAX; ++k) {
            const uint64_t target = static_cast<uint64_t>(request.rateMilliHz) * k;
            if (target > UINT32_MAX) {
                break;
            }
            // k==1 stays eligible above the cap: a 120 fps source would otherwise have no honest option.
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
                // Higher k first, then the closest rate, then the faster mode.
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
                        describe(std::format("{} x{}, {} ppm", tolerancePpm == DEVICE_MODE_EXACT_PPM ? "exact" : "near",
                                             bestK, bestErrorPpm),
                                 *best)};
        }
    }

    return pickFallback(std::format("no multiple of {:.3f}Hz available", //
                                    static_cast<double>(request.rateMilliHz) / 1000.0));
}

/// Resolution stage: the (width, height) of the smallest candidate that covers the coded frame, so the picture maps 1:1
/// and the sink upscales, but never below policy.minHeight.
[[nodiscard]] auto SelectTargetResolution(std::span<const DisplayModeCandidate> candidates,
                                          const StreamModeRequest &request, const DisplayModePolicy &policy)
    -> std::pair<uint32_t, uint32_t> {
    const std::pair<uint32_t, uint32_t> fallback{policy.defaultWidth, policy.defaultHeight};
    if (!policy.matchResolution) {
        return fallback;
    }

    bool hasFit = false;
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
        if (!hasFit || area < bestArea) {
            hasFit = true;
            bestArea = area;
            best = {candidate.width, candidate.height};
        }
    }

    if (hasFit) {
        return best;
    }
    if (largestArea > 0) {
        return largest; // stream exceeds the panel: the VPP downscales
    }
    return fallback; // minHeight excluded everything
}

/// Pick the connector mode that best serves @p request under @p policy.
///
/// Resolution first: the smallest candidate that covers the coded size, never below policy.minHeight (the panel's
/// native height pins the resolution). Then the HIGHEST integer multiple k*source at or below policy.maxRefreshMilliHz
/// (k==1 may exceed it), exactly or else within 0.5%: 25p lands on 50 Hz, 24p stays at 24 unless the panel offers 48.
[[nodiscard]] auto SelectDisplayMode(std::span<const DisplayModeCandidate> candidates, const StreamModeRequest &request,
                                     const DisplayModePolicy &policy) -> DisplayModeMatch {
    if (candidates.empty()) [[unlikely]] {
        return {.index = -1, .reason = "no usable connector modes"};
    }
    const auto [targetWidth, targetHeight] = SelectTargetResolution(candidates, request, policy);
    return SelectTargetRefresh(candidates, targetWidth, targetHeight, request, policy);
}

} // namespace

// ============================================================================
// === DRM DEVICES ===
// ============================================================================

cDrmDevices::~cDrmDevices() noexcept {
    if (!deviceList.empty()) {
        drmFreeDevices(deviceList.data(), static_cast<int>(deviceList.size()));
    }
}

// ============================================================================
// === ENUMERATION ===
// ============================================================================

[[nodiscard]] auto cDrmDevices::begin() -> std::vector<drmDevicePtr>::iterator { return deviceList.begin(); }

[[nodiscard]] auto cDrmDevices::end() -> std::vector<drmDevicePtr>::iterator { return deviceList.end(); }

[[nodiscard]] auto cDrmDevices::Enumerate() -> bool {
    // Free the previous enumeration's per-entry refs before reuse.
    if (!deviceList.empty()) {
        drmFreeDevices(deviceList.data(), static_cast<int>(deviceList.size()));
        deviceList.clear();
    }

    deviceList.resize(64); // real systems have 1-4 nodes
    const int result = drmGetDevices2(0, deviceList.data(), static_cast<int>(deviceList.size()));

    if (result > 0) {
        deviceList.resize(static_cast<size_t>(result));
    } else {
        if (result < 0) {
            esyslog("vaapivideo/device: drmGetDevices2 failed: %s", std::strerror(-result));
        }
        deviceList.clear();
    }
    return HasDevices();
}

[[nodiscard]] auto cDrmDevices::HasDevices() const noexcept -> bool { return !deviceList.empty(); }

// ============================================================================
// === VAAPI DEVICE ===
// ============================================================================

namespace {

/// VDR attaches a launched player only from its main loop, and cTransfer::Receive() discards the TS until then. That
/// pass comes late: after a key zap the skin draws the channel display first (signal bars block in FE_GET_PROPERTY),
/// else the loop sleeps in cRemote::Get(1000). ChannelSwitch() fires inside SetChannel(), right after
/// cControl::Launch(); attaching there makes the main loop's Attach() a no-op. VDR's own lock order: mutexChannel,
/// cControl.
class cVaapiStatusListener : public cStatus {
  public:
    explicit cVaapiStatusListener(const cVaapiDevice *ownerArg) : owner(ownerArg) {} ///< Joins VDR's cStatus list
    ~cVaapiStatusListener() noexcept override = default;                             ///< cStatus unregisters it
    ///@{
    cVaapiStatusListener(const cVaapiStatusListener &) = delete; ///< Listed by address in cStatus: no copies, no moves
    cVaapiStatusListener(cVaapiStatusListener &&) noexcept = delete;
    auto operator=(const cVaapiStatusListener &) -> cVaapiStatusListener & = delete;
    auto operator=(cVaapiStatusListener &&) noexcept -> cVaapiStatusListener & = delete;
    ///@}

  protected:
    /// New PIDs or CA data, which a pay channel gets only with its first tune after a start. VDR itself retunes live TV
    /// and recordings, but not the picture-in-picture window.
    auto ChannelChange(const cChannel *channel) -> void override { owner->GetPip().Retune(*channel); }
    /// Attaches the transfer player that a live switch on the owner, as primary device, has launched.
    auto ChannelSwitch(const cDevice *device, int channelNumber, bool liveView) -> void override;

  private:
    const cVaapiDevice *owner; ///< Switches reported for any other device are ignored
};

auto cVaapiStatusListener::ChannelSwitch(const cDevice *device, const int channelNumber, const bool liveView) -> void {
    // Number 0 reports the start of a switch, before anything is launched. A detached device is left to the main loop.
    if (channelNumber == 0 || !liveView || device != owner || device != cDevice::PrimaryDevice() ||
        !owner->IsHardwareReady()) {
        return;
    }
    // Held across Attach() (recursive), so the control attached is the one checked. By type, not identity: the main
    // loop would attach a newer transfer control next anyway.
    cMutexLock controlLock;
    if (!dynamic_cast<cTransferControl *>(cControl::Control(controlLock, /*Hidden=*/true))) {
        return;
    }
    dsyslog("vaapivideo/device: attaching the transfer player of channel %d at the switch -- thread=%s", channelNumber,
            cThread::IsMainThread() != 0 ? "main" : "switching");
    cControl::Attach();
}

} // namespace

cVaapiDevice::cVaapiDevice()
    : pip(std::make_unique<cVaapiPip>()), spuDecoder(std::make_unique<cVaapiSpuDecoder>(*this)),
      statusListener(std::make_unique<cVaapiStatusListener>(this)) {
    SetDescription("VAAPI Video Device");
    SetVideoFormat(true);
}

cVaapiDevice::~cVaapiDevice() noexcept {
    // First, so no later SetChannel() attaches into a half-destroyed device. Removal does not wait for a running
    // callback, but SVDRP is stopped before the devices.
    statusListener.reset();

    // CheckDecoder=false: after Detach() the HasDecoder() gate would report this device as non-primary.
    dsyslog("vaapivideo/device: shutting down");

    // Demote before the teardown, so VDR routes no PlayVideo/OSD calls into it.
    if (IsPrimaryDevice(/*CheckDecoder=*/false)) {
        cDevice::MakePrimaryDevice(false);
    }

    DetachAllReceivers();

    // The OSD provider outlives this device (VDR frees it in cOsdProvider::Shutdown()): sever its display pointer.
    if (auto *vaapiProvider = cVaapiOsdProvider::GetInstance()) {
        vaapiProvider->DetachDisplay();
    }

    if (audioProcessor || decoder || display) {
        DestroySubsystems();
    }

    CloseHardware();

    dsyslog("vaapivideo/device: shut down");
}

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::Attach() -> bool {
    if (drmPath.empty()) [[unlikely]] {
        esyslog("vaapivideo/device: cannot attach -- Initialize() has not run yet");
        return false;
    }
    // Not connectorName alone: a failed attach leaves the one it had picked, and this attach picks anew.
    dsyslog("vaapivideo/device: attaching -- drm='%s' audio='%s' connector='%s'", drmPath.c_str(), audioDevice.c_str(),
            connectorUserSupplied ? connectorName.c_str() : "auto");

    if (!AttachHardware()) [[unlikely]] {
        return false;
    }

    // As in MakePrimaryDevice(), which a detached primary ran before the display existed.
    if (IsPrimaryDevice()) {
        if (auto *provider = cVaapiOsdProvider::GetInstance()) {
            provider->AttachDisplay(display.get());
        } else {
            cVaapiOsdProvider::Register(display.get());
        }
    }

    return true;
}

namespace {

// --- VT helpers ---
// Startup and ATTA bring VDR's VT (stdin) to the foreground, so the kernel delivers keypresses to VDR's KBD and logind
// revokes the DRM master of the previously active session. DETA yields to tty1, so the user lands on getty. Needs the
// systemd drop-in (TTYPath=, CAP_SYS_TTY_CONFIG; see README). The VT ioctls work on any VT fd: STDIN_FILENO, unlike
// /dev/tty0, needs no udev rule.

constexpr int DEVICE_DRM_MASTER_POLL_MS = 50; ///< Reopen cadence while another master is still there
/// OpenDrmAsMaster() retry window: logind revokes the other session's master asynchronously after the VT switch.
constexpr int DEVICE_DRM_MASTER_TIMEOUT_MS = 1500;
/// Cap on the wait for VT activation, as a VT_PROCESS-mode owner may never release.
constexpr int DEVICE_VT_SWITCH_TIMEOUT_MS = 1500;

std::atomic<bool> vtDenialLogged{false}; ///< VT_ACTIVATE denial logged at INFO once; repeats go to debug
std::atomic<bool> noVtLogged{false};     ///< "stdin is not a VT" logged once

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
        return true; // already foreground: skip an ioctl whose CAP_SYS_TTY_CONFIG may be missing
    }
    if (ioctl(STDIN_FILENO, VT_ACTIVATE, vt) != 0) {
        const int error = errno;
        if (bool expected = false; vtDenialLogged.compare_exchange_strong(expected, true)) {
            isyslog("vaapivideo/device: VT_ACTIVATE(%d) failed: %s -- no VT auto-management, switch with Ctrl+Alt+F<n> "
                    "(README 'Console and keyboard integration')",
                    vt, std::strerror(error));
        } else {
            dsyslog("vaapivideo/device: VT_ACTIVATE(%d) failed: %s", vt, std::strerror(error));
        }
        return false;
    }
    // Not VT_WAITACTIVE: it hangs forever if a VT_PROCESS-mode owner never releases.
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

/// Startup and ATTA: bring VDR's VT to the foreground. True also without a VT, where there is nothing to do.
[[nodiscard]] auto ActivateOwnVt() -> bool {
    const int vt = GetOwnVt();
    if (vt == 0) {
        if (bool expected = false; noVtLogged.compare_exchange_strong(expected, true)) {
            isyslog("vaapivideo/device: stdin is not a VT -- no KBD remote and no VT auto-management (README 'Console "
                    "and keyboard integration')");
        }
        return true;
    }
    if (!SwitchToVt(vt)) {
        return false;
    }
    isyslog("vaapivideo/device: activated console VT%d -- needed for keyboard input", vt);
    return true;
}

/// DETA: hand the screen to tty1 (VDR_CONSOLE_TTY overrides), unless the user already switched away.
[[nodiscard]] auto LeaveOwnVt() -> bool {
    const int ownVt = GetOwnVt();
    if (ownVt == 0) {
        return true;
    }
    if (GetActiveVt() != ownVt) {
        return true; // the user already switched away (DETA over SVDRP) and keeps that console
    }
    int targetVt = (ownVt == 1) ? 2 : 1;
    if (const char *env = std::getenv("VDR_CONSOLE_TTY"); env != nullptr) {
        char *end = nullptr;
        const long number = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && number >= 1 && number <= 63 && number != ownVt) {
            targetVt = static_cast<int>(number);
        }
    }
    if (!SwitchToVt(targetVt)) {
        return false;
    }
    isyslog("vaapivideo/device: yielded VT%d -> VT%d -- text console after DETA", ownVt, targetVt);
    return true;
}

/// open() the card node until the kernel grants implicit DRM master; -1 on failure. Master is granted only at open, iff
/// none exists, and promoting a missed fd needs CAP_SYS_ADMIN (drm_master_check_perm), so a miss is closed and retried.
/// Names the cause on timeout: the first modeset would report EACCES as a bogus "rejected mode".
[[nodiscard]] auto OpenDrmAsMaster(const std::string &path) -> int {
    const cTimeMs timeout(DEVICE_DRM_MASTER_TIMEOUT_MS);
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
        if (timeout.TimedOut()) {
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
    // Not attached: no spurious VT yield either.
    if (attachState.load(std::memory_order_acquire) == 0) [[unlikely]] {
        dsyslog("vaapivideo/device: detach requested while not attached -- nothing to do");
        return true;
    }

    dsyslog("vaapivideo/device: detaching");

    // Player first: ~cPlayer calls SetPlayMode(pmNone) and so Clear(), which needs decoder, display and audio alive.
    cControl::Shutdown();
    DetachHardware();
    const bool vtYielded = LeaveOwnVt();
    isyslog("vaapivideo/device: detached");
    return vtYielded;
}

[[nodiscard]] auto cVaapiDevice::Initialize(std::string_view drmPathArg, std::string_view audioDeviceArg,
                                            std::string_view connectorNameFilter, bool deferred) -> bool {
    // Once per device lifetime: later attach cycles reuse the latched arguments.
    if (!drmPath.empty()) [[unlikely]] {
        esyslog("vaapivideo/device: Initialize() called twice -- DRM '%s' already latched", drmPath.c_str());
        return false;
    }

    drmPath = drmPathArg;
    audioDevice = audioDeviceArg;
    connectorName = connectorNameFilter;
    connectorUserSupplied = !connectorNameFilter.empty(); // -c pins it; an auto-latched one lasts one attach

    if (deferred) {
        isyslog("vaapivideo/device: starting detached -- drm='%s' audio='%s' connector='%s', hardware opens on attach",
                drmPath.c_str(), audioDevice.c_str(), connectorName.empty() ? "auto" : connectorName.c_str());
        return true;
    }

    dsyslog("vaapivideo/device: initializing -- drm='%s' audio='%s' connector='%s'", drmPath.c_str(),
            audioDevice.c_str(), connectorName.empty() ? "auto" : connectorName.c_str());
    return AttachHardware();
}

auto cVaapiDevice::MarkStartupComplete() noexcept -> void { startupComplete.store(true, std::memory_order_release); }

// ============================================================================
// === PLUGIN SERVICES ===
// ============================================================================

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

auto cVaapiDevice::FindZapCache() -> void {
    ZapCacheService service{};
    if (cPluginManager::CallFirstService("ZapCache-v1.0", &service) != nullptr && service.spliceArmed != nullptr &&
        service.splice != nullptr) {
        zapCacheArmed = service.spliceArmed;
        zapCacheSplice = service.splice;
        isyslog("vaapivideo/device: found zapcache -- live channel switches start with its buffered packets");
    }
}

[[nodiscard]] auto cVaapiDevice::GetFirstPicture() const noexcept -> uint64_t {
    // 0 keeps a consumer from waiting for a picture that cannot come. No decoder check: none is open mid-zap.
    return IsHardwareReady() && IsPrimaryDevice(/*CheckDecoder=*/false) ? cVaapiDisplay::GetFirstPicture() : 0;
}

// ============================================================================
// === ZOOM AND VIDEO FILTERS ===
// ============================================================================

namespace {
/// Next cycle stop after @p current, skipping disabled (level 0) presets.
auto NextZoomStop(int current) -> int {
    for (int step = 1; step <= CONFIG_ZOOM_PRESET_COUNT + 1; ++step) {
        const int candidate = (current + step) % (CONFIG_ZOOM_PRESET_COUNT + 1);
        if (candidate == 0 || vaapiConfig.GetZoomLevelOfStop(candidate) > 0) {
            return candidate;
        }
    }
    return current; // unreachable: Off is always a stop
}
} // namespace

[[nodiscard]] auto cVaapiDevice::CycleZoom() -> int {
    // CAS: replay ProcessKey() on the main thread and ZOOM next on the SVDRP thread must not collapse into one step.
    int current = vaapiConfig.zoomActive.load(std::memory_order_relaxed);
    int next = NextZoomStop(current);
    while (!vaapiConfig.zoomActive.compare_exchange_weak(current, next, std::memory_order_relaxed)) {
        next = NextZoomStop(current); // compare_exchange_weak refreshed `current`
    }
    if (next != current) {
        dsyslog("vaapivideo/device: zoom stop %d -> %d -- rebuilding the graph", current, next);
        if (IsHardwareReady() && decoder) { // acquire-gate the decoder read against an in-flight ATTA
            decoder->RequestFilterRebuild();
        }
    }
    return next;
}

auto cVaapiDevice::RefreshVideoFilters() -> void {
    if (IsHardwareReady() && decoder) {
        dsyslog("vaapivideo/device: filter policy changed -- rebuilding the graph");
        // Link depth before the rebuild, so the first P010 frame lands on the deeper link; unchanged is a no-op.
        display->SetDeepColorLink(vaapiContext.caps.vppP010 &&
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
    dsyslog("vaapivideo/device: zoom stop %d changed -- rebuilding the graph", stop);
    if (IsHardwareReady() && decoder) {
        decoder->RequestFilterRebuild();
    }
}

auto cVaapiDevice::ResetZoom() -> void {
    // No RequestFilterRebuild(): the incoming stream builds its own graph, and the decoder may be mid-teardown.
    const int prev = vaapiConfig.zoomActive.exchange(0, std::memory_order_relaxed);
    if (prev != 0) {
        dsyslog("vaapivideo/device: zoom stop %d -> 0 -- reset", prev);
    }
}

[[nodiscard]] auto cVaapiDevice::SetZoom(int stop) -> int {
    // A disabled (level 0) preset counts as Off, so the label never claims a zoom that does nothing.
    int clamped = std::clamp(stop, 0, CONFIG_ZOOM_PRESET_COUNT);
    if (clamped > 0 && vaapiConfig.GetZoomLevelOfStop(clamped) <= 0) {
        clamped = 0;
    }
    const int prev = vaapiConfig.zoomActive.exchange(clamped, std::memory_order_relaxed);
    if (prev != clamped) {
        dsyslog("vaapivideo/device: zoom stop %d -> %d -- rebuilding the graph", prev, clamped);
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
        return std::format("{}: {}", zoom, localized ? TranslateLabel("off") : "off");
    }
    return std::format("{} {}: +{:.1f}%", zoom, stop, static_cast<double>(level) / 10.0);
}

// ============================================================================
// === AUDIO PASSTHROUGH ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::PassthroughStatusLabel() -> std::string {
    return std::format(
        "{}: {}", tr("Audio passthrough"),
        TranslateLabel(PassthroughModeName(vaapiConfig.passthroughMode.load(std::memory_order_relaxed))));
}

auto cVaapiDevice::RefreshPassthrough(PassthroughMode prev) -> void {
    // The setup page reports here too, so switching Off there also sets what the toggle restores.
    if (prev != PassthroughMode::Off) {
        passthroughResumeMode.store(prev, std::memory_order_relaxed);
    }
    if (IsHardwareReady() && audioProcessor) {
        audioProcessor->RefreshPassthrough();
    }
}

[[nodiscard]] auto cVaapiDevice::TogglePassthrough() -> PassthroughMode {
    // Back to the mode it was switched off from, so a forced On survives a round trip. CAS as in CycleZoom().
    const auto flipped = [this](PassthroughMode mode) -> PassthroughMode {
        return mode == PassthroughMode::Off ? passthroughResumeMode.load(std::memory_order_relaxed)
                                            : PassthroughMode::Off;
    };
    PassthroughMode current = vaapiConfig.passthroughMode.load(std::memory_order_relaxed);
    PassthroughMode next = flipped(current);
    while (!vaapiConfig.passthroughMode.compare_exchange_weak(current, next, std::memory_order_relaxed)) {
        next = flipped(current);
    }
    isyslog("vaapivideo/device: passthrough mode %s -> %s", PassthroughModeName(current), PassthroughModeName(next));
    RefreshPassthrough(current);
    return next;
}

// ============================================================================
// === DISPLAY MODE ===
// ============================================================================

namespace {

/// " (anamorphic 64:45)" for a non-square-pixel candidate, else empty: why a 1.25:1 raster passed the aspect gate.
[[nodiscard]] auto AnamorphicLabel(std::span<const drmModeModeInfo> modes, const DisplayModeCandidate &candidate)
    -> std::string {
    if (candidate.index >= modes.size()) [[unlikely]] {
        return {};
    }
    const AspectRatio pixelAspect = ModePixelAspectRatio(*std::next(modes.begin(), candidate.index));
    if (pixelAspect.num == pixelAspect.den) {
        return {};
    }
    return std::format(" (anamorphic {}:{})", pixelAspect.num, pixelAspect.den);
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

/// Log the modes the matcher may pick, the only record of how many the filter dropped. Grouped by raster, as the kernel
/// lists the preferred mode apart from its other rates.
auto LogModeCandidates(std::span<const drmModeModeInfo> modes, std::span<const DisplayModeCandidate> candidates)
    -> void {
    dsyslog("vaapivideo/device: %zu of %zu connector modes usable for mode matching", candidates.size(), modes.size());
    std::vector<std::pair<std::string, std::string>> rasters; // raster, its rates
    for (const auto &candidate : candidates) {
        std::string name = std::format("{}x{}{}", candidate.width, candidate.height, AnamorphicLabel(modes, candidate));
        auto raster = std::ranges::find(rasters, name, &std::pair<std::string, std::string>::first);
        if (raster == rasters.end()) {
            raster = rasters.emplace(rasters.end(), std::move(name), std::string{});
        }
        raster->second += std::format("{}{:.3f}{}", raster->second.empty() ? "" : ",",
                                      static_cast<double>(candidate.refreshMilliHz) / 1000.0,
                                      candidate.preferred ? "(preferred)" : "");
    }
    for (const auto &[name, rates] : rasters) {
        dsyslog("vaapivideo/device: usable mode %s -- rates=%sHz", name.c_str(), rates.c_str());
    }
}

/// The live policy, read once per evaluation.
[[nodiscard]] auto SnapshotModePolicy(const drmModeModeInfo &defaultMode) noexcept -> DisplayModePolicy {
    return {.defaultHeight = defaultMode.vdisplay,
            .defaultRefreshMilliHz = ModeRefreshMilliHz(defaultMode),
            .defaultWidth = defaultMode.hdisplay,
            .matchRefresh = vaapiConfig.matchRefreshRate.load(std::memory_order_relaxed),
            .matchResolution = vaapiConfig.matchResolution.load(std::memory_order_relaxed),
            .maxRefreshMilliHz = MaxRefreshMilliHz(vaapiConfig.maxRefreshRate.load(std::memory_order_relaxed)),
            .minHeight = MinResolutionHeight(vaapiConfig.minResolution.load(std::memory_order_relaxed))};
}

} // namespace

auto cVaapiDevice::ApplyModePolicyLocked(StreamModeRequest request, PlaybackSource source, uint64_t nowMs) -> void {
    // @p request is a copy: the poll passes modeCandidate, which the disarm below clears before the log.

    // Rate limit, also against a playlist of short entries. A throttled switch is deferred, not dropped.
    if (lastModeChangeMs != 0 && nowMs - lastModeChangeMs < DEVICE_MODE_INTERVAL_MIN_MS) {
        ArmModeLocked(request, nowMs, lastModeChangeMs + DEVICE_MODE_INTERVAL_MIN_MS);
        return;
    }

    const auto match =
        SelectDisplayMode({modeCandidates.data(), modeCandidates.size()}, request, SnapshotModePolicy(defaultMode));
    // Disarm before acting, or a candidate that matches nothing would re-run the matcher on every decode-loop tick.
    DisarmModeLocked();
    if (match.index < 0) {
        return;
    }
    const drmModeModeInfo winner =
        SelectStereoTwinLocked(connectorModes.at(modeCandidates.at(static_cast<size_t>(match.index)).index));
    // Against the latest request, not the programmed mode: one in flight must not be repeated, and one the driver
    // rejected would be rejected again, each retry a blanking commit.
    if (IsSameOutputMode(winner, display->GetRequestedMode())) {
        // The settled case; it also closes the loop, as the rebuilt graph republishes the same format.
        return;
    }

    // With the stream, so the log tells a tracked resolution from one clamped by the configured minimum.
    isyslog("vaapivideo/device: switching display mode (%s) -- stream %ux%u@%.3fHz -> %s", PlaybackSourceName(source),
            request.width, request.height, static_cast<double>(request.rateMilliHz) / 1000.0, match.reason.c_str());
    display->RequestDisplayMode(winner);
    lastModeChangeMs = nowMs;
}

auto cVaapiDevice::ArmIdleModeRestore() -> void {
    if (!IsHardwareReady() || !display) {
        return;
    }
    // Unconditional: a spurious arm costs one no-op poll.
    modeIdleRestoreDueMs.store(cTimeMs::Now() + DEVICE_MODE_IDLE_RESTORE_MS, std::memory_order_release);
}

auto cVaapiDevice::ArmModeLocked(const StreamModeRequest &request, uint64_t nowMs, uint64_t dueMs) -> void {
    modeCandidate = request;
    modeCandidateSinceMs = nowMs;
    // The non-zero due time last: PollPendingDisplayMode()'s lock-free probe must not see it before the payload.
    modeCandidateDueMs.store(dueMs, std::memory_order_release);
}

[[nodiscard]] auto cVaapiDevice::BuildDisplayModeReport() const -> std::string {
    if (!IsHardwareReady() || !display) {
        return "display not attached\n";
    }
    const auto programmedMode = display->GetActiveMode();
    // On the SVDRP thread an attach or detach could reallocate the inventory mid-loop.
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
        // Not "none": a stream IS playing, but a guessed rate could drive the CRTC somewhere bogus.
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

auto cVaapiDevice::DisarmMode() -> void {
    // Lock-free fast path: most calls have nothing to drop.
    if (modeCandidateDueMs.load(std::memory_order_acquire) == 0) {
        return;
    }
    const cMutexLock lock(&displayModeMutex);
    DisarmModeLocked();
}

auto cVaapiDevice::DisarmModeLocked() -> void {
    modeCandidateDueMs.store(0, std::memory_order_release);
    modeCandidate = {};
    modeCandidateSinceMs = 0;
}

auto cVaapiDevice::EvaluateDisplayMode(const StreamModeRequest &request, PlaybackSource source, bool immediate)
    -> void {
    if (!IsHardwareReady() || !display) {
        return;
    }
    // Ahead of every other gate: a publish means something decodes, even if unmatchable or scrubbed.
    modeIdleRestoreDueMs.store(0, std::memory_order_release);
    // Trick play is transient: a modeset would cost a second of black for a rate that reverts when it ends.
    if (trickSpeed.load(std::memory_order_relaxed) != 0) {
        return;
    }

    const cMutexLock lock(&displayModeMutex);
    // All timings interlaced or off-aspect: the matcher can never succeed.
    if (modeCandidates.empty()) {
        return;
    }
    // Remembered even with the switches off, so enabling one acts on the running stream (ReevaluateDisplayMode()).
    lastRequest = request;
    lastRequestSource = source;

    const uint64_t nowMs = cTimeMs::Now();
    const auto policy = SnapshotModePolicy(defaultMode);
    // This stream cannot drive the mode: return to the default instead of keeping what a PREVIOUS stream installed.
    if (!request.IsValid() || !IsModeSwitchEnabledFor(source) || (!policy.matchRefresh && !policy.matchResolution)) {
        ResetDisplayModeLocked(nowMs);
        return;
    }

    // No stability gate; the policy re-arms or disarms the candidate on every path.
    if (immediate) {
        ApplyModePolicyLocked(request, source, nowMs);
        return;
    }

    // Stability gate, matured by PollPendingDisplayMode().
    if (modeCandidateSinceMs == 0 || !(modeCandidate == request)) {
        // +1: the theoretical nowMs == 0 tick must not read as disarmed.
        ArmModeLocked(request, nowMs, nowMs + DEVICE_MODE_STABLE_MS + 1);
        return;
    }
    if (nowMs - modeCandidateSinceMs < DEVICE_MODE_STABLE_MS) {
        return;
    }
    ApplyModePolicyLocked(request, source, nowMs);
}

[[nodiscard]] auto cVaapiDevice::GetActiveRefreshMilliHz() const noexcept -> uint32_t {
    if (IsHardwareReady() && display && display->IsInitialized()) [[likely]] {
        return display->GetOutputRefreshMilliHz();
    }
    return vaapiConfig.display.GetRefreshHz() * 1000U;
}

[[nodiscard]] auto cVaapiDevice::GetPlaybackSource() const noexcept -> PlaybackSource {
    // mediaplayerAudioActive spans an open mediaplayer entry; liveMode is latched from Transferring() on the first PES.
    if (mediaplayerAudioActive.load(std::memory_order_acquire)) {
        return PlaybackSource::Mediaplayer;
    }
    return liveMode.load(std::memory_order_relaxed) ? PlaybackSource::LiveTv : PlaybackSource::Replay;
}

auto cVaapiDevice::NotifyStreamFormat(const StreamModeRequest &request) -> void {
    EvaluateDisplayMode(request, GetPlaybackSource(), /*immediate=*/false);
}

auto cVaapiDevice::PollPendingDisplayMode() -> void {
    // Runs every decode-loop iteration: with nothing armed, the steady state, it must cost two loads, not a mutex.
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

    // Re-check under the lock: another thread may have disarmed or re-armed since the probe. The due time, not the age:
    // a throttled switch is due at the cooldown boundary.
    const uint64_t candidateDueNowMs = modeCandidateDueMs.load(std::memory_order_acquire);
    if (candidateDueNowMs != 0 && nowMs >= candidateDueNowMs && modeCandidate.IsValid()) {
        // The operator may have changed a setting while the candidate aged.
        const auto policy = SnapshotModePolicy(defaultMode);
        if (!IsModeSwitchEnabledFor(lastRequestSource) || (!policy.matchRefresh && !policy.matchResolution)) {
            ResetDisplayModeLocked(nowMs);
            return;
        }
        ApplyModePolicyLocked(modeCandidate, lastRequestSource, nowMs);
        return;
    }

    // Idle watchdog. The DEADLINE is re-read under the lock: a re-arm since the probe (stop, then an immediate zap)
    // would otherwise restore ~5 s early.
    const uint64_t idleDueNowMs = modeIdleRestoreDueMs.load(std::memory_order_acquire);
    if (idleDueNowMs != 0 && nowMs >= idleDueNowMs && modeCandidateSinceMs == 0) {
        // The stream is gone: ReevaluateDisplayMode() must not resurrect its format.
        lastRequest = {};
        ResetDisplayModeLocked(nowMs);
    }
}

auto cVaapiDevice::ReevaluateDisplayMode() -> void {
    StreamModeRequest request;
    PlaybackSource source{};
    {
        const cMutexLock lock(&displayModeMutex);
        request = lastRequest;
        source = lastRequestSource;
        DisarmModeLocked();
        lastModeChangeMs = 0; // an explicit operator action must not be swallowed by the rate limit
    }
    if (request.IsValid()) {
        EvaluateDisplayMode(request, source, /*immediate=*/true);
    } else {
        ResetDisplayMode();
    }
}

auto cVaapiDevice::ResetDisplayMode() -> void {
    mediaStereo3d.store(0, std::memory_order_relaxed); // playback over: the default mode is 2D
    if (!IsHardwareReady() || !display) {
        return;
    }
    const cMutexLock lock(&displayModeMutex);
    if (defaultMode.hdisplay == 0) {
        return;
    }
    DisarmModeLocked();
    modeIdleRestoreDueMs.store(0, std::memory_order_release); // the request below is the restore
    lastRequest = {};
    lastModeChangeMs = 0; // as in ReevaluateDisplayMode()
    // Ungated: RequestDisplayMode() ignores a repeat of the latest request, and this overrides a still-queued one.
    // Unlogged: it runs for every mediaplayer entry.
    display->RequestDisplayMode(defaultMode);
}

auto cVaapiDevice::ResetDisplayModeLocked(uint64_t nowMs) -> void {
    // Otherwise live TV with its switch off would run at 24 Hz for the session after a 24p recording.
    DisarmModeLocked();
    modeIdleRestoreDueMs.store(0, std::memory_order_release);
    if (defaultMode.hdisplay == 0) {
        return;
    }
    // 3D switches the TV even with matching off, as a Blu-ray player does.
    const drmModeModeInfo target = SelectStereoTwinLocked(defaultMode);
    // The latest request, not the programmed mode: a stop inside an in-flight switch must still undo it.
    if (IsSameOutputMode(target, display->GetRequestedMode())) {
        return; // the common case: nothing ever moved the mode
    }
    // No rate limit, unlike ApplyModePolicyLocked(): nothing here retries, so a throttle would drop the restore.
    isyslog("vaapivideo/device: restoring default display mode %ux%u@%.3fHz", defaultMode.hdisplay,
            defaultMode.vdisplay, static_cast<double>(ModeRefreshMilliHz(defaultMode)) / 1000.0);
    display->RequestDisplayMode(target);
    lastModeChangeMs = nowMs;
}

[[nodiscard]] auto cVaapiDevice::SelectStereoTwinLocked(const drmModeModeInfo &mode) const -> drmModeModeInfo {
    // The kernel builds the twins from the CEA VIC: their picture aspect may differ from an EDID detailed timing's.
    const uint32_t wanted = mediaStereo3d.load(std::memory_order_relaxed);
    const auto twin = std::ranges::find_if(connectorModes, [&](const drmModeModeInfo &m) noexcept -> bool {
        return wanted != 0 && (m.flags & DRM_MODE_FLAG_3D_MASK) == wanted &&
               IsSameRaster(m, mode, DRM_MODE_FLAG_3D_MASK | DRM_MODE_FLAG_PIC_AR_MASK);
    });
    return twin != connectorModes.end() ? *twin : mode;
}

// ============================================================================
// === MEDIAPLAYER FEED ===
// ============================================================================

auto cVaapiDevice::ClearForMediaplayer() -> void {
    // The next frame rebuilds the filter chain with the new entry's parameters; codec contexts stay open.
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
    // The flag bridges RequestEosDrain() until the reorder tail lands in the reserve. Read first: the drain clears it
    // only after the tail is counted, so the depth never reads a premature zero.
    size_t depth = decoder->IsCodecDrainPending() ? 1U : 0U;
    depth += decoder->GetQueueSize() + decoder->GetDecodedReserveSize();
    if (display) {
        // Frames leave the reserve before they are on screen, and audio often ends before the final flip.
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

[[nodiscard]] auto cVaapiDevice::IsMediaplayerFeedFull() const noexcept -> bool {
    const bool videoFull = decoder && decoder->IsQueueFull();
    // A video-only stream's audio queue reads empty forever, which would keep the reanchor escape open and overrun the
    // reserve cap at startup.
    const bool audioOpen = audioCodecId.load(std::memory_order_relaxed) != AV_CODEC_ID_NONE;
    // The PTS lookahead alone is too loose: on a TS whose video PTS leads audio at the same cursor, video piles up
    // while audio stays within it. The audio queue depth paces the demuxer to audio consumption.
    const bool audioHighwater =
        audioOpen && audioProcessor && audioProcessor->IsQueueFull(AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER);
    // Reserve depth guards ONLY the pre-anchor window (startup, post-seek), where the clock is NOPTS and the lookahead
    // cannot gate. With a live clock it MUST be off: any throttle on the single-cursor demux stops BOTH streams, so a
    // video-depth gate starves audio, ALSA underruns, the clock and the video drain stall, and the reserve stays full.
    //
    // Reanchor escape: with audio open, a full reserve would block the very packets that anchor the clock (deadlock),
    // so the gate yields while the audio queue is below its high-water.
    const bool clockAnchored = audioProcessor && audioProcessor->GetClock() != AV_NOPTS_VALUE;
    const bool audioCanReanchor = audioOpen && !audioHighwater;
    const bool jitterFull = !clockAnchored && !audioCanReanchor && decoder &&
                            decoder->GetDecodedReserveSize() >= DEVICE_FEED_RESERVE_FRAMES;
    return videoFull || audioHighwater || jitterFull;
}

[[nodiscard]] auto cVaapiDevice::IsMediaplayerTrickDue() const noexcept -> bool {
    if (!IsHardwareReady() || !decoder) [[unlikely]] {
        return false;
    }
    // Not HasFeedSpace(): it asks IsPlayingVideo(), always false for the mediaplayer, and without the depth check the
    // slow-motion preroll would overflow the 1-deep trick queue (lost reference frames).
    return decoder->IsTrickFrameDue() && decoder->GetQueueSize() < DECODER_TRICK_QUEUE_CAPACITY;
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

    // A prior live channel's no-video monitors must not fire over playback.
    ResetNoVideoMonitors();
    liveMode.store(false, std::memory_order_relaxed);
    decoder->SetLiveMode(false);
    ResetZoom(); // each file/URL starts unzoomed; the codec open below rebuilds the graph
    mediaStereo3d.store(video.stereo3d, std::memory_order_relaxed);

    // No codec detection: the demuxer reported authoritative codec ids.
    firstReleasePending.store(false, std::memory_order_relaxed); // pre-framed AUs never go through the parser
    audioCandidate.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
    audioCandidateCount.store(0, std::memory_order_relaxed);
    audioHeldPayload.clear();

    // An audio file has no video: the decoder stays idle, as on a radio channel, and the mediaplayer shows a still.
    if (video.codecId != AV_CODEC_ID_NONE && !decoder->OpenCodecWithInfo(video)) [[unlikely]] {
        esyslog("vaapivideo/device: failed to open video codec %s", avcodec_get_name(video.codecId));
        return false;
    }
    videoCodecId.store(video.codecId, std::memory_order_relaxed);

    // An audio codec FFmpeg cannot open must not block a fine video. An audio file has nothing else and is skipped.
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
        // Without audio the decoder freeruns and SubmitAudioPacket() swallows the AUs.
        audioCodecId.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
        audioProcessor->Clear();
        if (!hasVideo) {
            return false;
        }
    }
    decoder->NotifyAudioChange();

    mediaplayerAudioActive.store(true, std::memory_order_release);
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
        // "No audio": drop the codec and clock state, so the decoder freeruns.
        audioCodecId.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
        audioProcessor->Clear();
        decoder->NotifyAudioChange();
        return true;
    }

    // Reconfigures ALSA under the audio mutex; the present thread reads audio lock-free, so it cannot stall.
    if (!audioProcessor->OpenCodecWithInfo(audio)) [[unlikely]] {
        esyslog("vaapivideo/device: failed to reopen audio codec %s", avcodec_get_name(audio.codecId));
        return false;
    }
    audioCodecId.store(audio.codecId, std::memory_order_relaxed);
    decoder->NotifyAudioChange(); // arm freerun: the new audio clock is NOPTS until it primes
    return true;
}

auto cVaapiDevice::RequestEosDrain() -> void {
    if (decoder) [[likely]] {
        // The parser withholds the last AU until a start code follows it: queue it before the codec drain, which runs
        // only once the queue is empty.
        decoder->ReleaseAccessUnit();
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
    // A backstop, as the mediaplayer skips audio during trick: such an AU must not stall the shared cursor.
    if (trickSpeed.load(std::memory_order_acquire) != 0) [[unlikely]] {
        return true;
    }
    // Video-only: likewise.
    if (audioCodecId.load(std::memory_order_relaxed) == AV_CODEC_ID_NONE) {
        return true;
    }
    // A fatal ALSA error: play on without sound, as PlayAudio() does.
    if (!audioProcessor->IsInitialized()) [[unlikely]] {
        return true;
    }
    // High-water is pacing, not failure: cVaapiPlayer::Action() keeps the packet and retries it once a slot frees. The
    // deeper mediaplayer value, as a held audio packet stops VIDEO reading too: at ~320 ms the video reserve would
    // drain to zero on a post-seek catch-up of deinterlaced 50 fps content and never rebuild.
    if (audioProcessor->IsQueueFull(AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER)) {
        return false;
    }
    if (decoder) [[likely]] {
        decoder->NoteAudioPts(packet->pts); // interleave sample, as in PlayAudio()
    }
    return audioProcessor->EnqueuePacket(packet);
}

[[nodiscard]] auto cVaapiDevice::SubmitVideoPacket(const AVPacket *packet) -> bool {
    if (!IsHardwareReady() || !decoder || decoder->IsQueueFull()) [[unlikely]] {
        return false;
    }
    // Trick-exit window: after Play() the decoder stays in trick mode for a one-frame cancellation grace, in which its
    // depth-1 queue would DROP normal-play packets.
    if (trickSpeed.load(std::memory_order_acquire) == 0 && decoder->IsInTrickMode()) [[unlikely]] {
        return false;
    }
    decoder->EnqueuePacket(packet);
    return true;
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

[[nodiscard]] auto cVaapiDevice::IsHdrStillAllowed(StreamHdrKind kind) const noexcept -> bool {
    // cVaapiDecoder::WantsHdrPassthrough() minus its VPP requirement: a still is uploaded as P010, without the VPP.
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
    return display->HasHdrPassthrough(kind);
}

namespace {

constexpr uint8_t DEVICE_SPLASH_LUMA_BLACK = 16;  ///< NV12 TV-range black (matches the AllocateBlackCanvas() fill)
constexpr uint8_t DEVICE_SPLASH_LUMA_WHITE = 235; ///< NV12 TV-range white for fully covered glyph pixels
/// Captioned still (the audio entry's now-playing screen), in percent of the output height: the picture's box, then the
/// caption, with room for three lines.
///@{
constexpr int DEVICE_STILL_BOX_HEIGHT_PERCENT = 60;
constexpr int DEVICE_STILL_BOX_TOP_PERCENT = 8;
constexpr int DEVICE_STILL_CAPTION_TOP_PERCENT = 72;
///@}
/// stillGen of a still whose paint failed: matches no mode generation, so the tick retries.
constexpr uint64_t DEVICE_STILL_GEN_DIRTY = UINT64_MAX;
/// Paints of one still per mode generation, so a failing one (an upload the driver refuses) is not rendered every tick.
constexpr int DEVICE_STILL_PAINT_LIMIT = 3;

/// Bake horizontally centered, `'\n'`-separated text into the NV12 luma plane; chroma stays neutral, so glyphs render
/// gray. The block starts at row @p top, or is centered vertically when @p top < 0. Any thread: a font from
/// cFont::CreateFont() has its own FreeType state, so never cache or share one.
auto DrawCenteredLuma(const AVFrame *nv12, std::string_view text, int top = -1) -> void {
    if (text.empty() || nv12 == nullptr || nv12->data[0] == nullptr) [[unlikely]] {
        return;
    }
    const int w = nv12->width;
    const int h = nv12->height;

    // Scale with the output height; SD modes still need a readable floor.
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

    // DrawText() is single-line; count the lines to center the whole block.
    const auto lineCount = static_cast<int>(std::ranges::count(text, '\n')) + 1;
    int lineY = top >= 0 ? top : (h - (lineHeight * lineCount)) / 2;

    for (size_t start = 0;;) {
        const size_t newline = text.find('\n', start);
        const std::string line{text.substr(start, (newline == std::string_view::npos ? text.size() : newline) - start)};
        if (const int fullWidth = font->Width(line.c_str()); fullWidth > 0) {
            // Clip an over-long line to the frame; DrawText()'s Width cap ends on a whole glyph.
            const int drawWidth = std::min(fullWidth, w);
            cBitmap bitmap(drawWidth, lineHeight, 8); // 8bpp: the full 256-level antialiasing ramp
            // Pre-fill transparent, else DrawText() claims palette slot 0 for a glyph color, also the background's.
            bitmap.DrawRectangle(0, 0, drawWidth - 1, lineHeight - 1, clrTransparent);
            font->DrawText(&bitmap, 0, 0, line.c_str(), clrWhite, clrTransparent, drawWidth);

            // startX >= 0 and startX + drawWidth <= w, so every pixel below is in-frame without clamping.
            const int startX = (w - drawWidth) / 2;
            for (int gy = 0; gy < lineHeight; ++gy) {
                const int dstY = lineY + gy;
                if (dstY < 0 || dstY >= h) { // a tall multi-line block can overflow the frame
                    continue;
                }
                uint8_t *row = nv12->data[0] + (static_cast<ptrdiff_t>(dstY) * nv12->linesize[0]);
                for (int gx = 0; gx < drawWidth; ++gx) {
                    // Alpha is the antialiased coverage: the luma weight.
                    const auto alpha = static_cast<uint8_t>((bitmap.GetColor(gx, gy) >> 24) & 0xFFU);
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
        if (newline == std::string_view::npos) {
            break;
        }
        start = newline + 1;
    }
}

/// First splash line, "Channel N - Name", or "Channel N" without a name. Caller holds LOCK_CHANNELS_READ.
[[nodiscard]] auto FormatChannelLine(const cChannel &channel) -> std::string {
    const char *name = channel.Name();
    return (name != nullptr && *name != '\0') ? std::format("{} {} - {}", trVDR("Channel"), channel.Number(), name)
                                              : std::format("{} {}", trVDR("Channel"), channel.Number());
}

} // namespace

[[nodiscard]] auto cVaapiDevice::PaintHeldStillLocked() -> bool {
    if (!IsHardwareReady() || !display) [[unlikely]] {
        return false;
    }
    // Generation first: a mode change landing during the render is caught by the next tick.
    const uint64_t gen = display->GetModeGen();
    uint32_t outputWidth = 0;
    uint32_t outputHeight = 0;
    display->GetOutputGeometry(outputWidth, outputHeight);
    const auto w = static_cast<int>(outputWidth);
    const auto h = static_cast<int>(outputHeight);
    if (w <= 0 || h <= 0) [[unlikely]] {
        return false;
    }
    if (gen != stillPaintGen) {
        stillPaintGen = gen;
        stillPaintAttempts = 0;
    }
    ++stillPaintAttempts;
    const StillImage *image = stillImage.get();
    const bool hasCaption = !stillCaption.empty();
    // A caption is luma-only NV12 text, so a captioned still is SDR.
    const bool hdrOutput = image != nullptr && !hasCaption && IsHdrStillAllowed(image->hdrInfo.kind);
    cRect box{0, 0, w, h};
    int captionTop = -1;
    if (hasCaption && image != nullptr) {
        box = cRect{0, h * DEVICE_STILL_BOX_TOP_PERCENT / 100, w, h * DEVICE_STILL_BOX_HEIGHT_PERCENT / 100};
        captionTop = h * DEVICE_STILL_CAPTION_TOP_PERCENT / 100;
    }
    const auto canvas = RenderStillCanvas(
        image,
        {.box = box, .hdrOutput = hdrOutput, .height = h, .pixelAspect = display->GetOutputPixelAspect(), .width = w});
    if (!canvas) {
        stillGen.store(DEVICE_STILL_GEN_DIRTY, std::memory_order_release);
        return false;
    }
    DrawCenteredLuma(canvas.get(), stillCaption, captionTop);
    const bool queued = SubmitSoftwareFrame(canvas.get(), hdrOutput ? image->hdrInfo : HdrStreamInfo{});
    stillGen.store(queued ? gen : DEVICE_STILL_GEN_DIRTY, std::memory_order_release);
    dsyslog("vaapivideo/device: %s still %dx%d %s%s%s", queued ? "queued" : "dropped", w, h,
            StreamHdrKindName(hdrOutput ? image->hdrInfo.kind : StreamHdrKind::Sdr),
            image != nullptr ? "" : " (caption only)", queued ? "" : " -- retried on the next tick");
    return queued;
}

auto cVaapiDevice::PollHeldStill() -> void {
    // A mode change drops the framebuffers in scanout, and the decoder has no stream to repaint a still from.
    if (!display) [[unlikely]] {
        return;
    }
    const uint64_t gen = display->GetModeGen();
    if (stillHeld.load(std::memory_order_acquire) && stillGen.load(std::memory_order_acquire) != gen) {
        const cMutexLock lock(&stillMutex);
        if (stillHeld.load(std::memory_order_acquire) &&
            (stillPaintAttempts < DEVICE_STILL_PAINT_LIMIT || stillPaintGen != gen)) {
            (void)PaintHeldStillLocked();
        }
    }
    // The radio splash likewise: the idle restore to the default mode would leave it black.
    if (radioSplashActive.load(std::memory_order_relaxed) &&
        videoCodecId.load(std::memory_order_relaxed) == AV_CODEC_ID_NONE &&
        radioSplashGen.load(std::memory_order_relaxed) != gen) [[unlikely]] {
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
        stillGen.store(DEVICE_STILL_GEN_DIRTY, std::memory_order_release);
    }
}

// ============================================================================
// === cDevice OVERRIDES (public) ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::CanScaleVideo(const cRect &rect, int /*alignment*/) -> cRect {
    if (!IsHardwareReady() || !display) [[unlikely]] {
        return cRect::Null;
    }
    // An off-screen window is honored as asked; cRect::Null would make a skin fall back to full-screen video.
    return display->IsVideoRectOffScreen(rect) ? rect : display->NormalizeVideoRect(rect);
}

auto cVaapiDevice::Clear() -> void {
    constexpr uint64_t kClearLogMs = 1000; // a scrub clears once per jump, ~80 in a burst
    // Thread and gap trace callers other than cDvbPlayer::Empty() and cTransfer::Receive() (retries exhausted).
    const uint64_t nowMs = cTimeMs::Now();
    clearsSinceLog.fetch_add(1, std::memory_order_relaxed);
    uint64_t logMs = lastClearLogMs.load(std::memory_order_relaxed);
    if (nowMs >= logMs + kClearLogMs &&
        lastClearLogMs.compare_exchange_strong(logMs, nowMs, std::memory_order_relaxed)) {
        std::array<char, 16> threadName{};
        (void)pthread_getname_np(pthread_self(), threadName.data(), threadName.size());
        const unsigned coalesced = clearsSinceLog.exchange(0, std::memory_order_relaxed);
        const std::string more = coalesced > 1 ? std::format(" unlogged={}", coalesced - 1) : std::string{};
        const uint64_t flushMs =
            std::min(lastFlushMs.load(std::memory_order_relaxed), nowMs); // another thread may have flushed since
        dsyslog("vaapivideo/device: Clear() -- thread='%s' since_flush=%llums%s", threadName.data(),
                static_cast<unsigned long long>(nowMs - flushMs), more.c_str());
    }
    FlushPlayback();
}

[[nodiscard]] auto cVaapiDevice::DeviceName() const -> cString {
    // connectorName comes from -c or the first attach; before that show what is known.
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
    // Decoder queue only: audio drains under its own ALSA backpressure and does not linger past channel switches.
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

    // Nothing queued is dropped, as both players resume from their read position. The sync EMA survives too.
    if (decoder) [[likely]] {
        // Hold the drain: presenting on against the stopped clock would drift the head ahead of it.
        decoder->SetDevicePaused(true);
    }
    // Silence the display's underrun log: with the drain held, re-presenting the last frame is intended.
    if (display) [[likely]] {
        display->SetDevicePaused(true);
    }

    // Pause the ring instead of dropping it (its ~800 ms are part of the stream) and pin the clock at the DAC, so
    // resume continues exactly there.
    if (audioProcessor) [[likely]] {
        audioProcessor->PauseOutput();
    }
}

auto cVaapiDevice::GetOsdSize(int &Width, int &Height, double &PixelAspect) -> void {
    // Hot (skin repaints). IsHardwareReady() is the acquire paired with AttachHardware()'s publish, so a repaint never
    // races a half-built display; the configured size, before it is up, is NOT cached.
    //
    // Keying the cache on the mode generation is the whole OSD resize for runtime mode switching: VDR's 1 Hz
    // cOsdProvider::UpdateOsdSize() poll sees the new size and bumps osdState, so open menus reopen on a cVaapiOsd
    // sized for the new mode.
    //
    // PixelAspect is the PIXEL aspect, 1.0 except on the anamorphic SD timings; VDR core only stores it for skins.
    if (IsHardwareReady() && display) [[likely]] {
        // Size and pixel aspect are separate atomics: a modeset mid-read would CACHE a new size with the old aspect.
        // Cannot spin: a retry needs another modeset.
        uint64_t modeGen = display->GetModeGen();
        uint32_t outputWidth = 0;
        uint32_t outputHeight = 0;
        double pixelAspect = 1.0;
        for (bool coherent = false; !coherent;) {
            display->GetOutputGeometry(outputWidth, outputHeight);
            const AspectRatio outputPixelAspect = display->GetOutputPixelAspect();
            pixelAspect = outputPixelAspect.den > 0
                              ? static_cast<double>(outputPixelAspect.num) / static_cast<double>(outputPixelAspect.den)
                              : 1.0;
            const uint64_t recheck = display->GetModeGen();
            coherent = (recheck == modeGen);
            modeGen = recheck;
        }

        if (osdWidth > 0 && osdHeight > 0 && osdModeGen == modeGen) [[likely]] {
            Width = osdWidth;
            Height = osdHeight;
            PixelAspect = pixelAspect;
            return;
        }
        if (display->IsInitialized()) {
            osdWidth = static_cast<int>(outputWidth);
            osdHeight = static_cast<int>(outputHeight);
            osdModeGen = modeGen;
            Width = osdWidth;
            Height = osdHeight;
            PixelAspect = pixelAspect;
            dsyslog("vaapivideo/device: OSD size %dx%d -- pixel_aspect=%.3f screen_aspect=%.3f", Width, Height,
                    PixelAspect, display->GetAspectRatio());
            return;
        }
    }

    Width = static_cast<int>(vaapiConfig.display.GetWidth());
    Height = static_cast<int>(vaapiConfig.display.GetHeight());
    PixelAspect = 1.0; // --resolution names a square-pixel raster
}

[[nodiscard]] auto cVaapiDevice::GetSpuDecoder() -> cSpuDecoder * {
    // The decoder draws on VDR's one OSD, which belongs to the primary device.
    return IsPrimaryDevice() ? spuDecoder.get() : nullptr;
}

[[nodiscard]] auto cVaapiDevice::GetSTC() -> int64_t {
    // Video PTS outranks the (truer) audio clock: cDvbPlayer's mark/position math needs only one frame of accuracy, and
    // video is valid during the audio prime window. Not for A/V sync: the frame last released LEADS the screen by the
    // sync wait plus the display queue.
    if (decoder) [[likely]] {
        if (const int64_t pts = decoder->GetLastPts(); pts != AV_NOPTS_VALUE) {
            return ToPesDomain(pts);
        }
    }

    // Audio-only (radio) replay stamps no video PTS, yet VDR requires a valid STC in normal AND trick modes
    // (vdr/device.h). In a trick the DAC clock goes stale, so the last stepped PTS is the position; the latch can
    // outlive its trick, as slow-forward exits without a Clear(). Acquire pairs with TrickSpeed()'s release-store,
    // which resets the latch first.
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
    // Skins repaint on the 0 to non-zero transition, so report no stale dimensions until a frame decodes.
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

namespace {

/// Upper bounds on GRAB's requested output size (8K). VDR's CmdGRAB checks only that SizeX/SizeY are numeric, so an
/// exposed SVDRP port could force a multi-gigabyte allocation. Oversize is rejected, not clamped: a clamped image is
/// not what the caller asked for.
///@{
constexpr int DEVICE_GRAB_HEIGHT_MAX = 4320;
constexpr int DEVICE_GRAB_WIDTH_MAX = 8192;
///@}

/// GrabImage() buffer: VDR free()s it, hence malloc.
[[nodiscard]] auto AllocateGrabBuffer(size_t bytes) noexcept -> uchar * {
    return static_cast<uchar *>(std::malloc(bytes)); // NOLINT(cppcoreguidelines-no-malloc) -- VDR free()s it
}

/// Pad filter that reproduces the on-screen placement inside the grab canvas; empty unless a sub-rect (skin thumbnail)
/// needs it, as the VPP has already fitted the frame to videoRect.
[[nodiscard]] auto BuildGrabLayoutChain(const AVFrame *frame, const cVaapiDisplay &display) -> std::string {
    if (!frame || frame->width <= 0 || frame->height <= 0) [[unlikely]] {
        return {};
    }
    const auto placement = FitVideoToRect(static_cast<uint32_t>(frame->width), static_cast<uint32_t>(frame->height),
                                          display.GetVideoRect());
    const uint32_t outputWidth = display.GetOutputWidth();
    const uint32_t outputHeight = display.GetOutputHeight();
    if (placement.width == 0 || (placement.dstX == 0 && placement.dstY == 0 && placement.width == outputWidth &&
                                 placement.height == outputHeight)) {
        return {};
    }
    return std::format("pad={}:{}:{}:{}:color=black", outputWidth, outputHeight, placement.dstX, placement.dstY);
}

/// Encode a YUV420P AVFrame as JPEG into a malloc()'d buffer. @p quality is 1..100 (higher = better); <= 0 maps to 95.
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

    // FFmpeg deprecates the YUVJ formats; yuv420p with color_range=JPEG yields full-range JFIF without warnings.
    ctx->pix_fmt = AV_PIX_FMT_YUV420P;
    ctx->width = yuv420p->width;
    ctx->height = yuv420p->height;
    ctx->time_base = {.num = 1, .den = 25}; // arbitrary: MJPEG is stateless
    ctx->color_range = AVCOL_RANGE_JPEG;

    // FFmpeg's scale is inverted: a smaller global_quality is better.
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

    std::unique_ptr<AVPacket, FreeAVPacket> packet{av_packet_alloc()};
    if (!packet) [[unlikely]] {
        return nullptr;
    }
    if (const int ret = avcodec_receive_packet(ctx.get(), packet.get()); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/device: avcodec_receive_packet(mjpeg) failed: %s", AvErr(ret).data());
        return nullptr;
    }

    uchar *buffer = AllocateGrabBuffer(static_cast<size_t>(packet->size));
    if (!buffer) [[unlikely]] {
        return nullptr;
    }
    std::memcpy(buffer, packet->data, static_cast<size_t>(packet->size));
    outSize = packet->size;
    return buffer;
}

/// Serialize an RGB24 AVFrame as a P6 PNM into a malloc()'d buffer.
[[nodiscard]] auto EncodePnm(const AVFrame *rgb24, int &outSize) -> uchar * {
    const std::string header = std::format("P6\n{} {}\n255\n", rgb24->width, rgb24->height);
    const size_t rowBytes = static_cast<size_t>(rgb24->width) * 3;
    const size_t pixelBytes = rowBytes * static_cast<size_t>(rgb24->height);
    const size_t total = header.size() + pixelBytes;

    uchar *buffer = AllocateGrabBuffer(total);
    if (!buffer) [[unlikely]] {
        return nullptr;
    }

    uchar *dst = std::ranges::copy(header, buffer).out;
    const uint8_t *src = rgb24->data[0];
    for (int y = 0; y < rgb24->height; ++y) {
        std::memcpy(dst, src, rowBytes); // skip linesize padding
        dst += rowBytes;
        src += rgb24->linesize[0];
    }

    outSize = static_cast<int>(total);
    return buffer;
}

} // namespace

[[nodiscard]] auto cVaapiDevice::GrabImage(int &Size, bool Jpeg, int Quality, int SizeX, int SizeY) -> uchar * {
    if (!IsHardwareReady() || !display) [[unlikely]] {
        dsyslog("vaapivideo/device: cannot grab -- hardware not attached");
        return nullptr;
    }

    // Before the expensive surface grab and tonemap.
    if (SizeX > DEVICE_GRAB_WIDTH_MAX || SizeY > DEVICE_GRAB_HEIGHT_MAX) [[unlikely]] {
        esyslog("vaapivideo/device: cannot grab %dx%d -- exceeds the %dx%d limit", SizeX, SizeY, DEVICE_GRAB_WIDTH_MAX,
                DEVICE_GRAB_HEIGHT_MAX);
        return nullptr;
    }

    // 1. Snapshot the displayed VAAPI surface to host memory (NV12, P010 or 10-bit RGB).
    StreamHdrKind hdrKind{StreamHdrKind::Sdr};
    auto srcFrame = display->GrabDisplayedFrame(hdrKind);
    if (!srcFrame) [[unlikely]] {
        return nullptr; // GrabDisplayedFrame() logged why
    }

    // 2. Re-stamp the color metadata av_hwframe_transfer_data() strips, HDR from the display's state; zscale reads
    // colorspace and range from the LINK, so they also go to the buffersrc. SDR is the VPP's bt709/tv or RGB: left
    // unspecified, swscale would decode BT.601 and shift the hues.
    const bool isHdr = (hdrKind != StreamHdrKind::Sdr);
    if (isHdr) {
        srcFrame->color_primaries = AVCOL_PRI_BT2020;
        srcFrame->color_trc = (hdrKind == StreamHdrKind::Hlg) ? AVCOL_TRC_ARIB_STD_B67 : AVCOL_TRC_SMPTE2084;
    }
    const bool isRgb = srcFrame->format == AV_PIX_FMT_X2RGB10LE;
    const AVColorSpace sdrColorspace = isRgb ? AVCOL_SPC_RGB : AVCOL_SPC_BT709;
    srcFrame->colorspace = isHdr ? AVCOL_SPC_BT2020_NCL : sdrColorspace;
    srcFrame->color_range = isRgb ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
    // HDR-to-SDR tonemap (zscale needs libzimg); npl=200 is about BT.2408 graphics white, linear samples need RGB.
    //   peak=1 must be EXPLICIT: the default 0 derives the peak from MaxCLL/mastering metadata (~5 for 1000-nit HDR10)
    //     and grays the whites. An integer: FFmpeg's strtod() follows VDR's locale and rejects "1.0" under a decimal
    //     comma.
    //   r=pc (not tv) avoids swscale's TV-to-PC expansion clamping max RGB near Y=235.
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

    // 4. Encode. SizeX/SizeY <= 0 means what the viewer sees: an anamorphic 720x576 scanout widened to square pixels.
    const AspectRatio pixelAspect = display->GetOutputPixelAspect();
    const int squareWidth =
        (pixelAspect.den > 0 && pixelAspect.num != pixelAspect.den)
            ? static_cast<int>((static_cast<int64_t>(rgb24->width) * pixelAspect.num) / pixelAspect.den) & ~1
            : rgb24->width;
    const int outputWidth = (SizeX > 0) ? SizeX : std::max(squareWidth, 2);
    const int outputHeight = (SizeY > 0) ? SizeY : rgb24->height;
    const bool needsScale = (outputWidth != rgb24->width) || (outputHeight != rgb24->height);

    // The first graph's rgb24 is tagged csp=gbr range=pc; declared otherwise, libavfilter logs "Changing video frame
    // properties on the fly" and falls back through swscale.
    constexpr AVColorSpace kRgbSrcColorspace = AVCOL_SPC_RGB;
    constexpr AVColorRange kRgbSrcColorRange = AVCOL_RANGE_JPEG;

    if (Jpeg) {
        // Match what the encoder declares (JFIF: BT.601, full range); a bare format=yuv420p negotiates tv range.
        const std::string chain =
            needsScale ? std::format("scale={}:{}:out_color_matrix=bt601:out_range=pc", outputWidth, outputHeight)
                       : std::string{"scale=out_color_matrix=bt601:out_range=pc"};
        const auto yuv = RunOneShotFilter(rgb24.get(), chain, AV_PIX_FMT_YUV420P, kRgbSrcColorspace, kRgbSrcColorRange);
        if (!yuv) [[unlikely]] {
            return nullptr;
        }
        return EncodeMjpeg(yuv.get(), Quality, Size);
    }

    if (needsScale) {
        auto scaled = RunOneShotFilter(rgb24.get(), std::format("scale={}:{}", outputWidth, outputHeight),
                                       AV_PIX_FMT_RGB24, kRgbSrcColorspace, kRgbSrcColorRange);
        if (!scaled) [[unlikely]] {
            return nullptr;
        }
        rgb24 = std::move(scaled);
    }
    return EncodePnm(rgb24.get(), Size);
}

[[nodiscard]] auto cVaapiDevice::HasDecoder() const -> bool {
    // IsHardwareReady() first: its acquire makes the `decoder` read safe against an attach on another thread.
    return IsHardwareReady() && decoder && decoder->IsInitialized();
}

auto cVaapiDevice::Mute() -> void {
    cDevice::Mute();

    // DropOutput(), not Clear(), which would arm freerun and underrun the display. IsHardwareReady(): skins can mute
    // during an in-flight ATTA. Not while paused: the output is silent and Play() resumes the paused ring.
    if (IsHardwareReady() && audioProcessor && !paused.load(std::memory_order_relaxed)) [[likely]] {
        audioProcessor->DropOutput();
    }
}

auto cVaapiDevice::Play() -> void {
    cDevice::Play();

    // VDR fires Play() for a real resume AND as the middle leg of REW->PLAY->REW, so only request the exit: a
    // TrickSpeed() within one frame period cancels it.
    if (trickSpeed.exchange(0, std::memory_order_release) != 0) {
        if (decoder) [[likely]] {
            decoder->RequestTrickExit();
        }
    }

    paused.store(false, std::memory_order_relaxed);
    // Ring and clock first, so the held frames are paced against a moving clock.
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
    // Live switch: Splice() plays what zapcache buffered since the last I-frame, so the picture need not wait for the
    // next one. The base PlayTs() avoids re-entry. Data is nullptr when VDR flushes.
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

    // cTransfer pushes via PlayVideo()/PlayAudio() directly and never calls Poll().
    if (liveMode.load(std::memory_order_relaxed)) {
        return true;
    }

    const int currentSpeed = trickSpeed.load(std::memory_order_relaxed);

    if (HasFeedSpace(currentSpeed)) {
        return true;
    }

    // Spin here: after a false return VDR retries only every ~100 ms, which slows start and seek.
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
    // Skindesigner can call this on the main thread during an in-flight ATTA.
    if (!IsHardwareReady() || !display) [[unlikely]] {
        return;
    }
    // On a size change the decoder rebuilds the VPP chain to emit framebuffers pre-sized for the new rect.
    const bool needsFilterRebuild = display->SetVideoRect(rect);
    if (needsFilterRebuild) {
        dsyslog("vaapivideo/device: ScaleVideo(%d,%d %dx%d) -- rebuilding the graph", rect.X(), rect.Y(), rect.Width(),
                rect.Height());
    }
    if (needsFilterRebuild && decoder) {
        decoder->RequestFilterRebuild();
    }
}

auto cVaapiDevice::SetVideoDisplayFormat(eVideoDisplayFormat VideoDisplayFormat) -> void {
    // cDevice picks the DVD subpicture variant for the TV shape in Setup.VideoFormat, 4:3 by default. This device shows
    // every picture in its own shape, so a wide display takes the wide variant; pan&scan would put a 16:9 menu's
    // highlights beside their buttons.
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
        // cDvbPlayer::Goto(..., Still) calls Play() only when paused, so after a mark-jump out of FF/REW
        // PlayVideo()/Poll() would trick-pace the still frames.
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
        // Raw PES buffer: PlayVideo() takes one start-code-prefixed packet per call.
        int offset = 0;
        while (offset < Length) {
            const int remaining = Length - offset;
            if (remaining < 9 || Data[offset] != 0x00 || Data[offset + 1] != 0x00 || Data[offset + 2] != 0x01)
                [[unlikely]] {
                break;
            }
            const int pesField = (Data[offset + 4] << 8) | Data[offset + 5];
            const int pesLength = (pesField > 0) ? std::min(pesField + 6, remaining) : remaining;
            if (pesLength < 9) [[unlikely]] {
                break;
            }
            (void)PlayVideo(Data + offset, pesLength);
            offset += pesLength;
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
    // VDR calls Freeze() before a slow trick but not before fast FF/REW, so paused implies slow mode.
    const bool fast = !paused.load(std::memory_order_relaxed);

    // Not every trick starts with a Clear(), and the previous position would fake the first step's content distance.
    // BEFORE the release-store GetSTC() pairs with: a reader seeing the new speed never reads the old position.
    trickAudioPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    trickSpeed.store(Speed, std::memory_order_release);

    // A candidate armed just before would apply on the first tick after the trick, possibly to different content.
    DisarmMode();

    if (decoder) [[likely]] {
        decoder->SetTrickSpeed(Speed, Forward, fast);
        // Slow motion moves the picture again. `paused` stays set, marking slow mode; a bare Freeze() holds it again.
        decoder->SetDevicePaused(false);
    }

    // VDR's Mute() follows too late: ~100-200 ms would play after the trick command. DropOutput() keeps the clock,
    // which the >5 s PTS-jump guard in cAudioProcessor::Action() resets on trick exit.
    if (audioProcessor) [[likely]] {
        audioProcessor->DropOutput();
    }
}

// ============================================================================
// === cDevice OVERRIDES (protected) ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::CanReplay() const -> bool {
    return (attachState.load(std::memory_order_acquire) == 2) && decoder && decoder->IsInitialized();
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
        tsyslog("vaapivideo/device: EOS drain requested -- video=%zu reserve=%zu display=%zu audio=%zu",
                decoder->GetQueueSize(), decoder->GetDecodedReserveSize(),
                display ? display->GetPendingDepth() : size_t{0},
                audioProcessor ? audioProcessor->GetPendingWorkSize() : size_t{0});
    }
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
    if (On) {
        rawVolumePending.store(true, std::memory_order_relaxed); // see SetVolumeDevice()
    }

    // --detached: attach on the first post-startup promotion. On failure fall through: VDR has already assigned
    // primaryDevice, and SVDRP ATTA can still recover a "detached primary".
    if (On && attachState.load(std::memory_order_acquire) == 0 && !drmPath.empty() &&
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
            // VDR frees the OSD provider at exit (cOsdProvider::Shutdown()), so create it once and reattach later. Its
            // pixel paths tolerate a null display, and skins probe SupportsTrueColor() in Start().
            if (auto *provider = cVaapiOsdProvider::GetInstance()) {
                if (display) {
                    provider->AttachDisplay(display.get());
                }
            } else {
                cVaapiOsdProvider::Register(display.get());
            }
        } else {
            esyslog("vaapivideo/device: failed to activate as primary device");
        }
    } else {
        isyslog("vaapivideo/device: deactivated as primary device");
    }
}

[[nodiscard]] auto cVaapiDevice::PlayAudio(const uchar *Data, int Length, uchar Id) -> int {
    if (!Data || Length <= 0) [[unlikely]] {
        return Length;
    }

    // Trick audio is dropped; a video replay is paced by PlayVideo(), an audio-only one by PlayTrickAudio(). Ahead of
    // `paused`, as VDR freezes before a slow trick.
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

    // Id is a substream id only when VDR parsed a DVD substream header; on TS it is the stream id. The header must not
    // reach the decoder; its first byte repeats the id, which checks that ParsePes() found VDR's payload start.
    std::span<const uint8_t> payload{pes.payload, pes.payloadSize};
    const bool isSubstream = Data[3] == PES_STREAM_ID_PRIVATE && Id != PES_STREAM_ID_PRIVATE;
    if (isSubstream) {
        if (payload.size() <= PES_DVD_SUBSTREAM_HEADER_BYTES || payload.front() != Id) [[unlikely]] {
            return Length;
        }
        payload = payload.subspan(PES_DVD_SUBSTREAM_HEADER_BYTES);
    }

    // Dolby-entry switch in flight: other PES are still the OLD track's (see awaitDolbyUntilMs). AFTER ParsePes():
    // pre-CAM scrambled bytes form PES-shaped garbage whose random stream id must not time the gate out.
    if (const uint64_t awaitUntilMs = awaitDolbyUntilMs.load(std::memory_order_relaxed); awaitUntilMs != 0)
        [[unlikely]] {
        if (Data[3] == PES_STREAM_ID_PRIVATE) {
            awaitDolbyUntilMs.store(0, std::memory_order_relaxed); // the switch landed
        } else if (cTimeMs::Now() < awaitUntilMs) {
            return Length;
        } else {
            // A mux may carry its "dolby" track outside private_stream_1: trust the stream rather than mute it.
            awaitDolbyUntilMs.store(0, std::memory_order_relaxed);
            dsyslog("vaapivideo/device: no private_stream_1 within %llums of the dolby track switch -- "
                    "accepting stream id 0x%02x",
                    static_cast<unsigned long long>(DEVICE_TRACK_SWITCH_GRACE_MS), Id);
        }
    }

    pes.pts = UnwrapPesPts(pes.pts);
    if (const int64_t traceMs = startTrace.Fire(TRACE_AUDIO_PES); traceMs >= 0) [[unlikely]] {
        tsyslog("vaapivideo/device: trace +%lldms first audio PES -- pts=%lld bytes=%zu",
                static_cast<long long>(traceMs), static_cast<long long>(pes.pts), payload.size());
    }

    audioPesSeen.store(true, std::memory_order_relaxed);

    // A/V interleave sample, paired with the video feed's position at this instant.
    if (decoder) [[likely]] {
        decoder->NoteAudioPts(pes.pts);
    }

    AVCodecID currentCodec = audioCodecId.load(std::memory_order_relaxed);
    bool live = liveMode.load(std::memory_order_relaxed);

    // Sink escalation: decode failures without a single frame mean a misdetected codec. Reset the codec domain as a
    // track change does; clearing prevAudioCodec makes even a same-id confirmation log.
    if (currentCodec != AV_CODEC_ID_NONE && audioProcessor->TakeCodecRedetect()) [[unlikely]] {
        isyslog("vaapivideo/device: audio codec %s never produced a frame -- re-detecting",
                avcodec_get_name(currentCodec));
        audioFreshStart.store(false, std::memory_order_relaxed); // bytes of a misdetected era: no fast paths for them
        ResetAudioCodecState();
        ResetReplayAudioPts();
        prevAudioCodec.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
        audioProcessor->Clear();
        if (decoder) [[likely]] {
            decoder->NotifyAudioChange();
        }
        currentCodec = AV_CODEC_ID_NONE;
    }

    if (currentCodec == AV_CODEC_ID_NONE) {
        // An audio-only stream never reaches PlayVideo(), so latch liveMode on the first audio PES.
        if (!live) {
            live = Transferring();
            liveMode.store(live, std::memory_order_relaxed);
            if (decoder) {
                decoder->SetLiveMode(live);
            }
        }

        // A bump of audioDetectGen BEFORE this payload makes only the accumulated state (LATM window, held PES) stale;
        // one DURING it (the entryGen re-checks below) drops the payload too.
        const uint32_t entryGen = audioDetectGen.load(std::memory_order_relaxed);
        if (entryGen != audioDetectGenSeen) {
            audioDetectGenSeen = entryGen;
            audioDetectBuffer.clear();
            audioHeldPayload.clear();
        }

        // Payload first: only AAC-LATM needs the window (DEVICE_AUDIO_DETECT_BYTES).
        const AVCodecID dvdCodec = isSubstream ? DvdSubstreamCodec(Id) : AV_CODEC_ID_NONE;
        AudioDetection detected =
            dvdCodec != AV_CODEC_ID_NONE ? AudioDetection{.codecId = dvdCodec} : ::DetectAudioCodec(payload);
        bool detectedFromWindow = false;
        if (detected.codecId == AV_CODEC_ID_NONE) {
            audioDetectBuffer.insert(audioDetectBuffer.end(), payload.begin(), payload.end());
            if (audioDetectBuffer.size() > DEVICE_AUDIO_DETECT_BYTES) {
                audioDetectBuffer.erase(
                    audioDetectBuffer.begin(),
                    audioDetectBuffer.begin() +
                        static_cast<std::ptrdiff_t>(audioDetectBuffer.size() - DEVICE_AUDIO_DETECT_BYTES));
            }
            detected = ::DetectAudioCodec({audioDetectBuffer.data(), audioDetectBuffer.size()});
            detectedFromWindow = true;
        }
        const AVCodecID detectedCodec = detected.codecId;

        // A reset landed during the examination: the evidence belongs to the ended era.
        if (audioDetectGen.load(std::memory_order_relaxed) != entryGen) [[unlikely]] {
            return Length;
        }

        if (detectedCodec == AV_CODEC_ID_NONE) [[unlikely]] {
            // 2-of-2 means two CONSECUTIVE decisive payloads, or two false positives minutes apart could confirm.
            // TrueHD is exempt: PES between two major syncs find nothing, and its 32-bit sync is no short alias.
            if (audioCandidate.load(std::memory_order_relaxed) != AV_CODEC_ID_TRUEHD) {
                audioCandidate.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
                audioCandidateCount.store(0, std::memory_order_relaxed);
            }
            audioHeldPayload.clear();
            return Length;
        }

        // Confirmation policy: (1) certainty needs TWO corroborated frames, as one misdetects; (2) an in-session "audi
        // N" switch can deliver ONE complete PES of the OLD PID first, so the evidence must span two payloads. On a
        // FRESH stream (2) is void: a `chained` detection (two linked frame headers in this payload) confirms at once,
        // ~25-100 ms sooner; else the 1-of-2 PES is HELD and fed once confirmed, so the wait costs no audio.
        const bool freshStart = audioFreshStart.load(std::memory_order_relaxed);
        // Window evidence is neither "chained in one PES" nor worth holding: the bytes ahead of it were never fed, so
        // the decoder would get a mid-frame fragment.
        const bool chainedFastConfirm = freshStart && detected.chained && !detectedFromWindow;
        // A scrub re-confirms the same codec on every Clear(), so the logs below fire only on a change.
        const bool codecChanged = detectedCodec != prevAudioCodec.load(std::memory_order_relaxed);

        // For EVERY decisive payload: a disagreeing one retires the candidate AND its held PES.
        if (detectedCodec == audioCandidate.load(std::memory_order_relaxed)) {
            audioCandidateCount.fetch_add(1, std::memory_order_relaxed);
        } else {
            audioCandidate.store(detectedCodec, std::memory_order_relaxed);
            audioCandidateCount.store(1, std::memory_order_relaxed);
            audioHeldPayload.clear();
        }
        if (detectedCodec == AV_CODEC_ID_TRUEHD) {
            audioDetectBuffer.clear(); // a major sync the window found must not vote twice
        }

        if (const int candidateCount = audioCandidateCount.load(std::memory_order_relaxed);
            !chainedFastConfirm && candidateCount < 2) {
            if (codecChanged) {
                dsyslog("vaapivideo/device: detected audio codec %s -- awaiting confirmation (%d/2)",
                        avcodec_get_name(detectedCodec), candidateCount);
            }
            if (freshStart && !detectedFromWindow) {
                audioHeldPayload.assign(payload.begin(), payload.end());
                audioHeldPts = pes.pts;
            }
            return Length;
        }

        audioCandidate.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
        audioCandidateCount.store(0, std::memory_order_relaxed);
        audioDetectBuffer.clear(); // capacity kept for the next stream

        if (!audioProcessor->OpenCodec(detectedCodec, detected.sampleRate, 2)) [[unlikely]] {
            esyslog("vaapivideo/device: failed to open audio codec %s", avcodec_get_name(detectedCodec));
            return Length;
        }

        // OpenCodec() can block tens of ms on an ALSA reopen and so outlive a resetting thread's Clear(): undo it here,
        // or the retired codec would keep its decoder and clock.
        if (audioDetectGen.load(std::memory_order_relaxed) != entryGen) [[unlikely]] {
            audioProcessor->Clear();
            return Length;
        }

        audioCodecId.store(detectedCodec, std::memory_order_relaxed);
        // Fresh-start credit covers the FIRST detection only; every later one is in-session.
        audioFreshStart.store(false, std::memory_order_relaxed);
        prevAudioCodec.store(detectedCodec, std::memory_order_relaxed);
        if (codecChanged) { // the only line to name it when OpenCodec() kept the decoder of the last channel
            const eTrackType type = GetCurrentAudioTrack();
            const tTrackId *const track = GetTrack(type);
            dsyslog("vaapivideo/device: confirmed audio codec %s -- output=%s track=%d pid=%u",
                    avcodec_get_name(detectedCodec), audioProcessor->IsPassthrough() ? "passthrough" : "PCM",
                    static_cast<int>(type), track != nullptr ? static_cast<unsigned>(track->id) : 0U);
        }
        if (const int64_t traceMs = startTrace.Fire(TRACE_AUDIO_CODEC); traceMs >= 0) [[unlikely]] {
            // A held 1-of-2 payload is fed ahead of this PES, so its pts anchors the master clock.
            const int64_t firstPts = audioHeldPayload.empty() ? pes.pts : audioHeldPts;
            tsyslog("vaapivideo/device: trace +%lldms opened audio codec %s -- output=%s detection=%s pts=%lld",
                    static_cast<long long>(traceMs), avcodec_get_name(detectedCodec),
                    audioProcessor->IsPassthrough() ? "passthrough" : "PCM", chainedFastConfirm ? "chained" : "2-of-2",
                    static_cast<long long>(firstPts));
        }

        // Re-arm freerun: a cold-VPP stall (GPU firmware load on first use) must not anchor sync to a clock ~5 s ahead.
        if (decoder) [[likely]] {
            decoder->NotifyAudioChange();
        }

        if (!audioHeldPayload.empty()) {
            audioProcessor->EnqueueData(audioHeldPayload.data(), audioHeldPayload.size(), audioHeldPts);
            audioHeldPayload.clear(); // capacity kept: the next stream start refills the same one PES
        }
    }

    // The no-video grace expired. Only raise the flag, as PollRadioSplash() must take the Channels lock. Acquire pairs
    // with SetPlayMode()'s release, publishing radioBlackTimer's deadline.
    if (radioBlackPending.load(std::memory_order_acquire) && radioBlackTimer.TimedOut()) [[unlikely]] {
        radioBlackPending.store(false, std::memory_order_relaxed);
        if (videoCodecId.load(std::memory_order_relaxed) == AV_CODEC_ID_NONE) {
            radioCheckPending.store(true, std::memory_order_release);
        }
    }

#if APIVERSNUM < 30014
    // At EOF cDvbPlayer re-pushes the last PES. Decoding the repeats keeps the DAC clock running, so radio replay never
    // hits VDR's StuckAtEof; dropped, the tail drains and replay stops. Audio PTS rises strictly, so a repeat is a
    // re-push.
    if (!live && pes.pts != AV_NOPTS_VALUE && pes.pts == lastReplayAudioPts.load(std::memory_order_relaxed))
        [[unlikely]] {
        return Length;
    }
#endif

    // Replay backpressure, so the queue never tail-drops into PTS gaps. Live always accepts.
    if (!live && audioProcessor->IsQueueFull(AUDIO_QUEUE_HIGHWATER)) [[unlikely]] {
        return 0;
    }

    if (!live) {
        NoteDataAfterEosDrain();
    }
    audioProcessor->EnqueueData(payload.data(), payload.size(), pes.pts);
#if APIVERSNUM < 30014
    if (!live && pes.pts != AV_NOPTS_VALUE) {
        lastReplayAudioPts.store(pes.pts, std::memory_order_relaxed);
    }
#endif
    return Length;
}

[[nodiscard]] auto cVaapiDevice::PlayVideo(const uchar *Data, int Length) -> int {
    if (!Data || Length <= 0) [[unlikely]] {
        return Length;
    }

    // Paused + trick is slow motion (VDR freezes before a slow TrickSpeed()); paused alone blocks.
    if (paused.load(std::memory_order_relaxed) && trickSpeed.load(std::memory_order_relaxed) == 0) [[unlikely]] {
        return Length;
    }

    if (!decoder || !decoder->IsInitialized()) [[unlikely]] {
        return Length;
    }

    radioBlackPending.store(false, std::memory_order_relaxed);
    // Any video PES, even scrambled, ends radio-splash ownership; else the decoder tick could repaint the splash over a
    // late video stream or the encrypted notice.
    radioSplashActive.store(false, std::memory_order_relaxed);

    auto pes = ParsePes({Data, static_cast<size_t>(Length)});
    if (!pes.isVideo || pes.payloadSize == 0) [[unlikely]] {
        return Length;
    }
    pes.pts = UnwrapPesPts(pes.pts);

    if (startTrace.IsPending(TRACE_VIDEO_KEY)) [[unlikely]] {
        traceVideoPesCount.fetch_add(1, std::memory_order_relaxed);
        if (const int64_t traceMs = startTrace.Fire(TRACE_VIDEO_PES); traceMs >= 0) {
            tsyslog("vaapivideo/device: trace +%lldms first video PES -- pts=%lld bytes=%zu",
                    static_cast<long long>(traceMs), static_cast<long long>(pes.pts), pes.payloadSize);
        }
    }

    const AVCodecID currentCodec = videoCodecId.load(std::memory_order_relaxed);
    bool live = liveMode.load(std::memory_order_relaxed);

    if (currentCodec == AV_CODEC_ID_NONE) [[unlikely]] {
        // Latched here, not in SetPlayMode(): the cTransfer may not exist yet at that point.
        live = Transferring();
        liveMode.store(live, std::memory_order_relaxed);
        decoder->SetLiveMode(live);

        const AVCodecID detectedCodec = ::DetectVideoCodec({pes.payload, pes.payloadSize});
        if (detectedCodec == AV_CODEC_ID_NONE) [[unlikely]] {
            return Length;
        }

        // The detector fires only on a keyframe PES carrying parameter sets: the first decodable picture, whose PES
        // ordinal is the GOP position the switch landed on.
        if (const int64_t traceMs = startTrace.Fire(TRACE_VIDEO_KEY); traceMs >= 0) [[unlikely]] {
            tsyslog("vaapivideo/device: trace +%lldms first keyframe PES -- codec=%s pts=%lld video_pes=%u",
                    static_cast<long long>(traceMs), avcodec_get_name(detectedCodec), static_cast<long long>(pes.pts),
                    traceVideoPesCount.load(std::memory_order_relaxed));
        }

        // Deliberately NO "await a second detection" guard: it would cost a full GOP per switch (0.6-0.9 s DVB, seconds
        // on long-GOP IPTV). The stale PES it would catch cannot occur in VDR 2.x transfer mode: detach resets the
        // TS-to-PES assemblers before the tuner moves, and dvb/satip/iptv clear their TS rings in OpenDvr(). A genuine
        // mismatch still surfaces through the decoder's starvation tiers.

        // Wait for in-band config: H.264/HEVC need the SPS bit depth/profile for backend selection, MPEG-2
        // progressive_sequence for the deinterlace verdict (WantsDeinterlace()). DVB repeats both every GOP.
        VideoStreamInfo info;
        info.codecId = detectedCodec;
        if (detectedCodec == AV_CODEC_ID_MPEG2VIDEO || detectedCodec == AV_CODEC_ID_H264 ||
            detectedCodec == AV_CODEC_ID_HEVC) {
            info = ::ProbeVideoSps(detectedCodec, {pes.payload, pes.payloadSize});
            if (!info.hasSps || (detectedCodec == AV_CODEC_ID_MPEG2VIDEO && !info.hasInterlaceInfo)) [[unlikely]] {
                return Length;
            }
        }

        if (!decoder->OpenCodecWithInfo(info)) [[unlikely]] {
            esyslog("vaapivideo/device: failed to open video codec %s", avcodec_get_name(detectedCodec));
            return Length;
        }

        videoCodecId.store(detectedCodec, std::memory_order_relaxed);
        // Live only: in a pre-TS PES recording a PES end is no access-unit end.
        firstReleasePending.store(live, std::memory_order_relaxed);
        ResetNoVideoMonitors(); // neither no-video screen may repaint over the decoding video
        if (const int64_t traceMs = startTrace.Fire(TRACE_VIDEO_CODEC); traceMs >= 0) [[unlikely]] {
            // As in the decoder's first-frame line; MPEG-2's sequence header carries no profile.
            const char *profileName = avcodec_profile_name(detectedCodec, info.profile);
            // The header only ever proves "interlaced": its silence says nothing, the first frame does.
            tsyslog("vaapivideo/device: trace +%lldms opened video codec %s -- profile='%s' bits=%d%s pts=%lld",
                    static_cast<long long>(traceMs), avcodec_get_name(detectedCodec),
                    profileName != nullptr ? profileName : "unknown", info.bitDepth == BitDepth::k10 ? 10 : 8,
                    info.streamInterlaced ? " interlaced=yes" : "", static_cast<long long>(pes.pts));
        }
    }

    // Replay backpressure: 0 makes VDR retry via Poll(). The trick-mode cap shows each keyframe at once.
    if (!live) [[unlikely]] {
        const int currentSpeed = trickSpeed.load(std::memory_order_relaxed);

        if (currentSpeed != 0) {
            if (!decoder->IsTrickFrameDue() || decoder->GetQueueSize() >= DECODER_TRICK_QUEUE_CAPACITY) {
                return 0;
            }
        } else if (decoder->IsQueueFull() || decoder->IsInTrickMode()) {
            // Play()'s exit grace: the depth-1 trick queue would drop the resumed feed, as slow motion never flushes.
            return 0;
        }
        NoteDataAfterEosDrain(); // accepted from here on: every path below enqueues
    }

    // First keyframe after a live codec open: the parser holds an AU until the NEXT AU's start code, for the first
    // picture the next PES (a frame period on DVB, a delivery burst on IPTV). In a TS the PES boundary IS the AU
    // boundary, so a PES shorter than VDR_PES_CHUNK_BYTES ends the picture: release now. A PES with a PTS is already
    // the next picture: disarm only.
    if (firstReleasePending.load(std::memory_order_relaxed)) [[unlikely]] {
        const bool opensAccessUnit = pes.pts != AV_NOPTS_VALUE;
        const bool opensCodec = currentCodec == AV_CODEC_ID_NONE; // the PES that opened the codec above
        if (opensAccessUnit && !opensCodec) {
            firstReleasePending.store(false, std::memory_order_relaxed);
        } else {
            decoder->EnqueueData(pes.payload, pes.payloadSize, pes.pts);
            if (Length < VDR_PES_CHUNK_BYTES) {
                firstReleasePending.store(false, std::memory_order_relaxed);
                decoder->ReleaseAccessUnit();
            }
            return Length;
        }
    }

    decoder->EnqueueData(pes.payload, pes.payloadSize, pes.pts);
    return Length;
}

[[nodiscard]] auto cVaapiDevice::Ready() -> bool { return attachState.load(std::memory_order_acquire) != 1; }

auto cVaapiDevice::SetAudioTrackDevice(eTrackType /*Type*/) -> void { HandleAudioTrackChange(/*enteringDolby=*/false); }

auto cVaapiDevice::SetDigitalAudioDevice(bool On) -> void { HandleAudioTrackChange(/*enteringDolby=*/On); }

[[nodiscard]] auto cVaapiDevice::SetPlayMode(ePlayMode PlayMode) -> bool {
    static constexpr std::array<const char *, 6> kModeNames{
        "pmNone", "pmAudioVideo", "pmAudioOnly", "pmAudioOnlyBlack", "pmVideoOnly", "pmExtern",
    };
    const auto index = static_cast<size_t>(PlayMode);
    dsyslog("vaapivideo/device: SetPlayMode(%s)", index < kModeNames.size() ? kModeNames.at(index) : "unknown");
    // VDR attaches the new player right after this call: "now" is the switch as the viewer sees it.
    const uint64_t switchMs = cTimeMs::Now();
    bool armStartTrace = false;
    bool armDisplayTrace = true;

    // The incoming stream's hooks re-arm the dolby-entry gate.
    DisarmMode();
    awaitDolbyUntilMs.store(0, std::memory_order_relaxed);

#if APIVERSNUM >= 30014
    CancelEosDrain("SetPlayMode()");
#endif

    // External player (vdr-mpv): release the hardware for it. DetachHardware(), not Detach(): its control is live, and
    // cControl::Shutdown() would double-free it.
    if (PlayMode == pmExtern_THIS_SHOULD_BE_AVOIDED) {
        if (attachState.load(std::memory_order_acquire) != 0) {
            isyslog(
                "vaapivideo/device: releasing the hardware -- SetPlayMode(pmExtern) hands it to an external player");
            DetachHardware();
            externActive.store(true, std::memory_order_release);
        }
        return true;
    }

    // Resume first: every mode below needs the subsystems DetachHardware() destroyed.
    if (externActive.exchange(false, std::memory_order_acq_rel) && attachState.load(std::memory_order_acquire) == 0 &&
        !drmPath.empty()) {
        isyslog("vaapivideo/device: taking the hardware back -- SetPlayMode(%s) ends pmExtern",
                index < kModeNames.size() ? kModeNames.at(index) : "unknown");
        if (!Attach()) [[unlikely]] {
            esyslog("vaapivideo/device: failed to take the hardware back after pmExtern");
            return false;
        }
    }

    // A stale Freeze() would block PlayVideo() in the new mode. VDR stops a paused playback with SetPlayMode(pmNone)
    // and NO Play(), so release the decoder/display hold too, or the next session overflows the reserve with no
    // picture. The flush below releases audio's pause.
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
            firstReleasePending.store(false, std::memory_order_relaxed);
            // The next session logs its codec once; scrub Clear()s keep this and stay silent.
            prevAudioCodec.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
            liveMode.store(false, std::memory_order_relaxed);
            trickSpeed.store(0, std::memory_order_release);
            trickAudioPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
            ResetReplayAudioPts(); // fresh session: no stale flush-repeat baseline
            if (decoder) [[likely]] {
                decoder->SetTrickSpeed(0);
                decoder->SetLiveMode(false);
                decoder->RequestCodecReopen();
            }
            // The new channel's first track hook must not dedup against the old one.
            lastHandledAudioTrack = ttNone;
            lastHandledAudioPid = 0;
            dolbyEntryUnresolved = false;
            // Manual zoom is per content. BEFORE the flush, so any rebuild after it sees Off.
            ResetZoom();
            FlushPlayback();
            ArmIdleModeRestore();
            // Opt-in: black during the switch gap instead of the previous channel's last frame.
            if (vaapiConfig.clearOnChannelSwitch.load(std::memory_order_relaxed)) {
                static_cast<void>(SubmitBlackFrame());
            }
            break;
        case pmAudioOnly:
        case pmAudioOnlyBlack:
            // Radio: channel name and present EPG title over black, else scanout holds the previous channel's picture.
            ResetNoVideoMonitors(); // RefreshRadioSplash() below re-arms radioSplashActive
            ResetZoom();            // still a content change
            FlushPlayback();
            // A scrambled audio-only channel that never decodes gets the encrypted notice, not a silent splash.
            encryptedDeadlineMs.store(cTimeMs::Now() + DEVICE_ENCRYPTED_DELAY_MS, std::memory_order_relaxed);
            // radioSplashTimer belongs to the decoder tick, whose first refresh no-ops on the same event and arms it.
            RefreshRadioSplash(/*force=*/true);
            armStartTrace = true;
            armDisplayTrace = false; // radio has no video frame; the only commit would be a splash repaint
            break;
        case pmAudioVideo:
        case pmVideoOnly:
            // VDR emits pmNone first, so codec state is clean; liveMode latches on the first PES.
            ResetNoVideoMonitors(); // re-armed below for the no-video grace
            ResetZoom();            // before the flush, in case pmNone was skipped
            FlushPlayback();
            // No video within the grace: PlayAudio() flags it. The release publishes radioBlackTimer's deadline.
            radioBlackTimer.Set(DEVICE_ENCRYPTED_DELAY_MS);
            radioBlackPending.store(true, std::memory_order_release);
            // The encrypted notice is canceled by any opened codec and painted only on an encrypted channel.
            encryptedDeadlineMs.store(cTimeMs::Now() + DEVICE_ENCRYPTED_DELAY_MS, std::memory_order_relaxed);
            armStartTrace = true;
            break;
        default:
            ResetNoVideoMonitors(); // pmExtern or unknown: not this device's scanout
            break;
    }
    if (armStartTrace) {
        // Nothing stale precedes the first audio PES, so the detection fast paths apply.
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
    // curve and mute: too loud. Only that raw value is mapped: a fixed VDR passes untouched.
    if (rawVolumePending.exchange(false, std::memory_order_relaxed) && Volume == Setup.CurrentVolume) {
        Volume = IsMute() ? 0 : VdrDeviceVolume(Volume);
    }
    // Cached: VDR sends the volume only on a change, so a later ATTA's renderer would play at unity until the next key.
    // The lock pairs with AttachHardware()'s publish: either it applies this value, or this sees the device ready.
    const cMutexLock volumeLock(&audioVolumeMutex);
    audioVolume.store(Volume, std::memory_order_relaxed);
    if (IsHardwareReady() && audioProcessor) [[likely]] {
        audioProcessor->SetVolume(Volume);
    }
}

// ============================================================================
// === HARDWARE ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::AttachHardware() -> bool {
    // Any thread: main (Initialize()), SVDRP (ATTA) or that of a primary promotion. The final attachState.store(2,
    // release) publishes the subsystem pointers and the OSD size to readers behind IsHardwareReady(). The player path
    // starts only after ATTA returns, through cControl, which supplies its own happens-before.
    int expected = 0;
    if (!attachState.compare_exchange_strong(expected, 1)) [[unlikely]] {
        esyslog("vaapivideo/device: cannot attach -- already attached (state=%d)", expected);
        return false;
    }

    // A failed attach leaves the auto-latched connector behind; the retry would treat it like a pinned -c.
    if (!connectorUserSupplied) {
        connectorName.clear();
    }

    // Before OpenHardware(), which can take master only once logind has revoked the other session's. Non-fatal: the
    // open succeeds whenever nobody else holds the display.
    (void)ActivateOwnVt();

    if (!OpenHardware()) [[unlikely]] {
        esyslog("vaapivideo/device: failed to open the DRM/VAAPI hardware");
        attachState.store(0, std::memory_order_release);
        return false;
    }

    ResetHdmiAudio();

    // The decoder last: its thread uses raw pointers to the other two on every frame.
    audioProcessor = std::make_unique<cAudioProcessor>();
    if (!audioProcessor->Initialize(audioDevice)) [[unlikely]] {
        esyslog("vaapivideo/device: failed to initialize the audio");
        audioProcessor.reset();
        CloseHardware();
        attachState.store(0, std::memory_order_release);
        return false;
    }

    display = std::make_unique<cVaapiDisplay>();
    // Before Initialize(): its first modeset already programs the link depth, so 10-bit costs no second retrain.
    display->SetDeepColorLink(vaapiContext.caps.vppP010 &&
                              vaapiConfig.deepColor.load(std::memory_order_relaxed) == DeepColorMode::Auto);
    if (!display->Initialize(drmFd, vaapiContext.hwDeviceRef.get(), crtcId, connectorId, activeMode)) [[unlikely]] {
        esyslog("vaapivideo/device: failed to initialize the display");
        display.reset();
        audioProcessor->Shutdown();
        audioProcessor.reset();
        CloseHardware();
        attachState.store(0, std::memory_order_release);
        return false;
    }

    // Starts codec-less; PlayVideo() opens the codec on the first PES.
    decoder = std::make_unique<cVaapiDecoder>(display.get(), &vaapiContext);
    // Set before Initialize() starts the thread. It ticks every ~100 ms even when a scrambled channel delivers no PES.
    decoder->SetLoopTickCallback([this]() -> void {
        PollEncryptedNotice();
        PollRadioSplash();
        PollHeldStill();
        PollPendingDisplayMode();
    });
    // Live TV and recordings learn the frame rate only once FFmpeg has parsed the VUI, so the chain reports it.
    decoder->SetFormatCallback([this](uint32_t width, uint32_t height, uint32_t rateMilliHz) -> void {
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
        attachState.store(0, std::memory_order_release);
        return false;
    }

    decoder->SetAudioProcessor(audioProcessor.get()); // A/V sync clock source

    // Optional: without it the ambient light just stays dark.
    hyperion = std::make_unique<cHyperionClient>(display.get(), vaapiContext.hwDeviceRef.get());
    if (!hyperion->Initialize()) [[unlikely]] {
        hyperion.reset();
    }

    pip->Attach(display.get(), &vaapiContext);

    // MakePrimaryDevice() may query GetOsdSize() before any repaint fills the cache.
    osdWidth = static_cast<int>(display->GetOutputWidth());
    osdHeight = static_cast<int>(display->GetOutputHeight());

    {
        // Under SetVolumeDevice()'s lock: a volume key during the attach either lands in the cache before this read or
        // sees the device ready.
        const cMutexLock volumeLock(&audioVolumeMutex);
        audioProcessor->SetVolume(audioVolume.load(std::memory_order_relaxed));
        attachState.store(2, std::memory_order_release);
    }
    ResetZoom(); // fresh hardware begins at Off
    isyslog("vaapivideo/device: attached -- drm='%s' audio='%s'", drmPath.c_str(), audioDevice.c_str());

    // The startup splash covers the console at once.
    static_cast<void>(SubmitBlackFrame(tr("VDR with vaapivideo is getting ready...")));

    return true;
}

auto cVaapiDevice::CloseHardware() -> void {
    vaapiContext.hwDeviceRef.reset();
    vaapiContext.drmFd = -1; // borrowed copy; closed below

    if (drmFd >= 0) {
        close(drmFd);
        drmFd = -1;
    }
}

auto cVaapiDevice::DestroySubsystems() -> void {
    // Reverse of AttachHardware(): the PIP, Hyperion and decoder threads hold raw pointers to what is freed later.
    pip->Detach();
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
    // Leave "ready" first, so the main-thread OSD/skin readers stop dereferencing the subsystems before they are freed.
    // 1, not 0: a racing AttachHardware() CAS expects 0.
    attachState.store(1, std::memory_order_release);

    // While the components are alive: a detach mid-startup would leave milestones armed for a gone stream.
    DisarmStartTrace();
    DetachAllReceivers();

    if (auto *provider = cVaapiOsdProvider::GetInstance()) {
        provider->DetachDisplay();
    }

    DestroySubsystems();

    // VDR may keep cVaapiOsd objects alive past this point; the kernel refs of their mmap'd dumb buffers would block
    // drmDropMaster()/close().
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
    firstReleasePending.store(false, std::memory_order_relaxed);
    // No SetPlayMode() clears them on the DETA path, and a stale flag would fire on the next stream.
    ResetNoVideoMonitors();
    ClearStill(); // the next display starts at mode generation 0, which a held still would take for a change
    ResetAudioCodecState();
    ResetReplayAudioPts();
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
    osdModeGen = 0;

    // The next attach re-enumerates, as the sink may have moved.
    {
        const cMutexLock lock(&displayModeMutex);
        connectorModes.clear();
        modeCandidates.clear();
        defaultMode = {};
        DisarmModeLocked();
        modeIdleRestoreDueMs.store(0, std::memory_order_release);
        lastModeChangeMs = 0;
        lastRequest = {};
    }

    // Pinning an auto-detected connector would make the next attach fail if the sink moved.
    if (!connectorUserSupplied) {
        connectorName.clear();
    }

    attachState.store(0, std::memory_order_release);
}

[[nodiscard]] auto cVaapiDevice::LoadGpuCaps(std::string_view renderNode) -> bool {
    // std::nullopt means no render node, VADisplay or VPP entrypoint. Without HW decode profiles OpenCodecWithInfo()
    // falls back to SW decode per codec.
    auto probed = ProbeGpuCaps(renderNode);
    if (!probed) [[unlikely]] {
        return false;
    }
    vaapiContext.caps = std::move(*probed);
    return true;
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

    if (!SelectDrmConnector()) [[unlikely]] {
        close(drmFd);
        drmFd = -1;
        return false;
    }

    // VAAPI needs the render node; drmGetDevice2() resolves the one matching the open card node.
    ::drmDevicePtr rawDeviceInfo = nullptr;
    if (const int ret = drmGetDevice2(drmFd, 0, &rawDeviceInfo); ret != 0 || !rawDeviceInfo) [[unlikely]] {
        esyslog("vaapivideo/device: drmGetDevice2 failed: %s", std::strerror(-ret));
        close(drmFd);
        drmFd = -1;
        return false;
    }

    std::unique_ptr<::drmDevice, FreeDrmDevice> deviceInfo{rawDeviceInfo};

    if (!(deviceInfo->available_nodes & (1 << DRM_NODE_RENDER)) || !deviceInfo->nodes[DRM_NODE_RENDER]) [[unlikely]] {
        esyslog("vaapivideo/device: no render node on '%s'", drmPath.c_str());
        close(drmFd);
        drmFd = -1;
        return false;
    }

    const std::string renderNode = deviceInfo->nodes[DRM_NODE_RENDER];
    dsyslog("vaapivideo/device: using render node '%s'", renderNode.c_str());

    AVBufferRef *hwDeviceRef = nullptr;
    const int ret = av_hwdevice_ctx_create(&hwDeviceRef, AV_HWDEVICE_TYPE_VAAPI, renderNode.c_str(), nullptr, 0);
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

    vaapiContext.hwDeviceRef.reset(hwDeviceRef);
    vaapiContext.drmFd = drmFd;

    if (!LoadGpuCaps(renderNode)) [[unlikely]] {
        esyslog("vaapivideo/device: no usable VA-API video processing -- this GPU cannot run the plugin");
        CloseHardware();
        return false;
    }

    return true;
}

namespace {

constexpr int DEVICE_HDMI_IDLE_POLL_MS = 50; ///< Runtime-PM poll cadence during the idle wait
/// ResetHdmiAudio() wait for the card to power down: snd_hda_intel's usual power_save of 1 s plus the autosuspend
/// delay, with headroom. A card held by another client is left as it is.
constexpr uint64_t DEVICE_HDMI_IDLE_TIMEOUT_MS = 4000;

/// Closes a stdio stream that was only read, so a close error loses nothing.
struct CloseFile {
    auto operator()(std::FILE *file) const noexcept -> void { (void)std::fclose(file); } ///< Ignores the result
};

/// Property id of @p name on DRM object @p objectId, or 0 when the object has no such property.
[[nodiscard]] auto FindDrmPropId(int fd, uint32_t objectId, uint32_t objectType, std::string_view name) -> uint32_t {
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

/// Runtime-PM state of the controller behind ALSA card @p card ("active", "suspended", ...); empty when sysfs has none.
[[nodiscard]] auto ReadCardPowerState(int card) -> std::string {
    return ReadSysfsLine(std::format("/sys/class/sound/card{}/device/power/runtime_status", card));
}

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

auto cVaapiDevice::ResetHdmiAudio() -> void {
    // Only a controller that runtime-suspends can be reset; with power_save=0 the HDA codecs never power down, and the
    // wait would only add a black screen.
    const int card = ResolveHdmiAlsaCard(audioDevice);
    if (card < 0 || ReadCardPowerState(card).empty()) {
        return;
    }
    if (ReadSysfsLine("/sys/module/snd_hda_intel/parameters/power_save") == "0") {
        dsyslog("vaapivideo/device: HDMI audio reset skipped -- snd_hda_intel power_save is 0");
        return;
    }

    // Off, not just blanked: while the sink is connected, the HDMI codec's silent stream keeps the card awake.
    const uint32_t activePropId = FindDrmPropId(drmFd, crtcId, DRM_MODE_OBJECT_CRTC, "ACTIVE");
    cAtomicRequest request;
    request.AddProp(crtcId, activePropId, 0);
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
    while (state != "suspended" && elapsed.Elapsed() < DEVICE_HDMI_IDLE_TIMEOUT_MS) {
        cCondWait::SleepMs(DEVICE_HDMI_IDLE_POLL_MS);
        state = ReadCardPowerState(card);
    }
    if (state == "suspended") {
        isyslog("vaapivideo/device: HDMI audio reset -- card %d powered down after %llums", card,
                static_cast<unsigned long long>(elapsed.Elapsed()));
    } else {
        isyslog("vaapivideo/device: HDMI audio reset incomplete -- card %d still %s after %llums (another client holds "
                "it, or power_save is 0)",
                card, state.c_str(), static_cast<unsigned long long>(DEVICE_HDMI_IDLE_TIMEOUT_MS));
    }
}

[[nodiscard]] auto cVaapiDevice::SelectDrmConnector() -> bool {

    if (drmSetClientCap(drmFd, DRM_CLIENT_CAP_ATOMIC, 1) != 0) [[unlikely]] {
        esyslog("vaapivideo/device: drmSetClientCap(ATOMIC) failed on '%s': %s", drmPath.c_str(), std::strerror(errno));
        return false;
    }
    // Before the connector queries: without it the kernel masks DRM_MODE_FLAG_PIC_AR_* out of every mode, so the aspect
    // gate would drop the anamorphic CEA SD timings as 1.25:1 rasters. ATOMIC implies this cap in every kernel so far;
    // asking keeps the dependency visible.
    (void)drmSetClientCap(drmFd, DRM_CLIENT_CAP_ASPECT_RATIO, 1);
    // Adds a 3D twin of each timing the link can signal 3D on; programming one sends the HDMI 3D infoframe.
    (void)drmSetClientCap(drmFd, DRM_CLIENT_CAP_STEREO_3D, 1);

    std::unique_ptr<drmModeRes, FreeDrmResources> resources{drmModeGetResources(drmFd)};
    if (!resources) [[unlikely]] {
        esyslog("vaapivideo/device: drmModeGetResources failed: %s", std::strerror(errno));
        return false;
    }

    // Existence check only: fail fast without plane resources.
    if (!std::unique_ptr<drmModePlaneRes, FreeDrmPlaneResources>{drmModeGetPlaneResources(drmFd)}) [[unlikely]] {
        esyslog("vaapivideo/device: drmModeGetPlaneResources failed: %s", std::strerror(errno));
        return false;
    }

    // Pass 1: cached state. drmModeGetConnector() forces a DDC probe, 100-500 ms per disconnected port and seconds on a
    // CEC-standby sink.
    for (int i = 0; i < resources->count_connectors; ++i) {
        const std::unique_ptr<drmModeConnector, FreeDrmConnector> connector{
            drmModeGetConnectorCurrent(drmFd, resources->connectors[i])};
        if (TryAcceptConnector(connector.get(), false, resources.get())) {
            return true;
        }
    }

    // Pass 2, full DDC probe: cold cache (driver just loaded) or a sink that woke after the boot probe. A configured
    // name is pre-filtered on the cached connector, so the others cost no probe.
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
        esyslog("vaapivideo/device: connector '%s' on '%s' not found, not connected, or no idle CRTC left for it",
                connectorName.c_str(), drmPath.c_str());
    } else {
        esyslog("vaapivideo/device: no connected display on '%s', or no idle CRTC left for it", drmPath.c_str());
    }
    return false;
}

// The cached pass (allowModeFallback=false) accepts only an exact --resolution match, so a partial cached mode list
// cannot lock in PREFERRED/first before the full EDID probe finds the operator's mode.
[[nodiscard]] auto cVaapiDevice::TryAcceptConnector(drmModeConnector *connector, bool allowModeFallback,
                                                    drmModeRes *resources) -> bool {
    const auto targetWidth = vaapiConfig.display.GetWidth();
    const auto targetHeight = vaapiConfig.display.GetHeight();
    const auto targetRefreshHz = vaapiConfig.display.GetRefreshHz();

    if (!connector || connector->connection != DRM_MODE_CONNECTED || connector->count_modes == 0) {
        return false;
    }

    // Kernel-style name ("HDMI-A-1", "DP-2"), matched against -c.
    const char *typeName = drmModeGetConnectorTypeName(connector->connector_type);
    const auto name = std::format("{}-{}", typeName ? typeName : "Unknown", connector->connector_type_id);
    if (!connectorName.empty() && name != connectorName) {
        dsyslog("vaapivideo/device: skipping connector '%s' -- want '%s'", name.c_str(), connectorName.c_str());
        return false;
    }

    // Match --resolution within its integer-Hz bucket (the loose tolerance), nearest true rate first: a connector often
    // lists 59.94 AND 60.000, and drm_mode_vrefresh() rounds both to 60. Ties go to a PREFERRED timing.
    const drmModeModeInfo *bestMode = nullptr;
    uint32_t bestErrorPpm = 0;
    for (int modeIndex = 0; modeIndex < connector->count_modes; ++modeIndex) {
        const auto &mode = connector->modes[modeIndex];
        if (mode.hdisplay != targetWidth || mode.vdisplay != targetHeight ||
            (mode.flags & DRM_MODE_FLAG_3D_MASK) != 0) {
            continue;
        }
        const uint32_t errorPpm = RateErrorPpm(ModeRefreshMilliHz(mode), targetRefreshHz * 1000U);
        if (errorPpm > DEVICE_MODE_LOOSE_PPM) {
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
        for (int modeIndex = 0; modeIndex < connector->count_modes; ++modeIndex) {
            if (connector->modes[modeIndex].type & DRM_MODE_TYPE_PREFERRED) {
                activeMode = connector->modes[modeIndex];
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
        for (uint32_t propIndex = 0; propIndex < props->count_props; ++propIndex) {
            std::unique_ptr<drmModePropertyRes, FreeDrmProperty> prop{
                drmModeGetProperty(drmFd, props->props[propIndex])};
            // Not the legacy encoder_id walk, which can be stale on atomic drivers.
            if (prop && std::strcmp(prop->name, "CRTC_ID") == 0) {
                localCrtc = static_cast<uint32_t>(props->prop_values[propIndex]);
                break;
            }
        }
    }
    if (localCrtc == 0) {
        localCrtc = SelectIdleCrtc(drmFd, *resources, *connector);
    }
    if (localCrtc == 0) {
        if (allowModeFallback) { // the final pass
            dsyslog("vaapivideo/device: '%s' is connected, but no idle CRTC is left for it", name.c_str());
        }
        return false;
    }

    crtcId = localCrtc;
    connectorId = connector->connector_id;
    if (connectorName.empty()) {
        connectorName = name;
    }

    // The mode list serves runtime switching. Under displayModeMutex, as SVDRP MODE iterates it on its own thread.
    {
        const cMutexLock lock(&displayModeMutex);
        defaultMode = activeMode;
        connectorModes.assign(connector->modes, connector->modes + connector->count_modes);
        modeCandidates = BuildModeCandidates({connectorModes.data(), connectorModes.size()}, defaultMode);
    }

    isyslog("vaapivideo/device: selected display %ux%u@%.3fHz -- connector='%s' connector_id=%u crtc_id=%u",
            activeMode.hdisplay, activeMode.vdisplay, static_cast<double>(ModeRefreshMilliHz(activeMode)) / 1000.0,
            name.c_str(), connectorId, crtcId);
    LogModeCandidates({connectorModes.data(), connectorModes.size()}, {modeCandidates.data(), modeCandidates.size()});
    return true;
}

// ============================================================================
// === AUDIO CODEC DETECTION ===
// ============================================================================

auto cVaapiDevice::HandleAudioTrackChange(bool enteringDolby) -> void {
    // Both callers run inside cDevice::SetCurrentAudioTrack() under mutexCurrentAudioTrack, which serializes the dedup
    // state. The replay track switch bypasses them; Clear() resets the codec for it.

    // In mediaplayer mode cVaapiPlayer::SetAudioTrack() owns audio; this PES reset would only fight it.
    if (mediaplayerAudioActive.load(std::memory_order_acquire)) {
        return;
    }

    eTrackType type = ttNone;
    const tTrackId *track = nullptr;
    int dolbySlots = 0;

    if (enteringDolby) {
        // GetCurrentAudioTrack() still returns the OLD track: take the unique populated dolby slot. None or several
        // give ttNone; the reset still fires and PlayAudio() re-detects.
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
        // The dvd plugin selects its dolby track before the packets that register it, so that entry finds no slot. A
        // next entry finding exactly the track VDR assigned then is a re-selection, and a reset would cut the audio
        // mid-title. ttNone alone is no such evidence: an ambiguous entry or a session reset leaves it too.
        if (dolbyEntryUnresolved && track != nullptr && type == GetCurrentAudioTrack()) {
            dolbyEntryUnresolved = false;
            lastHandledAudioTrack = type;
            lastHandledAudioPid = static_cast<uint16_t>(track->id);
            dsyslog("vaapivideo/device: selected dolby track %d again -- pid=%u already plays", static_cast<int>(type),
                    lastHandledAudioPid);
            return;
        }
    } else {
        type = GetCurrentAudioTrack();
        track = GetTrack(type);
    }

    const auto pid = static_cast<uint16_t>(track ? track->id : 0);

    // ttNone is exempt, so the ambiguous-dolby fallback always resets. pid==0 is not: EnsureAudioTrack(Force=true)
    // selects an id-less ttAudioFirst slot (vdr/device.c), a real track state.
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

    // In-session switch: the next PES may still be the OLD PID's, completed in tsToPesAudio before the PID changed, so
    // the fresh-stream fast paths go. Also names the event: an encrypted channel's PMT retune replays the whole hook
    // sequence, which is no "switch".
    const bool inSession = audioPesSeen.load(std::memory_order_relaxed);
    if (inSession) {
        audioFreshStart.store(false, std::memory_order_relaxed);
    }
    const char *const event = inSession ? "switched to" : "selected";

    if (track == nullptr) {
        // VDR assigns the slot it means only after this call, so the codec line names it. Before the first packet VDR
        // selects anew for each track the channel registers, which is no news.
        if (inSession || dolbySlots == 0) {
            const std::string choice = dolbySlots == 0 ? std::format("a not yet registered {} track", kind)
                                                       : std::format("one of {} dolby tracks", dolbySlots);
            isyslog("vaapivideo/device: %s %s -- detecting its codec from the next packet", event, choice.c_str());
        }
    } else if (pid != 0) { // 0: VDR's interim id-less slot (see above), the real PID follows with the PMT
        // Only the fields the channel carries: most have no description, some no language.
        std::string detail = std::format("pid={}", pid);
        if (track->description[0] != '\0') {
            detail.insert(0, std::format("desc='{}' ", track->description));
        }
        if (track->language[0] != '\0') {
            detail.insert(0, std::format("lang={} ", track->language));
        }
        isyslog("vaapivideo/device: %s %s track %d -- %s", event, kind, static_cast<int>(type), detail.c_str());
    }
    // PlayTs() keeps routing the OLD PID while a dolby-entry hook runs (Clear() below can block tens of ms on the ALSA
    // mutex), so arm the stream-id gate. After the assignment at most one stale PES exists, which 2-of-2 covers. Stored
    // before the reset, so no PES slips through in between.
    awaitDolbyUntilMs.store(enteringDolby && inSession ? cTimeMs::Now() + DEVICE_TRACK_SWITCH_GRACE_MS : 0,
                            std::memory_order_relaxed);
    prevAudioCodec.store(AV_CODEC_ID_NONE, std::memory_order_relaxed); // log the codec line for the new track too
    ResetAudioCodecState();
    ResetReplayAudioPts();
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
    audioCandidate.store(AV_CODEC_ID_NONE, std::memory_order_relaxed);
    audioCandidateCount.store(0, std::memory_order_relaxed);
    // The feed thread owns the window and drops it on this move, so old-PID ES never corroborates new-PID ES.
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
    // One reference for both streams, which cross the wrap seconds apart in the mux. CAS: a Clear() between load and
    // store must not get the old timeline back.
    int64_t reference = pesPtsReference.load(std::memory_order_relaxed);
    while (true) {
        const int64_t unwrapped = reference == AV_NOPTS_VALUE ? pts : reference + PtsDiff(reference & MAX33BIT, pts);
        if (pesPtsReference.compare_exchange_weak(reference, unwrapped, std::memory_order_relaxed)) {
            return unwrapped;
        }
    }
}

// ============================================================================
// === PLAYBACK CONTROL ===
// ============================================================================

auto cVaapiDevice::FlushPlayback() -> void {
    lastFlushMs.store(cTimeMs::Now(), std::memory_order_relaxed);
    DisarmMode();

    cDevice::Clear();

#if APIVERSNUM >= 30014
    CancelEosDrain("Clear()");
#endif

    // trickSpeed is NOT reset: VDR calls Clear() at the start of trick play, and resetting would cancel it.

    // Kept, it would pin the radio STC where the trick stopped. Safe to reset: cDvbPlayer::Empty() reads GetSTC() for
    // its resume index BEFORE calling DeviceClear().
    trickAudioPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    ResetReplayAudioPts();
    // A seek may cross the wrap, a new channel has its own clock: the next PES starts the timeline.
    pesPtsReference.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
    // In-session as in HandleAudioTrackChange(). SetPlayMode() re-arms the flag after its flush.
    if (audioPesSeen.load(std::memory_order_relaxed)) {
        audioFreshStart.store(false, std::memory_order_relaxed);
    }

    // The only hook on the replay track switch: "audi N" calls cDvbPlayer::SetAudioTrack(), Goto(), Empty(),
    // DeviceClear() and so ends here; without the reset the old decoder would get the new track's bitstream and fall
    // silent. Safe against PlayAudio(): in replay both run under cDvbPlayer's thread lock, and audioDetectGen retires
    // any detection on other threads.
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

// ============================================================================
// === REPLAY FEED ===
// ============================================================================

#if APIVERSNUM >= 30014
auto cVaapiDevice::CancelEosDrain(const char *by) noexcept -> void {
    if (const uint64_t sinceMs = eosDrainSinceMs.exchange(0, std::memory_order_relaxed);
        sinceMs != 0 && sinceMs != DEVICE_EOS_DRAIN_REPORTED) {
        tsyslog("vaapivideo/device: EOS drain canceled by %s -- depth=%zu", by, GetPendingPlayoutDepth());
    }
}
#endif

[[nodiscard]] auto cVaapiDevice::HasFeedSpace(int currentSpeed) const -> bool {
    // The per-frame pacing timer keeps the feed from bursting past the display rate.
    if (currentSpeed != 0) {
        // Audio-only trick leaves the decoder queue empty; a depth check would only add packetMutex traffic to Poll().
        if (!IsPlayingVideo()) {
            return decoder->IsTrickFrameDue();
        }
        return decoder->IsTrickFrameDue() && decoder->GetQueueSize() < DECODER_TRICK_QUEUE_CAPACITY;
    }
    // Still in trick mode is Play()'s exit grace: wait it out, as PlayVideo() would refuse the data.
    return !decoder->IsQueueFull() && !decoder->IsInTrickMode() &&
           (!audioProcessor || !audioProcessor->IsQueueFull(AUDIO_QUEUE_HIGHWATER));
}

auto cVaapiDevice::NoteDataAfterEosDrain() noexcept -> void {
#if APIVERSNUM >= 30014
    // Left latched, the real EOF would skip its codec drain and lose the reorder tail. Load first: this runs per PES,
    // the store almost never.
    if (eosDrainSinceMs.load(std::memory_order_relaxed) != 0) [[unlikely]] {
        eosDrainSinceMs.store(0, std::memory_order_relaxed);
        tsyslog("vaapivideo/device: replay data after Drain() -- EOS drain re-armed");
    }
#endif
}

[[nodiscard]] auto cVaapiDevice::PlayTrickAudio(const uchar *Data, int Length) -> int {
    // Without video the decoder paces nothing: this is the only brake on cDvbPlayer's feed, and the only position.
    auto pes = ParsePes({Data, static_cast<size_t>(Length)});
    if (!pes.isAudio || pes.payloadSize == 0) [[unlikely]] {
        return Length; // nothing to pace on; swallow it so the player moves to the next frame
    }
    pes.pts = UnwrapPesPts(pes.pts); // the step distance must not span a wrap

    // On the seeking path one PES is one ~0.4 s content step, so gating these calls IS the trick speed. A mode's first
    // step has no reference and passes.
    const int64_t prevPts = trickAudioPts.load(std::memory_order_relaxed);
    if (decoder && !decoder->TakeTrickStep(pes.pts, prevPts)) {
        return 0; // hold still running: VDR parks on Poll(), which gates on the same deadline
    }
    if (pes.pts != AV_NOPTS_VALUE) {
        trickAudioPts.store(pes.pts, std::memory_order_relaxed);
    }
    return Length;
}

auto cVaapiDevice::ResetReplayAudioPts() noexcept -> void {
#if APIVERSNUM < 30014
    lastReplayAudioPts.store(AV_NOPTS_VALUE, std::memory_order_relaxed);
#endif
}

// ============================================================================
// === BLACK FRAMES AND NO-VIDEO SCREENS ===
// ============================================================================

[[nodiscard]] auto cVaapiDevice::BuildRadioSplashText(uint32_t &presentEventId) const -> std::string {
    // Line 1 "Channel N - Name", line 2 "start-end title". VDR's lock order: Channels before Schedules.
    presentEventId = 0;
    std::string text;
    // During replay CurrentChannel() is a stale live channel. A live-radio entry before liveMode latches gets plain
    // black, which PollRadioSplash() replaces.
    if (!liveMode.load(std::memory_order_relaxed)) {
        return text;
    }
    LOCK_CHANNELS_READ;
    const cChannel *channel = Channels->GetByNumber(cDevice::CurrentChannel());
    if (channel == nullptr) [[unlikely]] {
        return text;
    }
    text = FormatChannelLine(*channel); // line 1, as in the encrypted notice

    LOCK_SCHEDULES_READ;
    if (const cSchedule *schedule = Schedules->GetSchedule(channel); schedule != nullptr) {
        if (const cEvent *present = schedule->GetPresentEvent(); present != nullptr) {
            presentEventId = present->EventID();
            if (const char *title = present->Title(); title != nullptr && *title != '\0') {
                // GetTimeString() honors the user's 12/24 h setting.
                const cString start = present->GetTimeString();
                const cString end = present->GetEndTimeString();
                text += std::format("\n{}-{} {}", *start, *end, title);
            }
        }
    }
    return text;
}

[[nodiscard]] auto cVaapiDevice::IsChannelEncrypted() -> bool {
    LOCK_CHANNELS_READ;
    const cChannel *channel = Channels->GetByNumber(cDevice::CurrentChannel());
    return channel != nullptr && channel->Ca() != 0;
}

auto cVaapiDevice::PollEncryptedNotice() -> void {
    // Disarm only by CAS against the deadline seen here: a plain store could cancel a fresh re-arm by SetPlayMode().
    uint64_t deadlineMs = encryptedDeadlineMs.load(std::memory_order_relaxed);
    if (deadlineMs == 0) {
        return;
    }
    // Any decoding stream proves the CAM descrambles this service (see ShowEncryptedNotice()): disarm now.
    if (videoCodecId.load(std::memory_order_relaxed) != AV_CODEC_ID_NONE ||
        audioCodecId.load(std::memory_order_relaxed) != AV_CODEC_ID_NONE) {
        encryptedDeadlineMs.compare_exchange_strong(deadlineMs, 0, std::memory_order_relaxed);
        return;
    }
    if (cTimeMs::Now() < deadlineMs) {
        return; // still inside the grace period
    }
    // Only live broadcast: a recording just fails to decode, and CurrentChannel() is stale during replay.
    if (!Transferring()) {
        encryptedDeadlineMs.compare_exchange_strong(deadlineMs, 0, std::memory_order_relaxed);
        return;
    }
    // Claim the one-shot, then paint. Once the stream descrambles, its decoded frames replace the notice.
    if (encryptedDeadlineMs.compare_exchange_strong(deadlineMs, 0, std::memory_order_relaxed)) {
        ShowEncryptedNotice();
    }
}

auto cVaapiDevice::PollRadioSplash() -> void {
    // An encrypted channel belongs to the encrypted watchdog; a radio splash would flicker against it.
    if (radioCheckPending.exchange(false, std::memory_order_acq_rel) &&
        videoCodecId.load(std::memory_order_relaxed) == AV_CODEC_ID_NONE && !IsChannelEncrypted()) [[unlikely]] {
        isyslog("vaapivideo/device: no video stream -- radio mode, showing a black frame");
        RefreshRadioSplash(/*force=*/true);
        radioSplashTimer.Set(DEVICE_SPLASH_POLL_MS);
    }
    // Refresh "now playing" while the splash is up. Video ends radio mode: the decoder then owns the scanout.
    if (radioSplashActive.load(std::memory_order_relaxed) &&
        videoCodecId.load(std::memory_order_relaxed) == AV_CODEC_ID_NONE && radioSplashTimer.TimedOut()) [[unlikely]] {
        radioSplashTimer.Set(DEVICE_SPLASH_POLL_MS);
        RefreshRadioSplash(/*force=*/false);
    }
}

auto cVaapiDevice::RefreshRadioSplash(bool force) -> void {
    // Runs on the main thread (radio entry) and the decoder tick; shared state is atomic.
    uint32_t presentEventId = 0;
    const std::string text = BuildRadioSplashText(presentEventId);
    const uint32_t splashEventId = text.empty() ? DEVICE_SPLASH_EVENT_EMPTY : presentEventId;
    if (force) {
        // DIRTY matches no real key, so a failed forced submit is repainted by the next poll.
        radioSplashActive.store(true, std::memory_order_relaxed);
        radioSplashEventId.store(DEVICE_SPLASH_EVENT_DIRTY, std::memory_order_relaxed);
    } else if (splashEventId == radioSplashEventId.load(std::memory_order_relaxed)) {
        return; // nothing changed since the last paint
    }
    // The depicted key only once the frame is queued, so a failed submit stays DIRTY.
    const uint64_t gen = display ? display->GetModeGen() : 0;
    if (SubmitBlackFrame(text)) {
        radioSplashEventId.store(splashEventId, std::memory_order_relaxed);
        radioSplashGen.store(gen, std::memory_order_relaxed);
    }
}

auto cVaapiDevice::ResetNoVideoMonitors() noexcept -> void {
    // One funnel, so no lifecycle path forgets a field. DIRTY makes the next radio entry repaint.
    radioBlackPending.store(false, std::memory_order_relaxed);
    radioCheckPending.store(false, std::memory_order_relaxed);
    radioSplashActive.store(false, std::memory_order_relaxed);
    radioSplashEventId.store(DEVICE_SPLASH_EVENT_DIRTY, std::memory_order_relaxed);
    // Plain store, not CAS: a lifecycle boundary disarms WHATEVER is armed.
    encryptedDeadlineMs.store(0, std::memory_order_relaxed);
}

auto cVaapiDevice::ShowEncryptedNotice() -> void {
    // "Encrypted" means the CAM cannot descramble the channel at all. ANY decoding stream proves it can: a DVB service
    // scrambles under one ECM, so video a beat behind clear audio will follow.
    std::string text;
    int number = 0;
    {
        LOCK_CHANNELS_READ;
        const cChannel *channel = Channels->GetByNumber(cDevice::CurrentChannel());
        if (channel == nullptr) {
            return;
        }
        number = channel->Number();
        const bool decoding = videoCodecId.load(std::memory_order_relaxed) != AV_CODEC_ID_NONE ||
                              audioCodecId.load(std::memory_order_relaxed) != AV_CODEC_ID_NONE;
        if (decoding) {
            return;
        }
        if (channel->Ca() != 0) {
            text = std::format("{}\n{}", FormatChannelLine(*channel), trVDR("encrypted"));
        }
    }
    if (text.empty()) {
        // Nobody else reports a dead tuner: the screen just stays black. liveMode means a PES reached the codec
        // detection, which scrambled data does not.
        isyslog("vaapivideo/device: free-to-air channel %d plays nothing after %dms -- %s", number,
                DEVICE_ENCRYPTED_DELAY_MS,
                liveMode.load(std::memory_order_relaxed)
                    ? "data arrives, but no codec has opened yet"
                    : "no usable data arrives (no signal, wrong PIDs, or scrambled)");
        return;
    }
    isyslog("vaapivideo/device: encrypted channel %d plays nothing after %dms -- showing a notice", number,
            DEVICE_ENCRYPTED_DELAY_MS);
    // Stop the radio poll from repainting its splash over the notice.
    radioSplashActive.store(false, std::memory_order_relaxed);
    static_cast<void>(SubmitBlackFrame(text)); // one-shot notice; a transient submit failure just skips it
}

auto cVaapiDevice::SubmitBlackFrame(std::string_view centerText) -> bool {
    if (!display) [[unlikely]] {
        dsyslog("vaapivideo/device: no black frame -- detached");
        return false;
    }
    uint32_t outputWidth = 0;
    uint32_t outputHeight = 0;
    display->GetOutputGeometry(outputWidth, outputHeight);
    const auto w = static_cast<int>(outputWidth);
    const auto h = static_cast<int>(outputHeight);
    const auto canvas = AllocateBlackCanvas(w, h, AV_PIX_FMT_NV12); // nullptr before a mode is set
    if (!canvas) [[unlikely]] {
        dsyslog("vaapivideo/device: no black frame -- cannot create a %dx%d canvas", w, h);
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
    const std::string captionLabel = logCaption.empty() ? std::string{} : std::format(" -- caption='{}'", logCaption);
    dsyslog("vaapivideo/device: %s black frame %dx%d%s", queued ? "queued" : "dropped", w, h, captionLabel.c_str());
    return queued;
}

auto cVaapiDevice::SubmitSoftwareFrame(const AVFrame *swFrame, const HdrStreamInfo &hdrInfo) -> bool {
    if (!display || !vaapiContext.hwDeviceRef || swFrame == nullptr) [[unlikely]] {
        return false;
    }

    // A surface of its own: these paths run before or without the decoder's frame pool.
    auto frame = std::make_unique<VaapiFrame>();
    {
        // Released before SubmitFrame(): the display thread needs it to drain the queue.
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        if (const int ret = UploadFrame(vaapiContext.hwDeviceRef.get(), swFrame, frame->avFrame); ret < 0)
            [[unlikely]] {
            esyslog("vaapivideo/device: failed to upload the still frame: %s", AvErr(ret).data());
            return false;
        }
    }

    // Through the normal display path, so modeset and plane state behave as for a real frame.
    frame->synthetic = true; // not the stream's first picture: the display keeps its start trace armed
    // This bypasses the decoder's staging, and a connector left in another HDR state would misread the samples. Applied
    // atomically with this frame.
    display->SetHdrOutputState(hdrInfo);
    return display->SubmitFrame(std::move(frame), 100);
}

// ============================================================================
// === STREAM-START TRACE ===
// ============================================================================

auto cVaapiDevice::ArmStartTrace(uint64_t epochMs, bool withDisplay) -> void {
    if (!IsTraceEnabled()) {
        return;
    }
    // One epoch for every component, so the "+N ms" figures line up. Re-arming an undrained trace is deliberate:
    // leftover milestones would report against a dead epoch.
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
