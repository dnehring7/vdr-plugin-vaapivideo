// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file config.h
 * @brief Plugin configuration: resolution parsing + setup.conf load/store.
 */

#ifndef VDR_VAAPIVIDEO_CONFIG_H
#define VDR_VAAPIVIDEO_CONFIG_H

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/i18n.h>
#pragma GCC diagnostic pop

// ============================================================================
// === CONSTANTS ===
// ============================================================================

/// DVB PTS clock: 90 ticks per ms. Equals VDR's PTSTICKS / 1000 (remux.h); a static_assert in audio.cpp pins the
/// relationship. Kept literal here so config.h stays free of vdr/remux.h.
inline constexpr int64_t PTS_TICKS_PER_MS = 90;
/// Fallback aspect ratio for a zero display or mode height
inline constexpr double CONFIG_DISPLAY_ASPECT_DEFAULT = 16.0 / 9.0;
inline constexpr uint32_t CONFIG_DISPLAY_HEIGHT_DEFAULT = 1080;   ///< Output height without --resolution (px)
inline constexpr uint32_t CONFIG_DISPLAY_REFRESH_DEFAULT_HZ = 50; ///< Output refresh without --resolution (Hz)
inline constexpr uint32_t CONFIG_DISPLAY_WIDTH_DEFAULT = 1920;    ///< Output width without --resolution (px)
// DISPLAY_PRERENDER_CAPACITY lives in display.cpp, its only user, beside the underrun threshold derived from it.

// ============================================================================
// === DISPLAY CONFIGURATION ===
// ============================================================================

/// Default output mode, set once from --resolution. Not synchronized: every write happens before any
/// thread starts reading.
struct DisplayConfig {
    uint32_t outputHeight{CONFIG_DISPLAY_HEIGHT_DEFAULT};    ///< Output height (px)
    uint32_t outputWidth{CONFIG_DISPLAY_WIDTH_DEFAULT};      ///< Output width (px)
    uint32_t refreshRate{CONFIG_DISPLAY_REFRESH_DEFAULT_HZ}; ///< Output refresh rate (Hz)

    /// width/height ratio; CONFIG_DISPLAY_ASPECT_DEFAULT for a zero height.
    [[nodiscard]] auto GetAspectRatio() const noexcept -> double;
    [[nodiscard]] auto GetHeight() const noexcept -> uint32_t { return outputHeight; }     ///< Height (px)
    [[nodiscard]] auto GetRefreshRate() const noexcept -> uint32_t { return refreshRate; } ///< Refresh rate (Hz)
    [[nodiscard]] auto GetWidth() const noexcept -> uint32_t { return outputWidth; }       ///< Width (px)

    /// Parse and apply "WIDTHxHEIGHT@RATE"; logs via esyslog and returns false on any error.
    [[nodiscard]] auto ParseResolution(const char *resolutionStr) -> bool;
};

// ============================================================================
// === AUDIO PASSTHROUGH MODE ===
// ============================================================================

/// User policy for IEC61937 audio passthrough. Numeric values are part of the setup.conf
/// wire format -- do not renumber. See README for the full user-facing description.
enum class PassthroughMode : uint8_t {
    Auto = 0, ///< Passthrough iff the sink advertises support in the ELD
    On = 1,   ///< Force passthrough for every IEC61937-wrappable codec; ignore the ELD
    Off = 2,  ///< Never passthrough; always decode to PCM
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_PASSTHROUGH_MODE_COUNT = static_cast<int>(PassthroughMode::Off) + 1;

/// Lowercase label for a PassthroughMode. The *ModeName() functions are the one source for log lines (English)
/// and the setup menu and OSD (translated via TrLabel()); setup.conf stores the number. Every word is
/// trNOOP()-marked for xgettext except the bare "auto", which VDR's catalog translates well. "on" / "off" are the
/// plugin's own: VDR leaves them English in Italian and Spanish, and its feminine French forms mismatch "Zoom" and
/// "Passthrough".
[[nodiscard]] constexpr auto PassthroughModeName(PassthroughMode mode) noexcept -> const char * {
    switch (mode) {
        case PassthroughMode::Auto:
            return "auto";
        case PassthroughMode::On:
            return trNOOP("on");
        case PassthroughMode::Off:
            return trNOOP("off");
    }
    return "?"; // unreachable; keeps -Wreturn-type quiet
}

// ============================================================================
// === PCM CHANNEL MODE ===
// ============================================================================

/// User policy for decoded-PCM channel output (the non-passthrough path). Numeric values are part
/// of the setup.conf wire format -- do not renumber. Never fabricates surround from stereo (output is
/// capped by the decoded stream's channel count); mono is carried as stereo for HDMI/ALSA compatibility.
enum class PcmChannelMode : uint8_t {
    Auto = 0,         ///< Sink-driven: native multichannel up to the ELD's PCM channel cap, else stereo
    Stereo = 1,       ///< Always downmix decoded PCM to 2.0
    Multichannel = 2, ///< Force native multichannel; when no ELD is readable, trust the stream's layout
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_PCM_CHANNEL_MODE_COUNT = static_cast<int>(PcmChannelMode::Multichannel) + 1;

/// Lowercase label for a PcmChannelMode; same contract as PassthroughModeName().
[[nodiscard]] constexpr auto PcmChannelModeName(PcmChannelMode mode) noexcept -> const char * {
    switch (mode) {
        case PcmChannelMode::Auto:
            return "auto";
        case PcmChannelMode::Stereo:
            return trNOOP("stereo");
        case PcmChannelMode::Multichannel:
            return trNOOP("multichannel");
    }
    return "?"; // unreachable; keeps -Wreturn-type quiet
}

// ============================================================================
// === HDR PASSTHROUGH MODE ===
// ============================================================================

/// User policy for HDR10 / HLG output passthrough. Numeric values are part of the
/// setup.conf wire format -- do not renumber. See README for the full description.
enum class HdrMode : uint8_t {
    Auto = 0, ///< Passthrough iff stream is HDR AND GPU and sink both advertise HDR support
    On = 1,   ///< Force HDR output when the stream is HDR; skip the sink-capability gate
    Off = 2,  ///< Never passthrough; always the SDR BT.709 output path
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_HDR_MODE_COUNT = static_cast<int>(HdrMode::Off) + 1;

/// Lowercase label for an HdrMode; same contract as PassthroughModeName().
[[nodiscard]] constexpr auto HdrModeName(HdrMode mode) noexcept -> const char * {
    switch (mode) {
        case HdrMode::Auto:
            return "auto";
        case HdrMode::On:
            return trNOOP("on");
        case HdrMode::Off:
            return trNOOP("off");
    }
    return "?"; // unreachable; keeps -Wreturn-type quiet
}

// ============================================================================
// === 10-BIT OUTPUT ===
// ============================================================================

/// User policy for 10-bit SDR output. Numeric values are part of the setup.conf wire format -- do not renumber.
/// Auto widens the VPP output to P010 and raises the link to 10 bpc where the video plane, the connector and the
/// sink EDID allow it. The link depth follows this setting, not the stream: a stream change never retrains HDMI.
enum class DeepColorMode : uint8_t {
    Off = 0,  ///< NV12 output and an 8 bpc link for SDR (the default)
    Auto = 1, ///< P010 output and a 10 bpc link where the display can carry them
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_DEEP_COLOR_MODE_COUNT = static_cast<int>(DeepColorMode::Auto) + 1;

/// Lowercase label for a DeepColorMode; same contract as PassthroughModeName().
[[nodiscard]] constexpr auto DeepColorModeName(DeepColorMode mode) noexcept -> const char * {
    switch (mode) {
        case DeepColorMode::Off:
            return trNOOP("off");
        case DeepColorMode::Auto:
            return "auto";
    }
    return "?"; // unreachable; keeps -Wreturn-type quiet
}

// ============================================================================
// === VAAPI VPP DEINTERLACE MODES (internal, NOT a user option) ===
// ============================================================================

// The hardware (deinterlace_vaapi) modes, distinct from the user-facing DeinterlaceMode below: caps.cpp probes
// which ones the driver advertises, and filter.cpp's ClampDeinterlaceMode() maps the user's Hw* choice onto the
// best advertised one no better than it (Auto: the best advertised). Human labels live in DeinterlaceModeName(), never
// here.

/// VAAPI VPP deinterlace modes, numbered by descending quality so the numeric value IS the rank
/// (lower = better). Quality order matches the caps probe.
enum class VppDeintMode : uint8_t {
    MotionCompensated = 0, ///< MCDI -- highest quality
    MotionAdaptive = 1,    ///< MADI
    Weave = 2,             ///< field weave
    Bob = 3,               ///< line doubling -- lowest cost
};

/// Derived from the last enumerator; bounds the clamp loop
inline constexpr int CONFIG_VPP_DEINT_MODE_COUNT = static_cast<int>(VppDeintMode::Bob) + 1;

/// Bare "deinterlace_vaapi=mode=" token for a VppDeintMode; it is concatenated into the filter string, so it must
/// stay a bare token. Shared by filter.cpp (clamp, emit) and caps.cpp (probe, log).
[[nodiscard]] constexpr auto VppDeintModeArg(VppDeintMode mode) noexcept -> const char * {
    switch (mode) {
        case VppDeintMode::MotionCompensated:
            return "motion_compensated";
        case VppDeintMode::MotionAdaptive:
            return "motion_adaptive";
        case VppDeintMode::Weave:
            return "weave";
        case VppDeintMode::Bob:
            return "bob";
    }
    return "?"; // unreachable; keeps -Wreturn-type quiet
}

// ============================================================================
// === POST-PROCESSING OPTIONS (deinterlace / denoise / scale / sharpen) ===
// ============================================================================

// Four independent user policies. Each Sw* value runs its filter inside one hwdownload->[SW filters]->hwupload
// block (filter.cpp); Auto/Off/Hw* keep the frame on the GPU. Numeric values are part of the setup.conf wire
// format -- do not renumber.

/// Deinterlacer selection. Auto/Hw* run on the GPU (deinterlace_vaapi, clamped to an advertised
/// VppDeintMode); Sw* force the software block (bwdif / w3fdif). No explicit MCDI entry: Auto already
/// selects the best advertised HW mode (MCDI when present).
enum class DeinterlaceMode : uint8_t {
    Auto = 0,             ///< Best HW mode the driver advertises (MCDI when present)
    HwMotionAdaptive = 1, ///< Request MADI (clamped to an advertised mode)
    HwWeave = 2,          ///< Request weave
    HwBob = 3,            ///< Request bob (cheapest HW)
    SwBwdif = 4,          ///< Software bwdif -> forces SW block
    SwW3fdif = 5,         ///< Software w3fdif -> forces SW block
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_DEINTERLACE_MODE_COUNT = static_cast<int>(DeinterlaceMode::SwW3fdif) + 1;

/// Label for a DeinterlaceMode; same contract as PassthroughModeName().
[[nodiscard]] constexpr auto DeinterlaceModeName(DeinterlaceMode mode) noexcept -> const char * {
    switch (mode) {
        case DeinterlaceMode::Auto:
            return trNOOP("auto (best available)");
        case DeinterlaceMode::HwMotionAdaptive:
            return trNOOP("hardware: motion adaptive");
        case DeinterlaceMode::HwWeave:
            return trNOOP("hardware: weave (fast)");
        case DeinterlaceMode::HwBob:
            return trNOOP("hardware: bob (fastest)");
        case DeinterlaceMode::SwBwdif:
            return trNOOP("software: bwdif (best)");
        case DeinterlaceMode::SwW3fdif:
            return trNOOP("software: w3fdif (faster)");
    }
    return "?";
}

/// Denoiser selection. Auto denoises nothing: a denoiser removes the grain that hides the steps of 8-bit gradients,
/// so dark scenes band (filter.cpp). Hw is the opt-in VPP denoiser at a user strength; Sw* are software
/// hqdn3d presets that force the SW block. Off emits no node either; it stays so stored setup values keep
/// their meaning, which is also why Hw comes last.
enum class DenoiseMode : uint8_t {
    Auto = 0,       ///< No denoise (the default)
    Off = 1,        ///< No denoise
    SwMinimal = 2,  ///< Software hqdn3d (light) -> forces SW block
    SwEnhanced = 3, ///< Software hqdn3d (medium) -> forces SW block
    Hw = 4,         ///< denoise_vaapi at VaapiConfig::denoiseLevel
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_DENOISE_MODE_COUNT = static_cast<int>(DenoiseMode::Hw) + 1;

inline constexpr int CONFIG_DENOISE_LEVEL_MIN = 1;     ///< Weakest denoise_vaapi strength (0 would be Off)
inline constexpr int CONFIG_DENOISE_LEVEL_MAX = 64;    ///< Strongest denoise_vaapi strength (the filter's limit)
inline constexpr int CONFIG_DENOISE_LEVEL_DEFAULT = 4; ///< Light: tames ringing at bitrate-starved edges

/// Lowercase label for a DenoiseMode; same contract as PassthroughModeName().
[[nodiscard]] constexpr auto DenoiseModeName(DenoiseMode mode) noexcept -> const char * {
    switch (mode) {
        case DenoiseMode::Auto:
            return "auto";
        case DenoiseMode::Off:
            return trNOOP("off");
        case DenoiseMode::SwMinimal:
            return trNOOP("software: light");
        case DenoiseMode::SwEnhanced:
            return trNOOP("software: medium");
        case DenoiseMode::Hw:
            return trNOOP("hardware");
    }
    return "?";
}

/// Scaler selection. Auto/HwFast run scale_vaapi in mode hq/fast (4K sources always fast); Sw* force the SW
/// block (swscale, lanczos for HQ or bilinear for fast).
enum class ScaleMode : uint8_t {
    Auto = 0,      ///< scale_vaapi mode=hq (best HW)
    HwFast = 1,    ///< scale_vaapi mode=fast
    SwQuality = 2, ///< swscale lanczos -> forces SW block
    SwFast = 3,    ///< swscale bilinear -> forces SW block
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_SCALE_MODE_COUNT = static_cast<int>(ScaleMode::SwFast) + 1;

/// Label for a ScaleMode; same contract as PassthroughModeName().
[[nodiscard]] constexpr auto ScaleModeName(ScaleMode mode) noexcept -> const char * {
    switch (mode) {
        case ScaleMode::Auto:
            return trNOOP("auto (hardware, HQ)");
        case ScaleMode::HwFast:
            return trNOOP("hardware: fast");
        case ScaleMode::SwQuality:
            return trNOOP("software: lanczos (HQ)");
        case ScaleMode::SwFast:
            return trNOOP("software: bilinear (fast)");
    }
    return "?";
}

/// Sharpener selection. Auto sharpens nothing: a sharpener rims text and edges and lifts compression noise
/// (filter.cpp). Hw is the opt-in VPP sharpener at a user strength; Sw* are software unsharp presets that
/// force the SW block. Off emits no node either; it stays so stored setup values keep their meaning, which
/// is also why Hw comes last.
enum class SharpenMode : uint8_t {
    Auto = 0,     ///< No sharpening (the default)
    Off = 1,      ///< No sharpening
    SwMild = 2,   ///< Software unsharp (light) -> forces SW block
    SwMedium = 3, ///< Software unsharp (medium) -> forces SW block
    Hw = 4,       ///< sharpness_vaapi at VaapiConfig::sharpenLevel
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_SHARPEN_MODE_COUNT = static_cast<int>(SharpenMode::Hw) + 1;

inline constexpr int CONFIG_SHARPEN_LEVEL_MIN = 1;      ///< Weakest sharpness_vaapi strength (0 would be Off)
inline constexpr int CONFIG_SHARPEN_LEVEL_MAX = 64;     ///< Strongest sharpness_vaapi strength (the filter's limit)
inline constexpr int CONFIG_SHARPEN_LEVEL_DEFAULT = 20; ///< Mild: stronger values put halos around bright edges

/// Lowercase label for a SharpenMode; same contract as PassthroughModeName().
[[nodiscard]] constexpr auto SharpenModeName(SharpenMode mode) noexcept -> const char * {
    switch (mode) {
        case SharpenMode::Auto:
            return "auto";
        case SharpenMode::Off:
            return trNOOP("off");
        case SharpenMode::SwMild:
            return trNOOP("software: light");
        case SharpenMode::SwMedium:
            return trNOOP("software: medium");
        case SharpenMode::Hw:
            return trNOOP("hardware");
    }
    return "?";
}

// ============================================================================
// === DISPLAY MODE SWITCHING ===
// ============================================================================

// Runtime CRTC mode switching: pick the connector mode that best matches the playing stream. Refresh and
// resolution are independent policies, and each playback source (live TV / recordings / mediaplayer) has its own
// enable switch; all default to off, so an untouched install stays on the --resolution mode. See
// cVaapiDevice::EvaluateDisplayMode() for the matcher.

/// Upper bound for the refresh-multiple search. The matcher prefers the HIGHEST exact multiple k*source at or
/// below this cap (25p -> 50 Hz, 29.97 -> 59.94 Hz); k==1 stays allowed above the cap, so a 120 fps source is
/// never forced down. Numeric values are part of the setup.conf wire format -- do not renumber.
enum class MaxRefreshMode : uint8_t {
    Hz50 = 0,      ///< Cap at 50 Hz
    Hz60 = 1,      ///< Cap at 60 Hz (default; the usual CEA ceiling)
    Hz100 = 2,     ///< Cap at 100 Hz
    Hz120 = 3,     ///< Cap at 120 Hz
    Unlimited = 4, ///< No cap -- every frequency the connector offers is a candidate
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_MAX_REFRESH_MODE_COUNT = static_cast<int>(MaxRefreshMode::Unlimited) + 1;

/// Refresh cap in millihertz for a MaxRefreshMode. Millihertz throughout the mode-matching path:
/// drmModeModeInfo::vrefresh is rounded to whole Hz, so 59.94 and 60 look alike there.
[[nodiscard]] constexpr auto MaxRefreshModeMilliHz(MaxRefreshMode mode) noexcept -> uint32_t {
    switch (mode) {
        case MaxRefreshMode::Hz50:
            return 50000U;
        case MaxRefreshMode::Hz60:
            return 60000U;
        case MaxRefreshMode::Hz100:
            return 100000U;
        case MaxRefreshMode::Hz120:
            return 120000U;
        case MaxRefreshMode::Unlimited:
            return UINT32_MAX;
    }
    return 60000U; // unreachable for a valid enum value
}

/// Label for a MaxRefreshMode; same contract as PassthroughModeName().
[[nodiscard]] constexpr auto MaxRefreshModeName(MaxRefreshMode mode) noexcept -> const char * {
    switch (mode) {
        case MaxRefreshMode::Hz50:
            return "50 Hz";
        case MaxRefreshMode::Hz60:
            return "60 Hz";
        case MaxRefreshMode::Hz100:
            return "100 Hz";
        case MaxRefreshMode::Hz120:
            return "120 Hz";
        case MaxRefreshMode::Unlimited:
            return trNOOP("unlimited");
    }
    return "?"; // unreachable; keeps -Wreturn-type quiet
}

/// Lower bound for the dynamic resolution search, as a display height. The panel's native height pins the
/// resolution and leaves only refresh matching. Numeric values are part of the setup.conf wire format -- do not
/// renumber.
enum class MinResolutionMode : uint8_t {
    P576 = 0,  ///< 576p -- PAL SD; allows SD streams to drive an SD mode
    P720 = 1,  ///< 720p -- default floor; SD content is upscaled to 720p
    P1080 = 2, ///< 1080p -- never drop below FHD
    P2160 = 3, ///< 2160p -- UHD only (pins the resolution on a UHD panel)
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_MIN_RESOLUTION_MODE_COUNT = static_cast<int>(MinResolutionMode::P2160) + 1;

/// Display height in pixels for a MinResolutionMode, compared against each candidate mode's vdisplay.
[[nodiscard]] constexpr auto MinResolutionModeHeight(MinResolutionMode mode) noexcept -> uint32_t {
    switch (mode) {
        case MinResolutionMode::P576:
            return 576U;
        case MinResolutionMode::P720:
            return 720U;
        case MinResolutionMode::P1080:
            return 1080U;
        case MinResolutionMode::P2160:
            return 2160U;
    }
    return 720U; // unreachable for a valid enum value
}

/// Label for a MinResolutionMode; same contract as PassthroughModeName().
[[nodiscard]] constexpr auto MinResolutionModeName(MinResolutionMode mode) noexcept -> const char * {
    switch (mode) {
        case MinResolutionMode::P576:
            return "576p";
        case MinResolutionMode::P720:
            return "720p";
        case MinResolutionMode::P1080:
            return "1080p";
        case MinResolutionMode::P2160:
            return "2160p";
    }
    return "?"; // unreachable; keeps -Wreturn-type quiet
}

// The DEVICE_DISPLAY_MODE_* tunables (stability window, rate limit, idle restore, matcher tolerances) live in
// device.cpp, their only user.

// ============================================================================
// === QUICK ACTION ===
// ============================================================================

/// What the plugin's single main-menu hook (`@vaapivideo`) does. Off keeps the main-menu entry and its quick menu;
/// any other value hides the entry and runs that one action directly, so a key macro needs no trailing navigation
/// keys. Numeric values are part of the setup.conf wire format -- do not renumber.
enum class QuickAction : uint8_t {
    Off = 0,         ///< Main-menu entry shown; the hook opens the quick menu
    Zoom = 1,        ///< Entry hidden; the hook cycles the zoom one stop
    Mediaplayer = 2, ///< Entry hidden; the hook opens the file browser
    Passthrough = 3, ///< Entry hidden; the hook toggles audio passthrough
    Ambient = 4,     ///< Entry hidden; the hook opens the ambient light menu
};

/// Derived from the last enumerator so it cannot drift
inline constexpr int CONFIG_QUICK_ACTION_COUNT = static_cast<int>(QuickAction::Ambient) + 1;

/// Lowercase label for a QuickAction; same contract as PassthroughModeName().
[[nodiscard]] constexpr auto QuickActionName(QuickAction action) noexcept -> const char * {
    switch (action) {
        case QuickAction::Off:
            return trNOOP("off");
        case QuickAction::Zoom:
            return trNOOP("zoom");
        case QuickAction::Mediaplayer:
            return trNOOP("mediaplayer");
        case QuickAction::Passthrough:
            return trNOOP("audio passthrough");
        case QuickAction::Ambient:
            return trNOOP("ambient light");
    }
    return "?"; // unreachable; keeps -Wreturn-type quiet
}

// ============================================================================
// === ZOOM BOUNDS ===
// ============================================================================

inline constexpr int CONFIG_ZOOM_PRESET_COUNT = 5; ///< Editable zoom levels; cycling skips 0 and adds an Off stop
inline constexpr int CONFIG_ZOOM_LEVEL_MIN = 0;   ///< Min zoom-in factor (tenths-of-%, 0 = disabled / skipped in cycle)
inline constexpr int CONFIG_ZOOM_LEVEL_MAX = 499; ///< Max zoom-in factor (tenths-of-%, = +49.9% / 1.499x)

// ============================================================================
// === HYPERION ===
// ============================================================================

inline constexpr std::string_view CONFIG_HYPERION_PORT_DEFAULT = "19400"; ///< Port of a server given without one
/// Longest "host[:port]" in bytes, terminator included: a 253-character DNS name, a colon and five digits.
inline constexpr size_t CONFIG_HYPERION_SERVER_CAPACITY = 260;
/// Hyperion.ng's FlatBuffers server on this host, at its default port.
inline constexpr std::string_view CONFIG_HYPERION_SERVER_DEFAULT = "localhost:19400";

/// A Hyperion server setting split for getaddrinfo(); both views point into the parsed text or the default port.
struct HyperionServerAddress {
    std::string_view host; ///< Host name, IPv4, or IPv6 without brackets (with a "%interface" scope if given)
    std::string_view port; ///< Decimal port, 1-65535
};

/// Split and check "host[:port]", "[IPv6]:port" or a bare IPv6 address; nullopt when malformed. Setup page,
/// setup.conf and connect share it, so they agree on what is valid.
[[nodiscard]] auto ParseHyperionServer(std::string_view server) -> std::optional<HyperionServerAddress>;

/// What the ambient light shows, picked on the remote (quick menu, SVDRP AMBI). Runtime only: VDR starts with the
/// video.
enum class AmbientMode : uint8_t {
    Video,  ///< The picture on screen
    Off,    ///< Nothing: Hyperion's other sources take the LEDs
    Effect, ///< One of Hyperion's effects
};

/// The ambient light as picked.
struct AmbientSetting {
    std::string effect;                   ///< Hyperion's name of the effect for AmbientMode::Effect, else empty
    AmbientMode mode{AmbientMode::Video}; ///< What the LEDs show
};

/// "video", "off" or "effect <name>", untranslated, for the log and SVDRP.
[[nodiscard]] auto AmbientDescription(const AmbientSetting &pick) -> std::string;

/// What the Hyperion client is doing, for the setup page and SVDRP AMBI.
enum class HyperionActivity : uint8_t {
    Inactive, ///< Hyperion switched off, or no client (detached)
    Video,    ///< Sending the picture on screen
    NoVideo,  ///< The video picked, but no picture on screen: Hyperion's other sources have the LEDs
    Effect,   ///< Running the picked effect
    Off,      ///< Nothing picked: Hyperion's other sources have the LEDs
    Test,     ///< Sending a test pattern
    Failing,  ///< What is picked does not reach Hyperion; HyperionStatus::problem says why
};

/// The Hyperion client's report.
struct HyperionStatus {
    HyperionActivity activity{HyperionActivity::Inactive}; ///< What it does
    std::string problem; ///< Why it fails, untranslated as in the log; empty unless HyperionActivity::Failing

    /// Lets the client and the setup page publish and redraw only on a change.
    [[nodiscard]] auto operator==(const HyperionStatus &) const -> bool = default;
};

/// English name of @p activity, marked for translation: SVDRP shows it as it is, the OSD tr()s it.
[[nodiscard]] constexpr auto HyperionActivityName(HyperionActivity activity) noexcept -> const char * {
    switch (activity) {
        case HyperionActivity::Inactive:
            return trNOOP("inactive");
        case HyperionActivity::Video:
            return trNOOP("sending the video");
        case HyperionActivity::NoVideo:
            return trNOOP("no video on screen");
        case HyperionActivity::Effect:
            return trNOOP("running the effect");
        case HyperionActivity::Off:
            return trNOOP("off");
        case HyperionActivity::Test:
            return trNOOP("showing a test pattern");
        case HyperionActivity::Failing:
            return trNOOP("error");
    }
    return "?"; // unreachable; keeps -Wreturn-type quiet
}

// ============================================================================
// === MEDIA BOOKMARKS ===
// ============================================================================

inline constexpr int CONFIG_BOOKMARK_CAPACITY = 5; ///< Resume bookmarks kept (setup.conf Bookmark1..N)

/// One resume bookmark: setup.conf `vaapivideo.Bookmark<N> = <positionMs> <uri>`. Touch VaapiConfig::bookmarks
/// directly only in the single-threaded startup SetupParse(); a teardown on the SVDRP thread races everything
/// later, so go through the locked accessors in mediaplayer.cpp.
struct MediaBookmark {
    int positionMs{0}; ///< Resume position, > 0 when stored; 0 from BuildBookmark() drops the URI's
    std::string uri;   ///< Canonical path of the entry that was playing; empty = unused slot

    /// Lets a flush tell whether the list changed while it was saving.
    [[nodiscard]] auto operator==(const MediaBookmark &) const -> bool = default;
};

/// setup.conf value of @p bm, as SetupParse() reads it back.
[[nodiscard]] auto FormatBookmarkValue(const MediaBookmark &bm) -> std::string;

/// Locked snapshot, most recent first, without empty slots or repeated URIs (defined in mediaplayer.cpp).
[[nodiscard]] auto ReadBookmarks() -> std::vector<MediaBookmark>;

// ============================================================================
// === PLUGIN CONFIGURATION ===
// ============================================================================

/// Top-level plugin configuration, from setup.conf and the command line. `display` is written once at startup.
/// The atomics change at any time (setup menu on the main thread, SVDRP TRACE / ZOOM on the SVDRP thread);
/// readers use relaxed loads, as each is an independent scalar with no ordering dependency.
struct VaapiConfig {
    // --- General ---
    /// Most recent first; an empty uri is an unused slot. Locked access only, see MediaBookmark.
    std::array<MediaBookmark, CONFIG_BOOKMARK_CAPACITY> bookmarks;
    std::atomic<bool> clearOnChannelSwitch{false}; ///< Black frame on channel switch instead of leaving the last frame
    /// 10-bit SDR output; re-read on every filter-graph rebuild, the link depth by the display (SetDeepColorLink())
    std::atomic<DeepColorMode> deepColor{DeepColorMode::Off};
    DisplayConfig display;                                  ///< Default output mode; written only before threads start
    std::atomic<HdrMode> hdrMode{HdrMode::Auto};            ///< Re-read on every codec change / filter-graph rebuild
    std::atomic<QuickAction> quickAction{QuickAction::Off}; ///< Main-menu hook behavior; read by the VDR main thread
    /// Diagnostic tracing (-t / --trace, SVDRP TRACE on|off); never persisted. Hot paths read it relaxed via
    /// IsTraceEnabled().
    std::atomic<bool> trace{false};
    /// Active cycle stop (0=Off, 1..CONFIG_ZOOM_PRESET_COUNT=preset); transient, never persisted
    std::atomic<int> zoomActive{0};
    /// Zoom-in factor per preset, in tenths-of-% (344 = +34.4%, the picture enlarged 1.344x); the decoder derives
    /// the equal per-side crop, and the kept region refills the screen (aspect preserved). 0 disables a level and
    /// skips it while cycling. Defaults fill the two common theatrical ratios on a 16:9 screen: 1 = 2.39:1 scope
    /// (+34.4%), 2 = 2.00:1 (+12.5%); 3-5 off.
    std::array<std::atomic<int>, CONFIG_ZOOM_PRESET_COUNT> zoomLevel{344, 125, 0, 0, 0};

    // --- Hyperion and the ambient light ---
    /// Ambient light picked on the remote; never persisted. Locked access only, through GetAmbient() / SetAmbient().
    AmbientSetting ambient;
    /// Bumped by every SetAmbient() that changes the pick, so the client acts on it at once.
    std::atomic<uint32_t> ambientGeneration{0};
    std::atomic<bool> hyperion{false}; ///< Send the video on screen to Hyperion (hyperion.h)
    /// Hyperion's effect names as the client last read them, sorted. Locked access only, through
    /// GetHyperionEffects() / SetHyperionEffects().
    std::vector<std::string> hyperionEffects;
    std::atomic<uint32_t> hyperionEffectsGeneration{0}; ///< Bumped by SetHyperionEffects(), so an open menu redraws
    std::atomic<bool> hyperionEffectsWanted{false};     ///< Set by an opening effect menu: read the list again
    /// Hyperion server "host[:port]", empty for CONFIG_HYPERION_SERVER_DEFAULT (a static initializer must not
    /// allocate). Locked access only, through GetHyperionServer() / SetHyperionServer().
    std::string hyperionServer;
    /// Bumped by every SetHyperionServer() that changes the server, so the client reconnects at once.
    std::atomic<uint32_t> hyperionServerGeneration{0};
    /// What the Hyperion client last reported. Locked access only, through GetHyperionStatus() / SetHyperionStatus().
    HyperionStatus hyperionStatus;
    std::atomic<uint32_t> hyperionStatusGeneration{0}; ///< Bumped by a SetHyperionStatus() that changes it
    /// Test pattern on screen, which the client sends instead of anything else: HyperionTestCode() (hyperion.h) of
    /// the pattern and its phase; 0 = none.
    std::atomic<uint32_t> hyperionTest{0};

    // --- Post-processing policies (re-read on every filter-graph rebuild) ---
    std::atomic<bool> deband{false};                                     ///< Software debanding (gradfun)
    std::atomic<DeinterlaceMode> deinterlaceMode{DeinterlaceMode::Auto}; ///< Deinterlacer selection
    std::atomic<int> denoiseLevel{CONFIG_DENOISE_LEVEL_DEFAULT};         ///< Strength for DenoiseMode::Hw
    std::atomic<DenoiseMode> denoiseMode{DenoiseMode::Auto};             ///< Denoise selection
    std::atomic<ScaleMode> scaleMode{ScaleMode::Auto};                   ///< Scaler selection
    std::atomic<int> sharpenLevel{CONFIG_SHARPEN_LEVEL_DEFAULT};         ///< Strength for SharpenMode::Hw
    std::atomic<SharpenMode> sharpenMode{SharpenMode::Auto};             ///< Sharpening selection

    // --- Display mode switching ---
    // Two match policies plus one enable switch per playback source, re-read at every mode evaluation.
    std::atomic<bool> matchRefreshRate{false}; ///< Track the stream's frame rate with the CRTC refresh rate
    std::atomic<bool> matchResolution{false};  ///< Track the stream's coded size with the CRTC resolution
    std::atomic<MaxRefreshMode> maxRefreshRate{MaxRefreshMode::Hz60};      ///< Ceiling for the k*source rate search
    std::atomic<MinResolutionMode> minResolution{MinResolutionMode::P720}; ///< Floor for the resolution search
    std::atomic<bool> modeSwitchLiveTv{false};      ///< Allow mode switching while watching live TV
    std::atomic<bool> modeSwitchMediaplayer{false}; ///< Allow mode switching in the plugin's mediaplayer
    std::atomic<bool> modeSwitchReplay{false};      ///< Allow mode switching while replaying recordings

    // --- Audio ---
    std::atomic<int> passthroughLatency{0}; ///< A/V offset (ms, signed) for IEC61937 passthrough; + delays audio
    std::atomic<PassthroughMode> passthroughMode{PassthroughMode::Auto}; ///< Re-read on every codec change
    /// Decoded-PCM channel policy; re-read per decoded frame
    std::atomic<PcmChannelMode> pcmChannelMode{PcmChannelMode::Auto};
    std::atomic<int> pcmLatency{0}; ///< A/V offset (ms, signed) for PCM decode path; + delays audio

    // --- Access and setup.conf ---
    [[nodiscard]] auto BuildSummary() const -> std::string;  ///< One-line snapshot for the log and SVDRP CONF
    [[nodiscard]] auto GetAmbient() const -> AmbientSetting; ///< Locked copy of ambient
    [[nodiscard]] auto GetHyperionEffects() const -> std::vector<std::string>; ///< Locked copy of hyperionEffects
    [[nodiscard]] auto GetHyperionServer() const -> std::string;               ///< Locked copy of hyperionServer
    [[nodiscard]] auto GetHyperionStatus() const -> HyperionStatus;            ///< Locked copy of hyperionStatus
    /// zoomLevel of cycle stop @p stop (1-based); 0 for Off or a stop outside the presets.
    [[nodiscard]] auto GetZoomLevelOfStop(int stop) const -> int;
    /// Pick what the ambient light shows; @p effect names the effect of AmbientMode::Effect and is ignored otherwise.
    /// A change bumps ambientGeneration.
    auto SetAmbient(AmbientMode mode, std::string_view effect = {}) -> void;
    /// Store the effect names the client read; bumps hyperionEffectsGeneration.
    auto SetHyperionEffects(std::vector<std::string> effects) -> void;
    /// Store @p server under the lock, empty for the default; a change bumps hyperionServerGeneration. False, and the
    /// setting kept, when ParseHyperionServer() refuses it.
    [[nodiscard]] auto SetHyperionServer(std::string_view server) -> bool;
    /// Store the client's report; a change bumps hyperionStatusGeneration.
    auto SetHyperionStatus(HyperionStatus status) -> void;
    /// Called by VDR per setup.conf key. A key we own returns true even for a bad value, as false makes VDR log an
    /// unknown parameter; a bad value is logged here and leaves the target as it was.
    [[nodiscard]] auto SetupParse(const char *name, const char *value) -> bool;
};

// ============================================================================
// === LATENCY BOUNDS ===
// ============================================================================

inline constexpr int CONFIG_AUDIO_LATENCY_MIN_MS = -200; ///< Lower bound for PCM/passthrough latency compensation (ms)
inline constexpr int CONFIG_AUDIO_LATENCY_MAX_MS = 200;  ///< Upper bound for PCM/passthrough latency compensation (ms)

// ============================================================================
// === GLOBAL INSTANCE ===
// ============================================================================

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables) -- VDR plugin model, like VDR's Setup
extern VaapiConfig vaapiConfig; ///< The plugin configuration; see VaapiConfig for the threading contract

/// True while diagnostic tracing is on; the gate behind every tsyslog() (see common.h).
[[nodiscard]] inline auto IsTraceEnabled() noexcept -> bool {
    return vaapiConfig.trace.load(std::memory_order_relaxed);
}

#endif // VDR_VAAPIVIDEO_CONFIG_H
