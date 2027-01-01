// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file config.h
 * @brief Plugin configuration: resolution parsing and setup.conf load/store.
 */

#ifndef VDR_VAAPIVIDEO_CONFIG_H
#define VDR_VAAPIVIDEO_CONFIG_H

// C++ Standard Library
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

/// Fallback aspect ratio for a zero display or mode height.
inline constexpr double CONFIG_DISPLAY_ASPECT_DEFAULT = 16.0 / 9.0;
inline constexpr uint32_t CONFIG_DISPLAY_HEIGHT_DEFAULT = 1080;   ///< Output height without `--resolution` (px)
inline constexpr uint32_t CONFIG_DISPLAY_REFRESH_DEFAULT_HZ = 50; ///< Output refresh without `--resolution` (Hz)
inline constexpr uint32_t CONFIG_DISPLAY_WIDTH_DEFAULT = 1920;    ///< Output width without `--resolution` (px)
/// DVB PTS clock in ticks per ms: VDR's PTSTICKS / 1000, literal to keep config.h free of vdr/remux.h and checked by a
/// static_assert in audio.cpp.
inline constexpr int64_t PTS_TICKS_PER_MS = 90;

// ============================================================================
// === DISPLAY CONFIGURATION ===
// ============================================================================

/// Default output mode from `--resolution`. Not synchronized: written only before any thread reads it.
struct DisplayConfig {
    uint32_t outputHeight{CONFIG_DISPLAY_HEIGHT_DEFAULT};  ///< Output height (px)
    uint32_t outputWidth{CONFIG_DISPLAY_WIDTH_DEFAULT};    ///< Output width (px)
    uint32_t refreshHz{CONFIG_DISPLAY_REFRESH_DEFAULT_HZ}; ///< Output refresh rate (Hz)

    /// Width/height ratio; CONFIG_DISPLAY_ASPECT_DEFAULT for a zero height.
    [[nodiscard]] auto GetAspectRatio() const noexcept -> double;
    [[nodiscard]] auto GetHeight() const noexcept -> uint32_t { return outputHeight; } ///< Height (px)
    [[nodiscard]] auto GetRefreshHz() const noexcept -> uint32_t { return refreshHz; } ///< Refresh rate (Hz)
    [[nodiscard]] auto GetWidth() const noexcept -> uint32_t { return outputWidth; }   ///< Width (px)

    /// Parse and apply "WIDTHxHEIGHT@RATE"; false, and logged, on any error.
    [[nodiscard]] auto ParseResolution(const char *resolutionString) -> bool;
};

// ============================================================================
// === AUDIO ===
// ============================================================================

// --- Passthrough ---
/// User policy for IEC61937 audio passthrough. Stored by number in setup.conf: do not renumber.
enum class PassthroughMode : uint8_t {
    Auto = 0, ///< Passthrough if the sink's ELD advertises the codec
    On = 1,   ///< Passthrough for every IEC61937-wrappable codec, whatever the ELD says
    Off = 2,  ///< Always decode to PCM
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_PASSTHROUGH_MODE_COUNT = static_cast<int>(PassthroughMode::Off) + 1;

/// Lowercase label for a PassthroughMode. The *ModeName() functions are the one source for log lines (English) and,
/// through TranslateLabel(), for the setup menu and OSD. Every word is trNOOP()-marked for xgettext except the bare
/// "auto", which VDR's catalog translates well. "on" and "off" are the plugin's own, as VDR leaves them English in
/// Italian and Spanish, and its feminine French forms mismatch "Zoom" and "Passthrough".
[[nodiscard]] constexpr auto PassthroughModeName(PassthroughMode mode) noexcept -> const char * {
    switch (mode) {
        case PassthroughMode::Auto:
            return "auto";
        case PassthroughMode::On:
            return trNOOP("on");
        case PassthroughMode::Off:
            return trNOOP("off");
    }
    return "?"; // unreachable; for -Wreturn-type
}

// --- PCM channels ---
/// User policy for the channels of decoded PCM. Stored by number in setup.conf: do not renumber. No value makes
/// surround out of stereo, and mono goes out as stereo for HDMI/ALSA compatibility.
enum class PcmChannelMode : uint8_t {
    Auto = 0,         ///< Native multichannel up to the ELD's PCM channel cap, else stereo
    Stereo = 1,       ///< Always downmix to 2.0
    Multichannel = 2, ///< As Auto, but without a readable ELD trust the stream's layout
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_PCM_CHANNEL_MODE_COUNT = static_cast<int>(PcmChannelMode::Multichannel) + 1;

/// Lowercase label for a PcmChannelMode; see PassthroughModeName().
[[nodiscard]] constexpr auto PcmChannelModeName(PcmChannelMode mode) noexcept -> const char * {
    switch (mode) {
        case PcmChannelMode::Auto:
            return "auto";
        case PcmChannelMode::Stereo:
            return trNOOP("stereo");
        case PcmChannelMode::Multichannel:
            return trNOOP("multichannel");
    }
    return "?"; // unreachable; for -Wreturn-type
}

// --- Latency ---
inline constexpr int CONFIG_AUDIO_LATENCY_MIN_MS = -200; ///< Lower bound of the PCM/passthrough latency compensation
inline constexpr int CONFIG_AUDIO_LATENCY_MAX_MS = 200;  ///< Upper bound of the PCM/passthrough latency compensation

// ============================================================================
// === VIDEO ===
// ============================================================================

// Four independent post-processing policies. A Sw* value runs its filter inside one hwdownload->[SW filters]->hwupload
// block (filter.cpp); Auto/Off/Hw* keep the frame on the GPU. Every mode of this section is stored by number in
// setup.conf: do not renumber.

// --- Deinterlacing ---
// caps.cpp probes which hardware modes (VppDeintMode) the driver advertises; ClampDeintMode() in filter.cpp maps the
// user's DeintMode onto the best of them that is no better than the choice.

/// Deinterlacer selection: Auto/Hw* run deinterlace_vaapi, Sw* force the software block. MCDI has no entry, as Auto
/// selects it wherever the driver has it.
enum class DeintMode : uint8_t {
    Auto = 0,             ///< Best mode the driver advertises
    HwMotionAdaptive = 1, ///< MADI, clamped to an advertised mode
    HwWeave = 2,          ///< Weave, clamped likewise
    HwBob = 3,            ///< Bob, clamped likewise; cheapest on the GPU
    SwBwdif = 4,          ///< Software bwdif
    SwW3fdif = 5,         ///< Software w3fdif
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_DEINT_MODE_COUNT = static_cast<int>(DeintMode::SwW3fdif) + 1;

/// Label for a DeintMode; see PassthroughModeName().
[[nodiscard]] constexpr auto DeintModeName(DeintMode mode) noexcept -> const char * {
    switch (mode) {
        case DeintMode::Auto:
            return trNOOP("auto (best available)");
        case DeintMode::HwMotionAdaptive:
            return trNOOP("hardware: motion adaptive");
        case DeintMode::HwWeave:
            return trNOOP("hardware: weave (fast)");
        case DeintMode::HwBob:
            return trNOOP("hardware: bob (fastest)");
        case DeintMode::SwBwdif:
            return trNOOP("software: bwdif (best)");
        case DeintMode::SwW3fdif:
            return trNOOP("software: w3fdif (faster)");
    }
    return "?";
}

/// VAAPI VPP deinterlace modes. The numeric value is the quality rank, lower is better.
enum class VppDeintMode : uint8_t {
    MotionCompensated = 0, ///< MCDI
    MotionAdaptive = 1,    ///< MADI
    Weave = 2,             ///< Field weave
    Bob = 3,               ///< Line doubling, the cheapest
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_VPP_DEINT_MODE_COUNT = static_cast<int>(VppDeintMode::Bob) + 1;

/// Value of deinterlace_vaapi's "mode" option for a VppDeintMode; it goes into the filter string as it is.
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
    return "?"; // unreachable; for -Wreturn-type
}

// --- Denoising ---
/// Denoiser selection. Auto denoises nothing: a denoiser removes the grain that hides the steps of 8-bit gradients, so
/// dark scenes band. Sw* are hqdn3d presets. Off equals Auto and stays, like the late number of Hw, for the values
/// already stored.
enum class DenoiseMode : uint8_t {
    Auto = 0,       ///< No denoise (the default)
    Off = 1,        ///< No denoise
    SwMinimal = 2,  ///< Software hqdn3d, light
    SwEnhanced = 3, ///< Software hqdn3d, medium
    Hw = 4,         ///< denoise_vaapi at VaapiConfig::denoiseLevel
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_DENOISE_MODE_COUNT = static_cast<int>(DenoiseMode::Hw) + 1;

inline constexpr int CONFIG_DENOISE_LEVEL_MIN = 1;     ///< Weakest denoise_vaapi strength (0 would be Off)
inline constexpr int CONFIG_DENOISE_LEVEL_MAX = 64;    ///< Strongest denoise_vaapi strength, the filter's limit
inline constexpr int CONFIG_DENOISE_LEVEL_DEFAULT = 4; ///< Light: tames ringing at bitrate-starved edges

/// Lowercase label for a DenoiseMode; see PassthroughModeName().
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

// --- Scaling ---
/// Scaler selection. Auto/Hw* run scale_vaapi (4K sources always in mode fast), Sw* force the software block with
/// swscale.
enum class ScaleMode : uint8_t {
    Auto = 0,      ///< scale_vaapi mode=hq
    HwFast = 1,    ///< scale_vaapi mode=fast
    SwQuality = 2, ///< swscale lanczos
    SwFast = 3,    ///< swscale bilinear
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_SCALE_MODE_COUNT = static_cast<int>(ScaleMode::SwFast) + 1;

/// Label for a ScaleMode; see PassthroughModeName().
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

// --- Sharpening ---
/// Sharpener selection. Auto sharpens nothing: a sharpener rims text and edges and lifts compression noise. Sw* are
/// unsharp presets. Off equals Auto and stays, like the late number of Hw, for the values already stored.
enum class SharpenMode : uint8_t {
    Auto = 0,     ///< No sharpening (the default)
    Off = 1,      ///< No sharpening
    SwMild = 2,   ///< Software unsharp, light
    SwMedium = 3, ///< Software unsharp, medium
    Hw = 4,       ///< sharpness_vaapi at VaapiConfig::sharpenLevel
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_SHARPEN_MODE_COUNT = static_cast<int>(SharpenMode::Hw) + 1;

inline constexpr int CONFIG_SHARPEN_LEVEL_MIN = 1;      ///< Weakest sharpness_vaapi strength (0 would be Off)
inline constexpr int CONFIG_SHARPEN_LEVEL_MAX = 64;     ///< Strongest sharpness_vaapi strength, the filter's limit
inline constexpr int CONFIG_SHARPEN_LEVEL_DEFAULT = 20; ///< Mild: stronger values put halos around bright edges

/// Lowercase label for a SharpenMode; see PassthroughModeName().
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

// --- HDR passthrough ---
/// User policy for HDR10 / HLG output passthrough.
enum class HdrMode : uint8_t {
    Auto = 0, ///< Passthrough of an HDR stream if both GPU and sink support HDR
    On = 1,   ///< Passthrough of an HDR stream whatever the sink reports
    Off = 2,  ///< Always the SDR BT.709 output path
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_HDR_MODE_COUNT = static_cast<int>(HdrMode::Off) + 1;

/// Lowercase label for an HdrMode; see PassthroughModeName().
[[nodiscard]] constexpr auto HdrModeName(HdrMode mode) noexcept -> const char * {
    switch (mode) {
        case HdrMode::Auto:
            return "auto";
        case HdrMode::On:
            return trNOOP("on");
        case HdrMode::Off:
            return trNOOP("off");
    }
    return "?"; // unreachable; for -Wreturn-type
}

// --- 10-bit output ---
/// User policy for 10-bit SDR output. The link depth follows this setting and not the stream, so a stream change never
/// retrains HDMI.
enum class DeepColorMode : uint8_t {
    Off = 0,  ///< NV12 output and an 8 bpc link for SDR (the default)
    Auto = 1, ///< P010 or RGB output and a 10 bpc link where video plane, connector and sink EDID allow them
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_DEEP_COLOR_MODE_COUNT = static_cast<int>(DeepColorMode::Auto) + 1;

/// Lowercase label for a DeepColorMode; see PassthroughModeName().
[[nodiscard]] constexpr auto DeepColorModeName(DeepColorMode mode) noexcept -> const char * {
    switch (mode) {
        case DeepColorMode::Off:
            return trNOOP("off");
        case DeepColorMode::Auto:
            return "auto";
    }
    return "?"; // unreachable; for -Wreturn-type
}

// ============================================================================
// === DISPLAY MODE ===
// ============================================================================

// Runtime CRTC mode switching to the connector mode that best matches the stream (cVaapiDevice::EvaluateDisplayMode()).
// Refresh and resolution are independent policies, and each playback source has its own switch. All default to off, so
// an untouched install stays on the --resolution mode.

// --- Minimum resolution ---
/// Lower bound of the resolution search, as a display height. The panel's native height pins the resolution and leaves
/// only refresh matching. Stored by number in setup.conf: do not renumber.
enum class MinResolutionMode : uint8_t {
    P576 = 0,  ///< SD streams may drive an SD mode
    P720 = 1,  ///< Default; SD content is upscaled to 720p
    P1080 = 2, ///< Never below Full HD
    P2160 = 3, ///< UHD only
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_MIN_RESOLUTION_MODE_COUNT = static_cast<int>(MinResolutionMode::P2160) + 1;

/// Display height in pixels for a MinResolutionMode.
[[nodiscard]] constexpr auto MinResolutionHeight(MinResolutionMode mode) noexcept -> uint32_t {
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
    return 720U; // unreachable; for -Wreturn-type
}

/// Label for a MinResolutionMode; see PassthroughModeName().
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
    return "?"; // unreachable; for -Wreturn-type
}

// --- Maximum refresh rate ---
/// Upper bound of the refresh search. The matcher takes the highest exact multiple of the source rate up to this cap
/// (25p gives 50 Hz); the source rate itself stays allowed above it, so a 120 fps source is never forced down. Stored
/// by number in setup.conf: do not renumber.
enum class MaxRefreshMode : uint8_t {
    Hz50 = 0,      ///< Cap at 50 Hz
    Hz60 = 1,      ///< Cap at 60 Hz (default), the usual CEA ceiling
    Hz100 = 2,     ///< Cap at 100 Hz
    Hz120 = 3,     ///< Cap at 120 Hz
    Unlimited = 4, ///< Every rate the connector offers is a candidate
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_MAX_REFRESH_MODE_COUNT = static_cast<int>(MaxRefreshMode::Unlimited) + 1;

/// Refresh cap in millihertz for a MaxRefreshMode. Mode matching counts in millihertz throughout, as the whole Hz of
/// drmModeModeInfo::vrefresh make 59.94 and 60 look alike.
[[nodiscard]] constexpr auto MaxRefreshMilliHz(MaxRefreshMode mode) noexcept -> uint32_t {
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
    return 60000U; // unreachable; for -Wreturn-type
}

/// Label for a MaxRefreshMode; see PassthroughModeName().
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
    return "?"; // unreachable; for -Wreturn-type
}

// ============================================================================
// === ZOOM ===
// ============================================================================

inline constexpr int CONFIG_ZOOM_LEVEL_MIN = 0;    ///< Smallest zoom-in factor in 0.1%; 0 = level unused
inline constexpr int CONFIG_ZOOM_LEVEL_MAX = 499;  ///< Largest zoom-in factor in 0.1%
inline constexpr int CONFIG_ZOOM_PRESET_COUNT = 5; ///< Editable zoom levels, besides the Off stop of the cycle

// ============================================================================
// === PICTURE IN PICTURE ===
// ============================================================================

/// Corner of the picture-in-picture window, clockwise. Stored by number in setup.conf: do not renumber.
enum class PipPosition : uint8_t {
    TopLeft = 0,     ///< Top left corner
    TopRight = 1,    ///< Top right corner (default): the bottom ones would cover subtitles
    BottomRight = 2, ///< Bottom right corner
    BottomLeft = 3,  ///< Bottom left corner
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_PIP_POSITION_COUNT = static_cast<int>(PipPosition::BottomLeft) + 1;

inline constexpr int CONFIG_PIP_MARGIN_MIN = 0;     ///< Window in the very corner
inline constexpr int CONFIG_PIP_MARGIN_MAX = 10;    ///< Largest distance to the screen's edges in percent
inline constexpr int CONFIG_PIP_MARGIN_DEFAULT = 1; ///< Default distance in percent of the screen's width

inline constexpr int CONFIG_PIP_OPACITY_MIN = 10;      ///< Lowest opacity in percent; less would hide the window
inline constexpr int CONFIG_PIP_OPACITY_MAX = 100;     ///< Opaque
inline constexpr int CONFIG_PIP_OPACITY_DEFAULT = 100; ///< Default opacity in percent

inline constexpr int CONFIG_PIP_SIZE_MIN = 15;     ///< Smallest window size in percent
inline constexpr int CONFIG_PIP_SIZE_MAX = 50;     ///< Largest window size in percent
inline constexpr int CONFIG_PIP_SIZE_DEFAULT = 25; ///< Default window size in percent of the screen's width and height

/// Lowercase label for a PipPosition; see PassthroughModeName().
[[nodiscard]] constexpr auto PipPositionName(PipPosition position) noexcept -> const char * {
    switch (position) {
        case PipPosition::TopLeft:
            return trNOOP("top left");
        case PipPosition::TopRight:
            return trNOOP("top right");
        case PipPosition::BottomRight:
            return trNOOP("bottom right");
        case PipPosition::BottomLeft:
            return trNOOP("bottom left");
    }
    return "?"; // unreachable; for -Wreturn-type
}

// ============================================================================
// === AMBIENT LIGHT ===
// ============================================================================

// --- Pick ---
/// What the ambient light shows, picked on the remote (quick menu) or by SVDRP AMBI. Not stored: VDR starts with Video.
enum class AmbientMode : uint8_t {
    Video,  ///< The picture on screen
    Off,    ///< Nothing: Hyperion's other sources take the LEDs
    Effect, ///< One of Hyperion's effects
};

/// The ambient light as picked.
struct AmbientSetting {
    std::string effect;                   ///< Hyperion's name of the effect; empty unless AmbientMode::Effect
    AmbientMode mode{AmbientMode::Video}; ///< What the LEDs show
};

/// "video", "off" or "effect <name>", untranslated, for the log and SVDRP.
[[nodiscard]] auto AmbientDescription(const AmbientSetting &pick) -> std::string;

// --- Hyperion server ---
inline constexpr std::string_view CONFIG_HYPERION_PORT_DEFAULT = "19400"; ///< Port of a server given without one
/// Longest "host[:port]" with terminator: a 253-character DNS name, a colon and five digits.
inline constexpr size_t CONFIG_HYPERION_SERVER_CAPACITY = 260;
/// Hyperion.ng's FlatBuffers server on this host.
inline constexpr std::string_view CONFIG_HYPERION_SERVER_DEFAULT = "localhost:19400";

/// A Hyperion server setting split for getaddrinfo(); the views point into the parsed text or the default port.
struct HyperionServerAddress {
    std::string_view host; ///< Host name, IPv4, or IPv6 without brackets, with its "%interface" scope if given
    std::string_view port; ///< Decimal port, 1-65535
};

/// Split and check "host[:port]", "[IPv6]:port" or a bare IPv6 address; nullopt when malformed. Setup page, setup.conf
/// and connect share it, so they agree on what is valid.
[[nodiscard]] auto ParseHyperionServer(std::string_view server) -> std::optional<HyperionServerAddress>;

// --- Hyperion client status ---
/// What the Hyperion client is doing, for the setup page and SVDRP AMBI.
enum class HyperionActivity : uint8_t {
    Inactive, ///< Hyperion switched off, or no client (detached)
    Video,    ///< Sending the picture on screen
    NoVideo,  ///< Video picked, but none on screen: Hyperion's other sources have the LEDs
    Effect,   ///< Running the picked effect
    Off,      ///< Nothing picked: Hyperion's other sources have the LEDs
    Test,     ///< Sending a test pattern
    Failing,  ///< The pick does not reach Hyperion; HyperionStatus::problem says why
};

/// Name of @p activity: SVDRP shows it in English, the OSD translated.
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
    return "?"; // unreachable; for -Wreturn-type
}

/// The Hyperion client's report.
struct HyperionStatus {
    HyperionActivity activity{HyperionActivity::Inactive}; ///< What it does
    std::string problem; ///< Why it fails, untranslated; empty unless HyperionActivity::Failing

    /// Lets client and setup page publish and redraw only on a change.
    [[nodiscard]] auto operator==(const HyperionStatus &) const -> bool = default;
};

// ============================================================================
// === GENERAL ===
// ============================================================================

/// What the plugin's single main-menu hook (`@vaapivideo`) does. Any value but Off hides the main-menu entry and runs
/// that one action directly, so a key macro needs no trailing navigation keys. Stored by number in setup.conf: do not
/// renumber.
enum class QuickAction : uint8_t {
    Off = 0,         ///< Entry shown; opens the quick menu
    Zoom = 1,        ///< Cycles the zoom one stop
    Mediaplayer = 2, ///< Opens the file browser
    Passthrough = 3, ///< Toggles audio passthrough
    Ambient = 4,     ///< Opens the ambient light menu
    Pip = 5,         ///< Opens the picture-in-picture menu
};

/// Derived from the last enumerator.
inline constexpr int CONFIG_QUICK_ACTION_COUNT = static_cast<int>(QuickAction::Pip) + 1;

/// Lowercase label for a QuickAction; see PassthroughModeName().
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
        case QuickAction::Pip:
            return trNOOP("picture in picture");
    }
    return "?"; // unreachable; for -Wreturn-type
}

// ============================================================================
// === BOOKMARKS ===
// ============================================================================

inline constexpr int CONFIG_BOOKMARK_CAPACITY = 5; ///< Resume bookmarks kept (setup.conf Bookmark1..N)

/// One resume bookmark: setup.conf `vaapivideo.Bookmark<N> = <positionMs> <uri>`. Only the single-threaded SetupParse()
/// touches VaapiConfig::bookmarks directly; later the SVDRP thread may tear a player down, so everything else goes
/// through the locked accessors in mediaplayer.cpp.
struct MediaBookmark {
    int positionMs{0}; ///< Resume position, > 0 when stored; 0 from BuildBookmark() drops the URI's bookmark
    std::string uri;   ///< Canonical path of the entry; empty = unused slot

    /// Lets a flush tell whether the list changed while it was saving.
    [[nodiscard]] auto operator==(const MediaBookmark &) const -> bool = default;
};

/// The setup.conf value of @p bookmark, as SetupParse() reads it back.
[[nodiscard]] auto FormatBookmarkValue(const MediaBookmark &bookmark) -> std::string;

/// Locked snapshot, most recent first, without empty slots or repeated URIs.
[[nodiscard]] auto ReadBookmarks() -> std::vector<MediaBookmark>;

// ============================================================================
// === PLUGIN CONFIGURATION ===
// ============================================================================

/// Plugin configuration from setup.conf and the command line. The atomics change at any time, by the setup menu on the
/// main thread and by SVDRP on its own; readers load them relaxed, as each is independent of the others.
struct VaapiConfig {
    // --- Audio ---
    std::atomic<int> passthroughLatency{0}; ///< A/V offset for IEC61937 passthrough (ms); + delays audio
    std::atomic<PassthroughMode> passthroughMode{PassthroughMode::Auto}; ///< Re-read on every codec change
    std::atomic<PcmChannelMode> pcmChannelMode{PcmChannelMode::Auto};    ///< Decoded-PCM channel policy, read per frame
    std::atomic<int> pcmLatency{0}; ///< A/V offset for decoded PCM (ms); + delays audio

    // --- Video ---
    // Re-read on every filter-graph rebuild.
    std::atomic<bool> deband{false}; ///< Software debanding (gradfun)
    /// 10-bit SDR output; SetDeepColorLink() hands the link depth to the display.
    std::atomic<DeepColorMode> deepColor{DeepColorMode::Off};
    std::atomic<DeintMode> deintMode{DeintMode::Auto};           ///< Deinterlacer selection
    std::atomic<int> denoiseLevel{CONFIG_DENOISE_LEVEL_DEFAULT}; ///< Strength for DenoiseMode::Hw
    std::atomic<DenoiseMode> denoiseMode{DenoiseMode::Auto};     ///< Denoise selection
    std::atomic<HdrMode> hdrMode{HdrMode::Auto};                 ///< HDR output, also re-read on every codec change
    std::atomic<ScaleMode> scaleMode{ScaleMode::Auto};           ///< Scaler selection
    std::atomic<int> sharpenLevel{CONFIG_SHARPEN_LEVEL_DEFAULT}; ///< Strength for SharpenMode::Hw
    std::atomic<SharpenMode> sharpenMode{SharpenMode::Auto};     ///< Sharpening selection

    // --- Display mode ---
    // Re-read at every mode evaluation.
    std::atomic<bool> matchRefreshRate{false}; ///< Match the CRTC refresh rate to the stream's frame rate
    std::atomic<bool> matchResolution{false};  ///< Match the CRTC resolution to the stream's coded size
    std::atomic<MaxRefreshMode> maxRefreshRate{MaxRefreshMode::Hz60};      ///< Ceiling of the refresh search
    std::atomic<MinResolutionMode> minResolution{MinResolutionMode::P720}; ///< Floor of the resolution search
    std::atomic<bool> modeSwitchLiveTv{false};                             ///< Allow mode switching for live TV
    std::atomic<bool> modeSwitchMediaplayer{false};                        ///< Allow mode switching for the mediaplayer
    std::atomic<bool> modeSwitchReplay{false};                             ///< Allow mode switching for recordings

    // --- Zoom ---
    std::atomic<int> zoomActive{0}; ///< Active cycle stop (0 = Off, 1..CONFIG_ZOOM_PRESET_COUNT = preset); never stored
    /// Zoom-in factor per preset in 0.1% (344 enlarges the picture 1.344x, aspect kept); cycling skips 0. The defaults
    /// fill a 16:9 screen from 2.39:1 scope (+34.4%) and 2.00:1 (+12.5%).
    std::array<std::atomic<int>, CONFIG_ZOOM_PRESET_COUNT> zoomLevel{344, 125, 0, 0, 0};

    // --- Picture in picture ---
    std::atomic<int> pipMargin{CONFIG_PIP_MARGIN_DEFAULT};       ///< Distance to the screen's edges in percent
    std::atomic<int> pipOpacity{CONFIG_PIP_OPACITY_DEFAULT};     ///< Opacity in percent, if the VPP can blend
    std::atomic<PipPosition> pipPosition{PipPosition::TopRight}; ///< Corner a window opens in
    std::atomic<int> pipSize{CONFIG_PIP_SIZE_DEFAULT};           ///< Window size in percent, re-read per picture

    // --- Ambient light ---
    // Everything but the atomics only through the Get/Set functions, which lock.
    AmbientSetting ambient;                   ///< Pick on the remote; never stored
    std::atomic<uint32_t> ambientGen{0};      ///< Bumped when SetAmbient() changes the pick, so the client acts at once
    std::atomic<bool> hyperion{false};        ///< Send the video on screen to Hyperion (hyperion.h)
    std::vector<std::string> hyperionEffects; ///< Hyperion's effect names as last read, sorted
    std::atomic<uint32_t> hyperionEffectsGen{0};     ///< Bumped by SetHyperionEffects(), so an open menu redraws
    std::atomic<bool> hyperionEffectsPending{false}; ///< Read the names again, for an effect menu or SVDRP AMBI
    /// Hyperion server "host[:port]"; empty for CONFIG_HYPERION_SERVER_DEFAULT, as a static initializer must not
    /// allocate.
    std::string hyperionServer;
    /// Bumped when SetHyperionServer() changes the server, so the client reconnects at once.
    std::atomic<uint32_t> hyperionServerGen{0};
    HyperionStatus hyperionStatus;              ///< The client's last report
    std::atomic<uint32_t> hyperionStatusGen{0}; ///< Bumped when SetHyperionStatus() changes it
    /// HyperionTestCode() (hyperion.h) of the test pattern the client sends instead of anything else; 0 = none.
    std::atomic<uint32_t> hyperionTest{0};

    // --- General ---
    std::atomic<bool> clearOnChannelSwitch{false}; ///< Black frame on channel switch instead of the last picture
    std::atomic<QuickAction> quickAction{QuickAction::Off}; ///< Main-menu hook behavior

    // --- Outside the setup page ---
    /// Most recent first; an empty uri is an unused slot. For access see MediaBookmark.
    std::array<MediaBookmark, CONFIG_BOOKMARK_CAPACITY> bookmarks;
    DisplayConfig display; ///< Default output mode; written only before threads start
    /// Diagnostic tracing (`-t / --trace`, SVDRP TRACE), never stored. Hot paths ask IsTraceEnabled().
    std::atomic<bool> trace{false};

    // --- Access and setup.conf ---
    [[nodiscard]] auto BuildSummary() const -> std::string;                    ///< One line for the log and SVDRP CONF
    [[nodiscard]] auto GetAmbient() const -> AmbientSetting;                   ///< Locked copy of ambient
    [[nodiscard]] auto GetHyperionEffects() const -> std::vector<std::string>; ///< Locked copy of hyperionEffects
    [[nodiscard]] auto GetHyperionServer() const -> std::string;               ///< Locked copy of hyperionServer
    [[nodiscard]] auto GetHyperionStatus() const -> HyperionStatus;            ///< Locked copy of hyperionStatus
    /// zoomLevel of cycle stop @p stop; 0 for Off or a stop outside the presets.
    [[nodiscard]] auto GetZoomLevelOfStop(int stop) const -> int;
    /// Pick what the ambient light shows; @p effect counts only for AmbientMode::Effect. A change bumps ambientGen.
    auto SetAmbient(AmbientMode mode, std::string_view effect = {}) -> void;
    /// Store the effect names the client read. True, with hyperionEffectsGen bumped, when they changed.
    [[nodiscard]] auto SetHyperionEffects(std::vector<std::string> effects) -> bool;
    /// Store @p server, empty for the default; a change bumps hyperionServerGen. False, and nothing stored, when
    /// ParseHyperionServer() refuses it.
    [[nodiscard]] auto SetHyperionServer(std::string_view server) -> bool;
    auto SetHyperionStatus(HyperionStatus status) -> void; ///< Store @p status; a change bumps hyperionStatusGen
    /// Called by VDR per setup.conf key. True for every key of this plugin, even with a bad value, as VDR logs an
    /// unknown parameter on false; a bad value is logged here and leaves the setting as it was.
    [[nodiscard]] auto SetupParse(const char *name, const char *value) -> bool;
};

// ============================================================================
// === GLOBAL INSTANCE ===
// ============================================================================

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables) -- VDR plugin model, like VDR's Setup
extern VaapiConfig vaapiConfig; ///< The plugin configuration; see VaapiConfig for threading

/// True while diagnostic tracing is on; gates every tsyslog() (common.h).
[[nodiscard]] inline auto IsTraceEnabled() noexcept -> bool {
    return vaapiConfig.trace.load(std::memory_order_relaxed);
}

#endif // VDR_VAAPIVIDEO_CONFIG_H
