// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file config.cpp
 * @brief DisplayConfig and VaapiConfig: resolution parsing and setup.conf load/store.
 */

#include "config.h"

// POSIX
#include <strings.h>

// C++ Standard Library
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

// Audio latency bounds live in config.h (CONFIG_AUDIO_LATENCY_{MIN,MAX}_MS) so the parse path
// here and the setup-menu UI share one source of truth -- keep them in lockstep.
constexpr uint32_t CONFIG_VIDEO_HEIGHT_MAX = 2160U; ///< 4K UHD ceiling for ParseResolution() (px)
constexpr uint32_t CONFIG_VIDEO_WIDTH_MAX = 3840U;  ///< 4K UHD ceiling for ParseResolution() (px)

} // namespace

// ============================================================================
// === DISPLAY CONFIGURATION ===
// ============================================================================

[[nodiscard]] auto DisplayConfig::GetAspectRatio() const noexcept -> double {
    if (outputHeight == 0) [[unlikely]] {
        return CONFIG_DISPLAY_ASPECT_DEFAULT;
    }
    return static_cast<double>(outputWidth) / static_cast<double>(outputHeight);
}

[[nodiscard]] auto DisplayConfig::ParseResolution(const char *resolutionStr) -> bool {
    if (!resolutionStr || resolutionStr[0] == '\0') [[unlikely]] {
        esyslog("vaapivideo/config: empty resolution string");
        return false;
    }

    // Required format: WIDTHxHEIGHT@RATE (e.g. "1920x1080@50"). No optional fields, no
    // whitespace tolerance -- callers feed values straight from setup.conf / CLI args.
    const char *widthStart = resolutionStr;
    const char *xPos = std::strchr(widthStart, 'x');
    if (!xPos) [[unlikely]] {
        esyslog("vaapivideo/config: invalid resolution format '%s' (missing 'x')", resolutionStr);
        return false;
    }

    const char *heightStart = xPos + 1;
    const char *atPos = std::strchr(heightStart, '@');
    if (!atPos) [[unlikely]] {
        esyslog("vaapivideo/config: invalid resolution format '%s' (missing '@')", resolutionStr);
        return false;
    }

    const char *rateStart = atPos + 1;
    const char *rateEnd = rateStart + std::strlen(rateStart);

    // For each field, require std::from_chars to consume *exactly* up to the delimiter:
    // ec == errc{} alone would accept "1920abc" by stopping at 'a'.
    uint32_t width{};
    auto [ptrW, ecW] = std::from_chars(widthStart, xPos, width);
    if (ecW != std::errc{} || ptrW != xPos) [[unlikely]] {
        esyslog("vaapivideo/config: invalid width in '%s'", resolutionStr);
        return false;
    }

    uint32_t height{};
    auto [ptrH, ecH] = std::from_chars(heightStart, atPos, height);
    if (ecH != std::errc{} || ptrH != atPos) [[unlikely]] {
        esyslog("vaapivideo/config: invalid height in '%s'", resolutionStr);
        return false;
    }

    uint32_t rate{};
    auto [ptrR, ecR] = std::from_chars(rateStart, rateEnd, rate);
    if (ecR != std::errc{} || ptrR != rateEnd) [[unlikely]] {
        esyslog("vaapivideo/config: invalid refresh rate in '%s'", resolutionStr);
        return false;
    }

    // Sanity bounds, not hardware limits: 640x480 / 23 Hz catches 24p content with rounding
    // slack; 4K / 120 Hz is the ceiling the VAAPI/DRM stack is exercised against. Anything
    // outside is almost certainly a typo and would just propagate to a confusing modeset
    // failure later.
    if (width < 640 || width > CONFIG_VIDEO_WIDTH_MAX) [[unlikely]] {
        esyslog("vaapivideo/config: width %u outside valid range [640, %u]", width, CONFIG_VIDEO_WIDTH_MAX);
        return false;
    }
    if (height < 480 || height > CONFIG_VIDEO_HEIGHT_MAX) [[unlikely]] {
        esyslog("vaapivideo/config: height %u outside valid range [480, %u]", height, CONFIG_VIDEO_HEIGHT_MAX);
        return false;
    }
    if (rate < 23 || rate > 120) [[unlikely]] {
        esyslog("vaapivideo/config: refresh rate %u outside valid range [23, 120]", rate);
        return false;
    }

    outputWidth = width;
    outputHeight = height;
    refreshRate = rate;
    isyslog("vaapivideo/config: resolution set to %ux%u@%u (aspect %.3f:1)", outputWidth, outputHeight, refreshRate,
            GetAspectRatio());
    return true;
}

// ============================================================================
// === PLUGIN CONFIGURATION ===
// ============================================================================

[[nodiscard]] auto VaapiConfig::ZoomLevelOfStop(int stop) const -> int {
    if (stop < 1 || stop > CONFIG_ZOOM_PRESET_COUNT) {
        return 0;
    }
    return zoomLevel.at(static_cast<size_t>(stop - 1)).load(std::memory_order_relaxed);
}

[[nodiscard]] auto VaapiConfig::GetSummary() const -> std::string {
    const std::vector<MediaBookmark> marks = LoadBookmarks(); // locked: a teardown thread may be writing them
    // Zoom levels are stored in tenths-of-% zoom-in factor; render as a human-readable list.
    std::string zoom;
    for (size_t i = 0; i < zoomLevel.size(); ++i) {
        const int level = zoomLevel.at(i).load(std::memory_order_relaxed);
        if (level <= 0) {
            zoom += std::format("{}{}=off", i == 0 ? "" : " ", i + 1);
        } else {
            zoom += std::format("{}{}=+{:.1f}%", i == 0 ? "" : " ", i + 1, static_cast<double>(level) / 10.0);
        }
    }
    // Post-processing policies; a hardware denoise/sharpen shows its strength ("hardware:4").
    const auto withLevel = [](const char *name, bool hardware, const std::atomic<int> &level) -> std::string {
        return hardware ? std::format("{}:{}", name, level.load(std::memory_order_relaxed)) : std::string{name};
    };
    const DenoiseMode denoise = denoiseMode.load(std::memory_order_relaxed);
    const SharpenMode sharpen = sharpenMode.load(std::memory_order_relaxed);
    const std::string postProc = std::format(
        "deint={} denoise={} sharpen={} scale={}", DeinterlaceModeName(deinterlaceMode.load(std::memory_order_relaxed)),
        withLevel(DenoiseModeName(denoise), denoise == DenoiseMode::Hw, denoiseLevel),
        withLevel(SharpenModeName(sharpen), sharpen == SharpenMode::Hw, sharpenLevel),
        ScaleModeName(scaleMode.load(std::memory_order_relaxed)));
    const std::string mark = marks.empty() ? std::string{"none"}
                                           : std::format("{} (latest: {} @ {}ms)", marks.size(), marks.front().uri,
                                                         marks.front().positionMs);
    // Display mode switching: render the scope switches as a compact source list so an all-off
    // (i.e. legacy) configuration is obvious at a glance.
    std::string modeScope;
    const auto appendScope = [&modeScope](bool enabled, std::string_view label) -> void {
        if (!enabled) {
            return;
        }
        if (!modeScope.empty()) {
            modeScope += '+';
        }
        modeScope += label;
    };
    appendScope(modeSwitchLiveTv.load(std::memory_order_relaxed), "live");
    appendScope(modeSwitchReplay.load(std::memory_order_relaxed), "replay");
    appendScope(modeSwitchMediaplayer.load(std::memory_order_relaxed), "media");
    const std::string modeSwitch = std::format(
        "rate={} res={} min={} max={} scope={}", matchRefreshRate.load(std::memory_order_relaxed) ? "on" : "off",
        matchResolution.load(std::memory_order_relaxed) ? "on" : "off",
        MinResolutionModeName(minResolution.load(std::memory_order_relaxed)),
        MaxRefreshModeName(maxRefreshRate.load(std::memory_order_relaxed)), modeScope.empty() ? "none" : modeScope);
    return std::format("PCM Latency: {}ms, Passthrough Latency: {}ms, Passthrough: {}, PCM channels: {}, HDR: {}, "
                       "Clear on channel switch: {}, Quick action: {}, Trace: {}, Post-proc: {}, Mode switch: {}, "
                       "Zoom levels (0=off): {}, Bookmarks: {}",
                       pcmLatency.load(std::memory_order_relaxed), passthroughLatency.load(std::memory_order_relaxed),
                       PassthroughModeName(passthroughMode.load(std::memory_order_relaxed)),
                       PcmChannelModeName(pcmChannelMode.load(std::memory_order_relaxed)),
                       HdrModeName(hdrMode.load(std::memory_order_relaxed)),
                       clearOnChannelSwitch.load(std::memory_order_relaxed) ? "on" : "off",
                       QuickActionName(quickAction.load(std::memory_order_relaxed)),
                       trace.load(std::memory_order_relaxed) ? "on" : "off", postProc, modeSwitch, zoom, mark);
}

namespace {

/// Don't promise "the default": the target may already hold an earlier duplicate that parsed. The
/// line stays on disk until that key is stored again, and with duplicates SetupStore() drops only
/// the first of them, so more than one save cycle can be needed.
auto RejectValue(const char *key, const char *value, std::string_view why) -> void {
    esyslog("vaapivideo/config: %s value '%s' %.*s -- keeping the current value", key, value,
            static_cast<int>(why.size()), why.data());
}

/// from_chars over the WHOLE string -- stopping at the first bad character would accept "50x" as 50.
[[nodiscard]] auto ParseWholeInt(const char *value) -> std::optional<int> {
    int parsed{};
    const auto *end = value + std::strlen(value);
    const auto [ptr, ec] = std::from_chars(value, end, parsed);
    if (ec != std::errc{} || ptr != end) [[unlikely]] {
        return std::nullopt;
    }
    return parsed;
}

/// Relaxed store: every consumer re-reads on its own cadence (audio latency per packet, zoom per
/// filter rebuild).
auto ParseBoundedIntValue(const char *key, const char *value, std::atomic<int> &target, int min, int max) -> void {
    const auto parsed = ParseWholeInt(value);
    if (!parsed) [[unlikely]] {
        RejectValue(key, value, "is not a number");
        return;
    }
    if (*parsed < min || *parsed > max) [[unlikely]] {
        RejectValue(key, value, std::format("is outside [{},{}]", min, max));
        return;
    }
    target.store(*parsed, std::memory_order_relaxed);
}

/// Only VDR's canonical 0/1 encoding: anything else is a corrupt line, not an implicit false.
auto ParseBoolValue(const char *key, const char *value, std::atomic<bool> &target) -> void {
    const std::string_view v{value};
    if (v != "0" && v != "1") [[unlikely]] {
        RejectValue(key, value, "is not 0 or 1");
        return;
    }
    target.store(v == "1", std::memory_order_relaxed);
}

/// VDR's compactspace() (cSetupLine::Parse) trims a value and folds whitespace runs, and a line break ends it: so
/// '%', control bytes and every space but a lone inner one go out as %XX.
[[nodiscard]] auto EscapeBookmarkUri(std::string_view uri) -> std::string {
    std::string out;
    out.reserve(uri.size());
    for (size_t i = 0; i < uri.size(); ++i) {
        const auto byte = static_cast<unsigned char>(uri.at(i));
        const bool innerSpace =
            byte == ' ' && i > 0 && i + 1 < uri.size() && uri.at(i - 1) != ' ' && uri.at(i + 1) != ' ';
        if (byte == '%' || byte < ' ' || (byte == ' ' && !innerSpace)) {
            out += std::format("%{:02X}", byte);
        } else {
            out += static_cast<char>(byte);
        }
    }
    return out;
}

/// Inverse of EscapeBookmarkUri(); nullopt on a '%' without two hex digits.
[[nodiscard]] auto UnescapeBookmarkUri(std::string_view text) -> std::optional<std::string> {
    std::string out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        if (text.at(i) != '%') {
            out += text.at(i);
            continue;
        }
        unsigned byte{};
        const std::string hex{text.substr(i + 1, 2)};
        const auto *end = hex.c_str() + hex.size();
        const auto [ptr, ec] = std::from_chars(hex.c_str(), end, byte, 16);
        if (hex.size() != 2 || ec != std::errc{} || ptr != end) [[unlikely]] {
            return std::nullopt;
        }
        out += static_cast<char>(byte);
        i += 2;
    }
    return out;
}

/// "<positionMs> <escaped uri>", as FormatBookmarkValue() writes it.
[[nodiscard]] auto ParseBookmarkValue(std::string_view value) -> std::optional<MediaBookmark> {
    const auto space = value.find(' ');
    if (space == std::string_view::npos) [[unlikely]] {
        return std::nullopt;
    }
    const auto position = ParseWholeInt(std::string{value.substr(0, space)}.c_str());
    auto uri = UnescapeBookmarkUri(value.substr(space + 1));
    if (!position || *position < 0 || !uri || uri->empty()) [[unlikely]] {
        return std::nullopt;
    }
    return MediaBookmark{.uri = std::move(*uri), .positionMs = *position};
}

/// Enum indices are contiguous from zero -- that is what cMenuEditStraItem writes -- so @p count
/// alone bounds them.
template <typename EnumT>
auto ParseEnumValue(const char *key, const char *value, std::atomic<EnumT> &target, int count) -> void {
    const auto parsed = ParseWholeInt(value);
    if (!parsed) [[unlikely]] {
        RejectValue(key, value, "is not a number");
        return;
    }
    if (*parsed < 0 || *parsed >= count) [[unlikely]] {
        RejectValue(key, value, std::format("is outside [0,{}]", count - 1));
        return;
    }
    target.store(static_cast<EnumT>(*parsed), std::memory_order_relaxed);
}

} // namespace

[[nodiscard]] auto FormatBookmarkValue(const MediaBookmark &bm) -> std::string {
    return std::format("{} {}", bm.positionMs, EscapeBookmarkUri(bm.uri));
}

[[nodiscard]] auto VaapiConfig::SetupParse(const char *name, const char *value) -> bool {
    if (!name || !value) [[unlikely]] {
        return false;
    }

    // Matched with strcasecmp like the PLUGINS.html reference implementation, and because VDR's own
    // lookup (cSetupLine::Compare) is: exact matching here would ignore a hand-edited
    // "vaapivideo.maxrefreshrate" that Store() then happily updates. Key spellings must track the
    // SetupStore() calls in vaapivideo.cpp -- a typo drops the setting silently.
    if (strcasecmp(name, "PcmLatency") == 0) {
        ParseBoundedIntValue("PcmLatency", value, pcmLatency, CONFIG_AUDIO_LATENCY_MIN_MS, CONFIG_AUDIO_LATENCY_MAX_MS);
        return true;
    }
    if (strcasecmp(name, "PassthroughLatency") == 0) {
        ParseBoundedIntValue("PassthroughLatency", value, passthroughLatency, CONFIG_AUDIO_LATENCY_MIN_MS,
                             CONFIG_AUDIO_LATENCY_MAX_MS);
        return true;
    }
    if (strcasecmp(name, "PassthroughMode") == 0) {
        ParseEnumValue("PassthroughMode", value, passthroughMode, CONFIG_PASSTHROUGH_MODE_COUNT);
        return true;
    }
    if (strcasecmp(name, "HdrMode") == 0) {
        ParseEnumValue("HdrMode", value, hdrMode, CONFIG_HDR_MODE_COUNT);
        return true;
    }
    if (strcasecmp(name, "PcmChannelMode") == 0) {
        ParseEnumValue("PcmChannelMode", value, pcmChannelMode, CONFIG_PCM_CHANNEL_MODE_COUNT);
        return true;
    }
    if (strcasecmp(name, "ClearOnChannelSwitch") == 0) {
        ParseBoolValue("ClearOnChannelSwitch", value, clearOnChannelSwitch);
        return true;
    }
    if (strcasecmp(name, "QuickAction") == 0) {
        ParseEnumValue("QuickAction", value, quickAction, CONFIG_QUICK_ACTION_COUNT);
        return true;
    }
    if (strcasecmp(name, "DeinterlaceMode") == 0) {
        ParseEnumValue("DeinterlaceMode", value, deinterlaceMode, CONFIG_DEINTERLACE_MODE_COUNT);
        return true;
    }
    if (strcasecmp(name, "DenoiseMode") == 0) {
        ParseEnumValue("DenoiseMode", value, denoiseMode, CONFIG_DENOISE_MODE_COUNT);
        return true;
    }
    if (strcasecmp(name, "DenoiseLevel") == 0) {
        ParseBoundedIntValue("DenoiseLevel", value, denoiseLevel, CONFIG_DENOISE_LEVEL_MIN, CONFIG_DENOISE_LEVEL_MAX);
        return true;
    }
    if (strcasecmp(name, "SharpenMode") == 0) {
        ParseEnumValue("SharpenMode", value, sharpenMode, CONFIG_SHARPEN_MODE_COUNT);
        return true;
    }
    if (strcasecmp(name, "SharpenLevel") == 0) {
        ParseBoundedIntValue("SharpenLevel", value, sharpenLevel, CONFIG_SHARPEN_LEVEL_MIN, CONFIG_SHARPEN_LEVEL_MAX);
        return true;
    }
    if (strcasecmp(name, "ScaleMode") == 0) {
        ParseEnumValue("ScaleMode", value, scaleMode, CONFIG_SCALE_MODE_COUNT);
        return true;
    }
    // Display mode switching: both match policies and all three scopes default to off, so a
    // setup.conf predating the feature keeps the legacy fixed-mode behaviour.
    if (strcasecmp(name, "MatchRefreshRate") == 0) {
        ParseBoolValue("MatchRefreshRate", value, matchRefreshRate);
        return true;
    }
    if (strcasecmp(name, "MatchResolution") == 0) {
        ParseBoolValue("MatchResolution", value, matchResolution);
        return true;
    }
    if (strcasecmp(name, "MinResolution") == 0) {
        ParseEnumValue("MinResolution", value, minResolution, CONFIG_MIN_RESOLUTION_MODE_COUNT);
        return true;
    }
    if (strcasecmp(name, "MaxRefreshRate") == 0) {
        ParseEnumValue("MaxRefreshRate", value, maxRefreshRate, CONFIG_MAX_REFRESH_MODE_COUNT);
        return true;
    }
    if (strcasecmp(name, "ModeSwitchLiveTv") == 0) {
        ParseBoolValue("ModeSwitchLiveTv", value, modeSwitchLiveTv);
        return true;
    }
    if (strcasecmp(name, "ModeSwitchMediaplayer") == 0) {
        ParseBoolValue("ModeSwitchMediaplayer", value, modeSwitchMediaplayer);
        return true;
    }
    if (strcasecmp(name, "ModeSwitchReplay") == 0) {
        ParseBoolValue("ModeSwitchReplay", value, modeSwitchReplay);
        return true;
    }
    // Keys Zoom1..Zoom<N>, written by the SetupStore() loop in vaapivideo.cpp. zoomActive is
    // deliberately not persisted: zoom is transient and must reset to Off on every restart.
    static_assert(CONFIG_ZOOM_PRESET_COUNT <= 9, "key decode below reads a single preset digit");
    if (strncasecmp(name, "Zoom", 4) == 0 && name[4] != '\0' && name[5] == '\0') {
        const int preset = name[4] - '1';
        if (preset >= 0 && preset < CONFIG_ZOOM_PRESET_COUNT) {
            ParseBoundedIntValue(name, value, zoomLevel.at(static_cast<size_t>(preset)), CONFIG_ZOOM_LEVEL_MIN,
                                 CONFIG_ZOOM_LEVEL_MAX);
            return true;
        }
    }
    // Keys Bookmark1..Bookmark<N>, written by FlushPendingBookmarkSave(); the uri is checked at use.
    static_assert(CONFIG_BOOKMARK_CAPACITY <= 9, "key decode below reads a single slot digit");
    if (strncasecmp(name, "Bookmark", 8) == 0 && name[8] != '\0' && name[9] == '\0') {
        const int slot = name[8] - '1';
        if (slot >= 0 && slot < CONFIG_BOOKMARK_CAPACITY) {
            if (auto bm = ParseBookmarkValue(value)) {
                bookmarks.at(static_cast<size_t>(slot)) = std::move(*bm);
            } else {
                RejectValue(name, value, "is not '<positionMs> <uri>'");
            }
            return true;
        }
    }

    // Not ours -- a key a newer build wrote, or an older one dropped. VDR keeps the line, so a
    // build that owns it again still finds its value.
    return false;
}

// ============================================================================
// === GLOBAL INSTANCE ===
// ============================================================================

// NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables) -- VDR plugin model, like VDR's Setup
VaapiConfig vaapiConfig; // process-wide singleton declared extern in config.h
