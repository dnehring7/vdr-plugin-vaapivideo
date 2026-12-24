// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file config.cpp
 * @brief DisplayConfig and VaapiConfig: resolution parsing and setup.conf load/store.
 */

#include "config.h"

// POSIX
#include <arpa/inet.h>
#include <strings.h>
#include <sys/socket.h>

// C++ Standard Library
#include <array>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

// The audio latency bounds live in config.h: the setup menu shares them.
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

    // Strict WIDTHxHEIGHT@RATE, such as "1920x1080@50": no optional fields, no whitespace.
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

    // Sanity bounds, not hardware limits: 23 Hz admits 23.976p written as 23, and 4K / 120 Hz is the ceiling the
    // VAAPI/DRM stack is tested against. A value outside is almost certainly a typo that would surface later as a
    // confusing modeset failure.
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
    dsyslog("vaapivideo/config: set resolution %ux%u@%uHz -- aspect=%.3f", outputWidth, outputHeight, refreshRate,
            GetAspectRatio());
    return true;
}

// ============================================================================
// === HYPERION ===
// ============================================================================

[[nodiscard]] auto AmbientDescription(const AmbientSetting &pick) -> std::string {
    switch (pick.mode) {
        case AmbientMode::Video:
            return "video";
        case AmbientMode::Off:
            return "off";
        case AmbientMode::Effect:
            break;
    }
    return "effect " + pick.effect;
}

[[nodiscard]] auto ParseHyperionServer(std::string_view server) -> std::optional<HyperionServerAddress> {
    // Host names as resolvers take them; "_" for local names that break the DNS rule. Also a scope's interface name.
    constexpr std::string_view kNameChars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._";
    if (server.empty() || server.size() >= CONFIG_HYPERION_SERVER_CAPACITY) {
        return std::nullopt;
    }
    HyperionServerAddress address{.host = server, .port = CONFIG_HYPERION_PORT_DEFAULT};
    bool ipv6 = false;
    if (server.starts_with('[')) {
        const size_t close = server.find(']');
        const std::string_view rest = close == std::string_view::npos ? "" : server.substr(close + 1);
        if (close == std::string_view::npos || (!rest.empty() && !rest.starts_with(':'))) {
            return std::nullopt;
        }
        address.host = server.substr(1, close - 1);
        if (!rest.empty()) {
            address.port = rest.substr(1);
        }
        ipv6 = true;
    } else if (const size_t colon = server.find(':'); colon != std::string_view::npos) {
        // One colon separates the port; more make a bare IPv6 address, which takes the default port.
        ipv6 = server.rfind(':') != colon;
        if (!ipv6) {
            address.host = server.substr(0, colon);
            address.port = server.substr(colon + 1);
        }
    }

    unsigned port = 0;
    const char *const portEnd = std::to_address(address.port.end());
    if (const auto [end, error] = std::from_chars(std::to_address(address.port.begin()), portEnd, port);
        error != std::errc{} || end != portEnd || port == 0 || port > 65535) {
        return std::nullopt;
    }
    if (!ipv6) {
        return !address.host.empty() && address.host.find_first_not_of(kNameChars) == std::string_view::npos
                   ? std::optional{address}
                   : std::nullopt;
    }
    // An IPv6 literal, with an optional "%interface" scope (fe80::1%eth0).
    const size_t scope = address.host.find('%');
    if (scope != std::string_view::npos &&
        (scope + 1 == address.host.size() ||
         address.host.substr(scope + 1).find_first_not_of(kNameChars) != std::string_view::npos)) {
        return std::nullopt;
    }
    std::array<uint8_t, 16> bytes{};
    const std::string literal{address.host.substr(0, scope)};
    return inet_pton(AF_INET6, literal.c_str(), bytes.data()) == 1 ? std::optional{address} : std::nullopt;
}

// ============================================================================
// === MEDIA BOOKMARKS ===
// ============================================================================

namespace {

/// VDR's compactspace() (cSetupLine::Parse) trims a value and folds whitespace runs, and a line break ends it: so
/// `'%'`, control bytes and every space but a lone inner one go out as `%XX`.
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

} // namespace

[[nodiscard]] auto FormatBookmarkValue(const MediaBookmark &bm) -> std::string {
    return std::format("{} {}", bm.positionMs, EscapeBookmarkUri(bm.uri));
}

// ============================================================================
// === PLUGIN CONFIGURATION ===
// ============================================================================

[[nodiscard]] auto VaapiConfig::BuildSummary() const -> std::string {
    const std::vector<MediaBookmark> marks = ReadBookmarks(); // locked: a teardown thread may be writing them
    // Zoom levels are tenths of a percent.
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
    const std::string postProc =
        std::format("deint='{}' denoise='{}' deband={} sharpen='{}' scale='{}'",
                    DeinterlaceModeName(deinterlaceMode.load(std::memory_order_relaxed)),
                    withLevel(DenoiseModeName(denoise), denoise == DenoiseMode::Hw, denoiseLevel),
                    deband.load(std::memory_order_relaxed) ? "on" : "off",
                    withLevel(SharpenModeName(sharpen), sharpen == SharpenMode::Hw, sharpenLevel),
                    ScaleModeName(scaleMode.load(std::memory_order_relaxed)));
    const std::string mark =
        marks.empty() ? std::string{}
                      : std::format(" latest='{}' position={}ms", marks.front().uri, marks.front().positionMs);
    // Scope switches as a "live,replay" list, "none" when all are off.
    std::string modeScope;
    const auto appendScope = [&modeScope](bool enabled, std::string_view label) -> void {
        if (!enabled) {
            return;
        }
        if (!modeScope.empty()) {
            modeScope += ',';
        }
        modeScope += label;
    };
    appendScope(modeSwitchLiveTv.load(std::memory_order_relaxed), "live");
    appendScope(modeSwitchReplay.load(std::memory_order_relaxed), "replay");
    appendScope(modeSwitchMediaplayer.load(std::memory_order_relaxed), "media");
    const std::string modeSwitch = std::format("rate={} resolution={} min={} max='{}' scope={}",
                                               matchRefreshRate.load(std::memory_order_relaxed) ? "on" : "off",
                                               matchResolution.load(std::memory_order_relaxed) ? "on" : "off",
                                               MinResolutionModeName(minResolution.load(std::memory_order_relaxed)),
                                               MaxRefreshModeName(maxRefreshRate.load(std::memory_order_relaxed)),
                                               modeScope.empty() ? "none" : modeScope);
    const std::string ambientLight =
        hyperion.load(std::memory_order_relaxed)
            ? std::format("server='{}' light='{}'", GetHyperionServer(), AmbientDescription(GetAmbient()))
            : std::string{"off"};
    return std::format("pcm_latency={}ms passthrough_latency={}ms passthrough={} pcm_channels={} hdr={} "
                       "10bit_output={} clear_on_switch={} quick_action='{}' trace={}; post-processing: {}; "
                       "mode switch: {}; zoom: {}; hyperion: {}; bookmarks: count={}{}",
                       pcmLatency.load(std::memory_order_relaxed), passthroughLatency.load(std::memory_order_relaxed),
                       PassthroughModeName(passthroughMode.load(std::memory_order_relaxed)),
                       PcmChannelModeName(pcmChannelMode.load(std::memory_order_relaxed)),
                       HdrModeName(hdrMode.load(std::memory_order_relaxed)),
                       DeepColorModeName(deepColor.load(std::memory_order_relaxed)),
                       clearOnChannelSwitch.load(std::memory_order_relaxed) ? "on" : "off",
                       QuickActionName(quickAction.load(std::memory_order_relaxed)),
                       trace.load(std::memory_order_relaxed) ? "on" : "off", postProc, modeSwitch, zoom, ambientLight,
                       marks.size(), mark);
}

namespace {

/// Guards the Hyperion members of VaapiConfig (ambient, effects, server, status): the main thread and the
/// Hyperion client share them.
[[nodiscard]] auto HyperionMutex() -> cMutex & {
    static cMutex mutex;
    return mutex;
}

} // namespace

[[nodiscard]] auto VaapiConfig::GetAmbient() const -> AmbientSetting {
    const cMutexLock lock(&HyperionMutex());
    return ambient;
}

[[nodiscard]] auto VaapiConfig::GetHyperionEffects() const -> std::vector<std::string> {
    const cMutexLock lock(&HyperionMutex());
    return hyperionEffects;
}

[[nodiscard]] auto VaapiConfig::GetHyperionServer() const -> std::string {
    const cMutexLock lock(&HyperionMutex());
    return hyperionServer.empty() ? std::string{CONFIG_HYPERION_SERVER_DEFAULT} : hyperionServer;
}

[[nodiscard]] auto VaapiConfig::GetHyperionStatus() const -> HyperionStatus {
    const cMutexLock lock(&HyperionMutex());
    return hyperionStatus;
}

[[nodiscard]] auto VaapiConfig::GetZoomLevelOfStop(int stop) const -> int {
    if (stop < 1 || stop > CONFIG_ZOOM_PRESET_COUNT) {
        return 0;
    }
    return zoomLevel.at(static_cast<size_t>(stop - 1)).load(std::memory_order_relaxed);
}

auto VaapiConfig::SetAmbient(AmbientMode mode, std::string_view effect) -> void {
    const cMutexLock lock(&HyperionMutex());
    if (mode != AmbientMode::Effect) {
        effect = {};
    }
    if (mode != ambient.mode || effect != ambient.effect) {
        ambient.mode = mode;
        ambient.effect = effect;
        ambientGeneration.fetch_add(1, std::memory_order_release);
    }
}

[[nodiscard]] auto VaapiConfig::SetHyperionEffects(std::vector<std::string> effects) -> bool {
    const cMutexLock lock(&HyperionMutex());
    if (effects == hyperionEffects) {
        return false;
    }
    hyperionEffects = std::move(effects);
    hyperionEffectsGeneration.fetch_add(1, std::memory_order_release);
    return true;
}

[[nodiscard]] auto VaapiConfig::SetHyperionServer(std::string_view server) -> bool {
    if (server == CONFIG_HYPERION_SERVER_DEFAULT) {
        server = {};
    } else if (!server.empty() && !ParseHyperionServer(server)) {
        return false;
    }
    const cMutexLock lock(&HyperionMutex());
    if (server != hyperionServer) {
        hyperionServer = server;
        hyperionServerGeneration.fetch_add(1, std::memory_order_release);
    }
    return true;
}

auto VaapiConfig::SetHyperionStatus(HyperionStatus status) -> void {
    const cMutexLock lock(&HyperionMutex());
    if (status != hyperionStatus) {
        hyperionStatus = std::move(status);
        hyperionStatusGeneration.fetch_add(1, std::memory_order_release);
    }
}

namespace {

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

/// Parse "<positionMs> <escaped uri>", as FormatBookmarkValue() writes it; position 0 is no bookmark.
[[nodiscard]] auto ParseBookmarkValue(std::string_view value) -> std::optional<MediaBookmark> {
    const auto space = value.find(' ');
    if (space == std::string_view::npos) [[unlikely]] {
        return std::nullopt;
    }
    const auto position = ParseWholeInt(std::string{value.substr(0, space)}.c_str());
    auto uri = UnescapeBookmarkUri(value.substr(space + 1));
    if (!position || *position <= 0 || !uri || uri->empty()) [[unlikely]] {
        return std::nullopt;
    }
    return MediaBookmark{.positionMs = *position, .uri = std::move(*uri)};
}

/// Log a rejected setup.conf value. It says "keeping the current value", not "the default": an earlier duplicate
/// of the key may have parsed. The bad line stays on disk until the key is stored again, and SetupStore() replaces
/// only the first of several duplicates, so that can take more than one save.
auto RejectValue(const char *key, const char *value, std::string_view why) -> void {
    esyslog("vaapivideo/config: %s value '%s' %.*s -- keeping the current value", key, value,
            static_cast<int>(why.size()), why.data());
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

/// Relaxed store: every consumer re-reads on its own cadence (latency at each frame sync, zoom and filter
/// strengths at each filter rebuild).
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

[[nodiscard]] auto VaapiConfig::SetupParse(const char *name, const char *value) -> bool {
    if (!name || !value) [[unlikely]] {
        return false;
    }

    // strcasecmp, like PLUGINS.html and VDR's own lookup (cSetupLine::Compare): exact matching would ignore a
    // hand-edited "vaapivideo.maxrefreshrate" that Store() then updates. Key spellings must match the SetupStore()
    // calls (vaapivideo.cpp, mediaplayer.cpp); a typo drops the setting silently.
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
    if (strcasecmp(name, "DeepColor") == 0) {
        ParseEnumValue("DeepColor", value, deepColor, CONFIG_DEEP_COLOR_MODE_COUNT);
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
    if (strcasecmp(name, "Deband") == 0) {
        ParseBoolValue("Deband", value, deband);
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
    // Display mode switching: every switch defaults to off, so a setup.conf without these keys keeps the fixed
    // --resolution mode.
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
    if (strcasecmp(name, "Hyperion") == 0) {
        ParseBoolValue("Hyperion", value, hyperion);
        return true;
    }
    if (strcasecmp(name, "HyperionServer") == 0) {
        if (!SetHyperionServer(value)) [[unlikely]] {
            RejectValue("HyperionServer", value, "is not a host[:port] with a port of 1 to 65535");
        }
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
                RejectValue(name, value, "is not '<positionMs> <uri>' with a position above 0");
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
VaapiConfig vaapiConfig;
