// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file subtitle.cpp
 * @brief Subtitle decoding and pacing onto the OSD, and DVD subpicture timing. See subtitle.h for the threading model.
 */

#include "subtitle.h"
#include "common.h"
#include "config.h"
#include "device.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/codec.h>
#include <libavcodec/codec_id.h>
#include <libavcodec/codec_par.h>
#include <libavcodec/packet.h>
#include <libavutil/avutil.h>
#include <libavutil/mathematics.h>
#include <libavutil/rational.h>
}
#pragma GCC diagnostic pop

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/config.h>
#include <vdr/dvbspu.h>
#include <vdr/font.h>
#include <vdr/osd.h>
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

constexpr int64_t SUBTITLE_CUE_MAX_90K = 90000LL * 3600; ///< 1 h window cap: a far-future end would never be pruned
constexpr int64_t SUBTITLE_CUE_DEFAULT_90K = 270000;     ///< 3 s for a cue without duration
/// Sanity limit of start_display_time, normally about 0: a cue with a corrupt one never comes, but would hold a queue
/// slot.
constexpr uint32_t SUBTITLE_CUE_START_DELAY_MAX_MS = 60000;
/// SD PAL canvas for a bitmap stream that declares none (DVB without a DDS).
///@{
constexpr int SUBTITLE_DVB_CANVAS_HEIGHT = 576;
constexpr int SUBTITLE_DVB_CANVAS_WIDTH = 720;
///@}
constexpr int SUBTITLE_DVB_COLORS_MAX = 256;     ///< Palette size of an 8 bpp region
constexpr int SUBTITLE_DVB_DIMENSION_MAX = 4096; ///< Size cap: 16-bit DVB fields can overflow cBitmap's int w*h
constexpr size_t SUBTITLE_QUEUE_CAPACITY = 256;  ///< Pending cues, filled up by a malformed stream or a stuck clock
constexpr int SUBTITLE_SHUTDOWN_TIMEOUT_S = 2;   ///< Action() join timeout in Shutdown()
constexpr int SUBTITLE_TICK_MS = 50;             ///< Interval at which Action() checks the cues against the clock

// --- DVD subpictures ---
constexpr int SUBTITLE_SPU_CLOCK_STALL_MS = 500;      ///< Clock unchanged or absent this long: still frame or pause
constexpr int32_t SUBTITLE_SPU_LEAD_MAX_90K = 900000; ///< Read position further from the screen: another timeline

} // namespace

// ============================================================================
// === SUBTITLE CONVERTER ===
// ============================================================================

cSubtitleConverter::cSubtitleConverter(cVaapiDevice *deviceArg) : cThread("vaapivideo/subtitle"), device(deviceArg) {
    hasExited.store(false, std::memory_order_release);
    if (!Start()) {
        // Shutdown() must not warn about a thread that never ran.
        esyslog("vaapivideo/subtitle: failed to start the subtitle thread");
        stopping.store(true, std::memory_order_release);
        hasExited.store(true, std::memory_order_release);
    }
}

cSubtitleConverter::~cSubtitleConverter() noexcept { Shutdown(); }

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

auto cSubtitleConverter::Close() -> void {
    codecCtx.reset();
    {
        const cMutexLock lock(&cueMutex);
        cues.clear();
    }
    hidePending.store(true, std::memory_order_release);
}

[[nodiscard]] auto cSubtitleConverter::Open(const AVCodecParameters *codecpar) -> bool {
    Close();
    if (codecpar == nullptr) {
        return false;
    }
    const AVCodec *decoder = avcodec_find_decoder(codecpar->codec_id);
    if (decoder == nullptr) {
        esyslog("vaapivideo/subtitle: no decoder for %s", avcodec_get_name(codecpar->codec_id));
        return false;
    }
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> ctx{avcodec_alloc_context3(decoder)};
    if (!ctx) {
        return false;
    }
    if (const int ret = avcodec_parameters_to_context(ctx.get(), codecpar); ret < 0) {
        esyslog("vaapivideo/subtitle: avcodec_parameters_to_context failed: %s", AvErr(ret).data());
        return false;
    }
    // Packets reach Convert() rebased to 90 kHz; the decoder needs that base for start/end_display_time.
    ctx->pkt_timebase = AVRational{.num = 1, .den = 90000};
    if (const int ret = avcodec_open2(ctx.get(), decoder, nullptr); ret < 0) {
        esyslog("vaapivideo/subtitle: avcodec_open2(%s) failed: %s", decoder->name, AvErr(ret).data());
        return false;
    }
    codecCtx = std::move(ctx);
    dsyslog("vaapivideo/subtitle: opened %s decoder", avcodec_get_name(codecpar->codec_id));
    return true;
}

auto cSubtitleConverter::Shutdown() -> void {
    if (hasShutdown.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    stopping.store(true, std::memory_order_release);
    Cancel(SUBTITLE_SHUTDOWN_TIMEOUT_S); // from here this thread owns the OSD
    if (!hasExited.load(std::memory_order_acquire)) {
        // Cancel() killed Action() midway, so its OSD may be half torn down.
        esyslog("vaapivideo/subtitle: subtitle thread did not exit cleanly");
    }

    HideCue();
    codecCtx.reset();
    const cMutexLock lock(&cueMutex);
    cues.clear();
}

// ============================================================================
// === CUE INPUT ===
// ============================================================================

auto cSubtitleConverter::Clear() -> void {
    {
        const cMutexLock lock(&cueMutex);
        cues.clear();
    }
    hidePending.store(true, std::memory_order_release);
    if (codecCtx) {
        // Decoder state from the old position is stale too (dvbsub pages and regions, the text decoders' ASS
        // ReadOrder).
        avcodec_flush_buffers(codecCtx.get());
    }
}

namespace {

/// @p a + @p b, or nullopt on overflow: container timestamps are unvalidated, and a saturated sum would pose as a real
/// one.
[[nodiscard]] auto CheckedAdd90k(int64_t a, int64_t b) noexcept -> std::optional<int64_t> {
    if (b > 0 && a > std::numeric_limits<int64_t>::max() - b) [[unlikely]] {
        return std::nullopt;
    }
    if (b < 0 && a < std::numeric_limits<int64_t>::min() - b) [[unlikely]] {
        return std::nullopt;
    }
    return a + b;
}

/// Scale @p sourceAlpha by VDR's subtitle transparency (0..10), the mapping cDvbSubtitleConverter uses.
[[nodiscard]] auto SubtitleAlpha(uint8_t sourceAlpha, int transparency) noexcept -> uint8_t {
    return static_cast<uint8_t>(static_cast<int>(sourceAlpha) * (10 - std::clamp(transparency, 0, 10)) / 10);
}

// --- Text parsing ---

/// ASCII letter test: std::isalpha follows VDR's locale and could take a UTF-8 lead byte for a tag name.
[[nodiscard]] auto IsAsciiAlpha(char c) noexcept -> bool { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

/// Whether the '<' at @p pos opens a tag ("<letter" or "</letter"); any other, as in "a < b", is cue text.
[[nodiscard]] auto IsHtmlTagStart(std::string_view text, size_t pos) noexcept -> bool {
    size_t name = pos + 1;
    if (name < text.size() && text.at(name) == '/') {
        ++name;
    }
    return name < text.size() && IsAsciiAlpha(text.at(name));
}

/// Value of up to @p maxDigits leading hex digits of @p hex (8 for ASS `AABBGGRR`, 6 for `RRGGBB`), or -1 without any.
[[nodiscard]] auto ParseHex(std::string_view hex, int maxDigits = 6) -> int64_t {
    int64_t value = 0;
    int digits = 0;
    for (const char c : hex) {
        if (std::isxdigit(static_cast<unsigned char>(c)) == 0) {
            break;
        }
        const int digit = (c <= '9') ? (c - '0') : ((AsciiToLower(c) - 'a') + 10);
        value = (value << 4) | digit;
        if (++digits == maxDigits) {
            break;
        }
    }
    return digits > 0 ? value : -1;
}

/// Color (0xRRGGBB, or -1) that an ASS override @p block sets with `\c&Hbbggrr&` or `\1c&Hbbggrr&`, as FFmpeg's subrip
/// decoder writes `<font color>`.
[[nodiscard]] auto ParseAssColor(std::string_view block) -> int32_t {
    for (size_t pos = block.find("c&H"); pos != std::string_view::npos; pos = block.find("c&H", pos + 1)) {
        const char prev = pos > 0 ? block.at(pos - 1) : '\0';
        if (prev != '\\' && prev != '1') {
            continue; // outline (\3c) or shadow (\4c), not the fill color
        }
        // &Hbbggrr& or &Haabbggrr&: the low 24 bits, reordered to 0xRRGGBB.
        if (const int64_t value = ParseHex(block.substr(pos + 3), 8); value >= 0) {
            const auto bgr = static_cast<uint32_t>(value) & 0xFFFFFFU;
            const uint32_t blue = (bgr >> 16) & 0xFF;
            const uint32_t green = (bgr >> 8) & 0xFF;
            const uint32_t red = bgr & 0xFF;
            return static_cast<int32_t>((red << 16) | (green << 8) | blue);
        }
    }
    return -1;
}

/// HTML and teletext color names common in broadcaster SRTs as 0xRRGGBB; -1 if unknown.
[[nodiscard]] auto ParseNamedColor(std::string_view name) -> int32_t {
    struct NamedRgb {
        std::string_view name;
        uint32_t rgb;
    };
    static constexpr std::array<NamedRgb, 8> kColors{{
        {.name = "white", .rgb = 0xFFFFFF},
        {.name = "yellow", .rgb = 0xFFFF00},
        {.name = "green", .rgb = 0x00FF00},
        {.name = "cyan", .rgb = 0x00FFFF},
        {.name = "red", .rgb = 0xFF0000},
        {.name = "magenta", .rgb = 0xFF00FF},
        {.name = "blue", .rgb = 0x0000FF},
        {.name = "black", .rgb = 0x000000},
    }};
    for (const auto &c : kColors) {
        if (IsEqualIgnoringCase(name, c.name)) {
            return static_cast<int32_t>(c.rgb);
        }
    }
    return -1;
}

/// Color (0xRRGGBB, or -1) that the content of a @p tag sets, as `font color="yellow"` or `font color="#rrggbb"`.
[[nodiscard]] auto ParseHtmlColor(std::string_view tag) -> int32_t {
    const size_t key = tag.find("color");
    if (key == std::string_view::npos) {
        return -1;
    }
    size_t i = tag.find('=', key);
    if (i == std::string_view::npos) {
        return -1;
    }
    ++i;
    while (i < tag.size() && (tag.at(i) == ' ' || tag.at(i) == '"' || tag.at(i) == '\'')) {
        ++i;
    }
    size_t j = i;
    while (j < tag.size() && tag.at(j) != '"' && tag.at(j) != '\'' && tag.at(j) != ' ' && tag.at(j) != '>') {
        ++j;
    }
    const std::string_view value = tag.substr(i, j - i);
    if (value.empty()) {
        return -1;
    }
    if (value.front() == '#') {
        const int64_t rgb = ParseHex(value.substr(1));
        return rgb >= 0 ? static_cast<int32_t>(rgb) : -1; // #rrggbb is already 0xRRGGBB
    }
    return ParseNamedColor(value);
}

/// Append @p text to @p out as trimmed, non-empty lines without ASS override blocks `{\...}` and HTML tags `<...>`.
/// "\N", "\n" and newlines break lines, "\h" is a space. A line takes the last color set before its break.
auto AppendLinesFromMarkup(std::string_view text, std::vector<cSubtitleConverter::Line> &out) -> void {
    std::string current;
    int32_t currentColor = -1;
    const auto flush = [&out, &current, &currentColor]() -> void {
        const size_t first = current.find_first_not_of(" \t\r\n");
        if (first != std::string::npos) {
            const size_t last = current.find_last_not_of(" \t\r\n");
            cSubtitleConverter::Line line;
            line.text = current.substr(first, last - first + 1);
            if (currentColor >= 0) {
                line.rgb = static_cast<uint32_t>(currentColor);
                line.hasColor = true;
            }
            out.push_back(std::move(line));
        }
        current.clear();
    };

    for (size_t i = 0; i < text.size();) {
        const char c = text.at(i);
        if (c == '{') { // ASS override block
            const size_t close = text.find('}', i + 1);
            if (close == std::string_view::npos) {
                current.push_back(c); // unmatched: literal text
                ++i;
                continue;
            }
            if (const int32_t color = ParseAssColor(text.substr(i + 1, close - (i + 1))); color >= 0) {
                currentColor = color;
            }
            i = close + 1;
        } else if (c == '<' && IsHtmlTagStart(text, i)) {
            const size_t close = text.find('>', i + 1);
            if (close == std::string_view::npos) {
                current.push_back(c); // unmatched: literal text
                ++i;
                continue;
            }
            const std::string_view tag = text.substr(i + 1, close - (i + 1));
            if (!tag.starts_with('/')) { // a closing tag sets no color, even a malformed "</font color=...>"
                if (const int32_t color = ParseHtmlColor(tag); color >= 0) {
                    currentColor = color;
                }
            }
            i = close + 1;
        } else if (c == '\\' && i + 1 < text.size()) {
            const char next = text.at(i + 1);
            if (next == 'N' || next == 'n') {
                flush();
            } else if (next == 'h') {
                current.push_back(' ');
            } else {
                current.push_back(next); // unknown escape: drop the backslash, keep the char
            }
            i += 2;
        } else if (c == '\n') {
            flush();
            ++i;
        } else if (c == '\r') {
            ++i;
        } else {
            current.push_back(c);
            ++i;
        }
    }
    flush();
}

/// Append the text of FFmpeg's ASS event line @p ass: "ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text".
auto AppendAssLines(const char *ass, std::vector<cSubtitleConverter::Line> &out) -> void {
    const std::string_view event{ass};
    size_t pos = 0;
    int commas = 0;
    for (; pos < event.size() && commas < 8; ++pos) {
        if (event.at(pos) == ',') {
            ++commas;
        }
    }
    AppendLinesFromMarkup(commas == 8 ? event.substr(pos) : event, out);
}

// --- Bitmap decode ---

/// VDR bitmap of one decoded region, nullptr when it is malformed. FFmpeg's palette (data[1]) already has VDR's tColor
/// layout; its alpha is scaled by VDR's subtitle transparency like in cDvbSubtitleConverter, index 0 being the
/// background.
[[nodiscard]] auto BuildRegionBitmap(const AVSubtitleRect *rect) -> std::shared_ptr<const cBitmap> {
    // A negative nb_colors would cast to a huge span, and a linesize below the width would run off the pixel buffer.
    // Refusing the latter also keeps stride > 0 for the division below.
    if (rect == nullptr || rect->w <= 0 || rect->h <= 0 || rect->w > SUBTITLE_DVB_DIMENSION_MAX ||
        rect->h > SUBTITLE_DVB_DIMENSION_MAX || rect->linesize[0] < rect->w || rect->nb_colors <= 0 ||
        rect->data[0] == nullptr || rect->data[1] == nullptr) {
        return nullptr;
    }
    // Checked before the bitmap of up to 16 MB is allocated.
    const auto stride = static_cast<size_t>(rect->linesize[0]);
    const auto height = static_cast<size_t>(rect->h);
    if (height > std::numeric_limits<size_t>::max() / stride) {
        return nullptr; // the span size would overflow
    }

    auto bitmap = std::make_shared<cBitmap>(rect->w, rect->h, 8); // 8 bpp: up to 256 palette colors

    const auto scaleAlpha = [](uint32_t argb, int transparency) -> tColor {
        const uint32_t alpha = SubtitleAlpha(static_cast<uint8_t>((argb >> 24) & 0xFFU), transparency);
        return static_cast<tColor>((alpha << 24) | (argb & 0x00FFFFFFU));
    };
    const auto colors = static_cast<size_t>(std::min(rect->nb_colors, SUBTITLE_DVB_COLORS_MAX));
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) -- C-API: data[1] is a packed uint32 ARGB palette
    const std::span<const uint32_t> palette{reinterpret_cast<const uint32_t *>(rect->data[1]), colors};
    int index = 0;
    for (const uint32_t entry : palette) {
        const int transparency = index == 0 ? Setup.SubtitleBgTransparency : Setup.SubtitleFgTransparency;
        bitmap->SetColor(index, scaleAlpha(entry, transparency));
        ++index;
    }

    const std::span<const uint8_t> pixels{rect->data[0], stride * height};
    for (int y = 0; y < rect->h; ++y) {
        int x = 0;
        for (uint8_t paletteIndex : pixels.subspan(static_cast<size_t>(y) * stride, static_cast<size_t>(rect->w))) {
            if (paletteIndex >= colors) [[unlikely]] {
                paletteIndex = 0; // background, not an uninitialized cPalette entry
            }
            bitmap->SetIndex(x, y, paletteIndex);
            ++x;
        }
    }
    return bitmap;
}

} // namespace

auto cSubtitleConverter::Convert(const AVPacket *packet) -> void {
    if (!codecCtx || packet == nullptr || packet->data == nullptr || packet->size <= 0) {
        return;
    }
    // Subtitles have no frame reorder, so DTS equals PTS.
    const int64_t packetPts = packet->pts != AV_NOPTS_VALUE ? packet->pts : packet->dts;
    // PGS comes one segment per packet and completes at the END segment, whose timestamp is not the presentation time;
    // the decoder sets subtitle.pts from the presentation segment instead.
    const bool isPgs = codecCtx->codec_id == AV_CODEC_ID_HDMV_PGS_SUBTITLE;
    if (packetPts == AV_NOPTS_VALUE && !isPgs) {
        return; // a cue without timestamp cannot be placed
    }

    AVSubtitle subtitle{};
    int gotSubtitle = 0;
    const int ret = avcodec_decode_subtitle2(codecCtx.get(), &subtitle, &gotSubtitle, packet);
    if (ret < 0) {
        dsyslog("vaapivideo/subtitle: avcodec_decode_subtitle2 failed: %s", AvErr(ret).data());
        return;
    }
    if (gotSubtitle == 0) {
        avsubtitle_free(&subtitle);
        return;
    }
    int64_t cuePts = packetPts;
    if (isPgs && subtitle.pts != AV_NOPTS_VALUE) {
        constexpr AVRational kAvTimeBase{.num = 1, .den = AV_TIME_BASE};
        constexpr AVRational k90kHz{.num = 1, .den = 90000};
        cuePts = av_rescale_q(subtitle.pts, kAvTimeBase, k90kHz);
    }

    // start_display_time delays the cue from its pts (VobSub's SPU start command).
    if (cuePts == AV_NOPTS_VALUE || subtitle.start_display_time > SUBTITLE_CUE_START_DELAY_MAX_MS) [[unlikely]] {
        avsubtitle_free(&subtitle);
        return;
    }
    // The products cannot overflow (uint32 ms * 90 < 2^39).
    const auto cueStart = CheckedAdd90k(cuePts, static_cast<int64_t>(subtitle.start_display_time) * PTS_TICKS_PER_MS);
    const auto defaultEnd = CheckedAdd90k(cuePts, SUBTITLE_CUE_DEFAULT_90K);
    if (!cueStart || !defaultEnd) [[unlikely]] {
        avsubtitle_free(&subtitle);
        return;
    }
    const int64_t start90k = *cueStart;
    // DVB and VobSub trust the decoder's end (page timeout, SPU stop command), as MP4 and mkvmerge may stretch the
    // packet duration to the next cue; text trusts the packet duration. Each falls back to the other, then to the
    // default.
    const bool preferDecoderTiming =
        codecCtx->codec_id == AV_CODEC_ID_DVB_SUBTITLE || codecCtx->codec_id == AV_CODEC_ID_DVD_SUBTITLE;
    std::optional<int64_t> durationEnd;
    if (packet->duration > 0) {
        durationEnd = CheckedAdd90k(cuePts, packet->duration);
    }
    std::optional<int64_t> decoderEnd;
    if (subtitle.end_display_time != 0 && subtitle.end_display_time != UINT32_MAX) {
        decoderEnd = CheckedAdd90k(cuePts, static_cast<int64_t>(subtitle.end_display_time) * PTS_TICKS_PER_MS);
    }
    // PGS has no end (UINT32_MAX): the page holds until the next display set, up to SUBTITLE_CUE_MAX_90K.
    int64_t end90k = subtitle.end_display_time == UINT32_MAX ? std::numeric_limits<int64_t>::max() : *defaultEnd;
    if (preferDecoderTiming) {
        if (decoderEnd) {
            end90k = *decoderEnd;
        } else if (durationEnd) {
            end90k = *durationEnd;
        }
    } else {
        if (durationEnd) {
            end90k = *durationEnd;
        } else if (decoderEnd) {
            end90k = *decoderEnd;
        }
    }
    // A window that ends at or before its start would never match in Action().
    const auto fallbackEnd = CheckedAdd90k(start90k, SUBTITLE_CUE_DEFAULT_90K);
    const auto maxEnd = CheckedAdd90k(start90k, SUBTITLE_CUE_MAX_90K);
    if (!fallbackEnd || !maxEnd) [[unlikely]] {
        avsubtitle_free(&subtitle);
        return;
    }
    if (end90k <= start90k) {
        end90k = *fallbackEnd;
    }
    end90k = std::min(end90k, *maxEnd);

    Cue cue;
    cue.start90k = start90k;
    cue.end90k = end90k;
    for (unsigned i = 0; i < subtitle.num_rects; ++i) {
        const AVSubtitleRect *rect = subtitle.rects[i];
        if (rect == nullptr) {
            continue;
        }
        if (rect->type == SUBTITLE_ASS && rect->ass != nullptr) {
            AppendAssLines(rect->ass, cue.lines);
        } else if (rect->type == SUBTITLE_TEXT && rect->text != nullptr) {
            AppendLinesFromMarkup(rect->text, cue.lines);
        } else if (rect->type == SUBTITLE_BITMAP) {
            if (auto bitmap = BuildRegionBitmap(rect)) {
                cue.regions.push_back({.bitmap = std::move(bitmap), .x = rect->x, .y = rect->y});
            }
        }
    }
    // The decoder reports the canvas on its context (DVB display definition, PGS presentation segment, VobSub "size:"
    // line).
    if (!cue.regions.empty()) {
        cue.canvasWidth = codecCtx->width > 0 ? codecCtx->width : SUBTITLE_DVB_CANVAS_WIDTH;
        cue.canvasHeight = codecCtx->height > 0 ? codecCtx->height : SUBTITLE_DVB_CANVAS_HEIGHT;
    }
    avsubtitle_free(&subtitle);

    // Insert in start order, on which Action() relies: a start delay can put a cue after one from a later packet.
    const cMutexLock lock(&cueMutex);
    const auto next = std::ranges::upper_bound(cues, start90k, {}, &Cue::start90k);
    const bool clear = cue.lines.empty() && cue.regions.empty();
    // A bitmap page or an empty decode (DVB end of display set, empty PGS display set) ends the page before it, even if
    // the capacity check below then drops the new one.
    if ((clear || !cue.regions.empty()) && next != cues.begin()) {
        if (Cue &prev = *std::prev(next); !prev.regions.empty()) {
            prev.end90k = std::min(prev.end90k, start90k);
        }
    }
    if (clear) {
        return;
    }
    if (!cue.regions.empty() && next != cues.end()) {
        cue.end90k = std::min(cue.end90k, next->start90k);
    }
    if (cues.size() >= SUBTITLE_QUEUE_CAPACITY) {
        return;
    }
    cue.serial = nextCueSerial++;
    if (nextCueSerial == 0) {
        nextCueSerial = 1; // 0 is reserved
    }
    cues.insert(next, std::move(cue));
}

// ============================================================================
// === cThread OVERRIDES ===
// ============================================================================

auto cSubtitleConverter::Action() -> void {
    while (!stopping.load(std::memory_order_acquire)) {
        if (hidePending.exchange(false, std::memory_order_acq_rel)) {
            HideCue();
        }

        // The audio clock is the presentation position. GetSTC(), the last released video PTS, runs ahead of the screen
        // by the display queue and only stands in without an audio clock (video-only, before the anchor).
        int64_t clock90k = AV_NOPTS_VALUE;
        if (device != nullptr) {
            clock90k = device->GetAudioClock();
            if (clock90k == AV_NOPTS_VALUE) {
                clock90k = device->GetSTC();
            }
        }
        if (clock90k >= 0) {
            Cue activeCue;
            uint64_t activeSerial = 0; // 0 = no cue is due
            {
                const cMutexLock lock(&cueMutex);
                while (!cues.empty() && cues.front().end90k <= clock90k) {
                    cues.pop_front();
                }
                const Cue *latest = nullptr; // latest cue that is due
                for (const Cue &cue : cues) {
                    if (cue.start90k > clock90k) {
                        break; // nothing later can match
                    }
                    if (clock90k < cue.end90k) {
                        latest = &cue;
                    }
                }
                // Copy only a cue not yet shown, so the usual tick copies nothing.
                if (latest != nullptr) {
                    activeSerial = latest->serial;
                    if (activeSerial != shownCueSerial) {
                        activeCue = *latest;
                    }
                }
            }

            if (activeSerial != 0) {
                // Latched only after a successful draw, so a transient OSD failure is retried at the next tick.
                if (activeSerial != shownCueSerial) {
                    const bool shown = activeCue.regions.empty() ? ShowTextCue(activeCue) : ShowBitmapCue(activeCue);
                    if (shown) {
                        shownCueSerial = activeSerial;
                    }
                }
            } else if (shownCueSerial != 0) {
                HideCue();
            }
        }

        cCondWait::SleepMs(SUBTITLE_TICK_MS);
    }
    hasExited.store(true, std::memory_order_release); // tells Shutdown() that the OSD's owner has left
}

// ============================================================================
// === CUE RENDERING ===
// ============================================================================

auto cSubtitleConverter::HideCue() -> void {
    if (osd != nullptr) {
        // Unlink from cOsd's global list before destruction, or a concurrent ~cOsd in VDR's main loop could call the
        // virtual SetActive() on this half-destroyed OSD. cOsd::Delete() and Deregister() come from core patches; the
        // checks need a template parameter, as a non-dependent requires on a missing member is a hard error, not false.
        const auto deleteOsdCompat = []<typename TOsd>(TOsd *&target) -> void {
            if constexpr (requires { TOsd::Delete(target); }) {
                TOsd::Delete(target); // also deregisters and nulls
            } else {
                if constexpr (requires { target->Deregister(); }) {
                    target->Deregister();
                }
                delete target; // the cVaapiOsd dtor hides the plane
                target = nullptr;
            }
        };
        deleteOsdCompat(osd);
    }
    osdLeft = 0;
    osdTop = 0;
    osdAreaWidth = 0;
    osdAreaHeight = 0;
    shownCueSerial = 0;
}

// Mirrors cDvbSubtitleConverter::SetOsdData() and cDvbSubtitleBitmaps::Draw(), but blits the regions one by one: an
// 8-bit composite could need more than 256 colors across their palettes.
auto cSubtitleConverter::ShowBitmapCue(const Cue &cue) -> bool {
    if (device == nullptr || cue.regions.empty()) {
        return false;
    }
    int osdWidth = 0;
    int osdHeight = 0;
    double outputPixelAspect = 1.0;
    device->GetOsdSize(osdWidth, osdHeight, outputPixelAspect);
    if (osdWidth <= 0 || osdHeight <= 0) {
        return false;
    }
    const int canvasWidth = cue.canvasWidth > 0 ? cue.canvasWidth : SUBTITLE_DVB_CANVAS_WIDTH;
    const int canvasHeight = cue.canvasHeight > 0 ? cue.canvasHeight : SUBTITLE_DVB_CANVAS_HEIGHT;

    // The OSD covers only the regions' bounding box. Each region is clipped to the canvas first, or a malformed one
    // would oversize the OSD; DrawScaledBitmap() clips the drawing itself.
    int x1 = canvasWidth;
    int y1 = canvasHeight;
    int x2 = 0;
    int y2 = 0;
    for (const BitmapRegion &region : cue.regions) {
        if (!region.bitmap) {
            continue;
        }
        const int regionX1 = std::clamp(region.x, 0, canvasWidth);
        const int regionY1 = std::clamp(region.y, 0, canvasHeight);
        const int regionX2 = static_cast<int>(std::clamp<int64_t>(
            static_cast<int64_t>(region.x) + region.bitmap->Width(), 0, static_cast<int64_t>(canvasWidth)));
        const int regionY2 = static_cast<int>(std::clamp<int64_t>(
            static_cast<int64_t>(region.y) + region.bitmap->Height(), 0, static_cast<int64_t>(canvasHeight)));
        if (regionX2 <= regionX1 || regionY2 <= regionY1) {
            continue; // entirely off-canvas
        }
        x1 = std::min(x1, regionX1);
        y1 = std::min(y1, regionY1);
        x2 = std::max(x2, regionX2);
        y2 = std::max(y2, regionY2);
    }
    if (x2 <= x1 || y2 <= y1) {
        return false;
    }
    const int bboxWidth = x2 - x1;
    const int bboxHeight = y2 - y1;

    // A canvas of the video's size uses its pixels, so it takes the video's display aspect (16:9 DVD: 720 px stored,
    // 1024 shown). Others have square pixels, as in cDvbSubtitleConverter::SetOsdData().
    int videoWidth = 0;
    int videoHeight = 0;
    double videoAspect = 0.0;
    device->GetVideoSize(videoWidth, videoHeight, videoAspect);
    const double canvasAspect = videoWidth == canvasWidth && videoHeight == canvasHeight && videoAspect > 0.0
                                    ? videoAspect
                                    : static_cast<double>(canvasWidth) / canvasHeight;
    // OSD pixels are not square on anamorphic SD timings (64:45), for which the video fit compensates too.
    const double rasterAspect = canvasAspect / (outputPixelAspect > 0.0 ? outputPixelAspect : 1.0);
    const double factorY = std::min(static_cast<double>(osdHeight) / canvasHeight,
                                    static_cast<double>(osdWidth) / (canvasHeight * rasterAspect));
    const double factorX = factorY * rasterAspect * canvasHeight / canvasWidth;
    const double deltaX = (osdWidth - (canvasWidth * factorX)) / 2.0;
    const double deltaY = (osdHeight - (canvasHeight * factorY)) / 2.0;
    const int areaWidth = std::max(1, static_cast<int>(std::lround(bboxWidth * factorX)));
    const int areaHeight = std::max(1, static_cast<int>(std::lround(bboxHeight * factorY)));
    const int left =
        std::clamp(static_cast<int>(std::lround(deltaX + (factorX * x1))), 0, std::max(0, osdWidth - areaWidth));
    const int top = std::clamp(static_cast<int>(std::lround(deltaY + (factorY * y1))) + Setup.SubtitleOffset, 0,
                               std::max(0, osdHeight - areaHeight));

    const bool reuse =
        osd != nullptr && osdLeft == left && osdTop == top && osdAreaWidth == areaWidth && osdAreaHeight == areaHeight;
    if (reuse) {
        osd->DrawRectangle(0, 0, areaWidth - 1, areaHeight - 1, clrTransparent); // clear the prior page
    } else {
        HideCue();
        osd = cOsdProvider::NewOsd(left, top, OSD_LEVEL_SUBTITLES);
        if (osd == nullptr) {
            return false;
        }
        const tArea area = {.x1 = 0, .y1 = 0, .x2 = areaWidth - 1, .y2 = areaHeight - 1, .bpp = 32};
        if (osd->SetAreas(&area, 1) != oeOk) {
            HideCue();
            return false;
        }
        osdLeft = left;
        osdTop = top;
        osdAreaWidth = areaWidth;
        osdAreaHeight = areaHeight;
    }

    // The OSD's origin is the bounding box's top left corner.
    for (const BitmapRegion &region : cue.regions) {
        const int drawX = static_cast<int>(std::lround(factorX * (region.x - x1)));
        const int drawY = static_cast<int>(std::lround(factorY * (region.y - y1)));
        // VDR's antialiased upscaler reads a 2x2 neighborhood: a one-pixel-wide or -high region would
        // read before its bitmap.
        const bool antiAlias = Setup.AntiAlias != 0 && region.bitmap->Width() > 1 && region.bitmap->Height() > 1;
        osd->DrawScaledBitmap(drawX, drawY, *region.bitmap, factorX, factorY, antiAlias);
    }
    osd->Flush();
    return true;
}

auto cSubtitleConverter::ShowTextCue(const Cue &cue) -> bool {
    int osdWidth = 0;
    int osdHeight = 0;
    double aspect = 1.0;
    if (device == nullptr) {
        return false;
    }
    device->GetOsdSize(osdWidth, osdHeight, aspect);
    if (osdWidth <= 0 || osdHeight <= 0) {
        return false;
    }

    // The floor keeps the text readable in SD modes.
    const int fontHeight = std::max(28, osdHeight / 20);
    const std::unique_ptr<cFont> font{cFont::CreateFont(Setup.FontOsd, fontHeight)};
    if (!font) {
        esyslog("vaapivideo/subtitle: failed to create the subtitle font");
        return false;
    }
    const int lineHeight = font->Height();
    if (lineHeight <= 0) {
        return false;
    }

    const int padX = std::max(6, fontHeight / 3);
    const int padY = std::max(2, fontHeight / 8);
    // Bounded by the visible height, so a very long cue cannot grow drawLines or the OSD buffer without limit.
    const int maxBandLines = std::max(1, (osdHeight - (2 * padY)) / lineHeight);

    // VDR's subtitle transparency (0 = opaque .. 10 = invisible), mapped like cDvbSubtitleConverter.
    const uint8_t textAlpha = SubtitleAlpha(ALPHA_OPAQUE, Setup.SubtitleFgTransparency);

    // A wrapped line keeps its color on every row.
    struct DrawLine {
        std::string text;
        tColor textColor;
    };
    std::vector<DrawLine> drawLines;
    const int maxTextWidth = std::max(1, osdWidth - (2 * padX));
    for (const Line &line : cue.lines) {
        if (line.text.empty()) {
            continue;
        }
        const uint32_t rgb = line.hasColor ? line.rgb : 0xFFFFFF;
        const tColor textColor = ArgbToColor(textAlpha, (rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF);
        cTextWrapper wrapper(line.text.c_str(), font.get(), maxTextWidth);
        for (int k = 0; k < wrapper.Lines(); ++k) {
            // Keep the bottom-most rows.
            if (drawLines.size() == static_cast<size_t>(maxBandLines)) {
                drawLines.erase(drawLines.begin());
            }
            drawLines.push_back({.text = wrapper.GetLine(k), .textColor = textColor});
        }
    }
    if (drawLines.empty()) {
        HideCue();
        return true; // no failure, or Action() would retry every tick
    }

    // At least kReuseBandLines, with the lines bottom-aligned, so that consecutive cues of 1 to 3 lines share one OSD
    // geometry.
    constexpr int kReuseBandLines = 3;
    const auto lineCount = static_cast<int>(drawLines.size());
    const int bandLines = std::min(std::max(lineCount, kReuseBandLines), maxBandLines);
    const int bandHeight = std::min(osdHeight, (lineHeight * bandLines) + (2 * padY));
    const int top = std::clamp(osdHeight - std::max(8, osdHeight / 14) - bandHeight + Setup.SubtitleOffset, 0,
                               std::max(0, osdHeight - bandHeight));
    const int firstLineY = padY + ((bandLines - lineCount) * lineHeight);

    // An OSD's geometry is fixed, so only a cue of the same shape can reuse it. A gap still destroys it, which frees
    // the single OSD plane for menus and the replay bar.
    const bool reuse =
        osd != nullptr && osdLeft == 0 && osdAreaWidth == osdWidth && osdAreaHeight == bandHeight && osdTop == top;
    if (reuse) {
        osd->DrawRectangle(0, 0, osdWidth - 1, bandHeight - 1, clrTransparent); // clear the prior cue
    } else {
        HideCue(); // the previous one has another shape
        osd = cOsdProvider::NewOsd(0, top, OSD_LEVEL_SUBTITLES);
        if (osd == nullptr) {
            return false;
        }
        const tArea area = {.x1 = 0, .y1 = 0, .x2 = osdWidth - 1, .y2 = bandHeight - 1, .bpp = 32};
        if (osd->SetAreas(&area, 1) != oeOk) {
            HideCue();
            return false;
        }
        osdLeft = 0;
        osdTop = top;
        osdAreaWidth = osdWidth;
        osdAreaHeight = bandHeight;
    }

    // Black backing box: 50% opaque at SubtitleBgTransparency 0, invisible at 10.
    const auto boxAlpha = SubtitleAlpha(ALPHA_OPAQUE / 2, Setup.SubtitleBgTransparency);
    const tColor boxColor = ArgbToColor(boxAlpha, 0x00, 0x00, 0x00);
    for (int i = 0; i < lineCount; ++i) {
        const DrawLine &line = drawLines.at(static_cast<size_t>(i));
        // DrawText() paints the box, just wide enough for the text, and centers the glyphs.
        const int boxWidth = std::min(osdWidth, font->Width(line.text.c_str()) + (2 * padX));
        const int x = (osdWidth - boxWidth) / 2;
        const int y = firstLineY + (i * lineHeight);
        osd->DrawText(x, y, line.text.c_str(), line.textColor, boxColor, font.get(), boxWidth, lineHeight, taCenter);
    }
    osd->Flush();
    return true;
}

// ============================================================================
// === DVD SUBPICTURE DECODER ===
// ============================================================================

// ============================================================================
// === cDvbSpuDecoder OVERRIDES ===
// ============================================================================

auto cVaapiSpuDecoder::Draw() -> void {
    // The base closes its own OSD before it opens one, so only someone else's blocks it.
    if (!IsVisible() && cOsd::IsOpen()) {
        return;
    }
    cDvbSpuDecoder::Draw();
}

auto cVaapiSpuDecoder::Empty() -> void {
    if (!inBase) { // the base empties itself on a corrupt subpicture; the queued ones stay valid
        pendingSpus.clear();
        readPts.reset();
        lastClock = AV_NOPTS_VALUE;
        clockStallTimer.Set(); // a new position: wait for its first picture
    }
    cDvbSpuDecoder::Empty();
}

auto cVaapiSpuDecoder::processSPU(uint32_t pts, uint8_t *buffer, bool AllowedShow) -> void {
    SpuBuffer data{buffer};
    if (pendingSpus.size() >= SUBTITLE_QUEUE_CAPACITY) [[unlikely]] {
        return; // only a stuck screen clock could fill it
    }
    pendingSpus.push_back({.allowedShow = AllowedShow, .clut = clut, .data = std::move(data), .pts = pts});
    readPts = pts;
    (void)Advance();
}

auto cVaapiSpuDecoder::setPalette(uint32_t *paletteArg) -> void {
    Clut newClut{};
    std::copy_n(paletteArg, newClut.size(), newClut.begin());
    clut = newClut;
}

auto cVaapiSpuDecoder::setTime(uint32_t pts) -> int {
    if (inBase) { // the base's processSPU() finishes the previous subpicture at the new one's PTS
        return cDvbSpuDecoder::setTime(std::max(pts, 1U)); // a genuine 0 is not the redraw sentinel
    }
    if (pts != 0) {
        readPts = pts;
    }
    return Advance();
}

// ============================================================================
// === SUBPICTURE TIMING ===
// ============================================================================

auto cVaapiSpuDecoder::Advance() -> int {
    const std::optional<uint32_t> screenPts = GetScreenTime();
    if (screenPts) {
        InstallDueSpus(*screenPts);
    }
    inBase = true;
    // The base takes 0 as "redraw only", which is right without a time; a genuine 0 must run its commands.
    const int result = cDvbSpuDecoder::setTime(screenPts ? std::max(*screenPts, 1U) : 0);
    inBase = false;
    return result;
}

[[nodiscard]] auto cVaapiSpuDecoder::GetScreenTime() -> std::optional<uint32_t> {
    // The STC stands in without audio, as in cSubtitleConverter::Action(). Sentinels, not a sign test: the unwrapped
    // clock is negative before the first PTS of a stream that starts just past the 33-bit wrap.
    int64_t clock = device.GetAudioClock();
    if (clock == AV_NOPTS_VALUE) {
        const int64_t stc = device.GetSTC();
        clock = stc == -1 ? AV_NOPTS_VALUE : stc;
    }
    if (clock != lastClock) {
        lastClock = clock;
        clockStallTimer.Set();
    }
    // A clock frozen (still frame, pause) or absent this long never reaches what was read ahead of it, so the read
    // position counts, as in the stock decoder.
    const bool frozen = clockStallTimer.Elapsed() >= SUBTITLE_SPU_CLOCK_STALL_MS;
    if (clock == AV_NOPTS_VALUE) {
        return frozen ? readPts : std::nullopt; // wait for the first picture
    }
    const auto onScreen = static_cast<uint32_t>(clock);
    if (!readPts) {
        return onScreen;
    }
    // The player cuts its 33-bit PTS to 32 bits, so the clock is cut too and compared modulo 2^32. A screen ahead of
    // the read position (reading paused) still counts.
    const auto lead90k = static_cast<int32_t>(*readPts - onScreen);
    if (lead90k > SUBTITLE_SPU_LEAD_MAX_90K || lead90k < -SUBTITLE_SPU_LEAD_MAX_90K) {
        return readPts; // another timeline (a PTS jump at a cell boundary)
    }
    return frozen && lead90k > 0 ? *readPts : onScreen;
}

auto cVaapiSpuDecoder::InstallDueSpus(uint32_t screenPts) -> void {
    while (!pendingSpus.empty()) {
        // Further ahead than any read-ahead means another timeline (a PTS jump at a cell boundary). Waiting for it
        // would hold back every later cue, so it goes in at once, as in the stock decoder.
        const auto ahead90k = static_cast<int32_t>(pendingSpus.front().pts - screenPts);
        if (ahead90k > 0 && ahead90k <= SUBTITLE_SPU_LEAD_MAX_90K) {
            return;
        }
        PendingSpu due = std::move(pendingSpus.front());
        pendingSpus.pop_front(); // before the base runs, which may call back into this object
        inBase = true;
        cDvbSpuDecoder::processSPU(due.pts, due.data.release(), due.allowedShow);
        if (due.clut) { // after the previous subpicture was finished with its own CLUT
            cDvbSpuDecoder::setPalette(due.clut->data());
        }
        inBase = false;
    }
}
