// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file subtitle.cpp
 * @brief cSubtitleConverter: decode subtitle cues and pace them onto the OSD.
 *
 * See subtitle.h for the threading model and the rendering path. DVB palette bitmaps are rebuilt
 * as VDR cBitmaps and scaled onto the OSD.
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

namespace {

// ============================================================================
// === LOCAL CONSTANTS ===
// ============================================================================

constexpr int64_t SUBTITLE_CUE_DURATION_DEFAULT_90K = 270000; ///< 3 s fallback when a cue carries no duration.
/// 1 h window ceiling: a valid but far-future end would wedge an unprunable cue at the queue front.
constexpr int64_t SUBTITLE_CUE_DURATION_MAX_90K = 90000LL * 3600;
/// start_display_time sanity bound (decoders emit about 0): a corrupt huge delay would break the queue's
/// ascending-start order.
constexpr uint32_t SUBTITLE_CUE_START_DELAY_MAX_MS = 60000;
constexpr size_t SUBTITLE_QUEUE_CAPACITY = 256; ///< Pending-cue bound (both decoders): malformed stream, stuck clock.
constexpr int SUBTITLE_SHUTDOWN_TIMEOUT_S = 2;  ///< Action() join timeout in Shutdown().
constexpr int SUBTITLE_TICK_MS = 50;            ///< Pacing cadence: how often Action() re-checks the cue vs clock.
constexpr int SUBTITLE_DVB_CANVAS_WIDTH = 720;  ///< SD PAL canvas width for a DVB stream without a DDS
constexpr int SUBTITLE_DVB_CANVAS_HEIGHT = 576; ///< SD PAL canvas height for a DVB stream without a DDS
constexpr int SUBTITLE_DVB_COLORS_MAX = 256;    ///< 8 bpp palette ceiling for a DVB region bitmap.
/// Region w/h ceiling (a UHD canvas is 3840x2160): the 16-bit DVB fields allow 65535, which overflows
/// cBitmap's int w*h.
constexpr int SUBTITLE_DVB_DIMENSION_MAX = 4096;

// DVD subpictures (cVaapiSpuDecoder).
constexpr int SUBTITLE_SPU_CLOCK_STALL_MS = 500;      ///< Clock unchanged or absent this long: still frame or pause
constexpr int32_t SUBTITLE_SPU_LEAD_MAX_90K = 900000; ///< Read position further from the screen: another timeline

} // namespace

// ============================================================================
// === SUBTITLE CONVERTER CLASS ===
// ============================================================================

// Start the pacing thread up front, so the first cue of a newly enabled track is timed against the clock at
// once. It idles cheaply (SUBTITLE_TICK_MS) until cues arrive.
cSubtitleConverter::cSubtitleConverter(cVaapiDevice *device) : cThread("vaapivideo/subtitle"), device_(device) {
    hasExited_.store(false, std::memory_order_release);
    if (!Start()) {
        // Keep the latch consistent so Shutdown() doesn't wait on / warn about a thread that never ran.
        esyslog("vaapivideo/subtitle: failed to start subtitle thread");
        stopping_.store(true, std::memory_order_release);
        hasExited_.store(true, std::memory_order_release);
    }
}

cSubtitleConverter::~cSubtitleConverter() noexcept { Shutdown(); }

// ============================================================================
// === LIFECYCLE (demux thread) ===
// ============================================================================

// Close() and Clear() hide via the atomic, never the OSD here: only the Action thread may touch it.
auto cSubtitleConverter::Close() -> void {
    codecCtx_.reset();
    {
        const cMutexLock lock(&cueMutex_);
        cues_.clear();
    }
    hideRequested_.store(true, std::memory_order_release);
}

[[nodiscard]] auto cSubtitleConverter::Open(const AVCodecParameters *codecpar) -> bool {
    Close(); // drop any prior decoder, cues, and on-screen text
    if (codecpar == nullptr) {
        return false;
    }
    const AVCodec *decoder = avcodec_find_decoder(codecpar->codec_id);
    if (decoder == nullptr) {
        esyslog("vaapivideo/subtitle: no decoder for codec %s", avcodec_get_name(codecpar->codec_id));
        return false;
    }
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> ctx{avcodec_alloc_context3(decoder)};
    if (!ctx) {
        return false;
    }
    if (const int ret = avcodec_parameters_to_context(ctx.get(), codecpar); ret < 0) {
        esyslog("vaapivideo/subtitle: parameters_to_context: %s", AvErr(ret).data());
        return false;
    }
    // Packets reach Convert() already rebased to the 90 kHz domain, so tell the decoder that base;
    // its start/end_display_time then track real cue timing when a stream relies on them.
    ctx->pkt_timebase = AVRational{.num = 1, .den = 90000};
    if (const int ret = avcodec_open2(ctx.get(), decoder, nullptr); ret < 0) {
        esyslog("vaapivideo/subtitle: avcodec_open2: %s", AvErr(ret).data());
        return false;
    }
    codecCtx_ = std::move(ctx);
    isyslog("vaapivideo/subtitle: track open (%s)", avcodec_get_name(codecpar->codec_id));
    return true;
}

auto cSubtitleConverter::Shutdown() -> void {
    if (hasShutdown_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    stopping_.store(true, std::memory_order_release);
    Cancel(SUBTITLE_SHUTDOWN_TIMEOUT_S); // join Action(): from here this thread solely owns the OSD
    if (!hasExited_.load(std::memory_order_acquire)) {
        // Cancel() timed out and force-canceled Action() midway; the OSD it owns may be half torn down.
        esyslog("vaapivideo/subtitle: subtitle thread did not exit cleanly");
    }

    HideCue();
    codecCtx_.reset();
    const cMutexLock lock(&cueMutex_);
    cues_.clear();
}

// ============================================================================
// === CUE INPUT (demux thread) ===
// ============================================================================

auto cSubtitleConverter::Clear() -> void {
    // Drop the queue and request the hide first, so the stale overlay goes at Action()'s next tick.
    {
        const cMutexLock lock(&cueMutex_);
        cues_.clear();
    }
    hideRequested_.store(true, std::memory_order_release);
    if (codecCtx_) {
        // Same stream, new position: decoder state from the old one is stale too (dvbsub page/region
        // state, the text decoders' ASS ReadOrder count).
        avcodec_flush_buffers(codecCtx_.get());
    }
}

namespace {

/// Checked add for 90 kHz cue timing: pts/duration arrive unvalidated from the container, and a
/// malformed file must neither overflow (UB) nor yield a saturated value posing as a real timestamp.
/// nullopt = not representable; the caller decides how to degrade.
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

/// ASCII-only letter test: std::isalpha is locale-sensitive and VDR installs the user's locale, so
/// UTF-8 lead bytes must never pass as a tag name.
[[nodiscard]] auto IsAsciiAlpha(char c) noexcept -> bool { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

/// Whether the '<' at @p pos opens something tag-shaped ("<letter" / "</letter"). Anything else --
/// "a < b", "</ >", a trailing '<' -- is literal cue text, not markup.
[[nodiscard]] auto LooksLikeHtmlTagStart(std::string_view text, size_t pos) noexcept -> bool {
    size_t name = pos + 1;
    if (name < text.size() && text.at(name) == '/') {
        ++name;
    }
    return name < text.size() && IsAsciiAlpha(text.at(name));
}

/// Parse @p hex (no leading '#'/'&H') as up to @p maxDigits hex digits (8 for ASS `&HAABBGGRR`, 6 for
/// `#RRGGBB`). Returns the value, or -1 if there are no digits.
[[nodiscard]] auto ParseHex(std::string_view hex, int maxDigits = 6) -> int64_t {
    int64_t value = 0;
    int digits = 0;
    for (const char c : hex) {
        if (std::isxdigit(static_cast<unsigned char>(c)) == 0) {
            break;
        }
        const int d = (c <= '9') ? (c - '0') : ((std::tolower(static_cast<unsigned char>(c)) - 'a') + 10);
        value = (value << 4) | d;
        if (++digits == maxDigits) {
            break;
        }
    }
    return digits > 0 ? value : -1;
}

/// Color from an ASS override block (content between {}), such as `\c&Hbbggrr&` / `\1c&Hbbggrr&` (the
/// ffmpeg subrip decoder emits `<font color>` in this form). ASS stores B,G,R; returns 0xRRGGBB or -1.
[[nodiscard]] auto ParseAssColor(std::string_view block) -> int32_t {
    for (size_t p = block.find("c&H"); p != std::string_view::npos; p = block.find("c&H", p + 1)) {
        const char prev = p > 0 ? block.at(p - 1) : '\0';
        if (prev != '\\' && prev != '1') {
            continue; // skip \3c (outline) / \4c (shadow): only the primary fill color counts
        }
        // &Hbbggrr& or &Haabbggrr& (alpha in the high byte): the low 24 bits, reordered to 0xRRGGBB.
        if (const int64_t v = ParseHex(block.substr(p + 3), 8); v >= 0) {
            const auto bgr = static_cast<uint32_t>(v) & 0xFFFFFFU;
            const uint32_t blue = (bgr >> 16) & 0xFF;
            const uint32_t green = (bgr >> 8) & 0xFF;
            const uint32_t red = bgr & 0xFF;
            return static_cast<int32_t>((red << 16) | (green << 8) | blue);
        }
    }
    return -1;
}

/// Resolve a few HTML/teletext color names common in broadcaster SRTs to 0xRRGGBB; -1 if unknown.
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
    const auto ieq = [](std::string_view a, std::string_view b) -> bool {
        return std::ranges::equal(a, b, [](char l, char r) -> bool {
            return std::tolower(static_cast<unsigned char>(l)) == std::tolower(static_cast<unsigned char>(r));
        });
    };
    for (const auto &c : kColors) {
        if (ieq(name, c.name)) {
            return static_cast<int32_t>(c.rgb);
        }
    }
    return -1;
}

/// Color from an HTML-ish tag (content between <>), such as `font color="yellow"` / `font color="#rrggbb"`.
/// Returns 0xRRGGBB or -1 when the tag carries no recognizable color.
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
        const int64_t v = ParseHex(value.substr(1));
        return v >= 0 ? static_cast<int32_t>(v) : -1; // #rrggbb is already 0xRRGGBB
    }
    return ParseNamedColor(value);
}

/// Append markup-bearing @p text to @p out as trimmed, non-empty lines. Strips ASS override blocks
/// {\...} and HTML-ish tags <...> (taking any color they set), converts "\N"/"\n" line breaks and
/// "\h" hard space, and splits on real newlines. A line's color is the last override before its break.
auto AppendLinesFromMarkup(std::string_view text, std::vector<cSubtitleConverter::Line> &out) -> void {
    std::string cur;
    int32_t curColor = -1;
    const auto flush = [&out, &cur, &curColor]() -> void {
        const size_t b = cur.find_first_not_of(" \t\r\n");
        if (b != std::string::npos) {
            const size_t e = cur.find_last_not_of(" \t\r\n");
            cSubtitleConverter::Line line;
            line.text = cur.substr(b, e - b + 1);
            if (curColor >= 0) {
                line.rgb = static_cast<uint32_t>(curColor);
                line.hasColor = true;
            }
            out.push_back(std::move(line));
        }
        cur.clear();
    };

    for (size_t i = 0; i < text.size();) {
        const char c = text.at(i);
        if (c == '{') { // ASS override block
            const size_t close = text.find('}', i + 1);
            if (close == std::string_view::npos) {
                cur.push_back(c); // unmatched '{' -> keep as literal text, don't drop the rest
                ++i;
                continue;
            }
            if (const int32_t col = ParseAssColor(text.substr(i + 1, close - (i + 1))); col >= 0) {
                curColor = col;
            }
            i = close + 1;
        } else if (c == '<' && LooksLikeHtmlTagStart(text, i)) {
            // HTML-ish tag (subrip <i>/<b>/<font color>); only tag-shaped openers count, so "a < b and
            // c > d" stays text.
            const size_t close = text.find('>', i + 1);
            if (close == std::string_view::npos) {
                cur.push_back(c); // unmatched '<' -> keep as literal text
                ++i;
                continue;
            }
            const std::string_view tag = text.substr(i + 1, close - (i + 1));
            if (!tag.starts_with('/')) { // a closing tag (even a malformed "</font color=...>") never sets color
                if (const int32_t col = ParseHtmlColor(tag); col >= 0) {
                    curColor = col;
                }
            }
            i = close + 1;
        } else if (c == '\\' && i + 1 < text.size()) {
            const char n = text.at(i + 1);
            if (n == 'N' || n == 'n') {
                flush();
            } else if (n == 'h') {
                cur.push_back(' ');
            } else {
                cur.push_back(n); // unknown escape: drop the backslash, keep the char
            }
            i += 2;
        } else if (c == '\n') {
            flush();
            ++i;
        } else if (c == '\r') {
            ++i;
        } else {
            cur.push_back(c);
            ++i;
        }
    }
    flush();
}

/// Append the text of an FFmpeg ASS event line. The decoded ass field is
/// "ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text": 8 commas precede the text.
auto AppendAssLines(const char *ass, std::vector<cSubtitleConverter::Line> &out) -> void {
    const std::string_view s{ass};
    size_t pos = 0;
    int commas = 0;
    for (; pos < s.size() && commas < 8; ++pos) {
        if (s.at(pos) == ',') {
            ++commas;
        }
    }
    AppendLinesFromMarkup(commas == 8 ? s.substr(pos) : s, out);
}

// --- Bitmap (DVB) decode ---

/// Build a VDR indexed bitmap from one decoded DVB region. FFmpeg's palette (data[1]) is already
/// VDR's 0xAARRGGBB tColor layout; pixels (data[0]) are one index per byte, rows padded to linesize[0].
/// Alpha is rescaled by subtitle transparency, mirroring cDvbSubtitleConverter (index 0 = background).
[[nodiscard]] auto BuildRegionBitmap(const AVSubtitleRect *rect) -> std::shared_ptr<const cBitmap> {
    // nb_colors <= 0 would cast to a huge span size; linesize < width would run the row subspan off the
    // pixel buffer (and its rejection keeps stride > 0 for the overflow check below). The dimension
    // ceiling keeps cBitmap::SetSize's int w*h from overflowing into an undersized allocation.
    if (rect == nullptr || rect->w <= 0 || rect->h <= 0 || rect->w > SUBTITLE_DVB_DIMENSION_MAX ||
        rect->h > SUBTITLE_DVB_DIMENSION_MAX || rect->linesize[0] < rect->w || rect->nb_colors <= 0 ||
        rect->data[0] == nullptr || rect->data[1] == nullptr) {
        return nullptr;
    }
    // Validate the pixel-span math before paying for the (up to 16 MB) bitmap.
    const auto stride = static_cast<size_t>(rect->linesize[0]);
    const auto height = static_cast<size_t>(rect->h);
    if (height > std::numeric_limits<size_t>::max() / stride) {
        return nullptr; // malformed stride*height would overflow the span size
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
                paletteIndex = 0; // out-of-palette pixel: map to background, not an uninitialized cPalette entry
            }
            bitmap->SetIndex(x, y, paletteIndex);
            ++x;
        }
    }
    return bitmap;
}

} // namespace

auto cSubtitleConverter::Convert(const AVPacket *packet) -> void {
    if (!codecCtx_ || packet == nullptr || packet->data == nullptr || packet->size <= 0) {
        return;
    }
    // DTS fallback: subtitles have no frame reorder, so DTS == PTS.
    const int64_t packetPts90k = packet->pts != AV_NOPTS_VALUE ? packet->pts : packet->dts;
    if (packetPts90k == AV_NOPTS_VALUE) {
        return; // an untimestamped cue cannot be placed: drop it rather than guess
    }

    AVSubtitle sub{};
    int gotSub = 0;
    // avcodec_decode_subtitle2 takes a const AVPacket *: the caller's packet stays untouched.
    const int ret = avcodec_decode_subtitle2(codecCtx_.get(), &sub, &gotSub, packet);
    if (ret < 0) {
        dsyslog("vaapivideo/subtitle: decode failed: %s", AvErr(ret).data());
        return;
    }
    if (gotSub == 0) {
        avsubtitle_free(&sub);
        return;
    }

    // start_display_time is an offset from the packet pts, almost always 0. A corrupt huge one (an
    // all-ones sentinel too) would break the ascending-start order and park Action()'s scan behind it.
    if (sub.start_display_time > SUBTITLE_CUE_START_DELAY_MAX_MS) [[unlikely]] {
        avsubtitle_free(&sub);
        return;
    }
    // All window arithmetic is checked, not saturated: a saturated INT64_MAX would pose as a real
    // (unprunable) timestamp. The display-time products cannot overflow (uint32 ms * 90 < 2^39).
    const auto startOpt = CheckedAdd90k(packetPts90k, static_cast<int64_t>(sub.start_display_time) * PTS_TICKS_PER_MS);
    const auto defaultEndOpt = CheckedAdd90k(packetPts90k, SUBTITLE_CUE_DURATION_DEFAULT_90K);
    if (!startOpt || !defaultEndOpt) [[unlikely]] {
        avsubtitle_free(&sub);
        return;
    }
    const int64_t start90k = *startOpt;
    // DVB trusts the decoder's page timeout (sub.end_display_time, like VDR core) over a possibly wrong
    // container duration; text trusts the packet duration first (muxers set it to the cue length). Each
    // falls back to the other, then to the default; an absent or overflowing source stays nullopt.
    const bool preferDecoderTiming = codecCtx_->codec_id == AV_CODEC_ID_DVB_SUBTITLE;
    std::optional<int64_t> durationEnd;
    if (packet->duration > 0) {
        durationEnd = CheckedAdd90k(packetPts90k, packet->duration);
    }
    std::optional<int64_t> decoderEnd;
    if (sub.end_display_time != 0 && sub.end_display_time != UINT32_MAX) {
        decoderEnd = CheckedAdd90k(packetPts90k, static_cast<int64_t>(sub.end_display_time) * PTS_TICKS_PER_MS);
    }
    int64_t end90k = *defaultEndOpt; // neither source carries usable timing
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
    // end <= start would never match Action()'s [start,end) test, so the cue would never appear. The
    // cap stops a valid but far-future end from parking an unprunable cue at the queue front.
    const auto fallbackEndOpt = CheckedAdd90k(start90k, SUBTITLE_CUE_DURATION_DEFAULT_90K);
    const auto maxEndOpt = CheckedAdd90k(start90k, SUBTITLE_CUE_DURATION_MAX_90K);
    if (!fallbackEndOpt || !maxEndOpt) [[unlikely]] {
        avsubtitle_free(&sub);
        return;
    }
    if (end90k <= start90k) {
        end90k = *fallbackEndOpt;
    }
    end90k = std::min(end90k, *maxEndOpt);

    Cue cue;
    cue.start90k = start90k;
    cue.end90k = end90k;
    for (unsigned i = 0; i < sub.num_rects; ++i) {
        const AVSubtitleRect *rect = sub.rects[i];
        if (rect == nullptr) {
            continue;
        }
        if (rect->type == SUBTITLE_ASS && rect->ass != nullptr) {
            AppendAssLines(rect->ass, cue.lines);
        } else if (rect->type == SUBTITLE_TEXT && rect->text != nullptr) {
            AppendLinesFromMarkup(rect->text, cue.lines);
        } else if (rect->type == SUBTITLE_BITMAP) {
            if (auto bitmap = BuildRegionBitmap(rect)) {
                cue.regions.push_back({.x = rect->x, .y = rect->y, .bitmap = std::move(bitmap)});
            }
        }
    }
    // Canvas = the DVB display definition segment, which the decoder reports on the codec context; SD
    // PAL when the stream has no DDS.
    if (!cue.regions.empty()) {
        cue.canvasW = codecCtx_->width > 0 ? codecCtx_->width : SUBTITLE_DVB_CANVAS_WIDTH;
        cue.canvasH = codecCtx_->height > 0 ? codecCtx_->height : SUBTITLE_DVB_CANVAS_HEIGHT;
    }
    avsubtitle_free(&sub);

    // Demux delivers packets in ascending start order, so push_back keeps cues_ sorted, which Action()'s
    // front pruning and scan rely on.
    const cMutexLock lock(&cueMutex_);
    const bool priorIsBitmap = !cues_.empty() && !cues_.back().regions.empty();
    if (cue.lines.empty() && cue.regions.empty()) {
        // Empty decode = DVB clear (end-of-display-set): end the on-screen page now, don't queue a blank.
        if (priorIsBitmap && cues_.back().end90k > start90k) {
            cues_.back().end90k = start90k;
        }
        return;
    }
    // A new DVB page supersedes the prior one before its timeout. Cap BEFORE the capacity check: even
    // when the new page is dropped, the old one must stop on time.
    if (!cue.regions.empty() && priorIsBitmap && cues_.back().end90k > start90k) {
        cues_.back().end90k = start90k;
    }
    if (cues_.size() >= SUBTITLE_QUEUE_CAPACITY) {
        return; // a front-loaded / malformed stream could queue cues faster than the clock prunes them
    }
    cue.serial = nextCueSerial_++;
    if (nextCueSerial_ == 0) {
        nextCueSerial_ = 1; // skip the reserved 0 on (64-bit, so theoretical) wrap
    }
    cues_.push_back(std::move(cue));
}

// ============================================================================
// === cThread OVERRIDES ===
// ============================================================================

auto cSubtitleConverter::Action() -> void {
    while (!stopping_.load(std::memory_order_acquire)) {
        if (hideRequested_.exchange(false, std::memory_order_acq_rel)) {
            HideCue();
        }

        // Pace against the audio master clock, the real presentation position. GetSTC() is the last video PTS
        // the present thread released, ahead of the screen by the display queue (cues would show early): only
        // the fallback without an audio clock (video-only, before the anchor).
        int64_t clock90k = AV_NOPTS_VALUE;
        if (device_ != nullptr) {
            clock90k = device_->GetAudioClock();
            if (clock90k == AV_NOPTS_VALUE) {
                clock90k = device_->GetSTC();
            }
        }
        if (clock90k >= 0) {
            Cue activeCue;
            uint64_t activeSerial = 0;
            bool haveActive = false;
            {
                const cMutexLock lock(&cueMutex_);
                // Drop ended cues; the queue is in ascending start order.
                while (!cues_.empty() && cues_.front().end90k <= clock90k) {
                    cues_.pop_front();
                }
                for (const Cue &cue : cues_) {
                    if (cue.start90k > clock90k) {
                        break; // future cue: nothing later can match
                    }
                    if (clock90k < cue.end90k) {
                        // Latest cue whose window holds the clock. Copy it only if not yet shown, so
                        // the steady-state tick copies nothing.
                        activeSerial = cue.serial;
                        if (cue.serial != shownCueSerial_) {
                            activeCue = cue;
                        }
                        haveActive = true;
                    }
                }
            }

            if (haveActive) {
                // Latch the serial only on a successful draw, so a transient OSD failure retries next
                // tick. A track is purely text or purely DVB bitmap.
                if (activeSerial != shownCueSerial_) {
                    const bool shown = activeCue.regions.empty() ? ShowTextCue(activeCue) : ShowBitmapCue(activeCue);
                    if (shown) {
                        shownCueSerial_ = activeSerial;
                    }
                }
            } else if (shownCueSerial_ != 0) {
                HideCue();
            }
        }

        cCondWait::SleepMs(SUBTITLE_TICK_MS);
    }
    hasExited_.store(true, std::memory_order_release); // tells Shutdown() the OSD owner really left
}

// ============================================================================
// === CUE RENDERING (Action thread) ===
// ============================================================================

auto cSubtitleConverter::HideCue() -> void {
    if (osd_ != nullptr) {
        // Unlink from cOsd's global list before destruction: a concurrent ~cOsd in another thread (skin
        // OSD teardown in the VDR main loop) could otherwise virtual-call SetActive() on this
        // half-destroyed OSD. cOsd::Delete()/Deregister() come from core patches, so the checks stay
        // dependent (lambda template parameter): a non-dependent requires on a missing member is a hard
        // error, not false, and would break the build against an unpatched VDR.
        const auto deleteOsdCompat = []<typename TOsd>(TOsd *&osd) -> void {
            if constexpr (requires { TOsd::Delete(osd); }) {
                TOsd::Delete(osd); // deregisters, deletes, and nulls in one step
            } else {
                if constexpr (requires { osd->Deregister(); }) {
                    osd->Deregister();
                }
                delete osd; // cVaapiOsd dtor hides the plane and frees its buffer safely
                osd = nullptr;
            }
        };
        deleteOsdCompat(osd_);
    }
    osdLeft_ = 0;
    osdTop_ = 0;
    osdAreaWidth_ = 0;
    osdAreaHeight_ = 0;
    shownCueSerial_ = 0;
}

// Mirrors cDvbSubtitleConverter::SetOsdData + cDvbSubtitleBitmaps::Draw, except that regions are blitted
// one by one, not composited: each keeps its own CLUT, where one 8-bit composite could overflow 256 colors
// across differing palettes. Same-geometry reuse covers a page replaced with no clear gap.
auto cSubtitleConverter::ShowBitmapCue(const Cue &cue) -> bool {
    if (device_ == nullptr || cue.regions.empty()) {
        return false;
    }
    int osdWidth = 0;
    int osdHeight = 0;
    double aspect = 1.0;
    device_->GetOsdSize(osdWidth, osdHeight, aspect);
    if (osdWidth <= 0 || osdHeight <= 0) {
        return false;
    }
    const int canvasW = cue.canvasW > 0 ? cue.canvasW : SUBTITLE_DVB_CANVAS_WIDTH;
    const int canvasH = cue.canvasH > 0 ? cue.canvasH : SUBTITLE_DVB_CANVAS_HEIGHT;

    // Region bounding box (pre-scale) so the OSD covers only the painted area. Each region is clipped to
    // the canvas first, or a malformed off-canvas one would oversize the bbox and OSD; DrawScaledBitmap
    // clips the drawing itself.
    int x1 = canvasW;
    int y1 = canvasH;
    int x2 = 0;
    int y2 = 0;
    for (const BitmapRegion &region : cue.regions) {
        if (!region.bitmap) {
            continue;
        }
        const int regionX1 = std::clamp(region.x, 0, canvasW);
        const int regionY1 = std::clamp(region.y, 0, canvasH);
        const int regionX2 = static_cast<int>(std::clamp<int64_t>(
            static_cast<int64_t>(region.x) + region.bitmap->Width(), 0, static_cast<int64_t>(canvasW)));
        const int regionY2 = static_cast<int>(std::clamp<int64_t>(
            static_cast<int64_t>(region.y) + region.bitmap->Height(), 0, static_cast<int64_t>(canvasH)));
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
    const int bboxW = x2 - x1;
    const int bboxH = y2 - y1;

    // Aspect-preserving fit, like cDvbSubtitleConverter::SetOsdData; honor the offset, stay on screen.
    const double factor = std::min(static_cast<double>(osdWidth) / canvasW, static_cast<double>(osdHeight) / canvasH);
    const double deltaX = (osdWidth - (canvasW * factor)) / 2.0;
    const double deltaY = (osdHeight - (canvasH * factor)) / 2.0;
    const int areaW = std::max(1, static_cast<int>(std::lround(bboxW * factor)));
    const int areaH = std::max(1, static_cast<int>(std::lround(bboxH * factor)));
    const int left =
        std::clamp(static_cast<int>(std::lround(deltaX + (factor * x1))), 0, std::max(0, osdWidth - areaW));
    const int top = std::clamp(static_cast<int>(std::lround(deltaY + (factor * y1))) + Setup.SubtitleOffset, 0,
                               std::max(0, osdHeight - areaH));

    const bool reuse =
        osd_ != nullptr && osdLeft_ == left && osdTop_ == top && osdAreaWidth_ == areaW && osdAreaHeight_ == areaH;
    if (reuse) {
        osd_->DrawRectangle(0, 0, areaW - 1, areaH - 1, clrTransparent); // clear the prior page
    } else {
        HideCue();
        osd_ = cOsdProvider::NewOsd(left, top, OSD_LEVEL_SUBTITLES);
        if (osd_ == nullptr) {
            return false;
        }
        const tArea area = {.x1 = 0, .y1 = 0, .x2 = areaW - 1, .y2 = areaH - 1, .bpp = 32};
        if (osd_->SetAreas(&area, 1) != oeOk) {
            HideCue();
            return false;
        }
        osdLeft_ = left;
        osdTop_ = top;
        osdAreaWidth_ = areaW;
        osdAreaHeight_ = areaH;
    }

    // OSD origin = the bbox top-left.
    for (const BitmapRegion &region : cue.regions) {
        const int rx = static_cast<int>(std::lround(factor * (region.x - x1)));
        const int ry = static_cast<int>(std::lround(factor * (region.y - y1)));
        osd_->DrawScaledBitmap(rx, ry, *region.bitmap, factor, factor, Setup.AntiAlias != 0);
    }
    osd_->Flush();
    return true;
}

auto cSubtitleConverter::ShowTextCue(const Cue &cue) -> bool {
    int osdWidth = 0;
    int osdHeight = 0;
    double aspect = 1.0;
    if (device_ == nullptr) {
        return false;
    }
    device_->GetOsdSize(osdWidth, osdHeight, aspect);
    if (osdWidth <= 0 || osdHeight <= 0) {
        return false;
    }

    // Scale the font with the OSD height; SD modes still get a readable floor.
    const int fontHeight = std::max(28, osdHeight / 20);
    const std::unique_ptr<cFont> font{cFont::CreateFont(Setup.FontOsd, fontHeight)};
    if (!font) {
        esyslog("vaapivideo/subtitle: font creation failed");
        return false;
    }
    const int lineHeight = font->Height();
    if (lineHeight <= 0) {
        return false;
    }

    const int padX = std::max(6, fontHeight / 3);
    const int padY = std::max(2, fontHeight / 8);
    // Bound the band to the visible height: a hostile or very long cue must not grow drawLines or the OSD
    // buffer without limit. The build below keeps the bottom-most rows.
    const int maxBandLines = std::max(1, (osdHeight - (2 * padY)) / lineHeight);

    // VDR's subtitle transparency (0 = opaque .. 10 = invisible), mapped like cDvbSubtitleConverter.
    const uint8_t fgAlpha = SubtitleAlpha(ALPHA_OPAQUE, Setup.SubtitleFgTransparency);

    // Wrap each cue line to the usable width with VDR's cTextWrapper, carrying its color onto every row.
    struct DrawLine {
        std::string text;
        tColor fg;
    };
    std::vector<DrawLine> drawLines;
    const int maxTextWidth = std::max(1, osdWidth - (2 * padX));
    for (const Line &line : cue.lines) {
        if (line.text.empty()) {
            continue;
        }
        const uint32_t rgb = line.hasColor ? line.rgb : 0xFFFFFF;
        const tColor fg = ArgbToColor(fgAlpha, (rgb >> 16) & 0xFF, (rgb >> 8) & 0xFF, rgb & 0xFF);
        cTextWrapper wrapper(line.text.c_str(), font.get(), maxTextWidth);
        for (int k = 0; k < wrapper.Lines(); ++k) {
            // Cap as we go (drop the oldest row), so a pathological cue cannot balloon the vector.
            if (drawLines.size() == static_cast<size_t>(maxBandLines)) {
                drawLines.erase(drawLines.begin());
            }
            drawLines.push_back({.text = wrapper.GetLine(k), .fg = fg});
        }
    }
    if (drawLines.empty()) {
        HideCue();   // only empty lines: nothing to show
        return true; // not a failure: latch it so Action() does not retry every tick
    }

    // The band is sized for at least kReuseBandLines so consecutive 1/2/3-line cues share one OSD
    // geometry (reuse below). Lines are bottom-aligned within it.
    constexpr int kReuseBandLines = 3;
    const auto lineCount = static_cast<int>(drawLines.size());
    const int bandLines = std::min(std::max(lineCount, kReuseBandLines), maxBandLines);
    const int bandHeight = std::min(osdHeight, (lineHeight * bandLines) + (2 * padY));
    // Bottom-anchored, honoring the user's subtitle offset; clamped fully on screen.
    const int top = std::clamp(osdHeight - std::max(8, osdHeight / 14) - bandHeight + Setup.SubtitleOffset, 0,
                               std::max(0, osdHeight - bandHeight));
    const int firstLineY = padY + ((bandLines - lineCount) * lineHeight);

    // Geometry is fixed at NewOsd/SetAreas, so only a same-shape cue (back-to-back dialogue) can reuse the
    // OSD. Gaps still destroy it via HideCue(), freeing the single OSD plane for menus / the replay bar.
    const bool reuse =
        osd_ != nullptr && osdLeft_ == 0 && osdAreaWidth_ == osdWidth && osdAreaHeight_ == bandHeight && osdTop_ == top;
    if (reuse) {
        osd_->DrawRectangle(0, 0, osdWidth - 1, bandHeight - 1, clrTransparent); // clear prior text
    } else {
        HideCue(); // drop the previous, differently shaped OSD, if any
        osd_ = cOsdProvider::NewOsd(0, top, OSD_LEVEL_SUBTITLES);
        if (osd_ == nullptr) {
            return false;
        }
        const tArea area = {.x1 = 0, .y1 = 0, .x2 = osdWidth - 1, .y2 = bandHeight - 1, .bpp = 32};
        if (osd_->SetAreas(&area, 1) != oeOk) {
            HideCue();
            return false;
        }
        osdLeft_ = 0;
        osdTop_ = top;
        osdAreaWidth_ = osdWidth;
        osdAreaHeight_ = bandHeight;
    }

    // Backing box: black at 50% opacity, thinned further by SubtitleBgTransparency (0 -> 50%, 10 -> 0%).
    const auto boxAlpha = SubtitleAlpha(ALPHA_OPAQUE / 2, Setup.SubtitleBgTransparency);
    const tColor bg = ArgbToColor(boxAlpha, 0x00, 0x00, 0x00);
    for (int i = 0; i < lineCount; ++i) {
        const DrawLine &line = drawLines.at(static_cast<size_t>(i));
        // Centered box just wide enough for the text; DrawText paints it and centers the glyphs.
        const int boxWidth = std::min(osdWidth, font->Width(line.text.c_str()) + (2 * padX));
        const int x = (osdWidth - boxWidth) / 2;
        const int y = firstLineY + (i * lineHeight);
        osd_->DrawText(x, y, line.text.c_str(), line.fg, bg, font.get(), boxWidth, lineHeight, taCenter);
    }
    osd_->Flush();
    return true;
}

// ============================================================================
// === DVD SUBPICTURE DECODER ===
// ============================================================================

// ============================================================================
// === cDvbSpuDecoder OVERRIDES ===
// ============================================================================

auto cVaapiSpuDecoder::Draw() -> void {
    // cDvbSpuDecoder::Draw() closes its own OSD before it opens one, so only someone else's blocks it.
    if (!IsVisible() && cOsd::IsOpen()) {
        return;
    }
    cDvbSpuDecoder::Draw();
}

auto cVaapiSpuDecoder::Empty() -> void {
    if (!inBase_) { // the base empties itself on a corrupt subpicture: the queued ones stay valid
        pendingSpus_.clear();
        readPts_.reset();
        lastClock_ = -1;
        clockMovedAt_.Set(); // a new position: wait for its first picture again
    }
    cDvbSpuDecoder::Empty();
}

auto cVaapiSpuDecoder::processSPU(uint32_t pts, uint8_t *buf, bool AllowedShow) -> void {
    SpuBuffer data{buf};
    if (pendingSpus_.size() >= SUBTITLE_QUEUE_CAPACITY) [[unlikely]] {
        return; // only a screen clock that never reaches the queue could fill it
    }
    pendingSpus_.push_back({.pts = pts, .data = std::move(data), .allowedShow = AllowedShow, .clut = clut_});
    readPts_ = pts;
    (void)Advance();
}

auto cVaapiSpuDecoder::setPalette(uint32_t *pal) -> void {
    Clut clut{};
    std::copy_n(pal, clut.size(), clut.begin());
    clut_ = clut;
}

auto cVaapiSpuDecoder::setTime(uint32_t pts) -> int {
    if (inBase_) { // the base processSPU() finishing the previous subpicture at the new one's PTS
        return cDvbSpuDecoder::setTime(std::max(pts, 1U)); // a genuine 0 is not the redraw sentinel
    }
    if (pts != 0) {
        readPts_ = pts;
    }
    return Advance();
}

// ============================================================================
// === SUBPICTURE TIMING ===
// ============================================================================

auto cVaapiSpuDecoder::Advance() -> int {
    const std::optional<uint32_t> time = GetScreenTime();
    if (time) {
        InstallDueSpus(*time);
    }
    inBase_ = true;
    // The base takes 0 as "redraw only": no time yet means just that, a genuine 0 must run its commands.
    const int result = cDvbSpuDecoder::setTime(time ? std::max(*time, 1U) : 0);
    inBase_ = false;
    return result;
}

[[nodiscard]] auto cVaapiSpuDecoder::GetScreenTime() -> std::optional<uint32_t> {
    // The audio clock is the master the picture is synced to; STC (the last released video PTS) stands in
    // without audio, as in cSubtitleConverter.
    int64_t clock = device_.GetAudioClock();
    if (clock < 0) {
        clock = device_.GetSTC(); // -1 = none
    }
    if (clock != lastClock_) {
        lastClock_ = clock;
        clockMovedAt_.Set();
    }
    // A clock frozen (still frame, pause) or absent this long never reaches what was read ahead of it, so
    // the read position goes through, as in the stock decoder.
    const bool frozen = clockMovedAt_.Elapsed() >= SUBTITLE_SPU_CLOCK_STALL_MS;
    if (clock < 0) {
        return frozen ? readPts_ : std::nullopt; // no picture yet: wait for the first one
    }
    const auto onScreen = static_cast<uint32_t>(clock);
    if (!readPts_) {
        return onScreen;
    }
    // The player hands over 33-bit PTS cut to 32 bits; cut the clock the same way and compare modulo 2^32.
    // The screen may also run ahead of the last position read (reading paused): its time still counts.
    const auto lead = static_cast<int32_t>(*readPts_ - onScreen);
    if (lead > SUBTITLE_SPU_LEAD_MAX_90K || lead < -SUBTITLE_SPU_LEAD_MAX_90K) {
        return readPts_; // another timeline (a PTS jump at a cell boundary)
    }
    return frozen && lead > 0 ? *readPts_ : onScreen;
}

auto cVaapiSpuDecoder::InstallDueSpus(uint32_t time) -> void {
    while (!pendingSpus_.empty()) {
        // Further ahead than any read-ahead: another timeline (a PTS jump at a cell boundary). Waiting for it
        // would hold back every later cue, so it goes in at once, as the stock decoder would have done.
        const auto ahead = static_cast<int32_t>(pendingSpus_.front().pts - time);
        if (ahead > 0 && ahead <= SUBTITLE_SPU_LEAD_MAX_90K) {
            return;
        }
        PendingSpu due = std::move(pendingSpus_.front());
        pendingSpus_.pop_front(); // before the base runs: nothing it calls back into may see the entry
        inBase_ = true;
        cDvbSpuDecoder::processSPU(due.pts, due.data.release(), due.allowedShow);
        if (due.clut) { // after the previous subpicture was finished with its own CLUT
            cDvbSpuDecoder::setPalette(due.clut->data());
        }
        inBase_ = false;
    }
}
