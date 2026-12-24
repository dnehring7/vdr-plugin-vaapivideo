// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file mediaplayer.cpp
 * @brief Integrated media player: libavformat demux feeding cVaapiDevice directly.
 *
 * cVaapiMediaSource (libavformat) -> AVPacket -> cVaapiDevice::Submit{Video,Audio}Packet -> the decoder,
 * display and audio threads shared with the PES path (live TV, recordings), which this bypasses.
 *
 * Threading:
 *   - VDR main thread       cVaapiControl: OSD + key dispatch (non-blocking into the player).
 *   - One private cThread   cVaapiPlayer::Action(): demux pump and sole packet submitter.
 *
 * Pause routes through cDevice::Freeze/Play so the audio master clock halts with the demux loop. Trick
 * play mirrors cDvbPlayer's state machine on the decoder's trick-speed machinery: forward tricks keep the
 * linear demux (the decoder's FF filter keeps keyframes only); reverse steps keyframes backward via
 * av_seek_frame, as there is no VDR index file.
 *
 * Invariants:
 *   1. Release sourceMutex before Open/CloseCurrentEntry: they lock it themselves and would otherwise
 *      hold it across blocking container I/O (invariant 5); Action() defers playlist advancement past its
 *      lock scope for that reason. cMutex tolerates a same-thread relock: a hold-time rule, not a
 *      deadlock rule.
 *   2. cVaapiControl owns the player (unique_ptr); cControl holds a borrowed alias, nulled before the
 *      reset (see ~cVaapiControl).
 *   3. cVaapiMediaSource emits a zero-based 90 kHz timeline, so GetIndex/Seek math holds for files with
 *      a non-zero container start_time.
 *   4. Network I/O is interruptible: InterruptOnStop polls cVaapiPlayer::stopping and cVaapiPlayer::ioInterrupt.
 *   5. sourceMutex may be held across blocking demux I/O (ReadPacket/Seek), never across the container
 *      open (OpenCurrentEntry opens unlocked, publishes locked). Main-thread paths (GetIndex,
 *      FramesPerSecond, BuildBookmark, GetInfoText) read cached atomics or snapshots, never sourceMutex: a
 *      stalled network read would freeze VDR's main loop. For the same reason the demux thread opens every
 *      entry, the first included.
 */

#include "mediaplayer.h"
#include "audio.h"
#include "common.h"
#include "config.h"
#include "device.h"
#include "image.h"
#include "stream.h"
#include "subtitle.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <linux/openat2.h>
#include <sys/syscall.h>
#include <unistd.h>

// DRM/KMS
#include <libdrm/drm_mode.h>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/codec.h>
#include <libavcodec/codec_id.h>
#include <libavcodec/codec_par.h>
#include <libavcodec/defs.h>
#include <libavcodec/packet.h>
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/common.h>
#include <libavutil/dict.h>
#include <libavutil/dovi_meta.h>
#include <libavutil/error.h>
#include <libavutil/mastering_display_metadata.h>
#include <libavutil/mathematics.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>
#include <libavutil/stereo3d.h>
}
#pragma GCC diagnostic pop

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/config.h>
#include <vdr/device.h>
#include <vdr/font.h>
#include <vdr/i18n.h>
#include <vdr/interface.h>
#include <vdr/keys.h>
#include <vdr/menu.h>
#include <vdr/osdbase.h>
#include <vdr/player.h>
#include <vdr/plugin.h>
#include <vdr/remote.h>
#include <vdr/skins.h>
#include <vdr/status.h>
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

namespace {

// ============================================================================
// === CONSTANTS ===
// ============================================================================

/// A lone audio file shorter than this starts over: a song is heard again, an audiobook or a concert resumes.
constexpr int MEDIAPLAYER_AUDIO_RESUME_DURATION_MIN_MS = 20 * 60 * 1000;
/// VDR's audio track slots; a track beyond them cannot be listed or selected.
constexpr int MEDIAPLAYER_AUDIO_TRACK_CAPACITY = static_cast<int>(ttAudioLast) - static_cast<int>(ttAudioFirst) + 1;
/// Demux thread back-off when the device queues are full or input stalls.
constexpr int MEDIAPLAYER_BACKPRESSURE_SLEEP_MS = 5;
/// Back-off when ReadPacket reports EAGAIN or no work is available.
constexpr int MEDIAPLAYER_DEMUX_IDLE_SLEEP_MS = 5;
/// Periodic re-check while paused; safety net against a missed broadcast.
constexpr int MEDIAPLAYER_DEMUX_PAUSE_WAKEUP_MS = 100;
///@{
/// End-of-stream tail drain (cVaapiPlayer::DrainTailAtEof): at EOF the decode queue (~4 s) and decoded
/// reserve (~1.3 s) still hold unseen frames, so tearing down at once cuts playback seconds short (worst on
/// video-only clips, where no audio clock throttles the demuxer).
///   - STALL_MS: bail when depth stops shrinking; must exceed one frame interval.
///   - TIMEOUT_MS: backstop so a wedged pipeline can't hang shutdown; covers the ~5 s tail.
constexpr int MEDIAPLAYER_EOF_DRAIN_STALL_MS = 1500;
constexpr int MEDIAPLAYER_EOF_DRAIN_TIMEOUT_MS = 20000;
///@}
/// Real-time pacing brake: max lead (90 kHz ticks) of the latest submitted audio PTS over the audio master
/// clock before the demux throttles; libavformat reads files far faster than real time, so without it the
/// decoder queue and jitterBuf overrun their caps. Keyed off audio only (latestAudioPts90k): the video depth
/// (audio lead + per-file mux offset) is bounded by DECODER_RESERVE_CAPACITY instead, the excess waiting
/// compressed in the packetQueue. 1.5 s, not 1 s, so the budget still reaches the ~1.3 s reserve cap when
/// interlaced content deinterlaces to 50 fps.
constexpr int64_t MEDIAPLAYER_LOOKAHEAD_MAX_90K = 135000;
/// Replay-bar update cadence; about 2 Hz looks live without flicker.
constexpr int MEDIAPLAYER_OSD_REFRESH_INTERVAL_MS = 500;
/// Replay-bar auto-hide delay after a key event.
constexpr int MEDIAPLAYER_OSD_TIMEOUT_S = 4;
/// Prev within this much of an entry's start goes to the previous entry, later it restarts it (as CD players do).
constexpr int MEDIAPLAYER_PREVIOUS_ENTRY_WINDOW_MS = 3000;
///@{
/// Reverse stepping: seek target offset below the last shown keyframe (1 ms, so av_seek_frame with
/// AVSEEK_FLAG_BACKWARD lands on the preceding keyframe), and the extra back-step when a container with
/// coarse seek granularity lands on the already-shown keyframe again (0.5 s).
constexpr int64_t MEDIAPLAYER_REVERSE_EPSILON_90K = 90;
constexpr int64_t MEDIAPLAYER_REVERSE_RETRY_STEP_90K = 45000;
///@}
///@{
/// Default seek deltas applied by the key bindings.
constexpr int MEDIAPLAYER_SEEK_LONG_MS = 60000;
constexpr int MEDIAPLAYER_SEEK_SHORT_MS = 10000;
///@}
/// Time each picture stays up in a slideshow.
constexpr int MEDIAPLAYER_SLIDESHOW_INTERVAL_MS = 5000;

} // namespace

// ============================================================================
// === PLAYLIST HELPERS ===
// ============================================================================

namespace {

// File-browser extension whitelists (lowercase, dot-prefixed). Adding one claims the whole decode path supports it.

/// Audio files.
constexpr std::array<std::string_view, 19> MEDIAPLAYER_AUDIO_EXTENSIONS{
    {".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".m4b", ".aac", ".ac3", ".eac3", ".dts", ".wav", ".aif", ".aiff",
     ".wma", ".mka", ".ape", ".wv", ".mpc"}};

/// Cover art files looked for next to an audio file without an embedded one, by preference.
constexpr std::array<std::string_view, 3> MEDIAPLAYER_COVER_STEMS{{"cover", "folder", "front"}};

/// Video files.
constexpr std::array<std::string_view, 11> MEDIAPLAYER_MEDIA_EXTENSIONS{
    {".mp4", ".mkv", ".avi", ".mov", ".ts", ".m4v", ".webm", ".mpg", ".mpeg", ".mxf", ".h265"}};

/// Pictures: decoded in software and shown as stills. AVIF and JPEG XL only where their decoder is built in.
constexpr std::array<std::string_view, 13> MEDIAPLAYER_PICTURE_EXTENSIONS{
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff", ".avif", ".jxl", ".jfif", ".heic", ".heif"}};

/// Listed as playlists; StartPlayback() expands them itself.
constexpr std::array<std::string_view, 2> MEDIAPLAYER_PLAYLIST_EXTENSIONS{{".m3u", ".m3u8"}};

/// Cap on the in-memory playlist read: the browser filters only by extension, so a mislabeled huge file
/// must not balloon VDR's memory.
constexpr size_t MEDIAPLAYER_PLAYLIST_MAX_BYTES = size_t{8} * 1024 * 1024;

/// URI schemes handed straight to libavformat, never resolved as paths: HLS .m3u8 over http(s) skips the
/// local m3u parser, and an M3U line with a `file:` URL is not mangled into `<playlist-dir>/file:...`.
constexpr std::array<std::string_view, 4> MEDIAPLAYER_URL_SCHEMES{{"file://", "http://", "https://", "ftp://"}};

/// std::tolower() for a char: the unsigned char cast keeps bytes >= 0x80 out of undefined behavior.
[[nodiscard]] auto AsciiToLower(char c) noexcept -> char {
    return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
}

/// Last path component; the whole string when it has no '/'.
[[nodiscard]] auto Basename(std::string_view path) -> std::string {
    if (const auto pos = path.find_last_of('/'); pos != std::string_view::npos) {
        return std::string{path.substr(pos + 1)};
    }
    return std::string{path};
}

/// POSIX dirname(): "/media/x" -> "/media", "/media" -> "/", "x" -> ".". The browser walks up to "/" with it.
[[nodiscard]] auto Dirname(std::string_view path) -> std::string {
    // Trailing slashes first ("/media/" -> "/media"); a lone "/" stays intact.
    while (path.size() > 1 && path.back() == '/') {
        path.remove_suffix(1);
    }
    if (const auto pos = path.find_last_of('/'); pos != std::string_view::npos) {
        // "/media" must yield "/": substr(0, 0) would give "" and break walking up to the root.
        return pos == 0 ? std::string{"/"} : std::string{path.substr(0, pos)};
    }
    return ".";
}

/// Case-insensitive ASCII comparison, for the literal extensions and URL schemes; does not case-fold UTF-8.
[[nodiscard]] auto IsEqualIgnoringCase(std::string_view a, std::string_view b) noexcept -> bool {
    return std::ranges::equal(a, b, [](char l, char r) noexcept -> bool { return AsciiToLower(l) == AsciiToLower(r); });
}

/// True for a URI handed to libavformat as is (see MEDIAPLAYER_URL_SCHEMES).
[[nodiscard]] auto HasUrlScheme(std::string_view path) noexcept -> bool {
    return std::ranges::any_of(MEDIAPLAYER_URL_SCHEMES, [path](std::string_view scheme) noexcept -> bool {
        return path.size() >= scheme.size() && IsEqualIgnoringCase(path.substr(0, scheme.size()), scheme);
    });
}

/// Case-insensitive suffix test: ".MKV" counts as ".mkv".
[[nodiscard]] auto HasExtension(std::string_view path, std::string_view extension) noexcept -> bool {
    if (path.size() < extension.size()) {
        return false;
    }
    return IsEqualIgnoringCase(path.substr(path.size() - extension.size()), extension);
}

/// True for a picture extension this build decodes (case-insensitive). A URL is judged by its path: a query or
/// fragment (signed links) would hide the extension.
[[nodiscard]] auto IsPictureUri(std::string_view path) -> bool {
    if (HasUrlScheme(path)) {
        path = path.substr(0, path.find_first_of("?#"));
    }
    if (HasExtension(path, ".avif")) {
        static const bool avifDecodable = CanDecodeStill(AV_CODEC_ID_AV1);
        return avifDecodable;
    }
    if (HasExtension(path, ".jxl")) {
        static const bool jxlDecodable = CanDecodeStill(AV_CODEC_ID_JPEGXL);
        return jxlDecodable;
    }
    return std::ranges::any_of(MEDIAPLAYER_PICTURE_EXTENSIONS,
                               [path](std::string_view ext) noexcept -> bool { return HasExtension(path, ext); });
}

/// Cover art file in the folder of the local file @p uri ("cover", "folder" or "front" with a picture
/// extension, any case), by MEDIAPLAYER_COVER_STEMS preference; empty without one.
[[nodiscard]] auto FindFolderCover(std::string_view uri) -> std::string {
    if (HasUrlScheme(uri)) {
        return {};
    }
    std::string best;
    size_t bestRank = MEDIAPLAYER_COVER_STEMS.size();
    std::error_code ec;
    for (std::filesystem::directory_iterator it{Dirname(uri), ec}, end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        const auto dot = name.find_last_of('.');
        if (dot == std::string::npos || !IsPictureUri(name)) {
            continue;
        }
        const std::string_view stem = std::string_view{name}.substr(0, dot);
        for (size_t rank = 0; rank <= bestRank && rank < MEDIAPLAYER_COVER_STEMS.size(); ++rank) {
            if (!IsEqualIgnoringCase(stem, MEDIAPLAYER_COVER_STEMS.at(rank))) {
                continue;
            }
            // A file only; of two with one stem (cover.jpg, cover.png) the first by name, not by directory order.
            std::error_code typeEc;
            if (std::string path = it->path().string();
                it->is_regular_file(typeEc) && (rank < bestRank || path < best)) {
                best = std::move(path);
                bestRank = rank;
            }
            break;
        }
    }
    return best;
}

/// True for an audio extension (case-insensitive), also on a URL.
[[nodiscard]] auto IsAudioUri(std::string_view path) noexcept -> bool {
    return std::ranges::any_of(MEDIAPLAYER_AUDIO_EXTENSIONS,
                               [path](std::string_view ext) noexcept -> bool { return HasExtension(path, ext); });
}

/// True for a local FIFO: its blocking open() would wait for a writer, out of reach of the interrupt callback, and
/// hang Stop with it.
[[nodiscard]] auto IsNamedPipe(std::string_view path) -> bool {
    std::error_code ec;
    return !HasUrlScheme(path) && std::filesystem::is_fifo(std::filesystem::path{path}, ec);
}

/// @p uri (a local song or picture) and its folder's files of that kind in browser order, so an album plays on and
/// pictures run as a slideshow; @p uri keeps its spelling, as StartPlayback() looks it up. Else empty.
[[nodiscard]] auto ListFolderOfKind(const std::string &uri) -> std::vector<PlaylistEntry> {
    const bool audio = IsAudioUri(uri);
    // As the browser classifies: a video extension or URL wins (".dts" also ends in ".ts").
    const auto isKind = [audio](std::string_view name) -> bool {
        return !IsMediaUri(name) && (audio ? IsAudioUri(name) : IsPictureUri(name));
    };
    if (!isKind(uri)) {
        return {};
    }
    const std::string dir = Dirname(uri);
    const std::string prefix = dir == "/" ? dir : dir + '/';
    const std::string selected = Basename(uri);
    std::vector<PlaylistEntry> folder;
    std::error_code ec;
    for (std::filesystem::directory_iterator it{dir, ec}, end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        std::error_code typeEc;
        if (!name.starts_with('.') && isKind(name) && it->is_regular_file(typeEc)) {
            folder.push_back({.title = name, .uri = name == selected ? uri : prefix + name});
        }
    }
    std::ranges::sort(folder, {}, &PlaylistEntry::title);
    if (ec || std::ranges::find(folder, uri, &PlaylistEntry::uri) == folder.end()) {
        return {};
    }
    return folder;
}

/// One canonical spelling for the bookmark identity (matches the browser's canonicalized currentDir).
/// URLs and unresolvable paths pass through, so an SVDRP "PLAY ../a.mkv" still plays.
[[nodiscard]] auto NormalizeBookmarkUri(std::string uri) -> std::string {
    if (uri.empty() || HasUrlScheme(uri)) {
        return uri;
    }
    std::error_code ec;
    const auto canonical = std::filesystem::canonical(uri, ec);
    return ec ? uri : canonical.string();
}

/// @p s without surrounding whitespace; m3u lines may carry CRLF.
[[nodiscard]] auto Trim(std::string_view s) -> std::string_view {
    constexpr std::string_view kWhitespace = " \t\r\n";
    const auto start = s.find_first_not_of(kWhitespace);
    if (start == std::string_view::npos) {
        return {};
    }
    const auto end = s.find_last_not_of(kWhitespace);
    return s.substr(start, end - start + 1);
}

} // namespace

auto IsMediaUri(std::string_view path) noexcept -> bool {
    if (HasUrlScheme(path)) {
        return true;
    }
    return std::ranges::any_of(MEDIAPLAYER_MEDIA_EXTENSIONS,
                               [path](std::string_view ext) noexcept -> bool { return HasExtension(path, ext); });
}

auto IsPlaylistUri(std::string_view path) noexcept -> bool {
    // HLS manifests (.m3u8 served over http(s)) belong in libavformat, not our local m3u parser.
    if (HasUrlScheme(path)) {
        return false;
    }
    return std::ranges::any_of(MEDIAPLAYER_PLAYLIST_EXTENSIONS,
                               [path](std::string_view ext) noexcept -> bool { return HasExtension(path, ext); });
}

auto ParseM3u(std::string_view playlistPath) -> std::vector<PlaylistEntry> {
    std::vector<PlaylistEntry> result;

    // Canonical: relative URIs resolve against the playlist's real directory, not a symlink's.
    std::error_code ec;
    const auto canonical = std::filesystem::canonical(std::string{playlistPath}, ec);
    if (ec) {
        esyslog("vaapivideo/mediaplayer: failed to resolve playlist '%.*s': %s", static_cast<int>(playlistPath.size()),
                playlistPath.data(), ec.message().c_str());
        return result;
    }

    const std::string parentDir = canonical.parent_path().string();

    if (IsNamedPipe(canonical.native())) {
        esyslog("vaapivideo/mediaplayer: cannot read playlist '%s' -- a named pipe", canonical.c_str());
        return result;
    }
    FILE *fp = std::fopen(canonical.c_str(), "r");
    if (fp == nullptr) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: failed to open playlist '%s': %s", canonical.c_str(), std::strerror(errno));
        return result;
    }

    // Whole file, split on '\n' below: a fixed fgets() buffer would split an over-long URI (a URL with a
    // long query string) into two bogus entries.
    std::string content;
    std::array<char, 4096> chunk{};
    bool readOk = true;
    // A short read ends the loop (EOF or error). The feof/ferror gate keeps fread from running again once
    // either is flagged: a failed read leaves the position indeterminate, and some implementations flag
    // EOF on the full final read of a file whose size is a multiple of the chunk.
    while (std::feof(fp) == 0 && std::ferror(fp) == 0) {
        const size_t n = std::fread(chunk.data(), 1, chunk.size(), fp);
        if (content.size() + n > MEDIAPLAYER_PLAYLIST_MAX_BYTES) {
            esyslog("vaapivideo/mediaplayer: playlist '%s' larger than %zu bytes -- rejected", canonical.c_str(),
                    MEDIAPLAYER_PLAYLIST_MAX_BYTES);
            readOk = false;
            break;
        }
        content.append(chunk.data(), n);
        if (n < chunk.size()) {
            break;
        }
    }
    // A truncated read would parse as a successful short playlist.
    if (std::ferror(fp) != 0) {
        esyslog("vaapivideo/mediaplayer: failed to read playlist '%s': %s", canonical.c_str(), std::strerror(errno));
        readOk = false;
    }
    if (std::fclose(fp) != 0) {
        esyslog("vaapivideo/mediaplayer: fclose('%s') failed: %s", canonical.c_str(), std::strerror(errno));
        readOk = false;
    }
    if (!readOk) {
        return result;
    }
    // Binary data misnamed .m3u: a NUL never occurs in a valid playlist and would silently truncate
    // URIs/titles in C-string consumers.
    if (content.find('\0') != std::string::npos) {
        esyslog("vaapivideo/mediaplayer: NUL byte in playlist '%s' -- rejected", canonical.c_str());
        return result;
    }

    // A line not starting with '#' is a URI; an "#EXTINF:duration,title" before it supplies its title.
    // Other '#' lines are ignored.
    std::string pendingTitle;
    std::string_view rest{content};
    // An editor's UTF-8 byte-order mark would otherwise become part of the first line.
    constexpr std::string_view kUtf8Bom = "\xEF\xBB\xBF";
    if (rest.starts_with(kUtf8Bom)) {
        rest.remove_prefix(kUtf8Bom.size());
    }
    while (!rest.empty()) {
        const auto newline = rest.find('\n');
        const auto line = Trim(rest.substr(0, newline));
        rest = (newline == std::string_view::npos) ? std::string_view{} : rest.substr(newline + 1);
        if (line.empty()) {
            continue;
        }
        if (line.front() == '#') {
            constexpr std::string_view kExtInf = "#EXTINF:";
            if (line.size() > kExtInf.size() && line.starts_with(kExtInf)) {
                if (const auto commaPos = line.find(',', kExtInf.size()); commaPos != std::string_view::npos) {
                    pendingTitle = std::string{Trim(line.substr(commaPos + 1))};
                }
            }
            continue;
        }

        // Relative paths resolve against the playlist's directory; absolute paths and URLs stay verbatim.
        std::string uri{line};
        if (!HasUrlScheme(uri) && !uri.empty() && uri.front() != '/') {
            std::string resolved = parentDir;
            resolved += '/';
            resolved += uri;
            uri = std::move(resolved);
        }

        PlaylistEntry entry;
        entry.uri = std::move(uri);
        entry.title = pendingTitle.empty() ? Basename(entry.uri) : pendingTitle;
        pendingTitle.clear();
        result.push_back(std::move(entry));
    }

    isyslog("vaapivideo/mediaplayer: loaded playlist '%s' -- entries=%zu", canonical.c_str(), result.size());
    return result;
}

// ============================================================================
// === BOOKMARK PERSISTENCE ===
// ============================================================================

namespace {
/// Set while vaapiConfig.bookmarks differs from setup.conf on disk.
[[nodiscard]] auto BookmarkDirty() -> bool & {
    static bool dirty = false;
    return dirty;
}

/// Guards vaapiConfig.bookmarks + BookmarkDirty(): SVDRP PLAY tears a control down on the SVDRP thread,
/// racing the main thread. Function-local static, so its construction is not a throwing static init.
[[nodiscard]] auto BookmarkMutex() -> cMutex & {
    static cMutex mutex;
    return mutex;
}

/// The filled slots in order, first entry per URI. BookmarkMutex() held.
[[nodiscard]] auto ReadBookmarksLocked() -> std::vector<MediaBookmark> {
    std::vector<MediaBookmark> list;
    for (const MediaBookmark &bm : vaapiConfig.bookmarks) {
        if (!bm.uri.empty() && std::ranges::find(list, bm.uri, &MediaBookmark::uri) == list.end()) {
            list.push_back(bm);
        }
    }
    return list;
}

/// Store @p list, cut to the capacity, and mark it for saving. BookmarkMutex() held.
auto WriteBookmarksLocked(std::vector<MediaBookmark> list) -> void {
    list.resize(vaapiConfig.bookmarks.size()); // cuts, or pads with empty slots
    std::ranges::move(list, vaapiConfig.bookmarks.begin());
    BookmarkDirty() = true;
}

/// Drop every bookmark @p drop selects; saved at once on the main thread, else by Housekeeping().
auto DropBookmarks(const std::function<bool(const MediaBookmark &)> &drop) -> void {
    {
        const cMutexLock lock(&BookmarkMutex());
        std::vector<MediaBookmark> list = ReadBookmarksLocked();
        if (std::erase_if(list, drop) == 0) {
            return;
        }
        WriteBookmarksLocked(std::move(list));
    }
    if (cThread::IsMainThread() != 0) { // VDR returns the comparison as a tThreadId
        FlushPendingBookmarkSave();
    }
}

/// Drop the bookmarks of @p path and everything under it (a file or folder deleted in the browser). Main thread only.
auto ForgetBookmarks(const std::string &path) -> void {
    DropBookmarks([&path](const MediaBookmark &bm) -> bool {
        return bm.uri.starts_with(path) && (bm.uri.size() == path.size() || bm.uri.at(path.size()) == '/');
    });
}

/// Where the browser puts its cursor: the entry or playlist played last. Memory only, so a cursor never takes a
/// resume slot; after a restart the latest bookmark stands in. BookmarkMutex() held.
[[nodiscard]] auto LastPlayedUri() -> std::string & {
    static std::string uri;
    return uri;
}

/// Stage @p bm as the latest bookmark, then flush inline on the main thread (survives the emergency exit that skips
/// VDR's own Setup.Save()) or leave it to Housekeeping() after an SVDRP teardown. Position 0 is no resume point: it
/// drops the URI's old one (played to its end, a song that starts over). An empty URI (no entry open) changes
/// nothing but still flushes what the demux thread staged, such as the drop of an entry played through. No-op when
/// nothing changes and nothing is pending.
auto PersistBookmark(const MediaBookmark &bm) -> void {
    bool onMainThread = false;
    {
        const cMutexLock lock(&BookmarkMutex());
        if (!bm.uri.empty()) {
            const std::vector<MediaBookmark> list = ReadBookmarksLocked();
            std::vector<MediaBookmark> next = list;
            std::erase_if(next, [&bm](const MediaBookmark &e) -> bool { return e.uri == bm.uri; });
            if (bm.positionMs > 0) {
                next.insert(next.begin(), bm);
            }
            if (next != list) {
                WriteBookmarksLocked(std::move(next));
            }
        }
        if (!BookmarkDirty()) {
            return;
        }
        onMainThread = cThread::IsMainThread() != 0; // VDR returns the comparison as a tThreadId
    }
    if (onMainThread) {
        FlushPendingBookmarkSave();
    }
}

/// Drop the bookmarks of deleted or renamed local files. A missing or empty folder may be offline media (an
/// unmounted disk leaves its empty mount point), so those bookmarks stay and age out instead. Main thread only.
auto PruneBookmarks() -> void {
    // Checks run unlocked; dropping by URI keeps a bookmark an SVDRP teardown stages meanwhile.
    std::vector<std::string> gone;
    for (const MediaBookmark &bm : ReadBookmarks()) {
        std::error_code ec;
        const std::string folder = Dirname(bm.uri);
        if (!HasUrlScheme(bm.uri) && !std::filesystem::is_regular_file(bm.uri, ec) &&
            std::filesystem::is_directory(folder, ec) && !std::filesystem::is_empty(folder, ec) && !ec) {
            gone.push_back(bm.uri);
        }
    }
    if (gone.empty()) {
        return;
    }
    isyslog("vaapivideo/mediaplayer: dropping %zu bookmark(s) of deleted files", gone.size());
    DropBookmarks([&gone](const MediaBookmark &bm) -> bool { return std::ranges::find(gone, bm.uri) != gone.end(); });
}

/// LastPlayedUri(); empty before the first playback.
[[nodiscard]] auto ReadLastPlayedUri() -> std::string {
    const cMutexLock lock(&BookmarkMutex());
    return LastPlayedUri();
}

/// Set the browser's cursor to @p uri (LastPlayedUri()).
auto SetLastPlayedUri(const std::string &uri) -> void {
    const cMutexLock lock(&BookmarkMutex());
    LastPlayedUri() = uri;
}
} // namespace

auto FlushPendingBookmarkSave() -> void {
    // Main thread only: SetupStore() and Setup.Save() mutate VDR's global setup store.
    decltype(vaapiConfig.bookmarks) slots;
    {
        const cMutexLock lock(&BookmarkMutex());
        if (!BookmarkDirty()) {
            return;
        }
        slots = vaapiConfig.bookmarks;
    }
    // SetupStore writes the keys; only Setup.Save() hits disk. On failure the dirty flag stays set to retry.
    auto *plugin = cPluginManager::GetPlugin(PLUGIN_NAME);
    if (plugin == nullptr) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: cannot save bookmarks -- plugin instance missing");
        return;
    }
    for (size_t i = 0; i < slots.size(); ++i) {
        const std::string key = std::format("Bookmark{}", i + 1);
        if (slots.at(i).uri.empty()) {
            plugin->SetupStore(key.c_str()); // deletes the key: an emptied slot must not return on restart
        } else {
            plugin->SetupStore(key.c_str(), FormatBookmarkValue(slots.at(i)).c_str());
        }
    }
    if (!Setup.Save()) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: failed to save bookmarks to setup.conf");
        return;
    }
    {
        const cMutexLock lock(&BookmarkMutex());
        if (vaapiConfig.bookmarks == slots) {
            BookmarkDirty() = false; // keep dirty if newer bookmarks were staged mid-save
        }
    }
    const MediaBookmark &latest = slots.front();
    dsyslog("vaapivideo/mediaplayer: saved bookmarks -- latest='%s' position=%dms",
            latest.uri.empty() ? "(none)" : latest.uri.c_str(), latest.positionMs);
}

auto ReadBookmarks() -> std::vector<MediaBookmark> {
    const cMutexLock lock(&BookmarkMutex());
    return ReadBookmarksLocked();
}

// ============================================================================
// === ENTRY POINTS ===
// ============================================================================

namespace {
/// The primary device as cVaapiDevice, which carries the mediaplayer feed surface; nullptr when another
/// plugin's device is primary, which every caller must handle.
[[nodiscard]] auto FindPrimaryVaapiDevice() noexcept -> cVaapiDevice * {
    auto *primary = cDevice::PrimaryDevice();
    return dynamic_cast<cVaapiDevice *>(primary);
}

/// One-shot "reopen the browser, not live TV" flag. Set on Stop/EOF, consumed by MainMenuAction() --
/// both main-thread, no lock. The browser reads the latest bookmark itself to place its cursor.
[[nodiscard]] auto PendingBrowserReopen() -> bool & {
    static bool pending = false;
    return pending;
}

/// A service Play for MediaPlayerMainThreadHook() to launch. Main thread only, no lock.
[[nodiscard]] auto PendingLaunch() -> std::function<void()> & {
    static std::function<void()> launch;
    return launch;
}
} // namespace

auto RequestBrowserReopen() -> void {
    PendingBrowserReopen() = true;
    // CallPlugin queues a k_Plugin key for MainMenuAction() and fails only while another plugin call is
    // pending; then drop the flag, or an unrelated menu open would show the browser.
    if (!cRemote::CallPlugin(PLUGIN_NAME)) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: cannot reopen the file browser -- CallPlugin busy");
        PendingBrowserReopen() = false;
    }
}

auto StartPlayback(PlaylistEntry origin, std::vector<PlaylistEntry> folder, const char *returnPlugin, bool deferLaunch)
    -> StartPlaybackResult {
    if (origin.uri.empty()) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: cannot play -- empty URI");
        return StartPlaybackResult::EmptyPlaylist;
    }
    // The user's spelling is kept, so a symlink keeps its folder and its browser row; only bookmarks key on the
    // canonical path, which every spelling shares.
    const bool isPlaylist = IsPlaylistUri(origin.uri);
    // Reject before Launch, while the browser is open to report it: a failure on the demux thread would strand
    // the user on the old channel.
    const auto *vaapiDev = FindPrimaryVaapiDevice();
    if (vaapiDev == nullptr || !vaapiDev->IsHardwareReady()) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: cannot play -- no ready vaapivideo primary device");
        return StartPlaybackResult::DeviceNotReady;
    }

    // Expand playlists here, not at the call sites, so the origin .m3u path survives into the browser cursor.
    std::vector<PlaylistEntry> entries;
    if (isPlaylist) {
        entries = ParseM3u(origin.uri);
        if (entries.empty()) [[unlikely]] {
            return StartPlaybackResult::EmptyPlaylist;
        }
    } else if (!folder.empty()) {
        entries = std::move(folder);
    } else {
        entries.push_back(origin);
    }

    // A file or folder starts at the selected file, an .m3u at its most recently bookmarked entry.
    size_t startIndex = 0;
    int resumeMs = 0;
    const std::vector<MediaBookmark> bookmarks = ReadBookmarks();
    if (isPlaylist) {
        std::vector<std::string> keys;
        if (!bookmarks.empty()) {
            keys.reserve(entries.size());
            for (const PlaylistEntry &entry : entries) {
                keys.push_back(NormalizeBookmarkUri(entry.uri));
            }
        }
        for (const MediaBookmark &bm : bookmarks) {
            if (const auto it = std::ranges::find(keys, NormalizeBookmarkUri(bm.uri)); it != keys.end()) {
                startIndex = static_cast<size_t>(it - keys.begin());
                resumeMs = bm.positionMs;
                break;
            }
        }
    } else {
        // By spelling: two links to one file are two rows.
        if (const auto it = std::ranges::find(entries, origin.uri, &PlaylistEntry::uri); it != entries.end()) {
            startIndex = static_cast<size_t>(it - entries.begin());
        }
        const std::string originKey = NormalizeBookmarkUri(origin.uri);
        for (const MediaBookmark &bm : bookmarks) {
            if (originKey == NormalizeBookmarkUri(bm.uri)) {
                resumeMs = bm.positionMs;
                break;
            }
        }
    }
    // cControl::Launch takes ownership and destroys via cControl::Shutdown / next Launch.
    auto launch = [uri = std::move(origin.uri), rows = std::move(entries), startIndex, resumeMs, isPlaylist,
                   returnPlugin]() mutable -> void {
        cControl::Launch(
            new cVaapiControl(std::move(uri), std::move(rows), startIndex, resumeMs, isPlaylist, returnPlugin));
    };
    if (deferLaunch) {
        PendingLaunch() = std::move(launch);
    } else {
        launch();
    }
    return StartPlaybackResult::Started;
}

auto TakeBrowserReopen() noexcept -> bool { return std::exchange(PendingBrowserReopen(), false); }

// ============================================================================
// === REMOTE CONTROL SERVICE ===
// ============================================================================

namespace {
/// The fields whose change MediaPlayer-Event-v1.0 announces; position ticks are left out.
struct EventKey {
    uint32_t state{0};         ///< MediaPlayerServiceV1::state
    uint32_t kind{0};          ///< MediaPlayerServiceV1::kind
    uint32_t session{0};       ///< MediaPlayerServiceV1::session
    uint32_t entry{0};         ///< MediaPlayerServiceV1::entry
    int32_t audioTrack{-1};    ///< MediaPlayerServiceV1::audioTrack
    int32_t subtitleTrack{-1}; ///< MediaPlayerServiceV1::subtitleTrack

    /// Lets MediaPlayerMainThreadHook() broadcast only on a change.
    [[nodiscard]] auto operator==(const EventKey &) const noexcept -> bool = default;
};

/// The hook's last state, for Status off the main thread: there cControl::Control() gives up after 100 ms (a false
/// Idle), and GetReplayMode() reads VDR's Setup, which menus rewrite unlocked.
struct StateSample {
    cMutex mutex;               ///< Guards state
    MediaPlayerServiceV1 state; ///< As FillServiceState() left it
};

/// Key of the event broadcast last. Main thread only, no lock.
[[nodiscard]] auto LastEventKey() -> EventKey & {
    static EventKey last;
    return last;
}

/// The state MediaPlayerMainThreadHook() sampled last.
[[nodiscard]] auto LatestSample() -> StateSample & {
    static StateSample sample;
    return sample;
}

/// Number of the latest playback (MediaPlayerServiceV1::session): bumped by every control, kept once it ended.
[[nodiscard]] auto LatestSession() -> std::atomic<uint32_t> & {
    static std::atomic<uint32_t> latest{0};
    return latest;
}

/// A service Stop for MediaPlayerMainThreadHook() to carry out. Main thread only, no lock.
[[nodiscard]] auto PendingStop() -> bool & {
    static bool pending = false;
    return pending;
}

/// Write @p text into the fixed service field @p field, NUL-padded; cut short at a UTF-8 character boundary.
auto CopyServiceText(std::span<char> field, std::string_view text) -> void {
    size_t length = std::min(text.size(), field.size() - 1);
    while (length > 0 && length < text.size() && (static_cast<unsigned char>(text.at(length)) & 0xC0U) == 0x80U) {
        --length; // a continuation byte: the cut would split a character
    }
    std::fill(std::ranges::copy(text.substr(0, length), field.begin()).out, field.end(), '\0');
}

/// Reset the state fields of @p out to Idle, then let a running mediaplayer control fill them in. Main thread.
auto FillServiceState(MediaPlayerServiceV1 &out) -> void {
    out.state = static_cast<uint32_t>(MediaPlayerState::Idle);
    out.kind = static_cast<uint32_t>(MediaPlayerKind::None);
    out.session = LatestSession().load(std::memory_order_acquire);
    out.entry = 0;
    out.entries = 0;
    out.positionMs = 0;
    out.durationMs = 0;
    out.audioTrack = -1;
    out.audioTracks = 0;
    out.subtitleTrack = -1;
    out.subtitleTracks = 0;
    CopyServiceText(out.title, {});
    CopyServiceText(out.uri, {});
    // The lock keeps a Launch() or Shutdown() on another thread from deleting the control under the read.
    cMutexLock lock;
    if (const auto *control = dynamic_cast<const cVaapiControl *>(cControl::Control(lock, true))) {
        control->ReportState(out);
    }
}

/// The text of a fixed service field up to its NUL; the whole field when it has none.
[[nodiscard]] auto ServiceText(std::span<const char> field) noexcept -> std::string_view {
    return {field.data(), static_cast<size_t>(std::ranges::find(field, '\0') - field.begin())};
}

/// Play: validate the request's strings, then start the URI with its folder, as the browser does.
[[nodiscard]] auto StartRemotePlayback(const MediaPlayerServiceV1 &request) -> MediaPlayerResult {
    const std::string_view uri = ServiceText(request.uri);
    const std::string_view returnTo = ServiceText(request.returnPlugin);
    if (uri.empty() || uri.size() == request.uri.size() || returnTo.size() == request.returnPlugin.size()) {
        return MediaPlayerResult::Invalid; // no URI, or a field without its NUL
    }
    const char *returnPlugin = nullptr;
    if (!returnTo.empty()) {
        cPlugin *plugin = cPluginManager::GetPlugin(request.returnPlugin.data());
        if (plugin == nullptr) {
            return MediaPlayerResult::Invalid;
        }
        returnPlugin = plugin->Name(); // not the caller's buffer: cRemote::CallPlugin() keeps the pointer
    }
    const StartPlaybackResult started = StartPlayback(PlaylistEntry{.title = Basename(uri), .uri = std::string{uri}},
                                                      ListFolderOfKind(std::string{uri}), returnPlugin,
                                                      /*deferLaunch=*/true);
    return started == StartPlaybackResult::Started ? MediaPlayerResult::Ok : MediaPlayerResult::Failed;
}

/// Run @p request's command, any but Status; returns its result.
[[nodiscard]] auto RunServiceCommand(const MediaPlayerServiceV1 &request) -> MediaPlayerResult {
    if (request.command > static_cast<uint32_t>(MediaPlayerCommand::SelectSubtitle)) [[unlikely]] {
        return MediaPlayerResult::Invalid;
    }
    if (cThread::IsMainThread() == 0) [[unlikely]] {
        return MediaPlayerResult::WrongThread; // the replay state machine belongs to the main thread, as its keys
    }
    const auto command = static_cast<MediaPlayerCommand>(request.command);
    if (command == MediaPlayerCommand::Play) {
        return StartRemotePlayback(request);
    }
    cMutexLock lock;
    auto *control = dynamic_cast<cVaapiControl *>(cControl::Control(lock, true));
    if (command == MediaPlayerCommand::Stop) {
        // A pending Play is dropped, a playback (even a finished one behind a menu) ends in the hook.
        const bool launchDropped = static_cast<bool>(std::exchange(PendingLaunch(), {}));
        PendingStop() = control != nullptr;
        return control != nullptr || launchDropped ? MediaPlayerResult::Ok : MediaPlayerResult::Inactive;
    }
    if (control == nullptr) {
        return MediaPlayerResult::Inactive;
    }
    return control->RemoteCommand(command, request.value);
}
} // namespace

auto MediaPlayerMainThreadHook() -> void {
    // Here, not in the service call: after a MainMenuAction() that returns no menu, VDR's key dispatch still uses
    // the control it fetched before.
    const bool stop = std::exchange(PendingStop(), false);
    {
        cMutexLock lock;
        if (auto *control = dynamic_cast<cVaapiControl *>(cControl::Control(lock, true));
            control != nullptr && (stop || control->EndsBehindMenu())) {
            cControl::Shutdown(); // as VDR's main loop on osEnd: the bookmark is saved, the control deleted
        }
    }
    if (const auto launch = std::exchange(PendingLaunch(), {})) {
        launch();
    }
    MediaPlayerServiceV1 event;
    FillServiceState(event);
    {
        StateSample &sample = LatestSample();
        const cMutexLock lock(&sample.mutex);
        sample.state = event;
    }
    const EventKey key{.state = event.state,
                       .kind = event.kind,
                       .session = event.session,
                       .entry = event.entry,
                       .audioTrack = event.audioTrack,
                       .subtitleTrack = event.subtitleTrack};
    if (key == LastEventKey()) {
        return;
    }
    LastEventKey() = key;
    (void)cPluginManager::CallAllServices("MediaPlayer-Event-v1.0", &event);
}

namespace {

/// Log name of a MediaPlayer-Control-v1.0 @p command, which the caller may have set to anything.
[[nodiscard]] auto ServiceCommandName(uint32_t command) noexcept -> const char * {
    static constexpr std::array<const char *, static_cast<size_t>(MediaPlayerCommand::SelectSubtitle) + 1> kNames{
        "Status", "Play",     "Stop",        "Pause",      "Resume",      "SeekAbsolute",  "SeekRelative",
        "Next",   "Previous", "FastForward", "FastRewind", "SelectAudio", "SelectSubtitle"};
    return command < kNames.size() ? kNames.at(command) : "unknown";
}

/// Log text for why a service command was refused.
[[nodiscard]] auto ServiceRefusalName(MediaPlayerResult result) noexcept -> const char * {
    switch (result) {
        case MediaPlayerResult::Ok:
            break;
        case MediaPlayerResult::Inactive:
            return "no playback, or its entry still opens";
        case MediaPlayerResult::Invalid:
            return "unknown command, bad value, or not possible with this medium";
        case MediaPlayerResult::WrongThread:
            return "not called on the VDR main thread";
        case MediaPlayerResult::Failed:
            return "cannot start playback";
    }
    return "unknown";
}

} // namespace

auto ServeMediaPlayerRequest(MediaPlayerServiceV1 &request) -> void {
    MediaPlayerResult result = MediaPlayerResult::Ok;
    if (request.command != static_cast<uint32_t>(MediaPlayerCommand::Status)) {
        result = RunServiceCommand(request);
        if (result == MediaPlayerResult::Ok) {
            tsyslog("vaapivideo/mediaplayer: service command %s(%lld) accepted", ServiceCommandName(request.command),
                    static_cast<long long>(request.value));
        } else {
            dsyslog("vaapivideo/mediaplayer: service command %s(%lld) refused -- command=%u, %s",
                    ServiceCommandName(request.command), static_cast<long long>(request.value), request.command,
                    ServiceRefusalName(result));
        }
    }
    if (cThread::IsMainThread() != 0) {
        FillServiceState(request);
    } else {
        MediaPlayerServiceV1 reply;
        {
            StateSample &sample = LatestSample();
            const cMutexLock lock(&sample.mutex);
            reply = sample.state;
        }
        reply.size = request.size; // the in fields stay the caller's
        reply.command = request.command;
        reply.value = request.value;
        reply.returnPlugin = request.returnPlugin;
        request = reply;
    }
    request.result = static_cast<uint32_t>(result);
}

// ============================================================================
// === MEDIA SOURCE ===
// ============================================================================

namespace {
/// The container's start_time (AV_TIME_BASE units) in 90 kHz; AV_NOPTS_VALUE when the demuxer left it
/// unset (some streams and raw containers).
[[nodiscard]] auto ContainerStart90k(const AVFormatContext *ctx) noexcept -> int64_t {
    if (ctx == nullptr || ctx->start_time == AV_NOPTS_VALUE) {
        return AV_NOPTS_VALUE;
    }
    constexpr AVRational kAvTimeBase{.num = 1, .den = AV_TIME_BASE};
    constexpr AVRational k90kHz{.num = 1, .den = 90000};
    return av_rescale_q(ctx->start_time, kAvTimeBase, k90kHz);
}

/// Deep-copy @p p->extradata into @p storage and point @p infoExtra / @p infoSize at it. The stream infos
/// hold non-owning pointers, and AVCodecParameters owns the original only while formatCtx lives; the copy
/// keeps the descriptors valid for the device's reopen logic and mid-track audio-codec reopens.
auto CopyExtradata(const AVCodecParameters *p, std::vector<uint8_t> &storage, const uint8_t *&infoExtra,
                   int &infoSize) noexcept -> void {
    if (p->extradata != nullptr && p->extradata_size > 0) {
        storage.assign(p->extradata, p->extradata + p->extradata_size);
        infoExtra = storage.data();
        infoSize = static_cast<int>(storage.size());
    }
}

/// libavformat interrupt_callback, polled during blocking I/O; non-zero makes the call bail with
/// AVERROR_EXIT, which bounds both shutdown and a pending seek/next. @p opaque is the cVaapiMediaSource.
// NOLINTNEXTLINE(misc-const-correctness) -- C-API: AVIOInterruptCB fixes the callback as int (*)(void *)
extern "C" auto InterruptOnStop(void *opaque) -> int {
    const auto *source = static_cast<const cVaapiMediaSource *>(opaque);
    return (source != nullptr && source->IsIoInterrupted()) ? 1 : 0;
}

/// Subtitle codecs the converter can render: text, DVB, PGS and VobSub. xsub is left out: only AVI carries
/// it, with timing inside the bitmap packet.
[[nodiscard]] auto IsSupportedSubtitleCodec(AVCodecID codec) noexcept -> bool {
    const bool knownCodec = codec == AV_CODEC_ID_SUBRIP || codec == AV_CODEC_ID_TEXT || codec == AV_CODEC_ID_MOV_TEXT ||
                            codec == AV_CODEC_ID_ASS || codec == AV_CODEC_ID_SSA || codec == AV_CODEC_ID_DVB_SUBTITLE ||
                            codec == AV_CODEC_ID_HDMV_PGS_SUBTITLE || codec == AV_CODEC_ID_DVD_SUBTITLE;
    // Don't advertise a track Open() would reject: this FFmpeg build may lack the decoder.
    return knownCodec && avcodec_find_decoder(codec) != nullptr;
}

/// Renderable-subtitle-stream predicate; one definition so the count and populate passes can't drift.
[[nodiscard]] auto IsSupportedSubtitleStream(const AVStream *stream) noexcept -> bool {
    if (stream == nullptr || stream->codecpar == nullptr) {
        return false;
    }
    const AVCodecParameters *p = stream->codecpar;
    return p->codec_type == AVMEDIA_TYPE_SUBTITLE && IsSupportedSubtitleCodec(p->codec_id);
}

/// Best-effort packet clock: PTS, else DTS. TS audio packets sometimes carry only DTS; without the fallback
/// the throttle and the post-seek audio discard would skip them and the audio clock would never anchor.
[[nodiscard]] auto PacketClock90k(const AVPacket *pkt) noexcept -> int64_t {
    if (pkt == nullptr) {
        return AV_NOPTS_VALUE;
    }
    return pkt->pts != AV_NOPTS_VALUE ? pkt->pts : pkt->dts;
}

/// Setup.AudioLanguages pick, like cDevice::EnsureAudioTrack, except that the source's current track
/// (libavformat's best stream, which honors the container's default flag) wins over track 0 when no
/// language matches and over later tracks of the same language. Only the tracks VDR can list are
/// candidates, or the OSD would name another track than the one playing. -1 when the source has no audio.
[[nodiscard]] auto SelectPreferredAudioTrack(const cVaapiMediaSource &source) -> int {
    const auto &tracks = source.GetAudioTracks();
    if (tracks.empty()) {
        return -1;
    }
    const int count = static_cast<int>(std::min<size_t>(tracks.size(), MEDIAPLAYER_AUDIO_TRACK_CAPACITY));
    const int current = source.GetCurrentAudioTrack();
    const int first = (current >= 0 && current < count) ? current : 0;
    int preferred = first;
    int languagePreference = -1;
    // I18nIsPreferredLanguage accepts the first track it sees when none matches and keeps the first of
    // equally preferred ones, so visiting the current track first makes it the fallback and tie winner.
    for (int n = -1; n < count; ++n) {
        const int i = n < 0 ? first : n;
        if (n == first) {
            continue;
        }
        if (I18nIsPreferredLanguage(Setup.AudioLanguages, tracks.at(static_cast<size_t>(i)).language.c_str(),
                                    languagePreference)) {
            preferred = i;
            if (languagePreference == 0) {
                break; // the first preferred language: nothing can beat it
            }
        }
    }
    return preferred;
}

/// A stream's own start_time in 90 kHz, or AV_NOPTS_VALUE if unset. The container's start_time is the
/// lowest across all streams; the caller needs each stream's to pick the latest (the sync point).
[[nodiscard]] auto StreamStart90k(const AVStream *stream) noexcept -> int64_t {
    // Damaged metadata with den == 0 would make av_rescale_q divide by zero (SIGFPE).
    if (stream == nullptr || stream->start_time == AV_NOPTS_VALUE || stream->time_base.num <= 0 ||
        stream->time_base.den <= 0) {
        return AV_NOPTS_VALUE;
    }
    constexpr AVRational k90kHz{.num = 1, .den = 90000};
    return av_rescale_q(stream->start_time, stream->time_base, k90kHz);
}

/// Luma bit depth from AVCodecParameters. Layered fallbacks:
///   1. format: the AVPixelFormat find_stream_info assigns; authoritative for mainstream containers.
///   2. bits_per_raw_sample: set by some demuxers when format is not.
///   3. Profile, last resort: only profiles 10-bit by spec (H.264 HIGH_10, HEVC MAIN_10, VP9 2/3).
///      REXT / HIGH_422 / HIGH_444 straddle 8/10/12-bit, and a wrong guess picks the wrong
///      STREAM_VIDEO_BACKEND_TABLE row; k8 there at worst costs a HW open attempt before FFmpeg's
///      get_format SW fallback.
///
/// Deeper streams report k10. The table has no 12-bit row and its 10-bit rows pin a 10-bit profile
/// (VVC excepted), so SelectVideoBackendCap returns nullptr and the decoder opens SW.
[[nodiscard]] auto VideoFormatBitDepth(const AVCodecParameters *p) noexcept -> BitDepth {
    if (p == nullptr) {
        return BitDepth::k8;
    }
    if (p->format != AV_PIX_FMT_NONE) {
        if (const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(p->format));
            desc != nullptr) {
            return desc->comp[0].depth >= 10 ? BitDepth::k10 : BitDepth::k8;
        }
    }
    if (p->bits_per_raw_sample >= 10) {
        return BitDepth::k10;
    }
    if (p->codec_id == AV_CODEC_ID_H264 && p->profile == AV_PROFILE_H264_HIGH_10) {
        return BitDepth::k10;
    }
    if (p->codec_id == AV_CODEC_ID_HEVC && p->profile == AV_PROFILE_HEVC_MAIN_10) {
        return BitDepth::k10;
    }
    // VP9 Profile 2/3 are >= 10-bit by spec, unlike AV1 Profile 0 and VVC Main 10 (pixel format above).
    if (p->codec_id == AV_CODEC_ID_VP9 && (p->profile == AV_PROFILE_VP9_2 || p->profile == AV_PROFILE_VP9_3)) {
        return BitDepth::k10;
    }
    return BitDepth::k8;
}
} // namespace

cVaapiMediaSource::~cVaapiMediaSource() noexcept { Close(); }

// ============================================================================
// === OPEN AND CLOSE ===
// ============================================================================

// Back to the pre-Open state; idempotent (the dtor and Open() call it). Every field must be reset here or
// re-set by PopulateStreamInfo(), or it leaks into the next Open().
auto cVaapiMediaSource::Close() noexcept -> void {
    formatCtx.reset();
    videoStreamIndex = -1;
    audioStreamIndex = -1;
    coverStreamIndex = -1;
    tags = MediaTags{};
    videoExtradataStorage.clear();
    audioTracks.clear();
    currentAudioTrack = -1;
    subtitleTracks.clear();
    currentSubtitleTrack = -1;
    subtitleStreamIndex = -1;
    subtitleTimeBase = AVRational{.num = 1, .den = 90000};
    videoInfo = VideoStreamInfo{};
    audioInfo = AudioStreamInfo{};
    ptsOrigin90k = AV_NOPTS_VALUE;
    discardAudioBefore90k = AV_NOPTS_VALUE;
    discardVideoBefore90k = AV_NOPTS_VALUE;
    nextRawVideoDts = 0;
    eofReached = false;
}

[[nodiscard]] auto cVaapiMediaSource::Open(std::string_view uri) -> bool {
    Close();

    const std::string uriStr{uri};
    // Pre-allocated so the interrupt callback also covers a network URL's connect.
    AVFormatContext *raw = avformat_alloc_context();
    if (raw == nullptr) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: avformat_alloc_context failed");
        return false;
    }
    raw->interrupt_callback.callback = InterruptOnStop;
    raw->interrupt_callback.opaque = this;
    // The callback covers keys and shutdown; the timeout covers a transfer that stalls while nobody presses one.
    AVDictionary *options = nullptr;
    if (av_dict_set_int(&options, "rw_timeout", NETWORK_IO_TIMEOUT_US, 0) < 0) [[unlikely]] {
        av_dict_free(&options);
        avformat_free_context(raw);
        return false;
    }
    const int openRet = avformat_open_input(&raw, uriStr.c_str(), nullptr, &options); // frees raw on failure
    av_dict_free(&options);
    if (openRet < 0) {
        // AVERROR_EXIT = our interrupt callback fired; not a user-visible error.
        if (openRet != AVERROR_EXIT) {
            esyslog("vaapivideo/mediaplayer: avformat_open_input('%s') failed: %s", uriStr.c_str(),
                    AvErr(openRet).data());
        }
        return false;
    }
    formatCtx.reset(raw);

    if (const int ret = avformat_find_stream_info(formatCtx.get(), nullptr); ret < 0) {
        if (ret != AVERROR_EXIT) {
            esyslog("vaapivideo/mediaplayer: avformat_find_stream_info('%s') failed: %s", uriStr.c_str(),
                    AvErr(ret).data());
        }
        Close();
        return false;
    }

    // Cover art is an attached picture, not video: discarded, or FFmpeg requeues its packet after every seek.
    // Shown: the first decodable front cover, else the first decodable picture.
    bool anyAttached = false;
    bool frontCover = false;
    for (unsigned i = 0; i < formatCtx->nb_streams; ++i) {
        AVStream *stream = formatCtx->streams[i];
        if ((stream->disposition & AV_DISPOSITION_ATTACHED_PIC) == 0) {
            continue;
        }
        anyAttached = true;
        stream->discard = AVDISCARD_ALL;
        if (stream->attached_pic.size <= 0 || !CanDecodeStill(stream->codecpar->codec_id)) {
            continue;
        }
        const AVDictionaryEntry *type = av_dict_get(stream->metadata, "comment", nullptr, 0);
        const bool front =
            type != nullptr && type->value != nullptr && std::string_view{type->value} == "Cover (front)";
        if (coverStreamIndex < 0 || (front && !frontCover)) {
            coverStreamIndex = static_cast<int>(i);
            frontCover = front;
        }
    }
    // av_find_best_stream() does not skip attached pictures: with one picked, take the first real video stream.
    videoStreamIndex = av_find_best_stream(formatCtx.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (anyAttached && videoStreamIndex >= 0 &&
        (formatCtx->streams[videoStreamIndex]->disposition & AV_DISPOSITION_ATTACHED_PIC) != 0) {
        videoStreamIndex = -1;
        for (unsigned i = 0; i < formatCtx->nb_streams && videoStreamIndex < 0; ++i) {
            const AVStream *stream = formatCtx->streams[i];
            if (stream->codecpar->codec_type == AVMEDIA_TYPE_VIDEO &&
                (stream->disposition & AV_DISPOSITION_ATTACHED_PIC) == 0) {
                videoStreamIndex = static_cast<int>(i);
            }
        }
    }
    audioStreamIndex = av_find_best_stream(formatCtx.get(), AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);

    if (videoStreamIndex < 0 && audioStreamIndex < 0) {
        esyslog("vaapivideo/mediaplayer: no video or audio stream in '%s'", uriStr.c_str());
        Close();
        return false;
    }

    PopulateStreamInfo();
    if (videoStreamIndex < 0 && audioStreamIndex < 0) {
        esyslog("vaapivideo/mediaplayer: no decodable audio stream in '%s'", uriStr.c_str());
        Close();
        return false;
    }
    isyslog("vaapivideo/mediaplayer: opened '%s' -- video=%s%s audio=%s cover=%s duration=%dms", uriStr.c_str(),
            videoStreamIndex >= 0 ? avcodec_get_name(videoInfo.codecId) : "none", Stereo3dLabel(videoInfo.stereo3d),
            audioStreamIndex >= 0 ? avcodec_get_name(audioInfo.codecId) : "none", YesNo(coverStreamIndex >= 0),
            GetDurationMs());
    return true;
}

// ============================================================================
// === IMediaSource OVERRIDES ===
// ============================================================================

[[nodiscard]] auto cVaapiMediaSource::ReadPacket(AVPacket *out, MediaPacketStream &stream) -> int {
    if (!formatCtx) {
        return AVERROR_EOF;
    }
    if (eofReached) {
        return AVERROR_EOF;
    }

    // One demuxer cursor, one packet per call, tagged with its stream. Separate video/audio reads would need
    // per-stream side FIFOs that drop packets when one stream races ahead (audible glitches); demux order
    // lets libavformat pace the pump. Reads go straight into @p out, clean on entry (the caller unrefs it
    // before each read, av_read_frame blanks it on failure): no per-packet allocation on this hot path.
    while (true) {
        // InterruptOnStop runs only during blocking I/O; a run of skipped packets (damaged TS, untracked
        // streams, a pre-target audio prefix) can spin here without one, so poll both flags too. A command is
        // consumed as in the callback: Action() serves it on the EAGAIN.
        if (stopFlag != nullptr && stopFlag->load(std::memory_order_acquire)) {
            return AVERROR_EXIT;
        }
        if (interruptFlag != nullptr && interruptFlag->exchange(false, std::memory_order_acq_rel)) {
            return AVERROR(EAGAIN);
        }
        const int ret = av_read_frame(formatCtx.get(), out);
        if (ret == AVERROR_EOF) {
            eofReached = true;
            return AVERROR_EOF;
        }
        if (ret == AVERROR(EAGAIN)) {
            return AVERROR(EAGAIN);
        }
        if (ret == AVERROR_EXIT) {
            // The interrupt callback fired:
            //   - shutdown (stopFlag): pass AVERROR_EXIT through, so Action() bails without the
            //     playlist advance (a user exit would otherwise log "playlist exhausted").
            //   - seek/next (interruptFlag only): the source stays valid. Consume the interrupt and
            //     return EAGAIN so Action() services the command; no eofReached, the next read must work.
            if (stopFlag != nullptr && stopFlag->load(std::memory_order_acquire)) {
                eofReached = true;
                return AVERROR_EXIT;
            }
            if (interruptFlag != nullptr) {
                interruptFlag->store(false, std::memory_order_release);
            }
            // The abort latches AVERROR_EXIT + eof_reached in the AVIOContext: unreset, every later read
            // fails at once on the sticky error, a silent stall for any consumer that does not follow with
            // a container seek (trick feed, subtitle switch). Both fields are public AVIOContext API.
            if (formatCtx->pb != nullptr) {
                formatCtx->pb->error = 0;
                formatCtx->pb->eof_reached = 0;
            }
            return AVERROR(EAGAIN);
        }
        if (ret < 0) {
            esyslog("vaapivideo/mediaplayer: av_read_frame failed: %s -- ending the stream", AvErr(ret).data());
            eofReached = true;
            return AVERROR_EOF;
        }

        // Corrupt TS streams (tvheadend recordings, say) emit size=0 packets that FFmpeg takes as drain markers.
        if (out->data == nullptr || out->size <= 0) {
            av_packet_unref(out);
            continue;
        }

        AVRational tb{};
        if (out->stream_index == videoStreamIndex) {
            tb = videoTimeBase;
            stream = MediaPacketStream::Video;
        } else if (out->stream_index == audioStreamIndex) {
            tb = audioTimeBase;
            stream = MediaPacketStream::Audio;
        } else if (currentSubtitleTrack >= 0 && out->stream_index == subtitleStreamIndex) {
            tb = subtitleTimeBase; // MUST set before Rebase90k -- else tb stays {0,0} and pts -> NOPTS
            stream = MediaPacketStream::Subtitle;
        } else {
            av_packet_unref(out); // untracked (unselected subtitle / data)
            continue;
        }

        // Zero-based: a non-zero start_time (TS recordings, some MP4s) would hand huge absolute PTS to the
        // audio clock and break GetIndex() / Seek() math. A subtitle never seeds the timeline origin.
        const bool isCue = stream == MediaPacketStream::Subtitle;
        out->pts = Rebase90k(out->pts, tb, !isCue);
        out->dts = Rebase90k(out->dts, tb, !isCue);
        // The duration in the same unit: a cue is shown by start and end, and the audio decoder trims priming
        // and padding by it. The tb check mirrors Rebase90k: a damaged tb would SIGFPE in av_rescale_q.
        constexpr AVRational k90kHz{.num = 1, .den = 90000};
        if (stream == MediaPacketStream::Video && (formatCtx->iformat->flags & AVFMT_NOTIMESTAMPS) != 0 &&
            out->pts == AV_NOPTS_VALUE && out->dts == AV_NOPTS_VALUE && tb.num > 0 && tb.den > 0) {
            // A raw stream (webcam H.265) has no timestamps: number it in decode order by the VUI durations, as the
            // ffmpeg CLI does, summed in its time base (59.94 fps is 1501.5 ticks at 90 kHz). Without a VUI a
            // duration is one demuxer tick: then the frame rate steps. The decoder derives the PTS.
            const AVRational period = videoInfo.fpsNum > 0 && videoInfo.fpsDen > 0
                                          ? AVRational{.num = videoInfo.fpsDen, .den = videoInfo.fpsNum}
                                          : AVRational{.num = 1, .den = 25};
            const int64_t step =
                av_rescale_q(out->duration, tb, k90kHz) > 0 ? out->duration : av_rescale_q(1, period, tb);
            out->dts = av_rescale_q(nextRawVideoDts, tb, k90kHz);
            nextRawVideoDts += std::max<int64_t>(1, step);
            out->duration = av_rescale_q(nextRawVideoDts, tb, k90kHz) - out->dts;
        } else if (out->duration > 0 && tb.num > 0 && tb.den > 0) {
            out->duration = av_rescale_q(out->duration, tb, k90kHz);
        }
        out->time_base = k90kHz;
        // A cue skips the pre-sync and discard gates below: the converter shows cues by start and end against
        // the clock, so a stale one never matches.
        if (isCue) {
            return 0;
        }
        // DTS-only audio (TS): audio has no reorder, so PTS == DTS. Video keeps its own PTS.
        if (stream == MediaPacketStream::Audio && out->pts == AV_NOPTS_VALUE) {
            out->pts = out->dts;
        }

        const int64_t clock90k = PacketClock90k(out);
        // Pre-sync prefix (rebased clock < 0, see PopulateStreamInfo()): leading audio is dropped,
        // leading video decoded but not shown -- it holds the references of the first visible pictures.
        if (clock90k != AV_NOPTS_VALUE && clock90k < 0) {
            if (stream == MediaPacketStream::Video) {
                out->flags |= AV_PKT_FLAG_DISCARD;
            } else if (videoStreamIndex >= 0 ||
                       av_packet_get_side_data(out, AV_PKT_DATA_SKIP_SAMPLES, nullptr) == nullptr) {
                av_packet_unref(out);
                continue;
            }
            // An audio file's encoder priming packet (AAC, Opus) is kept: its skip-samples side data tells the
            // decoder how much of it to drop; without it the first audible samples go too.
        }
        // Post-seek audio discard (video keeps its preroll for the reference chain): otherwise the master
        // clock anchors at the earlier keyframe libavformat landed on, and the drain sits in a re-arm
        // freerun loop until audio reaches the target.
        if (stream == MediaPacketStream::Audio && discardAudioBefore90k != AV_NOPTS_VALUE) {
            if (clock90k == AV_NOPTS_VALUE || clock90k < discardAudioBefore90k) {
                av_packet_unref(out);
                continue;
            }
            discardAudioBefore90k = AV_NOPTS_VALUE;
        }
        // Re-anchor preroll (DiscardVideoPrerollBefore()). Keyed on PacketClock90k so DTS-only TS video
        // doesn't disarm the window early; a packet without timing keeps it armed. A few reorder-late
        // B-frames may slip past the disarm, invisibly within a frame or two of the target.
        if (stream == MediaPacketStream::Video && discardVideoBefore90k != AV_NOPTS_VALUE) {
            if (clock90k != AV_NOPTS_VALUE && clock90k < discardVideoBefore90k) {
                out->flags |= AV_PKT_FLAG_DISCARD;
            } else if (clock90k != AV_NOPTS_VALUE) {
                discardVideoBefore90k = AV_NOPTS_VALUE;
            }
        }

        return 0;
    }
}

// ============================================================================
// === DEMUX AND SEEK ===
// ============================================================================

[[nodiscard]] auto cVaapiMediaSource::IsIoInterrupted() const noexcept -> bool {
    const bool stop = stopFlag != nullptr && stopFlag->load(std::memory_order_acquire);
    const bool command = interruptFlag != nullptr && interruptFlag->load(std::memory_order_acquire);
    return stop || command;
}

[[nodiscard]] auto cVaapiMediaSource::Seek(int64_t targetPts90k) -> bool {
    // Video keyframes, else (an audio file) the audio stream.
    const int seekStreamIndex = videoStreamIndex >= 0 ? videoStreamIndex : audioStreamIndex;
    if (!formatCtx || seekStreamIndex < 0) {
        return false;
    }
    // Upfront, so a failed seek leaves no stale discard window armed.
    discardAudioBefore90k = AV_NOPTS_VALUE;
    discardVideoBefore90k = AV_NOPTS_VALUE;
    // A live stream (no length, no byte seeks) cannot seek, yet the failing timestamp search can rewind the read
    // into the probe buffer: packets older than the audio high-water mark would come again and stall the demux.
    if (formatCtx->duration <= 0 && formatCtx->pb != nullptr && (formatCtx->pb->seekable & AVIO_SEEKABLE_NORMAL) == 0) {
        dsyslog("vaapivideo/mediaplayer: cannot seek -- live stream");
        return false;
    }
    // Zero-based 90 kHz target plus the origin, in the seek stream's time base (av_seek_frame's units).
    const AVRational dstTb = formatCtx->streams[seekStreamIndex]->time_base;
    // As in Rebase90k: av_rescale_q divides by dstTb.num here, so a corrupt zero would raise SIGFPE.
    if (dstTb.num <= 0 || dstTb.den <= 0) {
        esyslog("vaapivideo/mediaplayer: cannot seek -- invalid time base %d/%d", dstTb.num, dstTb.den);
        return false;
    }
    constexpr AVRational k90kHz{.num = 1, .den = 90000};
    const int64_t origin = (ptsOrigin90k == AV_NOPTS_VALUE) ? 0 : ptsOrigin90k;
    const int64_t target = std::max<int64_t>(targetPts90k, 0);
    // A corrupt start_time can saturate the origin to INT64_MAX (av_rescale_q clamps): adding blindly
    // would be signed-overflow UB.
    if (origin > 0 && target > std::numeric_limits<int64_t>::max() - origin) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: cannot seek -- timestamp overflow");
        return false;
    }
    const int64_t seekTs = av_rescale_q(target + origin, k90kHz, dstTb);
    const int ret = av_seek_frame(formatCtx.get(), seekStreamIndex, seekTs, AVSEEK_FLAG_BACKWARD);
    if (ret < 0) {
        esyslog("vaapivideo/mediaplayer: av_seek_frame failed: %s", AvErr(ret).data());
        return false;
    }
    // No avformat_flush(): av_seek_frame() already flushed before seeking and then set each stream's current
    // DTS. Raw formats (mp3, ADTS AAC, AC-3, WAV) time their packets from it alone; a flush here would restart
    // them at zero and the discard window below would drop everything up to the target.
    eofReached = false; // a prior EOF must not latch: the post-seek read has to resume
    discardAudioBefore90k = audioStreamIndex >= 0 ? target : AV_NOPTS_VALUE;
    return true;
}

// ============================================================================
// === STREAM INFO ===
// ============================================================================

[[nodiscard]] auto cVaapiMediaSource::CopyCoverArt() const -> CoverArt {
    if (!formatCtx || coverStreamIndex < 0) {
        return {};
    }
    const AVStream *stream = formatCtx->streams[coverStreamIndex];
    CoverArt art{.codecpar = std::unique_ptr<AVCodecParameters, FreeAVCodecParameters>{avcodec_parameters_alloc()},
                 .packet = std::unique_ptr<AVPacket, FreeAVPacket>{av_packet_clone(&stream->attached_pic)}};
    if (!art.codecpar || !art.packet || avcodec_parameters_copy(art.codecpar.get(), stream->codecpar) < 0)
        [[unlikely]] {
        return {};
    }
    return art;
}

[[nodiscard]] auto cVaapiMediaSource::GetDurationMs() const noexcept -> int {
    if (!formatCtx || formatCtx->duration <= 0) {
        return 0;
    }
    // The timeline GetIndex/Seek share starts at ptsOrigin90k: a lead-in trimmed there is not playable.
    int64_t duration90k = av_rescale_rnd(formatCtx->duration, PTS_TICKS_PER_MS, AV_TIME_BASE / 1000, AV_ROUND_DOWN);
    const int64_t start = ContainerStart90k(formatCtx.get());
    if (start != AV_NOPTS_VALUE && ptsOrigin90k > start) {
        duration90k -= av_sat_sub64(ptsOrigin90k, start);
    }
    return static_cast<int>(std::clamp<int64_t>(duration90k / PTS_TICKS_PER_MS, 0, std::numeric_limits<int>::max()));
}

[[nodiscard]] auto cVaapiMediaSource::IsPicture() const -> bool {
    if (!formatCtx || formatCtx->iformat == nullptr || formatCtx->iformat->name == nullptr || audioStreamIndex >= 0) {
        return false;
    }
    // The image2 family (jpeg_pipe, png_pipe, webp_pipe, ...), the animated picture formats shown as their first
    // frame, and AVIF and HEIF, which are ISOBMFF and told from a film by their brand (image sequences play).
    const std::string_view name = formatCtx->iformat->name;
    if (name.ends_with("_pipe") || name == "image2" || name == "image2pipe" || name == "gif" || name == "apng" ||
        name == "jpegxl_anim") {
        return true;
    }
    const AVDictionaryEntry *brand = av_dict_get(formatCtx->metadata, "major_brand", nullptr, 0);
    if (brand == nullptr || brand->value == nullptr) {
        return false;
    }
    const std::string_view major = brand->value;
    return major == "avif" || major == "heic" || major == "heix" || major == "mif1";
}

[[nodiscard]] auto cVaapiMediaSource::LoadPicture(std::string_view uri) -> std::shared_ptr<const StillImage> {
    if (!formatCtx) {
        return nullptr;
    }
    return LoadStillFromDemuxer(formatCtx.get(), uri, stopFlag, interruptFlag);
}

// ============================================================================
// === AUDIO TRACKS ===
// ============================================================================

[[nodiscard]] auto cVaapiMediaSource::SelectAudioTrack(int trackIdx) -> bool {
    if (trackIdx < 0 || std::cmp_greater_equal(trackIdx, audioTracks.size())) {
        return false;
    }
    if (trackIdx == currentAudioTrack) {
        return true;
    }
    currentAudioTrack = trackIdx;
    ApplyCurrentAudioTrack();
    // A repoint without a following seek (the failed-reopen revert) must not drop the track's packets.
    discardAudioBefore90k = AV_NOPTS_VALUE;
    return true;
}

// ============================================================================
// === SUBTITLE TRACKS ===
// ============================================================================

[[nodiscard]] auto cVaapiMediaSource::SelectSubtitleTrack(int trackIdx) -> bool {
    // trackIdx < 0 disables routing (subtitles off); an index past the table is rejected.
    if (std::cmp_greater_equal(trackIdx, subtitleTracks.size())) {
        return false;
    }
    currentSubtitleTrack = trackIdx < 0 ? -1 : trackIdx;
    ApplyCurrentSubtitleTrack();
    return true;
}

// ============================================================================
// === STREAM SETUP AND TIMELINE ===
// ============================================================================

auto cVaapiMediaSource::ApplyCurrentAudioTrack() -> void {
    if (currentAudioTrack < 0 || std::cmp_greater_equal(currentAudioTrack, audioTracks.size())) {
        audioStreamIndex = -1;
        audioTimeBase = AVRational{.num = 1, .den = 90000};
        audioInfo = AudioStreamInfo{};
        return;
    }
    const AudioTrackDesc &desc = audioTracks.at(static_cast<size_t>(currentAudioTrack));
    audioStreamIndex = desc.avStreamIndex;
    audioTimeBase = desc.timeBase;
    audioInfo = desc.info; // .extradata still aliases desc.extradataStorage (stable in the table)
}

auto cVaapiMediaSource::ApplyCurrentSubtitleTrack() -> void {
    if (currentSubtitleTrack < 0 || std::cmp_greater_equal(currentSubtitleTrack, subtitleTracks.size())) {
        subtitleStreamIndex = -1;
        subtitleTimeBase = AVRational{.num = 1, .den = 90000};
        return;
    }
    const SubtitleTrackDesc &desc = subtitleTracks.at(static_cast<size_t>(currentSubtitleTrack));
    subtitleStreamIndex = desc.avStreamIndex;
    subtitleTimeBase = desc.timeBase;
}

auto cVaapiMediaSource::PopulateAudioInfo(const AVStream *stream, AudioStreamInfo &info, std::vector<uint8_t> &storage)
    -> void {
    const AVCodecParameters *p = stream->codecpar;
    info.codecId = p->codec_id;
    // A rate carried only in-band can stay 0 (raw-ADTS AAC in TS: find_stream_info may give up before a
    // usable frame). Fall back to the DVB-nominal 48 kHz: the decoder re-derives the true rate
    // per frame and swresample converts at a fixed ratio (AVSYNC.md invariant 2), so a mismatch costs
    // nothing, whereas ApplyStreamParams rejects <= 0 and the track would be dropped.
    info.sampleRate = p->sample_rate > 0 ? p->sample_rate : 48000;
    // The sink picks the PCM layout (SelectOutputChannels); unknown -> stereo (ApplyStreamParams rejects <= 0).
    info.channels = p->ch_layout.nb_channels > 0 ? p->ch_layout.nb_channels : 2;
    // Raw PCM, WMA, ADPCM and APE have no in-band layout or framing; a count alone would turn quad into 4.0.
    info.channelMask =
        p->ch_layout.order == AV_CHANNEL_ORDER_NATIVE ? av_channel_layout_subset(&p->ch_layout, UINT64_MAX) : 0;
    info.bitRate = p->bit_rate;
    info.bitsPerCodedSample = p->bits_per_coded_sample;
    info.blockAlign = p->block_align;
    // Sizes the passthrough carrier: DTS-HD MA needs the 8-channel one, its core alone fits stereo.
    info.profile = p->profile;
    CopyExtradata(p, storage, info.extradata, info.extradataSize);
}

namespace {

/// What a Dolby Vision file shows without DV decoding, by its base layer's signal compatibility id (Dolby's DV
/// bitstream spec): 1 and 6 (Blu-ray) are HDR10, 2 is SDR, 4 is HLG. 0 (profile 5, IPT-PQ) and the reserved ids
/// have no standard fallback.
[[nodiscard]] constexpr auto DoviBaseLayerResult(unsigned compatId) noexcept -> const char * {
    switch (compatId) {
        case 1:
        case 6:
            return "renders as HDR10";
        case 2:
            return "renders as SDR";
        case 4:
            return "renders as HLG";
        default:
            return "may show wrong colors (no standard fallback)";
    }
}

} // namespace

auto cVaapiMediaSource::PopulateStreamInfo() -> void {
    // Open() calls it with a live context; the guard keeps GCC's null-dereference analysis quiet.
    if (!formatCtx) [[unlikely]] {
        return;
    }
    videoInfo = VideoStreamInfo{};
    audioInfo = AudioStreamInfo{};
    videoExtradataStorage.clear();
    audioTracks.clear();
    currentAudioTrack = -1;
    subtitleTracks.clear();
    currentSubtitleTrack = -1;
    subtitleStreamIndex = -1;
    subtitleTimeBase = AVRational{.num = 1, .den = 90000};

    // One guarded load, reused below, keeps the deref provably safe (-Wnull-dereference).
    const AVStream *videoStream = videoStreamIndex >= 0 ? formatCtx->streams[videoStreamIndex] : nullptr;
    videoFps = 0.0;
    if (videoStream != nullptr) {
        const AVStream *stream = videoStream;
        videoTimeBase = stream->time_base;
        // avg_frame_rate is the most reliable; some MKV files have only r_frame_rate. A raw stream's is only the
        // demuxer's 25 fps default: the rate its VUI declares, where it declares one, is the real one.
        AVRational fr = (stream->avg_frame_rate.num > 0 && stream->avg_frame_rate.den > 0) ? stream->avg_frame_rate
                                                                                           : stream->r_frame_rate;
        if ((formatCtx->iformat->flags & AVFMT_NOTIMESTAMPS) != 0 && stream->codecpar->framerate.num > 0 &&
            stream->codecpar->framerate.den > 0) {
            fr = stream->codecpar->framerate;
        }
        if (fr.num > 0 && fr.den > 0) {
            videoFps = av_q2d(fr);
            videoInfo.fpsNum = fr.num;
            videoInfo.fpsDen = fr.den;
        }
        const AVCodecParameters *p = stream->codecpar;
        videoInfo.codecId = p->codec_id;
        videoInfo.codedWidth = p->width;
        videoInfo.codedHeight = p->height;
        videoInfo.profile = p->profile;
        videoInfo.mpeg2Chroma422 = p->codec_id == AV_CODEC_ID_MPEG2VIDEO && p->format == AV_PIX_FMT_YUV422P;
        videoInfo.level = p->level;
        videoInfo.primaries = p->color_primaries;
        videoInfo.transfer = p->color_trc;
        videoInfo.colorSpace = p->color_space;
        videoInfo.range = p->color_range;
        // field_order is the container's interlace verdict (the analog of MPEG-2 progressive_sequence);
        // UNKNOWN leaves the hint off so the per-frame flag decides.
        videoInfo.hasStreamInterlaceInfo = p->field_order != AV_FIELD_UNKNOWN;
        videoInfo.streamInterlaced = p->field_order != AV_FIELD_UNKNOWN && p->field_order != AV_FIELD_PROGRESSIVE;
        // Bit depth drives SelectVideoBackendCap (HW or SW decode).
        videoInfo.bitDepth = VideoFormatBitDepth(p);
        // The PES path waits for an in-band SPS; the container's extradata lets the decoder open at once.
        videoInfo.hasSps = true;
        CopyExtradata(p, videoExtradataStorage, videoInfo.extradata, videoInfo.extradataSize);
        // VP9/AV1 carry HDR static metadata in the container, not the bitstream; without it the
        // HDR_OUTPUT_METADATA blob would get zeros for the mastering luminance.
        if (const AVPacketSideData *sd = av_packet_side_data_get(p->coded_side_data, p->nb_coded_side_data,
                                                                 AV_PKT_DATA_MASTERING_DISPLAY_METADATA);
            sd != nullptr && sd->size >= sizeof(AVMasteringDisplayMetadata)) {
            videoInfo.hasMasteringDisplay = true;
            std::memcpy(&videoInfo.masteringDisplay, sd->data, sizeof(videoInfo.masteringDisplay));
        }
        if (const AVPacketSideData *sd =
                av_packet_side_data_get(p->coded_side_data, p->nb_coded_side_data, AV_PKT_DATA_CONTENT_LIGHT_LEVEL);
            sd != nullptr && sd->size >= sizeof(AVContentLightMetadata)) {
            videoInfo.hasContentLight = true;
            std::memcpy(&videoInfo.contentLight, sd->data, sizeof(videoInfo.contentLight));
        }
        // 3D only as the file declares it (Matroska StereoMode, MP4 st3d); the TV's own detection handles the rest.
        if (const AVPacketSideData *sd =
                av_packet_side_data_get(p->coded_side_data, p->nb_coded_side_data, AV_PKT_DATA_STEREO3D);
            sd != nullptr && sd->size >= sizeof(AVStereo3D)) {
            AVStereo3D s3d{};
            std::memcpy(&s3d, sd->data, sizeof(s3d));
            if (s3d.type == AV_STEREO3D_SIDEBYSIDE) {
                videoInfo.stereo3d = DRM_MODE_FLAG_3D_SIDE_BY_SIDE_HALF;
            } else if (s3d.type == AV_STEREO3D_TOPBOTTOM) {
                videoInfo.stereo3d = DRM_MODE_FLAG_3D_TOP_AND_BOTTOM;
            }
        }
        // Dolby Vision: VAAPI has no DV path, so only the HEVC base layer decodes (RPU and enhancement layer
        // dropped); what it shows depends on the base layer's compatibility id.
        if (const AVPacketSideData *sd =
                av_packet_side_data_get(p->coded_side_data, p->nb_coded_side_data, AV_PKT_DATA_DOVI_CONF);
            sd != nullptr && sd->size >= sizeof(AVDOVIDecoderConfigurationRecord)) {
            AVDOVIDecoderConfigurationRecord dovi{};
            std::memcpy(&dovi, sd->data, sizeof(dovi));
            const unsigned compat = dovi.dv_bl_signal_compatibility_id;
            isyslog("vaapivideo/mediaplayer: Dolby Vision profile %u (BL compatibility id %u) not decodable -- base "
                    "layer %s",
                    static_cast<unsigned>(dovi.dv_profile), compat, DoviBaseLayerResult(compat));
        }
    }

    // Counted and reserved first: each info.extradata aliases its descriptor's extradataStorage, and the
    // table must never reallocate under that alias.
    unsigned audioCount = 0;
    for (unsigned i = 0; i < formatCtx->nb_streams; ++i) {
        if (formatCtx->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_AUDIO) {
            ++audioCount;
        }
    }
    audioTracks.reserve(audioCount);
    for (unsigned i = 0; i < formatCtx->nb_streams; ++i) {
        const AVStream *stream = formatCtx->streams[i];
        if (stream->codecpar->codec_type != AVMEDIA_TYPE_AUDIO) {
            continue;
        }
        // Picked as the default or by language, it would silence the file.
        if (avcodec_find_decoder(stream->codecpar->codec_id) == nullptr) {
            isyslog("vaapivideo/mediaplayer: audio stream %u (%s) skipped -- this FFmpeg has no decoder for it", i,
                    avcodec_get_name(stream->codecpar->codec_id));
            continue;
        }
        AudioTrackDesc desc;
        desc.avStreamIndex = static_cast<int>(i);
        desc.timeBase = stream->time_base;
        desc.srcChannels = stream->codecpar->ch_layout.nb_channels;
        if (const AVDictionaryEntry *lang = av_dict_get(stream->metadata, "language", nullptr, 0);
            lang != nullptr && lang->value != nullptr) {
            desc.language = lang->value;
        }
        PopulateAudioInfo(stream, desc.info, desc.extradataStorage);
        if (desc.avStreamIndex == audioStreamIndex) {
            currentAudioTrack = static_cast<int>(audioTracks.size());
        }
        audioTracks.push_back(std::move(desc));
    }

    // The preferred-language track, seeded above with libavformat's pick (the container default); chosen
    // before the origin below, which depends on it, and before the player opens the codec.
    currentAudioTrack = SelectPreferredAudioTrack(*this);
    ApplyCurrentAudioTrack();

    // The origin is the later start of the two streams that play, so both begin at rebased PTS 0: against
    // the earlier one the late stream sits too far ahead, and video late against the audio clock is dropped
    // (a still over running audio). ReadPacket() drops leading audio and decodes leading video for its
    // references only. A track switch keeps this timeline. NOPTS sorts below every stamp; with neither start
    // known, the container start, then the first packet, seeds it.
    const int64_t videoStart = StreamStart90k(videoStream);
    const int64_t audioStart =
        audioStreamIndex >= 0 ? StreamStart90k(formatCtx->streams[audioStreamIndex]) : AV_NOPTS_VALUE;
    ptsOrigin90k = std::max(videoStart, audioStart);
    if (ptsOrigin90k == AV_NOPTS_VALUE) {
        ptsOrigin90k = ContainerStart90k(formatCtx.get());
    }

    // Supported subtitle streams only, counted first to reserve once.
    unsigned subtitleCount = 0;
    for (unsigned i = 0; i < formatCtx->nb_streams; ++i) {
        if (IsSupportedSubtitleStream(formatCtx->streams[i])) {
            ++subtitleCount;
        }
    }
    subtitleTracks.reserve(subtitleCount);
    for (unsigned i = 0; i < formatCtx->nb_streams; ++i) {
        const AVStream *stream = formatCtx->streams[i];
        if (!IsSupportedSubtitleStream(stream)) {
            continue;
        }
        const AVCodecParameters *p = stream->codecpar;
        SubtitleTrackDesc desc;
        desc.avStreamIndex = static_cast<int>(i);
        desc.timeBase = stream->time_base;
        desc.codecId = p->codec_id;
        desc.codecpar = p;
        if (const AVDictionaryEntry *lang = av_dict_get(stream->metadata, "language", nullptr, 0);
            lang != nullptr && lang->value != nullptr) {
            desc.language = lang->value;
        }
        subtitleTracks.push_back(std::move(desc));
    }
    // Subtitles default to off: the user enables them with the Subtitles key (like dvbplayer).
    currentSubtitleTrack = -1;
    ApplyCurrentSubtitleTrack();

    // Tags: MP3, MP4 and FLAC keep them on the container, Ogg and Opus on the audio stream.
    const AVStream *audioStream = audioStreamIndex >= 0 ? formatCtx->streams[audioStreamIndex] : nullptr;
    const auto tag = [this, audioStream](const char *key) -> std::string {
        for (const AVDictionary *dict :
             {formatCtx->metadata, audioStream != nullptr ? audioStream->metadata : nullptr}) {
            if (const AVDictionaryEntry *entry = av_dict_get(dict, key, nullptr, 0);
                entry != nullptr && entry->value != nullptr && *entry->value != '\0') {
                // One line each: the caption and the info rows break lines themselves.
                std::string value{entry->value};
                std::ranges::replace_if(
                    value, [](char c) noexcept -> bool { return c == '\n' || c == '\r' || c == '\t'; }, ' ');
                return value;
            }
        }
        return {};
    };
    tags.album = tag("album");
    tags.artist = tag("artist");
    if (tags.artist.empty()) {
        tags.artist = tag("album_artist");
    }
    tags.title = tag("title");
}

[[nodiscard]] auto cVaapiMediaSource::Rebase90k(int64_t ts, AVRational tb, bool seedOrigin) noexcept -> int64_t {
    // Damaged metadata: av_rescale_q would divide by a zero tb.den. NOPTS makes the pre-sync and
    // discard checks skip the packet safely.
    if (ts == AV_NOPTS_VALUE || tb.num <= 0 || tb.den <= 0) {
        return AV_NOPTS_VALUE;
    }
    constexpr AVRational k90kHz{.num = 1, .den = 90000};
    const int64_t ts90k = av_rescale_q(ts, tb, k90kHz);
    if (ptsOrigin90k == AV_NOPTS_VALUE) {
        // A subtitle arriving first rebases to NOPTS (the converter drops it), never anchoring A/V.
        if (!seedOrigin) {
            return AV_NOPTS_VALUE;
        }
        ptsOrigin90k = ts90k;
    }
    return ts90k - ptsOrigin90k;
}

// ============================================================================
// === PLAYER ===
// ============================================================================

namespace {
/// Channel-layout label for a track description; empty for uncommon counts.
[[nodiscard]] auto AudioLayoutLabel(int channels) -> std::string_view {
    switch (channels) {
        case 1:
            return "Mono";
        case 2:
            return "Stereo";
        case 6:
            return "5.1";
        case 8:
            return "7.1";
        default:
            return {};
    }
}

/// cDisplayTracks label such as "ac3 5.1 (eng)"; short, as tTrackId.description is char[32].
[[nodiscard]] auto AudioTrackDescription(const cVaapiMediaSource::AudioTrackDesc &track) -> std::string {
    std::string desc = avcodec_get_name(track.info.codecId);
    if (const std::string_view layout = AudioLayoutLabel(track.srcChannels); !layout.empty()) {
        desc += std::format(" {}", layout);
    }
    if (!track.language.empty()) {
        desc += std::format(" ({})", track.language);
    }
    return desc;
}

/// Format a millisecond duration as @c h:mm:ss; zero or negative renders as @c 0:00:00.
[[nodiscard]] auto FormatHms(int ms) -> cString {
    if (ms <= 0) {
        return "0:00:00";
    }
    const int sec = ms / 1000;
    return cString::sprintf("%d:%02d:%02d", sec / 3600, (sec / 60) % 60, sec % 60);
}

/// The file-info text: one "label: value" line per row, values in one column after the longest label (in
/// characters, not UTF-8 bytes); a row with an empty label is a blank line.
[[nodiscard]] auto FormatInfoRows(const std::vector<std::pair<std::string, std::string>> &rows) -> std::string {
    int labelWidth = 0;
    for (const auto &[label, value] : rows) {
        labelWidth = std::max(labelWidth, Utf8StrLen(label.c_str()));
    }
    std::string text;
    for (const auto &[label, value] : rows) {
        if (!label.empty()) {
            const int pad = labelWidth - Utf8StrLen(label.c_str()) + 1; // >= 1: labelWidth is the maximum
            text += label + ':';
            text.append(static_cast<size_t>(pad), ' ');
            text += value;
        }
        text += '\n';
    }
    return text;
}

/// Short UI label: "PGS" reads better than FFmpeg's "hdmv_pgs_subtitle".
[[nodiscard]] auto SubtitleCodecName(AVCodecID codecId) noexcept -> const char * {
    switch (codecId) {
        case AV_CODEC_ID_SUBRIP:
            return "SRT";
        case AV_CODEC_ID_DVB_SUBTITLE:
            return "DVB";
        case AV_CODEC_ID_HDMV_PGS_SUBTITLE:
            return "PGS";
        case AV_CODEC_ID_DVD_SUBTITLE:
            return "VobSub";
        default:
            break;
    }
    return avcodec_get_name(codecId);
}

/// cDisplaySubtitleTracks label such as "SRT (ger)"; short, as tTrackId.description is char[32].
[[nodiscard]] auto SubtitleTrackDescription(const cVaapiMediaSource::SubtitleTrackDesc &track) -> std::string {
    std::string desc = SubtitleCodecName(track.codecId);
    if (!track.language.empty()) {
        desc += std::format(" ({})", track.language);
    }
    return desc;
}
} // namespace

cVaapiPlayer::cVaapiPlayer(std::string uri, std::vector<PlaylistEntry> entries, size_t startIndex, int startMs,
                           bool isPlaylist)
    : cPlayer(pmAudioVideo), cThread("vaapivideo/mediaplayer"), currentIndex(startIndex), originIsPlaylist(isPlaylist),
      originUri(std::move(uri)), playlist(std::move(entries)), startPositionMs(startMs) {
    if (playlist.empty()) {
        esyslog("vaapivideo/mediaplayer: empty playlist");
    }
}

cVaapiPlayer::~cVaapiPlayer() noexcept {
    // The full teardown, not a bare source.reset(): ~cPlayer's Detach()->Activate(false) dispatches to the
    // empty base cPlayer::Activate, so this is the only path that runs ours. Without it
    // ClrAvailableTracks/ClearForMediaplayer never fire and mediaplayerAudioActive stays latched, wedging
    // live-TV audio.
    StopDemux();
    // Subtitle thread and overlay first, while the display is attached: the OSD teardown waits on
    // cVaapiDisplay::WaitForOsdHidden().
    if (subtitles) {
        subtitles->Shutdown();
    }
    CloseCurrentEntry();
    // Default mode here for the same reason: a film rate left on the output makes the whole VDR UI
    // sluggish. Not in CloseCurrentEntry(): a playlist advance calls that, and the next entry picks its own.
    if (auto *vaapiDev = FindPrimaryVaapiDevice(); vaapiDev != nullptr) {
        vaapiDev->ResetDisplayModeToDefault();
    }
}

// ============================================================================
// === PLAYBACK COMMANDS (called from cVaapiControl on the VDR main thread) ===
// ============================================================================

auto cVaapiPlayer::Backward() -> void { CycleTrick(false); }

auto cVaapiPlayer::Forward() -> void { CycleTrick(true); }

auto cVaapiPlayer::LeaveTrickWithoutReanchor() -> void {
    if (IsInTrickMode()) {
        EndTrick(PlayMode::Play);
    }
}

auto cVaapiPlayer::Pause() -> void {
    if (entryKind.load(std::memory_order_acquire) == MediaKind::Picture) {
        slideshowRunning.store(false, std::memory_order_release);
        return;
    }
    switch (playMode.load(std::memory_order_acquire)) {
        case PlayMode::Pause:
            Play(); // toggle, like cDvbPlayer::Pause()
            return;
        case PlayMode::Play:
            // BOTH halves: DeviceFreeze() halts the audio master clock (else resume re-anchors with a
            // stutter); the mode change parks the demux loop (else the queues fill while frozen).
            playMode.store(PlayMode::Pause, std::memory_order_release);
            DeviceFreeze();
            return;
        case PlayMode::Fast:
        case PlayMode::Slow:
            ExitTrick(true);
            return;
    }
}

auto cVaapiPlayer::Play() -> void {
    if (entryKind.load(std::memory_order_acquire) == MediaKind::Picture) {
        slideshowRunning.store(true, std::memory_order_release);
        WakeDemux();
        return;
    }
    switch (playMode.load(std::memory_order_acquire)) {
        case PlayMode::Play:
            return;
        case PlayMode::Pause:
            // BOTH halves: DevicePlay() restarts the audio master clock; the mode change un-parks the
            // demux loop (else the queues never refill). `state` stays untouched: lifecycle only.
            playMode.store(PlayMode::Play, std::memory_order_release);
            DevicePlay();
            WakeDemux();
            return;
        case PlayMode::Fast:
        case PlayMode::Slow:
            ExitTrick(false);
            return;
    }
}

auto cVaapiPlayer::RequestEntryStep(int step) -> void {
    LeaveTrickWithoutReanchor(); // AdvancePlaylist reopens the pipeline; the next entry starts at normal speed
    ArmDemuxInterrupt();
    entryStepDelta.fetch_add(step, std::memory_order_relaxed); // before the flag: Action() takes both
    entryStepPending.store(true, std::memory_order_release);
    WakeDemux();
}

auto cVaapiPlayer::RequestJump(SeekOrigin origin, int64_t deltaMs) -> void {
    {
        // One locked request: a consume between separate stores would pair the origin with another delta.
        const cMutexLock lock(&seekMutex);
        ArmDemuxInterrupt();
        seekOrigin = origin;
        seekDeltaMs = deltaMs;
        seekPending.store(true, std::memory_order_release);
    }
    WakeDemux();
}

auto cVaapiPlayer::RequestSeek(int64_t deltaMs) -> void {
    if (deltaMs == 0) {
        return;
    }
    {
        // Added, so rapid repeats sum (5x kRight in one demux cycle = +50 s), also onto a staged jump.
        // Repeat-rate shaping is VDR's RcRepeatDelay/RcRepeatDelta.
        const cMutexLock lock(&seekMutex);
        ArmDemuxInterrupt();
        seekDeltaMs += deltaMs;
        seekPending.store(true, std::memory_order_release);
    }
    WakeDemux();
}

// ============================================================================
// === PLAYBACK STATUS ===
// ============================================================================

[[nodiscard]] auto cVaapiPlayer::BuildBookmark() const -> MediaBookmark {
    // The open entry, so a folder or playlist resumes in the right track. None open (Stop during an open, a failed
    // advance): the bookmarks stay; AdvancePlaylist() already dropped the entry left.
    const size_t idx = openEntryIndex.load(std::memory_order_acquire);
    if (idx >= playlist.size()) {
        return {};
    }
    MediaBookmark bm{.positionMs = 0, .uri = NormalizeBookmarkUri(playlist.at(idx).uri)};
    const MediaKind kind = entryKind.load(std::memory_order_acquire);
    if (bm.uri.empty() || HasUrlScheme(bm.uri) || IsFinished() || kind == MediaKind::Picture) {
        return bm;
    }
    // Cached atomics, not sourceMutex: a demux thread parked in a stalled network read could hold it
    // and delay the stop for seconds.
    const int durationMs = cachedDurationMs.load(std::memory_order_acquire);
    if (durationMs <= 0) {
        return bm; // no entry open, or live/unseekable
    }
    if (IsSingleSong(durationMs)) {
        return bm; // a song starts over
    }
    bm.positionMs = GetCurrentPositionMs();
    return bm;
}

[[nodiscard]] auto cVaapiPlayer::GetCurrentEntryUri() const -> const std::string & {
    const size_t idx = currentIndex.load(std::memory_order_acquire);
    return idx < playlist.size() ? playlist.at(idx).uri : originUri;
}

[[nodiscard]] auto cVaapiPlayer::GetInfoText() const -> std::string {
    const cMutexLock lock(&entryInfoMutex);
    return entryInfoText;
}

[[nodiscard]] auto cVaapiPlayer::GetTitle() const -> std::string {
    {
        const cMutexLock lock(&entryInfoMutex);
        if (!entryTitle.empty()) {
            return entryTitle;
        }
    }
    const size_t idx = currentIndex.load(std::memory_order_relaxed);
    return (idx < playlist.size()) ? playlist.at(idx).title : std::string{};
}

// ============================================================================
// === cPlayer OVERRIDES (public) ===
// ============================================================================

[[nodiscard]] auto cVaapiPlayer::FramesPerSecond() -> double {
    // Lock-free (cached at open), like GetIndex.
    const double fps = cachedVideoFps.load(std::memory_order_acquire);
    return fps > 0.0 ? fps : cPlayer::FramesPerSecond();
}

[[nodiscard]] auto cVaapiPlayer::GetIndex(int &Current, int &Total, bool /*SnapToIFrame*/) -> bool {
    Current = 0;
    Total = 0;
    if (entryKind.load(std::memory_order_acquire) == MediaKind::Picture) {
        const auto [number, count] = GetPlaylistPosition();
        Current = static_cast<int>(std::min<size_t>(number, std::numeric_limits<int>::max()));
        Total = static_cast<int>(std::min<size_t>(count, std::numeric_limits<int>::max()));
        return true;
    }
    // Lock-free: the demux thread may hold sourceMutex across a blocking network read, and taking it on
    // every replay-bar refresh would freeze the main loop until the read times out.
    const int durationMs = cachedDurationMs.load(std::memory_order_acquire);
    if (durationMs < 0) {
        return false; // no entry open
    }
    Total = durationMs;
    // Not GetSTC() directly: the seek-target fallback keeps the bar off 0 during a seek burst.
    Current = GetCurrentPositionMs();
    return true;
}

[[nodiscard]] auto cVaapiPlayer::GetReplayMode(bool &Play, bool &Forward, int &Speed) -> bool {
    // As cDvbPlayer::GetReplayMode(): Speed -1 = normal play/pause, 0 = single-speed trick, >0 = the
    // multi-speed notch. Slow motion reports Play=false, for the "1|>" style symbols.
    if (entryKind.load(std::memory_order_acquire) == MediaKind::Picture) {
        Play = slideshowRunning.load(std::memory_order_acquire); // a running slideshow plays, a held picture pauses
        Forward = true;
        Speed = -1;
        return true;
    }
    const PlayMode mode = playMode.load(std::memory_order_acquire);
    const bool trick = mode == PlayMode::Fast || mode == PlayMode::Slow;
    Play = mode == PlayMode::Play || mode == PlayMode::Fast;
    Forward = !trick || trickForward.load(std::memory_order_acquire);
    Speed = -1;
    if (trick) {
        Speed =
            Setup.MultiSpeedMode != 0 ? std::abs(trickSpeedIdx.load(std::memory_order_acquire) - VDR_NORMAL_SPEED) : 0;
    }
    return true;
}

auto cVaapiPlayer::SetAudioTrack(eTrackType Type, const tTrackId * /*TrackId*/) -> void {
    // Must NOT take sourceMutex (the demux thread may hold it): atomics + pause wake only, like RequestSeek().
    // All tracks register as ttAudio, so the range check on Type - ttAudioFirst also rejects a non-audio Type.
    const int idx = static_cast<int>(Type) - static_cast<int>(ttAudioFirst);
    if (idx < 0 || idx >= audioSwitch.trackCount.load(std::memory_order_acquire)) {
        return;
    }
    // menuIndex is the latest request, not the playing track: A -> B -> A before B was served must stage A.
    if (audioSwitch.menuIndex.exchange(idx, std::memory_order_acq_rel) == idx) {
        return; // initial set / re-select of the active track: nothing to do
    }
    LeaveTrickWithoutReanchor(); // PerformAudioSwitch re-anchors itself; run it in normal play
    ArmDemuxInterrupt();
    audioSwitch.targetIdx.store(idx, std::memory_order_release);
    audioSwitch.pending.store(true, std::memory_order_release);
    WakeDemux();
}

auto cVaapiPlayer::SetSubtitleTrack(eTrackType Type, const tTrackId * /*TrackId*/) -> void {
    // Atomics + pause wake only (no sourceMutex), like SetAudioTrack(). ttNone disables subtitles.
    int idx = -1;
    if (Type != ttNone) {
        // The range check also rejects a non-subtitle Type (cf. SetAudioTrack).
        idx = static_cast<int>(Type) - static_cast<int>(ttSubtitleFirst);
        if (idx < 0 || idx >= subtitleSwitch.trackCount.load(std::memory_order_acquire)) {
            return;
        }
    }
    // Skip VDR's redundant re-selections (EnsureSubtitleTrack, chooser re-apply): each would re-arm
    // ioInterrupt and abort the demux read again, starving audio/video and stalling the clock until a seek.
    // exchange() collapses concurrent callers into one request per index.
    if (subtitleSwitch.menuIndex.exchange(idx, std::memory_order_acq_rel) == idx) {
        return;
    }
    ArmDemuxInterrupt();
    subtitleSwitch.targetIdx.store(idx, std::memory_order_release);
    subtitleSwitch.pending.store(true, std::memory_order_release);
    WakeDemux();
}

// ============================================================================
// === cPlayer OVERRIDES (protected) ===
// ============================================================================

auto cVaapiPlayer::Activate(bool On) -> void {
    // On: the demux thread opens the first entry, as a slow URL or a row of broken entries would stall VDR's main
    // loop here; Stopped makes cVaapiControl exit via IsFinished(). Off: the dtor's idempotent shutdown.
    if (On) {
        demuxRunning.store(true, std::memory_order_release);
        if (!Start()) [[unlikely]] {
            demuxRunning.store(false, std::memory_order_release);
            state.store(State::Stopped, std::memory_order_release);
        }
    } else {
        StopDemux();
        if (subtitles) {
            subtitles->Shutdown(); // stop subtitle thread + free overlay while display is still attached
        }
        CloseCurrentEntry();
        // The mode restore that counts is in ~cVaapiPlayer: VDR reaches Activate(false) through ~cPlayer,
        // where this override no longer dispatches. Kept (idempotent) for a cDevice detach while the
        // player is alive.
        if (auto *vaapiDev = FindPrimaryVaapiDevice(); vaapiDev != nullptr) {
            vaapiDev->ResetDisplayModeToDefault();
        }
        state.store(State::Stopped, std::memory_order_release);
    }
}

// ============================================================================
// === cThread OVERRIDES ===
// ============================================================================

auto cVaapiPlayer::Action() -> void {
    RunDemux();
    // Last: StopDemux() waits for it before the teardown frees what the loop uses.
    demuxRunning.store(false, std::memory_order_release);
}

// ============================================================================
// === DEMUX LOOP ===
// ============================================================================

auto cVaapiPlayer::RunDemux() -> void {
    const std::unique_ptr<AVPacket, FreeAVPacket> packet{av_packet_alloc()};
    if (!packet) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: av_packet_alloc failed -- stopping");
        state.store(State::Stopped, std::memory_order_release);
        return;
    }

    const size_t first = currentIndex.load(std::memory_order_acquire);
    if (!OpenPlayableEntry(first, +1)) {
        if (!stopping.load(std::memory_order_acquire)) {
            esyslog("vaapivideo/mediaplayer: no playlist entry could be opened");
        }
        state.store(State::Stopped, std::memory_order_release);
        return;
    }
    if (currentIndex.load(std::memory_order_acquire) != first) {
        startPositionMs = 0; // the resume position belongs to the entry that failed
    }
    ApplyStartPosition(); // before the first packet is read
    openEntryIndex.store(currentIndex.load(std::memory_order_acquire), std::memory_order_release);

    // packetPending holds a read packet across iterations while the device refuses it (a full queue): the
    // cursor has moved past it, so dropping it would leave a gap in the stream.
    MediaPacketStream packetStream{MediaPacketStream::Video};
    bool packetPending = false;

    // Each iteration: service staged commands -> park while paused -> honor device backpressure -> read
    // and dispatch one packet (or one reverse trick step). EOF advances the playlist; EAGAIN sleeps.
    while (!stopping.load(std::memory_order_acquire)) {
        // -- seek ----------------------------------------------------------------
        if (seekPending.load(std::memory_order_acquire)) {
            SeekOrigin origin = SeekOrigin::Current;
            int64_t deltaMs = 0;
            {
                const cMutexLock lock(&seekMutex);
                // Latched, so the interrupt is done; cleared first, as av_seek_frame() polls the same callback and
                // would abort. A newer request re-arms it.
                ioInterrupt.store(false, std::memory_order_release);
                origin = std::exchange(seekOrigin, SeekOrigin::Current);
                deltaMs = std::exchange(seekDeltaMs, 0);
                seekPending.store(false, std::memory_order_release);
            }
            if (origin != SeekOrigin::Current || deltaMs != 0) { // +x and -x before a consume cancel out
                // A held pre-seek AU after the flush would push an old-PTS frame through the new GOP and
                // trigger stale-jitter / catch-up cycles. A failed seek moved nothing: the AU stays next.
                const bool moved = PerformSeek(origin, deltaMs);
                if (moved && packetPending) {
                    av_packet_unref(packet.get());
                    packetPending = false;
                }
            }
        }

        // -- trick transition ----------------------------------------------------
        // Before the pause branch, so an exit-to-pause still re-anchors while parked.
        if (const TrickCommand cmd = trickCommand.exchange(TrickCommand::None, std::memory_order_acq_rel);
            cmd != TrickCommand::None) {
            ioInterrupt.store(false, std::memory_order_release); // same rationale as the seek branch
            if (packetPending) { // a held packet belongs to the previous feed mode; the transition flushes
                av_packet_unref(packet.get());
                packetPending = false;
            }
            PerformTrickTransition(cmd);
        }

        // -- audio track switch --------------------------------------------------
        // Before the pause branch so a frozen player still switches (then plays the new track on resume).
        if (audioSwitch.pending.exchange(false, std::memory_order_acq_rel)) {
            ioInterrupt.store(false, std::memory_order_release); // av_seek_frame shares the callback
            if (const int target = audioSwitch.targetIdx.exchange(-1, std::memory_order_relaxed); target >= 0) {
                // A switch flushed, so the held packet is stale; a no-op switch keeps it.
                if (PerformAudioSwitch(target) && packetPending) {
                    av_packet_unref(packet.get());
                    packetPending = false;
                }
                RefreshInfoText();
            }
        }

        // -- subtitle track switch ----------------------------------------------
        // Before the pause branch too. The pending flag gates the target read: -1 (off) is a valid target.
        if (subtitleSwitch.pending.exchange(false, std::memory_order_acq_rel)) {
            // Clear the interrupt or the next read aborts; the held packet stays valid (no flush here).
            ioInterrupt.store(false, std::memory_order_release);
            PerformSubtitleSwitch(subtitleSwitch.targetIdx.load(std::memory_order_acquire));
            RefreshInfoText();
        }

        // -- next ----------------------------------------------------------------
        if (entryStepPending.exchange(false, std::memory_order_acq_rel)) {
            // As for the seek: the next entry's open polls the same callback.
            ioInterrupt.store(false, std::memory_order_release);
            // Presses that cancel out (Next, then Prev) leave the entry playing, its held packet included.
            if (const int step = entryStepDelta.exchange(0, std::memory_order_relaxed); step != 0) {
                if (packetPending) { // the old entry's
                    av_packet_unref(packet.get());
                    packetPending = false;
                }
                AdvancePlaylist(step);
                if (state.load(std::memory_order_acquire) == State::Eof) {
                    break;
                }
            }
        }

        // -- still: a picture, or an audio entry's now-playing screen ---------------
        if (stillPending.exchange(false, std::memory_order_acq_rel) && !ShowEntryStill()) {
            if (stopping.load(std::memory_order_acquire)) {
                break;
            }
            if (ioInterrupt.load(std::memory_order_acquire) || entryStepPending.load(std::memory_order_acquire)) {
                // A key aborted it, the picture is fine: load it again after the key, unless the key steps away.
                stillPending.store(true, std::memory_order_release);
            } else {
                // Unreadable: skipped in the direction of travel; nothing lies before the first entry.
                AdvancePlaylist(currentIndex.load(std::memory_order_acquire) == 0 ? +1 : lastStepDirection);
                if (state.load(std::memory_order_acquire) == State::Eof) {
                    break;
                }
            }
            continue;
        }

        // -- picture: held until a key or the slideshow steps on --------------------
        if (entryKind.load(std::memory_order_acquire) == MediaKind::Picture) {
            const bool slideshowOn = slideshowRunning.load(std::memory_order_acquire);
            if (slideshowOn != slideshowSeen) {
                slideshowSeen = slideshowOn;
                slideTimer.Set(MEDIAPLAYER_SLIDESHOW_INTERVAL_MS); // a started slideshow shows this one first
            }
            if (slideshowOn && slideTimer.TimedOut()) {
                AdvancePlaylist(+1);
                if (state.load(std::memory_order_acquire) == State::Eof) {
                    break;
                }
                continue;
            }
            const cMutexLock lock(&pauseMutex);
            if (!stopping.load(std::memory_order_acquire) && !entryStepPending.load(std::memory_order_acquire) &&
                slideshowRunning.load(std::memory_order_acquire) == slideshowSeen) {
                pauseCondition.TimedWait(pauseMutex, MEDIAPLAYER_DEMUX_PAUSE_WAKEUP_MS);
            }
            continue;
        }

        // -- pause ---------------------------------------------------------------
        if (playMode.load(std::memory_order_acquire) == PlayMode::Pause) {
            const cMutexLock lock(&pauseMutex);
            if (playMode.load(std::memory_order_acquire) == PlayMode::Pause &&
                !stopping.load(std::memory_order_acquire) && !seekPending.load(std::memory_order_acquire) &&
                trickCommand.load(std::memory_order_acquire) == TrickCommand::None &&
                !entryStepPending.load(std::memory_order_acquire) &&
                !audioSwitch.pending.load(std::memory_order_acquire) &&
                !subtitleSwitch.pending.load(std::memory_order_acquire)) {
                pauseCondition.TimedWait(pauseMutex, MEDIAPLAYER_DEMUX_PAUSE_WAKEUP_MS);
            }
            continue;
        }

        // -- backpressure ---------------------------------------------------------
        auto *vaapiDev = FindPrimaryVaapiDevice();
        if (vaapiDev == nullptr) [[unlikely]] {
            cCondWait::SleepMs(MEDIAPLAYER_DEMUX_IDLE_SLEEP_MS);
            continue;
        }
        // Feed-mode snapshot: trick modes replace the audio-clock-paced pump.
        const PlayMode mode = playMode.load(std::memory_order_acquire);
        const bool trickActive = mode == PlayMode::Fast || mode == PlayMode::Slow;

        // An Enter* command landing between the consume point above and this snapshot leaves the mode's
        // feed state (reverse step targets, aligned cursor) uninitialized: let the loop top take it first.
        if (trickActive && trickCommand.load(std::memory_order_acquire) != TrickCommand::None) {
            continue;
        }

        // -- reverse trick feed: one keyframe step per iteration -------------------
        if (trickActive && !trickForward.load(std::memory_order_acquire)) {
            if (packetPending) { // left over from another feed mode; reverse re-reads after seeking
                av_packet_unref(packet.get());
                packetPending = false;
            }
            // Gate BEFORE reading: the trick queue is 1 deep and drops overflow.
            if (!vaapiDev->IsMediaplayerTrickReady()) {
                cCondWait::SleepMs(MEDIAPLAYER_BACKPRESSURE_SLEEP_MS);
                continue;
            }
            if (!PerformReverseStep(vaapiDev, packet.get())) {
                cCondWait::SleepMs(MEDIAPLAYER_DEMUX_IDLE_SLEEP_MS);
            }
            continue;
        }

        // Backpressure gates NEW reads only: a held packet has already advanced the cursor, and gating its
        // retry could block a held audio packet on the very condition submitting it would clear (the
        // SubmitAudioPacket highwater refusal is its pacing signal). Trick modes skip this gate, which
        // measures the normal-replay queues, and pace on IsMediaplayerTrickReady() at the submit instead.
        if (!packetPending && !trickActive && vaapiDev->IsMediaplayerBackpressured()) {
            cCondWait::SleepMs(MEDIAPLAYER_BACKPRESSURE_SLEEP_MS);
            continue;
        }

        // -- read and dispatch one packet in demux order --------------------------
        // AdvancePlaylist() locks sourceMutex itself and can block on container I/O, so it runs past the
        // lock scope (invariant 1).
        bool didWork = false;
        bool advanceAfterUnlock = false;
        if (!packetPending) {
            // -- real-time pacing ------------------------------------------------
            // See MEDIAPLAYER_LOOKAHEAD_MAX_90K; no throttle until audio anchors (NOPTS). NEW reads only: a
            // held packet is not yet in latestAudioPts90k (set on submit), and withholding a held audio
            // packet would starve the very clock the lookahead waits on.
            if (const int64_t lookahead = GetLookahead90k(vaapiDev);
                lookahead != AV_NOPTS_VALUE && lookahead > MEDIAPLAYER_LOOKAHEAD_MAX_90K) {
                cCondWait::SleepMs(MEDIAPLAYER_BACKPRESSURE_SLEEP_MS);
                continue;
            }

            const cMutexLock lock(&sourceMutex);
            if (!source) {
                state.store(State::Eof, std::memory_order_release);
                break;
            }
            const int ret = source->ReadPacket(packet.get(), packetStream);
            if (ret == 0) {
                packetPending = true;
            } else if (ret == AVERROR_EOF) {
                advanceAfterUnlock = true;
            } else if (ret == AVERROR_EXIT) {
                break; // shutdown
            }
            // AVERROR(EAGAIN) falls through to the idle sleep below.
        }

        if (packetPending && packetStream == MediaPacketStream::Subtitle) {
            // Cues bypass the device queues and the throttles, consumed unconditionally (tiny, sparse);
            // dropped during trick, where display timing means nothing.
            if (subtitles && !trickActive) {
                subtitles->Convert(packet.get());
            }
            av_packet_unref(packet.get());
            packetPending = false;
            didWork = true;
        } else if (packetPending && trickActive && packetStream == MediaPacketStream::Audio) {
            // No audio in trick modes (nothing may play, the lookahead reference must not advance); the
            // device-side swallow is only the backstop.
            av_packet_unref(packet.get());
            packetPending = false;
            didWork = true;
        } else if (packetPending && trickActive) {
            // Forward trick video. Slow motion decodes every frame; fast-forward shows keyframes only, so
            // non-key packets pass ungated and the decoder's FF filter (the single authority, cf.
            // cVaapiDecoder::EnqueuePacket) drops them at skim speed. Paced packets wait for the 1-deep
            // trick queue.
            const bool paced = mode == PlayMode::Slow || (packet->flags & AV_PKT_FLAG_KEY) != 0;
            if (paced && !vaapiDev->IsMediaplayerTrickReady()) {
                cCondWait::SleepMs(MEDIAPLAYER_BACKPRESSURE_SLEEP_MS); // retry the held packet
            } else if (vaapiDev->SubmitVideoPacket(packet.get())) {
                av_packet_unref(packet.get());
                packetPending = false;
                didWork = true;
            }
            // !submitted: keep packetPending=true and retry, like the normal path below.
        } else if (packetPending) {
            const bool submitted = (packetStream == MediaPacketStream::Video)
                                       ? vaapiDev->SubmitVideoPacket(packet.get())
                                       : vaapiDev->SubmitAudioPacket(packet.get());
            if (submitted) {
                // AUDIO only (see latestAudioPts90k): a TS's video leads its audio by a mux offset of
                // hundreds of ms up to ~1.5 s, so a max over both streams would trip the lookahead while
                // the audio buffer is still tiny, starve the audio queue, stall the master clock and wedge
                // the post-seek drain in a re-arm freerun loop. Video-only input stays NOPTS (no throttle;
                // the jitterBuf-depth backpressure bounds it). Action() is the sole writer, so a plain
                // load/store keeps the max; PacketClock90k lets DTS-only TS audio advance it.
                if (packetStream == MediaPacketStream::Audio) {
                    if (const int64_t packetPts = PacketClock90k(packet.get()); packetPts != AV_NOPTS_VALUE) {
                        const int64_t prev = latestAudioPts90k.load(std::memory_order_relaxed);
                        if (prev == AV_NOPTS_VALUE || packetPts > prev) {
                            latestAudioPts90k.store(packetPts, std::memory_order_release);
                        }
                    }
                }
                av_packet_unref(packet.get());
                packetPending = false;
                didWork = true;
            }
            // !submitted: keep packetPending=true and retry once the device drains.
        }

        if (advanceAfterUnlock) {
            if (trickActive) {
                // Leave the trick first so the tail drain and the next entry run at normal speed
                // (dvbplayer ends fast-forward at EOF likewise).
                EndTrick(PlayMode::Play);
                dsyslog("vaapivideo/mediaplayer: trick reached EOF -- resuming play");
            }
            DrainTailAtEof();
            if (stopping.load(std::memory_order_acquire)) {
                break;
            }
            // The drain bailed on a user command: the loop top services it instead of advancing (pause
            // holds; a seek resets eofReached; the tail re-drains at the next EOF).
            if (playMode.load(std::memory_order_acquire) != PlayMode::Play ||
                trickCommand.load(std::memory_order_acquire) != TrickCommand::None ||
                seekPending.load(std::memory_order_acquire) || entryStepPending.load(std::memory_order_acquire) ||
                audioSwitch.pending.load(std::memory_order_acquire) ||
                subtitleSwitch.pending.load(std::memory_order_acquire)) {
                continue;
            }
            AdvancePlaylist(+1);
            if (state.load(std::memory_order_acquire) == State::Eof) {
                break;
            }
            continue;
        }

        if (!didWork) {
            cCondWait::SleepMs(MEDIAPLAYER_DEMUX_IDLE_SLEEP_MS);
        }
    }
}

// ============================================================================
// === PLAYLIST ENTRIES ===
// ============================================================================

auto cVaapiPlayer::AdvancePlaylist(int step) -> void {
    // Keys wait for the next entry: until it is open they would act on the one being closed (ProcessKey()).
    openEntryIndex.store(SIZE_MAX, std::memory_order_release);
    lastStepDirection = step < 0 ? -1 : +1;
    const size_t idx = currentIndex.load(std::memory_order_acquire);
    // Left, played through or skipped: a stale position would resume it when played alone.
    if (idx < playlist.size()) {
        const std::string left = NormalizeBookmarkUri(playlist.at(idx).uri);
        DropBookmarks([&left](const MediaBookmark &bm) -> bool { return bm.uri == left; });
    }
    // Release buffers and sockets now, not when the control destructs.
    CloseCurrentEntry();
    // A new entry starts playing: a pause belonged to the entry left.
    if (playMode.load(std::memory_order_acquire) == PlayMode::Pause) {
        playMode.store(PlayMode::Play, std::memory_order_release);
        DevicePlay();
    }
    const auto distance = static_cast<size_t>(std::abs(step));
    size_t target = idx + distance;
    if (step < 0) {
        target = distance > idx ? 0 : idx - distance;
    }
    if (target >= playlist.size() || !OpenPlayableEntry(target, lastStepDirection)) {
        state.store(State::Eof, std::memory_order_release);
        isyslog("vaapivideo/mediaplayer: playlist exhausted");
        return;
    }
    openEntryIndex.store(currentIndex.load(std::memory_order_acquire), std::memory_order_release);
}

auto cVaapiPlayer::ApplyStartPosition() -> void {
    const int targetMs = std::exchange(startPositionMs, 0); // first entry only; playlist advance stays fresh
    if (targetMs <= 0) {
        return;
    }
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return;
    }
    // Live/unseekable, within SeekToMs's 1 s tail margin, or a song (stopped once inside its album): start from 0.
    const int totalMs = source->GetDurationMs();
    if (totalMs <= 0 || targetMs >= totalMs - 1000 || IsSingleSong(totalMs)) {
        return;
    }
    // A bare container seek: nothing submitted yet, so no FlushForSeek. Seek() arms the audio discard, so
    // the clock anchors at the target, not the earlier keyframe.
    if (!source->Seek(static_cast<int64_t>(targetMs) * PTS_TICKS_PER_MS)) {
        isyslog("vaapivideo/mediaplayer: failed to seek to the bookmark at %dms -- starting from the beginning",
                targetMs);
        return;
    }
    pendingSeekTargetMs.store(targetMs, std::memory_order_release); // read until GetSTC() anchors
    isyslog("vaapivideo/mediaplayer: resuming at %dms from the bookmark", targetMs);
}

auto cVaapiPlayer::CloseCurrentEntry() noexcept -> void {
    const cMutexLock lock(&sourceMutex);
    if (subtitles) {
        subtitles->Close(); // drop decoder + cues + hide overlay before the source goes away
    }
    if (auto *vaapiDev = FindPrimaryVaapiDevice(); vaapiDev != nullptr) {
        vaapiDev->ClrAvailableTracks(); // no stale track list into live TV
        vaapiDev->ClearForMediaplayer();
    }
    audioSwitch.menuIndex.store(-1, std::memory_order_release);
    audioSwitch.trackCount.store(0, std::memory_order_release);
    subtitleSwitch.trackCount.store(0, std::memory_order_release);
    subtitleSwitch.menuIndex.store(-1, std::memory_order_release);
    cachedDurationMs.store(-1, std::memory_order_release); // -1 = no entry open (GetIndex reports false)
    cachedVideoFps.store(0.0, std::memory_order_release);
    {
        const cMutexLock infoLock(&entryInfoMutex);
        entryInfoText.clear();
        entryTitle.clear(); // while the next entry opens, GetTitle() gives its label, not this entry's tags
    }
    source.reset();
    pictureInput.reset();
}

auto cVaapiPlayer::DrainTailAtEof() -> void {
    auto *vaapiDev = FindPrimaryVaapiDevice();
    if (vaapiDev == nullptr) {
        return;
    }
    // Bail the instant the user wants something else. Pause matters most: it stops the presenter, depth
    // freezes, and the stall check would advance the playlist behind the user's back; instead Action()'s
    // pause branch holds and the drain resumes at the EOF re-detected on Play. Any non-Play mode or
    // staged trick transition aborts likewise.
    const auto aborted = [this]() noexcept -> bool {
        return stopping.load(std::memory_order_acquire) || playMode.load(std::memory_order_acquire) != PlayMode::Play ||
               trickCommand.load(std::memory_order_acquire) != TrickCommand::None ||
               seekPending.load(std::memory_order_acquire) || entryStepPending.load(std::memory_order_acquire) ||
               audioSwitch.pending.load(std::memory_order_acquire) ||
               subtitleSwitch.pending.load(std::memory_order_acquire);
    };
    // Wait for depthFn to reach 0, bailing on a user command, the timeout or a stall: a real-time presenter
    // advances every frame, so no decrease within STALL_MS means a wedged pipeline.
    const auto drainUntilEmpty = [&](auto &&depthFn) noexcept -> void {
        const cTimeMs cap(MEDIAPLAYER_EOF_DRAIN_TIMEOUT_MS);
        cTimeMs sinceProgress;
        size_t lastDepth = SIZE_MAX;
        while (true) {
            const size_t depth = depthFn();
            if (depth == 0) {
                return;
            }
            // Reset on ANY drop from the last reading, not a lifetime low: the codec drain can RAISE depth
            // (tail flushed into the reserve), and a lifetime low would see the drain after it as a stall.
            if (depth < lastDepth) {
                sinceProgress.Set();
            }
            lastDepth = depth;
            if (aborted() || cap.TimedOut() ||
                sinceProgress.Elapsed() > static_cast<uint64_t>(MEDIAPLAYER_EOF_DRAIN_STALL_MS)) {
                return;
            }
            cCondWait::SleepMs(MEDIAPLAYER_BACKPRESSURE_SLEEP_MS);
        }
    };

    // Flush the reorder tail into the reserve (the decode thread defers that until its queue is empty),
    // then drain everything to the screen at real-time pace.
    const cTimeMs start;
    tsyslog("vaapivideo/mediaplayer: EOS tail drain requested -- depth=%zu", vaapiDev->GetPendingPlayoutDepth());
    vaapiDev->RequestEosDrain();
    drainUntilEmpty([vaapiDev]() noexcept -> size_t { return vaapiDev->GetPendingPlayoutDepth(); });
    const size_t left = vaapiDev->GetPendingPlayoutDepth();
    dsyslog("vaapivideo/mediaplayer: EOS tail %s after %llums%s", left == 0 ? "drained" : "drain abandoned",
            static_cast<unsigned long long>(start.Elapsed()),
            left == 0 ? "" : (aborted() ? " -- user command" : " -- stalled"));
}

[[nodiscard]] auto cVaapiPlayer::IsSingleSong(int durationMs) const noexcept -> bool {
    return playlist.size() <= 1 && !originIsPlaylist && entryKind.load(std::memory_order_acquire) == MediaKind::Audio &&
           durationMs < MEDIAPLAYER_AUDIO_RESUME_DURATION_MIN_MS;
}

[[nodiscard]] auto cVaapiPlayer::OpenCurrentEntry() -> bool {
    const size_t idx = currentIndex.load(std::memory_order_relaxed);
    if (idx >= playlist.size()) {
        return false;
    }
    // `vaapiDev`, not `device`: that would shadow cPlayer::device (-Wshadow).
    auto *vaapiDev = FindPrimaryVaapiDevice();
    if (vaapiDev == nullptr) {
        esyslog("vaapivideo/mediaplayer: cannot play -- the primary device is not vaapivideo");
        return false;
    }
    const PlaylistEntry &entry = playlist.at(idx);
    if (IsNamedPipe(entry.uri)) {
        esyslog("vaapivideo/mediaplayer: cannot play '%s' -- a named pipe", entry.uri.c_str());
        return false;
    }
    // UNLOCKED up to the publish below: avformat_open_input can block for seconds on a URL and would stall
    // every main-thread reader. Safe, as only the demux thread opens or replaces the source.
    std::unique_ptr<cVaapiMediaSource> nextSource;
    if (!IsPictureUri(entry.uri)) {
        nextSource = std::make_unique<cVaapiMediaSource>(&stopping, &ioInterrupt);
        if (!nextSource->Open(entry.uri)) {
            return false;
        }
    }
    if (!nextSource || nextSource->IsPicture()) {
        // ShowEntryStill() decodes it, from the probed input if there is one, so a URL is fetched once. A still
        // needs no display mode of its own.
        pictureInput = std::move(nextSource);
        vaapiDev->ResetDisplayModeToDefault();
        const cMutexLock lock(&sourceMutex);
        cachedDurationMs.store(0, std::memory_order_release);
        cachedVideoFps.store(0.0, std::memory_order_release);
        latestAudioPts90k.store(AV_NOPTS_VALUE, std::memory_order_release);
        pendingSeekTargetMs.store(-1, std::memory_order_release);
        {
            const cMutexLock infoLock(&entryInfoMutex);
            entryTitle = entry.title;
            pictureSource.clear();
        }
        entryKind.store(MediaKind::Picture, std::memory_order_release);
        stillPending.store(true, std::memory_order_release);
        RefreshInfoText();
        entrySerial.fetch_add(1, std::memory_order_acq_rel);
        return true;
    }
    const bool hasVideo = nextSource->HasVideo();
    // Proactive display-mode match: the container carries the authoritative frame rate and coded size, so
    // unlike live TV no decoded frame or stability gate is needed. CloseCurrentEntry() has drained the
    // pipeline, so a modeset lands in an idle window. Requested below, once the codecs have opened.
    StreamModeRequest modeRequest{};
    if (const auto &videoInfo = nextSource->GetVideoInfo();
        videoInfo.codedWidth > 0 && videoInfo.codedHeight > 0 && videoInfo.fpsNum > 0 && videoInfo.fpsDen > 0) {
        // Field rate for interlaced content (the deinterlacer emits 2 frames per coded frame: 1080i25 asks
        // for 50 Hz). Round-half-up like the filter chain: its post-build republish must land on the same
        // millihertz, or the stability gate sees a second format. The upper bound guards the cast against
        // a malformed container's absurd r_frame_rate.
        const int64_t rateNum = static_cast<int64_t>(videoInfo.fpsNum) * 1000 * (videoInfo.streamInterlaced ? 2 : 1);
        const int64_t rateMilliHz = (rateNum + (videoInfo.fpsDen / 2)) / videoInfo.fpsDen;
        if (rateMilliHz > 0 && std::in_range<uint32_t>(rateMilliHz)) {
            modeRequest = {.height = static_cast<uint32_t>(videoInfo.codedHeight),
                           .rateMilliHz = static_cast<uint32_t>(rateMilliHz),
                           .width = static_cast<uint32_t>(videoInfo.codedWidth)};
        }
    }
    if (!vaapiDev->OpenForMediaplayer(nextSource->GetVideoInfo(), nextSource->GetAudioInfo())) {
        vaapiDev->ClearForMediaplayer();
        return false;
    }
    // Only once the entry is known to be playable (the failure path above restores nothing, so the panel
    // would be stranded on an unplayable entry's rate), yet ahead of every frame, so it lands before playback.
    // An audio file's still needs no mode of its own: back to the default one after a film.
    if (modeRequest.IsValid()) {
        vaapiDev->EvaluateDisplayMode(modeRequest, PlaybackSource::Mediaplayer, /*immediate=*/true);
    } else if (!hasVideo) {
        vaapiDev->ResetDisplayModeToDefault();
    }
    // "Artist - Title" for audio from its tags; a video keeps its playlist label.
    std::string title = entry.title;
    if (const auto &tags = nextSource->GetTags(); !hasVideo && !tags.title.empty()) {
        title = tags.artist.empty() ? tags.title : std::format("{} - {}", tags.artist, tags.title);
    }
    // Publish + per-entry resets under the lock: readers see the old source or the complete new one.
    const cMutexLock lock(&sourceMutex);
    source = std::move(nextSource);
    {
        const cMutexLock infoLock(&entryInfoMutex);
        entryTitle = std::move(title);
        pictureSource.clear();
    }
    entryKind.store(hasVideo ? MediaKind::Video : MediaKind::Audio, std::memory_order_release);
    stillPending.store(!hasVideo, std::memory_order_release);
    entrySerial.fetch_add(1, std::memory_order_acq_rel);
    cachedDurationMs.store(source->GetDurationMs(), std::memory_order_release);
    cachedVideoFps.store(source->GetVideoFps(), std::memory_order_release);
    // New entry, new PTS timeline: no throttle high-water mark or seek-target fallback carries over.
    latestAudioPts90k.store(AV_NOPTS_VALUE, std::memory_order_release);
    pendingSeekTargetMs.store(-1, std::memory_order_release);
    // A switch request left from the previous entry is void.
    audioSwitch.pending.store(false, std::memory_order_release);
    audioSwitch.targetIdx.store(-1, std::memory_order_release);
    RegisterAudioTracks();
    // One converter per player, created on the first entry; each entry starts with subtitles off.
    if (!subtitles) {
        subtitles = std::make_unique<cSubtitleConverter>(vaapiDev);
    } else {
        subtitles->Close();
    }
    subtitleSwitch.pending.store(false, std::memory_order_release);
    subtitleSwitch.targetIdx.store(-1, std::memory_order_release);
    RegisterSubtitleTracks();
    RefreshInfoText();
    playbackStarted.store(true, std::memory_order_release);
    return true;
}

[[nodiscard]] auto cVaapiPlayer::OpenPlayableEntry(size_t index, int step) -> bool {
    while (index < playlist.size() && !stopping.load(std::memory_order_acquire)) {
        currentIndex.store(index, std::memory_order_release);
        if (OpenCurrentEntry()) {
            return true;
        }
        if (ioInterrupt.exchange(false, std::memory_order_acq_rel)) {
            // A key aborted the open, the entry is fine: go where Next/Prev points, else open it again.
            if (entryStepPending.exchange(false, std::memory_order_acq_rel)) {
                if (const int requested = entryStepDelta.exchange(0, std::memory_order_relaxed); requested != 0) {
                    const auto distance = static_cast<size_t>(std::abs(requested));
                    index = requested < 0 ? index - std::min(distance, index) : index + distance;
                    step = requested < 0 ? -1 : +1;
                    lastStepDirection = step;
                }
            }
            continue;
        }
        esyslog("vaapivideo/mediaplayer: cannot play '%s' -- skipping", playlist.at(index).uri.c_str());
        if (step < 0 && index == 0) {
            step = +1;                // nothing before the first entry
            lastStepDirection = step; // else a picture failing later would turn back here
        }
        index = step < 0 ? index - 1 : index + 1;
    }
    return false;
}

// ============================================================================
// === ENTRY INFO ===
// ============================================================================

[[nodiscard]] auto cVaapiPlayer::FormatInfoText() const -> std::string {
    const MediaKind kind = entryKind.load(std::memory_order_acquire);
    if (!source && kind != MediaKind::Picture) {
        return {};
    }
    const size_t idx = currentIndex.load(std::memory_order_relaxed);

    // Rows first: the value column follows the longest translated label. An empty row is a blank line.
    std::vector<std::pair<std::string, std::string>> rows;
    if (idx < playlist.size()) {
        rows.emplace_back(tr("Title"), kind == MediaKind::Audio ? GetTitle() : playlist.at(idx).title);
        rows.emplace_back("URI", playlist.at(idx).uri);
        rows.emplace_back();
    }
    if (kind == MediaKind::Picture) {
        {
            const cMutexLock infoLock(&entryInfoMutex);
            rows.emplace_back(tr("Picture"), pictureSource);
        }
        if (playlist.size() > 1) {
            rows.emplace_back(tr("Playlist"), std::format("{}/{}", idx + 1, playlist.size()));
        }
        return FormatInfoRows(rows);
    }
    if (kind == MediaKind::Audio) {
        const auto &tags = source->GetTags();
        if (!tags.artist.empty()) {
            rows.emplace_back(tr("Artist"), tags.artist);
        }
        if (!tags.album.empty()) {
            rows.emplace_back(tr("Album"), tags.album);
        }
    }
    rows.emplace_back(tr("Duration"), *FormatHms(source->GetDurationMs()));
    if (kind == MediaKind::Video) {
        const auto [w, h] = source->GetVideoCodedSize();
        const auto &v = source->GetVideoInfo();
        const double fps = source->GetVideoFps();
        std::string video = std::format("{} {}x{}", avcodec_get_name(v.codecId), w, h);
        if (fps > 0.0) {
            video += std::format(" @ {:.3f} fps", fps);
        }
        rows.emplace_back(tr("Video"), std::move(video));
    }
    const auto &tracks = source->GetAudioTracks();
    const int current = source->GetCurrentAudioTrack();
    if (tracks.empty()) {
        // TRANSLATORS: value of the file-info "Audio" row for a file without audio tracks (shown in parentheses)
        const char *const noTracks = trNOOP("none");
        rows.emplace_back(tr("Audio"), std::format("({})", TrLabel(noTracks)));
    }
    for (size_t i = 0; i < tracks.size(); ++i) {
        const auto &track = tracks.at(i);
        const std::string_view layout = AudioLayoutLabel(track.srcChannels);
        const std::string channels = layout.empty() ? std::format("{} ch", track.srcChannels) : std::string{layout};
        const std::string lang = track.language.empty() ? std::string{} : std::format(" [{}]", track.language);
        // A leading "* " marks the active track; "  " keeps the others column-aligned.
        rows.emplace_back(std::format("{} {}", tr("Audio"), i + 1),
                          std::format("{}{} {} Hz {}{}", std::cmp_equal(i, current) ? "* " : "  ",
                                      avcodec_get_name(track.info.codecId), track.info.sampleRate, channels, lang));
    }
    const auto &subtitleTracks = source->GetSubtitleTracks();
    const int currentSub = source->GetCurrentSubtitleTrack();
    for (size_t i = 0; i < subtitleTracks.size(); ++i) {
        const auto &track = subtitleTracks.at(i);
        const std::string lang = track.language.empty() ? std::string{} : std::format(" [{}]", track.language);
        rows.emplace_back(
            std::format("{} {}", tr("Subtitle"), i + 1),
            std::format("{}{}{}", std::cmp_equal(i, currentSub) ? "* " : "  ", SubtitleCodecName(track.codecId), lang));
    }
    if (playlist.size() > 1) {
        rows.emplace_back(tr("Playlist"), std::format("{}/{}", idx + 1, playlist.size()));
    }
    return FormatInfoRows(rows);
}

auto cVaapiPlayer::RefreshInfoText() -> void {
    std::string text = FormatInfoText();
    const cMutexLock lock(&entryInfoMutex);
    entryInfoText = std::move(text);
}

// ============================================================================
// === STILLS (pictures, now-playing screen) ===
// ============================================================================

[[nodiscard]] auto cVaapiPlayer::BuildNowPlayingCaption() const -> std::string {
    const size_t idx = currentIndex.load(std::memory_order_acquire);
    const auto &tags = source->GetTags();
    std::string caption = tags.title;
    if (caption.empty() && idx < playlist.size()) {
        caption = playlist.at(idx).title;
    }
    if (!tags.artist.empty() || !tags.album.empty()) {
        caption += '\n';
        caption += tags.artist;
        if (!tags.artist.empty() && !tags.album.empty()) {
            caption += " - ";
        }
        caption += tags.album;
    }
    if (playlist.size() > 1) {
        caption += std::format("\n{}/{}", idx + 1, playlist.size());
    }
    return caption;
}

[[nodiscard]] auto cVaapiPlayer::ShowEntryStill() -> bool {
    auto *vaapiDev = FindPrimaryVaapiDevice();
    const size_t idx = currentIndex.load(std::memory_order_acquire);
    if (vaapiDev == nullptr || idx >= playlist.size()) [[unlikely]] {
        return false;
    }
    const std::string &uri = playlist.at(idx).uri;
    if (entryKind.load(std::memory_order_acquire) == MediaKind::Picture) {
        // The probed input once; a retry after a key cut it short opens the URI anew.
        auto picture = pictureInput ? pictureInput->LoadPicture(uri) : LoadStillFromUri(uri, &stopping, &ioInterrupt);
        pictureInput.reset();
        // A key during the decode: the loop serves it first; a picture it steps away from is not shown.
        if (!picture || ioInterrupt.load(std::memory_order_acquire) || stopping.load(std::memory_order_acquire)) {
            return false;
        }
        {
            const cMutexLock lock(&entryInfoMutex);
            pictureSource = picture->source;
        }
        RefreshInfoText();
        (void)vaapiDev->PresentStill(std::move(picture), {});
        playbackStarted.store(true, std::memory_order_release);
        slideTimer.Set(MEDIAPLAYER_SLIDESHOW_INTERVAL_MS); // the interval counts from the picture on screen
        return true;
    }
    // An audio entry: the embedded cover first, else a cover file in the folder; the caption without either.
    cVaapiMediaSource::CoverArt art;
    std::string caption;
    {
        const cMutexLock lock(&sourceMutex);
        if (!source) {
            return true; // closed meanwhile (shutdown)
        }
        art = source->CopyCoverArt();
        caption = BuildNowPlayingCaption();
    }
    // Decoded unlocked: the main thread takes sourceMutex for the info dialog.
    std::shared_ptr<const StillImage> cover =
        art.packet ? LoadStillFromPacket(art.packet.get(), art.codecpar.get()) : nullptr;
    if (!cover) {
        if (const std::string file = FindFolderCover(uri); !file.empty()) {
            // An album's tracks share their folder cover: decoded once, again only when the file changes.
            std::error_code ec;
            const auto mtime = std::filesystem::last_write_time(file, ec);
            if (!ec && folderCover && file == folderCoverPath && mtime == folderCoverMtime) {
                cover = folderCover;
            } else {
                cover = LoadStillFromUri(file, &stopping, &ioInterrupt);
                folderCover = ec ? nullptr : cover;
                folderCoverMtime = mtime;
                folderCoverPath = file;
            }
        }
    }
    if (stopping.load(std::memory_order_acquire)) {
        return true;
    }
    if (ioInterrupt.load(std::memory_order_acquire)) {
        stillPending.store(true, std::memory_order_release); // a key cut the cover load short: again after it
        return true;
    }
    (void)vaapiDev->PresentStill(std::move(cover), std::move(caption));
    return true;
}

// ============================================================================
// === CLOCK AND SEEK ===
// ============================================================================

[[nodiscard]] auto cVaapiPlayer::GetCurrentPositionMs() const noexcept -> int {
    auto *vaapiDev = FindPrimaryVaapiDevice();
    if (vaapiDev == nullptr) {
        return 0;
    }
    if (const int64_t stc = vaapiDev->GetSTC(); stc >= 0) {
        return static_cast<int>(stc / PTS_TICKS_PER_MS);
    }
    // STC unset just after a flush: the last seek target keeps a rapid follow-up seek's base off 0.
    const int target = pendingSeekTargetMs.load(std::memory_order_acquire);
    return (target >= 0) ? target : 0;
}

[[nodiscard]] auto cVaapiPlayer::GetLookahead90k(const cVaapiDevice *vaapiDev) const noexcept -> int64_t {
    if (vaapiDev == nullptr) {
        return AV_NOPTS_VALUE;
    }
    // Meaningless outside normal play: a pause parks the demux loop, and trick modes feed no audio (a stale
    // lastAudio would deadlock the throttle).
    if (playMode.load(std::memory_order_acquire) != PlayMode::Play) {
        return AV_NOPTS_VALUE;
    }
    const int64_t audioClock = vaapiDev->GetAudioClock();
    const int64_t lastAudio = latestAudioPts90k.load(std::memory_order_acquire);
    if (audioClock == AV_NOPTS_VALUE || lastAudio == AV_NOPTS_VALUE) {
        return AV_NOPTS_VALUE;
    }
    return lastAudio - audioClock;
}

[[nodiscard]] auto cVaapiPlayer::PerformSeek(SeekOrigin origin, int64_t deltaMs) -> bool {
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return false;
    }
    int64_t baseMs = 0;
    switch (origin) {
        case SeekOrigin::Start:
            break;
        case SeekOrigin::Current:
            baseMs = GetCurrentPositionMs();
            break;
        case SeekOrigin::End:
            // SeekToMs()'s tail margin lets the entry play out into the next one.
            baseMs = source->GetDurationMs();
            if (baseMs <= 0) {
                return false; // a live entry took over since the key: no end
            }
            break;
    }
    return SeekToMs(baseMs + deltaMs);
}

[[nodiscard]] auto cVaapiPlayer::SeekToMs(int64_t targetMs) -> bool {
    // Every caller holds sourceMutex; not relocked here, so the hold stays visible at the call sites.
    if (!source) {
        return false;
    }
    auto *vaapiDev = FindPrimaryVaapiDevice();
    if (vaapiDev == nullptr) {
        return false;
    }

    const int totalMs = source->GetDurationMs();
    targetMs = std::max<int64_t>(0, targetMs);
    // 1 s tail margin: landing past the last keyframe would look like a hang.
    if (totalMs > 0 && targetMs > totalMs - 1000) {
        targetMs = std::max<int64_t>(0, totalMs - 1000);
    }
    const int64_t targetPts90k = targetMs * PTS_TICKS_PER_MS;

    // Source FIRST: on failure the device stays untouched and the old position plays on, instead of a
    // blanked frame after a wiped pipeline.
    if (!source->Seek(targetPts90k)) {
        esyslog("vaapivideo/mediaplayer: failed to seek to %lldms", static_cast<long long>(targetMs));
        return false;
    }
    // The preroll up to the target is never shown; undiscarded it burns a GOP of VPP work only to be
    // catch-up-dropped. Armed here, not in source->Seek(): the reverse stepper's keyframes sit below
    // its step targets by design.
    source->DiscardVideoPrerollBefore(targetPts90k);

    vaapiDev->FlushForSeek();
    // No stale cue lingers across the seek; new ones arrive with the post-seek packets.
    if (subtitles) {
        subtitles->Clear();
    }
    // A post-seek PTS below the old high-water mark would stall the demuxer until audio caught up to it.
    latestAudioPts90k.store(AV_NOPTS_VALUE, std::memory_order_release);
    pendingSeekTargetMs.store(static_cast<int>(targetMs), std::memory_order_release);
    dsyslog("vaapivideo/mediaplayer: seeking to %lldms -- duration=%dms", static_cast<long long>(targetMs), totalMs);
    return true;
}

// ============================================================================
// === TRICK PLAY (state machine on the VDR main thread; feed in Action) ===
// ============================================================================

auto cVaapiPlayer::AbortTrick(const char *reason) -> void {
    // Slow modes are entered from pause, fast ones from play.
    const bool toPause = playMode.load(std::memory_order_acquire) == PlayMode::Slow;
    EndTrick(toPause ? PlayMode::Pause : PlayMode::Play);
    if (toPause) {
        DeviceFreeze();
    }
    esyslog("vaapivideo/mediaplayer: %s -- leaving trick mode", reason);
}

auto cVaapiPlayer::CycleTrick(bool towardForward) -> void {
    // cDvbPlayer's Forward()/Backward() are exact mirrors; one body keeps the graph in one place. The
    // opposite direction winds down one notch (through the Speeds '1' entry into Play()/Pause()), so a
    // multi-speed scan is left via normal play, never flipped abruptly.
    const bool multiSpeed = Setup.MultiSpeedMode != 0;
    const bool sameDir = trickForward.load(std::memory_order_acquire) == towardForward;
    switch (playMode.load(std::memory_order_acquire)) {
        case PlayMode::Fast:
            if (multiSpeed) {
                StepTrickSpeed(sameDir ? +1 : -1);
                return;
            }
            if (sameDir) {
                Play(); // single-speed: the second press (or the key release) ends the scan
                return;
            }
            [[fallthrough]]; // single-speed opposite fast: restart in the pressed direction
        case PlayMode::Play:
            EnterTrick(PlayMode::Fast, towardForward, multiSpeed ? +1 : +VDR_MAX_SPEEDS);
            return;
        case PlayMode::Slow:
            if (multiSpeed) {
                StepTrickSpeed(sameDir ? -1 : +1);
                return;
            }
            if (sameDir) {
                Pause(); // single-speed: the second press ends slow motion
                return;
            }
            [[fallthrough]]; // single-speed opposite slow: restart in the pressed direction
        case PlayMode::Pause:
            EnterTrick(PlayMode::Slow, towardForward, multiSpeed ? -1 : -VDR_MAX_SPEEDS);
            return;
    }
}

auto cVaapiPlayer::EndTrick(PlayMode nextMode) -> void {
    trickForward.store(true, std::memory_order_release);
    trickSpeedIdx.store(VDR_NORMAL_SPEED, std::memory_order_release);
    playMode.store(nextMode, std::memory_order_release);
    // Safe from either thread: DevicePlay() uses only atomics and thread-safe decoder/display/audio calls.
    DevicePlay();
}

auto cVaapiPlayer::EnterTrick(PlayMode mode, bool forward, int firstStep) -> void {
    const int durationMs = cachedDurationMs.load(std::memory_order_acquire);
    if (durationMs < 0) {
        return; // no entry open
    }
    // Trick play steps video keyframes; audio and pictures have none.
    if (entryKind.load(std::memory_order_acquire) != MediaKind::Video) {
        return;
    }
    if (durationMs == 0 && (mode == PlayMode::Fast || !forward)) {
        // Fast and reverse entries purge the queues and re-anchor with a seek, which a stream without a length
        // cannot do (cDvbPlayer likewise needs its index for trick play).
        isyslog("vaapivideo/mediaplayer: trick play refused -- source has no known duration");
        return;
    }
    // Anchor FIRST: StepTrickSpeed's generation flush wipes the decoder's lastPts, leaving the demux side
    // only the audio clock (stale in trick) or 0.
    trickAnchorMs.store(GetCurrentPositionMs(), std::memory_order_release);
    trickForward.store(forward, std::memory_order_release);
    trickSpeedIdx.store(VDR_NORMAL_SPEED, std::memory_order_release);
    // Command BEFORE playMode: the demux gates its trick feed on "no pending command", so a visible mode
    // must imply a visible command (release/acquire), or a mid-iteration snapshot runs the reverse feed
    // on uninitialized step targets.
    ArmDemuxInterrupt(); // and the interrupt before the command (see ArmDemuxInterrupt())
    TrickCommand cmd = TrickCommand::EnterReverse;
    if (forward) {
        cmd = mode == PlayMode::Slow ? TrickCommand::EnterSlowForward : TrickCommand::EnterForward;
    }
    trickCommand.store(cmd, std::memory_order_release);
    playMode.store(mode, std::memory_order_release);
    // Device trick state before the wake, so SetTrickSpeed's generation flush usually precedes the feed;
    // if a fast demux takes the command earlier, the flush wipes a few fed frames, which the feed re-sends.
    // From Pause the device is still frozen, which is what makes cVaapiDevice::TrickSpeed() derive
    // isFast=false for the slow modes (Freeze-before-slow).
    StepTrickSpeed(firstStep);
    WakeDemux();
}

auto cVaapiPlayer::ExitTrick(bool toPause) -> void {
    // Anchor before DevicePlay() ends the trick (lastPts is the last shown trick frame); keep the entry
    // anchor while nothing was presented yet (position reads 0).
    if (const int pos = GetCurrentPositionMs(); pos > 0) {
        trickAnchorMs.store(pos, std::memory_order_release);
    }
    EndTrick(toPause ? PlayMode::Pause : PlayMode::Play);
    if (toPause) {
        DeviceFreeze();
    }
    ArmDemuxInterrupt(); // before the command, never after (see ArmDemuxInterrupt())
    trickCommand.store(TrickCommand::Exit, std::memory_order_release);
    WakeDemux();
    dsyslog("vaapivideo/mediaplayer: leaving trick mode -- %s", toPause ? "pause" : "play");
}

[[nodiscard]] auto cVaapiPlayer::PerformReverseStep(cVaapiDevice *vaapiDev, AVPacket *packet) -> bool {
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return false;
    }
    if (reverseTargetPts90k < 0) {
        // Ran off the file start: auto-resume normal play from 0, like cDvbPlayer's rewind.
        EndTrick(PlayMode::Play);
        (void)SeekToMs(0);
        dsyslog("vaapivideo/mediaplayer: reverse reached the start -- resuming play");
        return true;
    }
    if (!source->Seek(reverseTargetPts90k)) {
        // Container seeks don't fail transiently; a retry would loop forever at 5 ms cadence.
        AbortTrick("reverse step seek failed"); // av_seek_frame error logged by Seek()
        return true;
    }
    // Read forward to the first video keyframe the backward seek landed on.
    MediaPacketStream stream{MediaPacketStream::Video};
    while (true) {
        const int ret = source->ReadPacket(packet, stream);
        if (ret == AVERROR_EOF) {
            // A keyframe-less tail: step further back instead of spinning on EOF.
            reverseTargetPts90k -= MEDIAPLAYER_REVERSE_RETRY_STEP_90K;
            return true;
        }
        if (ret != 0) {
            return false; // EAGAIN (command interrupt) / EXIT: let the outer loop service it
        }
        if (stream == MediaPacketStream::Video && (packet->flags & AV_PKT_FLAG_KEY) != 0) {
            // Decode-only means before the origin (Seek() reset the preroll window), so no keyframe lies
            // between the origin and the target: the start is reached. Reading on would step to a keyframe
            // ahead of the position.
            if ((packet->flags & AV_PKT_FLAG_DISCARD) != 0) {
                av_packet_unref(packet);
                reverseTargetPts90k = -1;
                return true;
            }
            if (packet->pts != AV_NOPTS_VALUE) {
                break;
            }
        }
        av_packet_unref(packet); // audio / subtitles / GOP tail: reverse shows keyframes only
    }
    const int64_t keyPts = packet->pts;
    if (keyPts >= reverseShownPts90k) {
        // Coarse seek granularity landed on the keyframe already shown: force real progress.
        av_packet_unref(packet);
        reverseTargetPts90k -= MEDIAPLAYER_REVERSE_RETRY_STEP_90K;
        return true;
    }
    if (!vaapiDev->SubmitVideoPacket(packet)) {
        av_packet_unref(packet); // transient (queue raced full); the whole step is redone
        return false;
    }
    av_packet_unref(packet);
    reverseShownPts90k = keyPts;
    reverseTargetPts90k = keyPts - MEDIAPLAYER_REVERSE_EPSILON_90K;
    // Keep the replay bar honest between the (sparse) reverse presents.
    pendingSeekTargetMs.store(static_cast<int>(keyPts / PTS_TICKS_PER_MS), std::memory_order_release);
    return true;
}

auto cVaapiPlayer::PerformTrickTransition(TrickCommand cmd) -> void {
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return;
    }
    // A position read HERE could follow a trick flush that wiped the decoder's lastPts and fall back to the
    // trick-stale audio clock or 0, hence the keypress anchor. -1 (none) is never staged; the read is a
    // fallback only.
    const int anchorMs = trickAnchorMs.load(std::memory_order_acquire);
    const int posMs = anchorMs >= 0 ? anchorMs : GetCurrentPositionMs();
    // Every transition re-anchors at the shown position: exits and fast/reverse entries purge the decoded
    // reserve (clearEpoch bump in SetTrickSpeed), leaving the demux cursor that far ahead; the pre-trick
    // audio queue must never play into a trick; and the replay bar's position fallback needs re-arming.
    if (!SeekToMs(posMs)) {
        // Fast and reverse entries fail closed: their purge leaves no timeline to run on (and reverse would
        // retry a seek that cannot work). Slow entry and exits continue unmoved, the least-surprise fallback.
        if (cmd == TrickCommand::EnterForward || cmd == TrickCommand::EnterReverse) {
            AbortTrick("trick entry re-anchor seek failed");
        }
        return;
    }
    switch (cmd) {
        case TrickCommand::EnterForward:
            // No preroll discard: the keyframe at/below the position IS the start frame (the decoder's FF
            // filter drops the non-keys anyway).
            source->DiscardVideoPrerollBefore(AV_NOPTS_VALUE);
            break;
        case TrickCommand::EnterReverse:
            // The first step lands on the keyframe at/before here; each step's source->Seek() resets the
            // preroll window before any read.
            reverseTargetPts90k = static_cast<int64_t>(posMs) * PTS_TICKS_PER_MS;
            reverseShownPts90k = std::numeric_limits<int64_t>::max();
            break;
        case TrickCommand::EnterSlowForward:
            // SeekToMs's preroll window IS the slow-motion contract: trick pacing presents every decoded
            // frame, so an undiscarded preroll GOP would replay in slow motion.
        case TrickCommand::Exit:
        case TrickCommand::None:
            break;
    }
}

auto cVaapiPlayer::StepTrickSpeed(int increment) -> void {
    const int idx = trickSpeedIdx.load(std::memory_order_acquire) + increment;
    if (idx < 0 || std::cmp_greater_equal(idx, VDR_SPEEDS.size())) [[unlikely]] {
        return; // outside the table; unreachable via the key state machine
    }
    const int entry = VDR_SPEEDS.at(static_cast<size_t>(idx));
    if (entry == 0) {
        return; // sentinel: the speed saturates -- dvbplayer-style silent no-op, no device call
    }
    trickSpeedIdx.store(idx, std::memory_order_release);
    if (entry == 1) {
        // Wound back to normal: play from fast, pause from slow.
        if (playMode.load(std::memory_order_acquire) == PlayMode::Fast) {
            Play();
        } else {
            Pause();
        }
        return;
    }
    const bool forward = trickForward.load(std::memory_order_acquire);
    const bool slow = playMode.load(std::memory_order_acquire) == PlayMode::Slow;
    // As cDvbPlayer::TrickSpeed(): Mult is 1 only for slow-forward (every frame repeated 2/4/8 times);
    // the stepping modes scale the table entry by SPEED_MULT.
    const int mult = (slow && forward) ? 1 : VDR_SPEED_MULT;
    const int speed = std::min(entry > 0 ? mult / entry : -entry * mult, VDR_MAX_VIDEO_SLOWMOTION);
    dsyslog("vaapivideo/mediaplayer: trick %s %s -- notch=%d device_speed=%d", slow ? "slow" : "fast",
            forward ? "forward" : "backward", std::abs(idx - VDR_NORMAL_SPEED), speed);
    DeviceTrickSpeed(speed, forward);
}

// ============================================================================
// === TRACK SWITCHING ===
// ============================================================================

[[nodiscard]] auto cVaapiPlayer::PerformAudioSwitch(int trackIdx) -> bool {
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return false;
    }
    auto *vaapiDev = FindPrimaryVaapiDevice();
    if (vaapiDev == nullptr) {
        return false;
    }
    const int previous = source->GetCurrentAudioTrack();
    if (trackIdx == previous) {
        return false; // already active (a request that came back to it, or a duplicate)
    }
    // A failed switch gives the menu the playing track back, unless a newer request took its place meanwhile.
    const auto keepPrevious = [this, trackIdx, previous]() noexcept -> void {
        int expected = trackIdx;
        (void)audioSwitch.menuIndex.compare_exchange_strong(expected, previous, std::memory_order_acq_rel);
    };
    // Position BEFORE disturbing the clock; the re-anchor seeks back to it.
    const int64_t currentMs = GetCurrentPositionMs();

    if (!source->SelectAudioTrack(trackIdx)) {
        esyslog("vaapivideo/mediaplayer: audio track %d out of range -- keeping the current one", trackIdx);
        keepPrevious();
        return false;
    }
    // Only the audio codec reopens.
    if (!vaapiDev->ReopenMediaplayerAudio(source->GetAudioInfo())) {
        esyslog("vaapivideo/mediaplayer: failed to reopen the audio -- back to track %d", previous);
        if (source->SelectAudioTrack(previous)) {
            (void)vaapiDev->ReopenMediaplayerAudio(source->GetAudioInfo()); // best-effort restore of the old codec
        }
        keepPrevious();
        return false;
    }
    // Re-anchor at the captured position so the new stream flows from here and A/V resyncs.
    (void)SeekToMs(currentMs);
    isyslog("vaapivideo/mediaplayer: selected audio track %d", trackIdx);
    return true;
}

auto cVaapiPlayer::PerformSubtitleSwitch(int trackIdx) -> void {
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return;
    }
    // The chooser fires SetSubtitleTrack twice per pick (cycle + OK); a re-open would drop the cues.
    const int previous = source->GetCurrentSubtitleTrack();
    if (trackIdx == previous) {
        return;
    }
    // No seek or flush: cues are shown against the same clock.
    if (!source->SelectSubtitleTrack(trackIdx)) {
        esyslog("vaapivideo/mediaplayer: subtitle track %d out of range -- keeping the current one", trackIdx);
        subtitleSwitch.menuIndex.store(previous, std::memory_order_release); // keep the chooser state honest
        return;
    }
    if (!subtitles) {
        return;
    }
    if (trackIdx >= 0) {
        const auto &tracks = source->GetSubtitleTracks();
        const auto &track = tracks.at(static_cast<size_t>(trackIdx));
        const AVCodecParameters *codecpar = track.codecpar; // borrowed; the converter copies what it needs
        if (!subtitles->Open(codecpar)) {
            esyslog("vaapivideo/mediaplayer: failed to open the subtitle decoder -- subtitles off");
            (void)source->SelectSubtitleTrack(-1);
            subtitles->Close();
            subtitleSwitch.menuIndex.store(-1, std::memory_order_release); // let the user retry a different track
            (void)DeviceSetCurrentSubtitleTrack(ttNone);                   // push VDR's UI state back to off
            return;
        }
        isyslog("vaapivideo/mediaplayer: selected subtitle track %d", trackIdx);
    } else {
        subtitles->Close();
        isyslog("vaapivideo/mediaplayer: switched subtitles off");
    }
}

auto cVaapiPlayer::RegisterAudioTracks() -> void {
    // cPlayer's device wrappers, which forward to the attached device, rather than the cVaapiDevice.
    if (!source) {
        return;
    }
    DeviceClrAvailableTracks(); // also resets the device's currentAudioTrack to ttNone
    const auto &tracks = source->GetAudioTracks();
    const int count = static_cast<int>(std::min<size_t>(tracks.size(), MEDIAPLAYER_AUDIO_TRACK_CAPACITY));
    if (std::cmp_greater(tracks.size(), count)) {
        isyslog("vaapivideo/mediaplayer: %zu audio tracks -- only the first %d are selectable", tracks.size(), count);
    }
    for (int i = 0; i < count; ++i) {
        const auto &track = tracks.at(static_cast<size_t>(i));
        const std::string desc = AudioTrackDescription(track);
        // Id = avStreamIndex + 1: nonzero (VDR's availability gate) and unique per stream.
        (void)DeviceSetAvailableTrack(ttAudio, i, static_cast<uint16_t>(track.avStreamIndex + 1),
                                      track.language.c_str(), desc.c_str());
    }
    // Defensive: SelectPreferredAudioTrack() already picks among the listed tracks.
    int current = source->GetCurrentAudioTrack();
    if (current < 0 || current >= count) {
        current = count > 0 ? 0 : -1;
    }
    // menuIndex BEFORE SetCurrentAudioTrack, so the SetAudioTrack callback it fires is a no-op (no
    // spurious startup re-anchor).
    audioSwitch.menuIndex.store(current, std::memory_order_release);
    audioSwitch.trackCount.store(count, std::memory_order_release);
    if (current >= 0) {
        (void)DeviceSetCurrentAudioTrack(static_cast<eTrackType>(static_cast<int>(ttAudioFirst) + current));
    }
}

auto cVaapiPlayer::RegisterSubtitleTracks() -> void {
    if (!source) {
        return;
    }
    const auto &tracks = source->GetSubtitleTracks();
    constexpr int kMaxSubtitleSlots = static_cast<int>(ttSubtitleLast) - static_cast<int>(ttSubtitleFirst) + 1;
    const int count = std::min(static_cast<int>(tracks.size()), kMaxSubtitleSlots);
    if (std::cmp_greater(tracks.size(), count)) {
        isyslog("vaapivideo/mediaplayer: %zu subtitle tracks -- only the first %d are selectable", tracks.size(),
                count);
    }
    for (int i = 0; i < count; ++i) {
        const auto &track = tracks.at(static_cast<size_t>(i));
        const std::string desc = SubtitleTrackDescription(track);
        // Id = avStreamIndex + 1: nonzero (VDR's availability gate) and unique per stream.
        (void)DeviceSetAvailableTrack(ttSubtitle, i, static_cast<uint16_t>(track.avStreamIndex + 1),
                                      track.language.c_str(), desc.c_str());
    }
    subtitleSwitch.menuIndex.store(-1, std::memory_order_release);
    subtitleSwitch.trackCount.store(count, std::memory_order_release);
    // ttNone explicitly, so VDR's preferred-language / DisplaySubtitles handling can't preselect a track:
    // subtitles start off, like dvbplayer, until the user picks one with the Subtitles key.
    (void)DeviceSetCurrentSubtitleTrack(ttNone);
}

// ============================================================================
// === DEMUX SIGNALING ===
// ============================================================================

auto cVaapiPlayer::StopDemux() -> void {
    stopping.store(true, std::memory_order_release);
    ioInterrupt.store(true, std::memory_order_release); // breaks a parked network read
    WakeDemux();
    // Wait, never Cancel(): a picture decode polls no flag, and a thread cancelled there or in cThread's epilogue
    // would run on while the teardown frees what it uses.
    constexpr uint64_t kStopLogMs = 3000;
    const cTimeMs waited;
    bool logged = false;
    while (demuxRunning.load(std::memory_order_acquire) || Active()) {
        if (!logged && waited.Elapsed() > kStopLogMs) {
            isyslog("vaapivideo/mediaplayer: waiting for the demux thread to stop");
            logged = true;
        }
        cCondWait::SleepMs(MEDIAPLAYER_DEMUX_IDLE_SLEEP_MS);
    }
}

auto cVaapiPlayer::WakeDemux() -> void {
    const cMutexLock lock(&pauseMutex);
    pauseCondition.Broadcast();
}

// ============================================================================
// === CONTROL ===
// ============================================================================

cVaapiControl::cVaapiControl(cVaapiPlayer *typedPlayer, const char *returnTo)
    : cControl(typedPlayer), returnPlugin(returnTo),
      session(LatestSession().fetch_add(1, std::memory_order_acq_rel) + 1), player(typedPlayer) {
    barTimeout.Set(0);
    lastBarRefresh.Set(0);

    // The playlist label until AnnounceEntry() has the open entry's (an audio file's tags).
    if (player) {
        announcedTitle = player->GetTitle();
        if (!announcedTitle.empty()) {
            cStatus::MsgReplaying(this, announcedTitle.c_str(), announcedTitle.c_str(), true);
        }
    }
    dsyslog("vaapivideo/mediaplayer: launched control");
}

cVaapiControl::~cVaapiControl() noexcept {
    // The single save hook, covering every teardown (Stop, EOF, channel switch, shutdown, SVDRP replace) while the
    // player is still alive. After an .m3u the browser's cursor returns to the playlist, not into its entry's folder.
    // Nothing played (Back during the first open, a failed start): its position 0 would drop the resume point.
    if (player && player->HasPlaybackStarted()) {
        PersistBookmark(player->BuildBookmark());
        SetLastPlayedUri(player->IsPlaylistOrigin() ? player->GetOriginUri() : player->GetCurrentEntryUri());
    }
    HideReplayBar();
    cStatus::MsgReplaying(this, nullptr, nullptr, false);
    // Null the base alias BEFORE deleting the player (cf. cDvbPlayerControl::Stop in vdr/dvbplayer.c).
    cControl::player = nullptr;
    player.reset();
    dsyslog("vaapivideo/mediaplayer: destroyed control");
}

// ============================================================================
// === cControl OVERRIDES ===
// ============================================================================

[[nodiscard]] auto cVaapiControl::GetHeader() -> cString {
    return player ? cString{player->GetTitle().c_str()} : cString{""};
}

[[nodiscard]] auto cVaapiControl::GetInfo() -> cOsdObject * {
    // VDR takes ownership of the menu it shows on the Info key.
    if (!player) {
        return nullptr;
    }
    const std::string body = player->GetInfoText();
    if (body.empty()) {
        return nullptr;
    }
    return new cMenuText(tr("File info"), body.c_str());
}

auto cVaapiControl::Hide() -> void { HideReplayBar(); }

[[nodiscard]] auto cVaapiControl::ProcessKey(eKeys Key) -> eOSState {
    // Key bindings:
    //   OK              toggle replay bar
    //   Play / Up       resume normal playback (from pause or any trick mode)
    //   Pause / Down    toggle pause; exits a trick mode into pause
    //   FastFwd/FastRew trick play (dvbplayer-style): fast fwd/rew from play, slow motion from
    //                   pause; repeated presses step up the speed notches (Setup.MultiSpeedMode)
    //   Left  / Right   short seek (-/+ 10 s); exits a trick mode first
    //   Green / Yellow  long  seek (-/+ 60 s); exits a trick mode first
    //   Blue            cycle manual zoom (Off -> 1 -> .. -> N -> Off)
    //   Prev  / Next    jump to start / end, play state kept (no still picture to pause on, unlike
    //                   menu.c); Next on a live stream or a song with a successor skips to the next
    //                   entry, Prev in an entry's first seconds goes to the previous one
    //   Back / Stop     exit to the file browser
    // Audio has no trick play and no zoom; pictures have their own keys (HandlePictureKey()).
    if (!player) {
        return osEnd;
    }
    if (player->IsFinished()) {
        ReportFailedStart();
        // EOF / failed open: back to the caller or the browser instead of live TV, like Stop below.
        ReturnToCaller();
        return osEnd;
    }
    if (!player->IsEntryOpen()) {
        // The demux thread opens an entry (the first, or the next one): a key now would act on the entry being
        // closed or on a half-set-up one. Leaving works, and Next/Prev step on, cutting a slow open short.
        const auto plain = static_cast<eKeys>(Key & ~k_Repeat);
        if (plain == kBack || plain == kStop) {
            ReturnToCaller();
            return osEnd;
        }
        if ((plain == kNext || plain == kPrev) && plain == Key) {
            player->RequestEntryStep(plain == kNext ? +1 : -1);
        }
        return osContinue;
    }
    AnnounceEntry();

    // ProcessKey fires on every remote event, so it doubles as the bar's pacing tick.
    if (barVisible) {
        if (barTimeout.TimedOut()) {
            HideReplayBar();
        } else if (lastBarRefresh.Elapsed() >= MEDIAPLAYER_OSD_REFRESH_INTERVAL_MS) {
            RefreshReplayBar();
        }
    }

    if (Key == kPlayPause) {
        // Combined key, split as in cReplayControl::ProcessKey().
        bool play = false;
        bool forward = false;
        int speed = -1;
        (void)player->GetReplayMode(play, forward, speed);
        if (speed >= 0) {
            Key = play ? kPlay : kPause; // trick mode: the matching half leaves it
        } else {
            Key = play ? kPause : kPlay; // normal: toggle
        }
    }

    const cVaapiPlayer::MediaKind kind = player->GetMediaKind();
    if (kind == cVaapiPlayer::MediaKind::Picture) {
        return HandlePictureKey(Key);
    }

    switch (Key & ~k_Repeat) {
        case kOk:
            dsyslog("vaapivideo/mediaplayer: key OK -- %s replay bar", barVisible ? "hide" : "show");
            if (barVisible) {
                HideReplayBar();
            } else {
                ShowReplayBar();
            }
            return osContinue;

        case kPlay:
        case kUp:
            dsyslog("vaapivideo/mediaplayer: key Play/Up -- resume normal playback");
            player->Play();
            ShowReplayBar();
            return osContinue;

        case kPause:
        case kDown:
            dsyslog("vaapivideo/mediaplayer: key Pause/Down -- toggle, was %s",
                    player->IsPaused() ? "paused" : "playing");
            player->Pause();
            ShowReplayBar();
            return osContinue;

        case kFastFwd:
        case kFastFwd | k_Release:
            return HandleTrickKey(Key, true);
        case kFastRew:
        case kFastRew | k_Release:
            return HandleTrickKey(Key, false);

        case kLeft:
            return HandleSeekKey("Left", -MEDIAPLAYER_SEEK_SHORT_MS);
        case kRight:
            return HandleSeekKey("Right", +MEDIAPLAYER_SEEK_SHORT_MS);
        case kGreen:
            return HandleSeekKey("Green", -MEDIAPLAYER_SEEK_LONG_MS);
        case kYellow:
            return HandleSeekKey("Yellow", +MEDIAPLAYER_SEEK_LONG_MS);

        case kPrev:
            return HandleJumpKey(Key, false);
        case kNext:
            return HandleJumpKey(Key, true);

        case kBlue: {
            if (kind != cVaapiPlayer::MediaKind::Video) {
                return osContinue; // nothing to zoom
            }
            auto *vaapiDev = FindPrimaryVaapiDevice();
            if (vaapiDev == nullptr || !vaapiDev->IsHardwareReady()) {
                Skins.QueueMessage(mtWarning, tr("VAAPI device not ready"));
            } else {
                const int stop = vaapiDev->CycleZoom();
                dsyslog("vaapivideo/mediaplayer: key Blue -- zoom cycle to stop %d", stop);
                Skins.QueueMessage(mtInfo, cVaapiDevice::ZoomStatusLabel().c_str());
            }
            return osContinue;
        }

        case kBack:
        case kStop:
            // Back to the caller or the browser, not live TV; the dtor saves the bookmark the cursor lands on.
            dsyslog("vaapivideo/mediaplayer: key Back/Stop -- leave playback");
            ReturnToCaller();
            return osEnd;

        default:
            return osContinue;
    }
}

// ============================================================================
// === REMOTE CONTROL SERVICE ===
// ============================================================================

[[nodiscard]] auto cVaapiControl::EndsBehindMenu() -> bool {
    if (player && !player->IsFinished()) {
        return false;
    }
    // One pass is ProcessKey()'s chance to end it and return to the caller; after that a menu has the keys, and a
    // return would replace it.
    if (!std::exchange(endSeen, true)) {
        return false;
    }
    ReportFailedStart();
    return true;
}

[[nodiscard]] auto cVaapiControl::RemoteCommand(MediaPlayerCommand command, int64_t value) -> MediaPlayerResult {
    if (!player || player->IsFinished()) {
        return MediaPlayerResult::Inactive;
    }
    // As ProcessKey(): while an entry opens only stepping acts.
    if (command == MediaPlayerCommand::Next || command == MediaPlayerCommand::Previous) {
        player->RequestEntryStep(command == MediaPlayerCommand::Next ? +1 : -1);
        return MediaPlayerResult::Ok;
    }
    if (!player->IsEntryOpen()) {
        return MediaPlayerResult::Inactive;
    }
    const cVaapiPlayer::MediaKind kind = player->GetMediaKind();
    // A picture or a live stream (no length) cannot seek, and trick play steps with seeks. Checked before a seek
    // leaves a trick mode.
    int position = 0;
    int duration = 0;
    const bool bounded =
        kind != cVaapiPlayer::MediaKind::Picture && player->GetIndex(position, duration) && duration > 0;
    // The ABI's millisecond range: no seek sum downstream can overflow.
    value = std::clamp<int64_t>(value, -std::numeric_limits<int>::max(), std::numeric_limits<int>::max());
    switch (command) {
        case MediaPlayerCommand::Pause:
            if (!player->IsPaused()) {
                player->Pause(); // Pause() toggles; on a picture it only stops the slideshow
            }
            return MediaPlayerResult::Ok;
        case MediaPlayerCommand::Resume:
            player->Play();
            return MediaPlayerResult::Ok;
        case MediaPlayerCommand::SeekAbsolute:
        case MediaPlayerCommand::SeekRelative: {
            if (!bounded || (command == MediaPlayerCommand::SeekAbsolute && value < 0)) {
                return MediaPlayerResult::Invalid;
            }
            if (command == MediaPlayerCommand::SeekRelative && value == 0) {
                return MediaPlayerResult::Ok; // no seek, so no reason to leave a trick mode
            }
            player->LeaveTrickWithoutReanchor(); // the seek re-anchors, as HandleSeekKey()
            if (command == MediaPlayerCommand::SeekAbsolute) {
                player->RequestJump(cVaapiPlayer::SeekOrigin::Start, value);
            } else {
                player->RequestSeek(value);
            }
            return MediaPlayerResult::Ok;
        }
        case MediaPlayerCommand::FastForward:
        case MediaPlayerCommand::FastRewind:
            if (kind != cVaapiPlayer::MediaKind::Video || !bounded) {
                return MediaPlayerResult::Invalid; // no keyframes to step, or no seek to step with
            }
            if (command == MediaPlayerCommand::FastForward) {
                player->Forward();
            } else {
                player->Backward();
            }
            return MediaPlayerResult::Ok;
        // Through cDevice, as the Audio and Subtitles menus, so they show the pick.
        case MediaPlayerCommand::SelectAudio:
            if (value < 0 || value >= player->GetAudioTrackSelection().second) {
                return MediaPlayerResult::Invalid;
            }
            (void)cDevice::PrimaryDevice()->SetCurrentAudioTrack(
                static_cast<eTrackType>(static_cast<int>(ttAudioFirst) + static_cast<int>(value)));
            return MediaPlayerResult::Ok;
        case MediaPlayerCommand::SelectSubtitle:
            if (value < -1 || value >= player->GetSubtitleTrackSelection().second) {
                return MediaPlayerResult::Invalid;
            }
            (void)cDevice::PrimaryDevice()->SetCurrentSubtitleTrack(
                value < 0 ? ttNone
                          : static_cast<eTrackType>(static_cast<int>(ttSubtitleFirst) + static_cast<int>(value)),
                true);
            return MediaPlayerResult::Ok;
        default:
            return MediaPlayerResult::Invalid;
    }
}

auto cVaapiControl::ReportState(MediaPlayerServiceV1 &out) const -> void {
    out.session = session;
    if (!player || player->IsFinished()) {
        return; // ended: Idle, as the caller reset it
    }
    const auto [number, count] = player->GetPlaylistPosition();
    out.entry = static_cast<uint32_t>(std::min<size_t>(number, std::numeric_limits<uint32_t>::max()));
    out.entries = static_cast<uint32_t>(std::min<size_t>(count, std::numeric_limits<uint32_t>::max()));
    CopyServiceText(out.title, player->GetTitle());
    CopyServiceText(out.uri, player->GetCurrentEntryUri());
    if (!player->IsEntryOpen()) {
        out.state = static_cast<uint32_t>(MediaPlayerState::Opening);
        return;
    }
    bool play = true;
    bool forward = true;
    int speed = -1;
    (void)player->GetReplayMode(play, forward, speed);
    MediaPlayerState state = play ? MediaPlayerState::Playing : MediaPlayerState::Paused;
    if (speed >= 0 && play) {
        state = forward ? MediaPlayerState::FastForward : MediaPlayerState::FastRewind;
    } else if (speed >= 0) {
        state = forward ? MediaPlayerState::SlowForward : MediaPlayerState::SlowRewind;
    }
    out.state = static_cast<uint32_t>(state);
    const auto [audioTrack, audioTracks] = player->GetAudioTrackSelection();
    const auto [subtitleTrack, subtitleTracks] = player->GetSubtitleTrackSelection();
    out.audioTrack = audioTrack;
    out.audioTracks = static_cast<uint32_t>(audioTracks);
    out.subtitleTrack = subtitleTrack;
    out.subtitleTracks = static_cast<uint32_t>(subtitleTracks);
    switch (player->GetMediaKind()) {
        case cVaapiPlayer::MediaKind::Video:
            out.kind = static_cast<uint32_t>(MediaPlayerKind::Video);
            break;
        case cVaapiPlayer::MediaKind::Audio:
            out.kind = static_cast<uint32_t>(MediaPlayerKind::Audio);
            break;
        case cVaapiPlayer::MediaKind::Picture:
            out.kind = static_cast<uint32_t>(MediaPlayerKind::Picture);
            return; // GetIndex() counts pictures, not milliseconds
    }
    int current = 0;
    int total = 0;
    if (player->GetIndex(current, total)) {
        out.positionMs = current;
        out.durationMs = std::max(total, 0);
    }
}

// ============================================================================
// === EXIT ===
// ============================================================================

auto cVaapiControl::ReportFailedStart() const -> void {
    // The log alone tells the viewer nothing.
    if (player && !player->HasPlaybackStarted()) {
        Skins.QueueMessage(mtError, tr("Cannot start playback"));
    }
}

auto cVaapiControl::ReturnToCaller() -> void {
    if (returnPlugin == nullptr) {
        RequestBrowserReopen();
        return;
    }
    if (!cRemote::CallPlugin(returnPlugin)) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: cannot return to plugin '%s' -- CallPlugin busy", returnPlugin);
    }
}

// ============================================================================
// === REPLAY ANNOUNCEMENT ===
// ============================================================================

auto cVaapiControl::AnnounceEntry() -> void {
    const uint32_t serial = player->GetEntrySerial();
    if (serial == announcedSerial) {
        return;
    }
    announcedSerial = serial;
    // Listeners hear only a new title; the bar shows the new entry's position even under the same title.
    if (std::string title = player->GetTitle(); title != announcedTitle) {
        announcedTitle = std::move(title);
        // Off, then on with the new title: listeners track one replay per control.
        cStatus::MsgReplaying(this, nullptr, nullptr, false);
        cStatus::MsgReplaying(this, announcedTitle.c_str(), announcedTitle.c_str(), true);
    }
    if (barVisible) {
        RefreshReplayBar();
    }
}

// ============================================================================
// === REPLAY BAR ===
// ============================================================================

auto cVaapiControl::HideReplayBar() -> void {
    if (barVisible) {
        delete displayReplay;
        displayReplay = nullptr;
        barVisible = false;
    }
}

auto cVaapiControl::RefreshReplayBar() -> void {
    if (!barVisible || displayReplay == nullptr || !player) {
        return;
    }
    int current = 0;
    int total = 0;
    (void)player->GetIndex(current, total);

    displayReplay->SetTitle(player->GetTitle().c_str());
    displayReplay->SetProgress(current, total);
    if (player->GetMediaKind() == cVaapiPlayer::MediaKind::Picture) {
        // A picture has no time: the bar counts pictures.
        displayReplay->SetCurrent(cString::sprintf("%d", current));
        displayReplay->SetTotal(cString::sprintf("%d", total));
    } else {
        displayReplay->SetCurrent(FormatHms(current));
        displayReplay->SetTotal(FormatHms(total));
    }
    // The play/trick state drives the skin's mode symbols, cf. cReplayControl.
    bool play = true;
    bool forward = true;
    int speed = -1;
    (void)player->GetReplayMode(play, forward, speed);
    displayReplay->SetMode(play, forward, speed);
    displayReplay->Flush();
    lastBarRefresh.Set();
}

auto cVaapiControl::ShowReplayBar() -> void {
    if (!barVisible) {
        displayReplay = Skins.Current()->DisplayReplay(false);
        barVisible = true;
    }
    barTimeout.Set(MEDIAPLAYER_OSD_TIMEOUT_S * 1000);
    RefreshReplayBar();
}

// ============================================================================
// === KEY HANDLERS ===
// ============================================================================

[[nodiscard]] auto cVaapiControl::HandleJumpKey(eKeys key, bool toEnd) -> eOSState {
    // Discrete presses only: a held key would re-flush the same spot or run through a playlist.
    if ((key & k_Repeat) != 0) {
        return osContinue;
    }
    int current = 0;
    int total = 0;
    (void)player->GetIndex(current, total);
    if (toEnd && total <= 0) {
        // No known end (live stream): skip the entry instead.
        dsyslog("vaapivideo/mediaplayer: key Next -- no known end, advance playlist");
        player->RequestEntryStep(+1);
    } else if (toEnd && player->GetMediaKind() == cVaapiPlayer::MediaKind::Audio && player->HasNextEntry()) {
        // A song is skipped, not played out from its last second (and not held there while paused).
        dsyslog("vaapivideo/mediaplayer: key Next -- next track");
        player->RequestEntryStep(+1);
    } else if (!toEnd && current < MEDIAPLAYER_PREVIOUS_ENTRY_WINDOW_MS && player->HasPreviousEntry()) {
        dsyslog("vaapivideo/mediaplayer: key Prev -- at the start, previous entry");
        player->RequestEntryStep(-1);
    } else {
        dsyslog("vaapivideo/mediaplayer: key %s -- jump to the %s", toEnd ? "Next" : "Prev", toEnd ? "end" : "start");
        // The jump's own seek re-anchors: no trick-exit seek needed.
        player->LeaveTrickWithoutReanchor();
        player->RequestJump(toEnd ? cVaapiPlayer::SeekOrigin::End : cVaapiPlayer::SeekOrigin::Start);
    }
    ShowReplayBar();
    return osContinue;
}

[[nodiscard]] auto cVaapiControl::HandlePictureKey(eKeys key) -> eOSState {
    switch (key & ~k_Repeat) {
        case kOk:
            if (barVisible) {
                HideReplayBar();
            } else {
                ShowReplayBar();
            }
            return osContinue;
        case kPlay:
        case kUp:
            dsyslog("vaapivideo/mediaplayer: key Play -- slideshow on");
            player->Play();
            ShowReplayBar();
            return osContinue;
        case kPause:
        case kDown:
            dsyslog("vaapivideo/mediaplayer: key Pause -- slideshow off");
            player->Pause();
            ShowReplayBar();
            return osContinue;
        case kLeft:
        case kPrev:
            if (player->HasPreviousEntry()) {
                player->RequestEntryStep(-1);
                ShowReplayBar();
            }
            return osContinue;
        case kRight:
        case kNext:
            player->RequestEntryStep(+1); // past the last picture, back to the browser
            ShowReplayBar();
            return osContinue;
        case kBack:
        case kStop:
            dsyslog("vaapivideo/mediaplayer: key Back/Stop -- leave playback");
            ReturnToCaller();
            return osEnd;
        default:
            return osContinue; // seek, trick and zoom keys mean nothing on a picture
    }
}

[[nodiscard]] auto cVaapiControl::HandleSeekKey(const char *label, int deltaMs) -> eOSState {
    dsyslog("vaapivideo/mediaplayer: key %s -- seek %+dms", label, deltaMs);
    // Jumps leave trick mode first (as cDvbPlayer::SkipSeconds()); the jump's own seek re-anchors.
    player->LeaveTrickWithoutReanchor();
    player->RequestSeek(deltaMs);
    ShowReplayBar();
    return osContinue;
}

[[nodiscard]] auto cVaapiControl::HandleTrickKey(eKeys key, bool forward) -> eOSState {
    // Discrete presses only: the dispatch masks k_Repeat (VDR's menu.c matches raw values, so repeats fall
    // to its default), and a held key must not step a notch per repeat.
    if ((key & k_Repeat) != 0) {
        return osContinue;
    }
    // As in menu.c: in single-speed mode the release ends a hold-to-scan (Forward()/Backward() during a
    // same-direction trick resumes play); multi-speed ignores releases, each press stepping one notch.
    if ((key & k_Release) != 0 && Setup.MultiSpeedMode != 0) {
        return osContinue;
    }
    if (player->GetMediaKind() != cVaapiPlayer::MediaKind::Video) {
        return osContinue; // no keyframes to step
    }
    dsyslog("vaapivideo/mediaplayer: key %s", forward ? "FastFwd" : "FastRew");
    if (forward) {
        player->Forward();
    } else {
        player->Backward();
    }
    ShowReplayBar();
    return osContinue;
}

// ============================================================================
// === FILE BROWSER ===
// ============================================================================

namespace {

// --- Directory listing ---

/// Format a byte count as whole MiB (rounded to nearest), labeled "MB"; a non-empty file shows at least
/// "1 MB", never "0 MB".
[[nodiscard]] auto FormatSizeMb(std::uintmax_t bytes) -> cString {
    constexpr std::uintmax_t kBytesPerMiB = std::uintmax_t{1024} * 1024;
    std::uintmax_t mib = (bytes + (kBytesPerMiB / 2)) / kBytesPerMiB;
    if (mib == 0 && bytes > 0) {
        mib = 1;
    }
    return cString::sprintf("%ju MB", mib);
}

/// @p name with control bytes as spaces: a tab in a menu row starts a new column.
[[nodiscard]] auto PrintableName(std::string name) -> std::string {
    std::ranges::replace_if(name, [](unsigned char c) -> bool { return c < ' ' || c == 0x7f; }, ' ');
    return name;
}

/// @p path relative to @p root ("." for the root); nullopt outside it or without a root. Component-wise, so
/// /srv/mediafoo is not inside /srv/media; normalized, as a path canonical() failed on may hold ".."
[[nodiscard]] auto RelativeToRoot(const std::string &path, const std::string &root)
    -> std::optional<std::filesystem::path> {
    if (root.empty()) {
        return std::nullopt;
    }
    auto relative = std::filesystem::path(path).lexically_normal().lexically_relative(root);
    if (relative.empty() || *relative.begin() == "..") {
        return std::nullopt;
    }
    return relative;
}

// --- Descriptor-relative delete ---
// By descriptor, never by path: a path is resolved anew on every call, so a component swapped for a symlink or
// covered by a mount after the listing would steer the delete out of the media root or onto another filesystem.

/// Deleter for DIR (closedir; also closes the descriptor).
struct CloseDir {
    /// Nothing to do about a failed close of a stream that is done with.
    auto operator()(DIR *dir) const noexcept -> void { (void)::closedir(dir); }
};

/// A directory being emptied.
struct TreeLevel {
    std::vector<std::string> entries;      ///< Names still to remove
    int fd;                                ///< dirfd(stream)
    std::string name;                      ///< Name in parentFd, for the final rmdir
    int parentFd;                          ///< Borrowed: the previous level's fd, or the caller's
    std::unique_ptr<DIR, CloseDir> stream; ///< Owns fd
};

/// openat2(2) by syscall number: older glibc has no wrapper for it.
[[nodiscard]] auto OpenAt2(int dirFd, const char *path, unsigned flags, uint64_t resolve) noexcept -> int {
    const open_how how{.flags = flags, .mode = 0, .resolve = resolve};
    return static_cast<int>(::syscall(SYS_openat2, dirFd, path, &how, sizeof(how)));
}

/// Why folder @p name of @p parentFd must not be deleted, or empty. Same open RemoveTreeAt() descends with, so a
/// mount point reports EBUSY before the prompt, and any doubt (no openat2, say) refuses rather than risks it.
[[nodiscard]] auto FolderDeleteObstacle(int parentFd, const char *name) noexcept -> std::error_code {
    const int fd = OpenAt2(parentFd, name, O_PATH | O_DIRECTORY | O_CLOEXEC, RESOLVE_NO_XDEV | RESOLVE_NO_SYMLINKS);
    if (fd >= 0) {
        (void)::close(fd);
        return {};
    }
    // A symlink or file is unlinked, never entered.
    if (errno == ELOOP || errno == ENOTDIR) {
        return {};
    }
    return {errno == EXDEV ? EBUSY : errno, std::generic_category()};
}

/// Unlinks @p name of @p dirFd, or pushes it onto @p levels if it is a directory. RESOLVE_NO_XDEV stops at a
/// mount point (bind mounts too) before its contents are touched; RESOLVE_NO_SYMLINKS never follows a link.
auto RemoveOrEnter(int dirFd, const char *name, std::vector<TreeLevel> &levels, std::uintmax_t &removed,
                   std::error_code &ec) -> void {
    // Linux answers EISDIR for a directory, so one call both deletes and classifies.
    if (::unlinkat(dirFd, name, 0) == 0) {
        ++removed;
        return;
    }
    if (errno == ENOENT) {
        return; // gone meanwhile
    }
    if (errno != EISDIR) {
        ec.assign(errno, std::generic_category());
        return;
    }
    const int fd = OpenAt2(dirFd, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC, RESOLVE_NO_XDEV | RESOLVE_NO_SYMLINKS);
    if (fd < 0) {
        ec.assign(errno == EXDEV ? EBUSY : errno, std::generic_category());
        return;
    }
    std::unique_ptr<DIR, CloseDir> stream{::fdopendir(fd)};
    if (!stream) {
        ec.assign(errno, std::generic_category());
        (void)::close(fd); // fdopendir() takes the descriptor over only on success
        return;
    }
    // Read in full before deleting: some network filesystems skip entries of a directory shrinking under readdir().
    std::vector<std::string> entries;
    while (true) {
        errno = 0;
        const dirent *child = ::readdir(stream.get());
        if (child == nullptr) {
            if (errno != 0) {
                ec.assign(errno, std::generic_category());
                return;
            }
            break;
        }
        if (const std::string_view childName{child->d_name}; childName != "." && childName != "..") {
            entries.emplace_back(childName);
        }
    }
    levels.push_back(
        {.entries = std::move(entries), .fd = fd, .name = name, .parentFd = dirFd, .stream = std::move(stream)});
}

/// Removes @p name of @p parentFd with everything below it; returns the entries removed (0: already gone). Stays
/// on one filesystem, follows no link (see RemoveOrEnter()). Not transactional: an error or @p stopping
/// (ECANCELED) leaves removed entries removed. Iterative, so tree depth costs no stack.
[[nodiscard]] auto RemoveTreeAt(int parentFd, const char *name, const std::atomic<bool> &stopping, std::error_code &ec)
    -> std::uintmax_t {
    std::uintmax_t removed = 0;
    std::vector<TreeLevel> levels; // @p name down to the directory being emptied
    RemoveOrEnter(parentFd, name, levels, removed, ec);
    while (!ec && !levels.empty()) {
        if (stopping.load(std::memory_order_acquire)) [[unlikely]] {
            ec = std::make_error_code(std::errc::operation_canceled);
            break;
        }
        if (TreeLevel &level = levels.back(); !level.entries.empty()) {
            const std::string child = std::move(level.entries.back());
            level.entries.pop_back();
            RemoveOrEnter(level.fd, child.c_str(), levels, removed, ec); // may reallocate: `level` is dead now
            continue;
        }
        TreeLevel done = std::move(levels.back());
        levels.pop_back();
        done.stream.reset();
        if (::unlinkat(done.parentFd, done.name.c_str(), AT_REMOVEDIR) != 0) {
            ec.assign(errno, std::generic_category());
            break;
        }
        ++removed;
    }
    return removed;
}

// --- Background folder delete ---

/// Removes one folder tree off the main thread: a big tree or a slow filesystem would stall VDR's main loop, the
/// only place that re-arms its watchdog. Low priority, like VDR's deleted-recording cleanup; outlives the browser.
class cTreeRemover final : public cThread {
  public:
    /// Takes over @p parentFd, the pinned directory holding @p entryName; @p logPath only labels the log.
    cTreeRemover(int parentFd, std::string entryName, std::string logPath)
        : cThread("vaapivideo/folder delete", true), fullPath(std::move(logPath)), name(std::move(entryName)) {
        (void)parent.Open(parentFd);
    }
    ~cTreeRemover() noexcept override { Shutdown(); } ///< Stops the delete between entries and joins.
    ///@{
    /// A running thread: no copies, no moves.
    cTreeRemover(const cTreeRemover &) = delete;
    cTreeRemover(cTreeRemover &&) = delete;
    auto operator=(const cTreeRemover &) -> cTreeRemover & = delete;
    auto operator=(cTreeRemover &&) -> cTreeRemover & = delete;
    ///@}

    /// Action() is done: dropping the object no longer waits.
    [[nodiscard]] auto HasExited() const noexcept -> bool { return hasExited.load(std::memory_order_acquire); }

    /// Stops a running delete (the rest of the tree stays) and joins. Idempotent.
    auto Shutdown() noexcept -> void {
        if (stopping.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        Cancel(SHUTDOWN_TIMEOUT_MS / 1000); // prompt: RemoveTreeAt() polls `stopping` per entry
    }

  protected:
    /// Runs the delete and reports the outcome: always logged, an error also on the OSD.
    auto Action() -> void override {
        std::error_code ec;
        const std::uintmax_t removed = RemoveTreeAt(parent, name.c_str(), stopping, ec);
        if (!ec && removed == 0) {
            // Vanished during the prompt: the same ENOENT a file delete reports.
            ec = std::make_error_code(std::errc::no_such_file_or_directory);
        }
        if (!ec) {
            isyslog("vaapivideo/mediaplayer: deleted '%s' -- entries=%ju", fullPath.c_str(), removed);
        } else if (ec == std::errc::operation_canceled) {
            isyslog("vaapivideo/mediaplayer: stopped deleting '%s' -- shutdown, entries=%ju", fullPath.c_str(),
                    removed);
        } else {
            esyslog("vaapivideo/mediaplayer: failed to delete '%s': %s -- %ju entries removed", fullPath.c_str(),
                    ec.message().c_str(), removed);
            // QueueMessage: off the main thread, and the browser may be closed by now.
            Skins.QueueMessage(mtError, cString::sprintf(tr("Delete failed: %s"), ec.message().c_str()));
        }
        hasExited.store(true, std::memory_order_release);
    }

  private:
    std::string fullPath;               ///< Log label only
    std::atomic<bool> hasExited{false}; ///< Action() is done; worker writes, main thread reads
    std::string name;                   ///< Entry of `parent` to remove
    cFile parent;                       ///< Pinned directory holding `name`
    std::atomic<bool> stopping{false};  ///< Set by Shutdown(), polled by RemoveTreeAt()
};

/// The background folder delete, if any. Main thread only; the worker touches only its own members, so no lock.
[[nodiscard]] auto FolderDeleteJob() -> std::unique_ptr<cTreeRemover> & {
    static std::unique_ptr<cTreeRemover> job;
    return job;
}

/// True while a folder delete is still at work.
[[nodiscard]] auto IsFolderDeleteRunning() -> bool {
    const auto &job = FolderDeleteJob();
    return job && !job->HasExited();
}

} // namespace

auto ShutdownFolderDelete() -> void { FolderDeleteJob().reset(); }

cVaapiFileBrowser::cVaapiFileBrowser(std::string startDir) : cOsdMenu("") {
    if (startDir.empty()) {
        startDir = "/";
    }
    // Browsing may leave the root (a bookmark elsewhere, ".." above it); deleting must not. Canonical, like
    // currentDir, so the containment test compares resolved paths. Unresolvable -> empty -> no Delete at all.
    std::error_code rootEc;
    if (const auto root = std::filesystem::canonical(startDir, rootEc); !rootEc) {
        mediaRoot = root.string();
    }
    // Prune, then open on what was played last (after a restart, the latest bookmark); a URL or an offline file
    // falls back to the start folder.
    PruneBookmarks();
    bookmarks = ReadBookmarks();
    std::string mark = ReadLastPlayedUri();
    if (mark.empty() && !bookmarks.empty()) {
        mark = bookmarks.front().uri;
    }
    if (!mark.empty() && ShowFile(mark)) {
        return;
    }
    LoadDirectory(startDir);
}

// ============================================================================
// === cOsdMenu OVERRIDES ===
// ============================================================================

[[nodiscard]] auto cVaapiFileBrowser::ProcessKey(eKeys Key) -> eOSState {
    // Stop leaves the browser (osEnd -> live TV) from any depth, the bookmark list included; kBack only steps back.
    if ((Key & ~k_Repeat) == kStop) {
        return osEnd;
    }

    // Before the browser keys: none may act behind the list or repaint the buttons over it.
    if (HasSubMenu()) {
        return ProcessBookmarkListKey(Key);
    }

    // Reap a finished folder delete. While one runs, NeedsFastResponse makes VDR call in every 10 ms, not every
    // second, so the relist follows at once.
    if (auto &job = FolderDeleteJob(); job && job->HasExited()) {
        job.reset();
        ReloadKeepingRow();
    }
    SetNeedsFastResponse(IsFolderDeleteRunning());

    // kBack BEFORE cOsdMenu::ProcessKey(): the base returns osBack for it (osdbase.c), closing the whole
    // browser instead of walking up a level. osBack only at the root.
    if ((Key & ~k_Repeat) == kBack) {
        if (currentDir != "/" && !currentDir.empty()) {
            LoadDirectory(Dirname(currentDir));
            return osContinue;
        }
        return osBack;
    }

    // Navigation keys go to the base menu; the switch below sees only what it returned osUnknown for.
    const eOSState state = cOsdMenu::ProcessKey(Key);
    if (state != osUnknown) {
        RefreshRowHints(); // the cursor may have moved onto or off a deletable or bookmarked row
        return state;
    }

    switch (Key & ~k_Repeat) {
        case kYellow:
            // Held key: one prompt per press, never a chain of deletes down the list.
            if ((Key & k_Repeat) == 0) {
                DeleteSelected();
            }
            return osContinue;
        case kBlue:
            // Not during a folder delete: only the browser reaps it, never the list (as the button).
            if ((Key & k_Repeat) == 0 && !bookmarks.empty() && !IsFolderDeleteRunning()) {
                OpenBookmarkList();
            }
            return osContinue;
        case kOk: {
            const auto *entry = GetSelectedEntry();
            if (entry == nullptr) {
                return osContinue;
            }
            const std::string fullPath = BuildFullPath(*entry);
            switch (entry->kind) {
                case EntryKind::Parent:
                case EntryKind::Directory:
                    LoadDirectory(fullPath);
                    return osContinue;
                case EntryKind::Playlist:
                case EntryKind::Video:
                case EntryKind::Audio:
                case EntryKind::Picture: {
                    // An audio file or picture brings the folder's others of its kind, so an album plays on and
                    // pictures can step and run as a slideshow. StartPlayback expands an .m3u itself.
                    std::vector<PlaylistEntry> folder;
                    if (entry->kind == EntryKind::Audio || entry->kind == EntryKind::Picture) {
                        for (const BrowserEntry &sibling : entries) {
                            if (sibling.kind == entry->kind) {
                                folder.push_back({.title = sibling.name, .uri = BuildFullPath(sibling)});
                            }
                        }
                    }
                    switch (StartPlayback(PlaylistEntry{.title = entry->name, .uri = fullPath}, std::move(folder))) {
                        case StartPlaybackResult::Started:
                            return osEnd;
                        case StartPlaybackResult::EmptyPlaylist:
                            Skins.Message(mtError, tr("Empty or unreadable playlist"));
                            return osContinue;
                        case StartPlaybackResult::DeviceNotReady:
                            Skins.Message(mtError, tr("Cannot start playback"));
                            return osContinue;
                    }
                    return osContinue;
                }
            }
            return osContinue;
        }
        default:
            return osContinue;
    }
}

// ============================================================================
// === BOOKMARK LIST ===
// ============================================================================

auto cVaapiFileBrowser::OpenBookmarkList() -> void {
    // Rows return osUser1 on kOk; row i + 1 is bookmarks[i]. Position first, at its pixel width (negative
    // SetCols()), so a long name cannot push it off screen.
    std::vector<std::array<std::string, 2>> rows{{tr("Position"), std::format("{} ({})", tr("File"), tr("Path"))}};
    for (const MediaBookmark &bm : bookmarks) {
        std::string label = Basename(bm.uri);
        const std::string folder = Dirname(bm.uri);
        const auto relative = RelativeToRoot(folder, mediaRoot);
        if (!relative || *relative != ".") { // nothing for the media root itself
            label += std::format(" ({})", relative ? relative->string() : folder);
        }
        rows.push_back({*FormatHms(bm.positionMs), PrintableName(std::move(label))});
    }
    const cFont *font = cFont::GetFont(fontOsd);
    int positionWidth = 0;
    for (const auto &[position, label] : rows) {
        positionWidth = std::max(positionWidth, font->Width(position.c_str()));
    }
    auto *list = new cOsdMenu(*cString::sprintf("%s: %s", tr("Mediaplayer"), tr("Bookmarks")),
                              -(positionWidth + font->Width("  ")));
    for (const auto &[position, label] : rows) {
        auto *item = new cOsdItem(*cString::sprintf("%s\t%s", position.c_str(), label.c_str()), osUser1);
        item->SetSelectable(list->Count() > 0); // row 0 is the header
        list->Add(item);
    }
    AddSubMenu(list); // takes ownership
}

[[nodiscard]] auto cVaapiFileBrowser::ProcessBookmarkListKey(eKeys Key) -> eOSState {
    const int row = SubMenu()->Current() - 1; // before the base closes the list on kBack
    const eOSState state = cOsdMenu::ProcessKey(Key);
    if (state != osUser1) {
        return state == osUnknown ? osContinue : state; // keys the list ignores must not reach the browser
    }
    if (row < 0 || static_cast<size_t>(row) >= bookmarks.size()) [[unlikely]] {
        return osContinue;
    }
    const std::string uri = bookmarks.at(static_cast<size_t>(row)).uri;
    CloseSubMenu(false);
    if (!ShowFile(uri)) {
        // Offline media (PruneBookmarks() keeps it) or a file the browser hides; the old listing stays.
        Display();
        Skins.Message(mtError, tr("File not found"));
    }
    return osContinue;
}

// ============================================================================
// === DIRECTORY LISTING ===
// ============================================================================

[[nodiscard]] auto cVaapiFileBrowser::BuildFullPath(const BrowserEntry &entry) const -> std::string {
    if (entry.kind == EntryKind::Parent) {
        if (currentDir == "/" || currentDir.empty()) {
            return "/";
        }
        return Dirname(currentDir);
    }
    return currentDir + (currentDir.back() == '/' ? "" : "/") + entry.name;
}

[[nodiscard]] auto cVaapiFileBrowser::ListDirectory(const std::string &dir, std::string_view focus) -> bool {
    // Menu order, as in typical file managers:
    //   [..]            parent (except at "/")
    //   [<dir>]         subdirectories, alphabetical
    //   # <playlist>    .m3u/.m3u8 files, alphabetical
    //   <file>          video, audio and picture files, alphabetical
    // On an opendir failure only [..] remains, so the user can still leave an unreadable directory.
    // Built aside: a missing focus row must leave the shown listing intact.
    std::error_code ec;
    const auto canonical = std::filesystem::canonical(dir, ec);
    std::string listedDir = ec ? dir : canonical.string();
    std::vector<BrowserEntry> listed;
    if (listedDir != "/") {
        listed.push_back({.kind = EntryKind::Parent, .name = ".."});
    }

    DIR *d = ::opendir(listedDir.c_str());
    if (d == nullptr) {
        esyslog("vaapivideo/mediaplayer: opendir('%s') failed: %s", listedDir.c_str(), std::strerror(errno));
    } else {
        std::vector<BrowserEntry> dirs;
        std::vector<BrowserEntry> files;
        std::vector<BrowserEntry> playlists;

        while (true) {
            errno = 0;
            dirent *de = ::readdir(d);
            if (de == nullptr) {
                break;
            }
            std::string name = de->d_name;
            if (name.empty() || name.front() == '.') {
                continue;
            }
            std::string full = listedDir;
            if (full.back() != '/') {
                full += '/';
            }
            full += name;
            std::error_code statEc;
            // fileStatus, not `status`: that would shadow cOsdMenu::status.
            const auto fileStatus = std::filesystem::status(full, statEc);
            if (statEc) {
                continue;
            }
            if (fileStatus.type() == std::filesystem::file_type::directory) {
                dirs.push_back({.kind = EntryKind::Directory, .name = std::move(name)});
            } else if (fileStatus.type() == std::filesystem::file_type::regular) {
                // file_size() can fail on its own (a race with a delete); the entry still lists, size 0.
                std::error_code sizeEc;
                const std::uintmax_t bytes = std::filesystem::file_size(full, sizeEc);
                const std::uintmax_t size = sizeEc ? 0 : bytes;
                if (IsPlaylistUri(name)) {
                    playlists.push_back({.kind = EntryKind::Playlist, .name = std::move(name), .size = size});
                } else if (IsMediaUri(name)) {
                    files.push_back({.kind = EntryKind::Video, .name = std::move(name), .size = size});
                } else if (IsAudioUri(name)) {
                    files.push_back({.kind = EntryKind::Audio, .name = std::move(name), .size = size});
                } else if (IsPictureUri(name)) {
                    files.push_back({.kind = EntryKind::Picture, .name = std::move(name), .size = size});
                }
            }
        }
        // readdir returns nullptr at the end (errno untouched, reset before each call) and on error.
        if (errno != 0) {
            esyslog("vaapivideo/mediaplayer: readdir('%s') failed: %s", listedDir.c_str(), std::strerror(errno));
        }
        if (::closedir(d) != 0) {
            esyslog("vaapivideo/mediaplayer: closedir('%s') failed: %s", listedDir.c_str(), std::strerror(errno));
        }

        std::ranges::sort(dirs, {}, &BrowserEntry::name);
        std::ranges::sort(playlists, {}, &BrowserEntry::name);
        std::ranges::sort(files, {}, &BrowserEntry::name);

        for (auto &e : dirs) {
            listed.push_back(std::move(e));
        }
        for (auto &e : playlists) {
            listed.push_back(std::move(e));
        }
        for (auto &e : files) {
            listed.push_back(std::move(e));
        }
    }

    // A dot file or an extension the browser does not show has no row.
    const auto focusRow = std::ranges::find_if(listed, [focus](const BrowserEntry &entry) -> bool {
        return !focus.empty() && entry.kind != EntryKind::Parent && entry.kind != EntryKind::Directory &&
               entry.name == focus;
    });
    if (!focus.empty() && focusRow == listed.end()) {
        return false;
    }
    const int focusIndex = focusRow == listed.end() ? -1 : static_cast<int>(focusRow - listed.begin());

    Clear();
    currentDir = std::move(listedDir);
    entries = std::move(listed);
    SetTitle(cString::sprintf("%s: %s", tr("Mediaplayer"), currentDir.c_str()));
    for (const auto &entry : entries) {
        const std::string name = PrintableName(entry.name);
        cString label;
        switch (entry.kind) {
            case EntryKind::Parent:
                label = cString::sprintf("[..]");
                break;
            case EntryKind::Directory:
                label = cString::sprintf("[%s]", name.c_str());
                break;
            case EntryKind::Playlist:
                label = cString::sprintf("# %s", name.c_str());
                break;
            case EntryKind::Video:
            case EntryKind::Audio:
            case EntryKind::Picture:
                // Inline, not a \t column: without SetCols the skin draws only the first tab column.
                label = cString::sprintf("%s  (%s)", name.c_str(), *FormatSizeMb(entry.size));
                break;
        }
        Add(new cOsdItem(label, osUnknown));
    }
    if (focusIndex >= 0) {
        SetCurrent(Get(focusIndex)); // before Display(): drawn once, cursor in place
    }
    Display();
    RefreshRowHints(); // after Display(), which picks the first row when none is current
    return true;
}

auto cVaapiFileBrowser::LoadDirectory(const std::string &dir) -> void {
    (void)ListDirectory(dir, {}); // cannot fail without a focus
}

auto cVaapiFileBrowser::ReloadKeepingRow() -> void {
    const int row = Current();
    LoadDirectory(currentDir);
    if (!entries.empty()) {
        SetCurrent(Get(std::min(row, static_cast<int>(entries.size()) - 1)));
        RefreshRowHints();
        Display();
    }
}

// ============================================================================
// === SELECTION ===
// ============================================================================

[[nodiscard]] auto cVaapiFileBrowser::GetSelectedEntry() const -> const BrowserEntry * {
    const int idx = Current();
    if (idx < 0 || static_cast<size_t>(idx) >= entries.size()) {
        return nullptr;
    }
    return &entries.at(static_cast<size_t>(idx));
}

[[nodiscard]] auto cVaapiFileBrowser::GetSelectedResumeMs() const -> int {
    const auto *entry = GetSelectedEntry();
    if (entry == nullptr || (entry->kind != EntryKind::Video && entry->kind != EntryKind::Audio) || bookmarks.empty()) {
        return 0;
    }
    // Bookmarks carry the canonical path: a symlinked file is found under its target.
    const auto it = std::ranges::find(bookmarks, NormalizeBookmarkUri(BuildFullPath(*entry)), &MediaBookmark::uri);
    return it != bookmarks.end() ? it->positionMs : 0;
}

auto cVaapiFileBrowser::RefreshRowHints() -> void {
    // SetHelp() and SetStatus() repaint, so each is skipped while its content is unchanged.
    constexpr int kDeleteKey = 1;
    constexpr int kBookmarksKey = 2;
    const int keys = (GetSelectedDeletableEntry() != nullptr ? kDeleteKey : 0) |
                     (!bookmarks.empty() && !IsFolderDeleteRunning() ? kBookmarksKey : 0);
    if (keys != helpKeys) {
        helpKeys = keys;
        SetHelp(nullptr, nullptr, (keys & kDeleteKey) != 0 ? trVDR("Button$Delete") : nullptr,
                (keys & kBookmarksKey) != 0 ? tr("Button$Bookmarks") : nullptr);
    }
    if (const int resumeMs = GetSelectedResumeMs(); resumeMs != statusResumeMs) {
        // Clear before redrawing: LCARS saves the area under a message and restores it on clear, so text over
        // text would bring the old one back.
        if (statusResumeMs > 0) {
            SetStatus(nullptr);
        }
        statusResumeMs = resumeMs;
        if (resumeMs > 0) {
            SetStatus(*cString::sprintf(tr("Resume at %s"), *FormatHms(resumeMs)));
        }
    }
}

[[nodiscard]] auto cVaapiFileBrowser::ShowFile(const std::string &uri) -> bool {
    if (HasUrlScheme(uri)) {
        return false;
    }
    // The folder resolved like currentDir, the name as given: a symlinked file keeps its own row.
    std::error_code ec;
    return std::filesystem::is_regular_file(uri, ec) && !ec && ListDirectory(Dirname(uri), Basename(uri));
}

// ============================================================================
// === DELETE ===
// ============================================================================

auto cVaapiFileBrowser::DeleteSelected() -> void {
    const auto *entry = GetSelectedDeletableEntry();
    if (entry == nullptr) {
        return;
    }
    const bool isDirectory = entry->kind == EntryKind::Directory;
    const std::string name = entry->name;
    const std::string fullPath = BuildFullPath(*entry);
    const cString prompt = cString::sprintf(tr("Delete %s?"), name.c_str());

    // Pinned before the prompt; the delete uses this descriptor, not the path. currentDir is canonical, so a
    // symlink in it now was planted after the listing, and following it could leave the media root.
    cFile parent;
    if (!parent.Open(OpenAt2(AT_FDCWD, currentDir.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC, RESOLVE_NO_SYMLINKS))) {
        ReportDeleteFailure(fullPath, {errno, std::generic_category()});
        return;
    }
    // Refused before the prompt: confirming would only lead to an error.
    if (isDirectory) {
        if (const std::error_code obstacle = FolderDeleteObstacle(parent, name.c_str()); obstacle) {
            ReportDeleteFailure(fullPath, obstacle);
            return;
        }
    }
    if (!Interface->Confirm(prompt)) {
        Display(); // the prompt drew over the status line
        return;
    }

    if (isDirectory) {
        // Off the main thread (see cTreeRemover); ProcessKey() relists when it is done.
        const int workerFd = ::fcntl(parent, F_DUPFD_CLOEXEC, 0);
        if (workerFd < 0) {
            ReportDeleteFailure(fullPath, {errno, std::generic_category()});
            return;
        }
        auto job = std::make_unique<cTreeRemover>(workerFd, name, fullPath);
        if (!job->Start()) {
            ReportDeleteFailure(fullPath, std::make_error_code(std::errc::resource_unavailable_try_again));
            return;
        }
        FolderDeleteJob() = std::move(job);
        ForgetBookmarks(fullPath);
        bookmarks = ReadBookmarks();
        SetNeedsFastResponse(true);
        RefreshRowHints(); // no Delete button while it runs
        return;
    }

    // Not std::filesystem::remove(): it would also delete an empty directory that took the name during the
    // prompt, and report a vanished file as success.
    if (::unlinkat(parent, name.c_str(), 0) != 0) {
        ReportDeleteFailure(fullPath, {errno, std::generic_category()});
        return;
    }
    isyslog("vaapivideo/mediaplayer: deleted '%s'", fullPath.c_str());
    ForgetBookmarks(fullPath);
    bookmarks = ReadBookmarks();
    ReloadKeepingRow();
}

[[nodiscard]] auto cVaapiFileBrowser::GetSelectedDeletableEntry() const -> const BrowserEntry * {
    // One at a time: a second delete could reach into the tree being emptied.
    if (IsFolderDeleteRunning() || !RelativeToRoot(currentDir, mediaRoot)) {
        return nullptr;
    }
    const auto *entry = GetSelectedEntry();
    if (entry == nullptr || entry->kind == EntryKind::Parent) {
        return nullptr;
    }
    // Recursive, so not with root "/" (no --media-dir): the whole system would be in reach.
    if (entry->kind == EntryKind::Directory && mediaRoot == "/") {
        return nullptr;
    }
    return entry;
}

auto cVaapiFileBrowser::ReportDeleteFailure(const std::string &fullPath, const std::error_code &ec) -> void {
    esyslog("vaapivideo/mediaplayer: failed to delete '%s': %s", fullPath.c_str(), ec.message().c_str());
    Skins.Message(mtError, cString::sprintf(tr("Delete failed: %s"), ec.message().c_str()));
    ReloadKeepingRow(); // a failure may mean the entry is already gone
}
