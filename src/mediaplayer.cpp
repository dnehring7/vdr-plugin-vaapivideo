// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file mediaplayer.cpp
 * @brief Integrated mediaplayer: libavformat demux feeding cVaapiDevice directly.
 *
 * Packets go from cVaapiMediaSource to cVaapiDevice::SubmitVideoPacket() and SubmitAudioPacket(): past the PES path of
 * live TV and recordings, but through the same decoder, display and audio threads.
 *
 * Trick play mirrors cDvbPlayer's state machine: forward keeps the linear demux (the decoder's FF filter picks the
 * keyframes), reverse steps from keyframe to keyframe with av_seek_frame(), as there is no VDR index file.
 *
 * Invariants:
 *   1. Release sourceMutex before OpenCurrentEntry() and CloseCurrentEntry(): they lock it themselves, and a relock,
 *      which cMutex allows, would hold it across a blocking open.
 *   2. cVaapiControl owns the player; cControl holds a borrowed alias, nulled before the player is deleted.
 *   3. cVaapiMediaSource emits a zero-based 90 kHz timeline, so position and seek math holds for any start_time.
 *   4. Network I/O is interruptible: InterruptOnStop() polls cVaapiPlayer::stopping and cVaapiPlayer::ioInterrupt.
 *   5. sourceMutex may be held across blocking reads and seeks, so the main thread never takes it but reads atomics and
 *      snapshots, and the demux thread opens every entry, the first included: a stalled network read would freeze VDR's
 *      main loop.
 */

#include "mediaplayer.h"
#include "audio.h"
#include "common.h"
#include "config.h"
#include "device.h"
#include "image.h"
#include "kms.h"
#include "stream.h"
#include "subtitle.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

// POSIX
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

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

// --- Demux and seek ---
/// Farthest look back for a keyframe in a stream without an index, in seconds. Encoders put one every 10 s by default.
constexpr int MEDIAPLAYER_SEEK_LOOKBACK_MAX_S = 32;

// --- Demux loop ---
/// Demux back-off while the device queues are full.
constexpr int MEDIAPLAYER_FEED_SLEEP_MS = 5;
/// Demux back-off without work to do.
constexpr int MEDIAPLAYER_IDLE_SLEEP_MS = 5;
/// Highest lead (90 kHz) of the submitted audio over the audio master clock: a file reads far faster than real time and
/// would overrun the decoder queue and jitterBuffer. DECODER_RESERVE_CAPACITY bounds the video depth; 1.5 s, as 1 s
/// would not fill that reserve (~1.3 s) when interlaced content deinterlaces to 50 fps.
constexpr int64_t MEDIAPLAYER_LOOKAHEAD_MAX_90K = 135000;
/// Re-check while paused, the safety net for a missed broadcast.
constexpr int MEDIAPLAYER_PAUSE_WAKE_MS = 100;

// --- Playlist entries ---
/// A lone audio file shorter than this starts over: a song is heard again, an audiobook or a concert resumes.
constexpr int MEDIAPLAYER_AUDIO_RESUME_MIN_MS = 20 * 60 * 1000;
/// Limits of the tail drain (cVaapiPlayer::DrainTailAtEof()): at EOF up to ~5 s of frames are still queued. The stall
/// limit must exceed one frame interval; the timeout is the backstop against a wedged pipeline.
///@{
constexpr int MEDIAPLAYER_DRAIN_STALL_MS = 1500;
constexpr int MEDIAPLAYER_DRAIN_TIMEOUT_MS = 20000;
///@}

// --- Still pictures ---
/// Time each picture stays up in a slideshow.
constexpr int MEDIAPLAYER_SLIDE_MS = 5000;

// --- Trick play ---
/// Reverse stepping: the next seek target lies 1 ms below the keyframe shown last, and another 0.5 s back when a coarse
/// container seek lands on that keyframe again.
///@{
constexpr int64_t MEDIAPLAYER_REVERSE_EPSILON_90K = 90;
constexpr int64_t MEDIAPLAYER_REVERSE_RETRY_90K = 45000;
///@}

// --- Track switching ---
/// VDR's audio track slots; a track beyond them cannot be listed or selected.
constexpr int MEDIAPLAYER_AUDIO_TRACK_CAPACITY = static_cast<int>(ttAudioLast) - static_cast<int>(ttAudioFirst) + 1;

// --- Replay bar ---
/// Time between two repaints of the replay bar while no key is pressed.
constexpr int MEDIAPLAYER_OSD_REFRESH_MS = 500;
/// Replay-bar auto-hide delay after a key event.
constexpr int MEDIAPLAYER_OSD_TIMEOUT_S = 4;

// --- Key handlers ---
/// Prev within this time of an entry's start goes to the previous entry, later it restarts this one.
constexpr int MEDIAPLAYER_PREV_WINDOW_MS = 3000;
/// Seek distance of the Green/Yellow and the Left/Right keys.
///@{
constexpr int MEDIAPLAYER_SEEK_LONG_MS = 60000;
constexpr int MEDIAPLAYER_SEEK_SHORT_MS = 10000;
///@}

} // namespace

// ============================================================================
// === PLAYLISTS ===
// ============================================================================

namespace {

// File-browser extensions (lowercase, with the dot). Adding one claims that the whole decode path supports it.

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

/// Listed as playlists; StartPlayback() expands them.
constexpr std::array<std::string_view, 2> MEDIAPLAYER_PLAYLIST_EXTENSIONS{{".m3u", ".m3u8"}};

/// Cap on a playlist read into memory: any huge file may be misnamed .m3u.
constexpr size_t MEDIAPLAYER_PLAYLIST_LIMIT_BYTES = size_t{8} * 1024 * 1024;

/// Deleter for the playlist file.
struct FreeFile {
    auto operator()(FILE *file) const noexcept -> void { (void)std::fclose(file); } ///< Only read: an error is harmless
};

/// An AVERROR as a fault: a caller must tell "gone" from "try again" from "never".
[[nodiscard]] auto AvFault(int error) -> MediaplayerFault {
    MediaplayerError code = MediaplayerError::ReadFailed;
    switch (error) {
        case AVERROR(ENOENT):
        case AVERROR(ENOTDIR):
        case AVERROR_HTTP_NOT_FOUND:
            code = MediaplayerError::NotFound;
            break;
        case AVERROR(EACCES):
        case AVERROR(EPERM):
        case AVERROR_HTTP_FORBIDDEN:
        case AVERROR_HTTP_UNAUTHORIZED:
            code = MediaplayerError::NoAccess;
            break;
        case AVERROR_DECODER_NOT_FOUND:
        case AVERROR_DEMUXER_NOT_FOUND:
        case AVERROR_INVALIDDATA:
        case AVERROR_PATCHWELCOME:
        case AVERROR_PROTOCOL_NOT_FOUND:
        case AVERROR_STREAM_NOT_FOUND:
            code = MediaplayerError::Unplayable;
            break;
        default:
            break;
    }
    return {.code = code, .text = AvErr(error).data()};
}

/// Last path component; the whole string when it has no '/'.
[[nodiscard]] auto Basename(std::string_view path) -> std::string {
    if (const auto pos = path.find_last_of('/'); pos != std::string_view::npos) {
        return std::string{path.substr(pos + 1)};
    }
    return std::string{path};
}

/// POSIX dirname(): "/" for "/media", "." for a path without a slash. The browser walks up to "/" with it.
[[nodiscard]] auto Dirname(std::string_view path) -> std::string {
    // Trailing slashes first; a lone "/" stays.
    while (path.size() > 1 && path.back() == '/') {
        path.remove_suffix(1);
    }
    if (const auto pos = path.find_last_of('/'); pos != std::string_view::npos) {
        return pos == 0 ? std::string{"/"} : std::string{path.substr(0, pos)};
    }
    return ".";
}

/// AvFault() for an errno value.
[[nodiscard]] auto ErrnoFault(int error) -> MediaplayerFault { return AvFault(AVERROR(error)); }

/// True for "scheme://...", also an unknown scheme, which libavformat then reports as "Protocol not found", not as a
/// missing file.
[[nodiscard]] auto HasUrlScheme(std::string_view path) noexcept -> bool {
    const size_t colon = path.find(':');
    return colon != std::string_view::npos && colon > 0 && path.substr(colon).starts_with("://") &&
           std::ranges::all_of(path.substr(0, colon), [](char c) noexcept -> bool {
               return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '+' || c == '-' || c == '.';
           });
}

/// Case-insensitive suffix test: ".MKV" counts as ".mkv".
[[nodiscard]] auto HasExtension(std::string_view path, std::string_view extension) noexcept -> bool {
    if (path.size() < extension.size()) {
        return false;
    }
    return IsEqualIgnoringCase(path.substr(path.size() - extension.size()), extension);
}

/// True for a picture extension this build decodes (case-insensitive). A URL is judged by its path, as a query or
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
    return std::ranges::any_of(MEDIAPLAYER_PICTURE_EXTENSIONS, [path](std::string_view extension) noexcept -> bool {
        return HasExtension(path, extension);
    });
}

/// Picture file named by MEDIAPLAYER_COVER_STEMS (any case, in that preference) in the folder of the local file @p uri;
/// empty without one.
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
    return std::ranges::any_of(MEDIAPLAYER_AUDIO_EXTENSIONS, [path](std::string_view extension) noexcept -> bool {
        return HasExtension(path, extension);
    });
}

/// True when the m3u8 @p text is HLS, whose rows are segments, not entries.
[[nodiscard]] auto IsHlsManifest(std::string_view text) noexcept -> bool {
    return text.find("#EXT-X-STREAM-INF") != std::string_view::npos ||
           text.find("#EXT-X-TARGETDURATION") != std::string_view::npos;
}

/// True for a file-browser video extension (case-insensitive) or a URL ("scheme://").
[[nodiscard]] auto IsMediaUri(std::string_view path) noexcept -> bool {
    if (HasUrlScheme(path)) {
        return true;
    }
    return std::ranges::any_of(MEDIAPLAYER_MEDIA_EXTENSIONS, [path](std::string_view extension) noexcept -> bool {
        return HasExtension(path, extension);
    });
}

/// True for a local FIFO: its open() would wait for a writer, out of reach of the interrupt callback, and hang Stop.
[[nodiscard]] auto IsNamedPipe(std::string_view path) -> bool {
    std::error_code ec;
    return !HasUrlScheme(path) && std::filesystem::is_fifo(std::filesystem::path{path}, ec);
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

/// True when @p text, the start of what the URL @p uri serves, is a plain playlist.
[[nodiscard]] auto IsPlaylistText(std::string_view text, std::string_view uri) -> bool {
    uri = uri.substr(0, uri.find_first_of("?#"));
    const bool isNamedSo =
        std::ranges::any_of(MEDIAPLAYER_PLAYLIST_EXTENSIONS,
                            [uri](std::string_view extension) -> bool { return HasExtension(uri, extension); });
    return (isNamedSo || text.find("#EXTM3U") != std::string_view::npos) && !IsHlsManifest(text) &&
           text.find('\0') == std::string_view::npos && !Trim(text).starts_with('<'); // an HTML error page
}

/// True for a local @c .m3u / @c .m3u8 path (case-insensitive); a URL goes to libavformat instead.
[[nodiscard]] auto IsPlaylistUri(std::string_view path) noexcept -> bool {
    // A URL goes to libavformat, which reads HLS; ExpandPlaylistUrl() covers the plain playlists.
    if (HasUrlScheme(path)) {
        return false;
    }
    return std::ranges::any_of(MEDIAPLAYER_PLAYLIST_EXTENSIONS, [path](std::string_view extension) noexcept -> bool {
        return HasExtension(path, extension);
    });
}

/// The regular, not hidden files of @p dir that @p isKind accepts, in browser order; empty when unreadable.
[[nodiscard]] auto ListFiles(const std::string &dir, const std::function<bool(std::string_view)> &isKind)
    -> std::vector<PlaylistEntry> {
    const std::string prefix = dir.ends_with('/') ? dir : dir + '/';
    std::vector<PlaylistEntry> files;
    std::error_code ec;
    for (std::filesystem::directory_iterator it{dir, ec}, end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        std::error_code typeEc;
        if (!name.starts_with('.') && isKind(name) && it->is_regular_file(typeEc)) {
            files.push_back({.title = name, .uri = prefix + name});
        }
    }
    if (ec) {
        return {};
    }
    std::ranges::sort(files, {}, &PlaylistEntry::title);
    return files;
}

/// A folder as a playlist: its songs, else its videos, else its pictures, so an album's cover is not an entry.
[[nodiscard]] auto ListFolder(const std::string &dir) -> std::vector<PlaylistEntry> {
    for (const auto &isKind :
         std::array<std::function<bool(std::string_view)>, 3>{IsAudioUri, IsMediaUri, IsPictureUri}) {
        if (auto files = ListFiles(dir, isKind); !files.empty()) {
            return files;
        }
    }
    return {};
}

/// @p uri (a local song or picture) and its folder's files of that kind in browser order, so an album plays on and
/// pictures run as a slideshow; else empty. @p uri keeps its spelling, as StartPlayback() looks it up.
[[nodiscard]] auto ListFolderOfKind(const std::string &uri) -> std::vector<PlaylistEntry> {
    const bool isAudio = IsAudioUri(uri);
    if (HasUrlScheme(uri) || (!isAudio && !IsPictureUri(uri))) {
        return {};
    }
    auto folder = isAudio ? ListFiles(Dirname(uri), IsAudioUri) : ListFiles(Dirname(uri), IsPictureUri);
    const auto selected = std::ranges::find(folder, Basename(uri), &PlaylistEntry::title);
    if (selected == folder.end()) {
        return {};
    }
    selected->uri = uri;
    return folder;
}

/// The path a "file:" URL names, the form bookmarks, folders and playlists know; any other @p uri unchanged.
[[nodiscard]] auto StripFileScheme(std::string_view uri) -> std::string {
    constexpr std::string_view kFileScheme = "file:";
    if (!IsEqualIgnoringCase(uri.substr(0, kFileScheme.size()), kFileScheme)) {
        return std::string{uri};
    }
    uri.remove_prefix(kFileScheme.size());
    if (uri.starts_with("//")) {
        uri.remove_prefix(2);
    }
    return std::string{uri};
}

/// The URI of the playlist row @p row: a relative one starts at the folder of @p playlist, a path or URL.
[[nodiscard]] auto ResolvePlaylistRow(std::string_view row, std::string_view playlist) -> std::string {
    if (HasUrlScheme(row) || IsEqualIgnoringCase(row.substr(0, 5), "file:")) {
        return StripFileScheme(row);
    }
    if (!HasUrlScheme(playlist)) {
        return row.starts_with('/') ? std::string{row} : std::format("{}/{}", Dirname(playlist), row);
    }
    playlist = playlist.substr(0, playlist.find_first_of("?#"));
    const size_t host = playlist.find("://") + 3;
    const size_t root = std::min(playlist.find('/', host), playlist.size()); // the end for "http://host"
    if (row.starts_with('/')) {
        return std::format("{}{}", playlist.substr(0, root), row);
    }
    // ".." is resolved here: a server need not understand it.
    std::string_view folder = playlist.substr(0, std::max(root, playlist.rfind('/')));
    for (; row.starts_with("../"); row.remove_prefix(3)) {
        folder = folder.substr(0, std::max(root, folder.rfind('/')));
    }
    return std::format("{}/{}", folder, row);
}

/// The rows of the m3u text @p content, read from @p playlist (a path or URL). `#EXTINF:duration,title` titles the next
/// URI, else the title stays empty; other `#` lines are skipped.
[[nodiscard]] auto ParseM3u(std::string_view content, std::string_view playlist) -> std::vector<PlaylistEntry> {
    std::vector<PlaylistEntry> rows;
    // An editor's byte-order mark would become part of the first line.
    constexpr std::string_view kUtf8Bom = "\xEF\xBB\xBF";
    if (content.starts_with(kUtf8Bom)) {
        content.remove_prefix(kUtf8Bom.size());
    }
    std::string pendingTitle;
    while (!content.empty()) {
        const auto newline = content.find('\n');
        const auto line = Trim(content.substr(0, newline));
        content = (newline == std::string_view::npos) ? std::string_view{} : content.substr(newline + 1);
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
        rows.push_back({.title = std::exchange(pendingTitle, {}), .uri = ResolvePlaylistRow(line, playlist)});
    }
    return rows;
}

/// Read the local playlist @p path into @p rows. The fault when it cannot be read or has no entry.
[[nodiscard]] auto LoadPlaylist(const std::string &path, std::vector<PlaylistEntry> &rows) -> MediaplayerFault {
    // Canonical: relative URIs resolve against the playlist's real directory, not a symlink's.
    std::error_code ec;
    const auto canonical = std::filesystem::canonical(path, ec);
    const std::unique_ptr<FILE, FreeFile> file{ec ? nullptr : std::fopen(canonical.c_str(), "r")};
    if (!file) {
        return ErrnoFault(ec ? ec.value() : errno);
    }
    // Read whole: a fixed fgets() buffer would split a long URL into two entries, and a truncated read would pass for a
    // short playlist.
    std::string content;
    std::array<char, 4096> chunk{};
    while (std::feof(file.get()) == 0) {
        const size_t count = std::fread(chunk.data(), 1, chunk.size(), file.get());
        if (std::ferror(file.get()) != 0) {
            return ErrnoFault(errno);
        }
        content.append(chunk.data(), count);
        if (content.size() > MEDIAPLAYER_PLAYLIST_LIMIT_BYTES) {
            return {.code = MediaplayerError::Unplayable, .text = "playlist too large"};
        }
    }
    // Binary data misnamed .m3u: no playlist has a NUL, which would truncate the URIs for C-string consumers.
    if (content.find('\0') != std::string::npos) {
        return {.code = MediaplayerError::Unplayable, .text = "not a playlist (binary data)"};
    }
    if (IsHlsManifest(content)) {
        rows.push_back({.title = Basename(path), .uri = canonical.native()});
        return {};
    }
    rows = ParseM3u(content, canonical.native());
    if (rows.empty()) {
        return {.code = MediaplayerError::Unplayable, .text = "empty playlist"};
    }
    for (PlaylistEntry &row : rows) {
        if (row.title.empty()) {
            row.title = Basename(RedactUri(row.uri));
        }
    }
    isyslog("vaapivideo/mediaplayer: loaded playlist '%s' -- entries=%zu", canonical.c_str(), rows.size());
    return {};
}

/// The canonical path, on which bookmarks key. URLs and unresolvable paths pass through.
[[nodiscard]] auto NormalizeBookmarkUri(std::string uri) -> std::string {
    if (uri.empty() || HasUrlScheme(uri)) {
        return uri;
    }
    std::error_code ec;
    const auto canonical = std::filesystem::canonical(uri, ec);
    return ec ? uri : canonical.string();
}

} // namespace

// ============================================================================
// === BOOKMARKS ===
// ============================================================================

namespace {
/// Set while vaapiConfig.bookmarks differs from setup.conf on disk.
[[nodiscard]] auto BookmarkDirty() -> bool & {
    static bool dirty = false;
    return dirty;
}

/// Guards vaapiConfig.bookmarks and BookmarkDirty(), which the demux thread and VDR's SVDRP thread (its PLAY ends the
/// control) write too. Function-local, as a global's constructor could throw.
[[nodiscard]] auto BookmarkMutex() -> cMutex & {
    static cMutex mutex;
    return mutex;
}

/// The filled slots in order, first entry per URI. BookmarkMutex() held.
[[nodiscard]] auto ReadBookmarksLocked() -> std::vector<MediaBookmark> {
    std::vector<MediaBookmark> list;
    for (const MediaBookmark &bookmark : vaapiConfig.bookmarks) {
        if (!bookmark.uri.empty() && std::ranges::find(list, bookmark.uri, &MediaBookmark::uri) == list.end()) {
            list.push_back(bookmark);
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
        FlushBookmarks();
    }
}

/// Drop the bookmarks of @p path and of everything under it. Main thread only.
auto DropBookmarksUnder(const std::string &path) -> void {
    DropBookmarks([&path](const MediaBookmark &bookmark) -> bool {
        return bookmark.uri.starts_with(path) &&
               (bookmark.uri.size() == path.size() || bookmark.uri.at(path.size()) == '/');
    });
}

/// Drop the bookmarks of deleted or renamed local files. Those in a missing or empty folder stay, as it may be offline
/// media: an unmounted disk leaves its empty mount point. Main thread only.
auto DropMissingBookmarks() -> void {
    // Checked unlocked; dropped by URI, which keeps a bookmark staged meanwhile.
    std::vector<std::string> gone;
    for (const MediaBookmark &bookmark : ReadBookmarks()) {
        std::error_code ec;
        const std::string folder = Dirname(bookmark.uri);
        if (!HasUrlScheme(bookmark.uri) && !std::filesystem::is_regular_file(bookmark.uri, ec) &&
            std::filesystem::is_directory(folder, ec) && !std::filesystem::is_empty(folder, ec) && !ec) {
            gone.push_back(bookmark.uri);
        }
    }
    if (gone.empty()) {
        return;
    }
    isyslog("vaapivideo/mediaplayer: dropping %zu bookmark(s) of deleted files", gone.size());
    DropBookmarks(
        [&gone](const MediaBookmark &bookmark) -> bool { return std::ranges::find(gone, bookmark.uri) != gone.end(); });
}

/// Where the browser puts its cursor: the entry or playlist played last. BookmarkMutex() held.
[[nodiscard]] auto LastPlayedUri() -> std::string & {
    static std::string uri;
    return uri;
}

/// LastPlayedUri(); empty before the first playback.
[[nodiscard]] auto ReadLastPlayedUri() -> std::string {
    const cMutexLock lock(&BookmarkMutex());
    return LastPlayedUri();
}

/// Make @p bookmark the latest and save: at once on the main thread, as VDR's emergency exit skips Setup.Save(), else
/// by Housekeeping(). Position 0 is no resume point and drops the URI's old one. An empty URI (no entry open) only
/// saves what the demux thread staged.
auto SaveBookmark(const MediaBookmark &bookmark) -> void {
    bool onMainThread = false;
    {
        const cMutexLock lock(&BookmarkMutex());
        if (!bookmark.uri.empty()) {
            const std::vector<MediaBookmark> list = ReadBookmarksLocked();
            std::vector<MediaBookmark> next = list;
            std::erase_if(next, [&bookmark](const MediaBookmark &e) -> bool { return e.uri == bookmark.uri; });
            if (bookmark.positionMs > 0) {
                next.insert(next.begin(), bookmark);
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
        FlushBookmarks();
    }
}

/// Set the browser's cursor to @p uri (LastPlayedUri()).
auto SetLastPlayedUri(const std::string &uri) -> void {
    const cMutexLock lock(&BookmarkMutex());
    LastPlayedUri() = uri;
}
} // namespace

auto FlushBookmarks() -> void {
    // Main thread only: VDR's setup store has no lock.
    decltype(vaapiConfig.bookmarks) slots;
    {
        const cMutexLock lock(&BookmarkMutex());
        if (!BookmarkDirty()) {
            return;
        }
        slots = vaapiConfig.bookmarks;
    }
    // SetupStore() only sets the keys, Setup.Save() writes the file. Until then the dirty flag stays set, for a retry.
    auto *plugin = cPluginManager::GetPlugin(PLUGIN_NAME);
    if (plugin == nullptr) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: cannot save bookmarks -- plugin instance missing");
        return;
    }
    for (size_t i = 0; i < slots.size(); ++i) {
        const std::string key = std::format("Bookmark{}", i + 1);
        if (slots.at(i).uri.empty()) {
            plugin->SetupStore(key.c_str()); // deletes the key, or the emptied slot would return on restart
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
            BookmarkDirty() = false; // newer bookmarks staged meanwhile stay dirty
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
/// Shared by starts, commands, the main-thread hook and ending controls: SVDRP commands stage starts and end controls
/// off the main thread.
struct RemoteState {
    cMutex mutex;                           ///< Guards the members below; a leaf
    std::vector<MediaplayerServiceV1> ends; ///< Idle states of ended playbacks, for the hook to announce
    MediaplayerServiceV1 idle;              ///< The state while nothing plays: how the last playback ended
    /// State in the hook's last pass, for Status off the main thread: there cControl::Control() gives up after 100 ms
    /// (a false Idle), and GetReplayMode() reads VDR's Setup, which menus write unlocked.
    MediaplayerServiceV1 sample;
    uint32_t session{0};                  ///< Number of the latest playback
    std::optional<StagedPlayback> staged; ///< A start for the hook to launch
    std::optional<uint32_t> stopSession;  ///< Session of a playback for the hook to stop
};

/// Bit of @p command in MediaplayerServiceV1::allowedCommands.
[[nodiscard]] constexpr auto CommandBit(MediaplayerCommand command) noexcept -> uint32_t {
    return 1U << static_cast<uint32_t>(command);
}

/// Write @p text into the fixed service field @p field, NUL-padded; cut short at a UTF-8 character boundary.
auto CopyServiceText(std::span<char> field, std::string_view text) -> void {
    size_t length = std::min(text.size(), field.size() - 1);
    while (length > 0 && length < text.size() && (static_cast<unsigned char>(text.at(length)) & 0xC0U) == 0x80U) {
        --length; // a continuation byte: the cut would split a character
    }
    std::fill(std::ranges::copy(text.substr(0, length), field.begin()).out, field.end(), '\0');
}

/// Publish @p ended, the Idle state a playback leaves.
auto RecordEndLocked(RemoteState &remote, MediaplayerServiceV1 ended) -> void {
    ended.allowedCommands = CommandBit(MediaplayerCommand::Status) | CommandBit(MediaplayerCommand::Play);
    remote.idle = ended;
    remote.ends.push_back(ended);
}

/// Take back a staged start, if any, and report its session as ended by @p reason, as its caller waits for it.
[[nodiscard]] auto DropStagedLocked(RemoteState &remote, MediaplayerEnd reason) -> bool {
    if (!remote.staged) {
        return false;
    }
    MediaplayerServiceV1 ended;
    ended.session = remote.staged->session;
    ended.endReason = static_cast<uint32_t>(reason);
    CopyServiceText(ended.source, RedactUri(remote.staged->originUri));
    RecordEndLocked(remote, ended);
    remote.staged.reset();
    return true;
}

/// The primary device, or nullptr when it is another plugin's.
[[nodiscard]] auto FindPrimaryVaapiDevice() noexcept -> cVaapiDevice * {
    auto *primary = cDevice::PrimaryDevice();
    return dynamic_cast<cVaapiDevice *>(primary);
}

/// One-shot flag of RequestBrowserReopen(). Main thread only, so no lock.
[[nodiscard]] auto PendingBrowserReopen() -> bool & {
    static bool pending = false;
    return pending;
}

/// The one RemoteState.
[[nodiscard]] auto Remote() -> RemoteState & {
    static RemoteState remote;
    return remote;
}

/// The state of a start the hook has not launched yet.
[[nodiscard]] auto ReportStaged(const StagedPlayback &staged) -> MediaplayerServiceV1 {
    MediaplayerServiceV1 out;
    const PlaylistEntry &entry = staged.entries.at(staged.startIndex);
    out.allowedCommands = CommandBit(MediaplayerCommand::Status) | CommandBit(MediaplayerCommand::Play) |
                          CommandBit(MediaplayerCommand::Stop);
    out.entry = static_cast<uint32_t>(staged.startIndex + 1);
    out.entryCount = static_cast<uint32_t>(staged.entries.size());
    out.session = staged.session;
    out.state = static_cast<uint32_t>(MediaplayerState::Opening);
    CopyServiceText(out.source, RedactUri(staged.originUri));
    CopyServiceText(out.title, entry.title);
    CopyServiceText(out.entryUri, RedactUri(entry.uri));
    return out;
}

/// Open the file browser instead of live TV on VDR's next MainMenuAction(). VDR main thread only.
auto RequestBrowserReopen() -> void {
    PendingBrowserReopen() = true;
    // CallPlugin() fails only while another plugin call is pending. The flag must not stay then, or an unrelated menu
    // open would show the browser.
    if (!cRemote::CallPlugin(PLUGIN_NAME)) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: cannot reopen the file browser -- CallPlugin busy");
        PendingBrowserReopen() = false;
    }
}

/// Resolve @p request into @p playback: the entries, the one to start with and its position.
[[nodiscard]] auto ResolvePlayback(const PlaybackRequest &request, StagedPlayback &playback) -> MediaplayerFault {
    const std::string &uri = playback.originUri;
    if (uri.empty()) {
        return {.code = MediaplayerError::BadRequest, .text = "no file or URL given"};
    }
    // Checked before the launch, while the caller is there to report it.
    if (const auto *vaapiDevice = FindPrimaryVaapiDevice(); vaapiDevice == nullptr || !vaapiDevice->IsHardwareReady()) {
        return {.code = MediaplayerError::NoDevice, .text = "no ready vaapivideo primary device"};
    }
    // libavformat also has protocols without slashes ("concat:", "bluray:").
    const char *protocol = avio_find_protocol_name(uri.c_str());
    const bool local = !HasUrlScheme(uri) && (protocol == nullptr || std::string_view{protocol} == "file");
    bool isFolder = false;
    if (local) {
        if (::access(uri.c_str(), R_OK) != 0) {
            return ErrnoFault(errno);
        }
        if (IsNamedPipe(uri)) {
            return {.code = MediaplayerError::Unplayable, .text = "a named pipe"};
        }
        std::error_code ec;
        isFolder = std::filesystem::is_directory(uri, ec);
    }
    playback.isPlaylist = !isFolder && local && IsPlaylistUri(uri);
    // Expanded here, so that the origin .m3u stays known as the browser's cursor.
    if (playback.isPlaylist) {
        if (MediaplayerFault fault = LoadPlaylist(uri, playback.entries); fault.code != MediaplayerError::None) {
            return fault;
        }
    } else if (isFolder) {
        playback.entries = ListFolder(uri);
        if (playback.entries.empty()) {
            return {.code = MediaplayerError::Unplayable, .text = "no playable file in the folder"};
        }
    } else {
        if (request.withFolder) {
            playback.entries = ListFolderOfKind(uri);
        }
        if (playback.entries.empty()) {
            playback.entries.push_back({.title = Basename(RedactUri(uri)), .uri = uri});
        }
        // By spelling: two links to one file are two rows.
        const auto selected = std::ranges::find(playback.entries, uri, &PlaylistEntry::uri);
        playback.startIndex = static_cast<size_t>(selected - playback.entries.begin());
        if (!request.title.empty()) {
            selected->title = request.title;
        }
    }

    const bool isList = playback.isPlaylist || isFolder;
    if (request.startEntry > 0) {
        if (!local && request.startEntry > 1) {
            // Its rows are known only once the demux thread has fetched it.
            return {.code = MediaplayerError::BadRequest, .text = "a URL starts at its first entry"};
        }
        if (request.startEntry > playback.entries.size()) {
            return {.code = MediaplayerError::BadRequest,
                    .text = std::format("no entry {} of {}", request.startEntry, playback.entries.size())};
        }
        playback.startIndex = request.startEntry - 1;
    }
    if (request.startPositionMs != 0) {
        playback.startPositionMs = std::max(request.startPositionMs, 0);
        return {};
    }
    // The bookmark of the entry given; for a list without one the latest of any entry.
    const bool anyEntry = isList && request.startEntry == 0;
    const size_t first = anyEntry ? 0 : playback.startIndex;
    const size_t last = anyEntry ? playback.entries.size() : first + 1;
    std::vector<std::string> keys;
    const std::vector<MediaBookmark> bookmarks = ReadBookmarks();
    for (size_t i = first; i < last && !bookmarks.empty(); ++i) {
        keys.push_back(NormalizeBookmarkUri(playback.entries.at(i).uri));
    }
    for (const MediaBookmark &bookmark : bookmarks) {
        if (const auto it = std::ranges::find(keys, NormalizeBookmarkUri(bookmark.uri)); it != keys.end()) {
            playback.startAtBookmark = true;
            playback.startIndex = first + static_cast<size_t>(it - keys.begin());
            playback.startPositionMs = bookmark.positionMs;
            break;
        }
    }
    return {};
}

/// StartPlayback(), with the state of the new session in @p started (optional). One lock over all of it: a start on
/// another thread in between would go unreported, or put its session into this reply.
[[nodiscard]] auto StagePlayback(const PlaybackRequest &request, MediaplayerServiceV1 *started) -> MediaplayerFault {
    StagedPlayback playback;
    playback.originUri = StripFileScheme(request.uri);
    playback.returnPlugin = request.returnPlugin;
    if (MediaplayerFault fault = ResolvePlayback(request, playback); fault.code != MediaplayerError::None) {
        esyslog("vaapivideo/mediaplayer: cannot play '%s' -- %s", RedactUri(request.uri).c_str(), fault.text.c_str());
        return fault;
    }
    RemoteState &remote = Remote();
    const cMutexLock lock(&remote.mutex);
    (void)DropStagedLocked(remote, MediaplayerEnd::Interrupted);
    playback.session = ++remote.session;
    remote.staged = std::move(playback);
    if (started != nullptr) {
        *started = ReportStaged(*remote.staged);
    }
    return {};
}
} // namespace

auto StartPlayback(const PlaybackRequest &request) -> MediaplayerFault { return StagePlayback(request, nullptr); }

auto TakeBrowserReopen() noexcept -> bool { return std::exchange(PendingBrowserReopen(), false); }

// ============================================================================
// === REMOTE CONTROL SERVICE ===
// ============================================================================

namespace {
/// The fields of @p state whose change Mediaplayer-Event-v1.0 announces.
[[nodiscard]] auto EventKey(const MediaplayerServiceV1 &state) noexcept -> std::array<int64_t, 8> {
    return {state.state,      state.kind,          state.session,    state.entry,
            state.audioTrack, state.subtitleTrack, state.trickSpeed, state.endReason};
}

/// Broadcast @p state, unless it is the one announced last. Main thread.
auto AnnounceState(MediaplayerServiceV1 state) -> void {
    static std::array<int64_t, 8> last = EventKey({});
    if (const auto key = EventKey(state); key != last) {
        last = key;
        (void)cPluginManager::CallAllServices("Mediaplayer-Event-v1.0", &state);
    }
}

/// The state now: a staged start, else the running control, else how the last playback ended. Main thread.
[[nodiscard]] auto GetCurrentState() -> MediaplayerServiceV1 {
    MediaplayerServiceV1 state;
    {
        RemoteState &remote = Remote();
        const cMutexLock lock(&remote.mutex);
        if (remote.staged) {
            return ReportStaged(*remote.staged);
        }
        state = remote.idle;
        state.allowedCommands = CommandBit(MediaplayerCommand::Status) | CommandBit(MediaplayerCommand::Play);
    }
    // The lock keeps a Launch() or Shutdown() on another thread from deleting the control.
    cMutexLock lock;
    if (const auto *control = dynamic_cast<const cVaapiControl *>(cControl::Control(lock, true))) {
        state = control->ReportState();
    }
    return state;
}

/// The text of a fixed service field, up to its NUL if it has one.
[[nodiscard]] auto ServiceText(std::span<const char> field) noexcept -> std::string_view {
    return {field.data(), static_cast<size_t>(std::ranges::find(field, '\0') - field.begin())};
}

/// Play: check the request's fields, then start its source; @p reply gets the new session's state.
[[nodiscard]] auto StartRemotePlayback(const MediaplayerServiceV1 &request, MediaplayerServiceV1 &reply)
    -> MediaplayerFault {
    const std::string_view label = ServiceText(request.label);
    const std::string_view pluginName = ServiceText(request.returnPlugin);
    const std::string_view source = ServiceText(request.source);
    if (label.size() == request.label.size() || pluginName.size() == request.returnPlugin.size() ||
        source.size() == request.source.size()) {
        return {.code = MediaplayerError::BadRequest, .text = "a text field lacks its terminating NUL"};
    }
    const char *returnPlugin = nullptr;
    if (!pluginName.empty()) {
        cPlugin *plugin = cPluginManager::GetPlugin(request.returnPlugin.data());
        if (plugin == nullptr) {
            return {.code = MediaplayerError::BadRequest,
                    .text = std::format("no plugin '{}' to return to", pluginName)};
        }
        returnPlugin = plugin->Name(); // not the caller's buffer: cRemote::CallPlugin() keeps the pointer
    }
    return StagePlayback({.returnPlugin = returnPlugin,
                          .startEntry = request.startEntry,
                          .startPositionMs = request.startPositionMs,
                          .title = std::string{label},
                          .uri = std::string{source},
                          .withFolder = request.singleFile == 0},
                         &reply);
}

/// Run @p request's command, any but Status. Only an accepted Play fills @p reply.
[[nodiscard]] auto RunServiceCommand(const MediaplayerServiceV1 &request, MediaplayerServiceV1 &reply)
    -> MediaplayerFault {
    if (request.command > static_cast<uint32_t>(MediaplayerCommand::SelectEntry)) [[unlikely]] {
        return {.code = MediaplayerError::BadRequest, .text = std::format("unknown command {}", request.command)};
    }
    if (cThread::IsMainThread() == 0) [[unlikely]] {
        // The replay state machine belongs to the main thread.
        return {.code = MediaplayerError::WrongThread, .text = "not called on the VDR main thread"};
    }
    const auto command = static_cast<MediaplayerCommand>(request.command);
    if (command == MediaplayerCommand::Play) {
        return StartRemotePlayback(request, reply);
    }
    cMutexLock lock;
    auto *control = dynamic_cast<cVaapiControl *>(cControl::Control(lock, true));
    {
        RemoteState &remote = Remote();
        const cMutexLock remoteLock(&remote.mutex);
        const uint32_t running = control != nullptr ? control->GetSession() : 0;
        const uint32_t current = remote.staged ? remote.staged->session : running;
        if (request.onlySession != 0 && request.onlySession != current) {
            return {.code = MediaplayerError::OtherSession,
                    .text = std::format("session {} no longer runs", request.onlySession)};
        }
        if (command == MediaplayerCommand::Stop) {
            // A staged start is dropped; a playback, even a finished one behind a menu, ends in the hook. One that the
            // dropped start was to replace plays on when the Stop named that start.
            const bool dropped = DropStagedLocked(remote, MediaplayerEnd::Command);
            if (control != nullptr && (!dropped || request.onlySession == 0)) {
                remote.stopSession = running;
            } else if (!dropped) {
                return {.code = MediaplayerError::NoPlayback, .text = "nothing plays"};
            }
            return {};
        }
        if (remote.staged) {
            // What still runs is about to be replaced and must not get a command meant for the new playback.
            return {.code = MediaplayerError::Opening, .text = "the playback still starts"};
        }
    }
    if (control == nullptr) {
        return {.code = MediaplayerError::NoPlayback, .text = "nothing plays"};
    }
    return control->RunRemoteCommand(command, request.value);
}

/// Log name of a Mediaplayer-Control-v1.0 @p command, which the caller may have set to anything.
[[nodiscard]] auto ServiceCommandName(uint32_t command) noexcept -> const char * {
    static constexpr std::array<const char *, static_cast<size_t>(MediaplayerCommand::SelectEntry) + 1> kNames{
        "Status", "Play",     "Stop",        "Pause",      "Resume",      "SeekAbsolute",   "SeekRelative",
        "Next",   "Previous", "FastForward", "FastRewind", "SelectAudio", "SelectSubtitle", "SelectEntry"};
    return command < kNames.size() ? kNames.at(command) : "unknown";
}
} // namespace

auto PollMediaplayer() -> void {
    // Here, not in the service call: after a MainMenuAction() without a menu VDR's key dispatch still uses the control
    // it fetched before.
    RemoteState &remote = Remote();
    std::optional<StagedPlayback> start;
    std::optional<uint32_t> stopSession;
    {
        const cMutexLock lock(&remote.mutex);
        start = std::exchange(remote.staged, std::nullopt);
        stopSession = std::exchange(remote.stopSession, std::nullopt);
    }
    {
        cMutexLock lock;
        if (auto *control = dynamic_cast<cVaapiControl *>(cControl::Control(lock, true))) {
            const bool stop = stopSession == control->GetSession();
            if (stop) {
                control->SetEnd(MediaplayerEnd::Command);
            }
            if (stop || control->HasEndedBehindMenu()) {
                cControl::Shutdown(); // as VDR's main loop on osEnd
            }
        }
    }
    if (start) {
        cControl::Shutdown(); // first, so cStatus hears the old end before the new title
        cControl::Launch(new cVaapiControl(std::move(*start)));
    }
    std::vector<MediaplayerServiceV1> ends;
    {
        const cMutexLock lock(&remote.mutex);
        ends = std::exchange(remote.ends, {});
    }
    // Each end, even when the next playback runs already: a listener learns the reason from nothing else.
    for (const MediaplayerServiceV1 &ended : ends) {
        AnnounceState(ended);
    }
    // Sampled after the listeners, which may have staged the next start. Idle is not announced here: it repeats an end
    // from above, or precedes the one a finished control still has to record.
    const MediaplayerServiceV1 state = GetCurrentState();
    {
        const cMutexLock lock(&remote.mutex);
        remote.sample = state;
    }
    if (state.state != static_cast<uint32_t>(MediaplayerState::Idle)) {
        AnnounceState(state);
    }
}

auto ServeMediaplayer(MediaplayerServiceV1 &request) -> void {
    MediaplayerFault fault;
    MediaplayerServiceV1 reply;
    if (request.command != static_cast<uint32_t>(MediaplayerCommand::Status)) {
        fault = RunServiceCommand(request, reply);
        if (fault.code == MediaplayerError::None) {
            tsyslog("vaapivideo/mediaplayer: service command %s(%d) accepted", ServiceCommandName(request.command),
                    request.value);
        } else {
            dsyslog("vaapivideo/mediaplayer: service command %s(%d) refused -- %s", ServiceCommandName(request.command),
                    request.value, fault.text.c_str());
        }
    }
    // An accepted Play has filled it with its own session, whatever another thread has staged since.
    const bool isPlayReply =
        request.command == static_cast<uint32_t>(MediaplayerCommand::Play) && fault.code == MediaplayerError::None;
    if (!isPlayReply && cThread::IsMainThread() != 0) {
        reply = GetCurrentState();
    } else if (!isPlayReply) {
        const cMutexLock lock(&Remote().mutex);
        reply = Remote().sample;
    }
    if (fault.code != MediaplayerError::None) {
        CopyServiceText(reply.message, fault.text);
    }
    reply.result = static_cast<uint32_t>(fault.code);
    // The inputs stay the caller's.
    reply.command = request.command;
    reply.label = request.label;
    reply.onlySession = request.onlySession;
    reply.returnPlugin = request.returnPlugin;
    reply.singleFile = request.singleFile;
    reply.startEntry = request.startEntry;
    reply.startPositionMs = request.startPositionMs;
    reply.value = request.value;
    request = reply;
}

// ============================================================================
// === MEDIA SOURCE ===
// ============================================================================

cVaapiMediaSource::~cVaapiMediaSource() noexcept { Close(); }

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

// Every field must be reset here or set by FillStreamInfo(), or it leaks into the next Open().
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
    readError = 0;
}

namespace {
/// The container's start_time in 90 kHz; AV_NOPTS_VALUE when unset (some streams and raw containers).
[[nodiscard]] auto ContainerStart90k(const AVFormatContext *ctx) noexcept -> int64_t {
    if (ctx == nullptr || ctx->start_time == AV_NOPTS_VALUE) {
        return AV_NOPTS_VALUE;
    }
    constexpr AVRational kAvTimeBase{.num = 1, .den = AV_TIME_BASE};
    constexpr AVRational k90kHz{.num = 1, .den = 90000};
    return av_rescale_q(ctx->start_time, kAvTimeBase, k90kHz);
}

/// Copy the extradata of @p codecpar into @p storage and point @p infoExtradata and @p infoSize at it: the device keeps
/// the descriptors for codec reopens.
auto CopyExtradata(const AVCodecParameters *codecpar, std::vector<uint8_t> &storage, const uint8_t *&infoExtradata,
                   int &infoSize) noexcept -> void {
    if (codecpar->extradata != nullptr && codecpar->extradata_size > 0) {
        storage.assign(codecpar->extradata, codecpar->extradata + codecpar->extradata_size);
        infoExtradata = storage.data();
        infoSize = static_cast<int>(storage.size());
    }
}

/// libavformat's interrupt callback, polled in blocking I/O; non-zero ends the call with AVERROR_EXIT. @p opaque is the
/// cVaapiMediaSource.
// NOLINTNEXTLINE(misc-const-correctness) -- C-API: AVIOInterruptCB fixes the callback as int (*)(void *)
auto InterruptOnStop(void *opaque) -> int {
    const auto *source = static_cast<const cVaapiMediaSource *>(opaque);
    return (source != nullptr && source->IsIoInterrupted()) ? 1 : 0;
}

/// True if the GPU decodes the pixel format of @p codecpar. An unknown one (the file starts damaged) gets the chance,
/// unless the MPEG-2 profile says 4:2:2.
[[nodiscard]] auto IsGpuPixelFormat(const AVCodecParameters &codecpar) noexcept -> bool {
    if (codecpar.format == AV_PIX_FMT_NONE) {
        return codecpar.codec_id != AV_CODEC_ID_MPEG2VIDEO || codecpar.profile != AV_PROFILE_MPEG2_422;
    }
    return codecpar.format == AV_PIX_FMT_YUV420P || codecpar.format == AV_PIX_FMT_YUVJ420P ||
           codecpar.format == AV_PIX_FMT_YUV420P10;
}

/// Subtitle codecs the converter renders. Not xsub: only AVI carries it, with the timing inside the bitmap packet.
[[nodiscard]] auto IsUsableSubtitleCodec(AVCodecID codecId) noexcept -> bool {
    const bool knownCodec = codecId == AV_CODEC_ID_SUBRIP || codecId == AV_CODEC_ID_TEXT ||
                            codecId == AV_CODEC_ID_MOV_TEXT || codecId == AV_CODEC_ID_ASS ||
                            codecId == AV_CODEC_ID_SSA || codecId == AV_CODEC_ID_DVB_SUBTITLE ||
                            codecId == AV_CODEC_ID_HDMV_PGS_SUBTITLE || codecId == AV_CODEC_ID_DVD_SUBTITLE;
    // This FFmpeg build may lack the decoder, and cSubtitleConverter::Open() would reject the track.
    return knownCodec && avcodec_find_decoder(codecId) != nullptr;
}

/// True for a subtitle stream the converter can render.
[[nodiscard]] auto IsUsableSubtitleStream(const AVStream *stream) noexcept -> bool {
    if (stream == nullptr || stream->codecpar == nullptr) {
        return false;
    }
    const AVCodecParameters *codecpar = stream->codecpar;
    return codecpar->codec_type == AVMEDIA_TYPE_SUBTITLE && IsUsableSubtitleCodec(codecpar->codec_id);
}

/// Packet clock: PTS, else DTS. TS audio may carry only DTS; the throttle and the post-seek discard would skip it, and
/// the audio clock would never anchor.
[[nodiscard]] auto PacketClock90k(const AVPacket *packet) noexcept -> int64_t {
    if (packet == nullptr) {
        return AV_NOPTS_VALUE;
    }
    return packet->pts != AV_NOPTS_VALUE ? packet->pts : packet->dts;
}

/// Pick by Setup.AudioLanguages, as cDevice::EnsureAudioTrack(), but the current track (libavformat's pick, by the
/// container's default flag) wins among equals and without a match. Only tracks VDR can list, or the OSD would name the
/// wrong one. -1 without audio.
[[nodiscard]] auto SelectBestAudioTrack(const cVaapiMediaSource &source) -> int {
    const auto &tracks = source.GetAudioTracks();
    if (tracks.empty()) {
        return -1;
    }
    const int count = static_cast<int>(std::min<size_t>(tracks.size(), MEDIAPLAYER_AUDIO_TRACK_CAPACITY));
    const int current = source.GetCurrentAudioTrack();
    const int first = (current >= 0 && current < count) ? current : 0;
    int preferred = first;
    int languagePreference = -1;
    // I18nIsPreferredLanguage() accepts the first track when none matches and keeps the first among equals, so the
    // current track goes first.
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

/// The stream's own start_time in 90 kHz; AV_NOPTS_VALUE if unset. The container's is only the lowest of all streams.
[[nodiscard]] auto StreamStart90k(const AVStream *stream) noexcept -> int64_t {
    // Damaged metadata: av_rescale_q() would divide by zero (SIGFPE).
    if (stream == nullptr || stream->start_time == AV_NOPTS_VALUE || stream->time_base.num <= 0 ||
        stream->time_base.den <= 0) {
        return AV_NOPTS_VALUE;
    }
    constexpr AVRational k90kHz{.num = 1, .den = 90000};
    return av_rescale_q(stream->start_time, stream->time_base, k90kHz);
}

/// Luma bit depth, from the first source that has it:
///   1. format, which avformat_find_stream_info() sets for the mainstream containers.
///   2. bits_per_raw_sample, which some demuxers set instead.
///   3. The profile, if it is 10-bit by spec (H.264 HIGH_10, HEVC MAIN_10, VP9 2/3). REXT, HIGH_422 and HIGH_444 span
///      several depths, and IsGpuPixelFormat() sends most of them to software anyway.
[[nodiscard]] auto VideoFormatBitDepth(const AVCodecParameters *codecpar) noexcept -> BitDepth {
    if (codecpar == nullptr) {
        return BitDepth::k8;
    }
    if (codecpar->format != AV_PIX_FMT_NONE) {
        if (const AVPixFmtDescriptor *descriptor = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(codecpar->format));
            descriptor != nullptr) {
            return descriptor->comp[0].depth >= 10 ? BitDepth::k10 : BitDepth::k8;
        }
    }
    if (codecpar->bits_per_raw_sample >= 10) {
        return BitDepth::k10;
    }
    if (codecpar->codec_id == AV_CODEC_ID_H264 && codecpar->profile == AV_PROFILE_H264_HIGH_10) {
        return BitDepth::k10;
    }
    if (codecpar->codec_id == AV_CODEC_ID_HEVC && codecpar->profile == AV_PROFILE_HEVC_MAIN_10) {
        return BitDepth::k10;
    }
    // Unlike AV1 Profile 0 and VVC Main 10, which cover 8 bit too.
    if (codecpar->codec_id == AV_CODEC_ID_VP9 &&
        (codecpar->profile == AV_PROFILE_VP9_2 || codecpar->profile == AV_PROFILE_VP9_3)) {
        return BitDepth::k10;
    }
    return BitDepth::k8;
}
} // namespace

[[nodiscard]] auto cVaapiMediaSource::FetchPlaylist(const std::string &uri) -> std::string {
    AVDictionary *options = nullptr;
    if (av_dict_set_int(&options, "rw_timeout", NETWORK_IO_TIMEOUT_US, 0) < 0) [[unlikely]] {
        av_dict_free(&options);
        return {};
    }
    const AVIOInterruptCB interrupt{.callback = InterruptOnStop, .opaque = this};
    AVIOContext *raw = nullptr;
    const int ret = avio_open2(&raw, uri.c_str(), AVIO_FLAG_READ, &interrupt, &options);
    av_dict_free(&options);
    if (ret < 0) {
        return {}; // the caller reports why the URI did not open
    }
    const std::unique_ptr<AVIOContext, FreeAVIOContext> input{raw};
    std::string content;
    std::array<unsigned char, 4096> chunk{};
    while (content.size() <= MEDIAPLAYER_PLAYLIST_LIMIT_BYTES) {
        const int got = avio_read(input.get(), chunk.data(), static_cast<int>(chunk.size()));
        if (got <= 0) {
            return got == 0 || got == AVERROR_EOF ? content : std::string{};
        }
        const bool first = content.empty();
        content.append(chunk.begin(), chunk.begin() + got);
        if (first && !IsPlaylistText(content, uri)) {
            break; // not an endless stream of something else up to the limit
        }
    }
    return {};
}

[[nodiscard]] auto cVaapiMediaSource::Open(std::string_view uri) -> MediaplayerFault {
    Close();

    const std::string uriString{uri};
    // Allocated here, so the interrupt callback covers the connect too.
    AVFormatContext *raw = avformat_alloc_context();
    if (raw == nullptr) [[unlikely]] {
        return AvFault(AVERROR(ENOMEM));
    }
    raw->interrupt_callback.callback = InterruptOnStop;
    raw->interrupt_callback.opaque = this;
    // Keys and shutdown interrupt; the timeout ends a transfer that stalls while nobody presses one. A server may hang
    // up during a long pause: FFmpeg then resumes a file it can seek in where it broke off. One try without delay, as
    // some demuxers repeat a failed read and more would freeze the picture for minutes when the server is gone.
    AVDictionary *options = nullptr;
    if (av_dict_set_int(&options, "reconnect", 1, 0) < 0 ||
        av_dict_set_int(&options, "reconnect_delay_max", 0, 0) < 0 ||
        av_dict_set_int(&options, "rw_timeout", NETWORK_IO_TIMEOUT_US, 0) < 0) [[unlikely]] {
        av_dict_free(&options);
        avformat_free_context(raw);
        return AvFault(AVERROR(ENOMEM));
    }
    const int openRet = avformat_open_input(&raw, uriString.c_str(), nullptr, &options); // frees raw on failure
    av_dict_free(&options);
    if (openRet < 0) {
        return AvFault(openRet);
    }
    formatCtx.reset(raw);

    if (const int ret = avformat_find_stream_info(formatCtx.get(), nullptr); ret < 0) {
        Close();
        return AvFault(ret);
    }

    // Cover art is an attached picture, not video. Discarded, or FFmpeg requeues its packet after every seek. Shown is
    // the first decodable front cover, else the first decodable picture.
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
    // av_find_best_stream() may pick an attached picture: take the first real video stream then.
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
        Close();
        return {.code = MediaplayerError::Unplayable, .text = "no video or audio stream"};
    }

    FillStreamInfo();
    if (videoStreamIndex < 0 && audioStreamIndex < 0) {
        Close();
        return {.code = MediaplayerError::Unplayable, .text = "no decodable audio stream"};
    }
    isyslog("vaapivideo/mediaplayer: opened '%s' -- video=%s%s audio=%s cover=%s duration=%dms", RedactUri(uri).c_str(),
            videoStreamIndex >= 0 ? avcodec_get_name(videoInfo.codecId) : "none", Stereo3dLabel(videoInfo.stereo3d),
            audioStreamIndex >= 0 ? avcodec_get_name(audioInfo.codecId) : "none", YesNo(coverStreamIndex >= 0),
            GetDurationMs());
    return {};
}

// ============================================================================
// === DEMUX AND SEEK ===
// ============================================================================

[[nodiscard]] auto cVaapiMediaSource::FindKeyframe(int64_t target) -> int64_t {
    // Both demuxers search by DTS and take every picture for a keyframe. The others know theirs.
    const std::string_view format{formatCtx->iformat->name};
    const std::unique_ptr<AVPacket, FreeAVPacket> packet{av_packet_alloc()};
    if (videoStreamIndex < 0 || (format != "mpegts" && format != "mpeg") || !packet) {
        return target;
    }
    for (int lookback = 1; lookback <= MEDIAPLAYER_SEEK_LOOKBACK_MAX_S; lookback *= 2) {
        const int64_t distance = av_rescale_q(lookback, {.num = 1, .den = 1}, videoTimeBase);
        if (av_seek_frame(formatCtx.get(), videoStreamIndex, target - distance, AVSEEK_FLAG_BACKWARD) < 0) {
            break; // the caller's seek reports it
        }
        int64_t keyframe = AV_NOPTS_VALUE;
        int64_t videoDts = AV_NOPTS_VALUE; // the last known, as a program stream does not stamp every picture
        bool passed = false;
        while (!passed && av_read_frame(formatCtx.get(), packet.get()) >= 0) {
            const bool isVideo = packet->stream_index == videoStreamIndex;
            if (isVideo && packet->dts != AV_NOPTS_VALUE) {
                videoDts = packet->dts;
            }
            if (isVideo && (packet->flags & AV_PKT_FLAG_KEY) != 0 && videoDts != AV_NOPTS_VALUE &&
                std::max(packet->pts, videoDts) <= target) {
                keyframe = videoDts;
            }
            // The audio ends the search too, or a file whose video stops early would be read to its end. Not at the
            // target, as it may lie ahead of the video. Both count in 90 kHz here.
            passed = isVideo ? packet->dts > target
                             : packet->stream_index == audioStreamIndex && packet->dts > target + distance;
            av_packet_unref(packet.get());
        }
        if (keyframe != AV_NOPTS_VALUE) {
            return keyframe;
        }
    }
    return target;
}

[[nodiscard]] auto cVaapiMediaSource::IsIoInterrupted() const noexcept -> bool {
    const bool stopped = stopFlag != nullptr && stopFlag->load(std::memory_order_acquire);
    const bool interrupted = interruptFlag != nullptr && interruptFlag->load(std::memory_order_acquire);
    return stopped || interrupted;
}

[[nodiscard]] auto cVaapiMediaSource::Seek(int64_t targetPts) -> bool {
    // Video keyframes, else (an audio file) the audio stream.
    const int seekStreamIndex = videoStreamIndex >= 0 ? videoStreamIndex : audioStreamIndex;
    if (!formatCtx || seekStreamIndex < 0) {
        return false;
    }
    // First, so a failed seek leaves no stale discard armed.
    discardAudioBefore90k = AV_NOPTS_VALUE;
    discardVideoBefore90k = AV_NOPTS_VALUE;
    // A live stream (no length, no byte seeks) cannot seek, yet the failing search can rewind the read into the probe
    // buffer: old packets would come again and stall the demux.
    if (formatCtx->duration <= 0 && formatCtx->pb != nullptr && (formatCtx->pb->seekable & AVIO_SEEKABLE_NORMAL) == 0) {
        dsyslog("vaapivideo/mediaplayer: cannot seek -- live stream");
        return false;
    }
    const AVRational dstTimeBase = formatCtx->streams[seekStreamIndex]->time_base;
    // A corrupt zero would raise SIGFPE in av_rescale_q().
    if (dstTimeBase.num <= 0 || dstTimeBase.den <= 0) {
        esyslog("vaapivideo/mediaplayer: cannot seek -- invalid time base %d/%d", dstTimeBase.num, dstTimeBase.den);
        return false;
    }
    constexpr AVRational k90kHz{.num = 1, .den = 90000};
    const int64_t origin = (ptsOrigin90k == AV_NOPTS_VALUE) ? 0 : ptsOrigin90k;
    const int64_t target = std::max<int64_t>(targetPts, 0);
    // A corrupt start_time can saturate the origin, and the sum would overflow, which is undefined.
    if (origin > 0 && target > std::numeric_limits<int64_t>::max() - origin) [[unlikely]] {
        esyslog("vaapivideo/mediaplayer: cannot seek -- timestamp overflow");
        return false;
    }
    const int64_t seekTs = FindKeyframe(av_rescale_q(target + origin, k90kHz, dstTimeBase));
    const int ret = av_seek_frame(formatCtx.get(), seekStreamIndex, seekTs, AVSEEK_FLAG_BACKWARD);
    if (ret < 0) {
        esyslog("vaapivideo/mediaplayer: av_seek_frame failed: %s", AvErr(ret).data());
        return false;
    }
    // No avformat_flush(): av_seek_frame() has flushed and set each stream's DTS, the only clock of raw formats (mp3,
    // ADTS AAC, AC-3, WAV). A flush would restart it at zero, and the discard below would drop everything.
    eofReached = false; // reading must resume after an EOF
    readError = 0;
    discardAudioBefore90k = audioStreamIndex >= 0 ? target : AV_NOPTS_VALUE;
    discardVideoBefore90k = target;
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

namespace {

/// What the base layer of a Dolby Vision file shows without DV decoding, by its signal compatibility id (Dolby's DV
/// bitstream spec). 0 (profile 5, IPT-PQ) and the reserved ids have no standard fallback.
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

auto cVaapiMediaSource::FillStreamInfo() -> void {
    // Never null here; the guard keeps GCC's null-dereference analysis quiet.
    if (!formatCtx) [[unlikely]] {
        return;
    }

    // One guarded load, for -Wnull-dereference.
    const AVStream *videoStream = videoStreamIndex >= 0 ? formatCtx->streams[videoStreamIndex] : nullptr;
    videoFps = 0.0;
    if (videoStream != nullptr) {
        const AVStream *stream = videoStream;
        videoTimeBase = stream->time_base;
        // avg_frame_rate is the most reliable; some MKV files have only r_frame_rate. For a raw stream both are the
        // demuxer's 25 fps default, so the rate its VUI declares goes first.
        AVRational frameRate = (stream->avg_frame_rate.num > 0 && stream->avg_frame_rate.den > 0)
                                   ? stream->avg_frame_rate
                                   : stream->r_frame_rate;
        if ((formatCtx->iformat->flags & AVFMT_NOTIMESTAMPS) != 0 && stream->codecpar->framerate.num > 0 &&
            stream->codecpar->framerate.den > 0) {
            frameRate = stream->codecpar->framerate;
        }
        if (frameRate.num > 0 && frameRate.den > 0) {
            videoFps = av_q2d(frameRate);
            videoInfo.fpsNum = frameRate.num;
            videoInfo.fpsDen = frameRate.den;
        }
        const AVCodecParameters *codecpar = stream->codecpar;
        videoInfo.codecId = codecpar->codec_id;
        videoInfo.codedWidth = codecpar->width;
        videoInfo.codedHeight = codecpar->height;
        videoInfo.profile = codecpar->profile;
        videoInfo.isGpuFormat = IsGpuPixelFormat(*codecpar);
        videoInfo.level = codecpar->level;
        videoInfo.colorPrimaries = codecpar->color_primaries;
        videoInfo.colorTransfer = codecpar->color_trc;
        videoInfo.colorspace = codecpar->color_space;
        videoInfo.colorRange = codecpar->color_range;
        // The container's interlace verdict; without one the per-frame flag decides.
        videoInfo.hasInterlaceInfo = codecpar->field_order != AV_FIELD_UNKNOWN;
        videoInfo.streamInterlaced =
            codecpar->field_order != AV_FIELD_UNKNOWN && codecpar->field_order != AV_FIELD_PROGRESSIVE;
        // Decides between HW and SW decode in SelectVideoBackendCap().
        videoInfo.bitDepth = VideoFormatBitDepth(codecpar);
        // The PES path waits for an in-band SPS; here the extradata lets the decoder open at once.
        videoInfo.hasSps = true;
        CopyExtradata(codecpar, videoExtradataStorage, videoInfo.extradata, videoInfo.extradataSize);
        // VP9 and AV1 carry HDR static metadata in the container only; without it HDR_OUTPUT_METADATA would get zeros.
        if (const AVPacketSideData *sideData = av_packet_side_data_get(
                codecpar->coded_side_data, codecpar->nb_coded_side_data, AV_PKT_DATA_MASTERING_DISPLAY_METADATA);
            sideData != nullptr && sideData->size >= sizeof(AVMasteringDisplayMetadata)) {
            videoInfo.hasMastering = true;
            std::memcpy(&videoInfo.mastering, sideData->data, sizeof(videoInfo.mastering));
        }
        if (const AVPacketSideData *sideData = av_packet_side_data_get(
                codecpar->coded_side_data, codecpar->nb_coded_side_data, AV_PKT_DATA_CONTENT_LIGHT_LEVEL);
            sideData != nullptr && sideData->size >= sizeof(AVContentLightMetadata)) {
            videoInfo.hasContentLight = true;
            std::memcpy(&videoInfo.contentLight, sideData->data, sizeof(videoInfo.contentLight));
        }
        // 3D only as the file declares it (Matroska StereoMode, MP4 st3d); the TV's own detection handles the rest.
        if (const AVPacketSideData *sideData =
                av_packet_side_data_get(codecpar->coded_side_data, codecpar->nb_coded_side_data, AV_PKT_DATA_STEREO3D);
            sideData != nullptr && sideData->size >= sizeof(AVStereo3D)) {
            AVStereo3D s3d{};
            std::memcpy(&s3d, sideData->data, sizeof(s3d));
            if (s3d.type == AV_STEREO3D_SIDEBYSIDE) {
                videoInfo.stereo3d = DRM_MODE_FLAG_3D_SIDE_BY_SIDE_HALF;
            } else if (s3d.type == AV_STEREO3D_TOPBOTTOM) {
                videoInfo.stereo3d = DRM_MODE_FLAG_3D_TOP_AND_BOTTOM;
            }
        }
        // Dolby Vision has no VAAPI path: only the HEVC base layer decodes, without RPU and enhancement layer.
        if (const AVPacketSideData *sideData =
                av_packet_side_data_get(codecpar->coded_side_data, codecpar->nb_coded_side_data, AV_PKT_DATA_DOVI_CONF);
            sideData != nullptr && sideData->size >= sizeof(AVDOVIDecoderConfigurationRecord)) {
            AVDOVIDecoderConfigurationRecord dovi{};
            std::memcpy(&dovi, sideData->data, sizeof(dovi));
            const unsigned compat = dovi.dv_bl_signal_compatibility_id;
            isyslog("vaapivideo/mediaplayer: Dolby Vision profile %u (BL compatibility id %u) not decodable -- base "
                    "layer %s",
                    static_cast<unsigned>(dovi.dv_profile), compat, DoviBaseLayerResult(compat));
        }
    }

    // Counted and reserved first, as info.extradata points into its table row.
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
        AudioTrackInfo track;
        track.streamIndex = static_cast<int>(i);
        track.timeBase = stream->time_base;
        track.srcChannels = stream->codecpar->ch_layout.nb_channels;
        if (const AVDictionaryEntry *language = av_dict_get(stream->metadata, "language", nullptr, 0);
            language != nullptr && language->value != nullptr) {
            track.language = language->value;
        }
        FillAudioInfo(stream, track.info, track.extradataStorage);
        if (track.streamIndex == audioStreamIndex) {
            currentAudioTrack = static_cast<int>(audioTracks.size());
        }
        audioTracks.push_back(std::move(track));
    }

    // Before the origin below, which depends on the track, and before the player opens the codec.
    currentAudioTrack = SelectBestAudioTrack(*this);
    ApplyAudioTrack();

    // The origin is the later start of the two streams that play, so both begin at PTS 0. Against the earlier one the
    // late stream would sit ahead, and video late against the audio clock is dropped (a still over running audio). A
    // track switch keeps this timeline. NOPTS sorts below every stamp; without any start the first packet seeds the
    // origin.
    const int64_t videoStart = StreamStart90k(videoStream);
    const int64_t audioStart =
        audioStreamIndex >= 0 ? StreamStart90k(formatCtx->streams[audioStreamIndex]) : AV_NOPTS_VALUE;
    ptsOrigin90k = std::max(videoStart, audioStart);
    if (ptsOrigin90k == AV_NOPTS_VALUE) {
        ptsOrigin90k = ContainerStart90k(formatCtx.get());
    }

    // Counted first, to reserve once.
    unsigned subtitleCount = 0;
    for (unsigned i = 0; i < formatCtx->nb_streams; ++i) {
        if (IsUsableSubtitleStream(formatCtx->streams[i])) {
            ++subtitleCount;
        }
    }
    subtitleTracks.reserve(subtitleCount);
    for (unsigned i = 0; i < formatCtx->nb_streams; ++i) {
        const AVStream *stream = formatCtx->streams[i];
        if (!IsUsableSubtitleStream(stream)) {
            continue;
        }
        const AVCodecParameters *codecpar = stream->codecpar;
        SubtitleTrackInfo track;
        track.streamIndex = static_cast<int>(i);
        track.timeBase = stream->time_base;
        track.codecId = codecpar->codec_id;
        track.codecpar = codecpar;
        if (const AVDictionaryEntry *language = av_dict_get(stream->metadata, "language", nullptr, 0);
            language != nullptr && language->value != nullptr) {
            track.language = language->value;
        }
        subtitleTracks.push_back(std::move(track));
    }
    // Off until the user picks one, as in dvbplayer.
    currentSubtitleTrack = -1;
    ApplySubtitleTrack();

    // MP3, MP4 and FLAC keep the tags on the container, Ogg and Opus on the audio stream.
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

[[nodiscard]] auto cVaapiMediaSource::GetDurationMs() const noexcept -> int {
    if (!formatCtx || formatCtx->duration <= 0) {
        return 0;
    }
    // Positions start at ptsOrigin90k, so a lead-in before it does not count.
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
    // The image2 family (jpeg_pipe, png_pipe, ...), the animated formats, shown as their first frame, and AVIF and
    // HEIF, which only their brand tells from a film (image sequences play).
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

auto cVaapiMediaSource::ApplyAudioTrack() -> void {
    if (currentAudioTrack < 0 || std::cmp_greater_equal(currentAudioTrack, audioTracks.size())) {
        audioStreamIndex = -1;
        audioTimeBase = AVRational{.num = 1, .den = 90000};
        audioInfo = AudioStreamInfo{};
        return;
    }
    const AudioTrackInfo &track = audioTracks.at(static_cast<size_t>(currentAudioTrack));
    audioStreamIndex = track.streamIndex;
    audioTimeBase = track.timeBase;
    audioInfo = track.info; // .extradata still points into the table row
}

auto cVaapiMediaSource::FillAudioInfo(const AVStream *stream, AudioStreamInfo &info, std::vector<uint8_t> &storage)
    -> void {
    const AVCodecParameters *codecpar = stream->codecpar;
    info.codecId = codecpar->codec_id;
    // A rate carried only in-band can stay 0 (raw-ADTS AAC in TS), and ApplyStreamParams() rejects <= 0. The
    // DVB-nominal 48 kHz does no harm: the decoder takes the true rate from each frame and swresample converts
    // (AVSYNC.md invariant 2).
    info.sampleRate = codecpar->sample_rate > 0 ? codecpar->sample_rate : 48000;
    // The sink picks the PCM layout (SelectOutputChannels()); an unknown count becomes stereo, as <= 0 is rejected too.
    info.channels = codecpar->ch_layout.nb_channels > 0 ? codecpar->ch_layout.nb_channels : 2;
    // Raw PCM, WMA, ADPCM and APE have no in-band layout; a count alone would turn quad into 4.0.
    info.channelMask = codecpar->ch_layout.order == AV_CHANNEL_ORDER_NATIVE
                           ? av_channel_layout_subset(&codecpar->ch_layout, UINT64_MAX)
                           : 0;
    info.bitRate = codecpar->bit_rate;
    info.bitsPerCodedSample = codecpar->bits_per_coded_sample;
    info.blockAlign = codecpar->block_align;
    // Sizes the passthrough carrier: DTS-HD MA needs 8 channels, its core alone fits stereo.
    info.profile = codecpar->profile;
    CopyExtradata(codecpar, storage, info.extradata, info.extradataSize);
}

[[nodiscard]] auto cVaapiMediaSource::SelectAudioTrack(int trackIndex) -> bool {
    if (trackIndex < 0 || std::cmp_greater_equal(trackIndex, audioTracks.size())) {
        return false;
    }
    if (trackIndex == currentAudioTrack) {
        return true;
    }
    currentAudioTrack = trackIndex;
    ApplyAudioTrack();
    // Without a following seek (the failed-reopen revert) the track's packets must not be dropped.
    discardAudioBefore90k = AV_NOPTS_VALUE;
    return true;
}

// ============================================================================
// === SUBTITLE TRACKS ===
// ============================================================================

auto cVaapiMediaSource::ApplySubtitleTrack() -> void {
    if (currentSubtitleTrack < 0 || std::cmp_greater_equal(currentSubtitleTrack, subtitleTracks.size())) {
        subtitleStreamIndex = -1;
        subtitleTimeBase = AVRational{.num = 1, .den = 90000};
        return;
    }
    const SubtitleTrackInfo &track = subtitleTracks.at(static_cast<size_t>(currentSubtitleTrack));
    subtitleStreamIndex = track.streamIndex;
    subtitleTimeBase = track.timeBase;
}

[[nodiscard]] auto cVaapiMediaSource::SelectSubtitleTrack(int trackIndex) -> bool {
    if (std::cmp_greater_equal(trackIndex, subtitleTracks.size())) {
        return false;
    }
    currentSubtitleTrack = trackIndex < 0 ? -1 : trackIndex;
    ApplySubtitleTrack();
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

    // One demuxer cursor, one packet per call in demux order: separate video and audio reads would need side FIFOs,
    // which drop packets when one stream races ahead. Reads go straight into out, without an allocation per packet.
    while (true) {
        // The callback runs only in blocking I/O, which a run of skipped packets (damaged TS, untracked streams) may
        // not need, so both flags are polled here too. RunDemux() serves the command on the EAGAIN.
        if (stopFlag != nullptr && stopFlag->load(std::memory_order_acquire)) {
            return AVERROR_EXIT;
        }
        if (interruptFlag != nullptr && interruptFlag->exchange(false, std::memory_order_acq_rel)) {
            return AVERROR(EAGAIN);
        }
        int ret = av_read_frame(formatCtx.get(), out);
        // Many demuxers report a failed or interrupted read as the end of the file; the I/O context knows better.
        if (ret == AVERROR_EOF && formatCtx->pb != nullptr && formatCtx->pb->error < 0) {
            ret = formatCtx->pb->error;
        }
        if (ret == AVERROR(EAGAIN)) {
            return AVERROR(EAGAIN);
        }
        if (ret == AVERROR_EXIT) {
            // Interrupted by shutdown: AVERROR_EXIT, so RunDemux() leaves without a playlist advance. By a command:
            // EAGAIN without eofReached, as the next read must work.
            if (stopFlag != nullptr && stopFlag->load(std::memory_order_acquire)) {
                eofReached = true;
                return AVERROR_EXIT;
            }
            if (interruptFlag != nullptr) {
                interruptFlag->store(false, std::memory_order_release);
            }
            // The abort sticks in the AVIOContext: every later read would fail at once, a silent stall for a command
            // without a container seek (subtitle switch). Both fields are public API.
            if (formatCtx->pb != nullptr) {
                formatCtx->pb->error = 0;
                formatCtx->pb->eof_reached = 0;
            }
            return AVERROR(EAGAIN);
        }
        if (ret < 0) {
            if (ret != AVERROR_EOF) {
                readError = ret;
                esyslog("vaapivideo/mediaplayer: failed to read on: %s -- ending the stream", AvErr(ret).data());
            }
            eofReached = true;
            return AVERROR_EOF;
        }

        // Corrupt TS files hold size=0 packets, which FFmpeg takes as drain markers.
        if (out->data == nullptr || out->size <= 0) {
            av_packet_unref(out);
            continue;
        }

        AVRational timeBase{};
        if (out->stream_index == videoStreamIndex) {
            timeBase = videoTimeBase;
            stream = MediaPacketStream::Video;
        } else if (out->stream_index == audioStreamIndex) {
            timeBase = audioTimeBase;
            stream = MediaPacketStream::Audio;
        } else if (currentSubtitleTrack >= 0 && out->stream_index == subtitleStreamIndex) {
            timeBase = subtitleTimeBase; // before Rebase90k(), which gives NOPTS without a time base
            stream = MediaPacketStream::Subtitle;
        } else {
            av_packet_unref(out); // an unselected subtitle, or data
            continue;
        }

        // Zero-based for the audio clock and the seek math. A subtitle never seeds the origin.
        const bool isCue = stream == MediaPacketStream::Subtitle;
        out->pts = Rebase90k(out->pts, timeBase, !isCue);
        out->dts = Rebase90k(out->dts, timeBase, !isCue);
        // The duration too: a cue ends by it, and the audio decoder trims priming and padding by it. A damaged time
        // base would raise SIGFPE in av_rescale_q().
        constexpr AVRational k90kHz{.num = 1, .den = 90000};
        if (stream == MediaPacketStream::Video && (formatCtx->iformat->flags & AVFMT_NOTIMESTAMPS) != 0 &&
            out->pts == AV_NOPTS_VALUE && out->dts == AV_NOPTS_VALUE && timeBase.num > 0 && timeBase.den > 0) {
            // A raw stream (webcam H.265) has no timestamps: number it in decode order by the VUI durations, as the
            // ffmpeg CLI does, summed in its time base (59.94 fps is 1501.5 ticks at 90 kHz). Without a VUI a duration
            // is one demuxer tick, so the frame rate steps. The decoder derives the PTS.
            const AVRational period = videoInfo.fpsNum > 0 && videoInfo.fpsDen > 0
                                          ? AVRational{.num = videoInfo.fpsDen, .den = videoInfo.fpsNum}
                                          : AVRational{.num = 1, .den = 25};
            const int64_t step =
                av_rescale_q(out->duration, timeBase, k90kHz) > 0 ? out->duration : av_rescale_q(1, period, timeBase);
            out->dts = av_rescale_q(nextRawVideoDts, timeBase, k90kHz);
            nextRawVideoDts += std::max<int64_t>(1, step);
            out->duration = av_rescale_q(nextRawVideoDts, timeBase, k90kHz) - out->dts;
        } else if (out->duration > 0 && timeBase.num > 0 && timeBase.den > 0) {
            out->duration = av_rescale_q(out->duration, timeBase, k90kHz);
        }
        out->time_base = k90kHz;
        // A cue skips the gates below: shown by start and end against the clock, a stale one never matches.
        if (isCue) {
            return 0;
        }
        // DTS-only audio (TS): without reordering PTS equals DTS.
        if (stream == MediaPacketStream::Audio && out->pts == AV_NOPTS_VALUE) {
            out->pts = out->dts;
        }

        const int64_t clock90k = PacketClock90k(out);
        // Before the origin (see FillStreamInfo()): leading audio is dropped, leading video decoded but not shown,
        // as it holds the references of the first visible pictures.
        if (clock90k != AV_NOPTS_VALUE && clock90k < 0) {
            if (stream == MediaPacketStream::Video) {
                out->flags |= AV_PKT_FLAG_DISCARD;
            } else if (videoStreamIndex >= 0 ||
                       av_packet_get_side_data(out, AV_PKT_DATA_SKIP_SAMPLES, nullptr) == nullptr) {
                av_packet_unref(out);
                continue;
            }
            // An audio file's priming packet (AAC, Opus) stays: its skip-samples side data tells the decoder how much
            // of it to drop; without it audible samples would go too.
        }
        // See discardAudioBefore90k. Video keeps its preroll for the references.
        if (stream == MediaPacketStream::Audio && discardAudioBefore90k != AV_NOPTS_VALUE) {
            if (clock90k == AV_NOPTS_VALUE || clock90k < discardAudioBefore90k) {
                av_packet_unref(out);
                continue;
            }
            discardAudioBefore90k = AV_NOPTS_VALUE;
        }
        // See discardVideoBefore90k. By PacketClock90k(), so DTS-only TS video does not end the discard early. A packet
        // without a clock (most H.264 pictures in a program stream) goes too. The DTS ends it, as B-frames from before
        // the target follow the reference picture behind it.
        if (stream == MediaPacketStream::Video && discardVideoBefore90k != AV_NOPTS_VALUE) {
            if (clock90k == AV_NOPTS_VALUE || clock90k < discardVideoBefore90k) {
                out->flags |= AV_PKT_FLAG_DISCARD;
            } else if (out->dts >= discardVideoBefore90k) {
                discardVideoBefore90k = AV_NOPTS_VALUE;
            }
        }

        return 0;
    }
}

// ============================================================================
// === TIMELINE ===
// ============================================================================

[[nodiscard]] auto cVaapiMediaSource::Rebase90k(int64_t ts, AVRational timeBase, bool seedOrigin) noexcept -> int64_t {
    // Damaged metadata: av_rescale_q() would divide by zero. The discard checks skip a packet without a clock.
    if (ts == AV_NOPTS_VALUE || timeBase.num <= 0 || timeBase.den <= 0) {
        return AV_NOPTS_VALUE;
    }
    constexpr AVRational k90kHz{.num = 1, .den = 90000};
    const int64_t ts90k = av_rescale_q(ts, timeBase, k90kHz);
    if (ptsOrigin90k == AV_NOPTS_VALUE) {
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

cVaapiPlayer::cVaapiPlayer(StagedPlayback playback)
    : cPlayer(pmAudioVideo), cThread("vaapivideo/mediaplayer"), currentIndex(playback.startIndex),
      entryCount(playback.entries.size()), originIsPlaylist(playback.isPlaylist),
      originUri(std::move(playback.originUri)), playlist(std::move(playback.entries)),
      startAtBookmark(playback.startAtBookmark), startPositionMs(playback.startPositionMs) {}

cVaapiPlayer::~cVaapiPlayer() noexcept {
    // The full teardown: ~cPlayer() detaches through the empty cPlayer::Activate(), so nothing else runs it, and
    // mediaplayerAudioActive would stay latched and block live-TV audio.
    StopDemux();
    // First, while the display is attached: the OSD teardown waits on cVaapiDisplay::WaitForOsdHidden().
    if (subtitles) {
        subtitles->Shutdown();
    }
    CloseCurrentEntry();
    // Here for the same reason: a film rate left on the output makes VDR's UI sluggish. CloseCurrentEntry() leaves the
    // mode, as the next entry picks its own.
    if (auto *vaapiDevice = FindPrimaryVaapiDevice(); vaapiDevice != nullptr) {
        vaapiDevice->ResetDisplayMode();
    }
}

// ============================================================================
// === PLAYBACK CONTROL ===
// ============================================================================

auto cVaapiPlayer::Backward() -> void { CycleTrick(false); }

auto cVaapiPlayer::ExitTrickInPlace() -> void {
    if (IsInTrickMode()) {
        EndTrick(PlayMode::Play);
    }
}

auto cVaapiPlayer::Forward() -> void { CycleTrick(true); }

auto cVaapiPlayer::Pause() -> void {
    if (entryKind.load(std::memory_order_acquire) == MediaKind::Picture) {
        slideshowRunning.store(false, std::memory_order_release);
        return;
    }
    switch (playMode.load(std::memory_order_acquire)) {
        case PlayMode::Pause:
            Play(); // toggle
            return;
        case PlayMode::Play:
            // Both halves: DeviceFreeze() halts the audio master clock (else a stutter on resume), the mode change
            // parks the demux loop (else the queues fill).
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

auto cVaapiPlayer::RequestEntry(size_t index) -> void {
    {
        // The target itself: a step counted here could start from an entry the demux thread is leaving.
        const cMutexLock lock(&entryStepMutex);
        ArmDemuxInterrupt();
        entryStepDelta = 0;
        entryStepTarget = index;
        entryStepPending.store(true, std::memory_order_release);
    }
    WakeDemux();
}

auto cVaapiPlayer::RequestEntryStep(int step) -> void {
    {
        // Added, so rapid presses sum, also onto a staged target.
        const cMutexLock lock(&entryStepMutex);
        ArmDemuxInterrupt();
        entryStepDelta += step;
        entryStepPending.store(true, std::memory_order_release);
    }
    WakeDemux();
}

auto cVaapiPlayer::RequestJump(SeekOrigin origin, int64_t deltaMs) -> void {
    {
        // One lock: a consume between separate stores would pair the origin with another delta.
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
        // Added, so rapid repeats sum, also onto a staged jump.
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
    // None open (Stop during an open, a failed advance): the bookmarks stay; AdvancePlaylist() dropped that of the
    // entry left.
    const size_t index = openEntryIndex.load(std::memory_order_acquire);
    std::string uri;
    {
        const cMutexLock lock(&entryInfoMutex);
        if (index >= playlist.size()) {
            return {};
        }
        uri = playlist.at(index).uri;
    }
    MediaBookmark bookmark{.positionMs = 0, .uri = NormalizeBookmarkUri(std::move(uri))};
    const MediaKind kind = entryKind.load(std::memory_order_acquire);
    if (bookmark.uri.empty() || HasUrlScheme(bookmark.uri) || IsFinished() || kind == MediaKind::Picture) {
        return bookmark;
    }
    const int durationMs = cachedDurationMs.load(std::memory_order_acquire);
    if (durationMs <= 0) {
        return bookmark; // live or unseekable
    }
    if (IsSingleSong(durationMs)) {
        return bookmark; // a song starts over
    }
    bookmark.positionMs = GetCurrentPositionMs();
    return bookmark;
}

[[nodiscard]] auto cVaapiPlayer::GetCurrentEntryUri() const -> std::string {
    const cMutexLock lock(&entryInfoMutex);
    const size_t index = currentIndex.load(std::memory_order_acquire);
    return index < playlist.size() ? playlist.at(index).uri : originUri;
}

[[nodiscard]] auto cVaapiPlayer::GetEnd() const noexcept -> MediaplayerEnd {
    if (endFailed.load(std::memory_order_acquire)) {
        return MediaplayerEnd::Failed;
    }
    return state.load(std::memory_order_acquire) == State::Eof ? MediaplayerEnd::Finished : MediaplayerEnd::Interrupted;
}

[[nodiscard]] auto cVaapiPlayer::GetEndPositionMs() const noexcept -> int {
    if (IsFinished()) {
        return endPositionMs.load(std::memory_order_acquire);
    }
    return IsEntryOpen() && GetMediaKind() != MediaKind::Picture ? GetCurrentPositionMs() : 0;
}

[[nodiscard]] auto cVaapiPlayer::GetEntryDetails() const -> EntryDetails {
    const cMutexLock lock(&entryInfoMutex);
    return entryDetails;
}

[[nodiscard]] auto cVaapiPlayer::GetFault() const -> MediaplayerFault {
    const cMutexLock lock(&entryInfoMutex);
    return lastFault;
}

[[nodiscard]] auto cVaapiPlayer::GetInfoText() const -> std::string {
    const cMutexLock lock(&entryInfoMutex);
    return entryInfoText;
}

[[nodiscard]] auto cVaapiPlayer::GetTitle() const -> std::string {
    const cMutexLock lock(&entryInfoMutex);
    if (!entryDetails.title.empty()) {
        return entryDetails.title;
    }
    const size_t index = currentIndex.load(std::memory_order_relaxed);
    return (index < playlist.size()) ? playlist.at(index).title : std::string{};
}

// ============================================================================
// === cPlayer OVERRIDES (public) ===
// ============================================================================

[[nodiscard]] auto cVaapiPlayer::FramesPerSecond() -> double {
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
    const int durationMs = cachedDurationMs.load(std::memory_order_acquire);
    if (durationMs < 0) {
        return false; // no entry open
    }
    Total = durationMs;
    // Not GetSTC(): its seek-target fallback keeps the bar off 0 during a seek burst.
    Current = GetCurrentPositionMs();
    return true;
}

[[nodiscard]] auto cVaapiPlayer::GetReplayMode(bool &Play, bool &Forward, int &Speed) -> bool {
    // Speed: -1 = normal play or pause, 0 = single-speed trick, > 0 = multi-speed notch. Slow motion reports
    // Play=false.
    if (entryKind.load(std::memory_order_acquire) == MediaKind::Picture) {
        Play = slideshowRunning.load(std::memory_order_acquire); // a held picture counts as paused
        Forward = true;
        Speed = -1;
        return true;
    }
    const PlayMode mode = playMode.load(std::memory_order_acquire);
    const bool inTrick = mode == PlayMode::Fast || mode == PlayMode::Slow;
    Play = mode == PlayMode::Play || mode == PlayMode::Fast;
    Forward = !inTrick || trickForward.load(std::memory_order_acquire);
    Speed = -1;
    if (inTrick) {
        Speed = Setup.MultiSpeedMode != 0 ? std::abs(trickSpeedIndex.load(std::memory_order_acquire) - VDR_NORMAL_SPEED)
                                          : 0;
    }
    return true;
}

auto cVaapiPlayer::SetAudioTrack(eTrackType Type, const tTrackId * /*TrackId*/) -> void {
    // All tracks register as ttAudio, so the range check also rejects a non-audio Type.
    const int index = static_cast<int>(Type) - static_cast<int>(ttAudioFirst);
    if (index < 0 || index >= audioSwitch.trackCount.load(std::memory_order_acquire)) {
        return;
    }
    // menuIndex is the latest request, not the playing track: A, B, A before B was served must stage A.
    if (audioSwitch.menuIndex.exchange(index, std::memory_order_acq_rel) == index) {
        return; // already selected
    }
    ExitTrickInPlace(); // PerformAudioSwitch() re-anchors itself
    ArmDemuxInterrupt();
    audioSwitch.targetIndex.store(index, std::memory_order_release);
    audioSwitch.pending.store(true, std::memory_order_release);
    WakeDemux();
}

auto cVaapiPlayer::SetSubtitleTrack(eTrackType Type, const tTrackId * /*TrackId*/) -> void {
    int index = -1;
    if (Type != ttNone) {
        // Also rejects a non-subtitle Type.
        index = static_cast<int>(Type) - static_cast<int>(ttSubtitleFirst);
        if (index < 0 || index >= subtitleSwitch.trackCount.load(std::memory_order_acquire)) {
            return;
        }
    }
    // Redundant re-selections (VDR's EnsureSubtitleTrack(), the chooser) would each abort a demux read and starve audio
    // and video.
    if (subtitleSwitch.menuIndex.exchange(index, std::memory_order_acq_rel) == index) {
        return;
    }
    ArmDemuxInterrupt();
    subtitleSwitch.targetIndex.store(index, std::memory_order_release);
    subtitleSwitch.pending.store(true, std::memory_order_release);
    WakeDemux();
}

// ============================================================================
// === cPlayer OVERRIDES (protected) ===
// ============================================================================

auto cVaapiPlayer::Activate(bool On) -> void {
    // The demux thread opens the first entry, as a slow URL or a row of broken entries would stall VDR's main loop
    // here.
    if (On) {
        demuxRunning.store(true, std::memory_order_release);
        if (!Start()) [[unlikely]] {
            demuxRunning.store(false, std::memory_order_release);
            SetFault(AvFault(AVERROR(EAGAIN)));
            endFailed.store(true, std::memory_order_release);
            state.store(State::Stopped, std::memory_order_release);
        }
    } else {
        StopDemux();
        if (subtitles) {
            subtitles->Shutdown(); // while the display is still attached
        }
        CloseCurrentEntry();
        // Only for a cDevice detach while the player lives; the teardown is ~cVaapiPlayer().
        if (auto *vaapiDevice = FindPrimaryVaapiDevice(); vaapiDevice != nullptr) {
            vaapiDevice->ResetDisplayMode();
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
        SetFault(AvFault(AVERROR(ENOMEM)));
        endFailed.store(true, std::memory_order_release);
        state.store(State::Stopped, std::memory_order_release);
        return;
    }

    const size_t first = currentIndex.load(std::memory_order_acquire);
    if (!OpenPlayableEntry(first, +1)) {
        if (!stopping.load(std::memory_order_acquire)) {
            endFailed.store(true, std::memory_order_release);
        }
        state.store(State::Stopped, std::memory_order_release);
        return;
    }
    if (currentIndex.load(std::memory_order_acquire) != first) {
        startPositionMs = 0; // the resume position belongs to the entry that failed
    }
    ApplyStartPosition(); // before the first packet is read
    openEntryIndex.store(currentIndex.load(std::memory_order_acquire), std::memory_order_release);

    // A read packet is held while the device refuses it (a full queue): the cursor has passed it, so dropping it would
    // leave a gap in the stream.
    MediaPacketStream packetStream{MediaPacketStream::Video};
    bool packetPending = false;

    // Each iteration: serve staged commands, park while paused, honor backpressure, then read and submit one packet or
    // do one reverse step.
    while (!stopping.load(std::memory_order_acquire)) {
        // -- seek ----------------------------------------------------------------
        if (seekPending.load(std::memory_order_acquire)) {
            SeekOrigin origin = SeekOrigin::Current;
            int64_t deltaMs = 0;
            {
                const cMutexLock lock(&seekMutex);
                // Cleared before the seek, as av_seek_frame() polls the same callback and would abort. A newer request
                // re-arms it.
                ioInterrupt.store(false, std::memory_order_release);
                origin = std::exchange(seekOrigin, SeekOrigin::Current);
                deltaMs = std::exchange(seekDeltaMs, 0);
                seekPending.store(false, std::memory_order_release);
            }
            if (origin != SeekOrigin::Current || deltaMs != 0) { // +x and -x cancel out
                // A packet from before the seek would push an old PTS through the new GOP. A failed seek moved nothing:
                // it stays next.
                const bool moved = PerformSeek(origin, deltaMs);
                if (moved && packetPending) {
                    av_packet_unref(packet.get());
                    packetPending = false;
                }
            }
        }

        // -- trick transition ----------------------------------------------------
        // Before the pause branch, so an exit to pause still re-anchors.
        if (const TrickCommand command = trickCommand.exchange(TrickCommand::None, std::memory_order_acq_rel);
            command != TrickCommand::None) {
            ioInterrupt.store(false, std::memory_order_release); // as for the seek
            if (packetPending) {                                 // of the previous feed mode; the transition flushes
                av_packet_unref(packet.get());
                packetPending = false;
            }
            PerformTrickTransition(command);
        }

        // -- audio track switch --------------------------------------------------
        // Before the pause branch, so a frozen player still switches.
        if (audioSwitch.pending.exchange(false, std::memory_order_acq_rel)) {
            ioInterrupt.store(false, std::memory_order_release); // as for the seek
            if (const int target = audioSwitch.targetIndex.exchange(-1, std::memory_order_relaxed); target >= 0) {
                // A switch has flushed, so the held packet is stale.
                if (PerformAudioSwitch(target) && packetPending) {
                    av_packet_unref(packet.get());
                    packetPending = false;
                }
                RefreshInfoText();
            }
        }

        // -- subtitle track switch ----------------------------------------------
        // The pending flag gates the target, as -1 (off) is a valid one.
        if (subtitleSwitch.pending.exchange(false, std::memory_order_acq_rel)) {
            // Else the next read aborts. The held packet stays valid without a flush.
            ioInterrupt.store(false, std::memory_order_release);
            PerformSubtitleSwitch(subtitleSwitch.targetIndex.load(std::memory_order_acquire));
            RefreshInfoText();
        }

        // -- next ----------------------------------------------------------------
        if (entryStepPending.load(std::memory_order_acquire)) {
            // No step (Next, then Prev, or the entry playing selected) keeps the held packet and the trick mode.
            if (const int step = TakeEntryStep(currentIndex.load(std::memory_order_acquire)); step != 0) {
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
                // A key aborted it, the picture is fine: load it after the key, unless that steps away.
                stillPending.store(true, std::memory_order_release);
            } else {
                // Unreadable: skipped in the direction of travel, forward from the first entry.
                entryFailed = true;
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
                slideTimer.Set(MEDIAPLAYER_SLIDE_MS); // a started slideshow shows this one first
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
                pauseCondition.TimedWait(pauseMutex, MEDIAPLAYER_PAUSE_WAKE_MS);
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
                pauseCondition.TimedWait(pauseMutex, MEDIAPLAYER_PAUSE_WAKE_MS);
            }
            continue;
        }

        // -- backpressure ---------------------------------------------------------
        auto *vaapiDevice = FindPrimaryVaapiDevice();
        if (vaapiDevice == nullptr) [[unlikely]] {
            cCondWait::SleepMs(MEDIAPLAYER_IDLE_SLEEP_MS);
            continue;
        }
        // One snapshot for this iteration.
        const PlayMode mode = playMode.load(std::memory_order_acquire);
        const bool trickActive = mode == PlayMode::Fast || mode == PlayMode::Slow;

        // An Enter* command staged since the check above has not set up its feed yet: the loop top takes it first.
        if (trickActive && trickCommand.load(std::memory_order_acquire) != TrickCommand::None) {
            continue;
        }

        // -- reverse trick feed: one keyframe step per iteration -------------------
        if (trickActive && !trickForward.load(std::memory_order_acquire)) {
            if (packetPending) { // left over from another feed mode
                av_packet_unref(packet.get());
                packetPending = false;
            }
            // Before reading: the trick queue is 1 deep and drops overflow.
            if (!vaapiDevice->IsMediaplayerTrickDue()) {
                cCondWait::SleepMs(MEDIAPLAYER_FEED_SLEEP_MS);
                continue;
            }
            if (!PerformReverseStep(vaapiDevice, packet.get())) {
                cCondWait::SleepMs(MEDIAPLAYER_IDLE_SLEEP_MS);
            }
            continue;
        }

        // Only for new reads: a held audio packet may be what clears the condition. Trick modes pace on
        // IsMediaplayerTrickDue() at the submit instead, as this gate measures the queues of normal play.
        if (!packetPending && !trickActive && vaapiDevice->IsMediaplayerFeedFull()) {
            cCondWait::SleepMs(MEDIAPLAYER_FEED_SLEEP_MS);
            continue;
        }

        // -- read and dispatch one packet in demux order --------------------------
        // AdvancePlaylist() runs after the lock scope (invariant 1).
        bool didWork = false;
        bool advanceAfterUnlock = false;
        int readError = 0;
        if (!packetPending) {
            // -- real-time pacing ------------------------------------------------
            // Only for new reads, as a held audio packet would starve the clock the lookahead waits on. No throttle
            // until audio anchors.
            if (const int64_t lookahead = GetLookahead90k(vaapiDevice);
                lookahead != AV_NOPTS_VALUE && lookahead > MEDIAPLAYER_LOOKAHEAD_MAX_90K) {
                cCondWait::SleepMs(MEDIAPLAYER_FEED_SLEEP_MS);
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
                readError = source->GetReadError();
            } else if (ret == AVERROR_EXIT) {
                break; // shutdown
            }
            // AVERROR(EAGAIN) falls through to the idle sleep below.
        }

        if (packetPending && packetStream == MediaPacketStream::Subtitle) {
            // Cues are tiny and sparse, so they bypass queues and throttles; in a trick mode their timing means
            // nothing.
            if (subtitles && !trickActive) {
                subtitles->Convert(packet.get());
            }
            av_packet_unref(packet.get());
            packetPending = false;
            didWork = true;
        } else if (packetPending && trickActive && packetStream == MediaPacketStream::Audio) {
            // No audio in trick modes, and the lookahead reference must not advance.
            av_packet_unref(packet.get());
            packetPending = false;
            didWork = true;
        } else if (packetPending && trickActive) {
            // Slow motion decodes every frame. Fast forward shows keyframes only: the others pass ungated, for the
            // decoder's FF filter to drop. Paced packets wait for the 1-deep trick queue.
            const bool paced = mode == PlayMode::Slow || (packet->flags & AV_PKT_FLAG_KEY) != 0;
            if (paced && !vaapiDevice->IsMediaplayerTrickDue()) {
                cCondWait::SleepMs(MEDIAPLAYER_FEED_SLEEP_MS); // retry the held packet
            } else if (vaapiDevice->SubmitVideoPacket(packet.get())) {
                av_packet_unref(packet.get());
                packetPending = false;
                didWork = true;
            }
        } else if (packetPending) {
            const bool submitted = (packetStream == MediaPacketStream::Video)
                                       ? vaapiDevice->SubmitVideoPacket(packet.get())
                                       : vaapiDevice->SubmitAudioPacket(packet.get());
            if (submitted) {
                // See latestAudioPts; the demux thread is its sole writer, so load and store suffice.
                if (packetStream == MediaPacketStream::Audio) {
                    if (const int64_t packetPts = PacketClock90k(packet.get()); packetPts != AV_NOPTS_VALUE) {
                        const int64_t prev = latestAudioPts.load(std::memory_order_relaxed);
                        if (prev == AV_NOPTS_VALUE || packetPts > prev) {
                            latestAudioPts.store(packetPts, std::memory_order_release);
                        }
                    }
                }
                av_packet_unref(packet.get());
                packetPending = false;
                didWork = true;
            }
            // Refused: the packet is held and retried.
        }

        if (advanceAfterUnlock) {
            if (trickActive) {
                // First, so that the tail and the next entry play at normal speed, as in dvbplayer.
                EndTrick(PlayMode::Play);
                dsyslog("vaapivideo/mediaplayer: trick reached EOF -- resuming play");
            }
            DrainTailAtEof();
            if (stopping.load(std::memory_order_acquire)) {
                break;
            }
            // A command ended the drain: the loop top serves it, and the tail drains again at the next EOF.
            if (playMode.load(std::memory_order_acquire) != PlayMode::Play ||
                trickCommand.load(std::memory_order_acquire) != TrickCommand::None ||
                seekPending.load(std::memory_order_acquire) || entryStepPending.load(std::memory_order_acquire) ||
                audioSwitch.pending.load(std::memory_order_acquire) ||
                subtitleSwitch.pending.load(std::memory_order_acquire)) {
                continue;
            }
            if (readError != 0) {
                entryFailed = true;
                SetFault(AvFault(readError));
            }
            AdvancePlaylist(+1);
            if (state.load(std::memory_order_acquire) == State::Eof) {
                break;
            }
            continue;
        }

        if (!didWork) {
            cCondWait::SleepMs(MEDIAPLAYER_IDLE_SLEEP_MS);
        }
    }
}

auto cVaapiPlayer::StopDemux() -> void {
    stopping.store(true, std::memory_order_release);
    ioInterrupt.store(true, std::memory_order_release); // breaks a blocked network read
    WakeDemux();
    // Wait, never Cancel(): a picture decode polls no flag, and a cancelled thread could run on while the teardown
    // frees what it uses.
    constexpr uint64_t kStopLogMs = 3000;
    const cTimeMs elapsed;
    bool logged = false;
    while (demuxRunning.load(std::memory_order_acquire) || Active()) {
        if (!logged && elapsed.Elapsed() > kStopLogMs) {
            isyslog("vaapivideo/mediaplayer: waiting for the demux thread to stop");
            logged = true;
        }
        cCondWait::SleepMs(MEDIAPLAYER_IDLE_SLEEP_MS);
    }
}

auto cVaapiPlayer::WakeDemux() -> void {
    const cMutexLock lock(&pauseMutex);
    pauseCondition.Broadcast();
}

// ============================================================================
// === PLAYLIST ENTRIES ===
// ============================================================================

auto cVaapiPlayer::AdvancePlaylist(int step) -> void {
    // One that broke off resumes there; before its first picture an older bookmark stays.
    if (const MediaBookmark bookmark = entryFailed ? BuildBookmark() : MediaBookmark{}; bookmark.positionMs > 0) {
        SaveBookmark(bookmark);
    }
    // Keys wait for the next entry; until it is open they would act on the one being closed.
    openEntryIndex.store(SIZE_MAX, std::memory_order_release);
    ExitTrickInPlace(); // the next entry starts at normal speed
    lastStepDirection = step < 0 ? -1 : +1;
    const size_t index = currentIndex.load(std::memory_order_acquire);
    // Left, so a stale position must not resume it when it is played alone.
    if (!entryFailed && index < playlist.size()) {
        const std::string left = NormalizeBookmarkUri(playlist.at(index).uri);
        DropBookmarks([&left](const MediaBookmark &bookmark) -> bool { return bookmark.uri == left; });
    }
    // The fault of the entry left stays on show while the next one plays, an older one does not: a fault at the end of
    // the list is one no playable entry followed. A film or song that broke off there can be resumed.
    const bool failed = std::exchange(entryFailed, false);
    const bool brokeOff = failed && entryKind.load(std::memory_order_acquire) != MediaKind::Picture;
    const int brokeOffMs = brokeOff ? GetCurrentPositionMs() : 0;
    if (!failed) {
        SetFault({});
    }
    // Release buffers and sockets now, not with the control.
    CloseCurrentEntry();
    // The pause belonged to the entry left.
    if (playMode.load(std::memory_order_acquire) == PlayMode::Pause) {
        playMode.store(PlayMode::Play, std::memory_order_release);
        DevicePlay();
    }
    const auto distance = static_cast<size_t>(std::abs(step));
    size_t target = index + distance;
    if (step < 0) {
        target = distance > index ? 0 : index - distance;
    }
    if (target >= playlist.size() || !OpenPlayableEntry(target, lastStepDirection)) {
        endFailed.store(GetFault().code != MediaplayerError::None || !HasPlaybackStarted(), std::memory_order_release);
        endPositionMs.store(brokeOffMs, std::memory_order_release);
        state.store(State::Eof, std::memory_order_release);
        return;
    }
    openEntryIndex.store(currentIndex.load(std::memory_order_acquire), std::memory_order_release);
}

auto cVaapiPlayer::ApplyStartPosition() -> void {
    const int targetMs = std::exchange(startPositionMs, 0); // first entry only
    if (targetMs <= 0) {
        return;
    }
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return;
    }
    // Unseekable, within SeekToMs()'s 1 s tail margin, or a song (stopped once inside its album).
    const int totalMs = source->GetDurationMs();
    if (totalMs <= 0 || targetMs >= totalMs - 1000 || (startAtBookmark && IsSingleSong(totalMs))) {
        return;
    }
    // No FlushForSeek(), as nothing was submitted yet.
    if (!source->Seek(static_cast<int64_t>(targetMs) * PTS_TICKS_PER_MS)) {
        isyslog("vaapivideo/mediaplayer: failed to seek to %dms -- starting from the beginning", targetMs);
        return;
    }
    pendingSeekTargetMs.store(targetMs, std::memory_order_release); // read until GetSTC() anchors
    isyslog("vaapivideo/mediaplayer: %s at %dms %s", startAtBookmark ? "resuming" : "starting", targetMs,
            startAtBookmark ? "from the bookmark" : "as requested");
}

auto cVaapiPlayer::CloseCurrentEntry() noexcept -> void {
    const cMutexLock lock(&sourceMutex);
    if (subtitles) {
        subtitles->Close(); // before the source goes away
    }
    if (auto *vaapiDevice = FindPrimaryVaapiDevice(); vaapiDevice != nullptr) {
        vaapiDevice->ClrAvailableTracks(); // or live TV would show them
        vaapiDevice->ClearForMediaplayer();
    }
    audioSwitch.menuIndex.store(-1, std::memory_order_release);
    audioSwitch.trackCount.store(0, std::memory_order_release);
    subtitleSwitch.trackCount.store(0, std::memory_order_release);
    subtitleSwitch.menuIndex.store(-1, std::memory_order_release);
    cachedDurationMs.store(-1, std::memory_order_release); // no entry open
    cachedVideoFps.store(0.0, std::memory_order_release);
    {
        const cMutexLock infoLock(&entryInfoMutex);
        entryDetails = {}; // GetTitle() falls back to the next entry's label
        entryInfoText.clear();
    }
    source.reset();
    pictureInput.reset();
}

auto cVaapiPlayer::DrainTailAtEof() -> void {
    auto *vaapiDevice = FindPrimaryVaapiDevice();
    if (vaapiDevice == nullptr) {
        return;
    }
    // A pause matters most: it stops the presenter, and the stall check would advance the playlist behind the user's
    // back.
    const auto aborted = [this]() noexcept -> bool {
        return stopping.load(std::memory_order_acquire) || playMode.load(std::memory_order_acquire) != PlayMode::Play ||
               trickCommand.load(std::memory_order_acquire) != TrickCommand::None ||
               seekPending.load(std::memory_order_acquire) || entryStepPending.load(std::memory_order_acquire) ||
               audioSwitch.pending.load(std::memory_order_acquire) ||
               subtitleSwitch.pending.load(std::memory_order_acquire);
    };
    const auto drainUntilEmpty = [&](auto &&getDepth) noexcept -> void {
        const cTimeMs timeout(MEDIAPLAYER_DRAIN_TIMEOUT_MS);
        cTimeMs stallTimer;
        size_t lastDepth = SIZE_MAX;
        while (true) {
            const size_t depth = getDepth();
            if (depth == 0) {
                return;
            }
            // Any drop from the last reading counts: the codec drain can raise the depth, and against a lifetime low
            // the rest would look stalled.
            if (depth < lastDepth) {
                stallTimer.Set();
            }
            lastDepth = depth;
            if (aborted() || timeout.TimedOut() ||
                stallTimer.Elapsed() > static_cast<uint64_t>(MEDIAPLAYER_DRAIN_STALL_MS)) {
                return;
            }
            cCondWait::SleepMs(MEDIAPLAYER_FEED_SLEEP_MS);
        }
    };

    // Flush the reorder tail into the reserve, then let everything reach the screen in real time.
    const cTimeMs elapsed;
    tsyslog("vaapivideo/mediaplayer: EOS tail drain requested -- depth=%zu", vaapiDevice->GetPendingPlayoutDepth());
    vaapiDevice->RequestEosDrain();
    drainUntilEmpty([vaapiDevice]() noexcept -> size_t { return vaapiDevice->GetPendingPlayoutDepth(); });
    const size_t left = vaapiDevice->GetPendingPlayoutDepth();
    dsyslog("vaapivideo/mediaplayer: EOS tail %s after %llums%s", left == 0 ? "drained" : "drain abandoned",
            static_cast<unsigned long long>(elapsed.Elapsed()),
            left == 0 ? "" : (aborted() ? " -- user command" : " -- stalled"));
}

[[nodiscard]] auto cVaapiPlayer::ExpandPlaylistUrl(size_t index) -> bool {
    const PlaylistEntry list = playlist.at(index);
    if (!HasUrlScheme(list.uri)) {
        return false;
    }
    std::vector<PlaylistEntry> rows =
        ParseM3u(cVaapiMediaSource{&stopping, &ioInterrupt}.FetchPlaylist(list.uri), list.uri);
    if (rows.empty()) {
        return false;
    }
    for (PlaylistEntry &row : rows) {
        if (row.title.empty()) {
            row.title =
                rows.size() == 1 ? list.title : Basename(RedactUri(row.uri)); // a station's list: one untitled stream
        }
    }
    isyslog("vaapivideo/mediaplayer: loaded playlist '%s' -- entries=%zu", RedactUri(list.uri).c_str(), rows.size());
    const cMutexLock lock(&entryInfoMutex);
    const auto at = playlist.erase(playlist.begin() + static_cast<std::ptrdiff_t>(index));
    playlist.insert(at, std::make_move_iterator(rows.begin()), std::make_move_iterator(rows.end()));
    entryCount.store(playlist.size(), std::memory_order_release);
    return true;
}

[[nodiscard]] auto cVaapiPlayer::IsSingleSong(int durationMs) const noexcept -> bool {
    return entryCount.load(std::memory_order_acquire) <= 1 && !originIsPlaylist &&
           entryKind.load(std::memory_order_acquire) == MediaKind::Audio &&
           durationMs < MEDIAPLAYER_AUDIO_RESUME_MIN_MS;
}

[[nodiscard]] auto cVaapiPlayer::OpenCurrentEntry() -> MediaplayerFault {
    // Not `device`, which would shadow cPlayer::device (-Wshadow).
    auto *vaapiDevice = FindPrimaryVaapiDevice();
    if (vaapiDevice == nullptr || !vaapiDevice->IsHardwareReady()) {
        return {.code = MediaplayerError::NoDevice, .text = "no ready vaapivideo primary device"};
    }
    const PlaylistEntry &entry = playlist.at(currentIndex.load(std::memory_order_relaxed));
    if (IsNamedPipe(entry.uri)) {
        return {.code = MediaplayerError::Unplayable, .text = "a named pipe"};
    }
    // Without sourceMutex (invariant 5); only the demux thread replaces the source.
    std::unique_ptr<cVaapiMediaSource> nextSource;
    if (!IsPictureUri(entry.uri)) {
        nextSource = std::make_unique<cVaapiMediaSource>(&stopping, &ioInterrupt);
        if (MediaplayerFault fault = nextSource->Open(entry.uri); fault.code != MediaplayerError::None) {
            return fault;
        }
    }
    if (!nextSource || nextSource->IsPicture()) {
        // ShowEntryStill() decodes it, from the probed input if there is one, so a URL is fetched once. A still needs
        // no display mode of its own.
        pictureInput = std::move(nextSource);
        vaapiDevice->ResetDisplayMode();
        const cMutexLock lock(&sourceMutex);
        cachedDurationMs.store(0, std::memory_order_release);
        cachedVideoFps.store(0.0, std::memory_order_release);
        latestAudioPts.store(AV_NOPTS_VALUE, std::memory_order_release);
        pendingSeekTargetMs.store(-1, std::memory_order_release);
        {
            const cMutexLock infoLock(&entryInfoMutex);
            entryDetails = {};
            entryDetails.title = entry.title;
            pictureSource.clear();
        }
        entryKind.store(MediaKind::Picture, std::memory_order_release);
        stillPending.store(true, std::memory_order_release);
        RefreshInfoText();
        entrySerial.fetch_add(1, std::memory_order_acq_rel);
        return {};
    }
    const bool hasVideo = nextSource->HasVideo();
    // Unlike live TV this needs no decoded frame, as the container knows rate and size, and the drained pipeline gives
    // the modeset an idle window. Requested below, once the codecs have opened.
    StreamModeRequest modeRequest{};
    if (const auto &videoInfo = nextSource->GetVideoInfo();
        videoInfo.codedWidth > 0 && videoInfo.codedHeight > 0 && videoInfo.fpsNum > 0 && videoInfo.fpsDen > 0) {
        // Field rate for interlaced content, as the deinterlacer emits 2 frames per coded one. Rounded as in the filter
        // chain, or its republish would look like a second format to the stability gate. The bound guards the cast
        // against an absurd r_frame_rate.
        const int64_t rateNum = static_cast<int64_t>(videoInfo.fpsNum) * 1000 * (videoInfo.streamInterlaced ? 2 : 1);
        const int64_t rateMilliHz = (rateNum + (videoInfo.fpsDen / 2)) / videoInfo.fpsDen;
        if (rateMilliHz > 0 && std::in_range<uint32_t>(rateMilliHz)) {
            modeRequest = {.height = static_cast<uint32_t>(videoInfo.codedHeight),
                           .rateMilliHz = static_cast<uint32_t>(rateMilliHz),
                           .width = static_cast<uint32_t>(videoInfo.codedWidth)};
        }
    }
    if (!vaapiDevice->OpenForMediaplayer(nextSource->GetVideoInfo(), nextSource->GetAudioInfo())) {
        vaapiDevice->ClearForMediaplayer();
        const AVCodecID codecId = hasVideo ? nextSource->GetVideoInfo().codecId : nextSource->GetAudioInfo().codecId;
        return {.code = MediaplayerError::Unplayable,
                .text = std::format("cannot decode {}", avcodec_get_name(codecId))};
    }
    // Only now, as a failed entry must not leave its rate on the panel, yet ahead of every frame. An audio entry's
    // still goes back to the default mode.
    if (modeRequest.IsValid()) {
        vaapiDevice->EvaluateDisplayMode(modeRequest, PlaybackSource::Mediaplayer, /*immediate=*/true);
    } else if (!hasVideo) {
        vaapiDevice->ResetDisplayMode();
    }
    EntryDetails details;
    details.title = entry.title;
    if (hasVideo) {
        details.fps = nextSource->GetVideoFps();
        std::tie(details.width, details.height) = nextSource->GetVideoCodedSize();
    } else {
        const auto &tags = nextSource->GetTags();
        details.album = tags.album;
        details.artist = tags.artist;
        if (!tags.title.empty()) {
            details.title = tags.artist.empty() ? tags.title : std::format("{} - {}", tags.artist, tags.title);
        }
    }
    // Published and reset under one lock.
    const cMutexLock lock(&sourceMutex);
    source = std::move(nextSource);
    {
        const cMutexLock infoLock(&entryInfoMutex);
        entryDetails = std::move(details);
        pictureSource.clear();
    }
    entryKind.store(hasVideo ? MediaKind::Video : MediaKind::Audio, std::memory_order_release);
    stillPending.store(!hasVideo, std::memory_order_release);
    entrySerial.fetch_add(1, std::memory_order_acq_rel);
    cachedDurationMs.store(source->GetDurationMs(), std::memory_order_release);
    cachedVideoFps.store(source->GetVideoFps(), std::memory_order_release);
    // A new PTS timeline.
    latestAudioPts.store(AV_NOPTS_VALUE, std::memory_order_release);
    pendingSeekTargetMs.store(-1, std::memory_order_release);
    // A request left from the previous entry is void.
    audioSwitch.pending.store(false, std::memory_order_release);
    audioSwitch.targetIndex.store(-1, std::memory_order_release);
    RegisterAudioTracks();
    // One converter per player.
    if (!subtitles) {
        subtitles = std::make_unique<cSubtitleConverter>(vaapiDevice);
    } else {
        subtitles->Close();
    }
    subtitleSwitch.pending.store(false, std::memory_order_release);
    subtitleSwitch.targetIndex.store(-1, std::memory_order_release);
    RegisterSubtitleTracks();
    RefreshInfoText();
    playbackStarted.store(true, std::memory_order_release);
    return {};
}

[[nodiscard]] auto cVaapiPlayer::OpenPlayableEntry(size_t index, int step) -> bool {
    constexpr int kExpandLimit = 8; // playlists that name each other would expand forever
    int expanded = 0;
    while (index < playlist.size() && !stopping.load(std::memory_order_acquire)) {
        currentIndex.store(index, std::memory_order_release);
        MediaplayerFault fault = OpenCurrentEntry();
        if (fault.code == MediaplayerError::None) {
            return true;
        }
        if (ioInterrupt.exchange(false, std::memory_order_acq_rel) ||
            entryStepPending.load(std::memory_order_acquire)) {
            // A key aborted the open, the entry is fine: go where Next/Prev points, else open it again.
            if (const int requested = TakeEntryStep(index); requested != 0) {
                const auto distance = static_cast<size_t>(std::abs(requested));
                index = requested < 0 ? index - std::min(distance, index) : index + distance;
                step = requested < 0 ? -1 : +1;
                lastStepDirection = step;
            }
            continue;
        }
        // Only after libavformat has refused it, so nothing that plays is fetched twice.
        if (fault.code == MediaplayerError::Unplayable && expanded < kExpandLimit && ExpandPlaylistUrl(index)) {
            ++expanded;
            continue;
        }
        if (stopping.load(std::memory_order_acquire) || ioInterrupt.load(std::memory_order_acquire)) {
            continue; // a key during that fetch
        }
        esyslog("vaapivideo/mediaplayer: cannot play '%s' -- %s%s", RedactUri(playlist.at(index).uri).c_str(),
                fault.text.c_str(), playlist.size() > 1 ? ", skipped" : "");
        SetFault(std::move(fault));
        if (step < 0 && index == 0) {
            step = +1;                // nothing before the first entry
            lastStepDirection = step; // or a picture failing later would turn back here
        }
        index = step < 0 ? index - 1 : index + 1;
    }
    return false;
}

auto cVaapiPlayer::SetFault(MediaplayerFault fault) -> void {
    if (fault.code != MediaplayerError::None) {
        // Named, as the next entry plays by the time anyone reads it.
        fault.text += std::format(" ({})", playlist.at(currentIndex.load(std::memory_order_acquire)).title);
    }
    const cMutexLock lock(&entryInfoMutex);
    lastFault = std::move(fault);
}

[[nodiscard]] auto cVaapiPlayer::TakeEntryStep(size_t index) -> int {
    const cMutexLock lock(&entryStepMutex);
    if (!entryStepPending.exchange(false, std::memory_order_acq_rel)) {
        return 0;
    }
    // As for the seek: the next open polls the same callback.
    ioInterrupt.store(false, std::memory_order_release);
    const int delta = std::exchange(entryStepDelta, 0);
    const std::optional<size_t> target = std::exchange(entryStepTarget, std::nullopt);
    return target ? static_cast<int>(*target) - static_cast<int>(index) + delta : delta;
}

// ============================================================================
// === ENTRY INFO ===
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

/// cDisplayTracks label such as "ac3 5.1 (eng)"; short, as tTrackId::description is char[32].
[[nodiscard]] auto AudioTrackLabel(const cVaapiMediaSource::AudioTrackInfo &track) -> std::string {
    std::string label = avcodec_get_name(track.info.codecId);
    if (const std::string_view layout = AudioLayoutLabel(track.srcChannels); !layout.empty()) {
        label += std::format(" {}", layout);
    }
    if (!track.language.empty()) {
        label += std::format(" ({})", track.language);
    }
    return label;
}

/// @p ms as h:mm:ss; negative counts as 0.
[[nodiscard]] auto FormatHms(int ms) -> cString {
    if (ms <= 0) {
        return "0:00:00";
    }
    const int seconds = ms / 1000;
    return cString::sprintf("%d:%02d:%02d", seconds / 3600, (seconds / 60) % 60, seconds % 60);
}

/// The file-info text: one "label: value" line per row, the values aligned after the longest label in characters, not
/// bytes; an empty label gives a blank line.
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

/// cDisplaySubtitleTracks label such as "SRT (ger)"; short, as tTrackId::description is char[32].
[[nodiscard]] auto SubtitleTrackLabel(const cVaapiMediaSource::SubtitleTrackInfo &track) -> std::string {
    std::string label = SubtitleCodecName(track.codecId);
    if (!track.language.empty()) {
        label += std::format(" ({})", track.language);
    }
    return label;
}
} // namespace

[[nodiscard]] auto cVaapiPlayer::FormatInfoText() const -> std::string {
    const MediaKind kind = entryKind.load(std::memory_order_acquire);
    if (!source && kind != MediaKind::Picture) {
        return {};
    }
    const size_t index = currentIndex.load(std::memory_order_relaxed);

    std::vector<std::pair<std::string, std::string>> rows;
    if (index < playlist.size()) {
        rows.emplace_back(tr("Title"), kind == MediaKind::Audio ? GetTitle() : playlist.at(index).title);
        rows.emplace_back("URI", RedactUri(playlist.at(index).uri));
        rows.emplace_back();
    }
    if (kind == MediaKind::Picture) {
        {
            const cMutexLock infoLock(&entryInfoMutex);
            rows.emplace_back(tr("Picture"), pictureSource);
        }
        if (playlist.size() > 1) {
            rows.emplace_back(tr("Playlist"), std::format("{}/{}", index + 1, playlist.size()));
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
        const auto &videoInfo = source->GetVideoInfo();
        const double fps = source->GetVideoFps();
        std::string video = std::format("{} {}x{}", avcodec_get_name(videoInfo.codecId), w, h);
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
        rows.emplace_back(tr("Audio"), std::format("({})", TranslateLabel(noTracks)));
    }
    for (size_t i = 0; i < tracks.size(); ++i) {
        const auto &track = tracks.at(i);
        const std::string_view layout = AudioLayoutLabel(track.srcChannels);
        const std::string channels = layout.empty() ? std::format("{} ch", track.srcChannels) : std::string{layout};
        const std::string language = track.language.empty() ? std::string{} : std::format(" [{}]", track.language);
        // "* " marks the active track.
        rows.emplace_back(std::format("{} {}", tr("Audio"), i + 1),
                          std::format("{}{} {} Hz {}{}", std::cmp_equal(i, current) ? "* " : "  ",
                                      avcodec_get_name(track.info.codecId), track.info.sampleRate, channels, language));
    }
    const auto &subtitleTracks = source->GetSubtitleTracks();
    const int currentSubtitle = source->GetCurrentSubtitleTrack();
    for (size_t i = 0; i < subtitleTracks.size(); ++i) {
        const auto &track = subtitleTracks.at(i);
        const std::string language = track.language.empty() ? std::string{} : std::format(" [{}]", track.language);
        rows.emplace_back(std::format("{} {}", tr("Subtitle"), i + 1),
                          std::format("{}{}{}", std::cmp_equal(i, currentSubtitle) ? "* " : "  ",
                                      SubtitleCodecName(track.codecId), language));
    }
    if (playlist.size() > 1) {
        rows.emplace_back(tr("Playlist"), std::format("{}/{}", index + 1, playlist.size()));
    }
    return FormatInfoRows(rows);
}

auto cVaapiPlayer::RefreshInfoText() -> void {
    std::string text = FormatInfoText();
    const cMutexLock lock(&entryInfoMutex);
    entryInfoText = std::move(text);
}

// ============================================================================
// === STILL PICTURES ===
// ============================================================================

[[nodiscard]] auto cVaapiPlayer::BuildNowPlayingCaption() const -> std::string {
    const size_t index = currentIndex.load(std::memory_order_acquire);
    const auto &tags = source->GetTags();
    std::string caption = tags.title;
    if (caption.empty() && index < playlist.size()) {
        caption = playlist.at(index).title;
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
        caption += std::format("\n{}/{}", index + 1, playlist.size());
    }
    return caption;
}

[[nodiscard]] auto cVaapiPlayer::ShowEntryStill() -> bool {
    auto *vaapiDevice = FindPrimaryVaapiDevice();
    const size_t index = currentIndex.load(std::memory_order_acquire);
    if (vaapiDevice == nullptr || index >= playlist.size()) [[unlikely]] {
        return false;
    }
    const std::string &uri = playlist.at(index).uri;
    if (entryKind.load(std::memory_order_acquire) == MediaKind::Picture) {
        // The probed input serves once; a retry after a key opens the URI anew.
        int error = AVERROR_INVALIDDATA;
        auto picture =
            pictureInput ? pictureInput->LoadPicture(uri) : LoadStillFromUri(uri, &stopping, &ioInterrupt, &error);
        pictureInput.reset();
        // A key during the decode goes first: a picture it steps away from is not shown.
        if (ioInterrupt.load(std::memory_order_acquire) || stopping.load(std::memory_order_acquire)) {
            return false;
        }
        if (!picture) {
            SetFault(AvFault(error));
            return false;
        }
        {
            const cMutexLock lock(&entryInfoMutex);
            pictureSource = picture->source;
        }
        RefreshInfoText();
        (void)vaapiDevice->PresentStill(std::move(picture), {});
        playbackStarted.store(true, std::memory_order_release);
        slideTimer.Set(MEDIAPLAYER_SLIDE_MS); // counts from the picture on screen
        return true;
    }
    // The embedded cover, else a cover file in the folder, else the caption alone.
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
    // Decoded without sourceMutex: the art is a copy.
    std::shared_ptr<const StillImage> cover =
        art.packet ? LoadStillFromPacket(art.packet.get(), art.codecpar.get()) : nullptr;
    if (!cover) {
        if (const std::string file = FindFolderCover(uri); !file.empty()) {
            // Decoded again only when the file changes, as an album's tracks share it.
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
        stillPending.store(true, std::memory_order_release); // a key cut the cover load short
        return true;
    }
    (void)vaapiDevice->PresentStill(std::move(cover), std::move(caption));
    return true;
}

// ============================================================================
// === CLOCK AND SEEK ===
// ============================================================================

[[nodiscard]] auto cVaapiPlayer::GetCurrentPositionMs() const noexcept -> int {
    auto *vaapiDevice = FindPrimaryVaapiDevice();
    if (vaapiDevice == nullptr) {
        return 0;
    }
    if (const int64_t stc = vaapiDevice->GetSTC(); stc >= 0) {
        return static_cast<int>(stc / PTS_TICKS_PER_MS);
    }
    const int target = pendingSeekTargetMs.load(std::memory_order_acquire);
    return (target >= 0) ? target : 0;
}

[[nodiscard]] auto cVaapiPlayer::GetLookahead90k(const cVaapiDevice *vaapiDevice) const noexcept -> int64_t {
    if (vaapiDevice == nullptr) {
        return AV_NOPTS_VALUE;
    }
    // A pause parks the demux loop, and trick modes feed no audio: a stale lastAudio would block the throttle for good.
    if (playMode.load(std::memory_order_acquire) != PlayMode::Play) {
        return AV_NOPTS_VALUE;
    }
    const int64_t audioClock = vaapiDevice->GetAudioClock();
    const int64_t lastAudio = latestAudioPts.load(std::memory_order_acquire);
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
                return false; // a live entry took over since the key
            }
            break;
    }
    return SeekToMs(baseMs + deltaMs);
}

[[nodiscard]] auto cVaapiPlayer::SeekToMs(int64_t targetMs) -> bool {
    // Not locked here, so the hold shows at the call sites.
    if (!source) {
        return false;
    }
    auto *vaapiDevice = FindPrimaryVaapiDevice();
    if (vaapiDevice == nullptr) {
        return false;
    }

    const int totalMs = source->GetDurationMs();
    targetMs = std::max<int64_t>(0, targetMs);
    // 1 s tail margin: past the last keyframe it would look like a hang.
    if (totalMs > 0 && targetMs > totalMs - 1000) {
        targetMs = std::max<int64_t>(0, totalMs - 1000);
    }
    const int64_t targetPts = targetMs * PTS_TICKS_PER_MS;

    // The source first: when it fails, the device plays on untouched.
    if (!source->Seek(targetPts)) {
        esyslog("vaapivideo/mediaplayer: failed to seek to %lldms", static_cast<long long>(targetMs));
        return false;
    }

    vaapiDevice->FlushForSeek();
    if (subtitles) {
        subtitles->Clear();
    }
    // A PTS below the old maximum would stall the demuxer until audio caught up.
    latestAudioPts.store(AV_NOPTS_VALUE, std::memory_order_release);
    pendingSeekTargetMs.store(static_cast<int>(targetMs), std::memory_order_release);
    dsyslog("vaapivideo/mediaplayer: seeking to %lldms -- duration=%dms", static_cast<long long>(targetMs), totalMs);
    return true;
}

// ============================================================================
// === TRICK PLAY ===
// ============================================================================

auto cVaapiPlayer::AbortTrick(const char *reason) -> void {
    // Slow modes start from pause, fast ones from play.
    const bool toPause = playMode.load(std::memory_order_acquire) == PlayMode::Slow;
    EndTrick(toPause ? PlayMode::Pause : PlayMode::Play);
    if (toPause) {
        DeviceFreeze();
    }
    esyslog("vaapivideo/mediaplayer: %s -- leaving trick mode", reason);
}

auto cVaapiPlayer::CycleTrick(bool towardForward) -> void {
    const bool multiSpeed = Setup.MultiSpeedMode != 0;
    const bool sameDirection = trickForward.load(std::memory_order_acquire) == towardForward;
    switch (playMode.load(std::memory_order_acquire)) {
        case PlayMode::Fast:
            if (multiSpeed) {
                StepTrickSpeed(sameDirection ? +1 : -1);
                return;
            }
            if (sameDirection) {
                Play(); // single-speed: the second press or the key release ends the scan
                return;
            }
            [[fallthrough]]; // single-speed: restart in the pressed direction
        case PlayMode::Play:
            EnterTrick(PlayMode::Fast, towardForward, multiSpeed ? +1 : +VDR_MAX_SPEEDS);
            return;
        case PlayMode::Slow:
            if (multiSpeed) {
                StepTrickSpeed(sameDirection ? -1 : +1);
                return;
            }
            if (sameDirection) {
                Pause(); // single-speed: the second press ends slow motion
                return;
            }
            [[fallthrough]]; // single-speed: restart in the pressed direction
        case PlayMode::Pause:
            EnterTrick(PlayMode::Slow, towardForward, multiSpeed ? -1 : -VDR_MAX_SPEEDS);
            return;
    }
}

auto cVaapiPlayer::EndTrick(PlayMode nextMode) -> void {
    trickForward.store(true, std::memory_order_release);
    trickSpeedIndex.store(VDR_NORMAL_SPEED, std::memory_order_release);
    playMode.store(nextMode, std::memory_order_release);
    // Safe from either thread: DevicePlay() uses only atomics and thread-safe calls.
    DevicePlay();
}

auto cVaapiPlayer::EnterTrick(PlayMode mode, bool forward, int firstStep) -> void {
    const int durationMs = cachedDurationMs.load(std::memory_order_acquire);
    if (durationMs < 0) {
        return; // no entry open
    }
    // Audio and pictures have no keyframes to step.
    if (entryKind.load(std::memory_order_acquire) != MediaKind::Video) {
        return;
    }
    if (durationMs == 0 && (mode == PlayMode::Fast || !forward)) {
        // Both start with a seek.
        isyslog("vaapivideo/mediaplayer: trick play refused -- source has no known duration");
        return;
    }
    // First: StepTrickSpeed() wipes the decoder's lastPts (see trickAnchorMs).
    trickAnchorMs.store(GetCurrentPositionMs(), std::memory_order_release);
    trickForward.store(forward, std::memory_order_release);
    trickSpeedIndex.store(VDR_NORMAL_SPEED, std::memory_order_release);
    // The command before playMode: a visible mode must imply a visible command, or the demux thread runs the reverse
    // feed on targets not set up yet.
    ArmDemuxInterrupt(); // before the command (see ArmDemuxInterrupt())
    TrickCommand command = TrickCommand::EnterReverse;
    if (forward) {
        command = mode == PlayMode::Slow ? TrickCommand::EnterSlowForward : TrickCommand::EnterForward;
    }
    trickCommand.store(command, std::memory_order_release);
    playMode.store(mode, std::memory_order_release);
    // Before the wake, so that SetTrickSpeed()'s flush usually precedes the feed. From pause the device is still
    // frozen, from which cVaapiDevice::TrickSpeed() derives the slow modes.
    StepTrickSpeed(firstStep);
    WakeDemux();
}

auto cVaapiPlayer::ExitTrick(bool toPause) -> void {
    // Before DevicePlay() ends the trick; 0 means nothing was shown yet, so the entry anchor stays.
    if (const int pos = GetCurrentPositionMs(); pos > 0) {
        trickAnchorMs.store(pos, std::memory_order_release);
    }
    EndTrick(toPause ? PlayMode::Pause : PlayMode::Play);
    if (toPause) {
        DeviceFreeze();
    }
    ArmDemuxInterrupt(); // before the command (see ArmDemuxInterrupt())
    trickCommand.store(TrickCommand::Exit, std::memory_order_release);
    WakeDemux();
    dsyslog("vaapivideo/mediaplayer: leaving trick mode -- %s", toPause ? "pause" : "play");
}

[[nodiscard]] auto cVaapiPlayer::PerformReverseStep(cVaapiDevice *vaapiDevice, AVPacket *packet) -> bool {
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return false;
    }
    if (reverseTargetPts < 0) {
        // Past the file start: normal play from 0, as cDvbPlayer's rewind.
        EndTrick(PlayMode::Play);
        (void)SeekToMs(0);
        dsyslog("vaapivideo/mediaplayer: reverse reached the start -- resuming play");
        return true;
    }
    if (!source->Seek(reverseTargetPts)) {
        // Container seeks do not fail transiently: a retry would loop forever.
        AbortTrick("reverse step seek failed"); // Seek() logged the error
        return true;
    }
    source->KeepVideoPreroll();
    // Read forward to the keyframe the seek landed on.
    int64_t keyPts = AV_NOPTS_VALUE; // for a keyframe without a clock (program stream) that of the picture before
    MediaPacketStream stream{MediaPacketStream::Video};
    while (true) {
        const int ret = source->ReadPacket(packet, stream);
        if (ret == AVERROR_EOF) {
            // No keyframe up to the end: step further back.
            reverseTargetPts -= MEDIAPLAYER_REVERSE_RETRY_90K;
            return true;
        }
        if (ret != 0) {
            return false; // EAGAIN or EXIT: the loop serves the command
        }
        if (const int64_t clock90k = PacketClock90k(packet);
            stream == MediaPacketStream::Video && clock90k != AV_NOPTS_VALUE) {
            keyPts = clock90k;
        }
        if (stream == MediaPacketStream::Video && (packet->flags & AV_PKT_FLAG_KEY) != 0) {
            // Decode-only means before the origin: no keyframe lies between it and the target, so the start is reached.
            // Reading on would step ahead of the position.
            if ((packet->flags & AV_PKT_FLAG_DISCARD) != 0) {
                av_packet_unref(packet);
                reverseTargetPts = -1;
                return true;
            }
            if (keyPts != AV_NOPTS_VALUE) {
                break;
            }
        }
        av_packet_unref(packet); // audio / subtitles / GOP tail: reverse shows keyframes only
    }
    if (keyPts >= reverseShownPts) {
        av_packet_unref(packet);
        reverseTargetPts -= MEDIAPLAYER_REVERSE_RETRY_90K;
        return true;
    }
    packet->pts = keyPts;
    if (!vaapiDevice->SubmitVideoPacket(packet)) {
        av_packet_unref(packet); // the queue filled up meanwhile; the step is redone
        return false;
    }
    av_packet_unref(packet);
    reverseShownPts = keyPts;
    reverseTargetPts = keyPts - MEDIAPLAYER_REVERSE_EPSILON_90K;
    // For the replay bar, as reverse frames are sparse.
    pendingSeekTargetMs.store(static_cast<int>(keyPts / PTS_TICKS_PER_MS), std::memory_order_release);
    return true;
}

auto cVaapiPlayer::PerformTrickTransition(TrickCommand command) -> void {
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return;
    }
    // The keypress anchor is never -1 here, the read only a fallback.
    const int anchorMs = trickAnchorMs.load(std::memory_order_acquire);
    const int positionMs = anchorMs >= 0 ? anchorMs : GetCurrentPositionMs();
    // Every transition re-anchors: exits and fast or reverse entries purge the decoded reserve, leaving the demux
    // cursor ahead by as much; queued audio must not play into a trick; the position fallback needs re-arming.
    if (!SeekToMs(positionMs)) {
        // The purge left fast and reverse entries no timeline to run on. Slow entry and exits go on unmoved.
        if (command == TrickCommand::EnterForward || command == TrickCommand::EnterReverse) {
            AbortTrick("trick entry re-anchor seek failed");
        }
        return;
    }
    switch (command) {
        case TrickCommand::EnterForward:
            // The keyframe at or below the position is the start frame.
            source->KeepVideoPreroll();
            break;
        case TrickCommand::EnterReverse:
            // The first step lands on the keyframe at or before the position.
            reverseTargetPts = static_cast<int64_t>(positionMs) * PTS_TICKS_PER_MS;
            reverseShownPts = std::numeric_limits<int64_t>::max();
            break;
        case TrickCommand::EnterSlowForward:
            // The preroll discard stays: trick pacing shows every decoded frame, so a GOP of preroll would play in slow
            // motion.
        case TrickCommand::Exit:
        case TrickCommand::None:
            break;
    }
}

auto cVaapiPlayer::StepTrickSpeed(int increment) -> void {
    const int index = trickSpeedIndex.load(std::memory_order_acquire) + increment;
    if (index < 0 || std::cmp_greater_equal(index, VDR_SPEEDS.size())) [[unlikely]] {
        return; // unreachable by keys
    }
    const int entry = VDR_SPEEDS.at(static_cast<size_t>(index));
    if (entry == 0) {
        return; // sentinel: the speed saturates
    }
    trickSpeedIndex.store(index, std::memory_order_release);
    if (entry == 1) {
        if (playMode.load(std::memory_order_acquire) == PlayMode::Fast) {
            Play();
        } else {
            Pause();
        }
        return;
    }
    const bool forward = trickForward.load(std::memory_order_acquire);
    const bool slow = playMode.load(std::memory_order_acquire) == PlayMode::Slow;
    // As cDvbPlayer::TrickSpeed(): slow forward repeats every frame 2, 4 or 8 times; the stepping modes scale the
    // entry.
    const int multiplier = (slow && forward) ? 1 : VDR_SPEED_MULT;
    const int speed = std::min(entry > 0 ? multiplier / entry : -entry * multiplier, VDR_MAX_VIDEO_SLOWMOTION);
    dsyslog("vaapivideo/mediaplayer: trick %s %s -- notch=%d device_speed=%d", slow ? "slow" : "fast",
            forward ? "forward" : "backward", std::abs(index - VDR_NORMAL_SPEED), speed);
    DeviceTrickSpeed(speed, forward);
}

// ============================================================================
// === TRACK SWITCHING ===
// ============================================================================

[[nodiscard]] auto cVaapiPlayer::PerformAudioSwitch(int trackIndex) -> bool {
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return false;
    }
    auto *vaapiDevice = FindPrimaryVaapiDevice();
    if (vaapiDevice == nullptr) {
        return false;
    }
    const int prev = source->GetCurrentAudioTrack();
    if (trackIndex == prev) {
        return false; // a request that came back to it, or a duplicate
    }
    // A failed switch gives the menu the playing track back, unless a newer request took its place.
    const auto keepPrev = [this, trackIndex, prev]() noexcept -> void {
        int expected = trackIndex;
        (void)audioSwitch.menuIndex.compare_exchange_strong(expected, prev, std::memory_order_acq_rel);
    };
    // Before disturbing the clock.
    const int64_t currentMs = GetCurrentPositionMs();

    if (!source->SelectAudioTrack(trackIndex)) {
        esyslog("vaapivideo/mediaplayer: audio track %d out of range -- keeping the current one", trackIndex);
        keepPrev();
        return false;
    }
    if (!vaapiDevice->ReopenMediaplayerAudio(source->GetAudioInfo())) {
        esyslog("vaapivideo/mediaplayer: failed to reopen the audio -- back to track %d", prev);
        if (source->SelectAudioTrack(prev)) {
            (void)vaapiDevice->ReopenMediaplayerAudio(source->GetAudioInfo()); // best effort
        }
        keepPrev();
        return false;
    }
    (void)SeekToMs(currentMs);
    isyslog("vaapivideo/mediaplayer: selected audio track %d", trackIndex);
    return true;
}

auto cVaapiPlayer::PerformSubtitleSwitch(int trackIndex) -> void {
    const cMutexLock lock(&sourceMutex);
    if (!source) {
        return;
    }
    // The chooser calls SetSubtitleTrack() twice per pick (cycle and OK); a second open would drop the cues.
    const int prev = source->GetCurrentSubtitleTrack();
    if (trackIndex == prev) {
        return;
    }
    if (!source->SelectSubtitleTrack(trackIndex)) {
        esyslog("vaapivideo/mediaplayer: subtitle track %d out of range -- keeping the current one", trackIndex);
        subtitleSwitch.menuIndex.store(prev, std::memory_order_release); // the menu shows the track that stays
        return;
    }
    if (!subtitles) {
        return;
    }
    if (trackIndex >= 0) {
        const auto &tracks = source->GetSubtitleTracks();
        const auto &track = tracks.at(static_cast<size_t>(trackIndex));
        const AVCodecParameters *codecpar = track.codecpar; // the converter copies what it needs
        if (!subtitles->Open(codecpar)) {
            esyslog("vaapivideo/mediaplayer: failed to open the subtitle decoder -- subtitles off");
            (void)source->SelectSubtitleTrack(-1);
            subtitles->Close();
            subtitleSwitch.menuIndex.store(-1, std::memory_order_release); // so the user can retry another track
            (void)DeviceSetCurrentSubtitleTrack(ttNone);                   // or VDR's menu would show the track
            return;
        }
        isyslog("vaapivideo/mediaplayer: selected subtitle track %d", trackIndex);
    } else {
        subtitles->Close();
        isyslog("vaapivideo/mediaplayer: switched subtitles off");
    }
}

auto cVaapiPlayer::RegisterAudioTracks() -> void {
    // Through cPlayer's wrappers, which reach the attached device.
    if (!source) {
        return;
    }
    DeviceClrAvailableTracks(); // also resets currentAudioTrack to ttNone
    const auto &tracks = source->GetAudioTracks();
    const int count = static_cast<int>(std::min<size_t>(tracks.size(), MEDIAPLAYER_AUDIO_TRACK_CAPACITY));
    if (std::cmp_greater(tracks.size(), count)) {
        isyslog("vaapivideo/mediaplayer: %zu audio tracks -- only the first %d are selectable", tracks.size(), count);
    }
    for (int i = 0; i < count; ++i) {
        const auto &track = tracks.at(static_cast<size_t>(i));
        const std::string label = AudioTrackLabel(track);
        // Id = streamIndex + 1: unique, and nonzero as VDR requires of an available track.
        (void)DeviceSetAvailableTrack(ttAudio, i, static_cast<uint16_t>(track.streamIndex + 1), track.language.c_str(),
                                      label.c_str());
    }
    // Defensive: SelectBestAudioTrack() already picks among the listed tracks.
    int current = source->GetCurrentAudioTrack();
    if (current < 0 || current >= count) {
        current = count > 0 ? 0 : -1;
    }
    // Before DeviceSetCurrentAudioTrack(), so the SetAudioTrack() it calls is a no-op, not a re-anchor.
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
        const std::string label = SubtitleTrackLabel(track);
        // As for audio.
        (void)DeviceSetAvailableTrack(ttSubtitle, i, static_cast<uint16_t>(track.streamIndex + 1),
                                      track.language.c_str(), label.c_str());
    }
    subtitleSwitch.menuIndex.store(-1, std::memory_order_release);
    subtitleSwitch.trackCount.store(count, std::memory_order_release);
    // Explicitly, or VDR's preferred-language handling could preselect a track.
    (void)DeviceSetCurrentSubtitleTrack(ttNone);
}

// ============================================================================
// === CONTROL ===
// ============================================================================

cVaapiControl::cVaapiControl(const char *returnPluginArg, uint32_t sessionArg, cVaapiPlayer *playerArg)
    : cControl(playerArg), returnPlugin(returnPluginArg), session(sessionArg), player(playerArg) {
    barHideTimer.Set(0);
    barRefreshTimer.Set(0);

    // The playlist label; AnnounceEntry() follows with an audio file's tags.
    if (player) {
        announcedTitle = player->GetTitle();
        if (!announcedTitle.empty()) {
            cStatus::MsgReplaying(this, announcedTitle.c_str(), announcedTitle.c_str(), true);
        }
        const auto [entry, count] = player->GetPlaylistPosition();
        dsyslog("vaapivideo/mediaplayer: launched playback of '%s' -- session=%u entry=%zu/%zu",
                RedactUri(player->GetOriginUri()).c_str(), session, entry, count);
    }
}

namespace {
/// Log name of @p reason.
[[nodiscard]] auto EndName(uint32_t reason) noexcept -> const char * {
    static constexpr std::array<const char *, static_cast<size_t>(MediaplayerEnd::Failed) + 1> kNames{
        "none", "finished", "viewer", "command", "interrupted", "failed"};
    return reason < kNames.size() ? kNames.at(reason) : "unknown";
}
} // namespace

cVaapiControl::~cVaapiControl() noexcept {
    // The single save hook for every teardown (Stop, EOF, channel switch, shutdown, another playback). After an .m3u
    // the browser's cursor returns to the playlist, not into its entry's folder. When nothing played, position 0 would
    // drop the resume point.
    if (player && player->HasPlaybackStarted()) {
        SaveBookmark(player->BuildBookmark());
        SetLastPlayedUri(player->IsPlaylistOrigin() ? player->GetOriginUri() : player->GetCurrentEntryUri());
    }
    const MediaplayerServiceV1 ended = ReportEnd();
    {
        RemoteState &remote = Remote();
        const cMutexLock lock(&remote.mutex);
        RecordEndLocked(remote, ended);
    }
    isyslog("vaapivideo/mediaplayer: playback ended -- session=%u reason=%s position=%dms", session,
            EndName(ended.endReason), ended.endPositionMs);
    HideReplayBar();
    cStatus::MsgReplaying(this, nullptr, nullptr, false);
    // Before deleting the player, as cDvbPlayerControl::Stop().
    cControl::player = nullptr;
    player.reset();
}

// ============================================================================
// === REMOTE CONTROL SERVICE ===
// ============================================================================

[[nodiscard]] auto cVaapiControl::GetCommands() const -> uint32_t {
    uint32_t commands = CommandBit(MediaplayerCommand::Status) | CommandBit(MediaplayerCommand::Play) |
                        CommandBit(MediaplayerCommand::Stop);
    if (!player || player->IsFinished()) {
        return commands;
    }
    // As ProcessKey(): while an entry opens only stepping acts.
    commands |= CommandBit(MediaplayerCommand::Next) | CommandBit(MediaplayerCommand::Previous) |
                CommandBit(MediaplayerCommand::SelectEntry);
    if (!player->IsEntryOpen()) {
        return commands;
    }
    commands |= CommandBit(MediaplayerCommand::Pause) | CommandBit(MediaplayerCommand::Resume) |
                CommandBit(MediaplayerCommand::SelectSubtitle);
    if (player->GetAudioSelection().second > 0) {
        commands |= CommandBit(MediaplayerCommand::SelectAudio);
    }
    // A picture or a live stream (no length) cannot seek; trick play needs seeks and keyframes.
    const cVaapiPlayer::MediaKind kind = player->GetMediaKind();
    if (kind != cVaapiPlayer::MediaKind::Picture && player->HasDuration()) {
        commands |= CommandBit(MediaplayerCommand::SeekAbsolute) | CommandBit(MediaplayerCommand::SeekRelative);
        if (kind == cVaapiPlayer::MediaKind::Video) {
            commands |= CommandBit(MediaplayerCommand::FastForward) | CommandBit(MediaplayerCommand::FastRewind);
        }
    }
    return commands;
}

[[nodiscard]] auto cVaapiControl::HasEndedBehindMenu() -> bool {
    if (player && !player->IsFinished()) {
        return false;
    }
    // The first pass is ProcessKey()'s chance to end it and return to the caller; after that a menu has the keys, and a
    // return would replace it.
    if (!std::exchange(endSeen, true)) {
        return false;
    }
    ReportFailure();
    return true;
}

[[nodiscard]] auto cVaapiControl::ReportEnd() const -> MediaplayerServiceV1 {
    MediaplayerServiceV1 out;
    out.session = session;
    if (!player) {
        return out;
    }
    const MediaplayerFault fault = player->GetFault();
    out.allowedCommands = GetCommands();
    out.endPositionMs = player->GetEndPositionMs();
    // A Stop after the last picture does not make a film half watched.
    const bool wasStopped = end != MediaplayerEnd::None && !player->IsFinished();
    out.endReason = static_cast<uint32_t>(wasStopped ? end : player->GetEnd());
    out.entryError = static_cast<uint32_t>(fault.code);
    CopyServiceText(out.message, fault.text);
    CopyServiceText(out.source, RedactUri(player->GetOriginUri()));
    return out;
}

[[nodiscard]] auto cVaapiControl::ReportState() const -> MediaplayerServiceV1 {
    if (!player || player->IsFinished()) {
        return ReportEnd();
    }
    MediaplayerServiceV1 out;
    out.session = session;
    out.allowedCommands = GetCommands();
    const auto [number, count] = player->GetPlaylistPosition();
    out.entry = static_cast<uint32_t>(std::min<size_t>(number, std::numeric_limits<uint32_t>::max()));
    out.entryCount = static_cast<uint32_t>(std::min<size_t>(count, std::numeric_limits<uint32_t>::max()));
    const MediaplayerFault fault = player->GetFault();
    out.entryError = static_cast<uint32_t>(fault.code);
    CopyServiceText(out.message, fault.text);
    CopyServiceText(out.source, RedactUri(player->GetOriginUri()));
    CopyServiceText(out.title, player->GetTitle());
    CopyServiceText(out.entryUri, RedactUri(player->GetCurrentEntryUri()));
    if (!player->IsEntryOpen()) {
        out.state = static_cast<uint32_t>(MediaplayerState::Opening);
        return out;
    }
    bool play = true;
    bool forward = true;
    int speed = -1;
    (void)player->GetReplayMode(play, forward, speed);
    MediaplayerState state = play ? MediaplayerState::Playing : MediaplayerState::Paused;
    if (speed >= 0 && play) {
        state = forward ? MediaplayerState::FastForward : MediaplayerState::FastRewind;
    } else if (speed >= 0) {
        state = forward ? MediaplayerState::SlowForward : MediaplayerState::SlowRewind;
    }
    out.state = static_cast<uint32_t>(state);
    out.trickSpeed = speed;
    const auto [audioTrack, audioTracks] = player->GetAudioSelection();
    const auto [subtitleTrack, subtitleTracks] = player->GetSubtitleSelection();
    out.audioTrack = audioTrack;
    out.audioTrackCount = static_cast<uint32_t>(audioTracks);
    out.subtitleTrack = subtitleTrack;
    out.subtitleTrackCount = static_cast<uint32_t>(subtitleTracks);
    const cVaapiPlayer::EntryDetails details = player->GetEntryDetails();
    CopyServiceText(out.album, details.album);
    CopyServiceText(out.artist, details.artist);
    switch (player->GetMediaKind()) {
        case cVaapiPlayer::MediaKind::Video:
            out.kind = static_cast<uint32_t>(MediaplayerKind::Video);
            out.videoHeight = static_cast<uint32_t>(details.height);
            out.videoRateMilliHz = static_cast<uint32_t>(std::lround(details.fps * 1000.0));
            out.videoWidth = static_cast<uint32_t>(details.width);
            break;
        case cVaapiPlayer::MediaKind::Audio:
            out.kind = static_cast<uint32_t>(MediaplayerKind::Audio);
            break;
        case cVaapiPlayer::MediaKind::Picture:
            out.kind = static_cast<uint32_t>(MediaplayerKind::Picture);
            return out; // GetIndex() counts pictures, not milliseconds
    }
    int current = 0;
    int total = 0;
    if (player->GetIndex(current, total)) {
        out.positionMs = current;
        out.durationMs = std::max(total, 0);
    }
    return out;
}

[[nodiscard]] auto cVaapiControl::RunRemoteCommand(MediaplayerCommand command, int value) -> MediaplayerFault {
    if (!player || player->IsFinished()) {
        return {.code = MediaplayerError::NoPlayback, .text = "the playback has ended"};
    }
    const uint32_t commands = GetCommands();
    if ((commands & CommandBit(command)) == 0) {
        if (!player->IsEntryOpen()) {
            return {.code = MediaplayerError::Opening, .text = "the entry still opens"};
        }
        const char *reason = "a live stream has no known length to seek in";
        if (command == MediaplayerCommand::SelectAudio) {
            reason = "no audio track to select";
        } else if (player->GetMediaKind() == cVaapiPlayer::MediaKind::Picture) {
            reason = "a picture has no position to seek";
        } else if ((commands & CommandBit(MediaplayerCommand::SeekAbsolute)) != 0) {
            reason = "music has no trick play";
        }
        return {.code = MediaplayerError::NotPossible, .text = reason};
    }
    const auto outOfRange = [value](const char *what, int count) -> MediaplayerFault {
        return {.code = MediaplayerError::BadRequest, .text = std::format("no {} {} of {}", what, value, count)};
    };
    switch (command) {
        case MediaplayerCommand::Next:
        case MediaplayerCommand::Previous:
            player->RequestEntryStep(command == MediaplayerCommand::Next ? +1 : -1);
            break;
        case MediaplayerCommand::SelectEntry: {
            const auto count = static_cast<int>(player->GetPlaylistPosition().second);
            if (value < 1 || value > count) {
                return outOfRange("entry", count);
            }
            player->RequestEntry(static_cast<size_t>(value - 1));
            break;
        }
        case MediaplayerCommand::Pause:
            if (!player->IsPaused()) {
                player->Pause(); // Pause() toggles
            }
            break;
        case MediaplayerCommand::Resume:
            player->Play();
            break;
        case MediaplayerCommand::SeekAbsolute:
            if (value < 0) {
                return {.code = MediaplayerError::BadRequest, .text = "a negative position"};
            }
            player->ExitTrickInPlace(); // the seek re-anchors
            player->RequestJump(cVaapiPlayer::SeekOrigin::Start, value);
            break;
        case MediaplayerCommand::SeekRelative:
            if (value != 0) { // else no seek, so the trick mode stays
                player->ExitTrickInPlace();
                player->RequestSeek(value);
            }
            break;
        case MediaplayerCommand::FastForward:
            player->Forward();
            break;
        case MediaplayerCommand::FastRewind:
            player->Backward();
            break;
        // Through cDevice, as the Audio and Subtitles menus, so they show the pick.
        case MediaplayerCommand::SelectAudio: {
            const int count = player->GetAudioSelection().second;
            if (value < 0 || value >= count) {
                return outOfRange("audio track", count);
            }
            (void)cDevice::PrimaryDevice()->SetCurrentAudioTrack(
                static_cast<eTrackType>(static_cast<int>(ttAudioFirst) + value));
            break;
        }
        case MediaplayerCommand::SelectSubtitle: {
            const int count = player->GetSubtitleSelection().second;
            if (value < -1 || value >= count) {
                return outOfRange("subtitle track", count);
            }
            (void)cDevice::PrimaryDevice()->SetCurrentSubtitleTrack(
                value < 0 ? ttNone : static_cast<eTrackType>(static_cast<int>(ttSubtitleFirst) + value), true);
            break;
        }
        case MediaplayerCommand::Status:
        case MediaplayerCommand::Play:
        case MediaplayerCommand::Stop:
            break; // the service's own
    }
    return {};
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
    // Key bindings of video and audio (pictures: HandlePictureKey()):
    //   OK              toggle the replay bar
    //   Play / Up       normal play, from pause or a trick mode
    //   Pause / Down    toggle pause; a trick mode ends in pause
    //   FastFwd/FastRew video: fast from play, slow motion from pause; repeated presses step the speed
    //                   (Setup.MultiSpeedMode)
    //   Left  / Right   seek -/+ 10 s
    //   Green / Yellow  seek -/+ 60 s
    //   Blue            video: cycle the zoom
    //   Prev  / Next    see HandleJumpKey(); the play state stays, unlike in menu.c
    //   7     / 9       as Prev / Next, for remotes without them (menu.c: kMarkJumpBack/kMarkJumpForward)
    //   Back / Stop     leave
    if (!player) {
        return osEnd;
    }
    if (const int plain = Key & ~k_Repeat; plain == k7 || plain == k9) {
        Key = static_cast<eKeys>((plain == k7 ? kPrev : kNext) | (Key & k_Repeat));
    }
    if (player->IsFinished()) {
        ReportFailure();
        // To the caller or the browser, not to live TV.
        ReturnToCaller();
        return osEnd;
    }
    if (!player->IsEntryOpen()) {
        // A key now would act on the entry being closed or on one half set up. Leaving works, and Next/Prev cut a slow
        // open short.
        const auto plain = static_cast<eKeys>(Key & ~k_Repeat);
        if (plain == kBack || plain == kStop) {
            SetEnd(MediaplayerEnd::Viewer);
            ReturnToCaller();
            return osEnd;
        }
        if ((plain == kNext || plain == kPrev) && plain == Key) {
            player->RequestEntryStep(plain == kNext ? +1 : -1);
        }
        return osContinue;
    }
    AnnounceEntry();

    // Also called without a key, so it paces the bar.
    if (barVisible) {
        if (barHideTimer.TimedOut()) {
            HideReplayBar();
        } else if (barRefreshTimer.Elapsed() >= MEDIAPLAYER_OSD_REFRESH_MS) {
            RefreshReplayBar();
        }
    }

    if (Key == kPlayPause) {
        // Split as in cReplayControl::ProcessKey().
        bool play = false;
        bool forward = false;
        int speed = -1;
        (void)player->GetReplayMode(play, forward, speed);
        if (speed >= 0) {
            Key = play ? kPlay : kPause; // a trick mode: the matching half leaves it
        } else {
            Key = play ? kPause : kPlay; // toggle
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
            auto *vaapiDevice = FindPrimaryVaapiDevice();
            if (vaapiDevice == nullptr || !vaapiDevice->IsHardwareReady()) {
                Skins.QueueMessage(mtWarning, tr("VAAPI device not ready"));
            } else {
                const int stop = vaapiDevice->CycleZoom();
                dsyslog("vaapivideo/mediaplayer: key Blue -- zoom cycle to stop %d", stop);
                Skins.QueueMessage(mtInfo, cVaapiDevice::ZoomStatusLabel().c_str());
            }
            return osContinue;
        }

        case kBack:
        case kStop:
            dsyslog("vaapivideo/mediaplayer: key Back/Stop -- leave playback");
            SetEnd(MediaplayerEnd::Viewer);
            ReturnToCaller();
            return osEnd;

        default:
            return osContinue;
    }
}

// ============================================================================
// === EXIT ===
// ============================================================================

auto cVaapiControl::ReportFailure() const -> void {
    if (!player || player->GetEnd() != MediaplayerEnd::Failed) {
        return;
    }
    const char *what = player->HasPlaybackStarted() ? tr("Playback aborted") : tr("Cannot start playback");
    Skins.QueueMessage(mtError, cString::sprintf("%s: %s", what, player->GetFault().text.c_str()));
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
    // Listeners hear only a new title; the bar shows the new entry's position in any case.
    if (std::string title = player->GetTitle(); title != announcedTitle) {
        announcedTitle = std::move(title);
        // Off, then on: listeners track one replay per control.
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
        SetNeedsFastResponse(false);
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
        displayReplay->SetCurrent(cString::sprintf("%d", current));
        displayReplay->SetTotal(cString::sprintf("%d", total));
    } else {
        displayReplay->SetCurrent(FormatHms(current));
        displayReplay->SetTotal(FormatHms(total));
    }
    bool play = true;
    bool forward = true;
    int speed = -1;
    (void)player->GetReplayMode(play, forward, speed);
    displayReplay->SetMode(play, forward, speed);
    displayReplay->Flush();
    barRefreshTimer.Set();
}

auto cVaapiControl::ShowReplayBar() -> void {
    if (!barVisible) {
        displayReplay = Skins.Current()->DisplayReplay(false);
        barVisible = true;
        SetNeedsFastResponse(true); // without a key VDR calls ProcessKey() only once a second otherwise
    }
    barHideTimer.Set(MEDIAPLAYER_OSD_TIMEOUT_S * 1000);
    RefreshReplayBar();
}

// ============================================================================
// === KEY HANDLERS ===
// ============================================================================

[[nodiscard]] auto cVaapiControl::HandleJumpKey(eKeys key, bool toEnd) -> eOSState {
    // A held key would seek to the same spot again or run through a playlist.
    if ((key & k_Repeat) != 0) {
        return osContinue;
    }
    int current = 0;
    int total = 0;
    (void)player->GetIndex(current, total);
    if (toEnd && total <= 0) {
        dsyslog("vaapivideo/mediaplayer: key Next -- no known end, advance playlist");
        player->RequestEntryStep(+1);
    } else if (toEnd && player->GetMediaKind() == cVaapiPlayer::MediaKind::Audio && player->HasNextEntry()) {
        // Not played out from its last second, or held there while paused.
        dsyslog("vaapivideo/mediaplayer: key Next -- next track");
        player->RequestEntryStep(+1);
    } else if (!toEnd && current < MEDIAPLAYER_PREV_WINDOW_MS && player->HasPrevEntry()) {
        dsyslog("vaapivideo/mediaplayer: key Prev -- at the start, previous entry");
        player->RequestEntryStep(-1);
    } else {
        dsyslog("vaapivideo/mediaplayer: key %s -- jump to the %s", toEnd ? "Next" : "Prev", toEnd ? "end" : "start");
        // The jump re-anchors.
        player->ExitTrickInPlace();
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
            if (player->HasPrevEntry()) {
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
            SetEnd(MediaplayerEnd::Viewer);
            ReturnToCaller();
            return osEnd;
        default:
            return osContinue; // seek, trick and zoom keys mean nothing here
    }
}

[[nodiscard]] auto cVaapiControl::HandleSeekKey(const char *label, int deltaMs) -> eOSState {
    dsyslog("vaapivideo/mediaplayer: key %s -- seek %+dms", label, deltaMs);
    // As cDvbPlayer::SkipSeconds().
    player->ExitTrickInPlace();
    player->RequestSeek(deltaMs);
    ShowReplayBar();
    return osContinue;
}

[[nodiscard]] auto cVaapiControl::HandleTrickKey(eKeys key, bool forward) -> eOSState {
    // A held key must not step a notch per repeat; ProcessKey()'s switch masks k_Repeat.
    if ((key & k_Repeat) != 0) {
        return osContinue;
    }
    // As in menu.c: in single-speed mode the release ends the scan, as a second press in its direction resumes play.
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

cVaapiFileBrowser::cVaapiFileBrowser(std::string startFolder) : cOsdMenu("") {
    if (startFolder.empty()) {
        startFolder = "/";
    }
    // Browsing may leave the root, deleting must not. Canonical, as currentFolder; empty (unresolvable) allows no
    // delete.
    std::error_code rootEc;
    if (const auto root = std::filesystem::canonical(startFolder, rootEc); !rootEc) {
        mediaRoot = root.string();
    }
    // After a restart the latest bookmark; a URL or an offline file falls back to the start folder.
    DropMissingBookmarks();
    bookmarks = ReadBookmarks();
    std::string mark = ReadLastPlayedUri();
    if (mark.empty() && !bookmarks.empty()) {
        mark = bookmarks.front().uri;
    }
    if (!mark.empty() && ShowFile(mark)) {
        return;
    }
    LoadFolder(startFolder);
}

namespace {

// --- Folder listing ---

/// @p bytes as whole MiB, labeled "MB"; at least 1 for a non-empty file.
[[nodiscard]] auto FormatSize(std::uintmax_t bytes) -> cString {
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

/// @p path relative to @p root ("." for the root itself); nullopt outside it or without a root. By components, so
/// /srv/mediafoo is not inside /srv/media; normalized, as a path canonical() failed on may hold "..".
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
// By descriptor, as a path is resolved anew on every call: a component swapped for a symlink or covered by a mount
// after the listing would steer the delete out of the media root.

/// Deleter for DIR (closedir; also closes the descriptor).
struct CloseDir {
    auto operator()(DIR *dir) const noexcept -> void { (void)::closedir(dir); } ///< Only read: an error is harmless
};

/// A directory being emptied.
struct TreeLevel {
    std::vector<std::string> entries;      ///< Names still to remove
    int fd;                                ///< dirfd(stream)
    std::string name;                      ///< Name in parentFd, for the final rmdir
    int parentFd;                          ///< Borrowed: the previous level's fd, or the caller's
    std::unique_ptr<DIR, CloseDir> stream; ///< Owns fd
};

/// openat2(2) by number, as older glibc has no wrapper.
[[nodiscard]] auto OpenAt2(int dirFd, const char *path, unsigned flags, uint64_t resolve) noexcept -> int {
    const open_how how{.flags = flags, .mode = 0, .resolve = resolve};
    return static_cast<int>(::syscall(SYS_openat2, dirFd, path, &how, sizeof(how)));
}

/// Why folder @p name of @p parentFd must not be deleted; empty = it may. Opens as RemoveTreeAt() does, so a mount
/// point reports EBUSY before the prompt, and any doubt (no openat2) refuses.
[[nodiscard]] auto FindDeleteObstacle(int parentFd, const char *name) noexcept -> std::error_code {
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

/// Unlink @p name of @p dirFd, or push it onto @p levels if it is a directory. RESOLVE_NO_XDEV stops at a mount point
/// (bind mounts too), RESOLVE_NO_SYMLINKS at a link.
auto RemoveOrEnter(int dirFd, const char *name, std::vector<TreeLevel> &levels, std::uintmax_t &removed,
                   std::error_code &ec) -> void {
    // Linux answers EISDIR for a directory, so one call deletes or classifies.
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
        (void)::close(fd); // fdopendir() owns the descriptor only on success
        return;
    }
    // Read in full first: some network filesystems skip entries of a directory that shrinks under readdir().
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

/// Remove @p name of @p parentFd with everything below it; returns the entries removed (0: already gone). An error or
/// @p stopFlag (ECANCELED) leaves the rest. Iterative, so tree depth costs no stack.
[[nodiscard]] auto RemoveTreeAt(int parentFd, const char *name, const std::atomic<bool> &stopFlag, std::error_code &ec)
    -> std::uintmax_t {
    std::uintmax_t removed = 0;
    std::vector<TreeLevel> levels; // name down to the directory being emptied
    RemoveOrEnter(parentFd, name, levels, removed, ec);
    while (!ec && !levels.empty()) {
        if (stopFlag.load(std::memory_order_acquire)) [[unlikely]] {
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

/// Removes one folder tree off the main thread, as a big tree or a slow filesystem would stall VDR's main loop until
/// the watchdog fires. Low priority, as VDR's deleted-recording cleanup; outlives the browser.
class cTreeRemover final : public cThread {
  public:
    /// Takes over @p parentFd, the pinned directory of @p nameArg; @p fullPathArg only labels the log.
    cTreeRemover(int parentFd, std::string nameArg, std::string fullPathArg)
        : cThread("vaapivideo/folder delete", true), fullPath(std::move(fullPathArg)), name(std::move(nameArg)) {
        (void)parent.Open(parentFd);
    }
    ~cTreeRemover() noexcept override { Shutdown(); } ///< Stops the delete between entries and joins
    ///@{
    cTreeRemover(const cTreeRemover &) = delete; ///< A running thread: no copies, no moves
    cTreeRemover(cTreeRemover &&) = delete;
    auto operator=(const cTreeRemover &) -> cTreeRemover & = delete;
    auto operator=(cTreeRemover &&) -> cTreeRemover & = delete;
    ///@}

    /// Action() is done: deleting the object does not wait.
    [[nodiscard]] auto HasExited() const noexcept -> bool { return hasExited.load(std::memory_order_acquire); }

    /// Stop a running delete (the rest of the tree stays) and join. Idempotent.
    auto Shutdown() noexcept -> void {
        if (stopping.exchange(true, std::memory_order_acq_rel)) {
            return;
        }
        Cancel(SHUTDOWN_TIMEOUT_MS / 1000); // prompt, as RemoveTreeAt() polls `stopping` per entry
    }

  protected:
    /// Run the delete and log the outcome, an error also on the OSD.
    auto Action() -> void override {
        std::error_code ec;
        const std::uintmax_t removed = RemoveTreeAt(parent, name.c_str(), stopping, ec);
        if (!ec && removed == 0) {
            // Gone during the prompt: the same error as for a file.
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
            // Queued: this is not the main thread, and the browser may be closed by now.
            Skins.QueueMessage(mtError, cString::sprintf(tr("Delete failed: %s"), ec.message().c_str()));
        }
        hasExited.store(true, std::memory_order_release);
    }

  private:
    std::string fullPath;               ///< Log label only
    std::atomic<bool> hasExited{false}; ///< Set by the worker, read by the main thread
    std::string name;                   ///< Entry of `parent` to remove
    cFile parent;                       ///< Pinned directory holding `name`
    std::atomic<bool> stopping{false};  ///< Set by Shutdown(), polled by RemoveTreeAt()
};

/// The background folder delete, if any. Main thread only; the worker touches only its own members.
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

// ============================================================================
// === cOsdMenu OVERRIDES ===
// ============================================================================

[[nodiscard]] auto cVaapiFileBrowser::ProcessKey(eKeys Key) -> eOSState {
    // From any depth, the bookmark list included; kBack only steps back.
    if ((Key & ~k_Repeat) == kStop) {
        return osEnd;
    }

    // First: no browser key may act behind the list or repaint the buttons over it.
    if (HasSubMenu()) {
        return HandleBookmarkListKey(Key);
    }

    // NeedsFastResponse makes VDR call in every 10 ms, not every second, so the relist follows the delete at once.
    if (auto &job = FolderDeleteJob(); job && job->HasExited()) {
        job.reset();
        ReloadKeepingRow();
    }
    SetNeedsFastResponse(IsFolderDeleteRunning());

    // Before cOsdMenu::ProcessKey(), whose osBack would close the browser instead of going up a level.
    if ((Key & ~k_Repeat) == kBack) {
        if (currentFolder != "/" && !currentFolder.empty()) {
            LoadFolder(Dirname(currentFolder));
            return osContinue;
        }
        return osBack;
    }

    // Navigation belongs to the base menu; the switch below gets what it does not know.
    const eOSState state = cOsdMenu::ProcessKey(Key);
    if (state != osUnknown) {
        RefreshRowHints(); // the cursor may have moved
        return state;
    }

    switch (Key & ~k_Repeat) {
        case kGreen:
            return (Key & k_Repeat) == 0 && CanRewindSelected() ? PlaySelected(/*startPositionMs=*/-1) : osContinue;
        case kYellow:
            // One prompt per press, never a chain of deletes from a held key.
            if ((Key & k_Repeat) == 0) {
                DeleteSelected();
            }
            return osContinue;
        case kBlue:
            // Not during a folder delete: only the browser reaps it, never the list.
            if ((Key & k_Repeat) == 0 && !bookmarks.empty() && !IsFolderDeleteRunning()) {
                OpenBookmarkList();
            }
            return osContinue;
        case kOk: {
            const auto *entry = GetSelectedEntry();
            if (entry == nullptr) {
                return osContinue;
            }
            if (entry->kind == EntryKind::Parent || entry->kind == EntryKind::Folder) {
                LoadFolder(BuildFullPath(*entry));
                return osContinue;
            }
            return PlaySelected(/*startPositionMs=*/0);
        }
        default:
            return osContinue;
    }
}

// ============================================================================
// === BOOKMARK LIST ===
// ============================================================================

[[nodiscard]] auto cVaapiFileBrowser::HandleBookmarkListKey(eKeys Key) -> eOSState {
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
        // Offline media (DropMissingBookmarks() keeps it), or a file the browser hides.
        Display();
        Skins.Message(mtError, tr("File not found"));
    }
    return osContinue;
}

auto cVaapiFileBrowser::OpenBookmarkList() -> void {
    // Rows return osUser1 on kOk; row i + 1 is bookmarks[i]. Position first, at its pixel width (negative SetCols()),
    // so a long name cannot push it off screen.
    std::vector<std::array<std::string, 2>> rows{{tr("Position"), std::format("{} ({})", tr("File"), tr("Path"))}};
    for (const MediaBookmark &bookmark : bookmarks) {
        std::string label = Basename(bookmark.uri);
        const std::string folder = Dirname(bookmark.uri);
        const auto relative = RelativeToRoot(folder, mediaRoot);
        if (!relative || *relative != ".") { // nothing for the media root itself
            label += std::format(" ({})", relative ? relative->string() : folder);
        }
        rows.push_back({*FormatHms(bookmark.positionMs), PrintableName(std::move(label))});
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

// ============================================================================
// === FOLDER LISTING ===
// ============================================================================

[[nodiscard]] auto cVaapiFileBrowser::BuildFullPath(const BrowserEntry &entry) const -> std::string {
    if (entry.kind == EntryKind::Parent) {
        if (currentFolder == "/" || currentFolder.empty()) {
            return "/";
        }
        return Dirname(currentFolder);
    }
    return currentFolder + (currentFolder.back() == '/' ? "" : "/") + entry.name;
}

auto cVaapiFileBrowser::LoadFolder(const std::string &dir) -> void {
    (void)LoadFolderAt(dir, {}); // cannot fail without a focus
}

[[nodiscard]] auto cVaapiFileBrowser::LoadFolderAt(const std::string &dir, std::string_view focus) -> bool {
    // Order: [..] (except at "/"), folders, playlists, media files, each by name. An unreadable directory keeps [..],
    // as the way out. Built aside: a missing focus row must leave the shown listing intact.
    std::error_code ec;
    const auto canonical = std::filesystem::canonical(dir, ec);
    std::string listedFolder = ec ? dir : canonical.string();
    std::vector<BrowserEntry> listed;
    if (listedFolder != "/") {
        listed.push_back({.kind = EntryKind::Parent, .name = ".."});
    }

    DIR *stream = ::opendir(listedFolder.c_str());
    if (stream == nullptr) {
        esyslog("vaapivideo/mediaplayer: opendir('%s') failed: %s", listedFolder.c_str(), std::strerror(errno));
    } else {
        std::vector<BrowserEntry> folders;
        std::vector<BrowserEntry> files;
        std::vector<BrowserEntry> playlists;

        while (true) {
            errno = 0;
            dirent *child = ::readdir(stream);
            if (child == nullptr) {
                break;
            }
            std::string name = child->d_name;
            if (name.empty() || name.front() == '.') {
                continue;
            }
            std::string full = listedFolder;
            if (full.back() != '/') {
                full += '/';
            }
            full += name;
            std::error_code statEc;
            // Not `status`, which would shadow cOsdMenu::status.
            const auto fileStatus = std::filesystem::status(full, statEc);
            if (statEc) {
                continue;
            }
            if (fileStatus.type() == std::filesystem::file_type::directory) {
                folders.push_back({.kind = EntryKind::Folder, .name = std::move(name)});
            } else if (fileStatus.type() == std::filesystem::file_type::regular) {
                // file_size() can fail on its own (a race with a delete); the entry is still listed.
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
        // readdir() returns nullptr at the end and on error; only the error sets errno.
        if (errno != 0) {
            esyslog("vaapivideo/mediaplayer: readdir('%s') failed: %s", listedFolder.c_str(), std::strerror(errno));
        }
        if (::closedir(stream) != 0) {
            esyslog("vaapivideo/mediaplayer: closedir('%s') failed: %s", listedFolder.c_str(), std::strerror(errno));
        }

        std::ranges::sort(folders, {}, &BrowserEntry::name);
        std::ranges::sort(playlists, {}, &BrowserEntry::name);
        std::ranges::sort(files, {}, &BrowserEntry::name);

        for (auto &entry : folders) {
            listed.push_back(std::move(entry));
        }
        for (auto &entry : playlists) {
            listed.push_back(std::move(entry));
        }
        for (auto &entry : files) {
            listed.push_back(std::move(entry));
        }
    }

    // A dot file or an unknown extension has no row.
    const auto focusRow = std::ranges::find_if(listed, [focus](const BrowserEntry &entry) -> bool {
        return !focus.empty() && entry.kind != EntryKind::Parent && entry.kind != EntryKind::Folder &&
               entry.name == focus;
    });
    if (!focus.empty() && focusRow == listed.end()) {
        return false;
    }
    const int focusIndex = focusRow == listed.end() ? -1 : static_cast<int>(focusRow - listed.begin());

    Clear();
    currentFolder = std::move(listedFolder);
    entries = std::move(listed);
    SetTitle(cString::sprintf("%s: %s", tr("Mediaplayer"), currentFolder.c_str()));
    for (const auto &entry : entries) {
        const std::string name = PrintableName(entry.name);
        cString label;
        switch (entry.kind) {
            case EntryKind::Parent:
                label = cString::sprintf("[..]");
                break;
            case EntryKind::Folder:
                label = cString::sprintf("[%s]", name.c_str());
                break;
            case EntryKind::Playlist:
                label = cString::sprintf("# %s", name.c_str());
                break;
            case EntryKind::Video:
            case EntryKind::Audio:
            case EntryKind::Picture:
                // Inline: without SetCols() the skin draws only the first tab column.
                label = cString::sprintf("%s  (%s)", name.c_str(), *FormatSize(entry.size));
                break;
        }
        Add(new cOsdItem(label, osUnknown));
    }
    if (focusIndex >= 0) {
        SetCurrent(Get(focusIndex)); // before Display(), so it draws once
    }
    Display();
    RefreshRowHints(); // after Display(), which picks the first row when none is current
    return true;
}

auto cVaapiFileBrowser::ReloadKeepingRow() -> void {
    const int row = Current();
    LoadFolder(currentFolder);
    if (!entries.empty()) {
        SetCurrent(Get(std::min(row, static_cast<int>(entries.size()) - 1)));
        RefreshRowHints();
        Display();
    }
}

// ============================================================================
// === SELECTION ===
// ============================================================================

[[nodiscard]] auto cVaapiFileBrowser::CanRewindSelected() const -> bool {
    const auto *entry = GetSelectedEntry();
    return entry != nullptr &&
           (entry->kind == EntryKind::Playlist || entry->kind == EntryKind::Video || entry->kind == EntryKind::Audio);
}

[[nodiscard]] auto cVaapiFileBrowser::GetSelectedEntry() const -> const BrowserEntry * {
    const int index = Current();
    if (index < 0 || static_cast<size_t>(index) >= entries.size()) {
        return nullptr;
    }
    return &entries.at(static_cast<size_t>(index));
}

[[nodiscard]] auto cVaapiFileBrowser::GetSelectedResumeMs() const -> int {
    const auto *entry = GetSelectedEntry();
    if (entry == nullptr || (entry->kind != EntryKind::Video && entry->kind != EntryKind::Audio) || bookmarks.empty()) {
        return 0;
    }
    // Bookmarks carry the canonical path, so a symlinked file is found under its target.
    const auto it = std::ranges::find(bookmarks, NormalizeBookmarkUri(BuildFullPath(*entry)), &MediaBookmark::uri);
    return it != bookmarks.end() ? it->positionMs : 0;
}

[[nodiscard]] auto cVaapiFileBrowser::PlaySelected(int startPositionMs) -> eOSState {
    const auto *entry = GetSelectedEntry();
    if (entry == nullptr) {
        return osContinue;
    }
    const MediaplayerFault fault = StartPlayback(
        {.startPositionMs = startPositionMs, .title = entry->name, .uri = BuildFullPath(*entry), .withFolder = true});
    if (fault.code == MediaplayerError::None) {
        return osEnd;
    }
    Skins.Message(mtError, cString::sprintf("%s: %s", tr("Cannot start playback"), fault.text.c_str()));
    return osContinue;
}

auto cVaapiFileBrowser::RefreshRowHints() -> void {
    // SetHelp() and SetStatus() repaint, so only on a change.
    constexpr int kDeleteKey = 1;
    constexpr int kBookmarksKey = 2;
    constexpr int kRewindKey = 4;
    const int keys = (GetDeletableEntry() != nullptr ? kDeleteKey : 0) |
                     (!bookmarks.empty() && !IsFolderDeleteRunning() ? kBookmarksKey : 0) |
                     (CanRewindSelected() ? kRewindKey : 0);
    if (keys != helpKeys) {
        helpKeys = keys;
        SetHelp(nullptr, (keys & kRewindKey) != 0 ? trVDR("Button$Rewind") : nullptr,
                (keys & kDeleteKey) != 0 ? trVDR("Button$Delete") : nullptr,
                (keys & kBookmarksKey) != 0 ? tr("Bookmarks") : nullptr);
    }
    if (const int resumeMs = GetSelectedResumeMs(); resumeMs != statusResumeMs) {
        // Clear first: LCARS saves the area under a message and restores it on clear, so text over text would bring the
        // old one back.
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
    // The folder is resolved like currentFolder, the name is not: a symlinked file keeps its own row.
    std::error_code ec;
    return std::filesystem::is_regular_file(uri, ec) && !ec && LoadFolderAt(Dirname(uri), Basename(uri));
}

// ============================================================================
// === DELETE ===
// ============================================================================

auto cVaapiFileBrowser::DeleteSelected() -> void {
    const auto *entry = GetDeletableEntry();
    if (entry == nullptr) {
        return;
    }
    const bool isFolder = entry->kind == EntryKind::Folder;
    const std::string name = entry->name;
    const std::string fullPath = BuildFullPath(*entry);
    const cString prompt = cString::sprintf(tr("Delete %s?"), name.c_str());

    // Pinned before the prompt, and the delete uses this descriptor. currentFolder is canonical, so a symlink in it was
    // planted after the listing.
    cFile parent;
    if (!parent.Open(OpenAt2(AT_FDCWD, currentFolder.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC, RESOLVE_NO_SYMLINKS))) {
        ReportDeleteFailure(fullPath, {errno, std::generic_category()});
        return;
    }
    // Refused before the prompt: confirming would only lead to an error.
    if (isFolder) {
        if (const std::error_code obstacle = FindDeleteObstacle(parent, name.c_str()); obstacle) {
            ReportDeleteFailure(fullPath, obstacle);
            return;
        }
    }
    if (!Interface->Confirm(prompt)) {
        Display(); // the prompt drew over the status line
        return;
    }

    if (isFolder) {
        // ProcessKey() relists when it is done.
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
        DropBookmarksUnder(fullPath);
        bookmarks = ReadBookmarks();
        SetNeedsFastResponse(true);
        RefreshRowHints(); // no Delete button while it runs
        return;
    }

    // Not std::filesystem::remove(): it would delete an empty directory that took the name during the prompt, and
    // report a vanished file as success.
    if (::unlinkat(parent, name.c_str(), 0) != 0) {
        ReportDeleteFailure(fullPath, {errno, std::generic_category()});
        return;
    }
    isyslog("vaapivideo/mediaplayer: deleted '%s'", fullPath.c_str());
    DropBookmarksUnder(fullPath);
    bookmarks = ReadBookmarks();
    ReloadKeepingRow();
}

[[nodiscard]] auto cVaapiFileBrowser::GetDeletableEntry() const -> const BrowserEntry * {
    // One at a time: a second delete could reach into the tree being emptied.
    if (IsFolderDeleteRunning() || !RelativeToRoot(currentFolder, mediaRoot)) {
        return nullptr;
    }
    const auto *entry = GetSelectedEntry();
    if (entry == nullptr || entry->kind == EntryKind::Parent) {
        return nullptr;
    }
    // Recursive, so not with root "/" (no --media-dir): the whole system would be in reach.
    if (entry->kind == EntryKind::Folder && mediaRoot == "/") {
        return nullptr;
    }
    return entry;
}

auto cVaapiFileBrowser::ReportDeleteFailure(const std::string &fullPath, const std::error_code &ec) -> void {
    esyslog("vaapivideo/mediaplayer: failed to delete '%s': %s", fullPath.c_str(), ec.message().c_str());
    Skins.Message(mtError, cString::sprintf(tr("Delete failed: %s"), ec.message().c_str()));
    ReloadKeepingRow(); // the entry may be gone already
}
