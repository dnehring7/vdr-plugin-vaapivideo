// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file mediaplayer.h
 * @brief Integrated media player: libavformat demux + cVaapiDevice feed surface.
 *
 * Plays a local file, a URL (file, http(s), ftp via libavformat) or a local m3u(8) playlist whose rows
 * play as either: video, audio (with its cover art and tags on screen) and pictures (with a slideshow).
 * Reuses the VAAPI decoder, ALSA audio processor and DRM display; pictures and the now-playing screen are
 * still frames rendered in software (image.h). Demux runs on a private cThread; A/V sync follows the
 * audio-master clock, so pause and seek route through cDevice::Freeze() and cVaapiDevice::FlushForSeek().
 *
 * Entry points:
 *   - main menu     -> cVaapiQuickMenu -> cVaapiFileBrowser
 *   - quick action  -> MainMenuAction opens cVaapiFileBrowser directly (setup "Quick action" = mediaplayer)
 *   - replay stop   -> MainMenuAction reopens cVaapiFileBrowser (cursor on what was played last)
 *   - SVDRP PLAY    -> StartPlayback(...) launches cVaapiControl
 *
 * Resume: up to CONFIG_BOOKMARK_CAPACITY bookmarks (URI + position, newest first) persist in setup.conf. The
 * control teardown stages them, flushed inline on the main thread or by Housekeeping() after an SVDRP teardown.
 * A bookmark names the entry that was playing, so a folder or .m3u resumes in the right track; an entry left
 * (played through or skipped) drops its own, so an album usually takes one slot. No resume point (URLs,
 * pictures, the end reached, a lone song) drops the URI's old one; an entry that never opened keeps it.
 * Bookmarks key on the canonical path, shared by every spelling, while playback and the browser keep the user's
 * spelling, so a symlink keeps its folder and row. The browser cursor (what was played last) lives in memory
 * only, so it never takes a slot.
 *
 * Threading: the demux thread (cVaapiPlayer::Action) alone reads the source and submits packets. The
 * control runs on the VDR main thread and reaches the player only through atomics and its public
 * command methods; while an entry opens it passes only Back, Stop, Next and Prev (IsEntryOpen()).
 */

#ifndef VDR_VAAPIVIDEO_MEDIAPLAYER_H
#define VDR_VAAPIVIDEO_MEDIAPLAYER_H

#include "common.h"
#include "config.h"
#include "stream.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/osdbase.h>
#include <vdr/player.h>
#include <vdr/skins.h>
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

class cSubtitleConverter;
class cVaapiDevice;
struct StillImage;

// The MEDIAPLAYER_* constants live in mediaplayer.cpp, their only user; likewise
// DEVICE_MEDIAPLAYER_BACKPRESSURE_FRAMES (the pre-anchor video-depth gate) in device.cpp.

// ============================================================================
// === PLAYLIST HELPERS ===
// ============================================================================

/// One playlist row.
struct PlaylistEntry {
    std::string title; ///< Display label; defaults to the basename of @c uri
    std::string uri;   ///< Absolute path or URL to open
};

/// True for a file-browser media extension or a URL scheme (file, http(s), ftp); case-insensitive.
[[nodiscard]] auto IsMediaUri(std::string_view path) noexcept -> bool;

/// True for a local @c .m3u / @c .m3u8 path (case-insensitive); a URL goes to libavformat instead.
[[nodiscard]] auto IsPlaylistUri(std::string_view path) noexcept -> bool;

/// Parse a local m3u / m3u8 file. A `#EXTINF:duration,title` row titles the next URI (default: its
/// basename); other `#` and empty lines are skipped. Relative paths resolve against the playlist's
/// directory. Empty on a read error, an oversized file or a NUL byte.
[[nodiscard]] auto ParseM3u(std::string_view playlistPath) -> std::vector<PlaylistEntry>;

// ============================================================================
// === BOOKMARK PERSISTENCE ===
// ============================================================================

/// Write the staged bookmarks to setup.conf; no-op when nothing is pending. The plugin's Housekeeping()
/// calls it for bookmarks an SVDRP teardown staged off-thread. VDR main thread only.
auto FlushPendingBookmarkSave() -> void;

// ============================================================================
// === ENTRY POINTS ===
// ============================================================================

/// Outcome of StartPlayback(); lets callers surface a precise OSD / SVDRP error.
enum class StartPlaybackResult : uint8_t { Started, EmptyPlaylist, DeviceNotReady };

/// Open the file browser instead of live TV on VDR's next MainMenuAction(); the browser places its
/// cursor on the latest bookmark itself. Wraps cRemote::CallPlugin(). VDR main thread only.
auto RequestBrowserReopen() -> void;

/// Launch playback of @p origin, a media file, URL or .m3u playlist (expanded here so the origin URI
/// survives into the browser cursor), at its bookmarked position if it has one. @p folder, when given, holds
/// the browser folder's files of @p origin's kind (audio or pictures), played as a playlist from @p origin.
/// Refused without a ready vaapivideo primary device. Wraps cControl::Launch(); does not block.
[[nodiscard]] auto StartPlayback(PlaylistEntry origin, std::vector<PlaylistEntry> folder = {}) -> StartPlaybackResult;

/// Consume a pending RequestBrowserReopen(): true (and clear it) if one was set, else false.
[[nodiscard]] auto TakeBrowserReopen() noexcept -> bool;

// ============================================================================
// === MEDIA SOURCE ===
// ============================================================================

/// libavformat input for one playlist entry; a playlist advance constructs a new source. PTS values
/// come out rebased to a zero-based 90 kHz timeline (see ptsOrigin90k).
class cVaapiMediaSource final : public IMediaSource {
  public:
    /// @p stop and @p interrupt (optional, non-owning: &cVaapiPlayer::stopping, &cVaapiPlayer::ioInterrupt)
    /// are polled by libavformat's interrupt callback, so a blocking network open/read/seek bails promptly
    /// on shutdown or for a pending seek/next instead of waiting out the I/O timeout. ReadPacket() clears
    /// @p interrupt once an aborted read has consumed it.
    explicit cVaapiMediaSource(std::atomic<bool> *stop = nullptr, std::atomic<bool> *interrupt = nullptr) noexcept
        : interruptFlag(interrupt), stopFlag(stop) {}
    ~cVaapiMediaSource() noexcept override; ///< Calls Close().
    ///@{
    /// Owns the demuxer: no copies, no moves.
    cVaapiMediaSource(const cVaapiMediaSource &) = delete;
    cVaapiMediaSource(cVaapiMediaSource &&) noexcept = delete;
    auto operator=(const cVaapiMediaSource &) -> cVaapiMediaSource & = delete;
    auto operator=(cVaapiMediaSource &&) noexcept -> cVaapiMediaSource & = delete;
    ///@}

    // ========================================================================
    // === NESTED TYPES ===
    // ========================================================================
    /// One demuxed audio stream. @c info.extradata aliases @c extradataStorage, so the table is reserved
    /// once in PopulateStreamInfo() and never reallocates.
    struct AudioTrackDesc {
        int avStreamIndex{-1};                       ///< Index into formatCtx->streams
        std::vector<uint8_t> extradataStorage;       ///< Owns the extradata bytes for this track
        AudioStreamInfo info;                        ///< Decoder descriptor; .extradata aliases extradataStorage
        std::string language;                        ///< ISO-639 from the "language" metadata tag; "" if absent
        int srcChannels{0};                          ///< Container channel count for the labels; 0 = unknown
        AVRational timeBase{.num = 1, .den = 90000}; ///< Stream time base (drives Rebase90k)
    };

    /// Container (else audio stream) tags; empty strings when absent.
    struct MediaTags {
        std::string album;  ///< "album"
        std::string artist; ///< "artist", else "album_artist"
        std::string title;  ///< "title"
    };

    /// One supported subtitle stream (text or bitmap). @c codecpar borrows formatCtx's AVStream, so it
    /// is valid only while the source is open; the converter copies what it needs when opening its decoder.
    struct SubtitleTrackDesc {
        int avStreamIndex{-1};                       ///< Index into formatCtx->streams
        AVCodecID codecId{AV_CODEC_ID_NONE};         ///< Subtitle codec (text or bitmap)
        const AVCodecParameters *codecpar{nullptr};  ///< Borrowed; used to open the converter's decoder
        std::string language;                        ///< ISO-639 from the "language" metadata tag; "" if absent
        AVRational timeBase{.num = 1, .den = 90000}; ///< Stream time base (drives Rebase90k)
    };

    // ========================================================================
    // === OPEN AND CLOSE ===
    // ========================================================================
    auto Close() noexcept -> void;                         ///< Idempotent; releases AVFormatContext
    [[nodiscard]] auto Open(std::string_view uri) -> bool; ///< avformat_open_input + stream selection + extradata copy

    // ========================================================================
    // === IMediaSource OVERRIDES ===
    // ========================================================================
    [[nodiscard]] auto GetAudioInfo() const noexcept -> const AudioStreamInfo & override { return audioInfo; }
    [[nodiscard]] auto GetVideoInfo() const noexcept -> const VideoStreamInfo & override { return videoInfo; }
    [[nodiscard]] auto ReadPacket(AVPacket *out, MediaPacketStream &stream) -> int override;

    // ========================================================================
    // === DEMUX AND SEEK ===
    // ========================================================================
    /// Arm a one-shot preroll discard for video below @p before90k. AV_PKT_FLAG_DISCARD makes libavcodec
    /// decode those packets for the reference chain but drop the output, so a re-anchor's preroll neither
    /// burns the VPP chain nor replays in slow motion (trick pacing has no clock gate). Every SeekToMs()
    /// arms it; the first video packet at/after the target, the next Seek() or AV_NOPTS_VALUE (FF entry
    /// starts at the keyframe at/below the target) disarms it.
    auto DiscardVideoPrerollBefore(int64_t before90k) noexcept -> void { discardVideoBefore90k = before90k; }
    /// True when a blocking libavformat I/O should bail: shutdown (stopFlag) or a pending seek/next
    /// (interruptFlag). Polled by the interrupt callback.
    [[nodiscard]] auto IsIoInterrupted() const noexcept -> bool;
    [[nodiscard]] auto Seek(int64_t targetPts90k) -> bool; ///< av_seek_frame to nearest keyframe at/below target

    // ========================================================================
    // === STREAM INFO ===
    // ========================================================================
    /// Cover art detached from the source: the coded picture and its stream parameters.
    struct CoverArt {
        std::unique_ptr<AVCodecParameters, FreeAVCodecParameters> codecpar; ///< The picture stream's parameters
        std::unique_ptr<AVPacket, FreeAVPacket> packet;                     ///< The coded picture
    };
    /// A new reference to the attached picture ("Cover (front)" first) and a copy of its parameters, so it decodes
    /// without sourceMutex. Both null without one or on an allocation failure.
    [[nodiscard]] auto CopyCoverArt() const -> CoverArt;
    [[nodiscard]] auto GetDurationMs() const noexcept -> int; ///< Length from the timeline origin; 0 = unknown (live)
    [[nodiscard]] auto GetTags() const noexcept -> const MediaTags & { return tags; } ///< Title, artist, album
    /// Coded (width, height) of the video stream in px; {0, 0} before Open().
    [[nodiscard]] auto GetVideoCodedSize() const noexcept -> std::pair<int, int> {
        return {videoInfo.codedWidth, videoInfo.codedHeight};
    }
    /// Container frame rate (avg_frame_rate, else r_frame_rate); 0.0 if unknown.
    [[nodiscard]] auto GetVideoFps() const noexcept -> double { return videoFps; }
    /// True with a video stream to play; cover art (an attached picture) does not count.
    [[nodiscard]] auto HasVideo() const noexcept -> bool { return videoStreamIndex >= 0; }
    /// True when the demuxer is one for single pictures (JPEG, PNG, AVIF, ...): a picture whose name does not say so,
    /// such as a symlink's target or a URL without an extension.
    [[nodiscard]] auto IsPicture() const -> bool;
    /// Decode the picture of a source IsPicture() holds (LoadStillFromDemuxer()); nullptr on failure (logged).
    [[nodiscard]] auto LoadPicture(std::string_view uri) -> std::shared_ptr<const StillImage>;

    // ========================================================================
    // === AUDIO TRACKS ===
    // ========================================================================
    /// All audio streams found at Open(); the index doubles as the cDisplayTracks menu index.
    [[nodiscard]] auto GetAudioTracks() const noexcept -> const std::vector<AudioTrackDesc> & { return audioTracks; }
    /// Index into GetAudioTracks() of the stream being decoded; -1 before Open() or without audio.
    [[nodiscard]] auto GetCurrentAudioTrack() const noexcept -> int { return currentAudioTrack; }
    /// Repoint the active audio stream (demux state only, never the device, codec or seek). False on a
    /// bad index. The caller holds sourceMutex once the source is published.
    [[nodiscard]] auto SelectAudioTrack(int trackIdx) -> bool;

    // ========================================================================
    // === SUBTITLE TRACKS ===
    // ========================================================================
    /// Index into GetSubtitleTracks() of the routed stream; -1 = subtitles off (the default).
    [[nodiscard]] auto GetCurrentSubtitleTrack() const noexcept -> int { return currentSubtitleTrack; }
    /// Selectable subtitle streams (text + DVB/PGS/VobSub bitmap); the index doubles as the chooser menu index.
    [[nodiscard]] auto GetSubtitleTracks() const noexcept -> const std::vector<SubtitleTrackDesc> & {
        return subtitleTracks;
    }
    /// Repoint the routed subtitle stream, or disable it (@p trackIdx < 0); demux routing only, the
    /// converter owns decode and render. False on an out-of-range index. The caller holds sourceMutex.
    [[nodiscard]] auto SelectSubtitleTrack(int trackIdx) -> bool;

  private:
    // ========================================================================
    // === STREAM SETUP AND TIMELINE ===
    // ========================================================================
    /// Mirror audioTracks[currentAudioTrack] into audioStreamIndex / audioTimeBase / audioInfo.
    auto ApplyCurrentAudioTrack() -> void;
    /// Mirror subtitleTracks[currentSubtitleTrack] into subtitleStreamIndex / subtitleTimeBase, or clear
    /// them when subtitles are off.
    auto ApplyCurrentSubtitleTrack() -> void;
    /// Fill @p info (codec, rate, channels, layout, profile; extradata into @p storage) for one audio AVStream.
    static auto PopulateAudioInfo(const AVStream *stream, AudioStreamInfo &info, std::vector<uint8_t> &storage) -> void;
    /// Scan formatCtx->streams after Open(): fill the track tables, pick the initial streams and the
    /// timeline origin, snapshot what the cached getters serve.
    auto PopulateStreamInfo() -> void;
    /// Rescale @p ts from @p tb to 90 kHz and subtract the PTS origin. With @p seedOrigin, an unset
    /// @c ptsOrigin90k (no start_time advertised) is seeded from the first packet so the timeline stays
    /// zero-based. Subtitles pass false: they must never define the timeline, so before audio/video seeds
    /// it they rebase to NOPTS and drop.
    [[nodiscard]] auto Rebase90k(int64_t ts, AVRational tb, bool seedOrigin = true) noexcept -> int64_t;

    // ========================================================================
    // === INPUT ===
    // ========================================================================
    int coverStreamIndex{-1}; ///< formatCtx->streams index of the cover art (attached picture); -1 = none
    bool eofReached{false};   ///< Latched when av_read_frame() returns AVERROR_EOF; cleared by Seek()
    std::unique_ptr<AVFormatContext, FreeAVFormatContext> formatCtx; ///< Open input; null until Open() succeeds
    std::atomic<bool> *interruptFlag{nullptr}; ///< Non-owning; seek/next signal polled by the interrupt_callback.
    std::atomic<bool> *stopFlag{nullptr};      ///< Non-owning; shutdown signal polled by the interrupt_callback.
    MediaTags tags;                            ///< GetTags() value, set at Open()

    // ========================================================================
    // === TIMELINE ===
    // ========================================================================
    /// Post-seek audio discard bound (the seek target): earlier audio is dropped, so the master clock
    /// anchors at the requested position, not at the earlier keyframe libavformat lands on.
    int64_t discardAudioBefore90k{AV_NOPTS_VALUE};
    int64_t discardVideoBefore90k{AV_NOPTS_VALUE}; ///< Preroll discard bound; see DiscardVideoPrerollBefore()
    /// DTS the next packet of a raw video stream (no timestamps) gets, in videoTimeBase: decode order, by duration.
    int64_t nextRawVideoDts{0};
    /// Later start of video and the chosen audio in 90 kHz (else formatCtx->start_time, else the first
    /// packet's PTS); subtracted from every emitted PTS so the replay bar and Seek() share a zero-based timeline.
    int64_t ptsOrigin90k{AV_NOPTS_VALUE};

    // ========================================================================
    // === VIDEO STREAM ===
    // ========================================================================
    std::vector<uint8_t> videoExtradataStorage; ///< Owns the bytes videoInfo.extradata points at
    double videoFps{0.0};                       ///< GetVideoFps() value, set at Open(); 0.0 if not advertised
    VideoStreamInfo videoInfo;                  ///< Video decoder descriptor; .extradata aliases videoExtradataStorage
    int videoStreamIndex{-1};                   ///< formatCtx->streams index of the video stream; -1 = none
    AVRational videoTimeBase{.num = 1, .den = 90000}; ///< Video stream time base (drives Rebase90k)

    // ========================================================================
    // === AUDIO TRACKS ===
    // ========================================================================
    AudioStreamInfo audioInfo; ///< Mirror of audioTracks[currentAudioTrack].info (the decoding stream)
    int audioStreamIndex{-1};  ///< formatCtx->streams index of the decoding audio stream
    AVRational audioTimeBase{.num = 1, .den = 90000}; ///< Audio stream time base (drives Rebase90k)
    std::vector<AudioTrackDesc> audioTracks;          ///< All audio streams; index == cDisplayTracks menu index
    int currentAudioTrack{-1};                        ///< Index into audioTracks of the decoding stream (-1 = none)

    // ========================================================================
    // === SUBTITLE TRACKS ===
    // ========================================================================
    int currentSubtitleTrack{-1}; ///< Index into subtitleTracks of the routed stream (-1 = off)
    int subtitleStreamIndex{-1};  ///< Mirror of subtitleTracks[currentSubtitleTrack].avStreamIndex
    AVRational subtitleTimeBase{.num = 1, .den = 90000}; ///< Mirror of the routed subtitle stream's time base
    std::vector<SubtitleTrackDesc> subtitleTracks; ///< All selectable subtitle streams; index == chooser menu index
};

// ============================================================================
// === PLAYER ===
// ============================================================================

/// VDR cPlayer + private demux cThread. Owns the cVaapiMediaSource and walks the playlist. Action()
/// pumps one packet per iteration in demux order, throttled by IsMediaPlayerBackpressured() and the
/// audio lookahead.
// NOLINTNEXTLINE(misc-multiple-inheritance) -- standard VDR pattern; cf. cDvbPlayer in VDR core.
class cVaapiPlayer final : public cPlayer, public cThread {
  public:
    /// @p uri is what the user selected (media file, .m3u path or URL; @p isPlaylist for an .m3u, decided before a
    /// symlink was resolved); playback starts at entry @p startIndex, @p startMs into it (0 = its start).
    explicit cVaapiPlayer(std::string uri, std::vector<PlaylistEntry> entries, size_t startIndex, int startMs,
                          bool isPlaylist);
    /// Full teardown here: ~cPlayer's Detach() reaches only the empty base Activate(), never ours.
    ~cVaapiPlayer() noexcept override;
    ///@{
    /// Owns threads that point back at it: no copies, no moves.
    cVaapiPlayer(const cVaapiPlayer &) = delete;
    cVaapiPlayer(cVaapiPlayer &&) noexcept = delete;
    auto operator=(const cVaapiPlayer &) -> cVaapiPlayer & = delete;
    auto operator=(cVaapiPlayer &&) noexcept -> cVaapiPlayer & = delete;
    ///@}

    // ========================================================================
    // === NESTED TYPES ===
    // ========================================================================
    /// What the current entry is. Video plays through the decoder; audio shows a now-playing still (cover,
    /// tags); a picture is a still with nothing to demux, stepped by keys or the slideshow.
    enum class MediaKind : uint8_t { Video, Audio, Picture };

    /// Play phase, modeled on ePlayModes in vdr/dvbplayer.c. The VDR main thread (keys) writes
    /// it; the demux thread only on auto-exits (reverse reaching the start, EOF in a trick, a failed trick
    /// seek, a pause left behind by an entry change). Fast = keyframe stepping paced by the decoder's trick hold; Slow
    /// = full decode below real time. Direction is @c trickForward, the speed notch @c trickSpeedIdx.
    enum class PlayMode : uint8_t { Play, Pause, Slow, Fast };

    /// Base of a staged seek, as fseek()'s whence; relative seeks add on top of a staged jump.
    enum class SeekOrigin : uint8_t { Current, Start, End };

    /// Lifecycle only, as IsFinished() and Action()'s EOF checks observe it. The transient pause, seek
    /// and trick phases live in @c playMode and @c seekPending, so no variable gets a second writer.
    enum class State : uint8_t { Running, Eof, Stopped };

    // ========================================================================
    // === PLAYBACK COMMANDS (called from cVaapiControl on the VDR main thread) ===
    // ========================================================================
    /// Mirror of Forward() toward backward playback (cf. cDvbPlayer::Backward()).
    auto Backward() -> void;
    /// One notch toward faster-forward (as cDvbPlayer::Forward()): from play -> fast forward, deeper
    /// on repeat; from pause -> slow motion; winds an active backward mode down through normal.
    auto Forward() -> void;
    /// Leave an active trick mode into normal play WITHOUT the Exit re-anchor; no-op otherwise. For
    /// callers that reposition anyway (jump seek, playlist advance, audio-track switch): ExitTrick()'s
    /// staged seek would only double their flush.
    auto LeaveTrickWithoutReanchor() -> void;
    /// Toggle pause (as cDvbPlayer::Pause()): freezes from normal play (parks the demux thread and
    /// halts the audio master clock), exits a trick mode into pause, resumes when already paused. On a
    /// picture it stops the slideshow.
    auto Pause() -> void;
    /// Resume normal playback from pause or any trick mode (as cDvbPlayer::Play()); no-op while playing.
    /// On a picture it starts the slideshow.
    auto Play() -> void;
    /// Step @p step entries through the playlist (negative: back, stopping at the first); presses before the
    /// demux thread acts add up. Past the last entry playback ends.
    auto RequestEntryStep(int step) -> void;
    /// Jump to the start or end of the entry; drops earlier staged deltas, later ones count from the target.
    auto RequestJump(SeekOrigin origin) -> void;
    auto RequestSeek(int64_t deltaMs) -> void; ///< Relative seek; deltaMs may be negative

    // ========================================================================
    // === PLAYBACK STATUS ===
    // ========================================================================
    /// Snapshot the resume bookmark: the open entry's canonical path and position (0 for URLs, pictures, a lone
    /// song, an unknown length). No entry open: an empty URI, so the bookmarks stay. Lock-free, so the control dtor
    /// never blocks behind a stalled demux read.
    [[nodiscard]] auto BuildBookmark() const -> MediaBookmark;
    /// The entry playing now, or the one tried last, as the playlist spells it: the browser's cursor.
    [[nodiscard]] auto GetCurrentEntryUri() const -> std::string;
    /// Bumped by every entry opened; cVaapiControl re-announces the replay title on a change.
    [[nodiscard]] auto GetEntrySerial() const noexcept -> uint32_t {
        return entrySerial.load(std::memory_order_acquire);
    }
    /// Multi-line file metadata for cControl::GetInfo(): a copy of the demux thread's snapshot, so the Info key
    /// never waits behind a stalled network read.
    [[nodiscard]] auto GetInfoText() const -> std::string;
    /// Kind of the entry playing now; safe from any thread.
    [[nodiscard]] auto GetMediaKind() const noexcept -> MediaKind { return entryKind.load(std::memory_order_acquire); }
    /// The URI the user selected: a file, an .m3u path or a URL.
    [[nodiscard]] auto GetOriginUri() const noexcept -> const std::string & { return originUri; }
    /// 1-based number of the entry playing now and the playlist length.
    [[nodiscard]] auto GetPlaylistPosition() const noexcept -> std::pair<size_t, size_t> {
        return {currentIndex.load(std::memory_order_acquire) + 1, playlist.size()};
    }
    /// Display title of the entry playing now: "Artist - Title" from an audio file's tags, else the playlist
    /// label (the basename by default).
    [[nodiscard]] auto GetTitle() const -> std::string;
    /// True when an entry follows the one playing now.
    [[nodiscard]] auto HasNextEntry() const noexcept -> bool {
        return currentIndex.load(std::memory_order_acquire) + 1 < playlist.size();
    }
    /// True while an entry is open and takes commands; false while the first or the next one opens.
    [[nodiscard]] auto IsEntryOpen() const noexcept -> bool {
        return openEntryIndex.load(std::memory_order_acquire) != SIZE_MAX;
    }
    /// True once an entry has opened or a picture has been shown; a list that ends without one failed.
    [[nodiscard]] auto HasPlaybackStarted() const noexcept -> bool {
        return playbackStarted.load(std::memory_order_acquire);
    }
    /// True when an entry precedes the one playing now.
    [[nodiscard]] auto HasPreviousEntry() const noexcept -> bool {
        return currentIndex.load(std::memory_order_acquire) > 0;
    }
    /// True once playback cannot continue (natural EOF, failed open, shutdown); cVaapiControl then exits
    /// on its next ProcessKey().
    [[nodiscard]] auto IsFinished() const noexcept -> bool {
        const State current = state.load(std::memory_order_acquire);
        return current == State::Eof || current == State::Stopped;
    }
    /// True while a trick mode (fast or slow, either direction) is active; safe from any thread.
    [[nodiscard]] auto IsInTrickMode() const noexcept -> bool {
        const PlayMode mode = playMode.load(std::memory_order_acquire);
        return mode == PlayMode::Fast || mode == PlayMode::Slow;
    }
    /// True while frozen (not during trick modes); safe from any thread.
    [[nodiscard]] auto IsPaused() const noexcept -> bool {
        return playMode.load(std::memory_order_acquire) == PlayMode::Pause;
    }
    /// True when the user selected an .m3u playlist.
    [[nodiscard]] auto IsPlaylistOrigin() const noexcept -> bool { return originIsPlaylist; }
    /// True while the slideshow steps through the pictures; safe from any thread.
    [[nodiscard]] auto IsSlideshowRunning() const noexcept -> bool {
        return slideshowRunning.load(std::memory_order_acquire);
    }

    // ========================================================================
    // === cPlayer OVERRIDES (public) ===
    // ========================================================================
    /// Cached container fps, else cPlayer's default (25); skins divide by it for the frame counter.
    [[nodiscard]] auto FramesPerSecond() -> double override;
    /// Position and length in MILLISECONDS, not cPlayer's frames: cVaapiControl formats them directly,
    /// VDR's LCARS menu frame uses only their ratio. A picture reports its number and the playlist length.
    /// Served from cached atomics, so it never blocks behind the demux thread. @p SnapToIFrame is ignored.
    [[nodiscard]] auto GetIndex(int &Current, int &Total, bool SnapToIFrame = false) -> bool override;
    /// cPlayer hook for the replay bar (as cDvbPlayer::GetReplayMode()): Play/Forward/Speed from the trick
    /// state, for the skins' "1>>" / "<<1" / "1|>" style mode symbols.
    [[nodiscard]] auto GetReplayMode(bool &Play, bool &Forward, int &Speed) -> bool override;
    /// cPlayer hook for the Audio-button track menu (VDR main thread): maps @p Type to a descriptor index
    /// for the demux thread. @p TrackId is unused (the player owns the mapping).
    auto SetAudioTrack(eTrackType Type, const tTrackId *TrackId) -> void override;
    /// cPlayer hook for the Subtitles-button chooser (VDR main thread): maps @p Type to a subtitle
    /// descriptor index (ttNone = off) for the demux thread. @p TrackId is unused.
    auto SetSubtitleTrack(eTrackType Type, const tTrackId *TrackId) -> void override;

  protected:
    // ========================================================================
    // === cPlayer OVERRIDES (protected) ===
    // ========================================================================
    auto Activate(bool On) -> void override; ///< Protected, as in cPlayer.

    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    /// RunDemux(), then clears demuxRunning for StopDemux().
    auto Action() -> void override;

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// Per-track-type switch request: Set*Track() (VDR main thread) stages it, Action() services it before
    /// the pause branch so a frozen player still switches.
    struct TrackSwitchState {
        std::atomic<int> menuIndex{-1};   ///< Index last selected; lets Set*Track() no-op redundant re-selections.
        std::atomic<bool> pending{false}; ///< Set by Set*Track(); serviced (and cleared) in Action().
        std::atomic<int> targetIdx{-1};   ///< Descriptor index requested; -1 = none/off.
        std::atomic<int> trackCount{0};   ///< Registered track count; range check in Set*Track().
    };

    /// One-shot feed transition for the demux thread, staged by the state machine and consumed in
    /// Action() like seekPending. Enter* start a trick feed at the anchored position; Exit re-anchors
    /// normal play. Slow-forward has its own command instead of the consumer reading playMode: the
    /// command is staged BEFORE playMode is published, so the mode store may not have landed yet.
    enum class TrickCommand : uint8_t { None, EnterForward, EnterSlowForward, EnterReverse, Exit };

    // ========================================================================
    // === DEMUX LOOP ===
    // ========================================================================
    /// Open the first playable entry and resume it, then loop: service the staged commands, read one packet
    /// (PTS rebased) and submit it.
    auto RunDemux() -> void;

    // ========================================================================
    // === PLAYLIST ENTRIES ===
    // ========================================================================
    /// Move @p step entries through the playlist (backward stops at the first), skipping entries that cannot be
    /// opened; finish when the list is exhausted. The entry left gives up its bookmark.
    auto AdvancePlaylist(int step) -> void;
    /// Seek the just-opened first entry to the one-shot resume position before its first packet is read.
    /// Consumes startPositionMs (later entries start at 0); skipped for live sources and within 1 s of
    /// the end. Takes sourceMutex.
    auto ApplyStartPosition() -> void;
    /// Tear the current entry down and clear the cached metadata. Idempotent.
    auto CloseCurrentEntry() noexcept -> void;
    /// Block until the pipeline has shown the buffered tail, so a natural EOF does not cut playback
    /// short. Returns early on a user command (stop, pause, trick, seek, next, track switch), a stall or
    /// the timeout (MEDIAPLAYER_EOF_DRAIN_*). Demux thread only, before AdvancePlaylist() tears down.
    auto DrainTailAtEof() -> void;
    /// True for a song played alone (shorter than MEDIAPLAYER_AUDIO_RESUME_DURATION_MIN_MS): it starts over.
    [[nodiscard]] auto IsSingleSong(int durationMs) const noexcept -> bool;
    /// Open the source for playlist[currentIndex], request its display mode, register its tracks and
    /// cache the metadata; a picture only stages its still. False when the entry cannot be played.
    [[nodiscard]] auto OpenCurrentEntry() -> bool;
    /// Open entry @p index, else the next one that opens, in the direction of @p step (backward past the first
    /// entry turns forward). An open a key aborts is retried, or moved by the Next/Prev presses. False when none
    /// can be played or the player stops.
    [[nodiscard]] auto OpenPlayableEntry(size_t index, int step) -> bool;

    // ========================================================================
    // === ENTRY INFO ===
    // ========================================================================
    /// The file info of the entry playing now. Demux thread, which alone replaces the source.
    [[nodiscard]] auto FormatInfoText() const -> std::string;
    /// Store FormatInfoText() for GetInfoText(): on entry open, picture load and track switch.
    auto RefreshInfoText() -> void;

    // ========================================================================
    // === STILLS (pictures, now-playing screen) ===
    // ========================================================================
    /// Caption of the audio entry's now-playing screen: title, artist and album, the playlist position.
    /// sourceMutex held.
    [[nodiscard]] auto BuildNowPlayingCaption() const -> std::string;
    /// Demux thread: decode and present the entry's still, the picture or the cover with its caption. False when
    /// a picture cannot be shown.
    [[nodiscard]] auto ShowEntryStill() -> bool;

    // ========================================================================
    // === CLOCK AND SEEK ===
    // ========================================================================
    /// Playback position in ms from the device's audio-mastered STC. While the STC is unset after a
    /// flush, the last seek target (else 0); 0 without a vaapivideo device.
    [[nodiscard]] auto GetCurrentPositionMs() const noexcept -> int;
    /// How far the latest submitted audio PTS runs ahead of the audio master clock, in 90 kHz ticks.
    /// AV_NOPTS_VALUE outside normal play or while either side is unanchored (startup, post-seek, no
    /// device); callers then skip the comparison.
    [[nodiscard]] auto GetLookahead90k(const cVaapiDevice *vaapiDev) const noexcept -> int64_t;
    /// Demux-thread half of RequestSeek()/RequestJump(): origin + delta -> SeekToMs(). False when nothing moved.
    [[nodiscard]] auto PerformSeek(SeekOrigin origin, int64_t deltaMs) -> bool;
    /// Absolute seek + re-anchor; sourceMutex held. Shared by PerformSeek(), the audio-track switch (whose
    /// delta-0 re-anchor RequestSeek() would skip) and the trick transitions. False when nothing was
    /// flushed (no source or device, or the container seek failed and playback goes on at the old
    /// position). Fast and reverse trick entries fail closed on it; every other caller goes on unmoved, the
    /// right fallback.
    [[nodiscard]] auto SeekToMs(int64_t targetMs) -> bool;

    // ========================================================================
    // === TRICK PLAY (state machine on the VDR main thread; feed in Action) ===
    // ========================================================================
    /// Demux-thread fail-closed exit when a trick transition or step cannot proceed (its seek failed):
    /// trick mode would play the wrong timeline or retry forever. Returns to where the trick began
    /// (pause for slow, play for fast), without a re-anchor, since seeking is what failed.
    auto AbortTrick(const char *reason) -> void;
    /// cDvbPlayer's Forward()/Backward() transition graph, folded over the direction: one notch toward
    /// faster playback @p towardForward. An active opposite-direction mode winds down through normal
    /// play/pause (multi-speed) or restarts in the new direction (single-speed).
    auto CycleTrick(bool towardForward) -> void;
    /// Shared trick-exit core: publish @p nextMode with the trick state reset and end the device trick
    /// via DevicePlay() (trickSpeed=0 + decoder trick exit + unpause). Callers add any re-anchor:
    /// ExitTrick() stages Exit, reverse-at-start seeks to 0 inline; EOF and AbortTrick() need none.
    auto EndTrick(PlayMode nextMode) -> void;
    /// Shared trick entry: publish the trick state, apply the first speed notch, stage the feed
    /// transition, wake the demux thread. A no-op without an open entry, or backward on a source without
    /// a known duration (reverse needs seekable, bounded input).
    auto EnterTrick(PlayMode mode, bool forward, int firstStep) -> void;
    /// Main-thread trick exit: EndTrick(), re-freeze right after for exit-to-pause (the queues are empty
    /// during trick, so nothing plays out), then stage the Exit re-anchor for the demux thread.
    auto ExitTrick(bool toPause) -> void;
    /// One reverse trick step: container-seek just below the last shown keyframe, read that keyframe,
    /// submit it. Steps further back when a coarse seek lands on the same keyframe; resumes normal play
    /// at the file start. False when no progress was made (read failure, submit refused), so the caller
    /// sleeps. Takes sourceMutex.
    [[nodiscard]] auto PerformReverseStep(cVaapiDevice *vaapiDev, AVPacket *packet) -> bool;
    /// Demux-thread half of a staged trick transition: SeekToMs() re-anchor at the shown position,
    /// slow-motion preroll discard, and reverse-stepping init. Takes sourceMutex.
    auto PerformTrickTransition(TrickCommand cmd) -> void;
    /// cDvbPlayer::TrickSpeed(Increment) verbatim: walk trickSpeedIdx one notch, saturate silently on
    /// the table's 0 sentinels, resolve the '1' entry to Play()/Pause(), else map the table entry to the
    /// device frame-repeat count and call DeviceTrickSpeed().
    auto StepTrickSpeed(int increment) -> void;

    // ========================================================================
    // === TRACK SWITCHING ===
    // ========================================================================
    /// Demux-thread track switch: repoint the source, reopen the audio codec, re-anchor A/V. Reverts to
    /// the old track if the new codec fails. True when the stream changed (and the pipeline was flushed).
    [[nodiscard]] auto PerformAudioSwitch(int trackIdx) -> bool;
    /// Demux-thread subtitle switch: repoint the routing and (re)open or close the converter's decoder.
    /// @p trackIdx < 0 turns subtitles off. No A/V re-anchor (subtitles ride the same clock).
    auto PerformSubtitleSwitch(int trackIdx) -> void;
    /// Publish the source's audio streams to the device for cDisplayTracks and make the source's
    /// (language-preferred) current track VDR's current one. sourceMutex held (from OpenCurrentEntry).
    auto RegisterAudioTracks() -> void;
    /// Publish the source's supported subtitle streams to the device for the Subtitles-button chooser.
    /// Subtitles start off. sourceMutex held (from OpenCurrentEntry).
    auto RegisterSubtitleTracks() -> void;

    // ========================================================================
    // === DEMUX SIGNALING ===
    // ========================================================================
    /// Arm ioInterrupt BEFORE staging a demux command; the consuming branch clears it. Armed after, it
    /// can go stray: the demux may consume the command in between, and the unmatched interrupt aborts
    /// an innocent read (which also latches AVERROR_EXIT/EOF in the AVIOContext; see ReadPacket()).
    auto ArmDemuxInterrupt() noexcept -> void { ioInterrupt.store(true, std::memory_order_release); }
    /// Signal the demux thread to stop and wait until its loop has returned, however long a picture decode
    /// takes: the teardown that follows frees what the loop uses.
    auto StopDemux() -> void;
    /// Wake the demux thread out of its pause park; breaking a blocking read is ArmDemuxInterrupt()'s job.
    auto WakeDemux() -> void;

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    cCondVar pauseCondition;    ///< Wakes Action() out of pause loop
    mutable cMutex pauseMutex;  ///< Pairs with pauseCondition; never held across a demux read
    mutable cMutex sourceMutex; ///< Guards source-pointer swaps across Action() and command methods

    // ========================================================================
    // === PLAYLIST ENTRIES ===
    // ========================================================================
    std::atomic<size_t> currentIndex{0};  ///< Index into playlist of the entry playing now
    std::atomic<uint32_t> entrySerial{0}; ///< GetEntrySerial(); bumped by OpenCurrentEntry()
    std::atomic<int> entryStepDelta{0}; ///< Entries to step, summed by RequestEntryStep(); taken with entryStepPending
    std::atomic<bool> entryStepPending{false}; ///< Set by RequestEntryStep(), consumed by the demux loop
    int lastStepDirection{1}; ///< Demux thread: direction of the last advance (+1/-1), for skipping a failed picture
    /// Index of the entry taking commands (IsEntryOpen()); SIZE_MAX while one opens, its resume seek included.
    std::atomic<size_t> openEntryIndex{SIZE_MAX};
    const bool originIsPlaylist;         ///< IsPlaylistOrigin()
    const std::string originUri;         ///< What the user selected (file / .m3u path / URL)
    std::vector<PlaylistEntry> playlist; ///< One entry for a single file/URL; the rows of an .m3u or a folder
    std::unique_ptr<cVaapiMediaSource>
        source;             ///< Current entry's demuxer; swapped under sourceMutex; null for a picture
    int startPositionMs{0}; ///< First-entry resume position; consumed by ApplyStartPosition()
    std::unique_ptr<cSubtitleConverter> subtitles; ///< Subtitle decode + overlay; created lazily in OpenCurrentEntry

    // --- Entry description (main-thread readers; set by the demux thread) ---
    mutable cMutex entryInfoMutex; ///< Guards entryInfoText, entryTitle and pictureSource; never held across I/O
    std::string entryInfoText;     ///< GetInfoText() value of the entry playing now; empty while none is open
    std::atomic<MediaKind> entryKind{MediaKind::Video}; ///< Kind of the entry playing now
    std::string entryTitle;                             ///< GetTitle() value of the entry playing now
    std::string pictureSource;                          ///< A picture's codec and size as stored, for the file info

    // --- Stills ---
    std::shared_ptr<const StillImage> folderCover;    ///< Demux thread: the folder cover decoded last
    std::filesystem::file_time_type folderCoverMtime; ///< Demux thread: folderCover's file time
    std::string folderCoverPath;                      ///< Demux thread: folderCover's file
    /// Demux thread: the input that probed as a picture, kept so ShowEntryStill() fetches it only once.
    std::unique_ptr<cVaapiMediaSource> pictureInput;
    cTimeMs slideTimer;                        ///< Demux thread: when the slideshow shows the next picture
    std::atomic<bool> slideshowRunning{false}; ///< Slideshow running; Play()/Pause() on a picture switch it
    bool slideshowSeen{false};                 ///< Demux thread: slideshow state at the last check (arms slideTimer)
    std::atomic<bool> stillPending{false};     ///< The entry's still awaits ShowEntryStill() on the demux thread

    // --- Entry metadata snapshots ---
    // Entry-metadata snapshots (set on open, cleared on close). The main-thread queries GetIndex,
    // FramesPerSecond and BuildBookmark read these instead of taking sourceMutex, which the demux thread
    // holds across blocking network I/O (cDvbPlayer serves GetIndex from cached indexes likewise).
    std::atomic<int> cachedDurationMs{-1};   ///< Current entry's duration; -1 = no entry open, 0 = live/unknown
    std::atomic<double> cachedVideoFps{0.0}; ///< Current entry's container fps; 0.0 = unknown

    // ========================================================================
    // === PLAY STATE AND DEMUX SIGNALING ===
    // ========================================================================
    std::atomic<bool> demuxRunning{false}; ///< Set before Start(), cleared when Action() returns
    /// Breaks a blocking av_read_frame()/av_seek_frame() on a slow network URL, so a staged command runs
    /// promptly, not after the I/O timeout. INVARIANT: armed via ArmDemuxInterrupt() strictly BEFORE its
    /// command is staged. Polled via cVaapiMediaSource::IsIoInterrupted(); cleared by the consuming
    /// branches in Action() and by ReadPacket().
    std::atomic<bool> ioInterrupt{false};
    std::atomic<bool> playbackStarted{false};       ///< HasPlaybackStarted()
    std::atomic<PlayMode> playMode{PlayMode::Play}; ///< Play phase (see PlayMode); the demux loop parks while Pause
    std::atomic<State> state{State::Running};       ///< Lifecycle state; Eof/Stopped are what IsFinished() reports
    std::atomic<bool> stopping{false};              ///< Shutdown signal; also breaks blocking libavformat I/O

    // ========================================================================
    // === CLOCK AND SEEK ===
    // ========================================================================
    /// Max AUDIO PTS submitted (90 kHz), the reference of Action()'s lookahead throttle; NOPTS for
    /// video-only. Audio only: a max over both streams would carry a TS's video-leads-audio mux offset,
    /// inflate the lookahead and starve the audio queue.
    std::atomic<int64_t> latestAudioPts90k{AV_NOPTS_VALUE};
    /// Last seek or reverse-step target (ms), GetCurrentPositionMs()'s fallback while GetSTC() is NOPTS
    /// between a flush and the first frame at the new position; without it a rapid follow-up seek would
    /// count from 0. -1 = none.
    std::atomic<int> pendingSeekTargetMs{-1};
    std::atomic<int64_t> seekDeltaMs{0}; ///< Relative seek staged with seekPending (ms, may be negative)
    std::atomic<SeekOrigin> seekOrigin{SeekOrigin::Current}; ///< Base of seekDeltaMs; RequestJump() stages Start/End
    std::atomic<bool> seekPending{false}; ///< Set by RequestSeek()/RequestJump(), consumed by Action()

    // ========================================================================
    // === TRICK PLAY ===
    // ========================================================================
    int64_t reverseShownPts90k{-1};  ///< Demux-thread only: PTS of the last submitted reverse keyframe (progress guard)
    int64_t reverseTargetPts90k{-1}; ///< Demux-thread only: next reverse-step container seek target (90 kHz)
    /// Shown position (ms) captured on the MAIN thread at the trick keypress, BEFORE DeviceTrickSpeed() or
    /// DevicePlay() wipe the decoder's lastPts (a demux-side read races that flush and anchors at 0).
    /// PerformTrickTransition() re-anchors here; -1 = none.
    std::atomic<int> trickAnchorMs{-1};
    std::atomic<TrickCommand> trickCommand{TrickCommand::None}; ///< Staged feed transition; consumed in Action()
    std::atomic<bool> trickForward{true};             ///< Trick direction; meaningful while playMode is Slow/Fast
    std::atomic<int> trickSpeedIdx{VDR_NORMAL_SPEED}; ///< Speed notch: index into the trick-speed table

    // ========================================================================
    // === TRACK SWITCHING ===
    // ========================================================================
    TrackSwitchState audioSwitch;    ///< Audio-track switch request (menuIndex = last requested).
    TrackSwitchState subtitleSwitch; ///< Subtitle-track switch request (menuIndex = last requested, -1 = off).
};

// ============================================================================
// === CONTROL ===
// ============================================================================

/// Replay control: owns the player, draws the OSD replay bar, dispatches key events. cControl only
/// borrows the player pointer and never deletes it (cf. cControl::~cControl in vdr/player.c), so this
/// class owns and destroys the player, as cDvbPlayerControl::Stop() in vdr/dvbplayer.c does. Launched
/// via cControl::Launch(); VDR deletes it once ProcessKey() returns osEnd, or on cControl::Shutdown()
/// or the next Launch().
class cVaapiControl final : public cControl {
  public:
    /// Constructs the player it owns; playback starts at entry @p startIndex, @p startPositionMs into it (the
    /// one-shot resume offset). Hand the new control to cControl::Launch().
    cVaapiControl(std::string originUri, std::vector<PlaylistEntry> entries, size_t startIndex, int startPositionMs,
                  bool isPlaylist)
        : cVaapiControl(
              new cVaapiPlayer(std::move(originUri), std::move(entries), startIndex, startPositionMs, isPlaylist)) {}
    ~cVaapiControl() noexcept override; ///< Saves the bookmark(s) while the player lives, then deletes it.
    ///@{
    /// VDR holds the control by pointer: no copies, no moves.
    cVaapiControl(const cVaapiControl &) = delete;
    cVaapiControl(cVaapiControl &&) noexcept = delete;
    auto operator=(const cVaapiControl &) -> cVaapiControl & = delete;
    auto operator=(cVaapiControl &&) noexcept -> cVaapiControl & = delete;
    ///@}

    // ========================================================================
    // === cControl OVERRIDES ===
    // ========================================================================
    /// cControl hook: the title VDR shows while this control is active.
    [[nodiscard]] auto GetHeader() -> cString override;
    [[nodiscard]] auto GetInfo() -> cOsdObject * override; ///< File metadata dialog shown via kInfo.
    /// cControl hook: drop the replay bar so a menu can take the shared OSD plane.
    auto Hide() -> void override;
    /// cControl hook: play/pause, trick, seek, jump, zoom and stop keys; osEnd once playback is finished.
    [[nodiscard]] auto ProcessKey(eKeys Key) -> eOSState override;

  private:
    /// Delegating ctor: hands the one typed pointer to cControl (as cPlayer*) and to @c player, so no
    /// static_cast downcast of cControl::player is needed.
    explicit cVaapiControl(cVaapiPlayer *typedPlayer);

    // ========================================================================
    // === REPLAY BAR ===
    // ========================================================================
    auto HideReplayBar() -> void;    ///< Destroy the replay display; idempotent
    auto RefreshReplayBar() -> void; ///< Repaint position, duration and mode; ProcessKey() paces it
    auto ShowReplayBar() -> void;    ///< Create the skin replay display and arm its auto-hide timeout

    // ========================================================================
    // === KEY HANDLERS ===
    // ========================================================================
    /// Prev/Next: jump to the start/end; Next on a live stream (no known end) skips to the next entry, Prev
    /// in an entry's first seconds goes to the previous one.
    [[nodiscard]] auto HandleJumpKey(eKeys key, bool toEnd) -> eOSState;
    /// Keys on a picture: Left/Right and Prev/Next step, Play/Pause run the slideshow; seek, trick and zoom
    /// keys do nothing.
    [[nodiscard]] auto HandlePictureKey(eKeys key) -> eOSState;
    /// Seek key: leave trick mode, request the relative seek and show the replay bar as feedback.
    /// @p label names the key in the log.
    [[nodiscard]] auto HandleSeekKey(const char *label, int deltaMs) -> eOSState;
    /// Handle FastFwd/FastRew presses and releases: filter autorepeat, apply the single-speed
    /// hold-to-scan release, then cycle the trick state. Video only.
    [[nodiscard]] auto HandleTrickKey(eKeys key, bool forward) -> eOSState;

    // ========================================================================
    // === REPLAY ANNOUNCEMENT ===
    // ========================================================================
    /// Tell cStatus listeners (skins, LCD plugins) the title of a new entry; ProcessKey() polls it.
    auto AnnounceEntry() -> void;

    // ========================================================================
    // === STATE ===
    // ========================================================================
    std::string announcedTitle;                 ///< Title last sent with MsgReplaying()
    uint32_t announcedSerial{0};                ///< Player entry serial of announcedTitle
    cTimeMs barTimeout;                         ///< Auto-hide deadline for the replay bar
    bool barVisible{false};                     ///< Whether the replay bar is currently on screen
    cSkinDisplayReplay *displayReplay{nullptr}; ///< Skin replay display; owned while barVisible
    cTimeMs lastBarRefresh;                     ///< Rate limit for RefreshReplayBar()
    std::unique_ptr<cVaapiPlayer> player;       ///< Sole owner; cControl::player is VDR's borrowed alias
};

// ============================================================================
// === FILE BROWSER ===
// ============================================================================

/// Directory browser listing subdirectories, then playlists, then media files (video, audio, pictures).
class cVaapiFileBrowser final : public cOsdMenu {
  public:
    /// @p startDir is the root and fallback (--media-dir). Drops the bookmarks of deleted files, then opens
    /// on the latest bookmark if it is a reachable local file (its folder, cursor on it), else on @p startDir.
    explicit cVaapiFileBrowser(std::string startDir);
    ~cVaapiFileBrowser() noexcept override = default; ///< cOsdMenu frees the items.
    ///@{
    /// VDR holds the menu by pointer: no copies, no moves.
    cVaapiFileBrowser(const cVaapiFileBrowser &) = delete;
    cVaapiFileBrowser(cVaapiFileBrowser &&) noexcept = delete;
    auto operator=(const cVaapiFileBrowser &) -> cVaapiFileBrowser & = delete;
    auto operator=(cVaapiFileBrowser &&) noexcept -> cVaapiFileBrowser & = delete;
    ///@}

    // ========================================================================
    // === cOsdMenu OVERRIDES ===
    // ========================================================================
    /// cOsdMenu hook: kOk enters a directory or starts playback (an audio file or picture with the folder's
    /// others of its kind), kYellow deletes the file, playlist or folder under the cursor, kBlue lists the
    /// bookmarks, kBack goes up one level, kStop leaves the browser.
    [[nodiscard]] auto ProcessKey(eKeys Key) -> eOSState override;

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// What a row stands for.
    enum class EntryKind : uint8_t { Parent, Directory, Playlist, Video, Audio, Picture };

    /// One row of the listing.
    struct BrowserEntry {
        EntryKind kind;         ///< Row type; decides the icon prefix and what kOk does
        std::string name;       ///< Display name (basename only)
        std::uintmax_t size{0}; ///< File size in bytes; 0 / unused for Parent and Directory
    };

    // ========================================================================
    // === BOOKMARK LIST ===
    // ========================================================================
    /// Open the bookmarks (position, file, folder relative to mediaRoot; newest first) as a submenu.
    auto OpenBookmarkList() -> void;
    /// Keys while the bookmark list is open (kStop is handled before): kOk shows the file in the browser,
    /// kBack closes the list.
    [[nodiscard]] auto ProcessBookmarkListKey(eKeys Key) -> eOSState;

    // ========================================================================
    // === DIRECTORY LISTING ===
    // ========================================================================
    /// Absolute path of @p entry: currentDir joined with its name, or the parent directory for "..".
    [[nodiscard]] auto BuildFullPath(const BrowserEntry &entry) const -> std::string;
    /// Read @p dir, rebuild @c entries and repaint once, the cursor on the file @p focus if given. False when
    /// @p focus has no row; the shown listing then stays.
    [[nodiscard]] auto ListDirectory(const std::string &dir, std::string_view focus) -> bool;
    /// ListDirectory() without a focus.
    auto LoadDirectory(const std::string &dir) -> void;
    /// Relist currentDir, cursor kept on its row: after a delete the next entry, as in VDR's recordings menu.
    auto ReloadKeepingRow() -> void;

    // ========================================================================
    // === SELECTION ===
    // ========================================================================
    /// Entry under the cursor, or nullptr for an empty listing.
    [[nodiscard]] auto GetSelectedEntry() const -> const BrowserEntry *;
    /// Saved position of the video or audio file under the cursor in ms; 0 when it has none.
    [[nodiscard]] auto GetSelectedResumeMs() const -> int;
    /// Show the Yellow "Delete" button only on a deletable row, and the saved position of the file under
    /// the cursor in the status line.
    auto RefreshRowHints() -> void;
    /// List the folder of the local file @p uri, cursor on it. False, listing unchanged, when the file is
    /// unreachable or the browser does not list it.
    [[nodiscard]] auto ShowFile(const std::string &uri) -> bool;

    // ========================================================================
    // === DELETE ===
    // ========================================================================
    /// Confirm, then unlink the entry under the cursor, or hand a folder to a background thread. Works on
    /// currentDir pinned before the prompt; never crosses a mount, never follows a link.
    auto DeleteSelected() -> void;
    /// Entry under the cursor if it may be deleted, else nullptr: inside mediaRoot, never "..", no folder while
    /// mediaRoot is "/", nothing while a folder delete runs.
    [[nodiscard]] auto GetSelectedDeletableEntry() const -> const BrowserEntry *;
    /// Log and show why deleting @p fullPath failed, then relist.
    auto ReportDeleteFailure(const std::string &fullPath, const std::error_code &ec) -> void;

    // ========================================================================
    // === STATE ===
    // ========================================================================
    std::vector<MediaBookmark> bookmarks; ///< Snapshot taken at open and after each delete; status line + list
    std::string currentDir;               ///< Directory being listed; the base for BuildFullPath()
    std::vector<BrowserEntry> entries;    ///< Rows in display order; index matches the cOsdMenu item index
    int helpKeys{-1};                     ///< Buttons on screen: bit 0 Delete, bit 1 Bookmarks (-1 = none yet)
    std::string mediaRoot;                ///< Canonical --media-dir (empty if unresolvable); Delete stays inside it
    int statusResumeMs{0};                ///< Position in the status line (0 = none); SetStatus() repaints
};

/// Stop a running background folder delete and join it; the rest of its tree stays. Plugin Stop(), main thread.
auto ShutdownFolderDelete() -> void;

#endif // VDR_VAAPIVIDEO_MEDIAPLAYER_H
