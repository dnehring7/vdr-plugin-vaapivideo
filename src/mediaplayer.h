// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file mediaplayer.h
 * @brief Integrated mediaplayer: libavformat demux feeding cVaapiDevice, replay control and file browser.
 *
 * Plays local files, URLs and m3u playlists of both: video, audio (cover art and tags on screen) and pictures
 * (slideshow). A/V sync follows the audio master clock, so pause and seek go through cDevice::Freeze() and
 * cVaapiDevice::FlushForSeek().
 *
 * The file browser (from the main menu, the quick action, or reopened when playback stops), SVDRP PLAY and the service
 * Mediaplayer-Control-v1.0 stage a start; PollMediaplayer() launches the cVaapiControl.
 *
 * Resume: up to CONFIG_BOOKMARK_CAPACITY bookmarks (URI and position, newest first) persist in setup.conf. A bookmark
 * names the entry that was playing, so a folder or playlist resumes in the right track; an entry left (played through
 * or skipped) drops its own, so an album usually takes one slot. A stop without a resume point (URLs, pictures, the end
 * reached, a lone song) drops the URI's old one. Bookmarks key on the canonical path, while playback and the browser
 * keep the user's spelling, so a symlink keeps its folder and row. The browser cursor (what was played last) lives in
 * memory only and takes no slot.
 *
 * Threading: the demux thread (cVaapiPlayer::Action()) alone reads the source and submits packets. The control runs on
 * the VDR main thread and never waits for demux I/O; while an entry opens it passes only Back, Stop, Next and Prev
 * (IsEntryOpen()).
 */

#ifndef VDR_VAAPIVIDEO_MEDIAPLAYER_H
#define VDR_VAAPIVIDEO_MEDIAPLAYER_H

#include "common.h"
#include "config.h"
#include "stream.h"

// C++ Standard Library
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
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

// ============================================================================
// === PLAYLISTS ===
// ============================================================================

/// One playlist row.
struct PlaylistEntry {
    std::string title; ///< Display label; defaults to the basename of @c uri
    std::string uri;   ///< Absolute path or URL to open
};

// ============================================================================
// === BOOKMARKS ===
// ============================================================================

/// Write the staged bookmarks to setup.conf, if any. Housekeeping() calls it for those staged off the main thread. VDR
/// main thread only.
auto FlushBookmarks() -> void;

// ============================================================================
// === ENTRY POINTS ===
// ============================================================================

/// Why a start, a command or an entry failed; the numbers are the service ABI (MediaplayerServiceV1::result,
/// entryError).
enum class MediaplayerError : uint8_t {
    None = 0,         ///< No error
    BadRequest = 1,   ///< The call itself: unknown command, no source, unknown plugin, value out of range
    NotPossible = 2,  ///< Not with this medium: a seek on a live stream, trick play on music
    NoPlayback = 3,   ///< Nothing plays
    Opening = 4,      ///< An entry still opens; try again once it plays
    OtherSession = 5, ///< Another playback runs than the one the command names
    WrongThread = 6,  ///< Not called on the VDR main thread
    NoDevice = 7,     ///< No ready vaapivideo primary device
    NotFound = 8,     ///< No such file or folder; HTTP 404
    NoAccess = 9,     ///< Not permitted; HTTP 401 or 403
    ReadFailed = 10,  ///< Network, server or disk error, timeout
    Unplayable = 11,  ///< No protocol, format or codec for it, or a playlist or folder without entries
};

/// An error and its cause in words, for the log, the screen and the service.
struct MediaplayerFault {
    MediaplayerError code{MediaplayerError::None}; ///< None: no error, @c text is empty
    std::string text;                              ///< The cause, without the URI
};

/// What to play, as the browser, SVDRP PLAY and the service ask for it.
struct PlaybackRequest {
    const char *returnPlugin{nullptr}; ///< Loaded plugin's Name() whose main menu opens at the end; nullptr = browser
    /// Entry (1-based) of a local playlist or folder, also of the folder a song or picture brings. 0 = the song or
    /// picture itself; of a list the one bookmarked last (with @c startPositionMs 0), else the first.
    size_t startEntry{0};
    int startPositionMs{0}; ///< Position in the entry; 0 = its bookmark, negative = its beginning
    std::string title;      ///< Title to show; empty = the file name
    std::string uri;        ///< File, folder, URL or .m3u playlist
    bool withFolder{false}; ///< A local song or picture brings its folder's files of that kind, to step through
};

/// A start StartPlayback() has resolved, for PollMediaplayer() to launch.
struct StagedPlayback {
    std::vector<PlaylistEntry> entries; ///< What plays: one entry, or the rows of a playlist or folder
    bool isPlaylist{false};             ///< An .m3u, told before a symlink was resolved
    std::string originUri;              ///< What the user selected
    const char *returnPlugin{nullptr};  ///< PlaybackRequest::returnPlugin
    uint32_t session{0};                ///< MediaplayerServiceV1::session, given with the start
    bool startAtBookmark{false};        ///< @c startPositionMs is a bookmark's, which a song ignores
    size_t startIndex{0};               ///< Index into @c entries
    int startPositionMs{0};             ///< Position in that entry; 0 = its beginning
};

/// Check and stage @p request, replacing a start staged before; the hook that launches it ends what plays now. A fault
/// (logged) changes nothing. Checks only what a local path answers at once: the rest shows when the demux thread opens
/// the entry. Any thread.
[[nodiscard]] auto StartPlayback(const PlaybackRequest &request) -> MediaplayerFault;

/// True once after a playback asked VDR for the file browser instead of live TV.
[[nodiscard]] auto TakeBrowserReopen() noexcept -> bool;

// ============================================================================
// === REMOTE CONTROL SERVICE ===
// ============================================================================

/// MediaplayerServiceV1::command; the numbers are the service ABI.
enum class MediaplayerCommand : uint8_t {
    Status = 0, ///< Only fill in the state
    Play = 1,   ///< Start source (a local song or picture with its folder's files of that kind), replacing playback
    Stop = 2,   ///< End playback for live TV, saving the bookmark as the Stop key, without the return
    Pause = 3,  ///< Pause; a picture stops its slideshow
    Resume = 4, ///< Normal play from pause or a trick mode; a picture starts its slideshow
    SeekAbsolute = 5,    ///< Go to value ms into the entry
    SeekRelative = 6,    ///< Move value ms (negative: back)
    Next = 7,            ///< Next entry; past the last one playback ends
    Previous = 8,        ///< Previous entry; the first one starts over
    FastForward = 9,     ///< One trick notch forward, as the FastFwd key (a video of known length)
    FastRewind = 10,     ///< One trick notch backward, as the FastRew key (a video of known length)
    SelectAudio = 11,    ///< Audio track value (0-based), as the Audio key's menu
    SelectSubtitle = 12, ///< Subtitle track value (0-based; -1 = off), as the Subtitles key's menu
    SelectEntry = 13,    ///< Go to entry value (1-based)
};

/// MediaplayerServiceV1::endReason; the numbers are the service ABI.
enum class MediaplayerEnd : uint8_t {
    None = 0,        ///< Nothing played yet, or a playback runs
    Finished = 1,    ///< Played to its end
    Viewer = 2,      ///< The viewer's Stop or Back key
    Command = 3,     ///< The Stop command
    Interrupted = 4, ///< Something else took over: another playback, a channel switch, a detach
    Failed = 5,      ///< Nothing could be played, or the last entry broke off; see entryError
};

/// MediaplayerServiceV1::kind; the numbers are the service ABI.
enum class MediaplayerKind : uint8_t {
    None = 0,   ///< No entry is open
    Video = 1,  ///< A video, with or without sound
    Audio = 2,  ///< Sound only, with a now-playing screen
    Picture = 3 ///< A still picture
};

/// MediaplayerServiceV1::state; the numbers are the service ABI.
enum class MediaplayerState : uint8_t {
    Idle = 0,        ///< No playback, or it has ended
    Opening = 1,     ///< An entry opens (the first one, or the next one)
    Playing = 2,     ///< Normal play; a picture with a running slideshow
    Paused = 3,      ///< Paused; a picture held
    FastForward = 4, ///< Fast forward trick mode
    FastRewind = 5,  ///< Fast rewind trick mode
    SlowForward = 6, ///< Slow motion forward
    SlowRewind = 7,  ///< Slow motion backward
};

/// Data of "Mediaplayer-Control-v1.0" (a command in, the state out) and of the broadcast "Mediaplayer-Event-v1.0" (the
/// state). Callers declare this C layout themselves (README.md), so the field order and sizes are the ABI.
struct MediaplayerServiceV1 {
    /// In and out: size of the caller's struct in bytes; first, so Service() can refuse another layout before copying.
    uint32_t size{sizeof(MediaplayerServiceV1)};

    // --- In: every command ---
    uint32_t command{0};     ///< A MediaplayerCommand
    uint32_t onlySession{0}; ///< All but Play: refuse unless this session runs; 0 = any
    int32_t value{0};        ///< Seek target or delta in ms, the track or entry to select

    // --- In: Play ---
    std::array<char, 256> label{};       ///< Title to show for a single file or URL; "" = the file name
    std::array<char, 64> returnPlugin{}; ///< Plugin whose menu the viewer goes back to; "" = the file browser
    uint32_t singleFile{0};              ///< 1 = a local song or picture without its folder
    std::array<char, 4096> source{};     ///< File, folder, URL or playlist to start; out: RedactUri() of it
    uint32_t startEntry{0};              ///< PlaybackRequest::startEntry
    int32_t startPositionMs{0};          ///< PlaybackRequest::startPositionMs

    // --- Out: errors ---
    uint32_t entryError{0};          ///< A MediaplayerError: why the entry that failed last did; 0 = none did
    std::array<char, 256> message{}; ///< Cause of result, else of entryError, in words
    uint32_t result{0};              ///< A MediaplayerError: why this command was refused; 0 = accepted

    // --- Out: playback ---
    // Idle keeps what the last one left in session, source, the errors and the end.
    uint32_t allowedCommands{0}; ///< Bit n set = command n would be accepted now
    int32_t endPositionMs{0};    ///< Where it stopped in its last entry; 0 = that one played through
    uint32_t endReason{0};       ///< A MediaplayerEnd
    uint32_t session{0};         ///< Playback number, new with every Play
    uint32_t state{0};           ///< A MediaplayerState
    int32_t trickSpeed{-1};      ///< Trick notch, 0 without VDR's multi-speed mode; -1 = no trick mode

    // --- Out: the entry playing ---
    std::array<char, 128> album{};     ///< Album tag of a song
    std::array<char, 128> artist{};    ///< Artist tag of a song
    int32_t durationMs{0};             ///< Length; 0 when unknown (live stream, picture)
    uint32_t entry{0};                 ///< Its number (1-based); 0 when Idle
    uint32_t entryCount{0};            ///< Playlist length; 0 when Idle
    std::array<char, 4096> entryUri{}; ///< RedactUri() of its path or URL; "" when Idle
    uint32_t kind{0};                  ///< A MediaplayerKind; None until it is open
    int32_t positionMs{0};             ///< Position; 0 for a picture
    std::array<char, 256> title{};     ///< "Artist - Title" from tags, else its label

    // --- Out: tracks ---
    // As cDevice lists them.
    int32_t audioTrack{-1};         ///< Selected audio track; -1 = none
    uint32_t audioTrackCount{0};    ///< Number of audio tracks
    int32_t subtitleTrack{-1};      ///< Selected subtitle track; -1 = off
    uint32_t subtitleTrackCount{0}; ///< Number of subtitle tracks

    // --- Out: video ---
    // 0 without video.
    uint32_t videoHeight{0};      ///< Coded height in px
    uint32_t videoRateMilliHz{0}; ///< Frame rate in 1/1000 Hz; 0 = unknown
    uint32_t videoWidth{0};       ///< Coded width in px
};
static_assert(sizeof(MediaplayerServiceV1) == 9388 && std::is_standard_layout_v<MediaplayerServiceV1> &&
                  std::is_trivially_copyable_v<MediaplayerServiceV1>,
              "the layout is the ABI; Service() copies it in and out");

/// The plugin's MainThreadHook(), run after VDR's key dispatch: carry out a staged start or Stop, end a playback that
/// finished behind a menu, sample the state for off-thread Status, and broadcast "Mediaplayer-Event-v1.0" for every end
/// and every change of state, kind, entry, session, speed or track (the position is left to Status).
auto PollMediaplayer() -> void;

/// Serve "Mediaplayer-Control-v1.0": run @p request's command, then fill in the state. Status works on any thread, off
/// the VDR main thread with PollMediaplayer()'s last sample; every other command only on the main thread, as the
/// replay keys.
auto ServeMediaplayer(MediaplayerServiceV1 &request) -> void;

// ============================================================================
// === MEDIA SOURCE ===
// ============================================================================

/// libavformat input of one playlist entry. Timestamps come out on a zero-based 90 kHz timeline (see ptsOrigin90k).
class cVaapiMediaSource final : public IMediaSource {
  public:
    /// libavformat polls @p stop and @p interrupt (optional, non-owning), so blocking I/O ends at once on shutdown or a
    /// staged command, not at the timeout. ReadPacket() consumes @p interrupt.
    explicit cVaapiMediaSource(std::atomic<bool> *stop = nullptr, std::atomic<bool> *interrupt = nullptr) noexcept
        : interruptFlag(interrupt), stopFlag(stop) {}
    ~cVaapiMediaSource() noexcept override; ///< Calls Close()
    ///@{
    cVaapiMediaSource(const cVaapiMediaSource &) = delete; ///< Owns the demuxer: no copies, no moves
    cVaapiMediaSource(cVaapiMediaSource &&) noexcept = delete;
    auto operator=(const cVaapiMediaSource &) -> cVaapiMediaSource & = delete;
    auto operator=(cVaapiMediaSource &&) noexcept -> cVaapiMediaSource & = delete;
    ///@}

    // ========================================================================
    // === NESTED TYPES ===
    // ========================================================================
    /// One demuxed audio stream. @c info.extradata points into @c extradataStorage, so the table must never reallocate.
    struct AudioTrackInfo {
        std::vector<uint8_t> extradataStorage;       ///< Owns the extradata bytes for this track
        AudioStreamInfo info;                        ///< Decoder descriptor
        std::string language;                        ///< ISO-639 from the "language" metadata tag; "" if absent
        int srcChannels{0};                          ///< Container channel count for the labels; 0 = unknown
        int streamIndex{-1};                         ///< Index into formatCtx->streams
        AVRational timeBase{.num = 1, .den = 90000}; ///< Stream time base
    };

    /// Cover art detached from the source.
    struct CoverArt {
        std::unique_ptr<AVCodecParameters, FreeAVCodecParameters> codecpar; ///< The picture stream's parameters
        std::unique_ptr<AVPacket, FreeAVPacket> packet;                     ///< The coded picture
    };

    /// Container (else audio stream) tags; empty strings when absent.
    struct MediaTags {
        std::string album;  ///< "album"
        std::string artist; ///< "artist", else "album_artist"
        std::string title;  ///< "title"
    };

    /// One supported subtitle stream, text or bitmap.
    struct SubtitleTrackInfo {
        AVCodecID codecId{AV_CODEC_ID_NONE};         ///< Subtitle codec
        const AVCodecParameters *codecpar{nullptr};  ///< Borrowed from formatCtx: valid while the source is open
        std::string language;                        ///< ISO-639 from the "language" metadata tag; "" if absent
        int streamIndex{-1};                         ///< Index into formatCtx->streams
        AVRational timeBase{.num = 1, .den = 90000}; ///< Stream time base
    };

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    auto Close() noexcept -> void; ///< Idempotent; releases AVFormatContext
    /// The playlist text at the URL @p uri; empty when it is none, cannot be read or a flag aborts the read.
    [[nodiscard]] auto FetchPlaylist(const std::string &uri) -> std::string;
    /// Open @p uri and pick its streams. The fault, not logged, when it cannot be played.
    [[nodiscard]] auto Open(std::string_view uri) -> MediaplayerFault;

    // ========================================================================
    // === DEMUX AND SEEK ===
    // ========================================================================
    /// Why ReadPacket() ended the stream early, an AVERROR; 0 = at its real end. Cleared by Seek().
    [[nodiscard]] auto GetReadError() const noexcept -> int { return readError; }
    /// True when blocking libavformat I/O must end: shutdown or a staged command.
    [[nodiscard]] auto IsIoInterrupted() const noexcept -> bool;
    /// After a Seek(): show its preroll. Fast forward and the reverse steps want the keyframe below the target.
    auto KeepVideoPreroll() noexcept -> void { discardVideoBefore90k = AV_NOPTS_VALUE; }
    /// Seek to the last keyframe at or below @p targetPts; playback starts at the target itself.
    [[nodiscard]] auto Seek(int64_t targetPts) -> bool;

    // ========================================================================
    // === STREAM INFO ===
    // ========================================================================
    /// A new reference to the attached picture ("Cover (front)" first) with its parameters, so it decodes without
    /// sourceMutex. Both null without one or on an allocation failure.
    [[nodiscard]] auto CopyCoverArt() const -> CoverArt;
    [[nodiscard]] auto GetDurationMs() const noexcept -> int; ///< Length from the timeline origin; 0 = unknown (live)
    [[nodiscard]] auto GetTags() const noexcept -> const MediaTags & { return tags; } ///< Title, artist, album
    /// Coded width and height of the video stream in px; 0 before Open().
    [[nodiscard]] auto GetVideoCodedSize() const noexcept -> std::pair<int, int> {
        return {videoInfo.codedWidth, videoInfo.codedHeight};
    }
    /// Container frame rate (avg_frame_rate, else r_frame_rate); 0.0 if unknown.
    [[nodiscard]] auto GetVideoFps() const noexcept -> double { return videoFps; }
    /// True with a video stream to play; cover art does not count.
    [[nodiscard]] auto HasVideo() const noexcept -> bool { return videoStreamIndex >= 0; }
    /// True when the demuxer is one for pictures, which finds those whose name does not say so (a URL without an
    /// extension).
    [[nodiscard]] auto IsPicture() const -> bool;
    /// Decode the picture of a source that IsPicture(); nullptr on failure (logged).
    [[nodiscard]] auto LoadPicture(std::string_view uri) -> std::shared_ptr<const StillImage>;

    // ========================================================================
    // === AUDIO TRACKS ===
    // ========================================================================
    /// The audio streams FFmpeg can decode; the index is also the cDisplayTracks menu index.
    [[nodiscard]] auto GetAudioTracks() const noexcept -> const std::vector<AudioTrackInfo> & { return audioTracks; }
    /// Index into GetAudioTracks() of the stream being decoded; -1 before Open() or without audio.
    [[nodiscard]] auto GetCurrentAudioTrack() const noexcept -> int { return currentAudioTrack; }
    /// Switch the routed audio stream only: codec and re-anchor are the caller's, as is sourceMutex once the source is
    /// published. False on a bad index.
    [[nodiscard]] auto SelectAudioTrack(int trackIndex) -> bool;

    // ========================================================================
    // === SUBTITLE TRACKS ===
    // ========================================================================
    /// Index into GetSubtitleTracks() of the routed stream; -1 = subtitles off (the default).
    [[nodiscard]] auto GetCurrentSubtitleTrack() const noexcept -> int { return currentSubtitleTrack; }
    /// The supported subtitle streams; the index is also the chooser's menu index.
    [[nodiscard]] auto GetSubtitleTracks() const noexcept -> const std::vector<SubtitleTrackInfo> & {
        return subtitleTracks;
    }
    /// Switch the routed subtitle stream, off with @p trackIndex < 0; the converter is the caller's, as is sourceMutex.
    /// False on a bad index.
    [[nodiscard]] auto SelectSubtitleTrack(int trackIndex) -> bool;

    // ========================================================================
    // === IMediaSource OVERRIDES ===
    // ========================================================================
    [[nodiscard]] auto GetAudioInfo() const noexcept -> const AudioStreamInfo & override { return audioInfo; }
    [[nodiscard]] auto GetVideoInfo() const noexcept -> const VideoStreamInfo & override { return videoInfo; }
    [[nodiscard]] auto ReadPacket(AVPacket *out, MediaPacketStream &stream) -> int override;

  private:
    // ========================================================================
    // === DEMUX AND SEEK ===
    // ========================================================================
    /// In MPEG-TS and MPEG-PS, which have no index: DTS of the last keyframe at or before @p target, or of the picture
    /// before it (both in videoTimeBase). A seek there lands on any picture, and the screen would wait for the next
    /// keyframe. Moves the read position. Else, or without a keyframe near: @p target.
    [[nodiscard]] auto FindKeyframe(int64_t target) -> int64_t;

    // ========================================================================
    // === STREAM INFO ===
    // ========================================================================
    /// Fill the track tables, pick the initial audio track and the timeline origin, and set what the getters serve.
    auto FillStreamInfo() -> void;

    // ========================================================================
    // === AUDIO TRACKS ===
    // ========================================================================
    auto ApplyAudioTrack() -> void; ///< Copy the current track to audioStreamIndex, audioTimeBase, audioInfo
    /// Fill @p info from @p stream, with the extradata copied into @p storage.
    static auto FillAudioInfo(const AVStream *stream, AudioStreamInfo &info, std::vector<uint8_t> &storage) -> void;

    // ========================================================================
    // === SUBTITLE TRACKS ===
    // ========================================================================
    auto ApplySubtitleTrack() -> void; ///< Set subtitleStreamIndex and subtitleTimeBase by currentSubtitleTrack

    // ========================================================================
    // === TIMELINE ===
    // ========================================================================
    /// Rescale @p ts to 90 kHz and subtract @c ptsOrigin90k, which this packet sets if it is unknown. Subtitles pass @p
    /// seedOrigin false, as they must never define the timeline: until audio or video does, they get NOPTS and are
    /// dropped.
    [[nodiscard]] auto Rebase90k(int64_t ts, AVRational timeBase, bool seedOrigin = true) noexcept -> int64_t;

    // ========================================================================
    // === DEMUX AND SEEK ===
    // ========================================================================
    /// Audio before this seek target is dropped, so the master clock anchors there, not at the earlier keyframe
    /// libavformat lands on.
    int64_t discardAudioBefore90k{AV_NOPTS_VALUE};
    /// Video before this seek target is decoded for the references, but libavcodec drops the output
    /// (AV_PKT_FLAG_DISCARD): it neither burns VPP work nor replays in slow motion.
    int64_t discardVideoBefore90k{AV_NOPTS_VALUE};
    bool eofReached{false}; ///< Latched when av_read_frame() returns AVERROR_EOF; cleared by Seek()
    std::unique_ptr<AVFormatContext, FreeAVFormatContext> formatCtx; ///< Open input; null until Open() succeeds
    std::atomic<bool> *interruptFlag{nullptr}; ///< Non-owning; a staged command, polled by the interrupt callback
    int readError{0};                          ///< GetReadError() value
    std::atomic<bool> *stopFlag{nullptr};      ///< Non-owning; shutdown, polled by the interrupt callback

    // ========================================================================
    // === STREAM INFO ===
    // ========================================================================
    int coverStreamIndex{-1}; ///< formatCtx->streams index of the cover art (attached picture); -1 = none
    MediaTags tags;           ///< GetTags() value
    std::vector<uint8_t> videoExtradataStorage;       ///< Owns the bytes videoInfo.extradata points at
    double videoFps{0.0};                             ///< GetVideoFps() value
    VideoStreamInfo videoInfo;                        ///< Video decoder descriptor
    int videoStreamIndex{-1};                         ///< formatCtx->streams index of the video stream; -1 = none
    AVRational videoTimeBase{.num = 1, .den = 90000}; ///< Video stream time base

    // ========================================================================
    // === AUDIO TRACKS ===
    // ========================================================================
    AudioStreamInfo audioInfo;                        ///< Copy of audioTracks[currentAudioTrack].info
    int audioStreamIndex{-1};                         ///< formatCtx->streams index of the decoding audio stream
    AVRational audioTimeBase{.num = 1, .den = 90000}; ///< Audio stream time base
    std::vector<AudioTrackInfo> audioTracks;          ///< GetAudioTracks() value
    int currentAudioTrack{-1};                        ///< Index into audioTracks of the decoding stream; -1 = none

    // ========================================================================
    // === SUBTITLE TRACKS ===
    // ========================================================================
    int currentSubtitleTrack{-1};                        ///< Index into subtitleTracks of the routed stream; -1 = off
    int subtitleStreamIndex{-1};                         ///< formatCtx->streams index of the routed subtitle stream
    AVRational subtitleTimeBase{.num = 1, .den = 90000}; ///< Subtitle stream time base
    std::vector<SubtitleTrackInfo> subtitleTracks;       ///< GetSubtitleTracks() value

    // ========================================================================
    // === TIMELINE ===
    // ========================================================================
    /// DTS for the next packet of a raw video stream (no timestamps), in videoTimeBase: the durations so far.
    int64_t nextRawVideoDts{0};
    /// Later start of video and the chosen audio in 90 kHz (else the container's, else the first packet's PTS),
    /// subtracted from every timestamp.
    int64_t ptsOrigin90k{AV_NOPTS_VALUE};
};

// ============================================================================
// === PLAYER ===
// ============================================================================

/// cPlayer with a private demux thread, which walks the playlist and pumps packets in demux order, throttled by
/// IsMediaplayerFeedFull() and the audio lookahead.
// NOLINTNEXTLINE(misc-multiple-inheritance) -- standard VDR pattern; cf. cDvbPlayer in VDR core.
class cVaapiPlayer final : public cPlayer, public cThread {
  public:
    /// Plays @p playback once VDR attaches it.
    explicit cVaapiPlayer(StagedPlayback playback);
    ~cVaapiPlayer() noexcept override; ///< Full teardown: ~cPlayer's Detach() reaches only cPlayer::Activate()
    ///@{
    cVaapiPlayer(const cVaapiPlayer &) = delete; ///< Owns threads that point back at it: no copies, no moves
    cVaapiPlayer(cVaapiPlayer &&) noexcept = delete;
    auto operator=(const cVaapiPlayer &) -> cVaapiPlayer & = delete;
    auto operator=(cVaapiPlayer &&) noexcept -> cVaapiPlayer & = delete;
    ///@}

    // ========================================================================
    // === NESTED TYPES ===
    // ========================================================================
    /// What a skin or the service shows of the entry playing now.
    struct EntryDetails {
        std::string album;  ///< Tag of a song
        std::string artist; ///< Tag of a song
        double fps{0.0};    ///< Container frame rate; 0.0 = unknown
        int height{0};      ///< Coded video height in px; 0 without video
        std::string title;  ///< GetTitle() value
        int width{0};       ///< Coded video width in px; 0 without video
    };

    /// What the current entry is.
    enum class MediaKind : uint8_t {
        Video,  ///< Plays through the decoder
        Audio,  ///< Shows a now-playing still (cover, tags)
        Picture ///< A still with nothing to demux, stepped by keys or the slideshow
    };

    /// Play phase, modeled on ePlayModes in vdr/dvbplayer.c. The VDR main thread (keys) writes it; the demux thread
    /// only when a trick mode ends by itself (file start, EOF, failed seek) or an entry change ends a pause.
    enum class PlayMode : uint8_t {
        Play,  ///< Normal play
        Pause, ///< Frozen
        Slow,  ///< Full decode below real time
        Fast   ///< Keyframe steps, paced by the decoder's trick hold
    };

    /// Base of a staged seek, as fseek()'s whence; relative seeks add on top of a staged jump.
    enum class SeekOrigin : uint8_t {
        Current, ///< The current position
        Start,   ///< The start of the entry
        End      ///< The end of the entry
    };

    /// Lifecycle only; the pause, seek and trick phases live in @c playMode and @c seekPending.
    enum class State : uint8_t {
        Running, ///< Playing, or opening an entry
        Eof,     ///< The playlist has ended
        Stopped  ///< The start failed, or the player was detached
    };

    // ========================================================================
    // === PLAYBACK CONTROL ===
    // ========================================================================
    // Called by cVaapiControl on the VDR main thread.
    auto Backward() -> void; ///< Mirror of Forward(), as cDvbPlayer::Backward()
    /// End a trick mode without the Exit re-anchor, for callers that reposition anyway (seek, playlist advance,
    /// audio-track switch): its seek would only double their flush.
    auto ExitTrickInPlace() -> void;
    /// One notch forward, as cDvbPlayer::Forward(): fast forward from play, slow motion from pause; an active backward
    /// mode winds down first.
    auto Forward() -> void;
    /// Toggle pause, as cDvbPlayer::Pause(); a trick mode ends in pause. On a picture it stops the slideshow.
    auto Pause() -> void;
    /// Resume normal play from pause or a trick mode, as cDvbPlayer::Play(). On a picture it starts the slideshow.
    auto Play() -> void;
    /// Go to entry @p index, dropping staged steps; a no-op for the entry playing.
    auto RequestEntry(size_t index) -> void;
    /// Step @p step entries (negative: back, stopping at the first); presses before the demux thread acts add up. Past
    /// the last entry playback ends.
    auto RequestEntryStep(int step) -> void;
    /// Jump @p deltaMs from the start or end of the entry; replaces a staged seek, later RequestSeek() deltas add.
    auto RequestJump(SeekOrigin origin, int64_t deltaMs = 0) -> void;
    auto RequestSeek(int64_t deltaMs) -> void; ///< Relative seek; negative = back

    // ========================================================================
    // === PLAYBACK STATUS ===
    // ========================================================================
    // Safe from any thread: atomics and snapshots, so no caller waits for a stalled demux read.
    /// The resume bookmark: the open entry's canonical path and position; 0 for URLs, pictures, a lone song or an
    /// unknown length. An empty URI without an open entry, so the bookmarks stay.
    [[nodiscard]] auto BuildBookmark() const -> MediaBookmark;
    /// Audio track selected last (cDevice's ttAudioFirst + n; -1 = none) and the track count.
    [[nodiscard]] auto GetAudioSelection() const noexcept -> std::pair<int, int> {
        return {audioSwitch.menuIndex.load(std::memory_order_acquire),
                audioSwitch.trackCount.load(std::memory_order_acquire)};
    }
    /// The entry playing now, or the one tried last, as the playlist spells it: the browser's cursor.
    [[nodiscard]] auto GetCurrentEntryUri() const -> std::string;
    /// How the playback ended when no key or command ended it: Finished, Failed, else Interrupted.
    [[nodiscard]] auto GetEnd() const noexcept -> MediaplayerEnd;
    /// Where playback stopped in its last entry (ms); 0 once that one played through, or for a picture.
    [[nodiscard]] auto GetEndPositionMs() const noexcept -> int;
    /// A copy of the entry's details; empty while one opens.
    [[nodiscard]] auto GetEntryDetails() const -> EntryDetails;
    /// Bumped by every entry opened, for cVaapiControl to announce its title.
    [[nodiscard]] auto GetEntrySerial() const noexcept -> uint32_t {
        return entrySerial.load(std::memory_order_acquire);
    }
    /// Fault of the last entry that failed to open or broke off, until the entry after it is left.
    [[nodiscard]] auto GetFault() const -> MediaplayerFault;
    /// File info text for cControl::GetInfo().
    [[nodiscard]] auto GetInfoText() const -> std::string;
    /// Kind of the entry playing now.
    [[nodiscard]] auto GetMediaKind() const noexcept -> MediaKind { return entryKind.load(std::memory_order_acquire); }
    /// The URI the user selected: a file, an .m3u path or a URL.
    [[nodiscard]] auto GetOriginUri() const noexcept -> const std::string & { return originUri; }
    /// 1-based number of the entry playing now and the playlist length.
    [[nodiscard]] auto GetPlaylistPosition() const noexcept -> std::pair<size_t, size_t> {
        return {currentIndex.load(std::memory_order_acquire) + 1, entryCount.load(std::memory_order_acquire)};
    }
    /// Subtitle track selected last (cDevice's ttSubtitleFirst + n; -1 = off) and the track count.
    [[nodiscard]] auto GetSubtitleSelection() const noexcept -> std::pair<int, int> {
        return {subtitleSwitch.menuIndex.load(std::memory_order_acquire),
                subtitleSwitch.trackCount.load(std::memory_order_acquire)};
    }
    /// Title of the entry playing now: "Artist - Title" from an audio file's tags, else the playlist label.
    [[nodiscard]] auto GetTitle() const -> std::string;
    /// True when the entry playing now has a known length: no live stream, no picture.
    [[nodiscard]] auto HasDuration() const noexcept -> bool {
        return cachedDurationMs.load(std::memory_order_acquire) > 0;
    }
    /// True when an entry follows the one playing now.
    [[nodiscard]] auto HasNextEntry() const noexcept -> bool {
        return currentIndex.load(std::memory_order_acquire) + 1 < entryCount.load(std::memory_order_acquire);
    }
    /// True once an entry has opened or a picture was shown; a list that ends without one has failed.
    [[nodiscard]] auto HasPlaybackStarted() const noexcept -> bool {
        return playbackStarted.load(std::memory_order_acquire);
    }
    /// True when an entry precedes the one playing now.
    [[nodiscard]] auto HasPrevEntry() const noexcept -> bool {
        return currentIndex.load(std::memory_order_acquire) > 0;
    }
    /// True while an entry is open and takes commands; false while one opens.
    [[nodiscard]] auto IsEntryOpen() const noexcept -> bool {
        return openEntryIndex.load(std::memory_order_acquire) != SIZE_MAX;
    }
    /// True once playback has ended (EOF, failed start, shutdown); cVaapiControl then exits in its next ProcessKey().
    [[nodiscard]] auto IsFinished() const noexcept -> bool {
        const State current = state.load(std::memory_order_acquire);
        return current == State::Eof || current == State::Stopped;
    }
    /// True in a trick mode, fast or slow, either direction.
    [[nodiscard]] auto IsInTrickMode() const noexcept -> bool {
        const PlayMode mode = playMode.load(std::memory_order_acquire);
        return mode == PlayMode::Fast || mode == PlayMode::Slow;
    }
    /// True while paused, not in a trick mode.
    [[nodiscard]] auto IsPaused() const noexcept -> bool {
        return playMode.load(std::memory_order_acquire) == PlayMode::Pause;
    }
    /// True when the user selected an .m3u playlist.
    [[nodiscard]] auto IsPlaylistOrigin() const noexcept -> bool { return originIsPlaylist; }
    /// True while the slideshow runs.
    [[nodiscard]] auto IsSlideshowRunning() const noexcept -> bool {
        return slideshowRunning.load(std::memory_order_acquire);
    }

    // ========================================================================
    // === cPlayer OVERRIDES (public) ===
    // ========================================================================
    /// Container fps, else cPlayer's default (25); skins divide by it for the frame counter.
    [[nodiscard]] auto FramesPerSecond() -> double override;
    /// Position and length in milliseconds, not cPlayer's frames: cVaapiControl formats them itself, VDR's LCARS menu
    /// uses only their ratio. A picture reports its number and the playlist length. @p SnapToIFrame is ignored.
    [[nodiscard]] auto GetIndex(int &Current, int &Total, bool SnapToIFrame = false) -> bool override;
    /// Mode for the skins' replay symbols ("1>>", "<<1", "1|>"), as cDvbPlayer::GetReplayMode().
    [[nodiscard]] auto GetReplayMode(bool &Play, bool &Forward, int &Speed) -> bool override;
    /// Audio menu pick: stages @p Type as a descriptor index for the demux thread. @p TrackId is unused.
    auto SetAudioTrack(eTrackType Type, const tTrackId *TrackId) -> void override;
    /// Subtitles menu pick: stages @p Type as a descriptor index, ttNone = off. @p TrackId is unused.
    auto SetSubtitleTrack(eTrackType Type, const tTrackId *TrackId) -> void override;

  protected:
    // ========================================================================
    // === cPlayer OVERRIDES (protected) ===
    // ========================================================================
    auto Activate(bool On) -> void override; ///< Start the demux thread, or stop it and close the entry

    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action() -> void override; ///< RunDemux(), then clears demuxRunning for StopDemux()

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// Track switch request, staged by Set*Track() on the VDR main thread and served by RunDemux(), also while paused.
    struct TrackSwitchState {
        std::atomic<int> menuIndex{-1};   ///< Index selected last, so Set*Track() ignores a re-selection
        std::atomic<bool> pending{false}; ///< Set by Set*Track(), cleared by RunDemux()
        std::atomic<int> targetIndex{-1}; ///< Descriptor index requested; -1 = none/off
        std::atomic<int> trackCount{0};   ///< Registered tracks, the range for Set*Track()
    };

    /// One-shot feed transition, staged by the state machine and consumed by RunDemux(). Slow forward has its own
    /// command: playMode is published after the command, so the consumer may not see it yet.
    enum class TrickCommand : uint8_t {
        None,             ///< Nothing staged
        EnterForward,     ///< Fast forward from the anchored position
        EnterSlowForward, ///< Slow motion forward from the anchored position
        EnterReverse,     ///< Step backward, fast or slow, from the anchored position
        Exit              ///< Re-anchor normal play or pause
    };

    // ========================================================================
    // === DEMUX LOOP ===
    // ========================================================================
    /// Call BEFORE staging a demux command; its consumer clears the interrupt. Armed later, it could outlive the
    /// command and abort an innocent read.
    auto ArmDemuxInterrupt() noexcept -> void { ioInterrupt.store(true, std::memory_order_release); }
    /// The demux thread's loop: open the first playable entry, then serve staged commands and feed packets to the end.
    auto RunDemux() -> void;
    /// Stop the demux thread and wait for it, however long a picture decode takes: the teardown then frees what it
    /// uses.
    auto StopDemux() -> void;
    auto WakeDemux() -> void; ///< Wake the demux thread from its pause park; a blocking read needs ArmDemuxInterrupt()

    // ========================================================================
    // === PLAYLIST ENTRIES ===
    // ========================================================================
    /// Move @p step entries (backward stops at the first), skipping those that do not open; playback ends when none is
    /// left. The entry left gives up its bookmark; one that broke off gets one at that position.
    auto AdvancePlaylist(int step) -> void;
    /// Seek the first entry to startPositionMs before its first packet is read; later entries start at 0. Not on a live
    /// source, within 1 s of the end or at a lone song's bookmark. Takes sourceMutex.
    auto ApplyStartPosition() -> void;
    auto CloseCurrentEntry() noexcept -> void; ///< Close the current entry and clear its cached metadata; idempotent
    /// Wait at EOF until the buffered tail has been shown. Ends early on a staged command, a pause, a stall or the
    /// timeout (MEDIAPLAYER_DRAIN_*). Demux thread only.
    auto DrainTailAtEof() -> void;
    /// Replace the URL at @p index by the rows of the playlist it names (a station's or IPTV .m3u; libavformat reads
    /// only HLS). False when it is none.
    [[nodiscard]] auto ExpandPlaylistUrl(size_t index) -> bool;
    /// True for a song played alone (shorter than MEDIAPLAYER_AUDIO_RESUME_MIN_MS): it starts over.
    [[nodiscard]] auto IsSingleSong(int durationMs) const noexcept -> bool;
    /// Open playlist[currentIndex], request its display mode and register its tracks; a picture only stages its still.
    /// The fault when it cannot be played.
    [[nodiscard]] auto OpenCurrentEntry() -> MediaplayerFault;
    /// Open entry @p index, else the next that opens in the direction of @p step (forward, once before the first
    /// entry). An open cut short by a key is repeated, or moved by Next/Prev. False when none opens or the player
    /// stops.
    [[nodiscard]] auto OpenPlayableEntry(size_t index, int step) -> bool;
    auto SetFault(MediaplayerFault fault) -> void; ///< Publish @p fault for GetFault(), naming the current entry
    /// Consume the staged step: the entries to move from @p index, the one open or opening; 0 = stay.
    [[nodiscard]] auto TakeEntryStep(size_t index) -> int;

    // ========================================================================
    // === ENTRY INFO ===
    // ========================================================================
    /// File info of the entry playing now. Demux thread only, which alone replaces the source.
    [[nodiscard]] auto FormatInfoText() const -> std::string;
    auto RefreshInfoText() -> void; ///< Cache FormatInfoText() for GetInfoText()

    // ========================================================================
    // === STILL PICTURES ===
    // ========================================================================
    // Pictures, and the now-playing screen of an audio entry.
    /// Caption of the now-playing screen: title, artist and album, playlist position. sourceMutex held.
    [[nodiscard]] auto BuildNowPlayingCaption() const -> std::string;
    /// Demux thread: decode and present the picture, or the audio entry's cover and caption. False when a picture was
    /// not shown.
    [[nodiscard]] auto ShowEntryStill() -> bool;

    // ========================================================================
    // === CLOCK AND SEEK ===
    // ========================================================================
    /// Playback position in ms from the device's STC; while a flush leaves that unset, the last seek target, else 0.
    [[nodiscard]] auto GetCurrentPositionMs() const noexcept -> int;
    /// Lead of the latest submitted audio PTS over the audio master clock in 90 kHz ticks. AV_NOPTS_VALUE outside
    /// normal play or while either is unset (startup, after a seek).
    [[nodiscard]] auto GetLookahead90k(const cVaapiDevice *vaapiDevice) const noexcept -> int64_t;
    /// Demux side of RequestSeek() and RequestJump(). False when nothing moved.
    [[nodiscard]] auto PerformSeek(SeekOrigin origin, int64_t deltaMs) -> bool;
    /// Seek to @p targetMs and re-anchor A/V; sourceMutex held. False when nothing was flushed (no source or device, or
    /// the container seek failed): playback goes on at the old position, only fast and reverse trick entries give up.
    [[nodiscard]] auto SeekToMs(int64_t targetMs) -> bool;

    // ========================================================================
    // === TRICK PLAY ===
    // ========================================================================
    // State machine on the VDR main thread; the feed runs in RunDemux().
    /// Demux thread: leave a trick mode whose seek failed, as it would play the wrong timeline or retry forever. Back
    /// to where it began (pause for slow, play for fast), without a re-anchor.
    auto AbortTrick(const char *reason) -> void;
    /// cDvbPlayer's Forward() and Backward() in one: a notch faster in the direction of @p towardForward. An opposite
    /// mode winds down through normal play or pause (multi-speed) or restarts in the new direction (single-speed).
    auto CycleTrick(bool towardForward) -> void;
    /// Reset the trick state, publish @p nextMode and end the device trick with DevicePlay(), which also unpauses. Any
    /// re-anchor is the caller's.
    auto EndTrick(PlayMode nextMode) -> void;
    /// Publish the trick state, apply the first speed notch and stage the feed transition. A no-op without an open
    /// video entry; without a known duration only slow forward works, as the others start with a seek.
    auto EnterTrick(PlayMode mode, bool forward, int firstStep) -> void;
    /// Main-thread trick exit: EndTrick(), freeze again if @p toPause (the queues are empty, so nothing plays out),
    /// then stage the Exit re-anchor.
    auto ExitTrick(bool toPause) -> void;
    /// One reverse step: seek just below the keyframe shown last and submit the one found there; further back if it is
    /// the same one, normal play at the file start. False without progress (failed read, refused submit), so the caller
    /// sleeps. Takes sourceMutex.
    [[nodiscard]] auto PerformReverseStep(cVaapiDevice *vaapiDevice, AVPacket *packet) -> bool;
    /// Demux side of a trick transition: re-anchor at the shown position and set up the reverse steps. Takes
    /// sourceMutex.
    auto PerformTrickTransition(TrickCommand command) -> void;
    /// cDvbPlayer::TrickSpeed(): move trickSpeedIndex by @p increment and pass the table entry to DeviceTrickSpeed().
    /// The 0 sentinels saturate silently, the '1' entry ends in Play() or Pause().
    auto StepTrickSpeed(int increment) -> void;

    // ========================================================================
    // === TRACK SWITCHING ===
    // ========================================================================
    /// Demux side of SetAudioTrack(): switch the stream, reopen the codec and re-anchor A/V; back to the old track if
    /// the codec fails. True when the stream changed and the pipeline was flushed.
    [[nodiscard]] auto PerformAudioSwitch(int trackIndex) -> bool;
    /// Demux side of SetSubtitleTrack(): switch the routing and open or close the converter, @p trackIndex < 0 = off.
    /// No re-anchor, as subtitles ride the same clock.
    auto PerformSubtitleSwitch(int trackIndex) -> void;
    /// List the source's audio streams for cDisplayTracks and make its current track VDR's. sourceMutex held.
    auto RegisterAudioTracks() -> void;
    /// List the source's subtitle streams for the Subtitles menu; they start off. sourceMutex held.
    auto RegisterSubtitleTracks() -> void;

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    mutable cMutex sourceMutex; ///< Guards the source and its demux I/O; on the main thread only after StopDemux()
    /// Guards entryDetails, entryInfoText, lastFault, pictureSource and playlist, which its only writer, the demux
    /// thread, reads unlocked. Never held across I/O. Lock order: sourceMutex, then entryInfoMutex.
    mutable cMutex entryInfoMutex;
    cMutex entryStepMutex;     ///< Keeps entryStepTarget and entryStepDelta together; leaf
    mutable cMutex pauseMutex; ///< Pairs with pauseCondition; never held across a demux read
    cCondVar pauseCondition;   ///< Wakes the demux thread from a pause or a held picture
    cMutex seekMutex;          ///< Keeps seekOrigin and seekDeltaMs together; leaf

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> demuxRunning{false}; ///< Set before Start(), cleared when Action() returns
    /// Breaks blocking libavformat I/O, so a staged command runs at once, not after the I/O timeout. Armed by
    /// ArmDemuxInterrupt(), cleared by the command's consumer and by ReadPacket().
    std::atomic<bool> ioInterrupt{false};
    std::atomic<bool> stopping{false}; ///< Shutdown signal; also breaks blocking libavformat I/O

    // ========================================================================
    // === PLAYBACK STATUS ===
    // ========================================================================
    std::atomic<bool> endFailed{false};             ///< GetEnd() is Failed; set before the state that ends playback
    std::atomic<int> endPositionMs{0};              ///< GetEndPositionMs() once the state is Eof or Stopped
    MediaplayerFault lastFault;                     ///< GetFault() value
    std::atomic<bool> playbackStarted{false};       ///< HasPlaybackStarted()
    std::atomic<PlayMode> playMode{PlayMode::Play}; ///< Play phase; the demux loop parks while Pause
    std::atomic<State> state{State::Running};       ///< Lifecycle state

    // ========================================================================
    // === PLAYLIST ENTRIES ===
    // ========================================================================
    std::atomic<size_t> currentIndex{0}; ///< Index into playlist of the entry playing now
    std::atomic<size_t> entryCount{0};   ///< playlist.size(), for the main thread
    bool entryFailed{false}; ///< Demux thread: the entry playing broke off, so its fault stays for the next advance
    std::atomic<uint32_t> entrySerial{0};      ///< GetEntrySerial() value
    int entryStepDelta{0};                     ///< Entries to step, from entryStepTarget if set; entryStepMutex
    std::atomic<bool> entryStepPending{false}; ///< A step is staged; readable without entryStepMutex
    std::optional<size_t> entryStepTarget;     ///< Index RequestEntry() asked for; entryStepMutex
    int lastStepDirection{1}; ///< Demux thread: direction of the last advance (+1/-1), to skip a failed picture
    /// Index of the entry taking commands (IsEntryOpen()); SIZE_MAX while one opens, its resume seek included.
    std::atomic<size_t> openEntryIndex{SIZE_MAX};
    const bool originIsPlaylist;         ///< IsPlaylistOrigin()
    const std::string originUri;         ///< GetOriginUri() value
    std::vector<PlaylistEntry> playlist; ///< One entry for a file or URL; the rows of an .m3u or a folder
    /// Demuxer of the current entry; swapped under sourceMutex; null for a picture.
    std::unique_ptr<cVaapiMediaSource> source;
    const bool startAtBookmark;                    ///< startPositionMs is a bookmark's
    int startPositionMs{0};                        ///< First-entry start position; consumed by ApplyStartPosition()
    std::unique_ptr<cSubtitleConverter> subtitles; ///< Subtitle decode and overlay; created in OpenCurrentEntry()

    // ========================================================================
    // === ENTRY INFO ===
    // ========================================================================
    // Set by the demux thread, read by the main thread.
    EntryDetails entryDetails;                          ///< GetEntryDetails() value; empty while no entry is open
    std::string entryInfoText;                          ///< GetInfoText() value; empty while no entry is open
    std::atomic<MediaKind> entryKind{MediaKind::Video}; ///< GetMediaKind() value
    std::string pictureSource;                          ///< A picture's codec and size as stored, for the file info

    // --- Metadata snapshots ---
    // Set on open, cleared on close, for the main thread, which must not wait for sourceMutex.
    std::atomic<int> cachedDurationMs{-1};   ///< Entry length; -1 = no entry open, 0 = unknown (live)
    std::atomic<double> cachedVideoFps{0.0}; ///< Container fps; 0.0 = unknown

    // ========================================================================
    // === STILL PICTURES ===
    // ========================================================================
    /// Folder cover decoded last, for the album's other tracks. Demux thread only, as all below but slideshowRunning.
    std::shared_ptr<const StillImage> folderCover;
    std::filesystem::file_time_type folderCoverMtime; ///< File time of folderCover
    std::string folderCoverPath;                      ///< File of folderCover
    /// The input that probed as a picture, kept so ShowEntryStill() need not fetch it again.
    std::unique_ptr<cVaapiMediaSource> pictureInput;
    std::atomic<bool> slideshowRunning{false}; ///< Play() and Pause() on a picture switch it
    bool slideshowSeen{false};                 ///< slideshowRunning at the last check, to start slideTimer
    cTimeMs slideTimer;                        ///< When the slideshow shows the next picture
    std::atomic<bool> stillPending{false};     ///< The entry's still awaits ShowEntryStill()

    // ========================================================================
    // === CLOCK AND SEEK ===
    // ========================================================================
    /// Highest audio PTS submitted (90 kHz), for the lookahead throttle; NOPTS for video-only. Not the video's: in a TS
    /// it leads the audio by up to ~1.5 s, which would trip the throttle, starve the audio queue and stall the clock.
    std::atomic<int64_t> latestAudioPts{AV_NOPTS_VALUE};
    /// Last seek or reverse-step target (ms), the position while GetSTC() is unset after a flush: a rapid follow-up
    /// seek must not count from 0. -1 = none.
    std::atomic<int> pendingSeekTargetMs{-1};
    int64_t seekDeltaMs{0};                     ///< Staged seek (ms, may be negative) from seekOrigin; seekMutex
    SeekOrigin seekOrigin{SeekOrigin::Current}; ///< Base of seekDeltaMs; RequestJump() stages Start/End; seekMutex
    std::atomic<bool> seekPending{false};       ///< A seek is staged; readable without seekMutex

    // ========================================================================
    // === TRICK PLAY ===
    // ========================================================================
    int64_t reverseShownPts{-1};  ///< Demux thread: PTS of the reverse keyframe submitted last (progress guard)
    int64_t reverseTargetPts{-1}; ///< Demux thread: seek target of the next reverse step (90 kHz)
    /// Position (ms) at the trick keypress, for PerformTrickTransition() to re-anchor at: DeviceTrickSpeed() and
    /// DevicePlay() wipe the decoder's lastPts, so a later read could give 0. -1 = none.
    std::atomic<int> trickAnchorMs{-1};
    std::atomic<TrickCommand> trickCommand{TrickCommand::None}; ///< Staged feed transition
    std::atomic<bool> trickForward{true};               ///< Trick direction; meaningful while playMode is Slow/Fast
    std::atomic<int> trickSpeedIndex{VDR_NORMAL_SPEED}; ///< Speed notch: index into VDR_SPEEDS

    // ========================================================================
    // === TRACK SWITCHING ===
    // ========================================================================
    TrackSwitchState audioSwitch;    ///< Audio track switch
    TrackSwitchState subtitleSwitch; ///< Subtitle track switch; menuIndex -1 = off
};

// ============================================================================
// === CONTROL ===
// ============================================================================

/// Replay control: draws the replay bar, dispatches the keys and owns the player, which cControl only borrows. VDR
/// deletes the control on osEnd, cControl::Shutdown() or the next cControl::Launch().
class cVaapiControl final : public cControl {
  public:
    /// Creates the player it owns; for cControl::Launch().
    explicit cVaapiControl(StagedPlayback playback)
        // Braces evaluate in order, so both fields are read before the move.
        : cVaapiControl{playback.returnPlugin, playback.session, new cVaapiPlayer(std::move(playback))} {}
    ~cVaapiControl() noexcept override; ///< Saves the bookmark and the end while the player lives, then deletes it
    ///@{
    cVaapiControl(const cVaapiControl &) = delete; ///< VDR holds the control by pointer: no copies, no moves
    cVaapiControl(cVaapiControl &&) noexcept = delete;
    auto operator=(const cVaapiControl &) -> cVaapiControl & = delete;
    auto operator=(cVaapiControl &&) noexcept -> cVaapiControl & = delete;
    ///@}

    // ========================================================================
    // === REMOTE CONTROL SERVICE ===
    // ========================================================================
    /// This playback's MediaplayerServiceV1::session.
    [[nodiscard]] auto GetSession() const noexcept -> uint32_t { return session; }
    /// True once a finished playback outlived a main-loop pass: an open menu gets the keys, so ProcessKey() cannot end
    /// it. Shows a failure on screen. VDR main thread.
    [[nodiscard]] auto HasEndedBehindMenu() -> bool;
    /// The service state, how it ended once it has, from snapshots that never wait for demux I/O. VDR main thread,
    /// cControl's lock held.
    [[nodiscard]] auto ReportState() const -> MediaplayerServiceV1;
    /// Run a service command other than Status, Play and Stop as its replay key, but without the replay bar, as a menu
    /// may hold the OSD. VDR main thread.
    [[nodiscard]] auto RunRemoteCommand(MediaplayerCommand command, int value) -> MediaplayerFault;
    auto SetEnd(MediaplayerEnd reason) noexcept -> void { end = reason; } ///< Who ends it, where the player cannot know

    // ========================================================================
    // === cControl OVERRIDES ===
    // ========================================================================
    [[nodiscard]] auto GetHeader() -> cString override;    ///< Title of the entry playing now
    [[nodiscard]] auto GetInfo() -> cOsdObject * override; ///< File info dialog of the Info key
    auto Hide() -> void override;                          ///< Drop the replay bar, so a menu can take the OSD
    /// Dispatch @p Key and refresh the replay bar; osEnd once playback has ended.
    [[nodiscard]] auto ProcessKey(eKeys Key) -> eOSState override;

  private:
    /// Hands one typed pointer to cControl and to @c player, so cControl::player needs no downcast.
    cVaapiControl(const char *returnPluginArg, uint32_t sessionArg, cVaapiPlayer *playerArg);

    // ========================================================================
    // === REMOTE CONTROL SERVICE ===
    // ========================================================================
    /// Bit n set: the service command n would be accepted now. The one place that knows what a medium can do.
    [[nodiscard]] auto GetCommands() const -> uint32_t;
    [[nodiscard]] auto ReportEnd() const -> MediaplayerServiceV1; ///< The Idle state once this playback has ended

    // ========================================================================
    // === EXIT ===
    // ========================================================================
    auto ReportFailure() const -> void; ///< On screen: why nothing played, or why it broke off
    /// Open the main menu of @c returnPlugin, else reopen the file browser.
    auto ReturnToCaller() -> void;

    // ========================================================================
    // === REPLAY ANNOUNCEMENT ===
    // ========================================================================
    auto AnnounceEntry() -> void; ///< Tell cStatus listeners (skins, LCDs) a new entry's title; ProcessKey() polls it

    // ========================================================================
    // === REPLAY BAR ===
    // ========================================================================
    auto HideReplayBar() -> void;    ///< Destroy the replay bar; idempotent
    auto RefreshReplayBar() -> void; ///< Repaint position, length and mode
    auto ShowReplayBar() -> void;    ///< Create the replay bar if needed, restart its auto-hide

    // ========================================================================
    // === KEY HANDLERS ===
    // ========================================================================
    /// Prev and Next: jump to the start or end. Next goes to the next entry instead on a live stream, and on a song
    /// with one to follow; Prev in an entry's first seconds to the previous one.
    [[nodiscard]] auto HandleJumpKey(eKeys key, bool toEnd) -> eOSState;
    /// Picture keys: Left/Right and Prev/Next step, Play/Pause run the slideshow.
    [[nodiscard]] auto HandlePictureKey(eKeys key) -> eOSState;
    /// Seek by @p deltaMs and show the replay bar; @p label names the key in the log.
    [[nodiscard]] auto HandleSeekKey(const char *label, int deltaMs) -> eOSState;
    /// FastFwd and FastRew: autorepeat is ignored, a release ends the scan in single-speed mode. Video only.
    [[nodiscard]] auto HandleTrickKey(eKeys key, bool forward) -> eOSState;

    // ========================================================================
    // === STATE ===
    // ========================================================================
    uint32_t announcedSerial{0};                ///< Entry serial of announcedTitle
    std::string announcedTitle;                 ///< Title last sent with MsgReplaying()
    cTimeMs barHideTimer;                       ///< Auto-hide deadline
    cTimeMs barRefreshTimer;                    ///< Rate limit for RefreshReplayBar()
    bool barVisible{false};                     ///< The replay bar is on screen
    cSkinDisplayReplay *displayReplay{nullptr}; ///< Owned while barVisible
    MediaplayerEnd end{MediaplayerEnd::None};   ///< SetEnd() value; None = the player knows
    bool endSeen{false};                        ///< HasEndedBehindMenu() found the playback finished once
    const char *returnPlugin{nullptr};          ///< Name() of the plugin ReturnToCaller() opens; nullptr = browser
    const uint32_t session;                     ///< This playback's MediaplayerServiceV1::session number
    std::unique_ptr<cVaapiPlayer> player;       ///< Sole owner; cControl::player is VDR's borrowed alias
};

// ============================================================================
// === FILE BROWSER ===
// ============================================================================

/// Directory browser: subdirectories, then playlists, then media files.
class cVaapiFileBrowser final : public cOsdMenu {
  public:
    /// @p startFolder (`--media-dir`) is the media root and the fallback. Drops the bookmarks of deleted files, then
    /// opens on the file played last (after a restart the latest bookmark) if the browser can list it.
    explicit cVaapiFileBrowser(std::string startFolder);
    ~cVaapiFileBrowser() noexcept override = default; ///< cOsdMenu frees the items
    ///@{
    cVaapiFileBrowser(const cVaapiFileBrowser &) = delete; ///< VDR holds the menu by pointer: no copies, no moves
    cVaapiFileBrowser(cVaapiFileBrowser &&) noexcept = delete;
    auto operator=(const cVaapiFileBrowser &) -> cVaapiFileBrowser & = delete;
    auto operator=(cVaapiFileBrowser &&) noexcept -> cVaapiFileBrowser & = delete;
    ///@}

    // ========================================================================
    // === cOsdMenu OVERRIDES ===
    // ========================================================================
    /// kOk enters a folder or starts playback (an audio file or picture with the folder's others of its kind), kGreen
    /// starts it from the beginning, kYellow deletes the entry, kBlue lists the bookmarks, kBack goes up one level,
    /// kStop leaves the browser.
    [[nodiscard]] auto ProcessKey(eKeys Key) -> eOSState override;

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// What a row stands for.
    enum class EntryKind : uint8_t {
        Parent,   ///< The ".." row
        Folder,   ///< A subfolder
        Playlist, ///< An .m3u or .m3u8 file
        Video,    ///< A video file
        Audio,    ///< An audio file
        Picture   ///< A picture file
    };

    /// One row of the listing.
    struct BrowserEntry {
        EntryKind kind;         ///< What the row stands for
        std::string name;       ///< File name without the path
        std::uintmax_t size{0}; ///< File size in bytes; 0 for Parent and Folder
    };

    // ========================================================================
    // === BOOKMARK LIST ===
    // ========================================================================
    auto OpenBookmarkList() -> void; ///< Bookmarks submenu: position, file, folder under mediaRoot; newest first
    /// Keys of the open bookmark list (kStop is handled before): kOk shows the file in the browser, kBack closes the
    /// list.
    [[nodiscard]] auto ProcessBookmarkListKey(eKeys Key) -> eOSState;

    // ========================================================================
    // === FOLDER LISTING ===
    // ========================================================================
    /// Absolute path of @p entry; for ".." the parent directory.
    [[nodiscard]] auto BuildFullPath(const BrowserEntry &entry) const -> std::string;
    auto LoadFolder(const std::string &dir) -> void; ///< LoadFolderAt() without a focus
    /// List @p dir, the cursor on the file @p focus if given. False, the shown listing unchanged, when @p focus has no
    /// row.
    [[nodiscard]] auto LoadFolderAt(const std::string &dir, std::string_view focus) -> bool;
    /// Relist currentFolder, the cursor on its row: after a delete the next entry, as in VDR's recordings menu.
    auto ReloadKeepingRow() -> void;

    // ========================================================================
    // === SELECTION ===
    // ========================================================================
    /// True on a row that kGreen starts from the beginning, as in VDR's recordings menu: a playlist, video or audio
    /// file.
    [[nodiscard]] auto CanRewindSelected() const -> bool;
    [[nodiscard]] auto GetSelectedEntry() const -> const BrowserEntry *; ///< Entry under the cursor; nullptr if empty
    /// Saved position of the video or audio file under the cursor in ms; 0 when it has none.
    [[nodiscard]] auto GetSelectedResumeMs() const -> int;
    /// Play the file under the cursor from PlaybackRequest::startPositionMs; osEnd once started, else the cause on the
    /// OSD.
    [[nodiscard]] auto PlaySelected(int startPositionMs) -> eOSState;
    /// Offer each button only on a row it works on and show the saved position of the file in the status line.
    auto RefreshRowHints() -> void;
    /// List the folder of the local file @p uri, the cursor on it. False, the listing unchanged, when it is unreachable
    /// or has no row.
    [[nodiscard]] auto ShowFile(const std::string &uri) -> bool;

    // ========================================================================
    // === DELETE ===
    // ========================================================================
    /// Confirm, then unlink the entry under the cursor, or hand a folder to a background thread. Works on currentFolder
    /// as pinned before the prompt; crosses no mount, follows no link.
    auto DeleteSelected() -> void;
    /// Entry under the cursor if it may be deleted, else nullptr: inside mediaRoot, never "..", no folder while
    /// mediaRoot is "/", nothing while a folder delete runs.
    [[nodiscard]] auto GetDeletableEntry() const -> const BrowserEntry *;
    /// Log and show why deleting @p fullPath failed, then relist.
    auto ReportDeleteFailure(const std::string &fullPath, const std::error_code &ec) -> void;

    // ========================================================================
    // === STATE ===
    // ========================================================================
    std::vector<MediaBookmark> bookmarks; ///< Snapshot from the open and after each delete
    std::string currentFolder;            ///< Directory being listed
    std::vector<BrowserEntry> entries;    ///< Rows, indexed as the menu items
    int helpKeys{-1};                     ///< Buttons on screen: bit 0 Delete, 1 Bookmarks, 2 Rewind (-1 = none yet)
    std::string mediaRoot;                ///< Canonical `--media-dir` (empty if unresolvable); Delete stays inside it
    int statusResumeMs{0};                ///< Position in the status line; 0 = none
};

/// Stop a running background folder delete and join it; the rest of its tree stays. Plugin Stop(), main thread.
auto ShutdownFolderDelete() -> void;

#endif // VDR_VAAPIVIDEO_MEDIAPLAYER_H
