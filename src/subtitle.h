// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file subtitle.h
 * @brief Subtitles: the mediaplayer's converter and the DVD subpicture decoder.
 *
 * cSubtitleConverter (mediaplayer): FFmpeg turns SubRip/ASS/mov_text into plain text (VDR core has no
 * text-subtitle decoder) and DVB, PGS and VobSub into palette bitmaps; a pacing thread then drives each
 * cue onto the OSD against the playback clock, like core's cDvbSubtitleConverter (whose PES/STC pipeline
 * this self-demuxing libav player cannot reuse).
 *
 * A separate thread because a cue must show/hide on the clock, not on packet arrival: Convert() only
 * decodes and queues, Action() owns all display timing. It draws on the core OSD
 * (NewOsd(OSD_LEVEL_SUBTITLES) + DrawText/DrawScaledBitmap), not a dedicated KMS plane: that reuses the
 * DVB rendering path and shares the single OSD plane the display scans out.
 *
 * Locking: Open/Close/Convert/Clear/Shutdown come from one thread at a time, the "demux thread" (the
 * player's thread; VDR's main thread before it starts and after it is joined). Action() is the SOLE
 * owner of the cOsd, so OSD access needs no lock; only the cue queue (cueMutex_) and the
 * hideRequested_ atomic cross threads.
 *
 * cVaapiSpuDecoder (dvd plugin): VDR's own DVD subpicture decoder, re-timed against the frame on screen.
 */

#ifndef VDR_VAAPIVIDEO_SUBTITLE_H
#define VDR_VAAPIVIDEO_SUBTITLE_H

#include "common.h"

// C++ Standard Library
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/dvbspu.h>
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

class cBitmap;
class cOsd;
class cVaapiDevice;

// ============================================================================
// === SUBTITLE CONVERTER CLASS ===
// ============================================================================

/// Threaded subtitle converter: decodes text (SubRip/ASS/mov_text) and bitmap (DVB/PGS/VobSub) cues and
/// paces them onto the OSD. One instance per player. The public API is demux-thread only and Action()
/// solely owns the cOsd (see the file header).
class cSubtitleConverter final : public cThread {
  public:
    /// Starts the pacing thread immediately (see the note above the definition); @p device is borrowed.
    explicit cSubtitleConverter(cVaapiDevice *device);
    ~cSubtitleConverter() noexcept override; ///< Calls Shutdown().
    ///@{
    /// Owns a thread and an OSD: no copies, no moves.
    cSubtitleConverter(const cSubtitleConverter &) = delete;
    cSubtitleConverter(cSubtitleConverter &&) noexcept = delete;
    auto operator=(const cSubtitleConverter &) -> cSubtitleConverter & = delete;
    auto operator=(cSubtitleConverter &&) noexcept -> cSubtitleConverter & = delete;
    ///@}

    // ========================================================================
    // === NESTED TYPES ===
    // ========================================================================
    /// A rendered line plus its color. Public only for the file-local markup parser in subtitle.cpp.
    /// Color is per line because broadcaster SRT/ASS can switch `<font color>` mid-cue.
    struct Line {
        bool hasColor{false};   ///< whether the cue specified a color at all
        uint32_t rgb{0xFFFFFF}; ///< 0xRRGGBB foreground, honored only when hasColor (else white)
        std::string text;       ///< line text, markup already stripped
    };

    // ========================================================================
    // === LIFECYCLE (demux thread) ===
    // ========================================================================
    /// Turn subtitles off entirely. Unlike Clear() it also frees the decoder: the stream is going away,
    /// so a later Open() rebuilds from scratch. Idempotent.
    auto Close() -> void;
    /// Point the converter at a subtitle stream, dropping the old decoder/cues/text. Returns false
    /// (caller leaves subtitles off) when the codec cannot be opened.
    [[nodiscard]] auto Open(const AVCodecParameters *codecpar) -> bool;
    /// Tear down: join Action() before freeing the OSD it solely owns, then drop the decoder/cues.
    /// Idempotent so the dtor and an explicit caller can both invoke it.
    auto Shutdown() -> void;

    // ========================================================================
    // === CUE INPUT (demux thread) ===
    // ========================================================================
    /// Discard queued cues + hide the overlay after a seek, but keep the decoder: same stream, only the
    /// old cue timings no longer match the new position.
    auto Clear() -> void;
    /// Decode one packet into cues and queue them. Never touches the screen (Action()'s job); runs inline
    /// on the demux thread because subtitle decode is cheap and sparse. No-op until Open().
    auto Convert(const AVPacket *packet) -> void;

  protected:
    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action() -> void override; ///< Pacing loop; clock-driven so cues land in sync, not at arrival time.

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// One bitmap region: a palette bitmap at a fixed spot on the canvas. shared_ptr so Action()'s Cue
    /// copy does not deep-copy the pixel buffer.
    struct BitmapRegion {
        std::shared_ptr<const cBitmap> bitmap; ///< VDR indexed bitmap (palette + pixels); read-only after decode
        int x{};                               ///< top-left X on the subtitle canvas (pre-scale)
        int y{};                               ///< top-left Y on the subtitle canvas (pre-scale)
    };

    /// A cue is either text (lines) or bitmap (regions) -- never both: a track is purely text or
    /// purely bitmap, so Action() picks the renderer by which vector is non-empty.
    struct Cue {
        int canvasH{};                     ///< subtitle display height (bitmap cues), for OSD scaling
        int canvasW{};                     ///< subtitle display width (bitmap cues), for OSD scaling
        int64_t end90k{};                  ///< 90 kHz window end
        std::vector<Line> lines;           ///< text path: the cue's text, one entry per source line
        std::vector<BitmapRegion> regions; ///< bitmap path: regions, empty for text cues
        uint64_t serial{};                 ///< monotonic queue id; dedups redraws even when two pages share a PTS
        int64_t start90k{};                ///< 90 kHz window start; Action() shows while start <= clock < end
    };

    // ========================================================================
    // === CUE RENDERING (Action thread) ===
    // ========================================================================
    auto HideCue() -> void; ///< Drop the OSD, releasing the shared plane for menus / the replay bar.
    /// Draw bitmap @p cue: scale the subtitle canvas to the OSD and blit each region via
    /// cOsd::DrawScaledBitmap (the core DVB path). Reuses the live OSD for a same-geometry page.
    /// Returns false on draw failure, like ShowTextCue.
    [[nodiscard]] auto ShowBitmapCue(const Cue &cue) -> bool;
    /// Draw text @p cue bottom-centered. Reuses the live OSD for a same-shape cue (no per-cue buffer
    /// alloc/free). Returns false on draw failure so Action() retries instead of dropping it.
    [[nodiscard]] auto ShowTextCue(const Cue &cue) -> bool;

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    mutable cMutex cueMutex_; ///< the only lock: guards cues_ across the demux <-> Action handoff

    // ========================================================================
    // === INPUT (demux thread) ===
    // ========================================================================
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> codecCtx_; ///< decoder; demux-thread only, hence unlocked
    std::deque<Cue> cues_;      ///< pending cues in ascending start order, for Action()'s scan
    cVaapiDevice *device_;      ///< borrowed (player outlives us): clock + OSD-size source
    uint64_t nextCueSerial_{1}; ///< next serial to hand out (never 0, which means "nothing shown"); demux-thread only

    // ========================================================================
    // === RENDERING (Action thread) ===
    // ========================================================================
    std::atomic<bool> hideRequested_{false}; ///< Close()/Clear() ask Action() to clear the screen on its own thread
    cOsd *osd_{};                            ///< live OSD; Action-thread only, hence unlocked
    ///@{
    /// Geometry of the live OSD (px): a same-shape successor cue reuses it (clear + redraw) instead of
    /// reallocating the dumb buffer + KMS framebuffer. Action-thread only, valid while osd_ != nullptr.
    /// osdLeft_ is 0 for text bands (full width); bitmap cues place the OSD at the scaled region
    /// bounding box, so reuse must match the left edge too.
    int osdAreaHeight_{};
    int osdAreaWidth_{};
    int osdLeft_{};
    int osdTop_{};
    ///@}
    uint64_t shownCueSerial_{}; ///< Cue::serial on screen now (0 = nothing); dedups redraws. Action-thread only.

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited_{true};    ///< Set by Action() before it returns; Shutdown() checks it after Cancel()
    std::atomic<bool> hasShutdown_{false}; ///< guards double teardown (dtor + an explicit Shutdown())
    std::atomic<bool> stopping_{false};    ///< Shutdown() tells Action() to exit
};

// ============================================================================
// === DVD SUBPICTURE DECODER ===
// ============================================================================

inline constexpr size_t SUBTITLE_SPU_CLUT_ENTRIES = 16; ///< DVD subpicture color lookup table size

/// VDR's DVD subpicture decoder (dvd plugin subtitles and menu buttons), timed against the frame on screen.
/// The player times subpictures by the packets it reads, which the decode buffer runs over a second ahead
/// of the display: every cue would show and hide that much early.
class cVaapiSpuDecoder final : public cDvbSpuDecoder {
  public:
    /// @p device is borrowed: it owns this decoder.
    explicit cVaapiSpuDecoder(cVaapiDevice &device) : device_(device) {}
    ~cVaapiSpuDecoder() noexcept override = default; ///< Nothing of its own to free.
    ///@{
    /// The device owns it and is referenced back: no copies, no moves.
    cVaapiSpuDecoder(const cVaapiSpuDecoder &) = delete;
    cVaapiSpuDecoder(cVaapiSpuDecoder &&) noexcept = delete;
    auto operator=(const cVaapiSpuDecoder &) -> cVaapiSpuDecoder & = delete;
    auto operator=(cVaapiSpuDecoder &&) noexcept -> cVaapiSpuDecoder & = delete;
    ///@}

    // ========================================================================
    // === cDvbSpuDecoder OVERRIDES ===
    // ========================================================================
    // No locking: the dvd player makes every call under its thread lock.
    /// Draws unless another OSD is open (VDR's audio or subtitle menu): VDR would log an error and hand out a
    /// dummy OSD, and drawing into that counts as visible, so the player's redraw after the menu would be skipped.
    auto Draw() -> void override;
    auto Empty() -> void override; ///< Also drops the queued subpictures (seek, new title).
    /// Queues the subpicture until the screen reaches @p pts. The base decoder holds a single one, so taking it
    /// at read time would drop a cue that is still waiting for the screen. Takes ownership of @p buf (new[]).
    auto processSPU(uint32_t pts, uint8_t *buf, bool AllowedShow) -> void override;
    /// Kept for the subpictures read from now on: a queued one must draw with the CLUT of its own read time.
    auto setPalette(uint32_t *pal) -> void override;
    /// @p pts is the player's read position, 0 its still-frame tick (no position). The base decoder runs
    /// commands up to GetScreenTime() instead.
    auto setTime(uint32_t pts) -> int override;

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    using Clut = std::array<uint32_t, SUBTITLE_SPU_CLUT_ENTRIES>; ///< A DVD color lookup table (YCrCb entries)

    /// Deleter for an SPU buffer: the player allocates it with new[], cDvbSpuDecoder frees it with delete[].
    struct FreeSpuBuffer {
        /// Release a subpicture buffer allocated by the DVD player.
        auto operator()(const uint8_t *buf) const noexcept -> void { delete[] buf; }
    };
    using SpuBuffer = std::unique_ptr<uint8_t, FreeSpuBuffer>; ///< Owns one DVD subpicture buffer.

    /// A subpicture read ahead of the screen, held until its display time.
    struct PendingSpu {
        bool allowedShow{true};   ///< Passed through to the base decoder
        std::optional<Clut> clut; ///< CLUT at read time; none before the player set one
        SpuBuffer data;           ///< Complete SPU as the player assembled it
        uint32_t pts{0};          ///< Display time of the subpicture
    };

    // ========================================================================
    // === SUBPICTURE TIMING ===
    // ========================================================================
    auto Advance() -> int;                                         ///< Installs due subpictures, runs their commands
    [[nodiscard]] auto GetScreenTime() -> std::optional<uint32_t>; ///< How far commands may run; none = not yet
    auto InstallDueSpus(uint32_t time) -> void; ///< Hands queued subpictures due by @p time to the base

    // ========================================================================
    // === STATE ===
    // ========================================================================
    cTimeMs clockMovedAt_{0};            ///< When lastClock_ last changed
    std::optional<Clut> clut_;           ///< CLUT at the player's read position
    cVaapiDevice &device_;               ///< Source of the presentation clock
    bool inBase_{false};                 ///< Inside a base-class call: its setTime()/Empty() are not the player's
    int64_t lastClock_{AV_NOPTS_VALUE};  ///< Presentation clock at the previous call; AV_NOPTS_VALUE = none
    std::deque<PendingSpu> pendingSpus_; ///< Read but not yet due, in stream order
    std::optional<uint32_t> readPts_;    ///< Player's read position (an SPU's PTS may be a genuine 0)
};

#endif // VDR_VAAPIVIDEO_SUBTITLE_H
