// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file subtitle.h
 * @brief Subtitles: the mediaplayer's converter and the DVD subpicture decoder.
 *
 * cSubtitleConverter (mediaplayer): FFmpeg decodes text, for which VDR core has no decoder, and DVB, PGS and VobSub
 * bitmaps. A thread of its own then shows each cue on the OSD against the playback clock, not at packet arrival. It
 * draws on the core OSD, not on a dedicated KMS plane, and so shares the single OSD plane that the display scans out.
 *
 * Locking: Open(), Close(), Convert(), Clear() and Shutdown() come from one thread at a time, the "demux thread" (the
 * player's thread; VDR's main thread before it starts and after it is joined). Only Action() touches the cOsd until
 * Shutdown() has joined it, so OSD access needs no lock; only the cue queue (cueMutex) and hidePending cross threads.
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
// === SUBTITLE CONVERTER ===
// ============================================================================

/// Decodes text (SubRip/ASS/mov_text) and bitmap (DVB/PGS/VobSub) cues and paces them onto the OSD. One instance per
/// player; the public API is demux-thread only (see the file header).
class cSubtitleConverter final : public cThread {
  public:
    /// Starts the pacing thread, so the first cue already meets the clock; @p deviceArg is borrowed.
    explicit cSubtitleConverter(cVaapiDevice *deviceArg);
    ~cSubtitleConverter() noexcept override; ///< Calls Shutdown()
    ///@{
    cSubtitleConverter(const cSubtitleConverter &) = delete; ///< Owns a thread and an OSD: no copies, no moves
    cSubtitleConverter(cSubtitleConverter &&) noexcept = delete;
    auto operator=(const cSubtitleConverter &) -> cSubtitleConverter & = delete;
    auto operator=(cSubtitleConverter &&) noexcept -> cSubtitleConverter & = delete;
    ///@}

    // ========================================================================
    // === NESTED TYPES ===
    // ========================================================================
    /// A text line and its color, as broadcasters switch `<font color>` within a cue. Public only for the markup parser
    /// in subtitle.cpp.
    struct Line {
        bool hasColor{false};   ///< The cue sets a color
        uint32_t rgb{0xFFFFFF}; ///< 0xRRGGBB, used only with hasColor (else white)
        std::string text;       ///< Text without markup
    };

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    // Called on the demux thread.
    /// Turn subtitles off: like Clear(), but also frees the decoder. Idempotent.
    auto Close() -> void;
    /// Switch to the stream of @p codecpar, dropping the old decoder and cues; false when its codec cannot be opened.
    [[nodiscard]] auto Open(const AVCodecParameters *codecpar) -> bool;
    /// Join Action(), then free the OSD, the decoder and the cues. Idempotent.
    auto Shutdown() -> void;

    // ========================================================================
    // === CUE INPUT ===
    // ========================================================================
    // Called on the demux thread.
    /// After a seek: drop the queued cues and hide the overlay, but keep the decoder of the unchanged stream.
    auto Clear() -> void;
    /// Decode @p packet into a cue and queue it for Action(). Runs inline on the demux thread, as subtitle decode is
    /// cheap and sparse. No-op until Open().
    auto Convert(const AVPacket *packet) -> void;

  protected:
    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action() -> void override; ///< Pacing loop: shows and hides cues by the clock

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// A palette bitmap at a fixed spot on the subtitle canvas; shared, so copying a Cue does not copy the pixels.
    struct BitmapRegion {
        std::shared_ptr<const cBitmap> bitmap; ///< Palette and pixels; read-only after decode
        int x{};                               ///< Left edge on the canvas, before scaling
        int y{};                               ///< Top edge on the canvas, before scaling
    };

    /// A cue: text (lines) or bitmap (regions), never both, as a track is purely one or the other.
    struct Cue {
        int canvasHeight{};                ///< Canvas height (bitmap cue), for OSD scaling
        int canvasWidth{};                 ///< Canvas width (bitmap cue), for OSD scaling
        int64_t end90k{};                  ///< Window end, exclusive (90 kHz)
        std::vector<Line> lines;           ///< Text cue: one entry per source line
        std::vector<BitmapRegion> regions; ///< Bitmap cue: its regions
        uint64_t serial{};                 ///< Queue id: avoids redraws even when two pages share a PTS
        int64_t start90k{};                ///< Window start, inclusive (90 kHz)
    };

    // ========================================================================
    // === CUE RENDERING ===
    // ========================================================================
    // On the converter thread, from Action(); HideCue() also from Shutdown().
    auto HideCue() -> void; ///< Drop the OSD, releasing the shared plane for menus / the replay bar
    /// Draw bitmap @p cue, its canvas scaled to the OSD, reusing a live OSD of the same geometry. False on a draw
    /// failure, so that Action() retries.
    [[nodiscard]] auto ShowBitmapCue(const Cue &cue) -> bool;
    /// Draw text @p cue bottom-centered, with the same reuse and result as ShowBitmapCue().
    [[nodiscard]] auto ShowTextCue(const Cue &cue) -> bool;

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    mutable cMutex cueMutex; ///< The only lock: guards cues between the demux thread and Action()

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited{true};    ///< Set by Action() before it returns; Shutdown() checks it after Cancel()
    std::atomic<bool> hasShutdown{false}; ///< Makes Shutdown() idempotent
    std::atomic<bool> stopping{false};    ///< Shutdown() tells Action() to exit

    // ========================================================================
    // === CUE INPUT ===
    // ========================================================================
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> codecCtx; ///< Decoder; demux-thread only, hence unlocked
    std::deque<Cue> cues;                                         ///< Pending cues in ascending start order
    cVaapiDevice *device;                                         ///< Borrowed; source of the clock and the OSD size
    uint64_t nextCueSerial{1}; ///< Next Cue::serial, never 0 (nothing shown); demux-thread only

    // ========================================================================
    // === CUE RENDERING ===
    // ========================================================================
    std::atomic<bool> hidePending{false}; ///< Close() and Clear() ask Action() to call HideCue()
    cOsd *osd{};                          ///< Live OSD; Action-thread only, hence unlocked
    /// Geometry of the live OSD in pixels, valid while osd != nullptr: a cue of the same shape reuses the OSD instead
    /// of reallocating the dumb buffer and KMS framebuffer. osdLeft is 0 for text, which takes the full width.
    /// Action-thread only.
    ///@{
    int osdAreaHeight{};
    int osdAreaWidth{};
    int osdLeft{};
    int osdTop{};
    ///@}
    uint64_t shownCueSerial{}; ///< Cue::serial on screen; 0 = nothing. Action-thread only.
};

// ============================================================================
// === DVD SUBPICTURE DECODER ===
// ============================================================================

inline constexpr size_t SUBTITLE_SPU_CLUT_ENTRIES = 16; ///< DVD subpicture color lookup table size

/// VDR's DVD subpicture decoder (dvd plugin subtitles and menu buttons), timed against the frame on screen: the player
/// goes by the packets it reads, over a second ahead of the display.
class cVaapiSpuDecoder final : public cDvbSpuDecoder {
  public:
    /// @p deviceArg is borrowed: it owns this decoder.
    explicit cVaapiSpuDecoder(cVaapiDevice &deviceArg) : device(deviceArg) {}
    ~cVaapiSpuDecoder() noexcept override = default; ///< Nothing of its own to free
    ///@{
    cVaapiSpuDecoder(const cVaapiSpuDecoder &) = delete; ///< Owned by the device, referenced back: no copies, no moves
    cVaapiSpuDecoder(cVaapiSpuDecoder &&) noexcept = delete;
    auto operator=(const cVaapiSpuDecoder &) -> cVaapiSpuDecoder & = delete;
    auto operator=(cVaapiSpuDecoder &&) noexcept -> cVaapiSpuDecoder & = delete;
    ///@}

    // ========================================================================
    // === cDvbSpuDecoder OVERRIDES ===
    // ========================================================================
    // No locking: the dvd player makes every call under its thread lock.
    /// Draws unless another OSD is open, such as VDR's audio menu: the base would get a dummy OSD from VDR, count as
    /// visible and skip the redraw after the menu.
    auto Draw() -> void override;
    auto Empty() -> void override; ///< Also drops the queued subpictures (seek, new title)
    /// Queues the subpicture until the screen reaches @p pts, as the base holds a single one and would drop a cue still
    /// waiting. Takes ownership of @p buffer (new[]).
    auto processSPU(uint32_t pts, uint8_t *buffer, bool AllowedShow) -> void override;
    /// Kept for the subpictures read from now on, as a queued one must draw with the CLUT of its own read time.
    auto setPalette(uint32_t *paletteArg) -> void override;
    /// Runs commands up to GetScreenTime(), not up to @p pts, the player's read position (0 on its still-frame tick).
    auto setTime(uint32_t pts) -> int override;

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    using Clut = std::array<uint32_t, SUBTITLE_SPU_CLUT_ENTRIES>; ///< A DVD color lookup table (YCrCb entries)

    /// Deleter for a subpicture buffer, which the player allocates with new[].
    struct FreeSpuBuffer {
        /// Frees @p buffer.
        auto operator()(const uint8_t *buffer) const noexcept -> void { delete[] buffer; }
    };

    using SpuBuffer = std::unique_ptr<uint8_t, FreeSpuBuffer>; ///< Owns one DVD subpicture buffer

    /// A subpicture read ahead of the screen, held until its display time.
    struct PendingSpu {
        bool allowedShow{true};   ///< Passed through to the base decoder
        std::optional<Clut> clut; ///< CLUT at read time; none before the player set one
        SpuBuffer data;           ///< The complete subpicture
        uint32_t pts{0};          ///< Display time of the subpicture
    };

    // ========================================================================
    // === SUBPICTURE TIMING ===
    // ========================================================================
    auto Advance() -> int;                                         ///< Installs due subpictures, runs their commands
    [[nodiscard]] auto GetScreenTime() -> std::optional<uint32_t>; ///< How far commands may run; none = not yet
    auto InstallDueSpus(uint32_t screenPts) -> void; ///< Hands queued subpictures due by @p screenPts to the base

    // ========================================================================
    // === STATE ===
    // ========================================================================
    cTimeMs clockStallTimer{0};         ///< When lastClock last changed
    std::optional<Clut> clut;           ///< CLUT at the player's read position
    cVaapiDevice &device;               ///< Source of the presentation clock
    bool inBase{false};                 ///< Inside a base-class call, whose setTime()/Empty() are not the player's
    int64_t lastClock{AV_NOPTS_VALUE};  ///< Presentation clock at the previous call; AV_NOPTS_VALUE = none
    std::deque<PendingSpu> pendingSpus; ///< Read but not yet due, in stream order
    std::optional<uint32_t> readPts;    ///< Player's read position (0 may be a genuine PTS)
};

#endif // VDR_VAAPIVIDEO_SUBTITLE_H
