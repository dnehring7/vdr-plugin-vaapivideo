// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file pip.h
 * @brief Picture in picture: a second live channel, without sound, in a corner of the screen.
 */

#ifndef VDR_VAAPIVIDEO_PIP_H
#define VDR_VAAPIVIDEO_PIP_H

#include "common.h"
#include "config.h"
#include "filter.h"

// C++ Standard Library
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/channels.h>
#include <vdr/i18n.h>
#include <vdr/remux.h>
#include <vdr/thread.h>
#pragma GCC diagnostic pop

class cPipReceiver;
class cVaapiDisplay;
struct VaapiContext;

// ============================================================================
// === TYPES ===
// ============================================================================

/// Outcome of a cVaapiPip control call.
enum class PipResult : uint8_t {
    Ok,        ///< Done
    NoChannel, ///< VDR does not know the channel
    NoDevice,  ///< The hardware is detached
    NoTuner,   ///< No tuner or CAM is free for the channel
    NoVideo,   ///< Radio channel
    NotOpen,   ///< The call needs an open window
    Replay,    ///< Not while a recording or the mediaplayer runs
};

/// Message for a PipResult: English for SVDRP, through tr() for the OSD.
[[nodiscard]] constexpr auto PipResultText(PipResult result) noexcept -> const char * {
    switch (result) {
        case PipResult::Ok:
            return "ok";
        case PipResult::NoChannel:
            return trNOOP("No such channel");
        case PipResult::NoDevice:
            return trNOOP("VAAPI device not ready");
        case PipResult::NoTuner:
            return trNOOP("No tuner is free for this channel");
        case PipResult::NoVideo:
            return trNOOP("This channel has no video");
        case PipResult::NotOpen:
            return trNOOP("Picture in picture is off");
        case PipResult::Replay:
            return trNOOP("Not possible during a replay");
    }
    return "?"; // unreachable; for -Wreturn-type
}

// ============================================================================
// === PICTURE IN PICTURE ===
// ============================================================================

/// The picture-in-picture window, with a tuner, a decoder and a pacing of its own. The display mode and the HDR state
/// follow the main picture alone.
///
/// Lives as long as the device; Attach() and Detach() follow the hardware. The control calls are safe from any thread.
class cVaapiPip : public cThread {
  public:
    cVaapiPip();                    ///< Closed and without hardware
    ~cVaapiPip() noexcept override; ///< Calls Detach()
    ///@{
    cVaapiPip(const cVaapiPip &) = delete; ///< Owns a thread and a tuner: no copies, no moves
    cVaapiPip(cVaapiPip &&) noexcept = delete;
    auto operator=(const cVaapiPip &) -> cVaapiPip & = delete;
    auto operator=(cVaapiPip &&) noexcept -> cVaapiPip & = delete;
    ///@}

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    /// Allow windows; both arguments are borrowed until Detach().
    auto Attach(cVaapiDisplay *displayArg, const VaapiContext *context) -> void;
    auto Detach() -> void; ///< Close the window and forget the hardware; idempotent
    /// Main-thread tick: closes the window, with a message, when VDR took the tuner away or no picture came.
    auto Poll() -> void;

    // ========================================================================
    // === WINDOW CONTROL ===
    // ========================================================================
    auto Close() -> void;                                      ///< Close the window and free the tuner
    [[nodiscard]] auto CycleCorner() -> PipResult;             ///< Move the window clockwise, until it closes
    [[nodiscard]] auto GetChannelLabel() const -> std::string; ///< Such as "5 RTL HD"; empty while closed
    [[nodiscard]] auto GetStatus() const -> std::string;       ///< State for SVDRP, in English
    /// Show the channel; a failure keeps the one in the window.
    [[nodiscard]] auto Open(const tChannelID &channelID) -> PipResult;
    auto ResetPosition() -> void; ///< Take the corner from the setup, after a change there
    /// Tune again when @p channel is the window's: VDR has new PIDs or CA data for it (channels lock held).
    auto Retune(const cChannel &channel) -> void;
    [[nodiscard]] auto Show() -> PipResult; ///< Make the window's channel the main one and close the window
    /// Next (1) or previous (-1) channel with video and a free tuner, from the window's or, while closed, the main one.
    [[nodiscard]] auto StepChannel(int direction) -> PipResult;
    [[nodiscard]] auto Swap() -> PipResult; ///< Exchange the window's channel with the main one
    /// Open the window with the main channel, or close it unless @p keepOpen.
    [[nodiscard]] auto Toggle(bool keepOpen = false) -> PipResult;

  protected:
    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action() -> void override; ///< Reads the receiver's TS packets until CloseLocked()

  private:
    // ========================================================================
    // === INTERNAL TYPES ===
    // ========================================================================
    /// What filterChain was built for; a difference rebuilds it.
    struct ChainFormat {
        uint32_t boxHeight{};                      ///< Height the picture is fitted into
        uint32_t boxWidth{};                       ///< Width the picture is fitted into
        StreamHdrKind hdrKind{StreamHdrKind::Sdr}; ///< Kind of the output
        bool hdrPassthrough{};                     ///< The source is of that kind too: no conversion
        bool interlaced{};                         ///< With deinterlacer; stays on once a picture needed it
        uint32_t outputParDen{1};                  ///< Pixel aspect ratio of the output, denominator
        uint32_t outputParNum{1};                  ///< Pixel aspect ratio of the output, numerator
        int pixelFormat{AV_PIX_FMT_NONE};          ///< Software format of the decoded picture
        int sarDen{};                              ///< Sample aspect ratio, denominator
        int sarNum{};                              ///< Sample aspect ratio, numerator
        int sourceHeight{};                        ///< Decoded height
        int sourceWidth{};                         ///< Decoded width
        const uint8_t *surfacePool{};              ///< The decoder's; the graph keeps a replaced one allocated

        [[nodiscard]] auto operator==(const ChainFormat &) const -> bool = default; ///< Equal formats share a chain
    };

    // ========================================================================
    // === WINDOW CONTROL ===
    // ========================================================================
    auto CloseLocked() -> void; ///< Close(), with controlMutex held
    /// Open() under controlMutex and the channels lock, but a failed tune closes the window. Null = unknown channel.
    [[nodiscard]] auto OpenLocked(const cChannel *channel) -> PipResult;

    // ========================================================================
    // === DECODE ===
    // ========================================================================
    // Pip thread only.
    auto CloseCodec() -> void;                             ///< Drop parser, codec and filter chain
    auto DecodePacket(const AVPacket *accessUnit) -> void; ///< Decode one access unit and show its pictures
    auto DecodePes(std::span<const uint8_t> data) -> void; ///< Feed one PES packet to the parser
    [[nodiscard]] auto OpenCodec(std::span<const uint8_t> payload) -> bool; ///< Open on a keyframe with its SPS
    /// Rebuild filterChain when its ChainFormat changed; false without a usable chain (vaDriverMutex held).
    [[nodiscard]] auto PrepareChain(AVFrame *frame) -> bool;
    auto ShowDecodedFrame() -> void; ///< Scale decodedFrame to the window and queue it

    // ========================================================================
    // === PACING ===
    // ========================================================================
    auto ContinuePts(AVFrame *frame) noexcept -> void; ///< Fill in a missing PTS and undo the 33-bit wrap
    /// Give @p frame its due time and hand it to the display shortly before.
    auto QueuePicture(std::unique_ptr<AVFrame, FreeAVFrame> frame, const FilterGraphToken &graphToken) -> void;

    // ========================================================================
    // === SYNCHRONIZATION ===
    // ========================================================================
    /// Serializes the control calls. Always after the channels lock, and never held over a main channel switch: VDR
    /// calls Poll() with its cControl mutex held, which such a switch waits for under the channels lock.
    mutable cMutex controlMutex;
    mutable cMutex descriptionMutex; ///< Guards videoDescription; a leaf

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited{true}; ///< False only while Action() runs; CloseLocked() waits for it
    std::atomic<bool> stopping{false}; ///< Tells Action() to exit
    cCondWait wakeup;                  ///< Ends a pacing wait in QueuePicture()

    // ========================================================================
    // === WINDOW CONTROL ===
    // ========================================================================
    // Under controlMutex, but for the atomics. The pip thread may read the pointers: they never change while it runs.
    tChannelID channelId;                                     ///< Channel in the window
    std::string channelLabel;                                 ///< See GetChannelLabel()
    cVaapiDisplay *display{};                                 ///< Borrowed; null while detached
    std::atomic<bool> hasPicture{false};                      ///< A picture was queued since OpenLocked()
    uint64_t openedMs{};                                      ///< cTimeMs::Now() of OpenLocked()
    std::atomic<PipPosition> position{PipPosition::TopRight}; ///< Corner of the window
    std::unique_ptr<cPipReceiver> receiver;                   ///< Null while closed
    const VaapiContext *vaapiContext{};                       ///< Borrowed; null while detached

    // ========================================================================
    // === DECODE ===
    // ========================================================================
    // Pip thread only, but for videoDescription.
    ChainFormat chainFormat;                                                   ///< Format of the latest build
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> codecCtx;              ///< Null until a keyframe came
    bool codecFailed{};                                                        ///< The codec does not open: no retry
    std::unique_ptr<AVFrame, FreeAVFrame> decodedFrame;                        ///< Decoder output
    cVideoFilterChain filterChain;                                             ///< Deinterlaces, scales and converts
    std::unique_ptr<AVPacket, FreeAVPacket> packet;                            ///< Borrows the parser's access unit
    std::unique_ptr<AVCodecParserContext, FreeAVCodecParserContext> parserCtx; ///< Splits the ES into access units
    std::vector<uint8_t> parserInput;                                          ///< Padded copy of the PES payload
    bool streamInterlaced{};                                                   ///< MPEG-2 sequence hint
    cTsToPes tsToPes;                                                          ///< Collects PES packets
    std::string videoDescription;                                              ///< Codec and size, for GetStatus()

    // ========================================================================
    // === PACING ===
    // ========================================================================
    // Pip thread only.
    int64_t anchorMs{};                ///< Time at which the picture with anchorPts is due
    int64_t anchorPts{AV_NOPTS_VALUE}; ///< PTS the due times count from
    int64_t lastPts{AV_NOPTS_VALUE};   ///< PTS of the previous decoded picture
};

#endif // VDR_VAAPIVIDEO_PIP_H
