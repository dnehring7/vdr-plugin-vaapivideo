// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file hyperion.h
 * @brief Ambient light: the picture on screen sent to a Hyperion.ng server, or one of Hyperion's effects.
 */

#ifndef VDR_VAAPIVIDEO_HYPERION_H
#define VDR_VAAPIVIDEO_HYPERION_H

#include "common.h"
#include "config.h"

// C++ Standard Library
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// VAAPI
#include <va/va.h>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/thread.h>
#pragma GCC diagnostic pop

class cVaapiDisplay;

// ============================================================================
// === TEST PATTERNS ===
// ============================================================================

/// Edge bands are 1/N of the picture deep, more than Hyperion's LED areas (5-8 % by default).
inline constexpr int HYPERION_TEST_BAND_DIVISOR = 5;
/// The Position block is 1/N of the width long at the top and bottom: one or two of 30 to 60 LEDs.
inline constexpr int HYPERION_TEST_MARKER_COLUMNS = 32;
inline constexpr int HYPERION_TEST_MARKER_ROWS = 18; ///< 1/N of the height at the sides: the same length on 16:9
/// Steps of the Position block in one round.
inline constexpr int HYPERION_TEST_MARKER_STEPS = 2 * (HYPERION_TEST_MARKER_COLUMNS + HYPERION_TEST_MARKER_ROWS);

/// Test patterns, shown on the screen and the LEDs at once.
enum class HyperionTestPattern : uint8_t {
    Colors,   ///< Red, green, blue and white in turn: the LEDs' color order
    Edges,    ///< Each side in its own color: which side is which
    Position, ///< A white block runs clockwise along the edge: start, direction and count of the LEDs
    Delay,    ///< Black and white in turn: the LEDs' delay against the screen
};

inline constexpr int HYPERION_TEST_PATTERN_COUNT = 4; ///< Number of HyperionTestPattern values, for Up/Down

/// Colors (0xRRGGBB) of one pattern phase; the top and bottom bands take the corners.
struct HyperionTestPicture {
    uint32_t bottom; ///< Bottom band
    uint32_t center; ///< Inside the bands
    uint32_t left;   ///< Left band
    uint32_t marker; ///< Position block
    int markerStep;  ///< Step for HyperionTestMarkerRect(); -1 = no block
    uint32_t right;  ///< Right band
    uint32_t top;    ///< Top band
};

/// A rectangle in pixels; right and bottom are exclusive.
struct HyperionTestRect {
    int bottom; ///< Row below it
    int left;   ///< First column
    int right;  ///< Column right of it
    int top;    ///< First row
};

/// vaapiConfig.hyperionTest for @p phase of @p pattern; never 0, which stands for no test.
[[nodiscard]] constexpr auto HyperionTestCode(HyperionTestPattern pattern, unsigned phase) noexcept -> uint32_t {
    return (static_cast<uint32_t>(phase) << 8U) | (static_cast<uint32_t>(pattern) + 1U);
}

/// The Position block at @p step on a @p width x @p height picture, clockwise from the top left corner.
[[nodiscard]] constexpr auto HyperionTestMarkerRect(int step, int width, int height) noexcept -> HyperionTestRect {
    constexpr int kColumns = HYPERION_TEST_MARKER_COLUMNS;
    constexpr int kRows = HYPERION_TEST_MARKER_ROWS;
    // The sides are half as deep: about the same distance on 16:9, and still deeper than Hyperion's LED areas (5 %).
    const int depthX = width / (2 * HYPERION_TEST_BAND_DIVISOR);
    const int depthY = height / HYPERION_TEST_BAND_DIVISOR;
    const auto x = [width](int n) -> int { return n * width / kColumns; };
    const auto y = [height](int n) -> int { return n * height / kRows; };
    const int i = step % HYPERION_TEST_MARKER_STEPS;
    if (i < kColumns) { // top, left to right
        return {.bottom = depthY, .left = x(i), .right = x(i + 1), .top = 0};
    }
    if (i < kColumns + kRows) { // right, top to bottom
        const int row = i - kColumns;
        return {.bottom = y(row + 1), .left = width - depthX, .right = width, .top = y(row)};
    }
    if (i < (2 * kColumns) + kRows) { // bottom, right to left
        const int column = (2 * kColumns) + kRows - 1 - i;
        return {.bottom = height, .left = x(column), .right = x(column + 1), .top = height - depthY};
    }
    const int row = HYPERION_TEST_MARKER_STEPS - 1 - i; // left, bottom to top
    return {.bottom = y(row + 1), .left = 0, .right = depthX, .top = y(row)};
}

/// Phase length: a change of Delay must stand alone, and on a step of Position Hyperion's smoothing must settle.
[[nodiscard]] constexpr auto HyperionTestPhaseMs(HyperionTestPattern pattern) noexcept -> int {
    switch (pattern) {
        case HyperionTestPattern::Delay:
            return 1000;
        case HyperionTestPattern::Position:
            return 400;
        case HyperionTestPattern::Colors:
        case HyperionTestPattern::Edges:
            break;
    }
    return 2000;
}

/// Number of phases of @p pattern.
[[nodiscard]] constexpr auto HyperionTestPhases(HyperionTestPattern pattern) noexcept -> unsigned {
    switch (pattern) {
        case HyperionTestPattern::Colors:
            return 4;
        case HyperionTestPattern::Delay:
            return 2;
        case HyperionTestPattern::Position:
            return static_cast<unsigned>(HYPERION_TEST_MARKER_STEPS);
        case HyperionTestPattern::Edges:
            break;
    }
    return 1;
}

/// The picture of @p phase of @p pattern.
[[nodiscard]] constexpr auto HyperionTestPictureOf(HyperionTestPattern pattern, unsigned phase) noexcept
    -> HyperionTestPicture {
    constexpr uint32_t kBlack = 0x000000;
    constexpr uint32_t kWhite = 0xFFFFFF;
    const auto fill = [](uint32_t color) -> HyperionTestPicture {
        return {.bottom = color,
                .center = color,
                .left = color,
                .marker = color,
                .markerStep = -1,
                .right = color,
                .top = color};
    };
    switch (pattern) {
        case HyperionTestPattern::Colors: {
            constexpr std::array<uint32_t, 4> kColors{0xFF0000, 0x00FF00, 0x0000FF, kWhite};
            return fill(kColors.at(phase % kColors.size()));
        }
        case HyperionTestPattern::Edges: {
            HyperionTestPicture picture = fill(kBlack);
            picture.bottom = 0x0000FF;
            picture.left = 0xFFFF00;
            picture.right = 0x00FF00;
            picture.top = 0xFF0000;
            return picture;
        }
        case HyperionTestPattern::Position: {
            // The block always touches the edge, so Hyperion's black border detection finds no border.
            HyperionTestPicture picture = fill(kBlack);
            picture.marker = kWhite;
            picture.markerStep = static_cast<int>(phase % static_cast<unsigned>(HYPERION_TEST_MARKER_STEPS));
            return picture;
        }
        case HyperionTestPattern::Delay:
            return fill(phase % 2 == 0 ? kBlack : kWhite);
    }
    return fill(kBlack);
}

/// The picture a HyperionTestCode() stands for.
[[nodiscard]] constexpr auto HyperionTestPictureOf(uint32_t code) noexcept -> HyperionTestPicture {
    return HyperionTestPictureOf(static_cast<HyperionTestPattern>((code & 0xFFU) - 1U), code >> 8U);
}

// ============================================================================
// === HYPERION CLIENT ===
// ============================================================================

/// Sends the picture on screen, without the OSD, to a Hyperion.ng FlatBuffers server while vaapiConfig.hyperion is on.
/// HYPERION_RELEASE_MS without a current picture closes the connection, which hands the LEDs back to Hyperion's own
/// sources.
///
/// Effects (vaapiConfig.ambient) go over JSON-RPC, as FlatBuffers has no effect command, at the video's priority, so a
/// video image replaces a forgotten effect. A test pattern (vaapiConfig.hyperionTest) overrides both.
class cHyperionClient : public cThread {
  public:
    cHyperionClient(cVaapiDisplay *displayArg,
                    AVBufferRef *hwDeviceArg); ///< @p displayArg must outlive it; refs @p hwDeviceArg
    ~cHyperionClient() noexcept override;      ///< Calls Shutdown() unless done
    ///@{
    cHyperionClient(const cHyperionClient &) = delete; ///< Owns a thread, a connection, VA state: no copies, no moves
    cHyperionClient(cHyperionClient &&) noexcept = delete;
    auto operator=(const cHyperionClient &) -> cHyperionClient & = delete;
    auto operator=(cHyperionClient &&) noexcept -> cHyperionClient & = delete;
    ///@}

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    [[nodiscard]] auto Initialize() -> bool; ///< Start the sender thread; it idles while the setting is off
    /// Stop the thread and the effect, disconnect, release the VPP. Idempotent; the display must still be alive.
    auto Shutdown() -> void;

  protected:
    // ========================================================================
    // === cThread OVERRIDES ===
    // ========================================================================
    auto Action() -> void override; ///< Sender thread: sample the display, scale, convert, send

  private:
    // ========================================================================
    // === CONNECTION ===
    // ========================================================================
    [[nodiscard]] auto Connect() -> bool; ///< Connect to `server`, queue the registration; logs each new failure once
    /// Close the connection, which ends the priority in Hyperion. @p reason is logged; @p failed delays the retry.
    auto Disconnect(std::string_view reason, bool failed = false) -> void;
    /// Send @p packet and wait for its reply within HYPERION_IO_TIMEOUT_MS; false with the reason in @p failure.
    [[nodiscard]] auto ExchangePacket(std::span<const uint8_t> packet, std::string &failure) -> bool;
    auto PreparePackets() -> void; ///< Build registerPacket and imagePacket on first use
    /// Consume the received replies; with @p wait, also wait until @p deadlineMs for the request's answer, the one
    /// carrying HYPERION_PRIORITY. False with the reason in @p failure.
    [[nodiscard]] auto ReadReplies(bool wait, uint64_t deadlineMs, std::string &failure) -> bool;
    [[nodiscard]] auto SendImage() -> bool; ///< Register if needed, then send imagePacket; disconnects on failure

    // ========================================================================
    // === EFFECTS ===
    // ========================================================================
    // Over the JSON-RPC connection.
    auto DisconnectJson() -> void; ///< Close the JSON-RPC connection
    /// Run JSON-RPC @p body within HYPERION_JSON_TIMEOUT_MS; true with the answer in @p response. A kept connection
    /// that Hyperion closed is reopened once; waits watch @p abort.
    [[nodiscard]] auto ExchangeJson(std::string_view body, std::string &response, std::string &failure,
                                    const std::atomic<bool> &abort) -> bool;
    /// True when Hyperion closed the kept JSON-RPC connection, which is then closed here too.
    [[nodiscard]] auto IsJsonPeerClosed() -> bool;
    auto ListEffects() -> void; ///< Read Hyperion's effect names into vaapiConfig
    /// Log @p failure once until it changes, and delay the next request by HYPERION_RECONNECT_MS.
    auto ReportJsonFailure(std::string_view failure) -> void;
    auto RunEffect(const std::string &name, uint64_t nowMs) -> void; ///< Start effect @p name, or check it still runs
    /// Stop appliedEffect, if any; false with the reason in @p failure. Socket waits watch @p abort, the
    /// HYPERION_EFFECT_SETTLE_MS pauses do not.
    [[nodiscard]] auto StopEffect(const std::atomic<bool> &abort, std::string &failure) -> bool;

    // ========================================================================
    // === TEST PATTERNS ===
    // ========================================================================
    /// Send test pattern step @p code (HyperionTestCode()) when new, else repeat it like a still picture.
    auto RunTest(uint32_t code, uint64_t nowMs) -> void;

    // ========================================================================
    // === STATUS ===
    // ========================================================================
    /// Store a changed @p activity in vaapiConfig; @p problem counts only with HyperionActivity::Failing.
    auto PublishStatus(HyperionActivity activity, std::string_view problem = {}) -> void;

    // ========================================================================
    // === CAPTURE ===
    // ========================================================================
    /// Convert @p frame, a VAAPI surface shown with @p hdrKind, into imagePacket; a failure delays the next capture.
    [[nodiscard]] auto Capture(const AVFrame &frame, StreamHdrKind hdrKind) -> bool;
    /// Create the VPP context and its output surface; on failure the caller must call ReleaseScaler().
    [[nodiscard]] auto InitializeScaler() -> bool;
    auto ReleaseScaler() -> void; ///< Destroy the VPP context and surfaces, also partly created ones
    /// Log @p what and @p why once per run of failures, and delay the next capture by HYPERION_CAPTURE_RETRY_MS.
    auto ReportCaptureFailure(const char *what, const char *why) -> void;

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited{true}; ///< False only while Action() runs; Shutdown() waits for it
    std::atomic<bool> stopping{false}; ///< Tells Action() to exit; set once by Shutdown()
    cCondWait wakeup;                  ///< Paces Action(); Shutdown() signals it

    // ========================================================================
    // === CONNECTION ===
    // ========================================================================
    std::string connectFailure;          ///< Last logged connect failure: retries log it once
    std::vector<uint8_t> imagePacket;    ///< Framed Image request; its RGB24 pixels are rewritten in place
    size_t imagePixelOffset{};           ///< Where the pixels start in imagePacket
    uint64_t imageSerial{};              ///< Display commit serial of the picture in imagePacket; 0 = none
    uint64_t imagesSent{};               ///< Pictures sent and answered (Shutdown() log)
    bool imageUnsent{};                  ///< imagePacket holds a picture not sent yet
    uint64_t lastSendMs{};               ///< Time of the latest image sent; 0 = none on this connection
    std::vector<uint8_t> registerPacket; ///< Framed Register request, built with imagePacket
    bool registerPending{};              ///< Register before the next image (new connection, or Hyperion asked)
    uint64_t repeatsSent{};              ///< Keepalive repeats answered (Shutdown() log)
    std::vector<uint8_t> replyBuffer;    ///< Reply bytes not yet consumed
    uint64_t retryDueMs{};               ///< No connect attempt before this cTimeMs::Now()
    std::string server;                  ///< Copy of vaapiConfig's Hyperion server
    int socketFd{-1};                    ///< TCP connection to Hyperion; -1 = none

    // ========================================================================
    // === EFFECTS ===
    // ========================================================================
    std::string appliedEffect;    ///< Effect started and not cleared since; empty = none
    bool effectLost{};            ///< appliedEffect may be gone (Hyperion left, or does not list it): start it again
    std::string effectRefused;    ///< Refused effect (logged): not started again until the pick changes
    bool effectsListed{};         ///< Effect names requested once; again only when a menu or AMBI asks
    uint64_t effectStartDueMs{};  ///< No effect start before this: Hyperion must first drop the video priority
    int effectStarts{};           ///< Starts that did not stay on; HYPERION_EFFECT_START_LIMIT ends the retries
    uint64_t effectVerifyDueMs{}; ///< When to check that appliedEffect runs; 0 = checked
    std::string jsonFailure;      ///< Last logged JSON-RPC failure: retries log it once
    int jsonFd{-1};               ///< Kept HTTP connection to Hyperion's web server; -1 = none
    uint64_t jsonRetryDueMs{};    ///< No JSON-RPC request before this cTimeMs::Now()

    // ========================================================================
    // === TEST PATTERNS ===
    // ========================================================================
    uint32_t testShown{}; ///< HyperionTestCode() in imagePacket; 0 = none

    // ========================================================================
    // === STATUS ===
    // ========================================================================
    std::string effectProblem; ///< Why the picked effect does not run; cleared when it starts
    HyperionStatus published;  ///< The status last stored in vaapiConfig
    std::string videoProblem;  ///< Why pictures do not reach Hyperion; cleared once one does

    // ========================================================================
    // === CAPTURE ===
    // ========================================================================
    bool captureFailing{};        ///< A capture failure is logged; reset by a success
    uint64_t captureRetryDueMs{}; ///< No capture, nor surface reference, before this cTimeMs::Now()
    cVaapiDisplay *display;       ///< Borrowed; outlives this object
    std::unique_ptr<AVFrame, FreeAVFrame> downloadFrame;       ///< scaledFrame copied to system memory
    std::unique_ptr<AVBufferRef, FreeAVBufferRef> framesRef;   ///< Pool of the VPP output surface
    std::unique_ptr<AVBufferRef, FreeAVBufferRef> hwDeviceRef; ///< Own reference of the VAAPI device
    std::unique_ptr<AVFrame, FreeAVFrame> scaledFrame;         ///< VPP output: the small NV12 surface
    VAConfigID vaConfig{VA_INVALID_ID};                        ///< VideoProc config of vaContext
    VAContextID vaContext{VA_INVALID_ID};                      ///< VPP context rendering into scaledFrame
    VADisplay vaDisplay{};                                     ///< The device's VADisplay (from framesRef)
};

#endif // VDR_VAAPIVIDEO_HYPERION_H
