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
// === CONSTANTS ===
// ============================================================================

/// 25 images per second: Hyperion's smoothing updates the LEDs at 25 Hz by default, so more are never shown.
inline constexpr int HYPERION_FRAME_INTERVAL_MS = 40;
///@{
/// Image sent to Hyperion, 16:9. Hyperion snaps LED areas and the black border to whole pixels: 128x72 put the edge
/// LEDs of a letterboxed film up to two rows off, and more than 256x144 only costs Hyperion CPU and bandwidth.
inline constexpr int HYPERION_IMAGE_HEIGHT = 144;
inline constexpr int HYPERION_IMAGE_WIDTH = 256;
///@}

// ============================================================================
// === TEST PATTERNS ===
// ============================================================================

/// Test patterns, shown on the screen and the LEDs at once (ambient light menu).
enum class HyperionTestPattern : uint8_t {
    Colors,   ///< Red, green, blue and white in turn: the LEDs' color order
    Edges,    ///< Top red, right green, bottom blue, left yellow: which side is which
    Position, ///< A white block runs clockwise along the edge: the LEDs' start, direction and count per side
    Delay,    ///< Black and white in turn: the LEDs' delay against the screen
};

/// One pattern phase in colors (0xRRGGBB): edge bands, where the top and bottom bands take the corners, the area
/// inside them, and a block over the bands.
struct HyperionTestPicture {
    uint32_t bottom; ///< Bottom band
    uint32_t center; ///< Inside the bands
    uint32_t left;   ///< Left band
    uint32_t marker; ///< The block
    int markerStep;  ///< Position of the block, see HyperionTestMarkerRect(); -1 = none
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

/// Edge bands are 1/N of the picture deep, deeper than Hyperion's LED areas (5-8 % by default): each LED sees one
/// color.
inline constexpr int HYPERION_TEST_BAND_DIVISOR = 5;
/// The Position block is 1/N of the width along the top and bottom and 1/M of the height along the sides: the same
/// on a 16:9 screen, and one or two LEDs with 30 to 60 LEDs along the long side.
inline constexpr int HYPERION_TEST_MARKER_COLUMNS = 32;
inline constexpr int HYPERION_TEST_MARKER_ROWS = 18; ///< See HYPERION_TEST_MARKER_COLUMNS.
/// Steps of the Position block in one round.
inline constexpr int HYPERION_TEST_MARKER_STEPS = 2 * (HYPERION_TEST_MARKER_COLUMNS + HYPERION_TEST_MARKER_ROWS);
inline constexpr int HYPERION_TEST_PATTERN_COUNT = 4; ///< Number of HyperionTestPattern values, for Up/Down

/// vaapiConfig.hyperionTest for @p phase of @p pattern; never 0, which stands for no test.
[[nodiscard]] constexpr auto HyperionTestCode(HyperionTestPattern pattern, unsigned phase) noexcept -> uint32_t {
    return (static_cast<uint32_t>(phase) << 8U) | (static_cast<uint32_t>(pattern) + 1U);
}

/// The Position block at @p step on a @p width x @p height picture: it runs clockwise from the top left corner, one
/// column or row per step.
[[nodiscard]] constexpr auto HyperionTestMarkerRect(int step, int width, int height) noexcept -> HyperionTestRect {
    constexpr int kColumns = HYPERION_TEST_MARKER_COLUMNS;
    constexpr int kRows = HYPERION_TEST_MARKER_ROWS;
    // As deep as the edge bands at the top and bottom, half that at the sides: about as far into a 16:9 picture, and
    // still deeper than Hyperion's LED areas there (5 % by default).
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

/// Phase length: 1 s for Delay, so each change stands alone; 0.4 s for Position, so Hyperion's smoothing settles on
/// each step; 2 s otherwise.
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

/// Number of phases @p pattern cycles through.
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
            // On black: the block always touches the edge, so Hyperion's black border detection, which looks inward
            // from the edges, finds no border.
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
[[nodiscard]] constexpr auto HyperionTestPictureOfCode(uint32_t code) noexcept -> HyperionTestPicture {
    return HyperionTestPictureOf(static_cast<HyperionTestPattern>((code & 0xFFU) - 1U), code >> 8U);
}

// ============================================================================
// === HYPERION CLIENT ===
// ============================================================================

/// Sends the picture on screen to a Hyperion.ng FlatBuffers server while vaapiConfig.hyperion is on: the VPP scales
/// the displayed surface down, the CPU averages it to RGB24. Reading the display covers live TV, recordings, the
/// mediaplayer and the dvd plugin, without the OSD. Three seconds without a current picture close the connection,
/// which hands the LEDs back to Hyperion's own sources.
///
/// Effects (vaapiConfig.ambient) go over Hyperion's JSON-RPC, as FlatBuffers has no effect command, at the video's
/// priority, so a video image replaces a forgotten effect. A test pattern (vaapiConfig.hyperionTest) overrides both.
class cHyperionClient : public cThread {
  public:
    /// @p display must outlive this object; @p hwDevice is referenced.
    cHyperionClient(cVaapiDisplay *display, AVBufferRef *hwDevice);
    ~cHyperionClient() noexcept override; ///< Calls Shutdown() unless done.
    ///@{
    /// Owns a thread, its connection and VA state: no copies, no moves.
    cHyperionClient(const cHyperionClient &) = delete;
    cHyperionClient(cHyperionClient &&) noexcept = delete;
    auto operator=(const cHyperionClient &) -> cHyperionClient & = delete;
    auto operator=(cHyperionClient &&) noexcept -> cHyperionClient & = delete;
    ///@}

    // ========================================================================
    // === LIFECYCLE ===
    // ========================================================================
    /// Start the sender thread; it idles while the setting is off.
    [[nodiscard]] auto Initialize() -> bool;
    /// Stop the thread, then disconnect, stop our effect, release the VPP and log the counters. Idempotent; the
    /// display must still be alive.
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
    /// Connect to `server` and queue the registration; a failure is logged once until it changes.
    [[nodiscard]] auto Connect() -> bool;
    /// Close the connection; Hyperion drops our priority with it. A @p failure is logged and delays the retry.
    auto Disconnect(std::string_view failure = {}) -> void;
    /// Send @p packet and wait for its reply, together within HYPERION_IO_TIMEOUT_MS; false with the reason in
    /// @p failure.
    [[nodiscard]] auto Exchange(std::span<const uint8_t> packet, std::string &failure) -> bool;
    /// Build the Register and Image requests on first use: a client idling with the setting off needs none.
    auto PreparePackets() -> void;
    /// Consume the replies received so far; with @p wait, also wait until @p deadlineMs for the answer to our
    /// request, the one carrying our priority. False with the reason in @p failure.
    [[nodiscard]] auto ReadReplies(bool wait, uint64_t deadlineMs, std::string &failure) -> bool;
    /// Register if needed, then send the image packet. Disconnects on failure; true once the image is answered.
    [[nodiscard]] auto SendImage() -> bool;

    // ========================================================================
    // === EFFECTS (JSON-RPC) ===
    // ========================================================================
    /// Close the JSON-RPC connection.
    auto JsonDisconnect() -> void;
    /// True, and closed here too, when Hyperion has closed the kept JSON-RPC connection: it stopped, or its web
    /// server did.
    [[nodiscard]] auto JsonPeerClosed() -> bool;
    /// Run JSON-RPC @p body over the kept web-server connection within HYPERION_JSON_TIMEOUT_MS; true with the
    /// answer in @p response. A kept connection Hyperion closed meanwhile is reopened once; waits watch @p abort.
    [[nodiscard]] auto JsonRequest(std::string_view body, std::string &response, std::string &failure,
                                   const std::atomic<bool> &abort) -> bool;
    /// Read Hyperion's effect names into vaapiConfig.
    auto ListEffects() -> void;
    /// Log a JSON-RPC failure once until it changes, and hold back the next request for HYPERION_RECONNECT_MS.
    auto ReportJsonFailure(std::string_view failure) -> void;
    /// Start the effect @p name, or check that it still runs.
    auto RunEffect(const std::string &name, uint64_t now) -> void;
    /// Stop the effect we started, if any; false with the reason in @p failure. Socket waits watch @p abort, the
    /// HYPERION_EFFECT_SETTLE_MS pauses between end checks do not.
    [[nodiscard]] auto StopEffect(const std::atomic<bool> &abort, std::string &failure) -> bool;

    // ========================================================================
    // === TEST PATTERNS AND STATUS ===
    // ========================================================================
    /// Store @p activity, with @p problem when it is HyperionActivity::Failing, in vaapiConfig if it changed.
    auto PublishStatus(HyperionActivity activity, std::string_view problem = {}) -> void;
    /// Send the test pattern step @p code (a HyperionTestCode()) when it is new, else repeat it like a still picture.
    auto RunTest(uint32_t code, uint64_t now) -> void;

    // ========================================================================
    // === CAPTURE ===
    // ========================================================================
    /// Scale and convert @p frame, a VAAPI surface shown with @p hdrKind, into the image packet; a failure delays the
    /// next capture.
    [[nodiscard]] auto Capture(const AVFrame &frame, StreamHdrKind hdrKind) -> bool;
    /// Create the VPP context and its output surface. False when the driver refuses; the caller releases the rest.
    [[nodiscard]] auto InitScaler() -> bool;
    /// Destroy the VPP context and surfaces; on the thread after a failed InitScaler(), else from Shutdown().
    auto ReleaseScaler() -> void;
    /// Log @p what: @p why once per run of failures, and hold back the next capture for HYPERION_CAPTURE_RETRY_MS.
    auto ReportCaptureFailure(const char *what, const char *why) -> void;

    // ========================================================================
    // === CONNECTION ===
    // ========================================================================
    std::string connectFailure;          ///< Last logged connect failure, so a retry loop logs it once
    std::vector<uint8_t> imagePacket;    ///< Framed Image request; its RGB24 pixels are rewritten in place
    size_t imagePixelOffset{};           ///< Where the pixels start in imagePacket
    uint64_t imageSerial{};              ///< Display commit serial of the picture in imagePacket; 0 = none
    uint64_t imagesSent{};               ///< Pictures sent and answered (Shutdown() log)
    bool imageUnsent{};                  ///< imagePacket holds a picture not sent yet
    uint64_t lastSendMs{};               ///< cTimeMs::Now() of the latest image sent; 0 = none on this connection
    bool needRegister{};                 ///< Register before the next image (new connection, or Hyperion asked)
    std::vector<uint8_t> registerPacket; ///< Framed Register request, built with imagePacket
    uint64_t repeatsSent{};        ///< Unchanged pictures sent again to keep the connection, answered (Shutdown() log)
    uint64_t retryDueMs{};         ///< No connect attempt before this cTimeMs::Now()
    std::vector<uint8_t> rxBuffer; ///< Reply bytes not yet consumed
    std::string server;            ///< vaapiConfig's Hyperion server as last read by Action()
    int sock{-1};                  ///< TCP connection to Hyperion; -1 = none

    // ========================================================================
    // === EFFECTS (JSON-RPC) ===
    // ========================================================================
    std::string appliedEffect;    ///< Effect we started at our priority and have not cleared since; empty = none
    bool effectLost{};            ///< appliedEffect may be gone (Hyperion left, or does not list it): start it again
    std::string effectRefused;    ///< Effect Hyperion refused (logged): not asked for again until the pick changes
    bool effectsListed{};         ///< Effect names asked of this server; again only when a menu or AMBI wants them
    uint64_t effectStartDueMs{};  ///< No effect start before this: Hyperion first drops the video priority we left
    int effectStarts{};           ///< Starts of the asked effect that did not stay on; stops retrying at a limit
    uint64_t effectVerifyDueMs{}; ///< When to check that appliedEffect really runs; 0 = checked
    std::string jsonFailure;      ///< Last logged JSON-RPC failure, so a retry loop logs it once
    uint64_t jsonRetryDueMs{};    ///< No JSON-RPC request before this cTimeMs::Now()
    int jsonSock{-1};             ///< Kept HTTP connection to Hyperion's web server; -1 = none

    // ========================================================================
    // === TEST PATTERNS AND STATUS ===
    // ========================================================================
    std::string effectProblem; ///< Why the picked effect does not run (as logged); cleared when it starts
    HyperionStatus published;  ///< The status last stored in vaapiConfig
    uint32_t testShown{};      ///< HyperionTestCode() in imagePacket; 0 = none
    std::string videoProblem;  ///< Why pictures do not reach Hyperion (as logged); cleared once one does

    // ========================================================================
    // === CAPTURE ===
    // ========================================================================
    bool captureFailing{};        ///< A capture failed and was logged; reset by a success
    uint64_t captureRetryDueMs{}; ///< No capture, nor surface reference, before this cTimeMs::Now()
    cVaapiDisplay *display;       ///< Borrowed; outlives this object
    std::unique_ptr<AVFrame, FreeAVFrame> downloadFrame;     ///< scaledFrame copied to system memory
    std::unique_ptr<AVBufferRef, FreeAVBufferRef> framesRef; ///< Pool of the VPP output surface
    std::unique_ptr<AVBufferRef, FreeAVBufferRef> hwDevice;  ///< Own reference of the VAAPI device
    std::unique_ptr<AVFrame, FreeAVFrame> scaledFrame;       ///< VPP output: the small NV12 surface
    VAConfigID vaConfig{VA_INVALID_ID};                      ///< VideoProc config of vaContext
    VAContextID vaContext{VA_INVALID_ID};                    ///< VPP context rendering into scaledFrame
    VADisplay vaDisplay{};                                   ///< The device's VADisplay (from framesRef)

    // ========================================================================
    // === THREAD CONTROL ===
    // ========================================================================
    std::atomic<bool> hasExited{true}; ///< False only while Action() runs; Shutdown() waits for it
    std::atomic<bool> stopping{false}; ///< Tells Action() to exit; set once by Shutdown()
    cCondWait wakeup;                  ///< Paces Action(); Shutdown() signals it
};

#endif // VDR_VAAPIVIDEO_HYPERION_H
