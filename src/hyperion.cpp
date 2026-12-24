// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file hyperion.cpp
 * @brief Hyperion.ng FlatBuffers client: the displayed surface, GPU-scaled, sent as RGB24 over TCP.
 *
 * Hyperion's FlatBuffers server takes requests framed by a 4-byte big-endian length and answers each with a Reply.
 * The requests are encoded by hand from hyperion_request.fbs, so no FlatBuffers library is needed. RGB24, not NV12:
 * Hyperion converts NV12 with a fixed BT.601 matrix, which shifts BT.709 and BT.2020 hues, and every hyperion.ng and
 * HyperHDR release takes RGB24.
 */

#include "hyperion.h"
#include "common.h"
#include "config.h"
#include "display.h"

// POSIX
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavutil/buffer.h>
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_vaapi.h>
#include <libavutil/pixfmt.h>
}
#pragma GCC diagnostic pop

// VAAPI
#include <va/va.h>
#include <va/va_vpp.h>

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

// --- Sender thread ---
constexpr int HYPERION_AMBIENT_POLL_MS = 200; ///< Pace of the client while nothing or an effect is picked
/// 25 images per second: Hyperion's smoothing updates the LEDs at 25 Hz by default, so more are never shown.
constexpr int HYPERION_FRAME_INTERVAL_MS = 40;
constexpr int HYPERION_IDLE_POLL_MS = 1000; ///< How often a switched-off client looks at the setting
/// Shutdown() logs once when the thread takes this long to end (a DNS lookup or a VA call holds it).
constexpr uint64_t HYPERION_SLOW_STOP_MS = 1000;
constexpr uint64_t HYPERION_STOP_POLL_MS = 50; ///< Longest socket wait between two looks at `stopping`
/// Pace of the client during a test pattern: the LEDs follow a new phase within this.
constexpr int HYPERION_TEST_POLL_MS = 10;

// --- FlatBuffers server ---
///@{
/// Union tag from hyperion_request.fbs: Command {Color, Image, Clear, Register}, ImageType {RawImage, NV12Image}.
constexpr uint32_t HYPERION_COMMAND_IMAGE = 2;
constexpr uint32_t HYPERION_COMMAND_REGISTER = 4;
constexpr uint32_t HYPERION_IMAGE_RAW = 1;
///@}
/// Bound on one connect attempt per address, and on one request with its reply, however the bytes trickle.
constexpr uint64_t HYPERION_IO_TIMEOUT_MS = 1000;
/// Repeat an unchanged picture this often: Hyperion drops a client silent for its timeout, which can be as low as 1 s.
constexpr uint64_t HYPERION_KEEPALIVE_MS = 500;
constexpr std::string_view HYPERION_ORIGIN = "VDR"; ///< Name Hyperion lists our priority under
constexpr int HYPERION_PRIORITY = 150;              ///< Inside Hyperion's FlatBuffers range 100-199; lower wins
constexpr uint64_t HYPERION_RECONNECT_MS = 3000;    ///< Retry delay after a failed connection, from its end
/// No current picture for this long closes the connection: it bridges a zap or a mode change, and ends the repeats
/// of an old picture while captures fail.
constexpr uint64_t HYPERION_RELEASE_MS = 3000;
constexpr uint32_t HYPERION_REPLY_MAX_BYTES = 65536; ///< A longer reply is corrupt (a Reply is a few dozen bytes)

// --- Effects (JSON-RPC) ---
/// Bound on waiting for a stopped effect's script to end; random.py, for one, finishes a 750 ms fade first.
constexpr uint64_t HYPERION_EFFECT_END_TIMEOUT_MS = 2000;
/// Hyperion removes a cleared priority only at its 250 ms housekeeping, and an effect started there before that dies
/// with it. Waited out after leaving the video priority; also the pace of the checks for a stopped effect's end.
constexpr uint64_t HYPERION_EFFECT_SETTLE_MS = 250;
constexpr int HYPERION_EFFECT_START_LIMIT = 3; ///< Starts of an effect that does not stay on before giving up
/// Check this long after its start that an effect runs at our priority, which also catches a late clear.
constexpr uint64_t HYPERION_EFFECT_VERIFY_MS = 1000;
constexpr int HYPERION_JSON_DEPTH_MAX = 32;              ///< Nesting bound of the JSON parser
constexpr size_t HYPERION_JSON_HEADER_MAX_BYTES = 16384; ///< Longer HTTP headers are not Hyperion's
/// Name Hyperion lists our effects under; its JSON-RPC wants 4 to 20 characters, so not HYPERION_ORIGIN.
constexpr std::string_view HYPERION_JSON_ORIGIN = "VDR vaapivideo";
/// Hyperion's web server, whose JSON-RPC runs effects: the FlatBuffers server has no effect command.
constexpr std::string_view HYPERION_JSON_PORT = "8090";
constexpr size_t HYPERION_JSON_REPLY_MAX_BYTES = size_t{4} << 20; ///< Longer JSON answers are not Hyperion's
/// Bound on one JSON-RPC request and its answer; serverinfo answers with about 50 KiB.
constexpr uint64_t HYPERION_JSON_TIMEOUT_MS = 2000;

// --- Capture ---
/// Retry delay after a failed scale or download, so a refusing GPU is not asked 25 times a second under the VA lock.
constexpr uint64_t HYPERION_CAPTURE_RETRY_MS = 500;
///@{
/// Image sent to Hyperion, 16:9. Hyperion snaps LED areas and the black border to whole pixels: 128x72 put the edge
/// LEDs of a letterboxed film up to two rows off, and more than 256x144 only costs Hyperion CPU and bandwidth.
constexpr int HYPERION_IMAGE_HEIGHT = 144;
constexpr int HYPERION_IMAGE_WIDTH = 256;
///@}
constexpr size_t HYPERION_RGB_BYTES = size_t{HYPERION_IMAGE_WIDTH} * HYPERION_IMAGE_HEIGHT * 3; ///< RGB24 image size
constexpr uint64_t HYPERION_SCALER_RETRY_MS = 10000; ///< Retry delay after a failed VPP setup
/// The VPP scales to this multiple of the image size and the CPU averages each square. Scaling 7-15x down in one step
/// the VPP aliases, and fine detail makes the LEDs flicker; at twice the size each LED matches an area average.
constexpr int HYPERION_SUPERSAMPLE = 2;
///@{
/// Size the VPP scales to.
constexpr int HYPERION_VPP_HEIGHT = HYPERION_IMAGE_HEIGHT * HYPERION_SUPERSAMPLE;
constexpr int HYPERION_VPP_WIDTH = HYPERION_IMAGE_WIDTH * HYPERION_SUPERSAMPLE;
///@}

} // namespace

// ============================================================================
// === HYPERION CLIENT ===
// ============================================================================

// av_buffer_ref() dereferences its argument: a missing device is left for Initialize() to report.
cHyperionClient::cHyperionClient(cVaapiDisplay *displayPtr, AVBufferRef *hwDeviceRef)
    : cThread("vaapivideo/hyperion"), display(displayPtr),
      hwDevice(hwDeviceRef != nullptr ? av_buffer_ref(hwDeviceRef) : nullptr) {}

cHyperionClient::~cHyperionClient() noexcept {
    if (!stopping.load(std::memory_order_acquire)) {
        Shutdown();
    }
}

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

[[nodiscard]] auto cHyperionClient::Initialize() -> bool {
    if (!display || !hwDevice) [[unlikely]] {
        esyslog("vaapivideo/hyperion: cannot start -- no display or VAAPI device");
        return false;
    }
    stopping.store(false, std::memory_order_release);
    hasExited.store(false, std::memory_order_release);
    if (!Start()) [[unlikely]] {
        esyslog("vaapivideo/hyperion: failed to start the sender thread");
        hasExited.store(true, std::memory_order_release); // no Action() to set it: Shutdown() must not wait
        return false;
    }
    return true;
}

auto cHyperionClient::Shutdown() -> void {
    if (stopping.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    wakeup.Signal();
    // No Cancel(): it kills the thread without joining, possibly inside a VA call that still uses what is released
    // below. Action() sees `stopping` within HYPERION_STOP_POLL_MS (HYPERION_EFFECT_SETTLE_MS while an effect stops);
    // only a DNS lookup or a VA call takes longer.
    const cTimeMs slowStop(static_cast<int>(HYPERION_SLOW_STOP_MS));
    bool slowLogged = false;
    while (!hasExited.load(std::memory_order_acquire)) {
        if (!slowLogged && slowStop.TimedOut()) {
            isyslog("vaapivideo/hyperion: waiting for the sender thread -- a DNS lookup, a VA call or an effect stop");
            slowLogged = true;
        }
        cCondWait::SleepMs(10);
    }
    // VDR's thread start still writes this object after Action() has returned.
    while (Active()) {
        cCondWait::SleepMs(1);
    }

    Disconnect("stopping");
    // An effect we started would outlive VDR. Bounded, but not watching `stopping`, which is set by now.
    if (!appliedEffect.empty()) {
        const std::atomic<bool> noAbort{false};
        if (std::string failure; !StopEffect(noAbort, failure)) {
            esyslog("vaapivideo/hyperion: failed to stop effect '%s': %s", appliedEffect.c_str(), failure.c_str());
        }
    }
    JsonDisconnect();
    ReleaseScaler();
    vaapiConfig.SetHyperionStatus({});
    if (imagesSent != 0 || repeatsSent != 0) {
        isyslog("vaapivideo/hyperion: stopped -- sent=%llu repeated=%llu", static_cast<unsigned long long>(imagesSent),
                static_cast<unsigned long long>(repeatsSent));
    }
}

// ============================================================================
// === cThread OVERRIDES ===
// ============================================================================

auto cHyperionClient::Action() -> void {
    uint32_t generation = vaapiConfig.hyperionServerGeneration.load(std::memory_order_acquire);
    server = vaapiConfig.GetHyperionServer();
    uint32_t ambientGeneration = vaapiConfig.ambientGeneration.load(std::memory_order_acquire);
    AmbientSetting ambient = vaapiConfig.GetAmbient();
    uint64_t lastPictureMs = 0; // when the picture on screen was last the one in imagePacket

    while (!stopping.load(std::memory_order_acquire)) {
        // Another server: stop our effect on the old one (one try, it may be gone), then try the new one at once.
        if (const uint32_t current = vaapiConfig.hyperionServerGeneration.load(std::memory_order_acquire);
            current != generation) {
            generation = current;
            if (std::string failure; !StopEffect(stopping, failure)) {
                appliedEffect.clear(); // the old server is out of reach: forget it
            }
            Disconnect("server changed");
            JsonDisconnect();
            server = vaapiConfig.GetHyperionServer();
            retryDueMs = 0;
            jsonRetryDueMs = 0;
            connectFailure.clear();
            jsonFailure.clear();
            effectsListed = false;
            videoProblem.clear();
            effectProblem.clear();
        }
        if (const uint32_t current = vaapiConfig.ambientGeneration.load(std::memory_order_acquire);
            current != ambientGeneration) {
            ambientGeneration = current;
            ambient = vaapiConfig.GetAmbient();
            effectRefused.clear();
            effectProblem.clear();
            effectStarts = 0;
        }
        const bool enabled = vaapiConfig.hyperion.load(std::memory_order_relaxed);
        const uint64_t now = cTimeMs::Now();
        const uint32_t test = vaapiConfig.hyperionTest.load(std::memory_order_acquire);

        // Stop an effect no longer wanted, also under a test pattern; a failed stop is retried with the next request.
        if (!appliedEffect.empty() && (!enabled || test != 0 || ambient.mode != AmbientMode::Effect) &&
            now >= jsonRetryDueMs) {
            if (std::string failure; !StopEffect(stopping, failure)) {
                ReportJsonFailure(failure);
            }
        }
        if (!enabled) {
            Disconnect("switched off");
            if (appliedEffect.empty()) {
                JsonDisconnect();
            }
            imageSerial = 0; // stale by the time it is switched on again
            retryDueMs = 0;
            PublishStatus(HyperionActivity::Inactive);
            wakeup.Wait(HYPERION_IDLE_POLL_MS);
            continue;
        }
        if (test != 0) {
            // Our test images clear an effect we could not stop: it is started again after the test.
            effectLost = effectLost || !appliedEffect.empty();
            RunTest(test, now);
            PublishStatus(sock < 0 && !videoProblem.empty() ? HyperionActivity::Failing : HyperionActivity::Test,
                          videoProblem);
            wakeup.Wait(HYPERION_TEST_POLL_MS);
            continue;
        }
        if (testShown != 0) {
            // Test over: disconnecting takes its picture out of Hyperion, and the pick starts afresh.
            testShown = 0;
            Disconnect("test pattern ended");
            effectStartDueMs = now + HYPERION_EFFECT_SETTLE_MS;
            imageSerial = 0;
            imageUnsent = false;
        }
        // Effect names: once per server when Hyperion is first reached, and whenever a menu or AMBI asks.
        if (now >= jsonRetryDueMs && (vaapiConfig.hyperionEffectsWanted.exchange(false, std::memory_order_acq_rel) ||
                                      (!effectsListed && (sock >= 0 || ambient.mode == AmbientMode::Effect)))) {
            ListEffects();
        }

        if (ambient.mode != AmbientMode::Video) {
            // Closing the FlatBuffers connection hands the video priority back; an effect then takes it.
            if (sock >= 0) {
                Disconnect("ambient light set to an effect or off");
                effectStartDueMs = now + HYPERION_EFFECT_SETTLE_MS;
            }
            imageSerial = 0;
            if (ambient.mode == AmbientMode::Effect) {
                RunEffect(ambient.effect, now);
                const bool effectOn = appliedEffect == ambient.effect && !effectLost;
                PublishStatus(effectOn || effectProblem.empty() ? HyperionActivity::Effect : HyperionActivity::Failing,
                              effectProblem);
            } else {
                if (appliedEffect.empty()) {
                    JsonDisconnect();
                }
                PublishStatus(HyperionActivity::Off);
            }
            wakeup.Wait(HYPERION_AMBIENT_POLL_MS);
            continue;
        }
        if (appliedEffect.empty()) {
            JsonDisconnect(); // kept only while an effect runs
        }

        if (sock >= 0 || now >= retryDueMs) {
            // Hold the shown surface only for the capture, not across the network waits: a slow server must not
            // hold a surface of the filter's pool. After a failed capture, not before the retry is due.
            bool current = false; // the picture on screen is the one in imagePacket
            if (now >= captureRetryDueMs) {
                const cVaapiDisplay::ShownSurface shown = display->RefShownSurface(imageSerial);
                if (shown.frame && Capture(*shown.frame, shown.hdrKind)) {
                    imageSerial = shown.serial;
                    imageUnsent = true;
                }
                current = shown.serial != 0 && shown.serial == imageSerial;
            }
            if (current) {
                lastPictureMs = now;
            }

            if (!current && (sock < 0 || now - lastPictureMs >= HYPERION_RELEASE_MS)) {
                Disconnect("no picture to send");
                imageSerial = 0;
                videoProblem.clear(); // nothing to send, so nothing fails
            } else if (sock < 0 && !Connect()) {
                retryDueMs = cTimeMs::Now() + HYPERION_RECONNECT_MS;
            } else if (imageUnsent || now - lastSendMs >= HYPERION_KEEPALIVE_MS) {
                // A new picture, or the last one again without GPU work (pause, still, unreleased gap).
                const bool repeat = !imageUnsent;
                if (SendImage()) {
                    imageUnsent = false;
                    ++(repeat ? repeatsSent : imagesSent);
                }
            }
        }
        if (sock >= 0) {
            PublishStatus(HyperionActivity::Video);
        } else {
            PublishStatus(videoProblem.empty() ? HyperionActivity::NoVideo : HyperionActivity::Failing, videoProblem);
        }
        // Paced from the tick's start, so the work does not stretch the interval. Wait(0) would block for good.
        const uint64_t spent = cTimeMs::Now() - now;
        constexpr auto kInterval = static_cast<uint64_t>(HYPERION_FRAME_INTERVAL_MS);
        wakeup.Wait(spent < kInterval ? static_cast<int>(kInterval - spent) : 1);
    }
    hasExited.store(true, std::memory_order_release); // the last access to the display and the VA state is behind
}

// ============================================================================
// === CONNECTION ===
// ============================================================================

namespace {

// --- Sockets ---
/// Deleter for getaddrinfo()'s list.
struct FreeAddrInfo {
    /// Frees the whole list.
    auto operator()(addrinfo *list) const noexcept -> void { freeaddrinfo(list); }
};

/// ECANCELED once @p abort is set, ETIMEDOUT once @p deadlineMs has passed, else 0. Checked before every send and
/// receive, not only before a wait: a peer trickling bytes must not hold a request past its deadline or a stop.
[[nodiscard]] auto DeadlineError(uint64_t deadlineMs, const std::atomic<bool> &abort) -> int {
    if (abort.load(std::memory_order_acquire)) {
        return ECANCELED;
    }
    return cTimeMs::Now() >= deadlineMs ? ETIMEDOUT : 0;
}

/// Wait until @p fd is ready for @p events, @p stopping is set or @p deadlineMs passes. 0 when ready or failed (the
/// next call on the socket reports that), else ECANCELED, ETIMEDOUT or poll()'s errno.
[[nodiscard]] auto WaitForSocket(int fd, short events, uint64_t deadlineMs, const std::atomic<bool> &stopping) -> int {
    pollfd entry{.fd = fd, .events = events, .revents = 0};
    while (!stopping.load(std::memory_order_acquire)) {
        const uint64_t now = cTimeMs::Now();
        if (now >= deadlineMs) {
            return ETIMEDOUT;
        }
        const int ret = poll(&entry, 1, static_cast<int>(std::min(deadlineMs - now, HYPERION_STOP_POLL_MS)));
        if (ret > 0) {
            return 0;
        }
        if (ret < 0 && errno != EINTR) {
            return errno;
        }
    }
    return ECANCELED;
}

/// Open a non-blocking TCP connection to the host of @p server ("host[:port]") at @p port, or at the server's own
/// port when @p port is empty; each address gets HYPERION_IO_TIMEOUT_MS. -1 with the reason in @p failure.
[[nodiscard]] auto OpenTcp(std::string_view server, std::string_view port, const std::atomic<bool> &abort,
                           std::string &failure) -> int {
    const auto address = ParseHyperionServer(server);
    if (!address) {
        failure = "malformed address";
        return -1;
    }
    const std::string host{address->host};
    const std::string service{port.empty() ? address->port : port};
    addrinfo hints{};
    hints.ai_flags = AI_NUMERICSERV;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo *found = nullptr;
    if (const int ret = getaddrinfo(host.c_str(), service.c_str(), &hints, &found); ret != 0) {
        failure = gai_strerror(ret);
        return -1;
    }
    const std::unique_ptr<addrinfo, FreeAddrInfo> list{found};
    for (const addrinfo *candidate = list.get(); candidate != nullptr; candidate = candidate->ai_next) {
        // Also after a lookup that took long: a stop tries no further address.
        if (abort.load(std::memory_order_acquire)) {
            failure = std::strerror(ECANCELED);
            break;
        }
        const int fd =
            socket(candidate->ai_family, candidate->ai_socktype | SOCK_CLOEXEC | SOCK_NONBLOCK, candidate->ai_protocol);
        if (fd < 0) {
            failure = std::strerror(errno);
            continue;
        }
        // Non-blocking, so each wait watches `abort`. TCP_NODELAY: each request waits for its answer, and Nagle would
        // hold back its last segment for a delayed ACK.
        int error = connect(fd, candidate->ai_addr, candidate->ai_addrlen) == 0 ? 0 : errno;
        if (error == EINPROGRESS) {
            error = WaitForSocket(fd, POLLOUT, cTimeMs::Now() + HYPERION_IO_TIMEOUT_MS, abort);
            socklen_t length = sizeof(error);
            if (error == 0 && getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &length) != 0) {
                error = errno;
            }
        }
        constexpr int kNoDelay = 1;
        if (error == 0 && setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &kNoDelay, sizeof(kNoDelay)) != 0) {
            error = errno;
        }
        if (error == 0) {
            return fd;
        }
        failure = error == ETIMEDOUT ? "timed out" : std::strerror(error);
        close(fd);
    }
    return -1;
}

/// Send all of @p data on the non-blocking @p fd by @p deadlineMs: 0, else the reason (ETIMEDOUT, ECANCELED, or
/// send()'s errno).
template <typename Byte>
[[nodiscard]] auto SendAll(int fd, std::span<const Byte> data, uint64_t deadlineMs, const std::atomic<bool> &abort)
    -> int {
    static_assert(sizeof(Byte) == 1);
    while (!data.empty()) {
        if (const int error = DeadlineError(deadlineMs, abort); error != 0) {
            return error;
        }
        const ssize_t sent = send(fd, data.data(), data.size(), MSG_NOSIGNAL);
        if (sent >= 0) {
            data = data.subspan(static_cast<size_t>(sent));
        } else if (errno == EAGAIN) {
            if (const int error = WaitForSocket(fd, POLLOUT, deadlineMs, abort); error != 0) {
                return error;
            }
        } else if (errno != EINTR) {
            return errno;
        }
    }
    return 0;
}

// --- FlatBuffers requests ---
/// Append @p value as @p bytes little-endian bytes (FlatBuffers byte order).
auto AppendLe(std::vector<uint8_t> &buf, uint64_t value, size_t bytes) -> void {
    for (size_t i = 0; i < bytes; ++i) {
        buf.push_back(static_cast<uint8_t>(value >> (8U * i)));
    }
}

/// Append a string and return its position.
auto AppendString(std::vector<uint8_t> &buf, std::string_view text) -> size_t {
    const size_t pos = buf.size();
    AppendLe(buf, text.size(), 4);
    buf.insert(buf.end(), text.begin(), text.end());
    buf.resize((buf.size() + 1 + 3) & ~size_t{3}); // the terminator, then padding
    return pos;
}

/// Append a table, its vtable in front, and return the table's position. Every field takes a 4-byte slot (an int, a
/// union tag in its low byte, or an offset LinkField() fills in), which keeps every object 4-byte aligned.
auto AppendTable(std::vector<uint8_t> &buf, std::initializer_list<uint32_t> slots) -> size_t {
    const size_t vtable = buf.size();
    AppendLe(buf, 4 + (2 * slots.size()), 2); // vtable size
    AppendLe(buf, 4 + (4 * slots.size()), 2); // table size
    for (size_t i = 0; i < slots.size(); ++i) {
        AppendLe(buf, 4 + (4 * i), 2); // field i's offset in the table
    }
    buf.resize((buf.size() + 3) & ~size_t{3});
    const size_t table = buf.size();
    AppendLe(buf, table - vtable, 4); // soffset: the vtable lies this far before the table
    for (const uint32_t slot : slots) {
        AppendLe(buf, slot, 4);
    }
    return table;
}

/// Append a [ubyte] vector of @p size zero bytes and return its position.
auto AppendVector(std::vector<uint8_t> &buf, size_t size) -> size_t {
    const size_t pos = buf.size();
    AppendLe(buf, size, 4);
    buf.resize((buf.size() + size + 3) & ~size_t{3});
    return pos;
}

/// Overwrite the 32-bit little-endian value at @p pos.
auto StoreLe32(std::vector<uint8_t> &buf, size_t pos, uint32_t value) -> void {
    for (size_t i = 0; i < 4; ++i) {
        buf.at(pos + i) = static_cast<uint8_t>(value >> (8U * i));
    }
}

/// Set the root to @p request and the big-endian length prefix.
auto FinishRequest(std::vector<uint8_t> &buf, size_t request) -> void {
    StoreLe32(buf, 4, static_cast<uint32_t>(request - 4));
    const auto length = static_cast<uint32_t>(buf.size() - 4);
    for (size_t i = 0; i < 4; ++i) {
        buf.at(i) = static_cast<uint8_t>(length >> (8U * (3 - i)));
    }
}

/// Point offset field @p field of @p table at @p target. FlatBuffers offsets count forward from the field.
auto LinkField(std::vector<uint8_t> &buf, size_t table, size_t field, size_t target) -> void {
    const size_t slot = table + 4 + (4 * field);
    StoreLe32(buf, slot, static_cast<uint32_t>(target - slot));
}

/// A request buffer: Hyperion's length prefix, then the root offset. The FlatBuffer starts at byte 4, so it is
/// 4-byte aligned like the buffer.
[[nodiscard]] auto StartRequest() -> std::vector<uint8_t> { return std::vector<uint8_t>(8); }

/// Request{Image{RawImage{data, width, height}}} with zeroed RGB24 pixels at @p pixelOffset. The duration stays at
/// its default, -1: the picture holds until the next one, and closing the connection clears it.
[[nodiscard]] auto BuildImageRequest(size_t &pixelOffset) -> std::vector<uint8_t> {
    std::vector<uint8_t> buf = StartRequest();
    const size_t request = AppendTable(buf, {HYPERION_COMMAND_IMAGE, 0});
    const size_t image = AppendTable(buf, {HYPERION_IMAGE_RAW, 0});
    const size_t raw = AppendTable(buf, {0, HYPERION_IMAGE_WIDTH, HYPERION_IMAGE_HEIGHT});
    const size_t data = AppendVector(buf, HYPERION_RGB_BYTES);
    LinkField(buf, request, 1, image);
    LinkField(buf, image, 1, raw);
    LinkField(buf, raw, 0, data);
    FinishRequest(buf, request);
    pixelOffset = data + 4;
    return buf;
}

/// Request{Register{origin, priority}}.
[[nodiscard]] auto BuildRegisterRequest() -> std::vector<uint8_t> {
    std::vector<uint8_t> buf = StartRequest();
    const size_t request = AppendTable(buf, {HYPERION_COMMAND_REGISTER, 0});
    const size_t reg = AppendTable(buf, {0, HYPERION_PRIORITY});
    const size_t origin = AppendString(buf, HYPERION_ORIGIN);
    LinkField(buf, request, 1, reg);
    LinkField(buf, reg, 0, origin);
    FinishRequest(buf, request);
    return buf;
}

// --- FlatBuffers replies ---
/// The fields of hyperion_reply.fbs this client acts on.
struct HyperionReply {
    std::string error;  ///< Why the request was refused; meaningful when `rejected`
    int registered{-1}; ///< Our priority; -1 asks to register (again)
    bool rejected{};    ///< The reply carries an error
};

/// Little-endian value of @p bytes bytes at @p pos, nullopt past the end of @p buf.
[[nodiscard]] auto ReadLe(std::span<const uint8_t> buf, size_t pos, size_t bytes) -> std::optional<uint32_t> {
    if (pos > buf.size() || buf.size() - pos < bytes) {
        return std::nullopt;
    }
    uint32_t value = 0;
    for (size_t i = 0; i < bytes; ++i) {
        value |= uint32_t{buf[pos + i]} << (8U * i);
    }
    return value;
}

/// Decode a Reply table (error: field 0, registered: field 2); nullopt when malformed. Checked like FlatBuffers'
/// verifier: vtable, table, fields and the terminated string all lie inside the message.
[[nodiscard]] auto ParseReply(std::span<const uint8_t> msg) -> std::optional<HyperionReply> {
    const auto table = ReadLe(msg, 0, 4);
    const auto soffset = table ? ReadLe(msg, *table, 4) : std::nullopt;
    if (!soffset) {
        return std::nullopt;
    }
    const int64_t vtablePos = int64_t{*table} - std::bit_cast<int32_t>(*soffset);
    if (vtablePos < 0) {
        return std::nullopt;
    }
    const auto vtable = static_cast<size_t>(vtablePos);
    // vtable: its own size and the table's (both counting their header), then one 2-byte offset per field.
    const auto vtableSize = ReadLe(msg, vtable, 2);
    const auto tableSize = ReadLe(msg, vtable + 2, 2);
    if (!vtableSize || !tableSize || *vtableSize < 4 || *vtableSize % 2 != 0 || msg.size() - vtable < *vtableSize ||
        *tableSize < 4 || msg.size() - *table < *tableSize) {
        return std::nullopt;
    }
    // Position of the 4-byte field @p index: 0 when the vtable leaves it out, nullopt when it overruns the table.
    const auto fieldPos = [&](size_t index) -> std::optional<size_t> {
        const size_t entry = 4 + (2 * index);
        const uint32_t offset = entry + 2 <= *vtableSize ? ReadLe(msg, vtable + entry, 2).value_or(0) : 0;
        if (offset == 0) {
            return size_t{0};
        }
        return offset >= 4 && offset + 4 <= *tableSize ? std::optional{*table + offset} : std::nullopt;
    };
    const auto errorPos = fieldPos(0);
    const auto registeredPos = fieldPos(2);
    if (!errorPos || !registeredPos) {
        return std::nullopt;
    }

    HyperionReply reply;
    if (*errorPos != 0) {
        // A forward offset (never 0) to the string: its 4-byte length, the bytes, then a NUL.
        const size_t string = *errorPos + ReadLe(msg, *errorPos, 4).value_or(0);
        const auto length = string != *errorPos ? ReadLe(msg, string, 4) : std::nullopt;
        if (!length || msg.size() - (string + 4) <= *length || msg[string + 4 + *length] != 0) {
            return std::nullopt;
        }
        const auto bytes = msg.subspan(string + 4, *length);
        reply.error.assign(bytes.begin(), bytes.end());
        reply.rejected = true;
    }
    if (*registeredPos != 0) {
        const auto registered = ReadLe(msg, *registeredPos, 4);
        if (!registered) {
            return std::nullopt;
        }
        reply.registered = std::bit_cast<int32_t>(*registered);
    }
    return reply;
}

} // namespace

[[nodiscard]] auto cHyperionClient::Connect() -> bool {
    std::string failure;
    sock = OpenTcp(server, {}, stopping, failure);
    if (sock < 0) {
        videoProblem = std::format("cannot connect to {}: {}", server, failure);
        if (failure != connectFailure && !stopping.load(std::memory_order_acquire)) {
            esyslog("vaapivideo/hyperion: failed to connect to '%s': %s -- retrying every %llus", server.c_str(),
                    failure.c_str(), static_cast<unsigned long long>(HYPERION_RECONNECT_MS / 1000));
            connectFailure = failure;
        }
        return false;
    }
    connectFailure.clear();
    needRegister = true;
    lastSendMs = 0;
    rxBuffer.clear();
    isyslog("vaapivideo/hyperion: connected to '%s'", server.c_str());
    return true;
}

auto cHyperionClient::Disconnect(std::string_view reason, bool failed) -> void {
    if (sock < 0) {
        return;
    }
    if (stopping.load(std::memory_order_acquire)) { // it also interrupts a transfer, which is no failure
        reason = "stopping";
        failed = false;
    }
    if (!failed) {
        isyslog("vaapivideo/hyperion: disconnected from '%s' -- %.*s", server.c_str(), static_cast<int>(reason.size()),
                reason.data());
    } else {
        esyslog("vaapivideo/hyperion: disconnected from '%s' -- %.*s", server.c_str(), static_cast<int>(reason.size()),
                reason.data());
        videoProblem = std::format("{}: {}", server, reason);
        retryDueMs = cTimeMs::Now() + HYPERION_RECONNECT_MS;
    }
    close(sock);
    sock = -1;
}

[[nodiscard]] auto cHyperionClient::Exchange(std::span<const uint8_t> packet, std::string &failure) -> bool {
    // One deadline for request and reply: per call, a server taking a few bytes at a time could stretch it forever.
    const uint64_t deadlineMs = cTimeMs::Now() + HYPERION_IO_TIMEOUT_MS;
    if (const int error = SendAll(sock, packet, deadlineMs, stopping); error != 0) {
        failure = error == ETIMEDOUT ? "send timed out" : std::strerror(error);
        return false;
    }
    return ReadReplies(true, deadlineMs, failure);
}

auto cHyperionClient::PreparePackets() -> void {
    if (imagePacket.empty()) {
        registerPacket = BuildRegisterRequest();
        imagePacket = BuildImageRequest(imagePixelOffset);
    }
}

[[nodiscard]] auto cHyperionClient::ReadReplies(bool wait, uint64_t deadlineMs, std::string &failure) -> bool {
    std::array<uint8_t, 256> chunk{};
    bool consumed = false;
    for (;;) {
        while (rxBuffer.size() >= 4) {
            const uint32_t length = ReadBe32(rxBuffer.data());
            if (length == 0 || length > HYPERION_REPLY_MAX_BYTES) [[unlikely]] {
                failure = "malformed reply";
                return false;
            }
            if (rxBuffer.size() - 4 < length) {
                break;
            }
            const auto reply = ParseReply(std::span{rxBuffer}.subspan(4, length));
            rxBuffer.erase(rxBuffer.begin(), rxBuffer.begin() + 4 + static_cast<ptrdiff_t>(length));
            if (!reply) [[unlikely]] {
                failure = "malformed reply";
                return false;
            }
            if (reply->rejected) [[unlikely]] {
                failure = "request rejected: " + reply->error;
                return false;
            }
            // Each request is answered with our priority. A -1 comes unasked when Hyperion lost it (cleared in its UI,
            // instance restarted); counted as an answer, it would shift every later answer by one.
            if (reply->registered < 0) {
                needRegister = true;
            } else if (reply->registered == HYPERION_PRIORITY) {
                consumed = true;
            }
        }
        if (wait && consumed) {
            return true;
        }
        int error = DeadlineError(deadlineMs, stopping);
        if (error == 0) {
            const ssize_t got = recv(sock, chunk.data(), chunk.size(), 0);
            if (got > 0) {
                rxBuffer.insert(rxBuffer.end(), chunk.begin(), chunk.begin() + got);
                continue;
            }
            if (got == 0) {
                failure = "connection closed by Hyperion";
                return false;
            }
            error = errno;
            if (error == EAGAIN) {
                if (!wait) {
                    return true;
                }
                error = WaitForSocket(sock, POLLIN, deadlineMs, stopping);
            } else if (error == EINTR) {
                error = 0;
            }
        }
        if (error == ETIMEDOUT) {
            // Without @p wait, only replies that never stop arrive until the deadline.
            failure = wait ? "no reply" : "endless replies";
            return false;
        }
        if (error != 0) {
            failure = std::strerror(error);
            return false;
        }
    }
}

[[nodiscard]] auto cHyperionClient::SendImage() -> bool {
    std::string failure;
    // Take in an unasked request to register again first, so the Register goes out ahead of this image.
    if (!ReadReplies(false, cTimeMs::Now() + HYPERION_IO_TIMEOUT_MS, failure)) {
        Disconnect(failure, /*failed=*/true);
        return false;
    }
    if (needRegister) {
        needRegister = false;
        if (!Exchange(registerPacket, failure)) {
            Disconnect(failure, /*failed=*/true);
            return false;
        }
    }
    if (!Exchange(imagePacket, failure)) {
        Disconnect(failure, /*failed=*/true);
        return false;
    }
    lastSendMs = cTimeMs::Now();
    videoProblem.clear();
    return true;
}

// ============================================================================
// === EFFECTS (JSON-RPC) ===
// ============================================================================

namespace {

// --- HTTP ---
/// @p text equals @p lower, ignoring the case of ASCII letters in @p text.
[[nodiscard]] auto EqualsLower(std::string_view text, std::string_view lower) -> bool {
    return std::ranges::equal(text, lower, [](char a, char b) -> bool {
        return (a >= 'A' && a <= 'Z' ? static_cast<char>(a - 'A' + 'a') : a) == b;
    });
}

/// Check an HTTP answer's header (status line and fields, without the blank line): status 200 and a body length,
/// which goes to @p contentLength. @p keep turns false when the server closes the connection after this answer.
[[nodiscard]] auto ParseHttpHeader(std::string_view header, size_t &contentLength, bool &keep, std::string &failure)
    -> bool {
    size_t lineEnd = header.find("\r\n");
    const std::string_view status = header.substr(0, lineEnd);
    // "HTTP/1.1 200 OK"; Hyperion's reason phrase varies, only the code counts.
    unsigned code = 0;
    if (const size_t space = status.find(' ');
        !status.starts_with("HTTP/1.") || space == std::string_view::npos || status.size() < space + 4 ||
        std::from_chars(std::to_address(status.begin()) + space + 1, std::to_address(status.begin()) + space + 4, code)
                .ec != std::errc{}) {
        failure = "malformed HTTP answer";
        return false;
    }
    if (code != 200) {
        failure = std::format("HTTP status {}", code);
        return false;
    }
    bool sized = false;
    while (lineEnd != std::string_view::npos) {
        const size_t start = lineEnd + 2;
        lineEnd = header.find("\r\n", start);
        const std::string_view line =
            header.substr(start, lineEnd == std::string_view::npos ? lineEnd : lineEnd - start);
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos) {
            continue;
        }
        const std::string_view name = line.substr(0, colon);
        std::string_view value = line.substr(colon + 1);
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
            value.remove_prefix(1);
        }
        while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) {
            value.remove_suffix(1);
        }
        if (EqualsLower(name, "content-length")) {
            const auto [end, error] =
                std::from_chars(std::to_address(value.begin()), std::to_address(value.end()), contentLength);
            if (error != std::errc{} || end != std::to_address(value.end()) ||
                contentLength > HYPERION_JSON_REPLY_MAX_BYTES) {
                failure = "malformed HTTP answer";
                return false;
            }
            sized = true;
        } else if (EqualsLower(name, "transfer-encoding")) {
            failure = "chunked HTTP answer"; // not Hyperion's: it sends JSON-RPC answers whole
            return false;
        } else if (EqualsLower(name, "connection") && EqualsLower(value, "close")) {
            keep = false;
        }
    }
    if (!sized) {
        failure = "HTTP answer without length";
    }
    return sized;
}

/// Send the HTTP @p request on @p fd and read the answer's body into @p body by @p deadlineMs. @p answered: an answer
/// byte came (a kept connection the server closed fails without one); @p keep: the connection takes another request.
[[nodiscard]] auto HttpExchange(int fd, std::string_view request, uint64_t deadlineMs, const std::atomic<bool> &abort,
                                std::string &body, std::string &failure, bool &answered, bool &keep) -> bool {
    if (const int error = SendAll(fd, std::span{request}, deadlineMs, abort); error != 0) {
        failure = error == ETIMEDOUT ? "send timed out" : std::strerror(error);
        return false;
    }

    std::string in;
    size_t bodyStart = std::string::npos;
    size_t contentLength = 0;
    std::array<char, 4096> chunk{};
    for (;;) {
        if (bodyStart == std::string::npos) {
            if (const size_t blank = in.find("\r\n\r\n"); blank != std::string::npos) {
                if (!ParseHttpHeader(std::string_view{in}.substr(0, blank), contentLength, keep, failure)) {
                    return false;
                }
                bodyStart = blank + 4;
            } else if (in.size() > HYPERION_JSON_HEADER_MAX_BYTES) {
                failure = "malformed HTTP answer";
                return false;
            }
        }
        if (bodyStart != std::string::npos && in.size() - bodyStart >= contentLength) {
            body.assign(in, bodyStart, contentLength);
            // More than the body would be an answer nobody asked for: the connection is out of step.
            keep = keep && in.size() - bodyStart == contentLength;
            return true;
        }
        int error = DeadlineError(deadlineMs, abort);
        if (error == 0) {
            const ssize_t got = recv(fd, chunk.data(), chunk.size(), 0);
            if (got > 0) {
                answered = true;
                in.append(chunk.data(), static_cast<size_t>(got));
                continue;
            }
            if (got == 0) {
                failure = "connection closed by Hyperion";
                return false;
            }
            error = errno;
            if (error == EAGAIN) {
                error = WaitForSocket(fd, POLLIN, deadlineMs, abort);
            } else if (error == EINTR) {
                error = 0;
            }
        }
        if (error != 0) {
            failure = error == ETIMEDOUT ? "no answer" : std::strerror(error);
            return false;
        }
    }
}

// --- JSON ---
/// A parsed JSON value. Only what Hyperion's answers need: numbers as double, objects in member order.
struct JsonValue {
    /// JSON value types.
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
    Kind kind{Kind::Null};         ///< Which of the fields below holds the value
    bool boolean{};                ///< Kind::Bool
    std::vector<JsonValue> items;  ///< Kind::Array elements, or Kind::Object member values
    std::vector<std::string> keys; ///< Kind::Object member names, parallel to items
    double number{};               ///< Kind::Number
    std::string text;              ///< Kind::String

    /// Member @p key of an object; null when absent or not an object.
    [[nodiscard]] auto Find(std::string_view key) const -> const JsonValue * {
        const auto match = std::ranges::find(keys, key);
        if (kind != Kind::Object || match == keys.end()) {
            return nullptr;
        }
        return &std::span{items}[static_cast<size_t>(match - keys.begin())];
    }
    /// Member @p key as a string, or empty.
    [[nodiscard]] auto FindText(std::string_view key) const -> std::string_view {
        const JsonValue *member = Find(key);
        return member != nullptr && member->kind == Kind::String ? std::string_view{member->text} : std::string_view{};
    }
};

/// Strict RFC 8259 parser for Hyperion's answers; anything malformed fails the whole text. An explicit stack instead
/// of recursion, so hostile nesting hits the depth limit, not the end of the thread's stack.
class JsonParser {
  public:
    explicit JsonParser(std::string_view text) : in(text) {} ///< @p text must outlive the parser

    /// Parse the whole text into @p root.
    [[nodiscard]] auto Parse(JsonValue &root) -> bool {
        std::vector<JsonValue *> open; // Arrays and objects still being filled, innermost last
        JsonValue *slot = &root;       // Where the next value goes
        while (slot != nullptr) {
            if (!ParseValue(*slot, open)) {
                return false;
            }
            // A container just opened takes its first member; after a complete value comes ',' or a closer.
            slot = !open.empty() && open.back() == slot ? AddMember(*slot) : NextMember(open);
        }
        // Also here when a member is malformed: then containers are still open.
        SkipSpace();
        return open.empty() && pos == in.size();
    }

  private:
    // --- Cursor ---
    /// Peek(), then step past it.
    [[nodiscard]] auto Next() -> char { return pos < in.size() ? in[pos++] : '\0'; }

    /// The next character, or NUL at the end. NUL is never valid JSON text, so it doubles as the end marker.
    [[nodiscard]] auto Peek() const -> char { return pos < in.size() ? in[pos] : '\0'; }

    /// Skip the four whitespace characters JSON allows.
    auto SkipSpace() -> void {
        while (Peek() == ' ' || Peek() == '\t' || Peek() == '\n' || Peek() == '\r') {
            ++pos;
        }
    }

    /// Skip whitespace, then consume @p expected if it comes next.
    [[nodiscard]] auto Take(char expected) -> bool {
        SkipSpace();
        if (Peek() != expected) {
            return false;
        }
        ++pos;
        return true;
    }

    /// Consume the literal @p word, such as "true", if the text continues with it.
    [[nodiscard]] auto TakeWord(std::string_view word) -> bool {
        if (in.size() - pos < word.size() || !std::ranges::equal(in.subspan(pos, word.size()), word)) {
            return false;
        }
        pos += word.size();
        return true;
    }

    // --- Grammar ---
    /// Append a member to @p container (for an object, read its name and ':') and return its value's slot; null when
    /// the name is malformed. Only the innermost open container grows, so the pointers on the open stack stay valid.
    [[nodiscard]] auto AddMember(JsonValue &container) -> JsonValue * {
        if (container.kind == JsonValue::Kind::Object) {
            std::string key;
            SkipSpace();
            if (Peek() != '"' || !ParseString(key) || !Take(':')) {
                return nullptr;
            }
            container.keys.push_back(std::move(key));
        }
        return &container.items.emplace_back();
    }

    /// The character that closes @p container.
    [[nodiscard]] static auto Closer(const JsonValue &container) -> char {
        return container.kind == JsonValue::Kind::Object ? '}' : ']';
    }

    /// After a complete value: the slot after a ',', closing every container that ends here. Null when the text is
    /// done (@p open empty) or malformed.
    [[nodiscard]] auto NextMember(std::vector<JsonValue *> &open) -> JsonValue * {
        while (!open.empty()) {
            JsonValue &container = *open.back();
            if (Take(',')) {
                return AddMember(container);
            }
            if (!Take(Closer(container))) {
                return nullptr;
            }
            open.pop_back();
        }
        return nullptr;
    }

    /// A `\uXXXX` escape (a surrogate pair takes two) as UTF-8.
    [[nodiscard]] auto ParseCodePoint(std::string &out) -> bool {
        uint32_t code = 0;
        if (!ParseHex4(code) || (code >= 0xDC00 && code <= 0xDFFF)) {
            return false;
        }
        if (code >= 0xD800 && code <= 0xDBFF) {
            uint32_t low = 0;
            if (!TakeWord("\\u") || !ParseHex4(low) || low < 0xDC00 || low > 0xDFFF) {
                return false;
            }
            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
        }
        const auto byte = [&out](uint32_t value) -> void { out += static_cast<char>(value); };
        if (code < 0x80) {
            byte(code);
        } else if (code < 0x800) {
            byte(0xC0 | (code >> 6));
            byte(0x80 | (code & 0x3F));
        } else if (code < 0x10000) {
            byte(0xE0 | (code >> 12));
            byte(0x80 | ((code >> 6) & 0x3F));
            byte(0x80 | (code & 0x3F));
        } else {
            byte(0xF0 | (code >> 18));
            byte(0x80 | ((code >> 12) & 0x3F));
            byte(0x80 | ((code >> 6) & 0x3F));
            byte(0x80 | (code & 0x3F));
        }
        return true;
    }

    /// The four hex digits of a `\uXXXX` escape.
    [[nodiscard]] auto ParseHex4(uint32_t &value) -> bool {
        if (in.size() - pos < 4) {
            return false;
        }
        const auto hex = in.subspan(pos, 4);
        const auto [end, error] = std::from_chars(std::to_address(hex.begin()), std::to_address(hex.end()), value, 16);
        pos += 4;
        return error == std::errc{} && end == std::to_address(hex.end());
    }

    /// The JSON number grammar checked by hand: from_chars alone would also take "inf", "1." or a leading zero run.
    [[nodiscard]] auto ParseNumber(JsonValue &out) -> bool {
        const size_t start = pos;
        const auto digits = [this]() -> size_t {
            const size_t first = pos;
            while (Peek() >= '0' && Peek() <= '9') {
                ++pos;
            }
            return pos - first;
        };
        if (Peek() == '-') {
            ++pos;
        }
        const char lead = Peek();
        if (const size_t count = digits(); count == 0 || (lead == '0' && count > 1)) {
            return false;
        }
        if (Peek() == '.') {
            ++pos;
            if (digits() == 0) {
                return false;
            }
        }
        if (Peek() == 'e' || Peek() == 'E') {
            ++pos;
            if (Peek() == '+' || Peek() == '-') {
                ++pos;
            }
            if (digits() == 0) {
                return false;
            }
        }
        out.kind = JsonValue::Kind::Number;
        const auto text = in.subspan(start, pos - start);
        const auto [end, error] =
            std::from_chars(std::to_address(text.begin()), std::to_address(text.end()), out.number);
        // Out of range keeps the parse valid: Hyperion's numbers matter only where they are small.
        return end == std::to_address(text.end()) && (error == std::errc{} || error == std::errc::result_out_of_range);
    }

    /// A string at its opening quote, unescaped into @p out; raw control characters fail it, as JSON demands.
    [[nodiscard]] auto ParseString(std::string &out) -> bool {
        ++pos; // opening quote
        while (true) {
            const char c = Next();
            if (c == '"') {
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20) { // also the end of the text
                return false;
            }
            if (c != '\\') {
                out += c;
                continue;
            }
            switch (const char escape = Next(); escape) {
                case '"':
                case '\\':
                case '/':
                    out += escape;
                    break;
                case 'b':
                    out += '\b';
                    break;
                case 'f':
                    out += '\f';
                    break;
                case 'n':
                    out += '\n';
                    break;
                case 'r':
                    out += '\r';
                    break;
                case 't':
                    out += '\t';
                    break;
                case 'u':
                    if (!ParseCodePoint(out)) {
                        return false;
                    }
                    break;
                default:
                    return false;
            }
        }
    }

    /// One value into @p out. An array or object is only opened: unless empty it goes onto @p open for its members.
    [[nodiscard]] auto ParseValue(JsonValue &out, std::vector<JsonValue *> &open) -> bool {
        SkipSpace();
        switch (Peek()) {
            case '{':
            case '[':
                if (open.size() >= HYPERION_JSON_DEPTH_MAX) {
                    return false;
                }
                out.kind = Next() == '{' ? JsonValue::Kind::Object : JsonValue::Kind::Array;
                if (!Take(Closer(out))) {
                    open.push_back(&out);
                }
                return true;
            case '"':
                out.kind = JsonValue::Kind::String;
                return ParseString(out.text);
            case 't':
                out.kind = JsonValue::Kind::Bool;
                out.boolean = true;
                return TakeWord("true");
            case 'f':
                out.kind = JsonValue::Kind::Bool;
                return TakeWord("false");
            case 'n':
                return TakeWord("null");
            default:
                return ParseNumber(out);
        }
    }

    std::span<const char> in; ///< The whole text
    size_t pos{};             ///< Next character to read
};

/// @p text as a JSON string literal.
[[nodiscard]] auto JsonQuote(std::string_view text) -> std::string {
    std::string out{'"'};
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            out += std::format("\\u{:04x}", static_cast<unsigned>(c));
        } else {
            out += c;
        }
    }
    out += '"';
    return out;
}

// --- Hyperion's answers ---
/// Whether the serverinfo list @p key ("priorities", "activeEffects") has an entry at @p priority that @p match
/// accepts; nullopt when the answer is not a serverinfo answer.
template <typename Match>
[[nodiscard]] auto ServerInfoLists(std::string_view response, std::string_view key, int priority, Match match)
    -> std::optional<bool> {
    JsonValue reply;
    if (!JsonParser{response}.Parse(reply)) {
        return std::nullopt;
    }
    const JsonValue *info = reply.Find("info");
    const JsonValue *list = info != nullptr ? info->Find(key) : nullptr;
    if (list == nullptr || list->kind != JsonValue::Kind::Array) {
        return std::nullopt;
    }
    return std::ranges::any_of(list->items, [priority, &match](const JsonValue &entry) -> bool {
        const JsonValue *number = entry.Find("priority");
        return number != nullptr && number->kind == JsonValue::Kind::Number &&
               number->number == static_cast<double>(priority) && match(entry);
    });
}

/// Whether a serverinfo answer shows the effect @p name as the input at @p priority.
[[nodiscard]] auto EffectListed(std::string_view response, int priority, std::string_view name) -> std::optional<bool> {
    return ServerInfoLists(response, "priorities", priority, [name](const JsonValue &entry) -> bool {
        return entry.FindText("componentId") == "EFFECT" && entry.FindText("owner") == name;
    });
}

/// Whether a serverinfo answer shows an effect script still running at @p priority, stopped or not: Hyperion lists
/// it until the script has ended, and so until its last frame is in.
[[nodiscard]] auto EffectRunning(std::string_view response, int priority) -> std::optional<bool> {
    return ServerInfoLists(response, "activeEffects", priority, [](const JsonValue &) -> bool { return true; });
}

/// Hyperion's verdict on a JSON-RPC command: empty when it succeeded, else its error (or why the answer is unusable).
[[nodiscard]] auto JsonCommandError(std::string_view response) -> std::string {
    JsonValue reply;
    if (!JsonParser{response}.Parse(reply)) {
        return "malformed answer";
    }
    if (const JsonValue *success = reply.Find("success");
        success != nullptr && success->kind == JsonValue::Kind::Bool && success->boolean) {
        return {};
    }
    const std::string_view error = reply.FindText("error");
    return error.empty() ? std::string{"request failed"} : std::string{error};
}

/// The effect names in a serverinfo answer, sorted; nullopt when the answer is not one.
[[nodiscard]] auto ParseEffectNames(std::string_view response) -> std::optional<std::vector<std::string>> {
    JsonValue reply;
    if (!JsonParser{response}.Parse(reply)) {
        return std::nullopt;
    }
    const JsonValue *info = reply.Find("info");
    if (info == nullptr || info->kind != JsonValue::Kind::Object) {
        return std::nullopt;
    }
    std::vector<std::string> names;
    // No "effects" at all: a Hyperion built without its effect engine.
    if (const JsonValue *effects = info->Find("effects");
        effects != nullptr && effects->kind == JsonValue::Kind::Array) {
        for (const JsonValue &effect : effects->items) {
            if (const std::string_view name = effect.FindText("name"); !name.empty()) {
                names.emplace_back(name);
            }
        }
    }
    std::ranges::sort(names);
    names.erase(std::ranges::unique(names).begin(), names.end());
    return names;
}

} // namespace

auto cHyperionClient::JsonDisconnect() -> void {
    if (jsonSock >= 0) {
        close(jsonSock);
        jsonSock = -1;
    }
}

[[nodiscard]] auto cHyperionClient::JsonPeerClosed() -> bool {
    if (jsonSock < 0) {
        return false;
    }
    // Nothing is due on an idle kept connection: readable means closed, reset, or out of step -- over in each case.
    pollfd entry{.fd = jsonSock, .events = POLLIN, .revents = 0};
    if (poll(&entry, 1, 0) <= 0) {
        return false;
    }
    JsonDisconnect();
    return true;
}

[[nodiscard]] auto cHyperionClient::JsonRequest(std::string_view body, std::string &response, std::string &failure,
                                                const std::atomic<bool> &abort) -> bool {
    const auto address = ParseHyperionServer(server);
    if (!address) {
        failure = "malformed address";
        return false;
    }
    const bool bracket = address->host.find(':') != std::string_view::npos;
    const std::string request =
        std::format("POST /json-rpc HTTP/1.1\r\nHost: {}{}{}:{}\r\nContent-Type: "
                    "application/json\r\nContent-Length: {}\r\n\r\n{}",
                    bracket ? "[" : "", address->host, bracket ? "]" : "", HYPERION_JSON_PORT, body.size(), body);
    const uint64_t deadlineMs = cTimeMs::Now() + HYPERION_JSON_TIMEOUT_MS;
    // A kept connection Hyperion closed meanwhile fails before any answer byte: one more try on a new one.
    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool kept = jsonSock >= 0;
        if (!kept) {
            jsonSock = OpenTcp(server, HYPERION_JSON_PORT, abort, failure);
            if (jsonSock < 0) {
                return false;
            }
        }
        bool answered = false;
        bool keep = true;
        if (HttpExchange(jsonSock, request, deadlineMs, abort, response, failure, answered, keep)) {
            if (!keep) {
                JsonDisconnect();
            }
            return true;
        }
        JsonDisconnect();
        if (!kept || answered || abort.load(std::memory_order_acquire)) {
            return false;
        }
    }
    return false;
}

auto cHyperionClient::ListEffects() -> void {
    effectsListed = true; // tried on this server; an opening effect menu asks again
    std::string response;
    std::string failure;
    if (!JsonRequest(R"({"command":"serverinfo"})", response, failure, stopping)) {
        ReportJsonFailure(failure);
        return;
    }
    auto names = ParseEffectNames(response);
    if (!names) {
        ReportJsonFailure("malformed serverinfo answer");
        return;
    }
    jsonFailure.clear();
    const size_t count = names->size();
    if (vaapiConfig.SetHyperionEffects(std::move(*names))) { // asked again every time the menu opens
        dsyslog("vaapivideo/hyperion: server offers %zu effects", count);
    }
}

auto cHyperionClient::ReportJsonFailure(std::string_view failure) -> void {
    if (failure != jsonFailure && !stopping.load(std::memory_order_acquire)) {
        esyslog("vaapivideo/hyperion: JSON-RPC on port %.*s failed: %.*s", static_cast<int>(HYPERION_JSON_PORT.size()),
                HYPERION_JSON_PORT.data(), static_cast<int>(failure.size()), failure.data());
        jsonFailure = failure;
    }
    effectProblem = std::format("JSON-RPC on port {}: {}", HYPERION_JSON_PORT, failure);
    jsonRetryDueMs = cTimeMs::Now() + HYPERION_RECONNECT_MS;
    JsonDisconnect();
}

auto cHyperionClient::RunEffect(const std::string &name, uint64_t now) -> void {
    // Lost, it stays appliedEffect until cleared: a stop still clears it, should Hyperion run it after all.
    if (appliedEffect == name && !effectLost) {
        // Hyperion closing the kept connection means it went away, and the effect with it: start it again.
        if (jsonSock < 0 || JsonPeerClosed()) {
            isyslog("vaapivideo/hyperion: lost the connection -- starting effect '%s' again", name.c_str());
            effectLost = true;
            return;
        }
        if (effectVerifyDueMs == 0 || now < effectVerifyDueMs) {
            return;
        }
        effectVerifyDueMs = 0;
        std::string response;
        std::string failure;
        if (!JsonRequest(R"({"command":"serverinfo"})", response, failure, stopping)) {
            effectLost = true; // start it again once Hyperion answers
            ReportJsonFailure(failure);
            return;
        }
        if (const auto listed = EffectListed(response, HYPERION_PRIORITY, name); listed && !*listed) {
            dsyslog("vaapivideo/hyperion: effect '%s' is not on -- starting it again", name.c_str());
            effectLost = true;
            ++effectStarts;
        } else {
            effectStarts = 0;
        }
        return;
    }
    if (name == effectRefused || now < jsonRetryDueMs || now < effectStartDueMs) {
        return;
    }
    if (effectStarts >= HYPERION_EFFECT_START_LIMIT) {
        esyslog("vaapivideo/hyperion: effect '%s' does not stay on -- giving up", name.c_str());
        effectProblem = std::format("effect '{}' does not stay on", name);
        effectRefused = name;
        return;
    }
    const std::string body = std::format(R"({{"command":"effect","effect":{{"name":{}}},"priority":{},"origin":{}}})",
                                         JsonQuote(name), HYPERION_PRIORITY, JsonQuote(HYPERION_JSON_ORIGIN));
    std::string response;
    std::string failure;
    if (!JsonRequest(body, response, failure, stopping)) {
        ReportJsonFailure(failure);
        return;
    }
    jsonFailure.clear();
    if (const std::string error = JsonCommandError(response); !error.empty()) {
        esyslog("vaapivideo/hyperion: server refused effect '%s': %s", name.c_str(), error.c_str());
        effectProblem = std::format("Hyperion refused effect '{}': {}", name, error);
        effectRefused = name;
        return;
    }
    appliedEffect = name;
    effectProblem.clear();
    effectLost = false;
    effectVerifyDueMs = cTimeMs::Now() + HYPERION_EFFECT_VERIFY_MS;
    isyslog("vaapivideo/hyperion: started effect '%s'", name.c_str());
}

[[nodiscard]] auto cHyperionClient::StopEffect(const std::atomic<bool> &abort, std::string &failure) -> bool {
    if (appliedEffect.empty()) {
        return true;
    }
    // Clearing an empty priority succeeds too, so this also covers an effect gone with a Hyperion restart.
    const std::string clear = std::format(R"({{"command":"clear","priority":{}}})", HYPERION_PRIORITY);
    std::string response;
    if (!JsonRequest(clear, response, failure, abort)) {
        return false;
    }
    if (const std::string error = JsonCommandError(response); !error.empty()) {
        esyslog("vaapivideo/hyperion: server refused to stop effect '%s': %s", appliedEffect.c_str(), error.c_str());
    } else {
        // A frame the script sends before Hyperion's housekeeping drops the cleared priority revives it, frozen on
        // that frame (fade.py sends one after the stop, random.py fades on for 750 ms). So wait for the script to
        // end, then clear again.
        bool scriptRuns = true;
        const uint64_t giveUpMs = cTimeMs::Now() + HYPERION_EFFECT_END_TIMEOUT_MS;
        while (scriptRuns && cTimeMs::Now() < giveUpMs) {
            cCondWait::SleepMs(static_cast<int>(HYPERION_EFFECT_SETTLE_MS));
            if (!JsonRequest(R"({"command":"serverinfo"})", response, failure, abort)) {
                return false;
            }
            scriptRuns = EffectRunning(response, HYPERION_PRIORITY).value_or(false);
        }
        if (!JsonRequest(clear, response, failure, abort)) {
            return false;
        }
        isyslog("vaapivideo/hyperion: stopped effect '%s'", appliedEffect.c_str());
    }
    appliedEffect.clear();
    effectLost = false;
    effectVerifyDueMs = 0;
    return true;
}

// ============================================================================
// === TEST PATTERNS AND STATUS ===
// ============================================================================

namespace {

/// Paint @p picture into @p rgb (RGB24, image size) as the OSD draws it.
auto PaintTestPattern(const HyperionTestPicture &picture, std::span<uint8_t> rgb) -> void {
    constexpr int kBandX = HYPERION_IMAGE_WIDTH / HYPERION_TEST_BAND_DIVISOR;
    constexpr int kBandY = HYPERION_IMAGE_HEIGHT / HYPERION_TEST_BAND_DIVISOR;
    const HyperionTestRect marker =
        picture.markerStep >= 0
            ? HyperionTestMarkerRect(picture.markerStep, HYPERION_IMAGE_WIDTH, HYPERION_IMAGE_HEIGHT)
            : HyperionTestRect{};
    auto out = rgb.begin();
    for (int row = 0; row < HYPERION_IMAGE_HEIGHT; ++row) {
        for (int col = 0; col < HYPERION_IMAGE_WIDTH; ++col) {
            uint32_t color = picture.center;
            if (row >= marker.top && row < marker.bottom && col >= marker.left && col < marker.right) {
                color = picture.marker;
            } else if (row < kBandY) {
                color = picture.top;
            } else if (row >= HYPERION_IMAGE_HEIGHT - kBandY) {
                color = picture.bottom;
            } else if (col < kBandX) {
                color = picture.left;
            } else if (col >= HYPERION_IMAGE_WIDTH - kBandX) {
                color = picture.right;
            }
            *out++ = static_cast<uint8_t>(color >> 16U);
            *out++ = static_cast<uint8_t>(color >> 8U);
            *out++ = static_cast<uint8_t>(color);
        }
    }
}

} // namespace

auto cHyperionClient::PublishStatus(HyperionActivity activity, std::string_view problem) -> void {
    if (activity != HyperionActivity::Failing) {
        problem = {};
    }
    if (activity == published.activity && problem == published.problem) {
        return;
    }
    published.activity = activity;
    published.problem = problem;
    vaapiConfig.SetHyperionStatus(published);
}

auto cHyperionClient::RunTest(uint32_t code, uint64_t now) -> void {
    PreparePackets();
    if (code != testShown) {
        PaintTestPattern(HyperionTestPictureOfCode(code),
                         std::span{imagePacket}.subspan(imagePixelOffset, HYPERION_RGB_BYTES));
        testShown = code;
        imageSerial = 0; // imagePacket no longer holds the picture on screen
        imageUnsent = true;
    }
    if (sock < 0) {
        if (now < retryDueMs) {
            return;
        }
        if (!Connect()) {
            retryDueMs = cTimeMs::Now() + HYPERION_RECONNECT_MS;
            return;
        }
    }
    // A new phase at once; an unchanged one repeated like a still picture.
    if ((imageUnsent || now - lastSendMs >= HYPERION_KEEPALIVE_MS) && SendImage()) {
        imageUnsent = false;
    }
}

// ============================================================================
// === CAPTURE ===
// ============================================================================

namespace {

/// Y'CbCr -> R'G'B' gains for 8-bit limited range in 16.16 fixed point, derived from a matrix's luma weights. Integer
/// math converts a picture several times faster than float, at most one step apart.
struct YuvToRgb {
    int32_t cbB; ///< Cb into B
    int32_t cbG; ///< Cb out of G
    int32_t crG; ///< Cr out of G
    int32_t crR; ///< Cr into R
    int32_t y;   ///< Luma gain
};

/// The gains of the matrix with luma weights @p kr and @p kb.
[[nodiscard]] constexpr auto MakeYuvToRgb(double kr, double kb) noexcept -> YuvToRgb {
    const double kg = 1.0 - kr - kb;
    constexpr double kChromaGain = 255.0 / 224.0;
    // Truncated, as std::lround is constexpr only from C++23: an output byte moves by one step at most.
    constexpr auto toFixed = [](double gain) -> int32_t { return static_cast<int32_t>(gain * 65536.0); };
    return {.cbB = toFixed(2.0 * (1.0 - kb) * kChromaGain),
            .cbG = toFixed(2.0 * kb * (1.0 - kb) / kg * kChromaGain),
            .crG = toFixed(2.0 * kr * (1.0 - kr) / kg * kChromaGain),
            .crR = toFixed(2.0 * (1.0 - kr) * kChromaGain),
            .y = toFixed(255.0 / 219.0)};
}

constexpr YuvToRgb HYPERION_BT2020_TO_RGB = MakeYuvToRgb(0.2627, 0.0593); ///< HDR passthrough surfaces
constexpr YuvToRgb HYPERION_BT709_TO_RGB = MakeYuvToRgb(0.2126, 0.0722);  ///< SDR surfaces

/// Per-channel transfer of SDR and HLG pictures: none, as HLG is made to be watched on SDR screens.
constexpr std::array<uint8_t, 256> HYPERION_IDENTITY_LUT = []() -> std::array<uint8_t, 256> {
    std::array<uint8_t, 256> lut{};
    for (size_t i = 0; i < lut.size(); ++i) {
        lut.at(i) = static_cast<uint8_t>(i);
    }
    return lut;
}();

/// Average the downloaded NV12 picture down to @p rgb (unpadded RGB24 rows) and apply @p lut per channel. Each pixel
/// averages its square of luma samples and the chroma pairs under it in the coded values, as an area scaler does.
auto ConvertToRgb(const AVFrame &nv12, const YuvToRgb &matrix, const std::array<uint8_t, 256> &lut,
                  std::span<uint8_t> rgb) -> void {
    constexpr int kBox = HYPERION_SUPERSAMPLE;
    constexpr int kChromaBox = kBox / 2;
    constexpr int kLumaShift = std::countr_zero(static_cast<unsigned>(kBox * kBox)); // the sums divide by shifts
    constexpr int kChromaShift = std::countr_zero(static_cast<unsigned>(kChromaBox * kChromaBox));
    static_assert(std::has_single_bit(static_cast<unsigned>(kBox)) && kBox >= 2);
    constexpr int32_t kHalf = 1 << 15; // rounds the 16.16 sums
    // C++20 shifts negative values arithmetically; the uint8_t index keeps at() free of a range check.
    const auto toByte = [&lut](int32_t value) -> uint8_t {
        return lut.at(static_cast<uint8_t>(std::clamp(value >> 16, 0, 255)));
    };
    auto out = rgb.begin();
    for (int row = 0; row < HYPERION_IMAGE_HEIGHT; ++row) {
        for (int col = 0; col < HYPERION_IMAGE_WIDTH; ++col) {
            int32_t luma = 0;
            for (int line = row * kBox; line < (row + 1) * kBox; ++line) {
                const uint8_t *samples = nv12.data[0] + (static_cast<ptrdiff_t>(line) * nv12.linesize[0]) +
                                         (static_cast<ptrdiff_t>(col) * kBox);
                for (int i = 0; i < kBox; ++i) {
                    luma += samples[i];
                }
            }
            int32_t cb = 0;
            int32_t cr = 0;
            for (int line = row * kChromaBox; line < (row + 1) * kChromaBox; ++line) {
                const uint8_t *pairs = nv12.data[1] + (static_cast<ptrdiff_t>(line) * nv12.linesize[1]) +
                                       (static_cast<ptrdiff_t>(col) * kChromaBox * 2);
                for (int i = 0; i < kChromaBox * 2; i += 2) {
                    cb += pairs[i];
                    cr += pairs[i + 1];
                }
            }
            cb -= 128 << kChromaShift;
            cr -= 128 << kChromaShift;
            const int32_t y = (matrix.y * (luma - (16 << kLumaShift))) >> kLumaShift;
            *out++ = toByte(y + ((matrix.crR * cr) >> kChromaShift) + kHalf);
            *out++ = toByte(y - (((matrix.cbG * cb) + (matrix.crG * cr)) >> kChromaShift) + kHalf);
            *out++ = toByte(y + ((matrix.cbB * cb) >> kChromaShift) + kHalf);
        }
    }
}

/// Per-channel transfer of PQ pictures to SDR: absolute levels against BT.2408's 203 cd/m^2 reference, linear up to
/// 75 % of it, then a soft roll-off so highlights keep detail; BT.1886 gamma out. BT.2020 primaries pass as BT.709,
/// leaving HDR colors slightly undersaturated.
[[nodiscard]] auto PqToSdrLut() -> const std::array<uint8_t, 256> & {
    static const std::array<uint8_t, 256> lut = []() -> std::array<uint8_t, 256> {
        // SMPTE ST 2084 constants.
        constexpr double kM1 = 2610.0 / 16384.0;
        constexpr double kM2 = 2523.0 / 4096.0 * 128.0;
        constexpr double kC1 = 3424.0 / 4096.0;
        constexpr double kC2 = 2413.0 / 4096.0 * 32.0;
        constexpr double kC3 = 2392.0 / 4096.0 * 32.0;
        constexpr double kPeakNits = 10000.0;
        constexpr double kSdrWhiteNits = 203.0;
        constexpr double kKnee = 0.75; // linear level, relative to the reference, where the roll-off starts

        std::array<uint8_t, 256> table{};
        for (size_t i = 0; i < table.size(); ++i) {
            const double p = std::pow(static_cast<double>(i) / 255.0, 1.0 / kM2);
            double linear = kPeakNits * std::pow(std::max(p - kC1, 0.0) / (kC2 - (kC3 * p)), 1.0 / kM1) / kSdrWhiteNits;
            if (linear > kKnee) {
                linear = kKnee + ((1.0 - kKnee) * (1.0 - std::exp((kKnee - linear) / (1.0 - kKnee))));
            }
            table.at(i) = static_cast<uint8_t>(std::lround(std::clamp(std::pow(linear, 1.0 / 2.4), 0.0, 1.0) * 255.0));
        }
        return table;
    }();
    return lut;
}

} // namespace

[[nodiscard]] auto cHyperionClient::Capture(const AVFrame &frame, StreamHdrKind hdrKind) -> bool {
    if (frame.format != AV_PIX_FMT_VAAPI) [[unlikely]] {
        ReportCaptureFailure("capture", "not a VAAPI surface");
        return false;
    }
    // A refused setup is retried now and then, not every frame: a driver may refuse only for a while.
    if (!scaledFrame && !InitScaler()) [[unlikely]] {
        ReleaseScaler();
        captureRetryDueMs = cTimeMs::Now() + HYPERION_SCALER_RETRY_MS;
        return false;
    }
    PreparePackets();

    // Scale only, same color standard in and out: matrix and range stay the stream's, for ConvertToRgb().
    const bool hdr = hdrKind != StreamHdrKind::Sdr;
    const VAProcColorStandardType standard = hdr ? VAProcColorStandardBT2020 : VAProcColorStandardBT709;
    const VARectangle region{
        .x = 0, .y = 0, .width = static_cast<uint16_t>(frame.width), .height = static_cast<uint16_t>(frame.height)};
    // FFmpeg VAAPI ABI: data[3] carries the VASurfaceID as pointer bits, not an address.
    VAProcPipelineParameterBuffer params{};
    params.surface = static_cast<VASurfaceID>(std::bit_cast<uintptr_t>(frame.data[3]));
    params.surface_region = &region;
    params.surface_color_standard = standard;
    params.output_color_standard = standard;
    params.filter_flags = VA_FILTER_SCALING_FAST;
    params.input_color_properties.color_range = VA_SOURCE_RANGE_REDUCED;
    params.output_color_properties.color_range = VA_SOURCE_RANGE_REDUCED;
    const auto target = static_cast<VASurfaceID>(std::bit_cast<uintptr_t>(scaledFrame->data[3]));

    {
        // One VADisplay must not be driven from two threads at once (cVaapiDisplay::GetVaDriverMutex()). The small
        // blit holds the lock for a fraction of the display's own PRIME export.
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        VABufferID buffer = VA_INVALID_ID;
        VAStatus status = vaCreateBuffer(vaDisplay, vaContext, VAProcPipelineParameterBufferType, sizeof(params), 1,
                                         &params, &buffer);
        if (status == VA_STATUS_SUCCESS) {
            status = vaBeginPicture(vaDisplay, vaContext, target);
            if (status == VA_STATUS_SUCCESS) {
                status = vaRenderPicture(vaDisplay, vaContext, &buffer, 1);
                const VAStatus endStatus = vaEndPicture(vaDisplay, vaContext);
                status = status == VA_STATUS_SUCCESS ? endStatus : status;
            }
            if (const VAStatus destroyStatus = vaDestroyBuffer(vaDisplay, buffer); status == VA_STATUS_SUCCESS) {
                status = destroyStatus;
            }
        }
        if (status != VA_STATUS_SUCCESS) [[unlikely]] {
            ReportCaptureFailure("VPP scale", vaErrorStr(status));
            return false;
        }
        if (const int ret = av_hwframe_transfer_data(downloadFrame.get(), scaledFrame.get(), 0); ret < 0) [[unlikely]] {
            ReportCaptureFailure("download", AvErr(ret).data());
            return false;
        }
    }
    captureFailing = false;

    ConvertToRgb(*downloadFrame, hdr ? HYPERION_BT2020_TO_RGB : HYPERION_BT709_TO_RGB,
                 hdrKind == StreamHdrKind::Hdr10 ? PqToSdrLut() : HYPERION_IDENTITY_LUT,
                 std::span{imagePacket}.subspan(imagePixelOffset, HYPERION_RGB_BYTES));
    return true;
}

[[nodiscard]] auto cHyperionClient::InitScaler() -> bool {
    framesRef.reset(av_hwframe_ctx_alloc(hwDevice.get()));
    downloadFrame.reset(av_frame_alloc());
    std::unique_ptr<AVFrame, FreeAVFrame> surface{av_frame_alloc()};
    if (!framesRef || !downloadFrame || !surface) [[unlikely]] {
        ReportCaptureFailure("VPP setup", "out of memory");
        return false;
    }
    auto *frames = HwFramesContextOf(framesRef.get());
    frames->format = AV_PIX_FMT_VAAPI;
    frames->sw_format = AV_PIX_FMT_NV12;
    frames->width = HYPERION_VPP_WIDTH;
    frames->height = HYPERION_VPP_HEIGHT;
    frames->initial_pool_size = 1;
    vaDisplay = static_cast<AVVAAPIDeviceContext *>(frames->device_ctx->hwctx)->display;

    downloadFrame->format = AV_PIX_FMT_NV12;
    downloadFrame->width = HYPERION_VPP_WIDTH;
    downloadFrame->height = HYPERION_VPP_HEIGHT;
    if (const int ret = av_frame_get_buffer(downloadFrame.get(), 0); ret < 0) [[unlikely]] {
        ReportCaptureFailure("download buffer", AvErr(ret).data());
        return false;
    }

    // The same sequence as FFmpeg's VPP filters (frames pool, config, context on its surface): a VPP context made
    // any other way on FFmpeg's VADisplay has broken later contexts on iHD (see ProbeGpuCaps()).
    const cMutexLock vaLock(&display->GetVaDriverMutex());
    if (const int ret = av_hwframe_ctx_init(framesRef.get()); ret < 0) [[unlikely]] {
        ReportCaptureFailure("surface pool", AvErr(ret).data());
        return false;
    }
    if (const int ret = av_hwframe_get_buffer(framesRef.get(), surface.get(), 0); ret < 0) [[unlikely]] {
        ReportCaptureFailure("surface", AvErr(ret).data());
        return false;
    }
    auto target = static_cast<VASurfaceID>(std::bit_cast<uintptr_t>(surface->data[3]));
    if (const VAStatus status = vaCreateConfig(vaDisplay, VAProfileNone, VAEntrypointVideoProc, nullptr, 0, &vaConfig);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        vaConfig = VA_INVALID_ID;
        ReportCaptureFailure("VPP config", vaErrorStr(status));
        return false;
    }
    if (const VAStatus status = vaCreateContext(vaDisplay, vaConfig, HYPERION_VPP_WIDTH, HYPERION_VPP_HEIGHT,
                                                VA_PROGRESSIVE, &target, 1, &vaContext);
        status != VA_STATUS_SUCCESS) [[unlikely]] {
        vaContext = VA_INVALID_ID;
        ReportCaptureFailure("VPP context", vaErrorStr(status));
        return false;
    }
    scaledFrame = std::move(surface);
    dsyslog("vaapivideo/hyperion: VPP scaler ready -- nv12 %dx%d averaged to %dx%d", HYPERION_VPP_WIDTH,
            HYPERION_VPP_HEIGHT, HYPERION_IMAGE_WIDTH, HYPERION_IMAGE_HEIGHT);
    return true;
}

auto cHyperionClient::ReleaseScaler() -> void {
    downloadFrame.reset();
    if (!framesRef) {
        return;
    }
    // Under the driver lock like their creation: the pool destroys its surface with the last reference.
    const cMutexLock vaLock(&display->GetVaDriverMutex());
    if (vaContext != VA_INVALID_ID) {
        if (const VAStatus status = vaDestroyContext(vaDisplay, vaContext); status != VA_STATUS_SUCCESS) {
            esyslog("vaapivideo/hyperion: vaDestroyContext failed: %s", vaErrorStr(status));
        }
        vaContext = VA_INVALID_ID;
    }
    if (vaConfig != VA_INVALID_ID) {
        if (const VAStatus status = vaDestroyConfig(vaDisplay, vaConfig); status != VA_STATUS_SUCCESS) {
            esyslog("vaapivideo/hyperion: vaDestroyConfig failed: %s", vaErrorStr(status));
        }
        vaConfig = VA_INVALID_ID;
    }
    scaledFrame.reset();
    framesRef.reset();
}

auto cHyperionClient::ReportCaptureFailure(const char *what, const char *why) -> void {
    if (!captureFailing) {
        esyslog("vaapivideo/hyperion: %s failed: %s -- capture paused", what, why);
        captureFailing = true;
    }
    captureRetryDueMs = cTimeMs::Now() + HYPERION_CAPTURE_RETRY_MS;
}
