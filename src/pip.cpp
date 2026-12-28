// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file pip.cpp
 * @brief Picture in picture: receiver, decoder and pacing of the second channel.
 *
 * - Tuner thread: cPipReceiver::Receive() copies the TS packets of the video PID.
 * - PIP thread: TS -> PES -> parser -> decoder -> filter chain -> due time.
 * - Display thread: cVaapiDisplay::BlendPip() draws the due picture into the main one.
 */

#include "pip.h"
#include "common.h"
#include "config.h"
#include "decoder.h"
#include "device.h"
#include "display.h"
#include "filter.h"
#include "pes.h"
#include "stream.h"

// C++ Standard Library
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/codec_id.h>
#include <libavcodec/packet.h>
#include <libavfilter/avfilter.h>
#include <libavutil/avutil.h>
#include <libavutil/buffer.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/rational.h>
}
#pragma GCC diagnostic pop

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/channels.h>
#include <vdr/config.h>
#include <vdr/device.h>
#include <vdr/i18n.h>
#include <vdr/receiver.h>
#include <vdr/remux.h>
#include <vdr/ringbuffer.h>
#include <vdr/skins.h>
#include <vdr/thread.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

// --- Receiver ---
/// A window that stays black must not keep a tuner, but a CAM may need several seconds.
constexpr uint64_t PIP_FIRST_PICTURE_TIMEOUT_MS = 15000;
/// Only the next start ends a video PES: a feed that lost them would fill the memory. Far above any real picture.
constexpr int PIP_PES_MAX_BYTES = MEGABYTE(16);
/// VDR does not decrypt for MINPRIORITY, and zapcache uses the next one. Live TV and recordings outrank this.
constexpr int PIP_PRIORITY = MINPRIORITY + 2;
constexpr int PIP_READ_TIMEOUT_MS = 10; ///< Longest wait for TS packets: a small backlog does not wake the reader
constexpr int PIP_TS_BUFFER_BYTES = MEGABYTE(4); ///< More than a second of UHD

// --- Pacing ---
constexpr int64_t PIP_EARLY_MAX_MS = 2000;  ///< Only a PTS jump puts a picture this far ahead
constexpr int64_t PIP_LATE_MAX_MS = 100;    ///< A picture this late starts a new schedule
constexpr int64_t PIP_LEAD_MS = 100;        ///< How long before its due time the display gets a picture
constexpr int64_t PIP_START_DELAY_MS = 500; ///< Evens out the bursts of a variable bit rate

} // namespace

// ============================================================================
// === RECEIVER ===
// ============================================================================

/// The video PID of one channel. Receive() only copies, as the tuner thread must not wait.
class cPipReceiver : public cReceiver {
  public:
    explicit cPipReceiver(const cChannel &channel); ///< Not attached to a tuner yet
    ~cPipReceiver() noexcept override;              ///< Detaches first, or VDR aborts
    ///@{
    cPipReceiver(const cPipReceiver &) = delete; ///< VDR's device holds it by address: no copies, no moves
    cPipReceiver(cPipReceiver &&) noexcept = delete;
    auto operator=(const cPipReceiver &) -> cPipReceiver & = delete;
    auto operator=(cPipReceiver &&) noexcept -> cPipReceiver & = delete;
    ///@}

    /// Oldest TS packet, to be released with ReleasePacket(); empty after PIP_READ_TIMEOUT_MS without one.
    [[nodiscard]] auto GetPacket() -> std::span<const uint8_t>;
    auto ReleasePacket() -> void { buffer.Del(TS_SIZE); } ///< Drop the packet from GetPacket()
    [[nodiscard]] auto TakeOverflow() -> bool; ///< True once after packets were lost; the buffer is empty then

  protected:
    auto Receive(const uchar *Data, int Length) -> void override; ///< Tuner thread: store one TS packet

  private:
    cRingBufferLinear buffer;            ///< TS packets not read yet
    std::atomic<bool> overflowed{false}; ///< Packets are dropped until TakeOverflow()
};

cPipReceiver::cPipReceiver(const cChannel &channel)
    : cReceiver(&channel, PIP_PRIORITY), buffer(PIP_TS_BUFFER_BYTES, TS_SIZE, false, "vaapivideo/pip") {
    buffer.SetTimeouts(0, PIP_READ_TIMEOUT_MS);
    // Only the video. The CAM needs the channel ID, which SetPids() leaves alone.
    (void)SetPids(nullptr);
    (void)AddPid(channel.Vpid());
}

cPipReceiver::~cPipReceiver() noexcept { Detach(); }

[[nodiscard]] auto cPipReceiver::GetPacket() -> std::span<const uint8_t> {
    int count = 0;
    const uchar *data = buffer.Get(count);
    return data != nullptr && count >= TS_SIZE ? std::span<const uint8_t>{data, TS_SIZE} : std::span<const uint8_t>{};
}

auto cPipReceiver::Receive(const uchar *Data, int Length) -> void {
    if (Length != TS_SIZE || TsIsScrambled(Data) || overflowed.load(std::memory_order_acquire)) {
        return;
    }
    // Whole packets only: a part of one would misalign everything after it.
    if (buffer.Free() < Length) [[unlikely]] {
        overflowed.store(true, std::memory_order_release);
        return;
    }
    (void)buffer.Put(Data, Length);
}

[[nodiscard]] auto cPipReceiver::TakeOverflow() -> bool {
    if (!overflowed.load(std::memory_order_acquire)) [[likely]] {
        return false;
    }
    buffer.Clear();
    overflowed.store(false, std::memory_order_release);
    return true;
}

// ============================================================================
// === PICTURE IN PICTURE ===
// ============================================================================

cVaapiPip::cVaapiPip() : cThread("vaapivideo/pip") {}

cVaapiPip::~cVaapiPip() noexcept { Detach(); }

// ============================================================================
// === LIFECYCLE ===
// ============================================================================

auto cVaapiPip::Attach(cVaapiDisplay *displayArg, const VaapiContext *context) -> void {
    const cMutexLock lock(&controlMutex);
    display = displayArg;
    vaapiContext = context;
}

auto cVaapiPip::Detach() -> void {
    const cMutexLock lock(&controlMutex);
    CloseLocked();
    display = nullptr;
    vaapiContext = nullptr;
}

auto cVaapiPip::Poll() -> void {
    const cMutexLock lock(&controlMutex);
    if (!receiver) [[likely]] {
        return;
    }
    const char *reason = nullptr;
    if (!receiver->IsAttached()) {
        reason = trNOOP("the tuner is needed elsewhere");
    } else if (!hasPicture.load(std::memory_order_acquire) &&
               cTimeMs::Now() - openedMs > PIP_FIRST_PICTURE_TIMEOUT_MS) {
        reason = trNOOP("no picture");
    }
    if (reason == nullptr) {
        return;
    }
    isyslog("vaapivideo/pip: closing -- channel='%s', %s", channelLabel.c_str(), reason);
    CloseLocked();
    Skins.QueueMessage(mtWarning, std::format("{}: {}", tr("Picture in picture"), tr(reason)).c_str());
}

// ============================================================================
// === WINDOW CONTROL ===
// ============================================================================

namespace {

/// StepChannel() from @p start, around the end of the list if VDR's own channel keys do so; null without a match.
[[nodiscard]] auto FindNextChannel(const cChannels &channels, const cChannel *start, int direction)
    -> const cChannel * {
    bool wrapped = Setup.ChannelsWrap == 0;
    for (const cChannel *channel = start; channel != nullptr;) {
        channel = direction > 0 ? channels.Next(channel) : channels.Prev(channel);
        if (channel == nullptr && !wrapped) {
            channel = direction > 0 ? channels.First() : channels.Last();
            wrapped = true;
        }
        if (channel == nullptr || channel == start) {
            break;
        }
        if (!channel->GroupSep() && channel->Vpid() != 0 &&
            cDevice::GetDevice(channel, PIP_PRIORITY, /*LiveView=*/false, /*Query=*/true) != nullptr) {
            return channel;
        }
    }
    return nullptr;
}

/// Switch live TV to @p channelID; ends a replay, as every channel switch in VDR.
[[nodiscard]] auto SwitchMainChannel(const tChannelID &channelID) -> bool {
    LOCK_CHANNELS_READ;
    const cChannel *channel = Channels->GetByChannelID(channelID);
    return channel != nullptr && cDevice::PrimaryDevice()->SwitchChannel(channel, true);
}

} // namespace

auto cVaapiPip::Close() -> void {
    const cMutexLock lock(&controlMutex);
    if (receiver) {
        isyslog("vaapivideo/pip: closing -- channel='%s'", channelLabel.c_str());
    }
    CloseLocked();
}

auto cVaapiPip::CloseLocked() -> void {
    if (!receiver) {
        return;
    }
    stopping.store(true, std::memory_order_release);
    wakeup.Signal();
    // hasExited, as Active() orders no memory access; Active(), as Start() ignores a thread still running.
    while (!hasExited.load(std::memory_order_acquire) || Active()) {
        cCondWait::SleepMs(1);
    }
    receiver.reset();
    display->ClearPip();
    channelLabel.clear();
}

[[nodiscard]] auto cVaapiPip::CycleCorner() -> PipResult {
    const cMutexLock lock(&controlMutex);
    if (!receiver) {
        return PipResult::NotOpen;
    }
    const int next = static_cast<int>(position.load(std::memory_order_relaxed)) + 1;
    position.store(static_cast<PipPosition>(next % CONFIG_PIP_POSITION_COUNT), std::memory_order_relaxed);
    return PipResult::Ok;
}

[[nodiscard]] auto cVaapiPip::GetChannelLabel() const -> std::string {
    const cMutexLock lock(&controlMutex);
    return channelLabel;
}

[[nodiscard]] auto cVaapiPip::GetStatus() const -> std::string {
    const cMutexLock lock(&controlMutex);
    if (!receiver) {
        return "off";
    }
    const cMutexLock descriptionLock(&descriptionMutex);
    return std::format("on -- channel='{}' position='{}' video='{}'", channelLabel,
                       PipPositionName(position.load(std::memory_order_relaxed)),
                       hasPicture.load(std::memory_order_acquire) ? videoDescription : std::string{"none yet"});
}

[[nodiscard]] auto cVaapiPip::Open(const tChannelID &channelID) -> PipResult {
    LOCK_CHANNELS_READ;
    const cMutexLock lock(&controlMutex);
    const bool wasOpen = receiver != nullptr;
    const cChannel *previous = Channels->GetByChannelID(channelId);
    if (!wasOpen) {
        ResetPosition();
    }
    const PipResult result = OpenLocked(Channels->GetByChannelID(channelID));
    if (wasOpen && !receiver) {
        (void)OpenLocked(previous);
    }
    return result;
}

[[nodiscard]] auto cVaapiPip::OpenLocked(const cChannel *channel) -> PipResult {
    if (display == nullptr) {
        return PipResult::NoDevice;
    }
    if (channel == nullptr || channel->GroupSep()) {
        return PipResult::NoChannel;
    }
    if (channel->Vpid() == 0) {
        return PipResult::NoVideo;
    }
    CloseLocked(); // its tuner may be the one the new channel needs
    cDevice *tuner = cDevice::GetDevice(channel, PIP_PRIORITY, /*LiveView=*/false);
    if (tuner == nullptr || !tuner->SwitchChannel(channel, false)) {
        return PipResult::NoTuner;
    }
    receiver = std::make_unique<cPipReceiver>(*channel);
    if (!tuner->AttachReceiver(receiver.get())) [[unlikely]] {
        receiver.reset();
        return PipResult::NoTuner;
    }

    channelId = channel->GetChannelID();
    channelLabel = std::format("{} {}", channel->Number(), channel->Name());
    hasPicture.store(false, std::memory_order_relaxed);
    openedMs = cTimeMs::Now();
    stopping.store(false, std::memory_order_release);
    hasExited.store(false, std::memory_order_release);
    if (!Start()) [[unlikely]] {
        esyslog("vaapivideo/pip: failed to start the thread");
        hasExited.store(true, std::memory_order_release); // no Action() to set it
        CloseLocked();
        return PipResult::NoDevice;
    }
    isyslog("vaapivideo/pip: opened channel '%s' -- device=%d", channelLabel.c_str(), tuner->DeviceNumber() + 1);
    return PipResult::Ok;
}

auto cVaapiPip::ResetPosition() -> void {
    position.store(vaapiConfig.pipPosition.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

auto cVaapiPip::Retune(const cChannel &channel) -> void {
    const cMutexLock lock(&controlMutex);
    if (receiver && channel.GetChannelID() == channelId) {
        (void)OpenLocked(&channel);
    }
}

[[nodiscard]] auto cVaapiPip::Show() -> PipResult {
    tChannelID wanted;
    {
        const cMutexLock lock(&controlMutex);
        if (!receiver) {
            return PipResult::NotOpen;
        }
        wanted = channelId;
        CloseLocked();
    }
    return SwitchMainChannel(wanted) ? PipResult::Ok : PipResult::NoTuner;
}

[[nodiscard]] auto cVaapiPip::StepChannel(int direction) -> PipResult {
    LOCK_CHANNELS_READ;
    const cMutexLock lock(&controlMutex);
    if (display == nullptr) {
        return PipResult::NoDevice;
    }
    const bool wasOpen = receiver != nullptr;
    const cChannel *start =
        wasOpen ? Channels->GetByChannelID(channelId) : Channels->GetByNumber(cDevice::CurrentChannel());
    CloseLocked(); // first, as its tuner counts as free then
    if (!wasOpen) {
        ResetPosition();
    }
    const cChannel *next = FindNextChannel(*Channels, start, direction);
    const PipResult result = next != nullptr ? OpenLocked(next) : PipResult::NoTuner;
    if (wasOpen && !receiver) {
        (void)OpenLocked(start);
    }
    return result;
}

[[nodiscard]] auto cVaapiPip::Swap() -> PipResult {
    const cDevice *primary = cDevice::PrimaryDevice();
    if (primary->Replaying() && !primary->Transferring()) {
        return PipResult::Replay;
    }
    tChannelID mainId;
    tChannelID pipId;
    {
        LOCK_CHANNELS_READ;
        const cMutexLock lock(&controlMutex);
        if (!receiver) {
            return PipResult::NotOpen;
        }
        if (const cChannel *channel = Channels->GetByNumber(cDevice::CurrentChannel()); channel != nullptr) {
            mainId = channel->GetChannelID();
        }
        pipId = channelId;
        CloseLocked();
    }
    const bool switched = SwitchMainChannel(pipId);
    LOCK_CHANNELS_READ;
    const cMutexLock lock(&controlMutex);
    const PipResult opened = OpenLocked(Channels->GetByChannelID(switched ? mainId : pipId));
    return switched ? opened : PipResult::NoTuner;
}

[[nodiscard]] auto cVaapiPip::Toggle(bool keepOpen) -> PipResult {
    LOCK_CHANNELS_READ;
    const cMutexLock lock(&controlMutex);
    if (!receiver) {
        ResetPosition();
        return OpenLocked(Channels->GetByNumber(cDevice::CurrentChannel()));
    }
    if (!keepOpen) {
        isyslog("vaapivideo/pip: closing -- channel='%s'", channelLabel.c_str());
        CloseLocked();
    }
    return PipResult::Ok;
}

// ============================================================================
// === cThread OVERRIDES ===
// ============================================================================

auto cVaapiPip::Action() -> void {
    decodedFrame.reset(av_frame_alloc());
    packet.reset(av_packet_alloc());
    if (!decodedFrame || !packet) [[unlikely]] {
        esyslog("vaapivideo/pip: out of memory");
        hasExited.store(true, std::memory_order_release);
        return;
    }
    codecFailed = false;
    tsToPes.Reset();
    int pesBytes = 0; // TS bytes since the last payload start

    while (!stopping.load(std::memory_order_acquire)) {
        if (receiver->TakeOverflow()) [[unlikely]] {
            dsyslog("vaapivideo/pip: TS buffer overflow -- starting again at the next keyframe");
            tsToPes.Reset();
            CloseCodec();
        }
        const std::span<const uint8_t> ts = receiver->GetPacket();
        if (ts.empty()) {
            continue;
        }
        // A video PES has no length: only the next start ends it.
        if (TsPayloadStart(ts.data())) {
            int length = 0;
            while (const uchar *pes = tsToPes.GetPes(length)) {
                DecodePes({pes, static_cast<size_t>(length)});
            }
            tsToPes.Reset();
            pesBytes = 0;
        }
        if (pesBytes < PIP_PES_MAX_BYTES) [[likely]] {
            tsToPes.PutTs(ts.data(), TS_SIZE);
            pesBytes += TS_SIZE;
        }
        receiver->ReleasePacket();
    }

    CloseCodec();
    hasExited.store(true, std::memory_order_release); // no member is used after this
}

// ============================================================================
// === DECODE ===
// ============================================================================

auto cVaapiPip::CloseCodec() -> void {
    parserCtx.reset();
    const cMutexLock vaLock(&display->GetVaDriverMutex()); // vaDestroyContext() and the graph teardown
    codecCtx.reset();
    filterChain.Reset();
    chainFormat = {};
    anchorPts = AV_NOPTS_VALUE;
    lastPts = AV_NOPTS_VALUE;
}

auto cVaapiPip::DecodePacket(const AVPacket *accessUnit) -> void {
    // Software decoding makes no VA calls and would keep the display waiting.
    cMutex *vaMutex = codecCtx->hw_device_ctx != nullptr ? &display->GetVaDriverMutex() : nullptr;
    bool sent = false;
    while (!sent && !stopping.load(std::memory_order_acquire)) {
        int ret = 0;
        {
            const cMutexLock vaLock(vaMutex);
            ret = avcodec_send_packet(codecCtx.get(), accessUnit);
        }
        if (ret != AVERROR(EAGAIN)) { // else the loop below makes room
            sent = true;
            if (ret < 0) [[unlikely]] {
                tsyslog("vaapivideo/pip: avcodec_send_packet failed: %s", AvErr(ret).data());
            }
        }
        bool received = false;
        while (true) {
            {
                const cMutexLock vaLock(vaMutex);
                av_frame_unref(decodedFrame.get());
                ret = avcodec_receive_frame(codecCtx.get(), decodedFrame.get());
            }
            if (ret < 0) {
                break;
            }
            received = true;
            ShowDecodedFrame();
        }
        if (!sent && !received) [[unlikely]] {
            break; // neither takes the packet nor returns a picture: drop it
        }
    }
}

auto cVaapiPip::DecodePes(std::span<const uint8_t> data) -> void {
    const PesPacket pes = ParsePes(data);
    if (!pes.isVideo || pes.payloadSize == 0) [[unlikely]] {
        return;
    }
    const std::span<const uint8_t> payload{pes.payload, pes.payloadSize};
    if (!codecCtx && !OpenCodec(payload)) {
        return;
    }

    std::span<const uint8_t> input = PadParserInput(parserInput, payload);
    int64_t pts = pes.pts;
    while (!input.empty() && !stopping.load(std::memory_order_acquire)) {
        uint8_t *unitData = nullptr;
        int unitSize = 0;
        const int parsed = av_parser_parse2(parserCtx.get(), codecCtx.get(), &unitData, &unitSize, input.data(),
                                            static_cast<int>(input.size()), pts, AV_NOPTS_VALUE, 0);
        if (parsed < 0 || (parsed == 0 && unitSize == 0)) [[unlikely]] {
            break;
        }
        input = input.subspan(static_cast<size_t>(parsed));
        pts = AV_NOPTS_VALUE; // belongs to the first access unit
        if (unitSize > 0) {
            // Not reference-counted: avcodec_send_packet() copies it.
            packet->data = unitData;
            packet->size = unitSize;
            packet->pts = parserCtx->pts;
            packet->dts = parserCtx->dts;
            DecodePacket(packet.get());
        }
    }
}

[[nodiscard]] auto cVaapiPip::OpenCodec(std::span<const uint8_t> payload) -> bool {
    if (codecFailed) [[unlikely]] {
        return false;
    }
    const AVCodecID codecId = DetectVideoCodec(payload);
    if (codecId == AV_CODEC_ID_NONE) {
        return false;
    }
    const VideoStreamInfo info = ProbeVideoSps(codecId, payload);
    if (!info.hasSps || (codecId == AV_CODEC_ID_MPEG2VIDEO && !info.hasInterlaceInfo)) {
        return false;
    }

    codecFailed = true; // until it is open
    const VideoDecoderChoice choice = SelectVideoDecoder(info, vaapiContext->caps);
    parserCtx.reset(av_parser_init(codecId));
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> decoder;
    if (choice.codec != nullptr) [[likely]] {
        decoder.reset(avcodec_alloc_context3(choice.codec));
    }
    if (!parserCtx || !decoder) [[unlikely]] {
        esyslog("vaapivideo/pip: no decoder for %s", avcodec_get_name(codecId));
        return false;
    }
    if (choice.hardware) {
        decoder->thread_count = 1; // the GPU parallelizes the decode itself
        decoder->get_format = SelectVaapiPixelFormat;
        decoder->hw_device_ctx = av_buffer_ref(vaapiContext->hwDeviceRef);
        if (decoder->hw_device_ctx == nullptr) [[unlikely]] {
            esyslog("vaapivideo/pip: out of memory");
            return false;
        }
    }
    if (const int ret = avcodec_open2(decoder.get(), choice.codec, nullptr); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/pip: failed to open %s: %s", choice.codec->name, AvErr(ret).data());
        return false;
    }
    codecCtx = std::move(decoder);
    codecFailed = false;
    streamInterlaced = info.streamInterlaced;
    return true;
}

[[nodiscard]] auto cVaapiPip::PrepareChain(AVFrame *frame) -> bool {
    uint32_t screenWidth = 0;
    uint32_t screenHeight = 0;
    display->GetOutputGeometry(screenWidth, screenHeight);
    const AspectRatio pixelAspect = display->GetOutputPixelAspect();
    const auto percent = static_cast<uint32_t>(vaapiConfig.pipSize.load(std::memory_order_relaxed));
    const StreamHdrKind hdrKind = display->GetActiveHdrKind();
    const ChainFormat wanted{
        .boxHeight = screenHeight * percent / 100,
        .boxWidth = screenWidth * percent / 100,
        .hdrKind = hdrKind,
        .hdrPassthrough = hdrKind != StreamHdrKind::Sdr && ClassifyHdrKind(frame) == hdrKind,
        .interlaced = chainFormat.interlaced || WantsDeinterlace(frame, streamInterlaced),
        .outputParDen = pixelAspect.den,
        .outputParNum = pixelAspect.num,
        .pixelFormat = ResolveSwPixelFormat(frame),
        .sarDen = frame->sample_aspect_ratio.den,
        .sarNum = frame->sample_aspect_ratio.num,
        .sourceHeight = frame->height,
        .sourceWidth = frame->width,
        .surfacePool = frame->hw_frames_ctx != nullptr ? frame->hw_frames_ctx->data : nullptr,
    };
    if (wanted == chainFormat) [[likely]] {
        return filterChain.IsBuilt(); // a failed build is not repeated
    }
    chainFormat = wanted;
    filterChain.Reset();
    // HDR of another kind counts as SDR: tone mapping it in software would keep several cores busy.
    const StreamHdrKind sdrToHdr = wanted.hdrPassthrough ? StreamHdrKind::Sdr : wanted.hdrKind;
    if (sdrToHdr != StreamHdrKind::Sdr && avfilter_get_by_name("zscale") == nullptr) [[unlikely]] {
        isyslog("vaapivideo/pip: hidden over %s video -- FFmpeg lacks the zscale filter",
                StreamHdrKindName(wanted.hdrKind));
        return false;
    }

    cVideoFilterChain::BuildParams params;
    params.fpsNum = codecCtx->framerate.num;
    params.fpsDen = codecCtx->framerate.den;
    params.hwDeviceRef = vaapiContext->hwDeviceRef;
    params.hwFramesRef = frame->hw_frames_ctx;
    params.streamInterlaced = wanted.interlaced;
    params.vaDriverMutex = &display->GetVaDriverMutex();
    params.outputWidth = wanted.boxWidth;
    params.outputHeight = wanted.boxHeight;
    params.outputParNum = wanted.outputParNum;
    params.outputParDen = wanted.outputParDen;
    params.hdrInfo.kind = wanted.hdrKind;
    params.hdrPassthrough = wanted.hdrPassthrough;
    params.sdrToHdr = sdrToHdr;
    params.deintMode = vaapiContext->caps.deintMode;
    params.deintModeMask = vaapiContext->caps.deintModeMask;
    params.trickMode = true; // frame-rate deinterlacing without denoise or sharpening will do for a small picture
    params.compactLog = true;
    return filterChain.Build(frame, params);
}

auto cVaapiPip::ShowDecodedFrame() -> void {
    AVFrame *frame = decodedFrame.get();
    if (frame->decode_error_flags != 0 || (frame->flags & AV_FRAME_FLAG_CORRUPT) != 0) [[unlikely]] {
        return;
    }
    const bool isField = ShowFieldAsFrame(codecCtx->codec_id, frame);
    ApplyColorDefaults(frame, frame->height * (isField ? 2 : 1));
    ContinuePts(frame);
    display->WaitForDecode(frame);

    FilterGraphToken graphToken; // before `pictures`, whose surfaces it has to outlive
    std::vector<std::unique_ptr<AVFrame, FreeAVFrame>> pictures;
    {
        const cMutexLock vaLock(&display->GetVaDriverMutex());
        if (!PrepareChain(frame)) [[unlikely]] {
            return;
        }
        if (const int ret = filterChain.SendFrame(frame); ret < 0) [[unlikely]] {
            tsyslog("vaapivideo/pip: filter chain refused a picture: %s", AvErr(ret).data());
            return;
        }
        graphToken = filterChain.GetCurrentGraphToken();
        while (true) {
            std::unique_ptr<AVFrame, FreeAVFrame> picture{av_frame_alloc()};
            if (!picture || filterChain.ReceiveFrame(picture.get()) < 0) {
                break;
            }
            pictures.push_back(std::move(picture));
        }
    }
    // Without the driver lock, as pacing waits.
    for (auto &picture : pictures) {
        QueuePicture(std::move(picture), graphToken);
    }
}

// ============================================================================
// === PACING ===
// ============================================================================

auto cVaapiPip::ContinuePts(AVFrame *frame) noexcept -> void {
    if (lastPts != AV_NOPTS_VALUE) [[likely]] {
        if (frame->pts != AV_NOPTS_VALUE) [[likely]] {
            frame->pts = lastPts + PtsDiff(lastPts & MAX33BIT, frame->pts);
        } else {
            const AVRational rate = codecCtx->framerate;
            frame->pts = lastPts + (rate.num > 0 && rate.den > 0 ? int64_t{PTSTICKS} * rate.den / rate.num
                                                                 : 40 * PTS_TICKS_PER_MS);
        }
    }
    lastPts = frame->pts;
}

auto cVaapiPip::QueuePicture(std::unique_ptr<AVFrame, FreeAVFrame> frame, const FilterGraphToken &graphToken) -> void {
    if (frame->pts == AV_NOPTS_VALUE) [[unlikely]] {
        return;
    }
    const auto nowMs = static_cast<int64_t>(cTimeMs::Now());
    int64_t dueMs = nowMs;
    if (anchorPts != AV_NOPTS_VALUE) [[likely]] {
        dueMs = static_cast<int64_t>(anchorMs) + ((frame->pts - anchorPts) / PTS_TICKS_PER_MS);
    }
    if (anchorPts == AV_NOPTS_VALUE || dueMs - nowMs < -PIP_LATE_MAX_MS || dueMs - nowMs > PIP_EARLY_MAX_MS)
        [[unlikely]] {
        // First picture, jump or gap: show it at once and start the schedule behind it.
        anchorPts = frame->pts;
        anchorMs = static_cast<uint64_t>(nowMs + PIP_START_DELAY_MS);
        dueMs = nowMs;
    }
    // Wait here, so that a backlog stays TS packets in the receiver instead of surfaces.
    for (int64_t waitMs = dueMs - PIP_LEAD_MS - nowMs; waitMs > 0;
         waitMs = dueMs - PIP_LEAD_MS - static_cast<int64_t>(cTimeMs::Now())) {
        if (stopping.load(std::memory_order_acquire)) {
            return;
        }
        (void)wakeup.Wait(static_cast<int>(waitMs));
    }

    const int width = frame->width;
    const int height = frame->height;
    auto picture = std::make_unique<cVaapiDisplay::PipPicture>();
    picture->dueMs = static_cast<uint64_t>(dueMs);
    picture->hdrKind = chainFormat.hdrKind;
    picture->position = position.load(std::memory_order_relaxed);
    picture->frame = std::make_unique<VaapiFrame>();
    picture->frame->graphToken = graphToken;
    picture->frame->avFrame = frame.release();
    display->SubmitPip(std::move(picture));

    if (!hasPicture.load(std::memory_order_relaxed)) [[unlikely]] {
        std::string summary = std::format(
            "{} {}x{}{} {}", avcodec_get_name(codecCtx->codec_id), chainFormat.sourceWidth, chainFormat.sourceHeight,
            chainFormat.interlaced ? " interlaced" : "", codecCtx->hw_device_ctx != nullptr ? "hardware" : "software");
        isyslog("vaapivideo/pip: first picture after %llums -- video='%s' window=%dx%d",
                static_cast<unsigned long long>(cTimeMs::Now() - openedMs), summary.c_str(), width, height);
        const cMutexLock lock(&descriptionMutex);
        videoDescription = std::move(summary);
        hasPicture.store(true, std::memory_order_release);
    }
}
