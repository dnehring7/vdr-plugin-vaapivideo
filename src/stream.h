// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file stream.h
 * @brief Elementary stream data model: codec detection, SPS probe, backend selection tables and IMediaSource.
 *
 * The VDR PES path and the libavformat mediaplayer both fill VideoStreamInfo and AudioStreamInfo. PES framing is in
 * pes.h.
 */

#ifndef VDR_VAAPIVIDEO_STREAM_H
#define VDR_VAAPIVIDEO_STREAM_H

#include "caps.h"
#include "common.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

// ============================================================================
// === TYPES ===
// ============================================================================

/// Audio elementary stream descriptor; designated initializers depend on the field order.
struct AudioStreamInfo {
    // Container framing for decoders without in-band configuration (raw PCM, WMA, ADPCM, APE); 0 = unknown, as on the
    // PES path.
    int64_t bitRate{0};                  ///< Container bit rate (WMA sizes its frames by it)
    int bitsPerCodedSample{0};           ///< Bits per coded sample (APE, ADPCM)
    int blockAlign{0};                   ///< Bytes per coded block (WMA, ADPCM)
    uint64_t channelMask{0};             ///< Container's native speaker mask; 0 = unknown
    int channels{0};                     ///< Source channel count: the input layout of such a decoder, else a hint
    AVCodecID codecId{AV_CODEC_ID_NONE}; ///< FFmpeg codec identifier
    const uint8_t *extradata{nullptr};   ///< Borrowed from the caller
    int extradataSize{0};                ///< Byte length of @c extradata
    int profile{AV_PROFILE_UNKNOWN};     ///< Container's codec profile (tells DTS-HD); unknown on the PES path
    int sampleRate{0};                   ///< Sample rate in Hz
};

/// Luma bit depth from the SPS or the container. It selects the decode backend (HEVC Main 10 or Main), not the output
/// format.
enum class BitDepth : uint8_t {
    k8 = 0,  ///< 8 bit
    k10 = 1, ///< 10 bit
};

/// Video elementary stream descriptor, filled by ProbeVideoSps() (PES path) or from AVCodecParameters (mediaplayer).
/// Chroma subsampling is tracked only where it picks the backend, as the VA-API pipeline is 4:2:0 only.
struct VideoStreamInfo {
    // --- Codec and coded format ---
    BitDepth bitDepth{BitDepth::k8};     ///< Luma bit depth
    AVCodecID codecId{AV_CODEC_ID_NONE}; ///< FFmpeg codec id
    int codedHeight{0};                  ///< Coded picture height (luma samples)
    int codedWidth{0};                   ///< Coded picture width (luma samples)
    const uint8_t *extradata{nullptr};   ///< Borrowed SPS/PPS/VPS; nullptr on the PES path
    int extradataSize{0};                ///< Byte length of @c extradata
    bool hasSps{false};                  ///< Values come from a parameter set or the container; false = a guess
    int level{0};                        ///< Codec level (level_idc or general_level_idc)
    bool mpeg2Chroma422{false};          ///< MPEG-2 with 4:2:2 chroma (422 or High profile): software decode only
    int profile{AV_PROFILE_UNKNOWN};     ///< Codec profile, such as AV_PROFILE_HEVC_MAIN_10

    // --- Frame rate, scan and 3D ---
    int fpsDen{1};                ///< Container frame rate denominator; 0 = unknown
    int fpsNum{0};                ///< Container frame rate numerator; 0 = unknown
    bool hasInterlaceInfo{false}; ///< True iff streamInterlaced comes from the bitstream or container
    uint32_t stereo3d{0};         ///< DRM_MODE_FLAG_3D_* layout the container declares; 0 = 2D
    bool streamInterlaced{false}; ///< Interlaced according to the sequence or container; forces deinterlacing

    // --- VUI color ---
    AVColorPrimaries colorPrimaries{AVCOL_PRI_UNSPECIFIED};             ///< VUI color primaries
    AVColorRange colorRange{AVCOL_RANGE_UNSPECIFIED};                   ///< VUI color range (Limited / Full)
    AVColorSpace colorspace{AVCOL_SPC_UNSPECIFIED};                     ///< VUI matrix coefficients
    AVColorTransferCharacteristic colorTransfer{AVCOL_TRC_UNSPECIFIED}; ///< VUI transfer function

    // --- HDR ---
    // Container HDR static metadata: VP9 and AV1 carry it here, not in the bitstream, and without it
    // HDR_OUTPUT_METADATA would get zeros.
    AVContentLightMetadata contentLight{};  ///< MaxCLL / MaxFALL
    bool hasContentLight{false};            ///< contentLight is valid
    bool hasMastering{false};               ///< mastering is valid
    AVMasteringDisplayMetadata mastering{}; ///< Display primaries + luminance
};

// ============================================================================
// === BACKEND SELECTION TABLES ===
// ============================================================================

/// One row of STREAM_VIDEO_BACKEND_TABLE. A new codec needs a GpuCaps flag, a row and a case in ProbeGpuCaps().
struct VideoBackendCap {
    AVCodecID codecId;   ///< Codec to match
    int profile;         ///< Profile to match; AV_PROFILE_UNKNOWN = any
    BitDepth bitDepth;   ///< Bit depth to match
    bool GpuCaps::*flag; ///< Set by ProbeGpuCaps() when the driver offers this combination
};

/// GpuCaps flag per codec, profile and bit depth: the first matching row wins, so the most specific go first.
inline constexpr std::array<VideoBackendCap, 11> STREAM_VIDEO_BACKEND_TABLE{{
    {.codecId = AV_CODEC_ID_MPEG2VIDEO,
     .profile = AV_PROFILE_UNKNOWN,
     .bitDepth = BitDepth::k8,
     .flag = &GpuCaps::hwMpeg2},
    {.codecId = AV_CODEC_ID_H264,
     .profile = AV_PROFILE_H264_HIGH_10,
     .bitDepth = BitDepth::k10,
     .flag = &GpuCaps::hwH264High10},
    {.codecId = AV_CODEC_ID_H264, .profile = AV_PROFILE_UNKNOWN, .bitDepth = BitDepth::k8, .flag = &GpuCaps::hwH264},
    {.codecId = AV_CODEC_ID_HEVC,
     .profile = AV_PROFILE_HEVC_MAIN_10,
     .bitDepth = BitDepth::k10,
     .flag = &GpuCaps::hwHevcMain10},
    {.codecId = AV_CODEC_ID_HEVC, .profile = AV_PROFILE_UNKNOWN, .bitDepth = BitDepth::k8, .flag = &GpuCaps::hwHevc},
    {.codecId = AV_CODEC_ID_AV1,
     .profile = AV_PROFILE_AV1_MAIN,
     .bitDepth = BitDepth::k10,
     .flag = &GpuCaps::hwAv1Main10},
    {.codecId = AV_CODEC_ID_AV1, .profile = AV_PROFILE_UNKNOWN, .bitDepth = BitDepth::k8, .flag = &GpuCaps::hwAv1},
    {.codecId = AV_CODEC_ID_VP9,
     .profile = AV_PROFILE_VP9_2,
     .bitDepth = BitDepth::k10,
     .flag = &GpuCaps::hwVp9Profile2},
    {.codecId = AV_CODEC_ID_VP9, .profile = AV_PROFILE_UNKNOWN, .bitDepth = BitDepth::k8, .flag = &GpuCaps::hwVp9},
    {.codecId = AV_CODEC_ID_VVC,
     .profile = AV_PROFILE_UNKNOWN,
     .bitDepth = BitDepth::k10,
     .flag = &GpuCaps::hwVvcMain10},
    {.codecId = AV_CODEC_ID_VVC, .profile = AV_PROFILE_UNKNOWN, .bitDepth = BitDepth::k8, .flag = &GpuCaps::hwVvc},
}};

// A null flag would silently select software decode.
static_assert(std::ranges::all_of(STREAM_VIDEO_BACKEND_TABLE,
                                  [](const VideoBackendCap &c) constexpr noexcept -> bool {
                                      return c.flag != nullptr;
                                  }),
              "STREAM_VIDEO_BACKEND_TABLE has a row with a null GpuCaps flag pointer");

/// Codecs with an IEC61937 wrapper (AC-4 and MPEG-H once FFmpeg's spdif muxer has one). DTS covers DTS-HD, which FFmpeg
/// tells apart only by profile. AudioSinkCaps::CanDecode() tells what the sink takes.
inline constexpr std::array<AVCodecID, 6> STREAM_AUDIO_PASSTHROUGH_TABLE{{
    AV_CODEC_ID_AC3,
    AV_CODEC_ID_EAC3,
    AV_CODEC_ID_DTS,
    AV_CODEC_ID_TRUEHD,
    AV_CODEC_ID_AC4,
    AV_CODEC_ID_MPEGH_3D_AUDIO,
}};

/// True iff @p codec is in STREAM_AUDIO_PASSTHROUGH_TABLE; the sink is not asked.
[[nodiscard]] auto IsPassthroughCapable(AVCodecID codec) noexcept -> bool;

/// AVCodecContext::get_format callback for VAAPI surfaces; without it FFmpeg may silently decode in software.
[[nodiscard]] auto SelectVaapiPixelFormat(AVCodecContext *ctx, const AVPixelFormat *formats) -> AVPixelFormat;

/// The GpuCaps member that gates hardware decode of @p info, read as caps.*(result); nullptr = software decode.
[[nodiscard]] auto SelectVideoBackendCap(const VideoStreamInfo &info) noexcept -> bool GpuCaps::*;

/// SelectVideoDecoder() result.
struct VideoDecoderChoice {
    const AVCodec *codec{}; ///< Null when FFmpeg has no decoder at all
    bool hardware{};        ///< @c codec runs on the GPU: open it with a hw_device_ctx and SelectVaapiPixelFormat()
};

/// The FFmpeg decoder for @p info, on the GPU where @p caps and FFmpeg both allow it.
[[nodiscard]] auto SelectVideoDecoder(const VideoStreamInfo &info, const GpuCaps &caps) noexcept -> VideoDecoderChoice;

// ============================================================================
// === CODEC DETECTION ===
// ============================================================================

/// DetectAudioCodec() verdict. Only a `chained` one lets cVaapiDevice::PlayAudio() confirm a fresh stream from one
/// payload; single-frame evidence (exact payload fill, Dolby head-span, lone DTS/TrueHD sync) needs two payloads.
struct AudioDetection {
    bool chained{false};                 ///< Two frame headers lie exactly one frame length apart
    AVCodecID codecId{AV_CODEC_ID_NONE}; ///< AV_CODEC_ID_NONE = nothing corroborated
    int sampleRate{48000};               ///< 48 kHz unless a TrueHD major sync names its own
};

/// Identify the audio codec of ES bytes (AC-3, E-AC-3, AAC, AAC-LATM, DTS, MP2, TrueHD). A short sync word counts only
/// when its frame length is corroborated, as compressed payload is full of them. AV_CODEC_ID_NONE means to wait for the
/// next payload.
[[nodiscard]] auto DetectAudioCodec(std::span<const uint8_t> data) noexcept -> AudioDetection;

/// Identify the video codec of ES bytes (HEVC, H.264, MPEG-2) by their start codes; AV_CODEC_ID_NONE when the evidence
/// is insufficient.
[[nodiscard]] auto DetectVideoCodec(std::span<const uint8_t> data) noexcept -> AVCodecID;

// ============================================================================
// === SPS PEEK ===
// ============================================================================

/// Minimal in-band parameter set peek.
///  - H.264 (NAL type 7): profile, level, bit depth
///  - HEVC (NAL type 33): profile, level, bit depth, coded size
///  - MPEG-2 (sequence_header + sequence_extension): coded size, progressive_sequence, 4:2:2 chroma
///
/// VUI color is not parsed. On an error or another codec hasSps stays false; callers then wait for an access unit with
/// parameter sets instead of guessing 8 bit.
[[nodiscard]] auto ProbeVideoSps(AVCodecID codec, std::span<const uint8_t> accessUnit) noexcept -> VideoStreamInfo;

// ============================================================================
// === MEDIA SOURCE ===
// ============================================================================

/// Kind of a packet from IMediaSource::ReadPacket(), as AVPacket::stream_index is private to the implementation.
enum class MediaPacketStream : uint8_t {
    Video,   ///< The video stream
    Audio,   ///< The selected audio track
    Subtitle ///< The selected subtitle track
};

/// Input source of the decoder pipeline, implemented over libavformat by the mediaplayer; the PES path (device.cpp)
/// bypasses it.
///
/// Contract:
///  - One cursor in demux order: per-stream reads would need side queues that drop packets when one stream runs ahead.
///  - AVPacket::pts is already rebased to VDR's 90 kHz.
///  - The consumer calls av_packet_unref().
///  - Callers serialize access.
class IMediaSource {
  public:
    IMediaSource() = default;                   ///< Interface: no state
    virtual ~IMediaSource() noexcept = default; ///< Virtual: callers delete through the interface
    ///@{
    IMediaSource(const IMediaSource &) = delete; ///< Implementations own I/O state: no copies, no moves
    IMediaSource(IMediaSource &&) noexcept = delete;
    auto operator=(const IMediaSource &) -> IMediaSource & = delete;
    auto operator=(IMediaSource &&) noexcept -> IMediaSource & = delete;
    ///@}

    // ========================================================================
    // === PACKET INPUT ===
    // ========================================================================
    /// Pull the next tracked packet: 0 with its kind in @p stream, AVERROR(EAGAIN) when none is ready yet (network
    /// source, interrupted read), AVERROR_EOF at the end of input, AVERROR_EXIT when stopped. @p out must be blank on
    /// entry, as for av_read_frame(), and stays blank on an error. Untracked streams are skipped.
    [[nodiscard]] virtual auto ReadPacket(AVPacket *out, MediaPacketStream &stream) -> int = 0;

    // ========================================================================
    // === STREAM INFO ===
    // ========================================================================
    /// Audio stream descriptor, valid after the implementation's Open(); an audio track switch replaces it.
    [[nodiscard]] virtual auto GetAudioInfo() const noexcept -> const AudioStreamInfo & = 0;
    /// Video stream descriptor, valid and stable after the implementation's Open().
    [[nodiscard]] virtual auto GetVideoInfo() const noexcept -> const VideoStreamInfo & = 0;
};

#endif // VDR_VAAPIVIDEO_STREAM_H
