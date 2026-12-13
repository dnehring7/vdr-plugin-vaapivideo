// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file stream.h
 * @brief Shared stream data model: codec detection, SPS probe, backend-selection
 *        tables, and the IMediaSource seam for the mediaplayer.
 *
 * Single home for "what is this elementary stream?": the VDR PES path and the
 * libavformat mediaplayer both fill VideoStreamInfo / AudioStreamInfo. Not here:
 * PES container framing (pes.h), DRM/VA-API details (display.h, decoder.h).
 */

#ifndef VDR_VAAPIVIDEO_STREAM_H
#define VDR_VAAPIVIDEO_STREAM_H

#include "caps.h"
#include "common.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

// ============================================================================
// === STREAM DATA MODEL ===
// ============================================================================

/// Audio elementary stream descriptor. Designated-initializer call sites (audio.cpp) depend on the
/// field order.
struct AudioStreamInfo {
    // Container framing, read only by decoders without in-band configuration (raw PCM, WMA, ADPCM, APE); 0 =
    // unknown, as on the PES path.
    int64_t bitRate{0};                  ///< Container bit rate (WMA sizes its frames by it)
    int bitsPerCodedSample{0};           ///< Bits per coded sample (APE, ADPCM)
    int blockAlign{0};                   ///< Bytes per coded block (WMA, ADPCM)
    uint64_t channelMask{0};             ///< Container's native speaker mask; 0 = unknown
    int channels{0};                     ///< Source channel count: the input layout of such a decoder, else a hint
    AVCodecID codecId{AV_CODEC_ID_NONE}; ///< FFmpeg codec identifier
    const uint8_t *extradata{nullptr};   ///< Non-owning; caller owns the buffer lifetime
    int extradataSize{0};                ///< Byte length of @c extradata
    int profile{AV_PROFILE_UNKNOWN};     ///< Container's codec profile (the DTS-HD flavor); unknown on the PES path
    int sampleRate{0};                   ///< Audio sample rate in Hz
};

/// Luma bit depth from the SPS or the container. Selects the decode backend (HEVC Main 10
/// versus Main), not the output format: filter.cpp emits P010 only for HDR passthrough and
/// downconverts 10-bit SDR to NV12.
enum class BitDepth : uint8_t {
    k8 = 0,
    k10 = 1,
};

/// Video elementary stream descriptor: everything the decoder needs to select a
/// backend and configure the filter chain. Filled by ProbeVideoSps() (PES path) or
/// from AVCodecParameters (mediaplayer). Numeric fields default to unknown/unspecified;
/// hasSps tells a partial guess from authoritative values. Chroma subsampling is tracked
/// only where it picks the backend: the VA-API pipeline is 4:2:0 only.
struct VideoStreamInfo {
    // --- Codec and coded format ---
    BitDepth bitDepth{BitDepth::k8};     ///< Luma bit-depth (drives backend selection)
    AVCodecID codecId{AV_CODEC_ID_NONE}; ///< FFmpeg codec id
    int codedHeight{0};                  ///< Coded picture height (luma samples)
    int codedWidth{0};                   ///< Coded picture width (luma samples)
    const uint8_t *extradata{nullptr};   ///< Non-owning init data (SPS/PPS/VPS concat); nullptr on PES path
    int extradataSize{0};                ///< Byte length of @c extradata
    bool hasSps{false};              ///< True iff authoritative: in-band parameter set parsed, or container-supplied
    int level{0};                    ///< Codec level (level_idc or general_level_idc)
    bool mpeg2Chroma422{false};      ///< MPEG-2 with 4:2:2 chroma (422 or High profile): software decode only
    int profile{AV_PROFILE_UNKNOWN}; ///< Codec profile, such as AV_PROFILE_HEVC_MAIN_10

    // --- Frame rate, scan and 3D ---
    int fpsDen{1};                      ///< Container-reported frame-rate denominator; 0 means unknown
    int fpsNum{0};                      ///< Container-reported frame-rate numerator; 0 means unknown
    bool hasStreamInterlaceInfo{false}; ///< True iff streamInterlaced came from bitstream/container metadata
    uint32_t stereo3d{0};               ///< DRM_MODE_FLAG_3D_* layout the container declares; 0 = 2D
    bool streamInterlaced{false};       ///< Positive sequence/container hint; forces deinterlace at graph build

    // --- VUI color ---
    AVColorSpace colorSpace{AVCOL_SPC_UNSPECIFIED};                ///< VUI matrix coefficients
    AVColorPrimaries primaries{AVCOL_PRI_UNSPECIFIED};             ///< VUI color primaries
    AVColorRange range{AVCOL_RANGE_UNSPECIFIED};                   ///< VUI color range (Limited / Full)
    AVColorTransferCharacteristic transfer{AVCOL_TRC_UNSPECIFIED}; ///< VUI transfer function

    // --- HDR ---
    // Container HDR static metadata (codecpar coded_side_data); VP9/AV1 carry it here, not in the
    // bitstream, so the HDR_OUTPUT_METADATA blob gets real luminance instead of zeros.
    AVContentLightMetadata contentLight{};         ///< MaxCLL / MaxFALL
    bool hasContentLight{false};                   ///< contentLight is valid
    bool hasMasteringDisplay{false};               ///< masteringDisplay is valid
    AVMasteringDisplayMetadata masteringDisplay{}; ///< Display primaries + luminance
};

// ============================================================================
// === BACKEND SELECTION TABLES ===
// ============================================================================

/// One row in the backend selection table: (codec, profile, bit depth) -> GpuCaps flag.
/// profile == AV_PROFILE_UNKNOWN matches any profile. The first matching row in
/// STREAM_VIDEO_BACKEND_TABLE wins, so rows go most-specific first. Adding a codec: a
/// GpuCaps flag, a row here and a case in ProbeGpuCaps().
struct VideoBackendCap {
    AVCodecID codecId;   ///< Codec this row answers for
    int profile;         ///< AV_PROFILE_UNKNOWN = match-all
    BitDepth bitDepth;   ///< Bit depth this row answers for (8-bit and 10-bit are probed separately)
    bool GpuCaps::*flag; ///< Member of GpuCaps that ProbeGpuCaps() sets when the driver advertises this combination
};

/// Codec/profile/depth -> GpuCaps flag lookup, most-specific row first (see VideoBackendCap).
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

// A null flag makes SelectVideoBackendCap() return nullptr for that row's queries: silent software decode.
static_assert(std::ranges::all_of(STREAM_VIDEO_BACKEND_TABLE,
                                  [](const VideoBackendCap &c) constexpr noexcept -> bool {
                                      return c.flag != nullptr;
                                  }),
              "STREAM_VIDEO_BACKEND_TABLE has a row with a null GpuCaps flag pointer");

/// Codecs this passthrough path can IEC61937-wrap (AC-4 and MPEG-H once FFmpeg's spdif muxer does). DTS covers
/// DTS-HD, which FFmpeg tells apart only by profile. Sink availability (ELD check) is separate; use
/// AudioSinkCaps::Supports (caps.h).
inline constexpr std::array<AVCodecID, 6> STREAM_AUDIO_PASSTHROUGH_TABLE{{
    AV_CODEC_ID_AC3,
    AV_CODEC_ID_EAC3,
    AV_CODEC_ID_DTS,
    AV_CODEC_ID_TRUEHD,
    AV_CODEC_ID_AC4,
    AV_CODEC_ID_MPEGH_3D_AUDIO,
}};

/// True iff @p codec has an IEC61937 wrapper (table lookup only; no sink ELD check).
[[nodiscard]] auto IsPassthroughCapable(AVCodecID codec) noexcept -> bool;

/// Look up the GpuCaps member-pointer that gates hardware decode for @p info.
/// Dereference with caps.*(result). Returns nullptr if no table row matches.
[[nodiscard]] auto SelectVideoBackendCap(const VideoStreamInfo &info) noexcept -> bool GpuCaps::*;

// ============================================================================
// === CODEC DETECTION ===
// ============================================================================

/// DetectAudioCodec() verdict. `chained` marks the strongest corroboration (two complete frame
/// headers linked by an exact frame-length step, so two real audio frames) versus single-frame
/// evidence (exact payload fill, Dolby head-span, lone DTS/TrueHD sync). Only `chained` is strong
/// enough for cVaapiDevice::PlayAudio's one-payload fresh-stream confirm; anything weaker needs 2-of-2.
struct AudioDetection {
    bool chained{false};                 ///< True iff two chained frame headers corroborated codecId
    AVCodecID codecId{AV_CODEC_ID_NONE}; ///< Detected codec; AV_CODEC_ID_NONE = nothing corroborated
    int sampleRate{48000};               ///< Stream rate: 48 kHz unless a TrueHD major sync names its own
};

/// Identify an audio codec from ES bytes (AC-3/E-AC-3/AAC/AAC-LATM/DTS/MP2 Layer II/
/// TrueHD). Linear sync-word scan; a short-sync hit counts only when its declared frame
/// length is corroborated (a valid chained header one frame ahead, an exact payload fill
/// from offset 0, or, Dolby only, a head frame spanning past the payload): a lone short
/// sync inside compressed payload is noise. codecId == AV_CODEC_ID_NONE means "wait for
/// the next payload".
[[nodiscard]] auto DetectAudioCodec(std::span<const uint8_t> data) noexcept -> AudioDetection;

/// Identify a video codec from ES bytes (HEVC/H.264/MPEG-2). Weighted multi-codec
/// Annex-B scan with cross-codec phantom-hit invalidation. Returns AV_CODEC_ID_NONE
/// when evidence is insufficient.
[[nodiscard]] auto DetectVideoCodec(std::span<const uint8_t> data) noexcept -> AVCodecID;

// ============================================================================
// === SPS PEEK ===
// ============================================================================

/// Minimal in-band parameter-set peek. Per-codec coverage:
///   H.264  (NAL type 7):  profile / level / bit-depth
///   HEVC   (NAL type 33): profile / level / bit-depth / coded size
///   MPEG-2 (start 0xB3 + sequence_extension 0xB5): coded size + progressive_sequence
/// VUI color metadata is not parsed, nor are other codecs (the mediaplayer takes their
/// profile/bit depth from AVCodecParameters). Returns hasSps=false on error or an
/// unsupported codec; callers wait for an access unit with parameter sets rather than
/// committing to an 8-bit guess.
[[nodiscard]] auto ProbeVideoSps(AVCodecID codec, std::span<const uint8_t> accessUnit) noexcept -> VideoStreamInfo;

// ============================================================================
// === MEDIAPLAYER SEAM ===
// ============================================================================

/// Which tracked elementary stream a packet from IMediaSource::ReadPacket belongs to. Returned
/// out-of-band because AVPacket::stream_index is implementation-internal.
enum class MediaPacketStream : uint8_t { Video, Audio, Subtitle };

/// Abstract input source for the decoder pipeline, implemented over libavformat by the
/// mediaplayer. The PES path (device.cpp) bypasses it and pushes raw bytes into
/// cVaapiDecoder::EnqueueData / cAudioProcessor::EnqueueData.
///
/// Contract:
///  - One cursor, demux order, routed by ReadPacket()'s @p stream out-arg. Per-stream reads
///    would need side queues that drop packets when one stream runs ahead (audible/visible gaps).
///  - AVPacket::pts is in the 90 kHz VDR domain, already rebased from the source timebase.
///  - AVPacket buffers are owned by the packet; the consumer calls av_packet_unref.
///  - Callers serialize access; implementations need not be thread-safe.
class IMediaSource {
  public:
    IMediaSource() = default;                   ///< Interface: no state.
    virtual ~IMediaSource() noexcept = default; ///< Virtual: callers delete through the interface.
    ///@{
    /// Implementations own I/O state: no copies, no moves.
    IMediaSource(const IMediaSource &) = delete;
    IMediaSource(IMediaSource &&) noexcept = delete;
    auto operator=(const IMediaSource &) -> IMediaSource & = delete;
    auto operator=(IMediaSource &&) noexcept -> IMediaSource & = delete;
    ///@}

    // ========================================================================
    // === PACKET INPUT ===
    // ========================================================================
    /// Pull one tracked packet in demux order. Returns 0 on success (@p stream names its
    /// kind), AVERROR(EAGAIN) when none is ready yet (network sources, an interrupted read),
    /// AVERROR_EOF at end of input, or AVERROR_EXIT when stopped. @p out must be blank on entry
    /// (av_read_frame's own precondition) and stays blank on any other return. Untracked
    /// streams (data, unselected audio and subtitle tracks) are skipped.
    [[nodiscard]] virtual auto ReadPacket(AVPacket *out, MediaPacketStream &stream) -> int = 0;

    // ========================================================================
    // === STREAM DESCRIPTORS ===
    // ========================================================================
    /// Audio stream descriptor. Valid after the implementation's Open(); an audio track switch replaces it.
    [[nodiscard]] virtual auto GetAudioInfo() const noexcept -> const AudioStreamInfo & = 0;

    /// Video stream descriptor. Stable after the implementation's Open(); undefined before.
    [[nodiscard]] virtual auto GetVideoInfo() const noexcept -> const VideoStreamInfo & = 0;
};

#endif // VDR_VAAPIVIDEO_STREAM_H
