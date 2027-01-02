// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file stream.cpp
 * @brief Codec detection, minimal SPS peek, backend table lookup and decoder choice.
 */

#include "stream.h"
#include "caps.h"
#include "common.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/codec.h>
#include <libavcodec/codec_id.h>
#include <libavcodec/defs.h>
#include <libavutil/buffer.h>
#include <libavutil/hwcontext.h>
#include <libavutil/pixfmt.h>
}
#pragma GCC diagnostic pop

// ============================================================================
// === BACKEND SELECTION TABLES ===
// ============================================================================

namespace {

/// One row of STREAM_VIDEO_BACKEND_TABLE. A new codec needs a GpuCaps flag, a row and a case in ProbeGpuCaps().
struct VideoBackendCap {
    AVCodecID codecId;   ///< Codec to match
    int profile;         ///< Profile to match; AV_PROFILE_UNKNOWN = any
    BitDepth bitDepth;   ///< Bit depth to match
    bool GpuCaps::*flag; ///< Set by ProbeGpuCaps() when the driver offers this combination
};

/// Codecs with an IEC61937 wrapper (AC-4 and MPEG-H once FFmpeg's spdif muxer has one). DTS covers DTS-HD, which FFmpeg
/// tells apart only by profile. AudioSinkCaps::CanDecode() tells what the sink takes.
constexpr std::array<AVCodecID, 6> STREAM_AUDIO_PASSTHROUGH_TABLE{{
    AV_CODEC_ID_AC3,
    AV_CODEC_ID_EAC3,
    AV_CODEC_ID_DTS,
    AV_CODEC_ID_TRUEHD,
    AV_CODEC_ID_AC4,
    AV_CODEC_ID_MPEGH_3D_AUDIO,
}};

/// Frame threads of a software decoder; each but the first delays the picture by a frame.
constexpr int STREAM_FRAME_THREADS = 4;

/// GpuCaps flag per codec, profile and bit depth: the first matching row wins, so the most specific go first.
constexpr std::array<VideoBackendCap, 11> STREAM_VIDEO_BACKEND_TABLE{{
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

/// True if @p codec decodes on a VAAPI hw_device_ctx.
[[nodiscard]] auto HasVaapiHwConfig(const AVCodec *codec) noexcept -> bool {
    if (codec == nullptr) {
        return false;
    }
    for (int i = 0;; ++i) {
        const AVCodecHWConfig *hwConfig = avcodec_get_hw_config(codec, i);
        if (hwConfig == nullptr) {
            return false;
        }
        if ((hwConfig->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) != 0 &&
            hwConfig->device_type == AV_HWDEVICE_TYPE_VAAPI) {
            return true;
        }
    }
}

/// First registered decoder for @p codecId that passes HasVaapiHwConfig(); nullptr = decode in software.
[[nodiscard]] auto FindVaapiDecoder(AVCodecID codecId) noexcept -> const AVCodec * {
    void *iterator = nullptr;
    while (const AVCodec *codec = av_codec_iterate(&iterator)) {
        if (av_codec_is_decoder(codec) != 0 && codec->id == codecId && HasVaapiHwConfig(codec)) {
            return codec;
        }
    }
    return nullptr;
}

/// AVCodecContext::get_format callback: VAAPI surfaces or an error, never software decoding unnoticed.
[[nodiscard]] auto SelectVaapiPixelFormat(AVCodecContext * /*ctx*/, const AVPixelFormat *formats) -> AVPixelFormat {
    for (const AVPixelFormat *format = formats; *format != AV_PIX_FMT_NONE; ++format) {
        if (*format == AV_PIX_FMT_VAAPI) {
            return AV_PIX_FMT_VAAPI;
        }
    }
    return AV_PIX_FMT_NONE;
}

/// The GpuCaps member that gates hardware decode of @p info, read as caps.*(result); nullptr = software decode.
[[nodiscard]] auto SelectVideoBackendCap(const VideoStreamInfo &info) noexcept -> bool GpuCaps::* {
    // The table's profiles are 4:2:0 only, and on a 4:2:2 or 4:4:4 stream every packet would fail.
    if (!info.isGpuFormat) {
        return nullptr;
    }
    for (const auto &row : STREAM_VIDEO_BACKEND_TABLE) {
        if (row.codecId != info.codecId) {
            continue;
        }
        if (row.bitDepth != info.bitDepth) {
            continue;
        }
        if (row.profile != AV_PROFILE_UNKNOWN && row.profile != info.profile) {
            continue;
        }
        return row.flag;
    }
    return nullptr;
}

} // namespace

auto CreateVideoDecoder(const VideoDecoderChoice &choice, const AVBufferRef *hwDeviceRef)
    -> std::unique_ptr<AVCodecContext, FreeAVCodecContext> {
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> ctx{avcodec_alloc_context3(choice.codec)};
    if (ctx && choice.hardware) {
        // The GPU parallelizes the decode itself; slice threads would only contend on the VA driver.
        ctx->thread_count = 1;
        ctx->get_format = SelectVaapiPixelFormat;
        ctx->hw_device_ctx = av_buffer_ref(hwDeviceRef);
        if (ctx->hw_device_ctx == nullptr) [[unlikely]] {
            return nullptr;
        }
    } else if (ctx) {
        // Frame threads where the decoder has them: most encoders write one slice, which slice threads cannot split,
        // and frame threads decode on while the calling thread filters. Not auto (0), as each adds delay. Auto is for
        // the decoders with threads of their own, as VVC and libdav1d, since lavc's default is a single one.
        if ((choice.codec->capabilities & AV_CODEC_CAP_FRAME_THREADS) != 0) {
            ctx->thread_count = STREAM_FRAME_THREADS;
            ctx->thread_type = FF_THREAD_FRAME;
        } else {
            ctx->thread_count = 0;
            ctx->thread_type = FF_THREAD_SLICE;
        }
    }
    return ctx;
}

auto IsPassthroughCapable(AVCodecID codec) noexcept -> bool {
    return std::ranges::find(STREAM_AUDIO_PASSTHROUGH_TABLE, codec) != STREAM_AUDIO_PASSTHROUGH_TABLE.end();
}

auto SelectVideoDecoder(const VideoStreamInfo &info, const GpuCaps &caps) noexcept -> VideoDecoderChoice {
    if (const auto capFlag = SelectVideoBackendCap(info); capFlag != nullptr && caps.*capFlag) {
        // Not avcodec_find_decoder(): for AV1 and VP9 most builds return the software-only libdav1d or libvpx.
        if (const AVCodec *codec = FindVaapiDecoder(info.codecId); codec != nullptr) {
            return {.codec = codec, .hardware = true};
        }
    }
    return {.codec = avcodec_find_decoder(info.codecId), .hardware = false};
}

// ============================================================================
// === CODEC DETECTION ===
// ============================================================================

namespace {

/// NAL evidence for one codec in a DetectVideoCodec() scan. On equal hits the later evidence wins, as earlier bytes may
/// be left over from the previous stream.
struct CodecEvidence {
    size_t lastPos{};   ///< Offset of the latest matching NAL (tie-break)
    uint8_t seenMask{}; ///< Distinct strong NAL types seen

    /// Note a strong NAL of type @p bit at offset @p pos.
    auto Note(uint8_t bit, size_t pos) noexcept -> void {
        seenMask |= bit;
        lastPos = pos;
    }
};

/// Strength of a CorroborateFrameLength() verdict.
enum class Corroboration : uint8_t {
    None = 0,    ///< The sync word is payload noise
    SingleFrame, ///< One frame (exact fill or head-span)
    Chained,     ///< Two frame headers exactly one frame length apart
};

/// Length in bytes of an AC-3 syncframe (ATSC A/52 Table 5.18); 0 for a reserved or out-of-range code.
[[nodiscard]] auto Ac3FrameLength(uint8_t fscod, uint8_t frmsizecod) noexcept -> size_t {
    if (fscod == 3 || frmsizecod > 37) {
        return 0;
    }
    constexpr std::array<uint16_t, 19> kAc3Kbps{32,  40,  48,  56,  64,  80,  96,  112, 128, 160,
                                                192, 224, 256, 320, 384, 448, 512, 576, 640};
    const uint32_t kbps = kAc3Kbps.at(frmsizecod >> 1);
    uint32_t words = 0;
    if (fscod == 0) { // 48 kHz
        words = 2U * kbps;
    } else if (fscod == 1) { // 44.1 kHz: odd frmsizecod adds one pad word
        words = ((320U * kbps) / 147U) + (frmsizecod & 1U);
    } else { // 32 kHz
        words = 3U * kbps;
    }
    return static_cast<size_t>(words) * 2U;
}

/// Length in bytes of one ADTS frame (ISO 14496-3 sec.1.A.2.2); @p hdr must hold 6 bytes. 0 for a reserved
/// sampling_frequency_index or a length below the header size, which includes a CRC when protection_absent is 0.
[[nodiscard]] auto AdtsFrameLength(const uint8_t *hdr) noexcept -> size_t {
    if (((hdr[2] >> 2) & 0x0F) >= 13) { // sampling_frequency_index: 13/14 reserved, 15 escape
        return 0;
    }
    const size_t frameLength =
        (static_cast<size_t>(hdr[3] & 0x03) << 11) | (static_cast<size_t>(hdr[4]) << 3) | (hdr[5] >> 5);
    const size_t headerLength = (hdr[1] & 0x01) != 0 ? 7U : 9U;
    return frameLength >= headerLength ? frameLength : 0;
}

/// Length of the Annex-B start code at @p offset: 3 or 4, 0 for none.
[[nodiscard]] constexpr auto AnnexBStartCodeLength(const uint8_t *data, size_t size, size_t offset) noexcept -> size_t {
    if (offset + 3 > size) {
        return 0;
    }
    if (data[offset] != 0x00 || data[offset + 1] != 0x00) {
        return 0;
    }
    if (data[offset + 2] == 0x01) {
        return 3;
    }
    if (offset + 4 <= size && data[offset + 2] == 0x00 && data[offset + 3] == 0x01) {
        return 4;
    }
    return 0;
}

/// The DetectAudioCodec() verdict for a corroborated hit.
[[nodiscard]] constexpr auto BuildDetection(AVCodecID codecId, Corroboration hit) noexcept -> AudioDetection {
    return {.chained = hit == Corroboration::Chained, .codecId = codecId};
}

/// Corroborate a sync word at @p pos that declares @p frameLength bytes, as compressed payload aliases 11/12-bit sync
/// words constantly. Accepted are a valid header one frame ahead, an exact payload fill from offset 0 (DVB sends one AU
/// per PES) and, with @p allowHeadSpan, a frame at offset 0 that overruns the payload. The last has only the header as
/// evidence, so it is for Dolby's exact 16-bit sync. A length that merely lands on the payload's end from deeper in is
/// coincidence.
template <typename SyncPredicate>
[[nodiscard]] auto CorroborateFrameLength(size_t pos, size_t frameLength, size_t size, bool allowHeadSpan,
                                          const SyncPredicate &syncAt) noexcept -> Corroboration {
    const size_t next = pos + frameLength;
    if (next > size) {
        return (allowHeadSpan && pos == 0) ? Corroboration::SingleFrame : Corroboration::None;
    }
    if (next == size) {
        return pos == 0 ? Corroboration::SingleFrame : Corroboration::None;
    }
    if (next + 2 <= size) {
        return syncAt(next) ? Corroboration::Chained : Corroboration::None;
    }
    return Corroboration::None;
}

/// Length in bytes of one MPEG audio Layer II frame (ISO 11172-3 / 13818-3 LSF Table B.1); 0 for a reserved or
/// free-format field. Other layers and MPEG2.5 are refused too, as DVB (TS 101 154) mandates Layer II and the verdict
/// is AV_CODEC_ID_MP2.
[[nodiscard]] auto Mp2FrameLength(uint32_t header) noexcept -> size_t {
    const uint32_t versionBits = (header >> 19) & 0x03; // 00=MPEG2.5, 01=reserved, 10=MPEG2, 11=MPEG1
    const uint32_t layerBits = (header >> 17) & 0x03;   // 00=reserved, 01=III, 10=II, 11=I
    const uint32_t bitRateIndex = (header >> 12) & 0x0F;
    const uint32_t sampleRateIndex = (header >> 10) & 0x03;
    const uint32_t padding = (header >> 9) & 0x01;

    if (versionBits < 2 || layerBits != 2 || bitRateIndex == 0 || bitRateIndex == 15 || sampleRateIndex == 3) {
        return 0;
    }

    constexpr std::array<std::array<uint16_t, 14>, 2> kBitRateKbps{{
        {8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160},      // MPEG2 LSF
        {32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384}, // MPEG1
    }};
    constexpr std::array<uint32_t, 3> kMpeg1SampleRates{44100, 48000, 32000};

    const size_t isMpeg1 = versionBits == 3 ? 1 : 0;
    const uint32_t bitRate = static_cast<uint32_t>(kBitRateKbps.at(isMpeg1).at(bitRateIndex - 1)) * 1000U;
    const uint32_t sampleRate = kMpeg1SampleRates.at(sampleRateIndex) / (isMpeg1 != 0 ? 1U : 2U); // LSF halves the rate
    return (144U * bitRate / sampleRate) + padding; // 144 = 1152 samples / 8 bits
}

} // namespace

auto DetectAudioCodec(std::span<const uint8_t> data) noexcept -> AudioDetection {
    // A raw short-sync hit is never enough: AAC-LATM payloads alias the 11-bit MPEG audio sync (0xFFE?) every few
    // packets, and a false MP2 verdict mutes an HE-AAC service for good.
    if (data.size() < 4) [[unlikely]] {
        return {};
    }

    const size_t size = data.size();
    const uint8_t *p = data.data();

    for (size_t i = 0; i + 4 <= size; ++i) {
        const uint16_t sync = ReadBe16(p + i);

        if ((sync & 0xFF00) == 0xFF00) [[unlikely]] {
            // The layer bits separate ADTS (00) from MPEG audio (01/10/11). Both predicates parse the next header, not
            // just its sync bits, or a random sync one frame ahead could confirm a false hit.
            if ((sync & 0xFFF6) == 0xFFF0 && i + 6 <= size) [[unlikely]] {
                const size_t frameLength = AdtsFrameLength(p + i);
                if (frameLength != 0) {
                    const Corroboration hit = CorroborateFrameLength(
                        i, frameLength, size, /*allowHeadSpan=*/false, [p, size](size_t pos) noexcept -> bool {
                            return pos + 6 <= size && (ReadBe16(p + pos) & 0xFFF6) == 0xFFF0 &&
                                   AdtsFrameLength(p + pos) != 0;
                        });
                    if (hit != Corroboration::None) {
                        return BuildDetection(AV_CODEC_ID_AAC, hit);
                    }
                }
            }
            if ((sync & 0xFFE0) == 0xFFE0) [[likely]] {
                const size_t frameLength = Mp2FrameLength(ReadBe32(p + i));
                // Mask 0xFFFE leaves out only the protection bit: the next header must repeat version and layer.
                if (frameLength != 0) {
                    const Corroboration hit = CorroborateFrameLength(
                        i, frameLength, size, /*allowHeadSpan=*/false, [p, size, sync](size_t pos) noexcept -> bool {
                            return pos + 4 <= size && (ReadBe16(p + pos) & 0xFFFE) == (sync & 0xFFFE) &&
                                   Mp2FrameLength(ReadBe32(p + pos)) != 0;
                        });
                    if (hit != Corroboration::None) {
                        return BuildDetection(AV_CODEC_ID_MP2, hit);
                    }
                }
            }
        }

        // AAC-LATM/LOAS (ISO 14496-3 sec.1.7.3): 11-bit sync and 13-bit audioMuxLengthBytes. DVB sends one
        // AudioMuxElement per PES, so usually the exact fill confirms.
        if ((sync & 0xFFE0) == 0x56E0) [[unlikely]] {
            const auto muxLength = static_cast<size_t>(((sync & 0x1FU) << 8) | p[i + 2]);
            if (muxLength >= 2) {
                const Corroboration hit = CorroborateFrameLength(
                    i, muxLength + 3, size, /*allowHeadSpan=*/false, [p, size](size_t pos) noexcept -> bool {
                        if (pos + 3 > size || (ReadBe16(p + pos) & 0xFFE0) != 0x56E0) {
                            return false;
                        }
                        const auto nextMuxLength = static_cast<size_t>(((ReadBe16(p + pos) & 0x1FU) << 8) | p[pos + 2]);
                        return nextMuxLength >= 2;
                    });
                if (hit != Corroboration::None) {
                    return BuildDetection(AV_CODEC_ID_AAC_LATM, hit);
                }
            }
        }

        // AC-3 and E-AC-3 share the sync word; bsid (ATSC A/52 sec.A.4.3) tells them apart: AC-3 up to 10, E-AC-3 at 16
        // and, as in FFmpeg, at the reserved 11-15.
        if (sync == 0x0B77 && i + 6 <= size) [[unlikely]] {
            const uint8_t bsid = (p[i + 5] >> 3) & 0x1F;
            size_t frameLength = 0;
            AVCodecID dolby = AV_CODEC_ID_NONE;
            if (bsid <= 10) {
                frameLength = Ac3FrameLength(p[i + 4] >> 6, p[i + 4] & 0x3F);
                dolby = AV_CODEC_ID_AC3;
            } else if (bsid <= 16 && (p[i + 2] >> 6) != 3) { // strmtyp 3 is reserved
                // The 11-bit frmsiz counts 16-bit words, minus one.
                frameLength = (static_cast<size_t>(ReadBe16(p + i + 2) & 0x07FF) + 1) * 2;
                dolby = frameLength >= 6 ? AV_CODEC_ID_EAC3 : AV_CODEC_ID_NONE;
            }
            if (dolby != AV_CODEC_ID_NONE && frameLength != 0) {
                const Corroboration hit =
                    CorroborateFrameLength(i, frameLength, size, /*allowHeadSpan=*/true,
                                           [p](size_t pos) noexcept -> bool { return ReadBe16(p + pos) == 0x0B77; });
                if (hit != Corroboration::None) {
                    return BuildDetection(dolby, hit);
                }
            }
        }

        // DTS core (ETSI TS 102 114): the 32-bit sync is unambiguous, but still only one header of evidence.
        if (ReadBe32(p + i) == 0x7FFE8001) [[unlikely]] {
            return BuildDetection(AV_CODEC_ID_DTS, Corroboration::SingleFrame);
        }

        // TrueHD major sync (Dolby TrueHD sec.5.3), in the first frame and periodic after. Its rate code picks the
        // passthrough carrier: 48 or 44.1 kHz times 1, 2 or 4.
        if (ReadBe32(p + i) == 0xF8726FBA && i + 4 < size) [[unlikely]] {
            if (const unsigned rateCode = p[i + 4] >> 4U; (rateCode & 7U) <= 2) {
                return {.codecId = AV_CODEC_ID_TRUEHD,
                        .sampleRate = ((rateCode & 8U) != 0 ? 44100 : 48000) << (rateCode & 7U)};
            }
        }
    }

    return {};
}

auto DetectVideoCodec(std::span<const uint8_t> data) noexcept -> AVCodecID {
    // MPEG-2 slice start codes (0x01..0xAF) read as NAL headers alias H.264 and HEVC types, so confirmed MPEG-2 voids
    // both below.
    const size_t size = data.size();
    if (size < 6) [[unlikely]] {
        return AV_CODEC_ID_NONE;
    }

    const uint8_t *p = data.data();

    CodecEvidence hevc{};
    CodecEvidence avc{};
    CodecEvidence mpeg2{};

    // HEVC seenMask: 0x01=VPS(type 32), 0x02=SPS(33), 0x04=PPS(34), 0x08=IDR/CRA.
    constexpr uint8_t kHevcParamMask = 0x07;

    for (size_t i = 0; i + 4 <= size;) {
        // memchr() skips the long zero-free runs of compressed video with SIMD.
        const auto *found = static_cast<const uint8_t *>(std::memchr(p + i, 0x00, size - i));
        if (!found) [[unlikely]] {
            break;
        }
        i = static_cast<size_t>(found - p);

        if (i + 4 > size) [[unlikely]] {
            break;
        }

        const size_t startCodeLength = AnnexBStartCodeLength(p, size, i);
        if (startCodeLength == 0) {
            ++i;
            continue;
        }

        const size_t nalPos = i + startCodeLength;
        if (nalPos >= size) [[unlikely]] {
            break;
        }

        const uint8_t nalHeader0 = p[nalPos];

        // 0xB3, 0xB5 and 0xB8 set the forbidden_zero_bit of H.264 and HEVC, so they are MPEG-2. mpeg2 seenMask:
        // sequence_header(0xB3)=0x01, extension(0xB5)=0x02, GOP(0xB8)=0x04.
        if (nalHeader0 == 0xB3 || nalHeader0 == 0xB5 || nalHeader0 == 0xB8) {
            uint8_t bit = 0x04;
            if (nalHeader0 == 0xB3) {
                bit = 0x01;
            } else if (nalHeader0 == 0xB5) {
                bit = 0x02;
            }
            mpeg2.Note(bit, i);
            // Stop at the threshold of mpegOk below.
            if ((mpeg2.seenMask & 0x01) != 0 && (mpeg2.seenMask & 0x06) != 0) [[unlikely]] {
                break;
            }
        }

        // HEVC NAL header (H.265 sec.7.3.1.2): forbidden_zero_bit(1), nal_unit_type(6), nuh_layer_id(6),
        // nuh_temporal_id_plus1(3). H.264 header bytes alias HEVC types (0x41, a non-IDR slice, reads as VPS), but
        // rarely with nuh_layer_id 0 and the mandatory nonzero nuh_temporal_id_plus1.
        if (nalPos + 1 < size && (nalHeader0 & 0x80) == 0) {
            const uint8_t nalHeader1 = p[nalPos + 1];
            const uint8_t temporalIdPlus1 = nalHeader1 & 0x07;

            if (temporalIdPlus1 != 0) {
                const uint8_t hevcType = (nalHeader0 >> 1) & 0x3F;
                const bool layerIdZero = ((nalHeader0 & 0x01) == 0) && (((nalHeader1 >> 3) & 0x1F) == 0);
                uint8_t bit = 0;

                if (hevcType >= 32 && hevcType <= 34 && layerIdZero) {
                    bit = static_cast<uint8_t>(1U << (hevcType - 32)); // VPS=0x01, SPS=0x02, PPS=0x04
                } else if (hevcType >= 19 && hevcType <= 21 && layerIdZero && (hevc.seenMask & kHevcParamMask) != 0) {
                    // IDR_W_RADL(19)/IDR_N_LP(20)/CRA(21) need a prior parameter set: H.264 bytes 0x27/0x28 alias types
                    // 19/20.
                    bit = 0x08;
                }

                if (bit != 0) {
                    hevc.Note(bit, i);
                }
            }
        }

        // H.264 NAL header (sec.7.3.1): forbidden_zero_bit(1), nal_ref_idc(2), type(5). SPS, PPS and IDR have a nonzero
        // nal_ref_idc (sec.7.4.1), which also rejects MPEG-2 slice start codes 0x01..0x1F.
        if ((nalHeader0 & 0x80) == 0 && (nalHeader0 & 0x60) != 0) {
            const uint8_t avcType = nalHeader0 & 0x1F;
            uint8_t bit = 0;

            if (avcType == 7) {
                bit = 0x01; // SPS
            } else if (avcType == 8) {
                bit = 0x02; // PPS
            } else if (avcType == 5) {
                bit = 0x04; // IDR
            }

            if (bit != 0) {
                avc.Note(bit, i);
            }
        }

        i = nalPos;
    }

    // A VPS is practically unique to HEVC, so one more type suffices; without it, two parameter sets.
    const int hevcHits = std::popcount(hevc.seenMask);
    const int hevcParams = std::popcount(static_cast<uint8_t>(hevc.seenMask & kHevcParamMask));
    const bool hevcOk = (hevcHits >= 2) && ((hevc.seenMask & 0x01) != 0 || hevcParams >= 2);

    const bool avcOk = std::popcount(avc.seenMask) >= 2;
    const bool mpegOk = ((mpeg2.seenMask & 0x01) != 0) && ((mpeg2.seenMask & 0x06) != 0);

    const bool hevcFinal = hevcOk && !mpegOk;
    const bool avcFinal = avcOk && !mpegOk;

    // More distinct NAL types win, then the later position.
    AVCodecID best = AV_CODEC_ID_NONE;
    size_t bestPos = 0;
    int bestHits = 0;

    const auto consider = [&best, &bestPos, &bestHits](AVCodecID id, bool ok,
                                                       const CodecEvidence &evidence) noexcept -> void {
        if (!ok) {
            return;
        }
        const int hits = std::popcount(evidence.seenMask);
        if (best == AV_CODEC_ID_NONE || hits > bestHits || (hits == bestHits && evidence.lastPos > bestPos)) {
            best = id;
            bestPos = evidence.lastPos;
            bestHits = hits;
        }
    };

    consider(AV_CODEC_ID_HEVC, hevcFinal, hevc);
    consider(AV_CODEC_ID_H264, avcFinal, avc);
    consider(AV_CODEC_ID_MPEG2VIDEO, mpegOk, mpeg2);

    return best;
}

// ============================================================================
// === SPS PEEK ===
// ============================================================================

namespace {

/// Bounds-checked bitstream reader. An overrun returns 0 and is sticky: check HasOverrun() before using the values.
class cBitReader {
  public:
    explicit cBitReader(std::span<const uint8_t> bytes) noexcept : data{bytes} {} ///< Borrows @p bytes

    [[nodiscard]] auto HasOverrun() const noexcept -> bool { return overran; } ///< A read or skip ran past the end

    /// Read @p n bits (0 to 32), MSB first.
    [[nodiscard]] auto ReadBits(int n) noexcept -> uint32_t {
        uint32_t value = 0;
        for (int i = 0; i < n; ++i) {
            if (bitPos >= data.size() * 8) [[unlikely]] {
                overran = true;
                return 0;
            }
            const size_t byteIndex = bitPos / 8;
            const unsigned bitInByte = 7U - static_cast<unsigned>(bitPos % 8);
            // Unsigned before the shift, as int promotion trips -Wsign-conversion.
            const uint32_t byteValue = data[byteIndex];
            value = (value << 1U) | ((byteValue >> bitInByte) & 0x01U);
            ++bitPos;
        }
        return value;
    }

    /// Unsigned Exp-Golomb (H.264 sec.9.1, HEVC sec.9.2); 32 leading zeros, only in malformed input, count as overrun.
    [[nodiscard]] auto ReadUe() noexcept -> uint32_t {
        int leadingZeros = 0;
        while (leadingZeros < 32 && ReadBits(1) == 0 && !overran) {
            ++leadingZeros;
        }
        if (overran || leadingZeros >= 32) [[unlikely]] {
            overran = true;
            return 0;
        }
        const uint32_t suffix = ReadBits(leadingZeros);
        return (1U << leadingZeros) - 1U + suffix;
    }

    /// Skip @p n bits; past the end only sets the overrun flag.
    auto Skip(int n) noexcept -> void {
        const auto step = static_cast<size_t>(n);
        if (bitPos + step > data.size() * 8) [[unlikely]] {
            overran = true;
            return;
        }
        bitPos += step;
    }

  private:
    size_t bitPos{0};              ///< Next bit, counted from the MSB of data[0]
    std::span<const uint8_t> data; ///< Bytes being read
    bool overran{false};           ///< Sticky: set by the first overrun
};

/// Payload, after the NAL header, of the first Annex-B NAL of @p targetType (H.264 or HEVC); empty if none.
[[nodiscard]] auto FindNal(std::span<const uint8_t> data, AVCodecID codec, uint8_t targetType) noexcept
    -> std::span<const uint8_t> {
    const size_t size = data.size();
    if (size < 4) {
        return {};
    }
    const uint8_t *p = data.data();

    for (size_t i = 0; i + 4 <= size;) {
        const auto *found = static_cast<const uint8_t *>(std::memchr(p + i, 0x00, size - i));
        if (!found) {
            break;
        }
        i = static_cast<size_t>(found - p);

        const size_t startCodeLength = AnnexBStartCodeLength(p, size, i);
        if (startCodeLength == 0) {
            ++i;
            continue;
        }
        const size_t nalPos = i + startCodeLength;
        if (nalPos >= size) {
            break;
        }

        uint8_t nalType = 0;
        size_t headerLength = 0;
        if (codec == AV_CODEC_ID_H264) {
            // Reject forbidden_zero_bit != 0.
            if ((p[nalPos] & 0x80) != 0) {
                i = nalPos;
                continue;
            }
            nalType = p[nalPos] & 0x1F;
            headerLength = 1;
        } else if (codec == AV_CODEC_ID_HEVC) {
            // Reject forbidden_zero_bit != 0.
            if (nalPos + 1 >= size || (p[nalPos] & 0x80) != 0) {
                i = nalPos;
                continue;
            }
            nalType = (p[nalPos] >> 1) & 0x3F;
            headerLength = 2;
        } else {
            return {};
        }

        if (nalType == targetType) {
            const size_t payloadStart = nalPos + headerLength;
            if (payloadStart >= size) {
                return {};
            }
            // The NAL ends at the next start code; 00 00 03 (emulation prevention) is interior.
            size_t end = size;
            for (size_t j = payloadStart; j + 2 < size; ++j) {
                if (AnnexBStartCodeLength(p, size, j) != 0) {
                    end = j;
                    break;
                }
            }
            return data.subspan(payloadStart, end - payloadStart);
        }

        i = nalPos;
    }
    return {};
}

/// True iff the SPS of @p profileIdc carries chroma_format_idc, bit_depth_luma_minus8 and the rest of H.264
/// sec.7.3.2.1.1. That includes 8-bit profiles such as High, whose fields must be crossed too.
[[nodiscard]] constexpr auto HasH264ExtendedSps(int profileIdc) noexcept -> bool {
    switch (profileIdc) {
        case 44:  // CAVLC 4:4:4 Intra
        case 83:  // Scalable Baseline
        case 86:  // Scalable High
        case 100: // High
        case 110: // High 10
        case 118: // Multiview High
        case 122: // High 4:2:2
        case 128: // Stereo High
        case 134: // MFC High
        case 135: // MFC Depth High
        case 138: // Multiview Depth High
        case 139: // Enhanced Multiview Depth High
        case 244: // High 4:4:4 Predictive
            return true;
        default:
            return false;
    }
}

/// A copy of @p nal without emulation prevention bytes (H.264 sec.7.4.1.1, HEVC sec.7.4.2.4), as bit-field parsing
/// requires.
[[nodiscard]] auto StripEmulationBytes(std::span<const uint8_t> nal) noexcept -> std::vector<uint8_t> {
    std::vector<uint8_t> rbsp;
    rbsp.reserve(nal.size());
    const size_t size = nal.size();
    for (size_t i = 0; i < size; ++i) {
        // Only 0x00..0x03 may follow (H.264 sec.7.4.1.1); anything else is malformed.
        if (i + 3 < size && nal[i] == 0x00 && nal[i + 1] == 0x00 && nal[i + 2] == 0x03 && nal[i + 3] <= 0x03) {
            rbsp.push_back(0x00);
            rbsp.push_back(0x00);
            i += 2; // skip the 0x03
        } else {
            rbsp.push_back(nal[i]);
        }
    }
    return rbsp;
}

/// Profile, level and bit depth of an H.264 SPS; profiles without extended fields (HasH264ExtendedSps()) are 8-bit.
[[nodiscard]] auto ParseH264Sps(std::span<const uint8_t> sps) noexcept -> VideoStreamInfo {
    VideoStreamInfo info;
    info.codecId = AV_CODEC_ID_H264;
    if (sps.size() < 3) {
        return info;
    }

    // The SPS starts with profile_idc, constraint_set_flags and level_idc.
    info.profile = static_cast<int>(sps[0]);
    info.level = static_cast<int>(sps[2]);

    const std::vector<uint8_t> rbsp = StripEmulationBytes(sps.subspan(3));
    cBitReader br{std::span<const uint8_t>{rbsp.data(), rbsp.size()}};

    (void)br.ReadUe(); // seq_parameter_set_id
    if (br.HasOverrun()) [[unlikely]] {
        return info;
    }

    if (HasH264ExtendedSps(info.profile)) {
        const uint32_t chromaFormatIdc = br.ReadUe();
        if (chromaFormatIdc == 3) {
            (void)br.ReadBits(1); // separate_colour_plane_flag
        }
        const uint32_t bitDepthLumaMinus8 = br.ReadUe();
        if (br.HasOverrun()) {
            return info;
        }
        info.isGpuFormat = chromaFormatIdc == 1;
        info.bitDepth = (bitDepthLumaMinus8 >= 2) ? BitDepth::k10 : BitDepth::k8;
        info.hasSps = true;
    } else {
        info.bitDepth = BitDepth::k8;
        info.hasSps = true;
    }

    return info;
}

/// Profile, level, bit depth and coded size of an HEVC SPS: profile_tier_level (H.265 sec.7.3.3), then
/// seq_parameter_set_rbsp (sec.7.3.2.2.1).
[[nodiscard]] auto ParseHevcSps(std::span<const uint8_t> sps) noexcept -> VideoStreamInfo {
    VideoStreamInfo info;
    info.codecId = AV_CODEC_ID_HEVC;
    if (sps.size() < 2) {
        return info;
    }
    const std::vector<uint8_t> rbsp = StripEmulationBytes(sps);
    cBitReader br{std::span<const uint8_t>{rbsp.data(), rbsp.size()}};

    br.Skip(4); // sps_video_parameter_set_id
    const uint32_t maxSubLayersMinus1 = br.ReadBits(3);
    br.Skip(1); // sps_temporal_id_nesting_flag

    // profile_tier_level(profilePresentFlag=1, maxNumSubLayersMinus1):
    br.Skip(2);                                      // general_profile_space
    (void)br.ReadBits(1);                            // general_tier_flag
    info.profile = static_cast<int>(br.ReadBits(5)); // general_profile_idc
    br.Skip(32);                                     // general_profile_compatibility_flag[0..31]
    br.Skip(48);                                     // general_* constraint flags (4 + 43 + 1 bits)
    info.level = static_cast<int>(br.ReadBits(8));   // general_level_idc

    std::array<bool, 8> subProfilePresent{};
    std::array<bool, 8> subLevelPresent{};
    // The spec allows 6 and the field 7; the clamp only guards at().
    const uint32_t subLayerLimit = std::min<uint32_t>(maxSubLayersMinus1, 8U);
    for (uint32_t i = 0; i < subLayerLimit; ++i) {
        subProfilePresent.at(i) = br.ReadBits(1) != 0;
        subLevelPresent.at(i) = br.ReadBits(1) != 0;
    }
    if (maxSubLayersMinus1 > 0) {
        for (uint32_t i = maxSubLayersMinus1; i < 8; ++i) {
            br.Skip(2); // reserved_zero_2bits
        }
    }
    for (uint32_t i = 0; i < subLayerLimit; ++i) {
        if (subProfilePresent.at(i)) {
            br.Skip(2 + 1 + 5 + 32 + 48); // profile_space + tier + profile_idc + compat_flags + constraints
        }
        if (subLevelPresent.at(i)) {
            br.Skip(8); // sub_layer_level_idc
        }
    }

    (void)br.ReadUe(); // sps_seq_parameter_set_id
    const uint32_t chromaFormatIdc = br.ReadUe();
    if (chromaFormatIdc == 3) {
        br.Skip(1); // separate_colour_plane_flag
    }
    const uint32_t picWidth = br.ReadUe();  // pic_width_in_luma_samples
    const uint32_t picHeight = br.ReadUe(); // pic_height_in_luma_samples
    if (br.ReadBits(1) != 0) {              // conformance_window_flag
        (void)br.ReadUe();                  // conf_win_left_offset
        (void)br.ReadUe();                  // conf_win_right_offset
        (void)br.ReadUe();                  // conf_win_top_offset
        (void)br.ReadUe();                  // conf_win_bottom_offset
    }
    const uint32_t bitDepthLumaMinus8 = br.ReadUe();

    if (br.HasOverrun()) {
        return info;
    }

    info.codedWidth = static_cast<int>(picWidth);
    info.codedHeight = static_cast<int>(picHeight);
    info.isGpuFormat = chromaFormatIdc == 1;
    info.bitDepth = (bitDepthLumaMinus8 >= 2) ? BitDepth::k10 : BitDepth::k8;
    info.hasSps = true;
    return info;
}

/// Coded size from the MPEG-2 sequence_header (ISO 13818-2 sec.6.2.2.1); progressive_sequence, the interlace verdict
/// (see WantsDeinterlace()), and chroma_format from the following sequence_extension.
[[nodiscard]] auto ParseMpeg2Sequence(std::span<const uint8_t> data) noexcept -> VideoStreamInfo {
    VideoStreamInfo info;
    info.codecId = AV_CODEC_ID_MPEG2VIDEO;

    const size_t size = data.size();
    if (size < 7) {
        return info;
    }
    const uint8_t *p = data.data();

    for (size_t i = 0; i + 7 <= size;) {
        const auto *found = static_cast<const uint8_t *>(std::memchr(p + i, 0x00, size - i));
        if (!found) {
            break;
        }
        i = static_cast<size_t>(found - p);

        const size_t startCodeLength = AnnexBStartCodeLength(p, size, i);
        if (startCodeLength == 0) {
            ++i;
            continue;
        }
        const size_t headerPos = i + startCodeLength;
        if (headerPos + 4 > size) {
            break;
        }
        if (!info.hasSps) { // sequence_header: horizontal_size(12), vertical_size(12)
            if (p[headerPos] == 0xB3) {
                const uint32_t sizeBits = ReadBe24(p + headerPos + 1);
                info.codedWidth = static_cast<int>((sizeBits >> 12) & 0x0FFF);
                info.codedHeight = static_cast<int>(sizeBits & 0x0FFF);
                info.hasSps = info.codedWidth > 0 && info.codedHeight > 0;
            }
            i = headerPos;
            continue;
        }
        // MPEG-2 mandates the sequence_extension (0xB5, id 0x1) as the next start code. Any other one means MPEG-1,
        // also detected as mpeg2video and always progressive. Another extension id is malformed: the verdict stays
        // unset and the caller retries.
        if (p[headerPos] == 0xB5 && (p[headerPos + 1] >> 4) == 0x1) {
            info.hasInterlaceInfo = true;
            info.streamInterlaced = (p[headerPos + 2] & 0x08) == 0;
            info.isGpuFormat = (p[headerPos + 2] & 0x06) == 0x02; // chroma_format 1; XDCAM HD422 and IMX have 2
        } else if (p[headerPos] != 0xB5) {
            info.hasInterlaceInfo = true; // MPEG-1: progressive
        }
        return info;
    }
    return info;
}

} // namespace

auto ProbeVideoSps(AVCodecID codec, std::span<const uint8_t> accessUnit) noexcept -> VideoStreamInfo {
    VideoStreamInfo info;
    info.codecId = codec;

    if (codec == AV_CODEC_ID_H264) {
        const auto sps = FindNal(accessUnit, codec, 7); // NAL type 7 = SPS
        if (!sps.empty()) {
            return ParseH264Sps(sps);
        }
    } else if (codec == AV_CODEC_ID_HEVC) {
        const auto sps = FindNal(accessUnit, codec, 33); // NAL type 33 = SPS
        if (!sps.empty()) {
            return ParseHevcSps(sps);
        }
    } else if (codec == AV_CODEC_ID_MPEG2VIDEO) {
        return ParseMpeg2Sequence(accessUnit);
    }
    // No parameter set, or a codec without in-band parsing: hasSps stays false.
    return info;
}
