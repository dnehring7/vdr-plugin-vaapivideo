// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file stream.cpp
 * @brief Codec detection + minimal SPS peek + backend-table lookup helpers.
 */

#include "stream.h"

#include "caps.h"
#include "common.h"

// C++ standard library
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/codec_id.h>
#include <libavcodec/defs.h>
}
#pragma GCC diagnostic pop

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/tools.h>
#pragma GCC diagnostic pop

// ============================================================================
// === BACKEND SELECTION TABLES ===
// ============================================================================

auto IsPassthroughCapable(AVCodecID codec) noexcept -> bool {
    return std::ranges::find(STREAM_AUDIO_PASSTHROUGH_TABLE, codec) != STREAM_AUDIO_PASSTHROUGH_TABLE.end();
}

auto SelectVideoBackendCap(const VideoStreamInfo &info) noexcept -> bool GpuCaps::* {
    // MPEG-2 4:2:2 (XDCAM HD422, IMX): VA-API has no profile for it and FFmpeg offers no hwaccel for 4:2:2 chroma.
    if (info.codecId == AV_CODEC_ID_MPEG2VIDEO && (info.mpeg2Chroma422 || info.profile == AV_PROFILE_MPEG2_422)) {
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

// ============================================================================
// === CODEC DETECTION ===
// ============================================================================

namespace {

/// Accumulated NAL evidence for one codec during a DetectVideoCodec() scan. On equal hit
/// counts the later evidence wins: it more likely reflects the current stream than stale
/// bytes of the previous one.
struct CodecEvidence {
    uint8_t seenMask{}; ///< Distinct strong-NAL type bits seen so far
    size_t lastPos{};   ///< Buffer offset of the most recent matching NAL (tie-break)

    /// Note a strong NAL of type @p bit at offset @p pos.
    auto Note(uint8_t bit, size_t pos) noexcept -> void {
        seenMask |= bit;
        lastPos = pos;
    }
};

/// Strength of a frame-length corroboration (CorroborateFrameLength). Chained (two complete frame
/// headers linked by an exact frame-length step, so two real audio frames) beats a single frame.
enum class Corroboration : uint8_t {
    None = 0,    ///< Not corroborated; the sync hit is payload noise
    SingleFrame, ///< One frame of evidence (exact fill / head-span)
    Chained,     ///< Two chained frame headers
};

/// Syncframe byte-length from AC-3 fscod/frmsizecod (ATSC A/52 sec.5.4.1 / Table 5.18).
/// Returns 0 for reserved fscod 3 or out-of-range frmsizecod.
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
    } else if (fscod == 1) { // 44.1 kHz: Table 5.18 values; odd frmsizecod adds one pad word
        words = ((320U * kbps) / 147U) + (frmsizecod & 1U);
    } else { // 32 kHz
        words = 3U * kbps;
    }
    return static_cast<size_t>(words) * 2U;
}

/// Byte-length of one ADTS frame (ISO 14496-3 sec.1.A.2.2); @p hdr must expose >= 6 bytes.
/// Returns 0 for a reserved sampling_frequency_index or a length below the header size
/// (9, not 7, when protection_absent == 0: aac_frame_length counts the CRC).
[[nodiscard]] auto AdtsFrameLength(const uint8_t *hdr) noexcept -> size_t {
    if (((hdr[2] >> 2) & 0x0F) >= 13) { // sampling_frequency_index: 13/14 reserved, 15 escape
        return 0;
    }
    const size_t frameLen =
        (static_cast<size_t>(hdr[3] & 0x03) << 11) | (static_cast<size_t>(hdr[4]) << 3) | (hdr[5] >> 5);
    const size_t headerLen = (hdr[1] & 0x01) != 0 ? 7U : 9U;
    return frameLen >= headerLen ? frameLen : 0;
}

/// Returns 3 for `00 00 01`, 4 for `00 00 00 01`, 0 otherwise. Shared by DetectVideoCodec(),
/// FindNal() and ParseMpeg2SequenceHeader() to find start codes.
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

/// Builds the DetectAudioCodec() verdict for a corroborated hit.
[[nodiscard]] constexpr auto BuildDetection(AVCodecID codecId, Corroboration hit) noexcept -> AudioDetection {
    return {.chained = hit == Corroboration::Chained, .codecId = codecId};
}

/// Corroborate a sync candidate at @p pos declaring @p frameLen bytes. A lone short-sync hit
/// is not decisive: compressed payload aliases 11/12-bit sync words constantly. Accepted only
/// on a valid chained header one frame ahead, an exact payload fill from offset 0 (the DVB
/// one-AU-per-PES shape), or, with @p allowHeadSpan, a head frame overrunning the payload.
/// Head-span has only the header as evidence, so it is Dolby-only (exact 16-bit sync); on the
/// short syncs it would reopen the alias hole. All three anchor at offset 0 or a validated
/// neighbor; a length that merely lands on the boundary deeper in is coincidence.
template <typename SyncPredicate>
[[nodiscard]] auto CorroborateFrameLength(size_t pos, size_t frameLen, size_t size, bool allowHeadSpan,
                                          const SyncPredicate &syncAt) noexcept -> Corroboration {
    const size_t next = pos + frameLen;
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

/// Byte-length of one MPEG audio Layer II frame (ISO 11172-3 / 13818-3 LSF Table B.1).
/// Layer-II-only: the detector opens AV_CODEC_ID_MP2 and DVB (TS 101 154) mandates Layer II,
/// so accepting Layer I/III or MPEG2.5 would confirm an id the bitstream does not match.
/// Returns 0 for any reserved/free-format field: without a length, nothing can be checked against
/// the next frame header.
[[nodiscard]] auto Mp2FrameLength(uint32_t header) noexcept -> size_t {
    const uint32_t versionBits = (header >> 19) & 0x03; // 00=MPEG2.5, 01=reserved, 10=MPEG2, 11=MPEG1
    const uint32_t layerBits = (header >> 17) & 0x03;   // 00=reserved, 01=III, 10=II, 11=I
    const uint32_t bitrateIdx = (header >> 12) & 0x0F;
    const uint32_t samplerateIdx = (header >> 10) & 0x03;
    const uint32_t padding = (header >> 9) & 0x01;

    if (versionBits < 2 || layerBits != 2 || bitrateIdx == 0 || bitrateIdx == 15 || samplerateIdx == 3) {
        return 0;
    }

    constexpr std::array<std::array<uint16_t, 14>, 2> kBitrateKbps{{
        {8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160},      // MPEG2 LSF
        {32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384}, // MPEG1
    }};
    constexpr std::array<uint32_t, 3> kMpeg1SampleRates{44100, 48000, 32000};

    const size_t isMpeg1 = versionBits == 3 ? 1 : 0;
    const uint32_t bitrate = static_cast<uint32_t>(kBitrateKbps.at(isMpeg1).at(bitrateIdx - 1)) * 1000U;
    const uint32_t sampleRate = kMpeg1SampleRates.at(samplerateIdx) / (isMpeg1 != 0 ? 1U : 2U); // LSF halves the rate
    return (144U * bitrate / sampleRate) + padding; // Layer II is always 1152 samples -> coefficient 144
}

} // namespace

auto DetectAudioCodec(std::span<const uint8_t> data) noexcept -> AudioDetection {
    // First CorroborateFrameLength() match wins. A raw short-sync hit is never enough: AAC-LATM payloads
    // alias the 11-bit MPEG audio sync (0xFFE?) every few packets, and a false mp2 confirm on an
    // HE-AAC service mutes its audio for good.
    if (data.size() < 4) [[unlikely]] {
        return {};
    }

    const size_t size = data.size();
    const uint8_t *p = data.data();

    for (size_t i = 0; i + 4 <= size; ++i) {
        const uint16_t sync = ReadBe16(p + i);

        if ((sync & 0xFF00) == 0xFF00) [[unlikely]] {
            // ADTS (layer 00) and MPEG audio (layer 01/10/11) exclude each other on the layer bits.
            // Every chained predicate re-parses the neighbor header, not just its sync bits, so a
            // random second sync-alike one frame ahead cannot confirm a false first header.
            if ((sync & 0xFFF6) == 0xFFF0 && i + 6 <= size) [[unlikely]] {
                const size_t frameLen = AdtsFrameLength(p + i);
                if (frameLen != 0) {
                    const Corroboration hit = CorroborateFrameLength(
                        i, frameLen, size, /*allowHeadSpan=*/false, [p, size](size_t pos) noexcept -> bool {
                            return pos + 6 <= size && (ReadBe16(p + pos) & 0xFFF6) == 0xFFF0 &&
                                   AdtsFrameLength(p + pos) != 0;
                        });
                    if (hit != Corroboration::None) {
                        return BuildDetection(AV_CODEC_ID_AAC, hit);
                    }
                }
            }
            if ((sync & 0xFFE0) == 0xFFE0) [[likely]] {
                const size_t frameLen = Mp2FrameLength(ReadBe32(p + i));
                // Mask 0xFFFE requires the neighbor to repeat version + layer (drops only protection).
                if (frameLen != 0) {
                    const Corroboration hit = CorroborateFrameLength(
                        i, frameLen, size, /*allowHeadSpan=*/false, [p, size, sync](size_t pos) noexcept -> bool {
                            return pos + 4 <= size && (ReadBe16(p + pos) & 0xFFFE) == (sync & 0xFFFE) &&
                                   Mp2FrameLength(ReadBe32(p + pos)) != 0;
                        });
                    if (hit != Corroboration::None) {
                        return BuildDetection(AV_CODEC_ID_MP2, hit);
                    }
                }
            }
        }

        // AAC-LATM/LOAS (ISO 14496-3 sec.1.7.3): 11-bit sync + 13-bit audioMuxLengthBytes. DVB
        // carries one AudioMuxElement per PES, so exact fill (not the chained sync) usually confirms.
        if ((sync & 0xFFE0) == 0x56E0) [[unlikely]] {
            const auto muxLen = static_cast<size_t>(((sync & 0x1FU) << 8) | p[i + 2]);
            if (muxLen >= 2) {
                const Corroboration hit = CorroborateFrameLength(
                    i, muxLen + 3, size, /*allowHeadSpan=*/false, [p, size](size_t pos) noexcept -> bool {
                        if (pos + 3 > size || (ReadBe16(p + pos) & 0xFFE0) != 0x56E0) {
                            return false;
                        }
                        const auto nextMuxLen = static_cast<size_t>(((ReadBe16(p + pos) & 0x1FU) << 8) | p[pos + 2]);
                        return nextMuxLen >= 2;
                    });
                if (hit != Corroboration::None) {
                    return BuildDetection(AV_CODEC_ID_AAC_LATM, hit);
                }
            }
        }

        // AC-3 / E-AC-3 share sync 0x0B77 (ATSC A/52); bsid (byte +5 bits 7..3, A/52 sec.A.4.3)
        // tells them apart: <= 10 AC-3, 16 E-AC-3, the reserved 11-15 E-AC-3 as in FFmpeg.
        if (sync == 0x0B77 && i + 6 <= size) [[unlikely]] {
            const uint8_t bsid = (p[i + 5] >> 3) & 0x1F;
            size_t frameLen = 0;
            AVCodecID dolby = AV_CODEC_ID_NONE;
            if (bsid <= 10) {
                frameLen = Ac3FrameLength(p[i + 4] >> 6, p[i + 4] & 0x3F);
                dolby = AV_CODEC_ID_AC3;
            } else if (bsid <= 16 && (p[i + 2] >> 6) != 3) { // strmtyp 3 is reserved
                // E-AC-3 frmsiz (11 bits, bytes +2/+3): frame bytes = (frmsiz + 1) * 2.
                frameLen = (static_cast<size_t>(ReadBe16(p + i + 2) & 0x07FF) + 1) * 2;
                dolby = frameLen >= 6 ? AV_CODEC_ID_EAC3 : AV_CODEC_ID_NONE;
            }
            if (dolby != AV_CODEC_ID_NONE && frameLen != 0) {
                const Corroboration hit =
                    CorroborateFrameLength(i, frameLen, size, /*allowHeadSpan=*/true,
                                           [p](size_t pos) noexcept -> bool { return ReadBe16(p + pos) == 0x0B77; });
                if (hit != Corroboration::None) {
                    return BuildDetection(dolby, hit);
                }
            }
        }

        // DTS Coherent Acoustics core (ETSI TS 102 114). The 32-bit sync is unambiguous, but a lone
        // sync is still one header of evidence: chained=false keeps the 2-of-2 payload rule.
        if (ReadBe32(p + i) == 0x7FFE8001) [[unlikely]] {
            return BuildDetection(AV_CODEC_ID_DTS, Corroboration::SingleFrame);
        }

        // TrueHD major sync (0xF8726FBA, Dolby TrueHD sec.5.3): mandatory in the first frame and
        // periodic after. Its rate code picks the passthrough carrier: 48 or 44.1 kHz times 1, 2 or 4.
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
    // Single Annex-B pass accumulating per-codec "strong NAL" evidence. Thresholds:
    //   HEVC   -- popcount(seenMask) >= 2 AND (VPS bit set OR popcount(params) >= 2)
    //   H.264  -- popcount(seenMask) >= 2 of {SPS, PPS, IDR}
    //   MPEG-2 -- sequence_header(0xB3) AND (extension(0xB5) OR GOP(0xB8))
    //
    // Cross-codec hazard: MPEG-2 slice start codes (0x01..0xAF) read as H.264/HEVC NAL headers
    // alias SPS/PPS/IDR/VPS types and inflate avc/hevc evidence with phantom hits. Confirmed
    // MPEG-2 voids avc/hevc via the !mpegOk gates below.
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
        // memchr skips the long zero-free runs that dominate compressed video; SIMD on x86_64.
        const auto *found = static_cast<const uint8_t *>(std::memchr(p + i, 0x00, size - i));
        if (!found) [[unlikely]] {
            break;
        }
        i = static_cast<size_t>(found - p);

        if (i + 4 > size) [[unlikely]] {
            break;
        }

        const size_t startCodeLen = AnnexBStartCodeLength(p, size, i);
        if (startCodeLen == 0) {
            ++i;
            continue;
        }

        const size_t nalPos = i + startCodeLen;
        if (nalPos >= size) [[unlikely]] {
            break;
        }

        const uint8_t nalHeader0 = p[nalPos];

        // 0xB3/0xB5/0xB8 set the H.264/HEVC forbidden_zero_bit, so they are unambiguous MPEG-2 start
        // codes. mpeg2 seenMask: sequence_header(0xB3)=0x01, extension(0xB5)=0x02, GOP(0xB8)=0x04.
        if (nalHeader0 == 0xB3 || nalHeader0 == 0xB5 || nalHeader0 == 0xB8) {
            uint8_t bit = 0x04;
            if (nalHeader0 == 0xB3) {
                bit = 0x01;
            } else if (nalHeader0 == 0xB5) {
                bit = 0x02;
            }
            mpeg2.Note(bit, i);
            // Early exit on the mpegOk threshold used below.
            if ((mpeg2.seenMask & 0x01) != 0 && (mpeg2.seenMask & 0x06) != 0) [[unlikely]] {
                break;
            }
        }

        // HEVC NAL header (2 bytes, H.265 sec.7.3.1.2):
        //   byte0: forbidden_zero_bit(1) | nal_unit_type(6) | nuh_layer_id_high(1)
        //   byte1: nuh_layer_id_low(5)   | nuh_temporal_id_plus1(3)
        // Require nuh_layer_id == 0: H.264 header bytes alias HEVC types (0x41, a non-IDR slice,
        // reads as type 32 VPS) but rarely carry a zero layer id. nuh_temporal_id_plus1 == 0 is
        // forbidden, a cheap H.264 reject too.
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
                    // IDR_W_RADL(19)/IDR_N_LP(20)/CRA(21) need a prior param set: H.264 bytes
                    // 0x27/0x28 alias HEVC types 19/20.
                    bit = 0x08;
                }

                if (bit != 0) {
                    hevc.Note(bit, i);
                }
            }
        }

        // H.264 NAL header (1 byte, sec.7.3.1): forbidden_zero_bit(1)|nal_ref_idc(2)|type(5).
        // Spec requires nal_ref_idc != 0 for SPS(7)/PPS(8)/IDR(5) (sec.7.4.1), which also rejects
        // MPEG-2 slice start codes 0x01..0x1F.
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

    // VPS is essentially HEVC-unique, so VPS + one more NAL suffices; without it, two param sets.
    const int hevcHits = std::popcount(hevc.seenMask);
    const int hevcParams = std::popcount(static_cast<uint8_t>(hevc.seenMask & kHevcParamMask));
    const bool hevcOk = (hevcHits >= 2) && ((hevc.seenMask & 0x01) != 0 || hevcParams >= 2);

    const bool avcOk = std::popcount(avc.seenMask) >= 2;
    const bool mpegOk = ((mpeg2.seenMask & 0x01) != 0) && ((mpeg2.seenMask & 0x06) != 0);

    // Confirmed MPEG-2 voids avc/hevc (phantom hits from MPEG-2 start codes as NAL headers).
    const bool hevcFinal = hevcOk && !mpegOk;
    const bool avcFinal = avcOk && !mpegOk;

    // More distinct NAL types wins; on equal hits the later buffer position wins.
    AVCodecID best = AV_CODEC_ID_NONE;
    size_t bestPos = 0;
    int bestHits = 0;

    const auto consider = [&best, &bestPos, &bestHits](AVCodecID id, bool ok,
                                                       const CodecEvidence &ev) noexcept -> void {
        if (!ok) {
            return;
        }
        const int hits = std::popcount(ev.seenMask);
        if (best == AV_CODEC_ID_NONE || hits > bestHits || (hits == bestHits && ev.lastPos > bestPos)) {
            best = id;
            bestPos = ev.lastPos;
            bestHits = hits;
        }
    };

    consider(AV_CODEC_ID_HEVC, hevcFinal, hevc);
    consider(AV_CODEC_ID_H264, avcFinal, avc);
    consider(AV_CODEC_ID_MPEG2VIDEO, mpegOk, mpeg2);

    // avcodec_get_name(): the same lowercase names device.cpp and decoder.cpp log for this switch.
    if (best == AV_CODEC_ID_HEVC) {
        dsyslog("vaapivideo/stream: detected %s -- mask=0x%02X hits=%d pos=%zu", avcodec_get_name(best), hevc.seenMask,
                bestHits, hevc.lastPos);
    } else if (best == AV_CODEC_ID_H264) {
        dsyslog("vaapivideo/stream: detected %s -- mask=0x%02X hits=%d pos=%zu", avcodec_get_name(best), avc.seenMask,
                bestHits, avc.lastPos);
    } else if (best == AV_CODEC_ID_MPEG2VIDEO) {
        dsyslog("vaapivideo/stream: detected %s -- mask=0x%02X hits=%d pos=%zu", avcodec_get_name(best), mpeg2.seenMask,
                bestHits, mpeg2.lastPos);
    }

    return best;
}

// ============================================================================
// === SPS PEEK ===
// ============================================================================

namespace {

/// Bounds-checked bitstream reader for SPS parsing. Overrun returns 0 and sets a sticky
/// flag; callers check HasOverrun() before committing parsed values.
class BitReader {
  public:
    /// Reads @p data, which must outlive the reader.
    explicit BitReader(std::span<const uint8_t> data) noexcept : data_{data} {}

    /// True once a read or skip ran past the end: values parsed since are garbage.
    [[nodiscard]] auto HasOverrun() const noexcept -> bool { return overran_; }

    /// Read @p n bits (n in [0, 32]); returns 0 and sets overran on overrun.
    [[nodiscard]] auto ReadBits(int n) noexcept -> uint32_t {
        uint32_t value = 0;
        for (int i = 0; i < n; ++i) {
            if (bitPos_ >= data_.size() * 8) [[unlikely]] {
                overran_ = true;
                return 0;
            }
            const size_t byteIdx = bitPos_ / 8;
            const unsigned bitInByte = 7U - static_cast<unsigned>(bitPos_ % 8);
            // Unsigned before the shift: int promotion trips -Wsign-conversion against 0x01U.
            const uint32_t byteVal = data_[byteIdx];
            value = (value << 1U) | ((byteVal >> bitInByte) & 0x01U);
            ++bitPos_;
        }
        return value;
    }

    /// Unsigned Exp-Golomb (H.264 sec.9.1 / HEVC sec.9.2). 32 leading zeros (malformed or
    /// adversarial input) count as overrun.
    [[nodiscard]] auto ReadUe() noexcept -> uint32_t {
        int leadingZeros = 0;
        while (leadingZeros < 32 && ReadBits(1) == 0 && !overran_) {
            ++leadingZeros;
        }
        if (overran_ || leadingZeros >= 32) [[unlikely]] {
            overran_ = true;
            return 0;
        }
        const uint32_t suffix = ReadBits(leadingZeros);
        return (1U << leadingZeros) - 1U + suffix;
    }

    /// Skip @p n bits; past the end only sets the overrun flag.
    auto Skip(int n) noexcept -> void {
        const auto step = static_cast<size_t>(n);
        if (bitPos_ + step > data_.size() * 8) [[unlikely]] {
            overran_ = true;
            return;
        }
        bitPos_ += step;
    }

  private:
    std::span<const uint8_t> data_; ///< Bytes being read
    size_t bitPos_{0};              ///< Next bit, counted from the MSB of data_[0]
    bool overran_{false};           ///< Sticky: set by the first overrun
};

/// Returns a span over the payload (after the header) of the first Annex-B NAL of @p targetType,
/// or an empty span. H.264: type = low 5 bits of byte 0, 1-byte header. HEVC: type = bits 1..6
/// of byte 0 (H.265 sec.7.3.1.2), 2-byte header.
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

        const size_t startCodeLen = AnnexBStartCodeLength(p, size, i);
        if (startCodeLen == 0) {
            ++i;
            continue;
        }
        const size_t nalPos = i + startCodeLen;
        if (nalPos >= size) {
            break;
        }

        uint8_t nalType = 0;
        size_t headerLen = 0;
        if (codec == AV_CODEC_ID_H264) {
            // Reject forbidden_zero_bit != 0.
            if ((p[nalPos] & 0x80) != 0) {
                i = nalPos;
                continue;
            }
            nalType = p[nalPos] & 0x1F;
            headerLen = 1;
        } else if (codec == AV_CODEC_ID_HEVC) {
            // Reject forbidden_zero_bit != 0.
            if (nalPos + 1 >= size || (p[nalPos] & 0x80) != 0) {
                i = nalPos;
                continue;
            }
            nalType = (p[nalPos] >> 1) & 0x3F;
            headerLen = 2;
        } else {
            return {};
        }

        if (nalType == targetType) {
            const size_t payloadStart = nalPos + headerLen;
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

/// True iff @p profileIdc carries the extended SPS fields (chroma_format_idc,
/// bit_depth_luma_minus8 and the rest of H.264 sec.7.3.2.1.1). Not the same as high bit depth:
/// High(100) and Scalable Baseline(83) are 8-bit but carry the syntax, which the cursor must cross.
[[nodiscard]] constexpr auto HasH264ExtendedSpsFields(int profileIdc) noexcept -> bool {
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

/// Returns @p nal with emulation-prevention bytes (00 00 03) removed, as bit-field parsing
/// requires (H.264 sec.7.4.1.1, HEVC sec.7.4.2.4).
[[nodiscard]] auto StripEmulationPreventionBytes(std::span<const uint8_t> nal) noexcept -> std::vector<uint8_t> {
    std::vector<uint8_t> rbsp;
    rbsp.reserve(nal.size());
    const size_t n = nal.size();
    for (size_t i = 0; i < n; ++i) {
        // An EPB is followed only by 0x00..0x03 (H.264 sec.7.4.1.1); `00 00 03 <other>` is malformed.
        if (i + 3 < n && nal[i] == 0x00 && nal[i + 1] == 0x00 && nal[i + 2] == 0x03 && nal[i + 3] <= 0x03) {
            rbsp.push_back(0x00);
            rbsp.push_back(0x00);
            i += 2; // skip the 0x03 stuffing byte
        } else {
            rbsp.push_back(nal[i]);
        }
    }
    return rbsp;
}

/// Parse H.264 SPS for profile / level / bit depth. chroma_format_idc is read only to reach
/// bit_depth_luma_minus8 (the pipeline is 4:2:0 only); profiles without the extended fields
/// (HasH264ExtendedSpsFields()) are 8-bit.
[[nodiscard]] auto ParseH264Sps(std::span<const uint8_t> sps) noexcept -> VideoStreamInfo {
    VideoStreamInfo info;
    info.codecId = AV_CODEC_ID_H264;
    if (sps.size() < 3) {
        return info;
    }

    // profile_idc, constraint_set_flags, level_idc: the first three bytes.
    info.profile = static_cast<int>(sps[0]);
    info.level = static_cast<int>(sps[2]);

    const std::vector<uint8_t> rbsp = StripEmulationPreventionBytes(sps.subspan(3));
    BitReader br{std::span<const uint8_t>{rbsp.data(), rbsp.size()}};

    (void)br.ReadUe(); // seq_parameter_set_id
    if (br.HasOverrun()) [[unlikely]] {
        return info;
    }

    if (HasH264ExtendedSpsFields(info.profile)) {
        const uint32_t chromaFormatIdc = br.ReadUe();
        if (chromaFormatIdc == 3) {
            (void)br.ReadBits(1); // separate_colour_plane_flag
        }
        const uint32_t bitDepthLumaMinus8 = br.ReadUe();
        if (br.HasOverrun()) {
            return info;
        }
        info.bitDepth = (bitDepthLumaMinus8 >= 2) ? BitDepth::k10 : BitDepth::k8;
        info.hasSps = true;
    } else {
        info.bitDepth = BitDepth::k8;
        info.hasSps = true;
    }

    return info;
}

/// Parse HEVC SPS for profile / level / bit depth / coded size: profile_tier_level (H.265
/// sec.7.3.3), then seq_parameter_set_rbsp (sec.7.3.2.2.1). chroma_format_idc is only crossed.
[[nodiscard]] auto ParseHevcSps(std::span<const uint8_t> sps) noexcept -> VideoStreamInfo {
    VideoStreamInfo info;
    info.codecId = AV_CODEC_ID_HEVC;
    if (sps.size() < 2) {
        return info;
    }
    const std::vector<uint8_t> rbsp = StripEmulationPreventionBytes(sps);
    BitReader br{std::span<const uint8_t>{rbsp.data(), rbsp.size()}};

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
    // Spec cap is 6; the clamp only guards .at() (the 3-bit field already stays below 8).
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

    // seq_parameter_set_rbsp() fields after profile_tier_level():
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
    info.bitDepth = (bitDepthLumaMinus8 >= 2) ? BitDepth::k10 : BitDepth::k8;
    info.hasSps = true;
    return info;
}

/// Parse the MPEG-2 sequence_header (ISO 13818-2 sec.6.2.2.1) for coded size and the following
/// sequence_extension (0xB5) for progressive_sequence, the authoritative interlace verdict (see
/// ShouldDeinterlaceFrame), and chroma_format: 4:2:2 (contribution feeds) has no VA-API decode.
[[nodiscard]] auto ParseMpeg2SequenceHeader(std::span<const uint8_t> data) noexcept -> VideoStreamInfo {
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

        const size_t startCodeLen = AnnexBStartCodeLength(p, size, i);
        if (startCodeLen == 0) {
            ++i;
            continue;
        }
        const size_t headerPos = i + startCodeLen;
        if (headerPos + 4 > size) {
            break;
        }
        if (!info.hasSps) { // scanning for sequence_header_code: horizontal_size(12) + vertical_size(12)
            if (p[headerPos] == 0xB3) {
                const uint32_t hv = ReadBe24(p + headerPos + 1);
                info.codedWidth = static_cast<int>((hv >> 12) & 0x0FFF);
                info.codedHeight = static_cast<int>(hv & 0x0FFF);
                info.hasSps = info.codedWidth > 0 && info.codedHeight > 0;
            }
            i = headerPos;
            continue;
        }
        // The first start code after the sequence_header decides. MPEG-2 mandates the
        // sequence_extension here (id 0x1 in byte +1's top nibble; progressive_sequence is bit 3 of
        // byte +2). Any other start code means MPEG-1 (also detected as mpeg2video), always
        // progressive, so the caller never blocks on it. A 0xB5 with another extension id is
        // malformed: the verdict stays unset and the caller retries rather than assume progressive.
        if (p[headerPos] == 0xB5 && (p[headerPos + 1] >> 4) == 0x1) {
            info.hasStreamInterlaceInfo = true;
            info.streamInterlaced = (p[headerPos + 2] & 0x08) == 0;
            info.mpeg2Chroma422 = (p[headerPos + 2] & 0x06) == 0x04; // chroma_format 2
        } else if (p[headerPos] != 0xB5) {
            info.hasStreamInterlaceInfo = true; // MPEG-1: no sequence_extension -> progressive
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
        return ParseMpeg2SequenceHeader(accessUnit);
    }
    // No parameter set found, or a codec without in-band parsing: hasSps stays false.
    return info;
}
