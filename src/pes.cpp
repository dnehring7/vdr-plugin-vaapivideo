// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file pes.cpp
 * @brief PES packet parsing (ISO 13818-1 sec.2.4.3.6).
 *
 * ParsePes() extracts stream-id flags, PTS/DTS and a payload span from one PES packet,
 * never reading past the supplied buffer. Codec detection lives in stream.cpp.
 */

#include "pes.h"
#include "common.h"

// C++ Standard Library
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavutil/avutil.h>
}
#pragma GCC diagnostic pop

// ============================================================================
// === CONSTANTS ===
// ============================================================================

namespace {

// Byte offsets and sizes within a PES packet header (ISO 13818-1 sec.2.4.3.6/7).
constexpr size_t PES_HEADER_MIN_BYTES = 6U;          ///< prefix(3) + stream_id(1) + PES_packet_length(2)
constexpr size_t PES_FLAGS2_OFFSET = 7U;             ///< Flags byte 2; PTS_DTS_flags in bits 7--6
constexpr size_t PES_HEADER_DATA_LENGTH_OFFSET = 8U; ///< PES_header_data_length field
constexpr size_t PES_HEADER_EXT_OFFSET = 9U;         ///< First byte of the variable-length header extension
constexpr size_t PES_TIMESTAMP_BYTES = 5U;           ///< 4-bit prefix + 33-bit PTS/DTS + 3 marker bits

constexpr uint32_t PES_START_CODE_PREFIX = 0x000001U; ///< 24-bit start_code_prefix (sec.2.4.3.6)

// stream_id ranges (sec.2.4.3.7). DVB carries AC-3/E-AC-3/DTS in private_stream_1 (0xBD), so it counts
// as audio alongside the MPEG audio range 0xC0--0xDF (MPEG audio, AAC).
constexpr uint8_t PES_STREAM_ID_AUDIO_FIRST = 0xC0; ///< MPEG audio base; mask 0xE0 covers 0xC0--0xDF
constexpr uint8_t PES_STREAM_ID_VIDEO_FIRST = 0xE0; ///< MPEG video base; mask 0xF0 covers 0xE0--0xEF

} // namespace

// ============================================================================
// === PES PARSING ===
// ============================================================================

namespace {

/// The 33-bit PTS/DTS in the 5 bytes at @p bytes; AV_NOPTS_VALUE when a marker bit is missing.
[[nodiscard]] inline auto ParseTimestamp(const uint8_t *bytes) noexcept -> int64_t {
    // Three fragments (3+15+15 bits), each followed by a marker bit that must be 1 (sec.2.4.3.7):
    // a missing one means corrupt data, whose garbage timestamp must not reach A/V sync.
    if ((bytes[0] & bytes[2] & bytes[4] & 0x01) == 0) [[unlikely]] {
        return AV_NOPTS_VALUE;
    }

    const uint64_t b32_30 = (bytes[0] >> 1) & 0x07;
    const uint64_t b29_15 = (ReadBe16(bytes + 1) >> 1) & 0x7FFF;
    const uint64_t b14_0 = (ReadBe16(bytes + 3) >> 1) & 0x7FFF;

    return static_cast<int64_t>((b32_30 << 30) | (b29_15 << 15) | b14_0);
}

} // namespace

auto ParsePes(std::span<const uint8_t> data) noexcept -> PesPacket {
    PesPacket result{};

    const size_t size = data.size();
    if (size < PES_HEADER_MIN_BYTES) [[unlikely]] {
        return result;
    }

    const uint8_t *p = data.data();

    if (ReadBe24(p) != PES_START_CODE_PREFIX) [[unlikely]] {
        return result;
    }

    const uint8_t streamId = p[3];

    const bool isVideo = (streamId & 0xF0) == PES_STREAM_ID_VIDEO_FIRST;
    const bool isAudio = ((streamId & 0xE0) == PES_STREAM_ID_AUDIO_FIRST) || (streamId == PES_STREAM_ID_PRIVATE);

    if (!isVideo && !isAudio) [[unlikely]] {
        return result;
    }

    result.isVideo = isVideo;
    result.isAudio = isAudio;

    if (size < PES_HEADER_EXT_OFFSET) [[unlikely]] {
        return result;
    }

    const uint8_t headerExtLen = p[PES_HEADER_DATA_LENGTH_OFFSET];
    const size_t headerSize = PES_HEADER_EXT_OFFSET + headerExtLen;

    if (headerSize > size) [[unlikely]] {
        return result;
    }

    // PTS_DTS_flags (bits 7--6 of flags2): 0x80 = PTS only, 0xC0 = PTS+DTS. None (0x00) and the
    // forbidden 0x40 leave pts/dts AV_NOPTS_VALUE.
    const uint8_t ptsDtsFlags = p[PES_FLAGS2_OFFSET] & 0xC0;

    if (ptsDtsFlags == 0x80) [[likely]] {
        if (headerExtLen >= PES_TIMESTAMP_BYTES) [[likely]] {
            result.pts = ParseTimestamp(p + PES_HEADER_EXT_OFFSET);
        }
    } else if (ptsDtsFlags == 0xC0) [[unlikely]] {
        if (headerExtLen >= PES_TIMESTAMP_BYTES * 2) [[likely]] {
            result.pts = ParseTimestamp(p + PES_HEADER_EXT_OFFSET);
            result.dts = ParseTimestamp(p + PES_HEADER_EXT_OFFSET + PES_TIMESTAMP_BYTES);
        }
    }

    // PES_packet_length (bytes 4--5) counts from byte 6 on; 0 means "unbounded", legal only for video
    // in TS. cTsToPes delivers a complete reassembled packet, so 0 maps to the buffer remainder; a
    // non-zero length is clamped to the buffer against truncation. The payload starts at headerSize
    // (9 + PES_header_data_length).
    size_t payloadLen = size - headerSize;
    const uint16_t pesLen = ReadBe16(p + 4);

    if (pesLen > 0) {
        const auto declared = static_cast<size_t>(pesLen);
        if (declared + 6 > headerSize) {
            payloadLen = std::min(declared + 6 - headerSize, payloadLen);
        } else {
            payloadLen = 0;
        }
    }

    if (payloadLen > 0) [[likely]] {
        result.payload = p + headerSize;
        result.payloadSize = payloadLen;
    }

    return result;
}
