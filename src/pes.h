// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file pes.h
 * @brief PES packet parsing (ISO 13818-1 sec.2.4.3.6).
 *
 * Codec detection works on elementary-stream bytes and lives in stream.h.
 */

#ifndef VDR_VAAPIVIDEO_PES_H
#define VDR_VAAPIVIDEO_PES_H

#include "common.h"

// C++ Standard Library
#include <cstddef>
#include <cstdint>
#include <span>

// ============================================================================
// === CONSTANTS ===
// ============================================================================

/// private_stream_1 (ISO 13818-1): carries AC-3, E-AC-3 and DTS in DVB (AAC uses 0xC0--0xDF) and the DVD substreams.
inline constexpr uint8_t PES_STREAM_ID_PRIVATE = 0xBD;

/// Substream header (id, frame count, first access-unit pointer) ahead of DVD audio in private_stream_1, which the
/// decoder must not see. DVB has none.
inline constexpr size_t PES_DVD_SUBSTREAM_HEADER_BYTES = 4;

// ============================================================================
// === TYPES ===
// ============================================================================

/// Non-owning view into the buffer passed to ParsePes().
struct PesPacket {
    int64_t dts{AV_NOPTS_VALUE}; ///< Decode timestamp, 90 kHz; AV_NOPTS_VALUE if absent or corrupt
    bool isAudio{};              ///< stream_id 0xC0--0xDF or private_stream_1
    bool isVideo{};              ///< stream_id 0xE0--0xEF
    const uint8_t *payload{};    ///< Null if the packet has no payload
    size_t payloadSize{};        ///< Payload byte count
    int64_t pts{AV_NOPTS_VALUE}; ///< Presentation timestamp, 90 kHz; AV_NOPTS_VALUE if absent or corrupt
};

// ============================================================================
// === PES PARSING ===
// ============================================================================

/// The codec of a DVD audio substream id: AC-3 0x80-0x87, DTS 0x88-0x8F, LPCM 0xA0-0xA7. Frame detection cannot replace
/// it: LPCM has no sync word, and a 2 KB pack mostly holds one header of the AC-3 or DTS frames it splits, too few to
/// confirm a codec.
[[nodiscard]] constexpr auto DvdSubstreamCodec(uint8_t id) noexcept -> AVCodecID {
    switch (id & 0xF8) {
        case 0x80:
            return AV_CODEC_ID_AC3;
        case 0x88:
            return AV_CODEC_ID_DTS;
        case 0xA0:
            return AV_CODEC_ID_PCM_DVD;
        default:
            return AV_CODEC_ID_NONE;
    }
}

/// Parses one PES packet without reading past @p data. On an error (truncated input, bad start code, unsupported
/// stream_id) the payload stays null and pts/dts AV_NOPTS_VALUE.
[[nodiscard]] auto ParsePes(std::span<const uint8_t> data) noexcept -> PesPacket;

#endif // VDR_VAAPIVIDEO_PES_H
