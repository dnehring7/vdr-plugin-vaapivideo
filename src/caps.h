// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file caps.h
 * @brief Consolidated hardware capability snapshots (GPU, display, audio sink).
 *
 * Filled when the hardware attaches and read-only afterward; a re-probe replaces a struct as a whole. Plain value
 * types, each caller owns its copy.
 *
 * The parsers of the EDID and ELD bytes are here, free of any device handle and so unit-testable; cVaapiDisplay and
 * cAudioProcessor read those blobs, because they own the DRM connector and the ALSA control. Only ProbeGpuCaps() opens
 * its own VADisplay.
 *
 * DisplayCaps carries capability bits only; the DRM property IDs for atomic commits are mutable state inside
 * cVaapiDisplay. AudioSinkCaps is the single source for passthrough eligibility and the PCM channel and sample-size
 * caps, GpuCaps for the hardware codec and VPP flags.
 */

#ifndef VDR_VAAPIVIDEO_CAPS_H
#define VDR_VAAPIVIDEO_CAPS_H

#include "common.h"

// C++ Standard Library
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// ============================================================================
// === GPU CAPABILITIES ===
// ============================================================================

/// VAAPI decode and VPP capabilities, probed once from the render node.
struct GpuCaps {
    // --- Decode ---
    // One flag per codec, profile and bit depth: the driver advertises the VLD entrypoint AND the profile's RT format
    // (YUV420 for 8-bit, YUV420_10 for 10-bit), as VLD alone may decode into a surface class the filter chain cannot
    // take.
    bool hwAv1{};         ///< VAProfileAV1Profile0, 8-bit
    bool hwAv1Main10{};   ///< VAProfileAV1Profile0, 10-bit
    bool hwH264{};        ///< VAProfileH264ConstrainedBaseline/Main/High/High10, 8-bit
    bool hwH264High10{};  ///< VAProfileH264High10, 10-bit
    bool hwHevc{};        ///< VAProfileHEVCMain or Main10, 8-bit
    bool hwHevcMain10{};  ///< VAProfileHEVCMain10, 10-bit (HDR prerequisite)
    bool hwMpeg2{};       ///< VAProfileMPEG2Simple or Main, 8-bit
    bool hwVp9{};         ///< VAProfileVP9Profile0, 8-bit
    bool hwVp9Profile2{}; ///< VAProfileVP9Profile2, 10-bit
    bool hwVvc{};         ///< VAProfileVVCMain10, 8-bit
    bool hwVvcMain10{};   ///< VAProfileVVCMain10, 10-bit

    // --- VPP filters ---
    std::string deintMode;    ///< Best deinterlacing mode, named for deinterlace_vaapi; "" = none
    unsigned deintModeMask{}; ///< Bit (1u<<VppDeintMode) per advertised mode, for ClampDeintMode()
    bool mapsSurfaces{}; ///< Mapped surfaces read fast: iHD maps a copy in normal memory, others uncached GPU memory
    bool vppDenoise{};   ///< VAProcFilterNoiseReduction and FFmpeg's denoise_vaapi available
    bool vppP010{};      ///< Driver allocates P010 surfaces; HDR passthrough prerequisite
    bool vppSharpness{}; ///< VAProcFilterSharpening and FFmpeg's sharpness_vaapi available

    // --- Diagnostics ---
    std::string vendorName; ///< vaQueryVendorString(); logged, and the source of mapsSurfaces
};

/// Probes decode profiles and VPP filters of @p renderNode on a throwaway VADisplay: on FFmpeg's, destroying the probe
/// context breaks every later vaCreateContext() (iHD 24.x). std::nullopt on a hard failure (render node, VA display,
/// profile list, VideoProc entrypoint, NV12 surface, VPP context) aborts the hardware attach; all hw* flags false is
/// valid and leaves decoding to software.
[[nodiscard]] auto ProbeGpuCaps(std::string_view renderNode) noexcept -> std::optional<GpuCaps>;

// ============================================================================
// === DISPLAY CAPABILITIES ===
// ============================================================================

/// How 10 bpc reach the sink in one display mode.
enum class DeepLink : uint8_t {
    None,   ///< Not at all: the link carries 8 bpc
    Rgb,    ///< As RGB, the drivers' default
    Yuv420, ///< Only as YCbCr 4:2:0, which halves the clock (4K at 50/60 Hz over HDMI 2.0)
};

/// Capability bits of DRM/KMS output and HDMI sink, from the video plane's IN_FORMATS blob, the connector properties
/// and the CTA-861 EDID data blocks.
struct DisplayCaps {
    // --- DRM plane ---
    bool planeEncodingBt2020{}; ///< COLOR_ENCODING offers BT.2020 (HDR)
    bool planeEncodingBt709{};  ///< COLOR_ENCODING offers BT.709 (SDR; required even for HDR)
    bool planeSupportsP010{};   ///< IN_FORMATS of the video plane lists DRM_FORMAT_P010
    bool planeSupportsRgb10{};  ///< IN_FORMATS of the video plane lists DRM_FORMAT_XRGB2101010

    // --- Connector properties ---
    bool colorspaceBt2020Ycc{};  ///< Colorspace offers BT2020_YCC, distinct from Default
    uint8_t deepBpc{10};         ///< Link depth to ask for with 10-bit video; 12 on Intel HDMI ports that lack 10
    bool hasColorspaceEnum{};    ///< Connector has the Colorspace property
    bool hasHdrOutputMetadata{}; ///< Connector has the HDR_OUTPUT_METADATA property
    bool hasMaxBpc{};            ///< Connector has "max bpc" with at least 2 values
    bool hasYuv420Format{};      ///< "color format" offers YCbCr 4:2:0 (AUTO never picks it to gain depth)
    bool linkDithers{};          ///< Driver dithers a deeper plane down to the link depth (amdgpu); others cut the bits
    uint8_t maxBpcSupported{8};  ///< Highest "max bpc" value; clamped to [8, 16] at probe time

    // --- EDID sink flags ---
    bool sinkBt2020Rgb{};      ///< Colorimetry Data Block lists BT.2020 RGB; laptop panels list it alone
    bool sinkBt2020Ycc{};      ///< Colorimetry Data Block lists BT.2020 Y'CbCr
    bool sinkDeepRgb{};        ///< Takes #deepBpc as RGB: HDMI VSDB, or without one the EDID 1.4 depth
    bool sinkDeepYuv420{};     ///< Takes #deepBpc as YCbCr 4:2:0: HF-VSDB or HF-SCDB
    bool sinkHdmi{};           ///< HDMI VSDB present: its deep-color flags apply, not the EDID 1.4 depth
    bool sinkHdr10Pq{};        ///< HDR Static Metadata block lists SMPTE ST 2084 (HDR10)
    bool sinkHlg{};            ///< HDR Static Metadata block lists ARIB STD-B67 (HLG)
    uint32_t sinkMaxTmdsKhz{}; ///< Highest TMDS clock of HDMI VSDB, HF-VSDB or HF-SCDB; 0 = none declared
    bool sinkYuv420Only{};     ///< Lists modes it takes in YCbCr 4:2:0 only, without RGB

    // --- Queries ---
    /// True if the video plane scans out 10-bit SDR: P010 with BT.709 encoding, or 10-bit RGB.
    [[nodiscard]] auto CanDriveDeepPlane() const noexcept -> bool;
    [[nodiscard]] auto CanDriveHdrPlane() const noexcept -> bool; ///< Without the sink's EDID, for HdrMode::On
    /// True if display hardware and sink support @p kind, for HdrMode::Auto. BT.2020 as Y'CbCr or RGB will do, as
    /// cVaapiDisplay::SelectLinkFormat() picks a matching link.
    [[nodiscard]] auto HasHdrKind(StreamHdrKind kind) const noexcept -> bool;
    /// The format that carries #deepBpc at @p modeClockKhz within the sink's TMDS limit, beyond which the kernel falls
    /// back to 8 bpc. 4:2:0 still needs an atomic check, as the EDID allows it in some modes only.
    [[nodiscard]] auto SelectDeepLink(uint32_t modeClockKhz) const noexcept -> DeepLink;
};

/// Add the sink flags and the TMDS limit of a raw EDID blob to @p caps, whose deepBpc picks the deep-color flags.
auto ParseEdidSinkCaps(std::span<const uint8_t> edid, DisplayCaps &caps) noexcept -> void;

// ============================================================================
// === AUDIO SINK CAPABILITIES ===
// ============================================================================

/// HDMI sink audio capabilities from the ALSA ELD (CEA-861 Short Audio Descriptors). Without one the defaults, stereo
/// PCM at 48 kHz, are safe, and @c hasEld tells an unreadable ELD from a sink without compressed formats.
struct AudioSinkCaps {
    bool hasEld{false}; ///< A valid ELD was read

    // --- PCM ---
    uint8_t pcmMaxChannels{2};    ///< Most linear-PCM channels of any LPCM SAD; 2..8
    std::vector<int> pcmRates;    ///< LPCM sample rates (Hz), ascending, unique; empty = {48000}. Diagnostics only.
    uint8_t pcmSampleSizes{0x01}; ///< Sizes of all LPCM SADs (bit0 16, bit1 20, bit2 24 bits); diagnostics only
    /// Channels of the widest LPCM SAD with 20- or 24-bit samples, 0 if none: a sink may take 24 bits in stereo but
    /// only 16 in 7.1.
    uint8_t pcmWideChannels{0};
    /// CEA-861 Speaker Allocation mask (ELD byte 7), 0 if absent; diagnostics only. From bit0: FL/FR, LFE, FC, RL/RR,
    /// RC, FLC/FRC, RLC/RRC.
    uint8_t speakerAllocation{0};

    // --- IEC61937 passthrough formats ---
    bool aac{};    ///< AAC in any form; diagnostics only, as it stays on the PCM path
    bool ac3{};    ///< Dolby Digital (AC-3)
    bool ac4{};    ///< AC-4
    bool dts{};    ///< DTS core
    bool dtshd{};  ///< DTS-HD, which includes the DTS core
    bool eac3{};   ///< Dolby Digital Plus (E-AC-3)
    bool mpegh{};  ///< MPEG-H 3D Audio
    bool truehd{}; ///< Dolby TrueHD

    // --- Queries ---
    /// True if the sink takes @p codec as IEC61937. False for AAC and every codec without a flag above.
    [[nodiscard]] auto CanDecode(AVCodecID codec) const noexcept -> bool;
};

/// The speaker groups of a CEA-861 allocation mask for the log, such as "FL/FR,LFE,FC"; "unspecified" for 0.
[[nodiscard]] auto FormatSpeakers(uint8_t allocation) noexcept -> std::string;

/// Parses a raw HDMI ELD, the bytes of the ALSA "ELD" control. std::nullopt when @p eld is shorter than the fixed
/// header, all zero (disconnected) or has a truncated SAD block; an ELD without SADs is a valid PCM-only sink.
[[nodiscard]] auto ParseEldSinkCaps(std::span<const uint8_t> eld) noexcept -> std::optional<AudioSinkCaps>;

#endif // VDR_VAAPIVIDEO_CAPS_H
