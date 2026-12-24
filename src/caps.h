// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file caps.h
 * @brief Consolidated hardware capability snapshots (GPU, display, audio sink)
 *
 * Filled when the hardware attaches and read-only afterward; a re-probe replaces a struct
 * wholesale, never field by field. Plain value types; callers own their copy.
 *
 * Capability derivation lives here, consumption in the feature modules (decoder, filter,
 * display, audio). The pure byte-blob parsers are here and unit-testable; the live-handle I/O
 * that feeds them stays with the resource owner:
 *  - GpuCaps: ProbeGpuCaps() opens its own throwaway VADisplay, entirely here.
 *  - DisplayCaps: ParseEdidSinkCaps() (pure EDID) here; cVaapiDisplay's DRM connector/plane walk
 *    supplies the EDID blob and plane formats (it is interleaved with DRM property-ID capture,
 *    which must stay there).
 *  - AudioSinkCaps: ParseEldSinkCaps() (pure ELD) here; cAudioProcessor's ALSA control read
 *    supplies the ELD bytes.
 *
 * Invariants: DisplayCaps carries capability bits only; the DRM property IDs for atomic commits
 * (DrmPlaneProps, HdrConnectorProps, ModesetProps) are mutable runtime state inside
 * cVaapiDisplay. AudioSinkCaps is the single source for passthrough eligibility and the PCM
 * channel and sample-size caps, GpuCaps for the hardware codec/VPP flags.
 */

#ifndef VDR_VAAPIVIDEO_CAPS_H
#define VDR_VAAPIVIDEO_CAPS_H

#include "common.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// ============================================================================
// === GPU CAPABILITIES ===
// ============================================================================

/// VAAPI decode + VPP capabilities probed once from the render node. Kept apart from FFmpeg's
/// device handle (VaapiContext::hwDeviceRef), which the probe must not touch.
struct GpuCaps {
    // ========================================================================
    // === DECODE (codec x profile x bit-depth) ===
    // ========================================================================
    // Each flag: the driver advertises the VLD entrypoint AND the profile's RT format. VLD alone
    // may decode into a surface class the filter chain cannot take.
    bool hwAv1{};         ///< VAProfileAV1Profile0, VLD + YUV420 (8-bit)
    bool hwAv1Main10{};   ///< VAProfileAV1Profile0, VLD + YUV420_10 (10-bit)
    bool hwH264{};        ///< VAProfileH264ConstrainedBaseline/Main/High/High10, VLD + YUV420 (8-bit)
    bool hwH264High10{};  ///< VAProfileH264High10, VLD + YUV420_10 (10-bit)
    bool hwHevc{};        ///< VAProfileHEVCMain or Main10, VLD + YUV420 (8-bit)
    bool hwHevcMain10{};  ///< VAProfileHEVCMain10, VLD + YUV420_10 (10-bit / HDR prerequisite)
    bool hwMpeg2{};       ///< VAProfileMPEG2Simple or Main, VLD + YUV420
    bool hwVp9{};         ///< VAProfileVP9Profile0, VLD + YUV420 (8-bit)
    bool hwVp9Profile2{}; ///< VAProfileVP9Profile2, VLD + YUV420_10 (10-bit)
    bool hwVvc{};         ///< VAProfileVVCMain10, VLD + YUV420 (8-bit)
    bool hwVvcMain10{};   ///< VAProfileVVCMain10, VLD + YUV420_10 (10-bit)

    // ========================================================================
    // === VPP FILTERS ===
    // ========================================================================
    std::string deinterlaceMode; ///< Best VAProcDeinterlacing mode name for deinterlace_vaapi; "" = none
    /// Bit (1u<<VppDeintMode) per advertised mode, so ClampDeinterlaceMode picks only modes the driver has
    /// (a GPU may expose just one).
    unsigned deinterlaceModeMask{};
    bool vppDenoise{};   ///< VAProcFilterNoiseReduction and FFmpeg's denoise_vaapi available
    bool vppP010{};      ///< Driver allocates P010 (YUV420_10) surfaces; HDR passthrough prerequisite
    bool vppSharpness{}; ///< VAProcFilterSharpening and FFmpeg's sharpness_vaapi available

    // ========================================================================
    // === DIAGNOSTICS ===
    // ========================================================================
    std::string vendorName; ///< vaQueryVendorString output; logged at startup only
};

/// Probe VAAPI decode profiles and VPP filter capabilities from @p renderNode. Uses its own
/// throwaway VADisplay: probing on FFmpeg's has been seen to break every later vaCreateContext once
/// the probe context is destroyed (iHD 24.x). Returns std::nullopt on a hard failure (render node,
/// VA display, profile list, VideoProc entrypoint, NV12 surface or VPP context), and the caller
/// aborts the hardware attach. All hw* flags false is valid: VPP works, but no codec is usable for
/// HW decode.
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

/// DRM/KMS output + HDMI sink capability bits, from the video plane's IN_FORMATS blob, the
/// connector properties and the CTA-861 EDID data blocks. No DRM property IDs: those live in
/// cVaapiDisplay.
struct DisplayCaps {
    // ========================================================================
    // === DRM PLANE ===
    // ========================================================================
    bool planeColorEncodingBt2020{}; ///< COLOR_ENCODING enum contains BT.2020 (HDR flip target)
    bool planeColorEncodingBt709{};  ///< COLOR_ENCODING enum contains BT.709 (SDR baseline; required even for HDR)
    bool planeSupportsP010{};        ///< DRM_FORMAT_P010 in video plane IN_FORMATS blob

    // ========================================================================
    // === CONNECTOR PROPERTIES (presence) ===
    // ========================================================================
    bool hasColorspaceEnum{};    ///< Colorspace enum property exists on connector
    bool hasHdrOutputMetadata{}; ///< HDR_OUTPUT_METADATA blob property exists on connector
    bool hasMaxBpc{};            ///< "max bpc" range property exists and has >= 2 values
    bool hasYuv420Format{};      ///< "color format" property offers YCbCr 4:2:0 (AUTO never picks it to gain depth)
    bool linkDithers{};          ///< Driver dithers a deeper plane down to the link depth (amdgpu); others cut the bits
    uint8_t maxBpcSupported{8};  ///< Max value accepted by "max bpc"; clamped to [8, 16] at probe time

    // ========================================================================
    // === CONNECTOR COLORSPACE ENUM ===
    // ========================================================================
    bool colorspaceBt2020Ycc{}; ///< BT2020_YCC enum value exists and differs from Default

    // ========================================================================
    // === EDID CTA-861 SINK FLAGS ===
    // ========================================================================
    bool sinkBt2020Rgb{};         ///< Colorimetry Data Block advertises BT.2020 RGB; laptop panels list it alone
    bool sinkBt2020Ycc{};         ///< Colorimetry Data Block advertises BT.2020 Y'CbCr
    bool sinkDeepColor30{};       ///< Takes 10 bpc RGB: HDMI VSDB DC_30bit, or EDID 1.4 depth >= 10 without one
    bool sinkDeepColor30Yuv420{}; ///< Takes 10 bpc YCbCr 4:2:0: HF-VSDB or HF-SCDB DC_30bit_420
    bool sinkHdmi{};              ///< HDMI VSDB present: its deep-color flags apply, not the EDID 1.4 depth
    bool sinkHdr10Pq{};           ///< HDR Static Metadata block advertises EOTF SMPTE ST 2084 (HDR10)
    bool sinkHlg{};               ///< HDR Static Metadata block advertises EOTF ARIB STD-B67 (HLG)
    /// Highest TMDS clock the HDMI VSDB, HF-VSDB or HF-SCDB declares, in kHz; 0 = none declared (no limit known)
    uint32_t sinkMaxTmdsKhz{};

    // ========================================================================
    // === QUERIES ===
    // ========================================================================
    /// True iff the video plane scans out 10-bit SDR: P010 with the BT.709 COLOR_ENCODING.
    [[nodiscard]] auto CanDriveDeepPlane() const noexcept -> bool;

    /// True iff every KMS prerequisite for an HDR atomic commit is present. Ignores the sink EDID
    /// flags on purpose: HdrMode::On bypasses the sink check.
    [[nodiscard]] auto CanDriveHdrPlane() const noexcept -> bool;

    /// The format that carries 10 bpc in a mode of @p modeClockKhz within the sink's TMDS limit, beyond which the
    /// kernel falls back to 8 bpc. 4:2:0 still needs an atomic check, as the EDID allows it in some modes only.
    [[nodiscard]] auto SelectDeepLink(uint32_t modeClockKhz) const noexcept -> DeepLink;

    /// True iff both the display hardware and the sink declare support for @p kind. BT.2020 as Y'CbCr or RGB will do,
    /// as cVaapiDisplay::SelectLinkFormat() picks a matching link.
    /// Used by HdrMode::Auto; HdrMode::On skips this and relies on CanDriveHdrPlane().
    [[nodiscard]] auto SupportsHdrKind(StreamHdrKind kind) const noexcept -> bool;
};

/// OR the sink bits (HDR EOTFs, BT.2020, deep color, TMDS limit) from a raw EDID blob into @p caps.
/// Pure (no DRM dependency, unit-testable): reads the EDID 1.4 color depth of the base block and walks
/// every CTA-861 extension block for the HDR Static Metadata, Colorimetry, HDMI and HDMI Forum blocks.
/// Every other field of @p caps is left alone; the live DRM walk in cVaapiDisplay fills those.
auto ParseEdidSinkCaps(std::span<const uint8_t> edid, DisplayCaps &caps) noexcept -> void;

// ============================================================================
// === AUDIO SINK CAPABILITIES ===
// ============================================================================

/// HDMI sink audio capabilities from the ALSA ELD (CEA-861 Short Audio Descriptors). The defaults
/// (PCM stereo 48 kHz) are safe while @c hasEld is false, so callers can always route. The flag
/// tells "sink reports no compressed formats" from "ELD unreadable".
struct AudioSinkCaps {
    bool hasEld{false}; ///< True when cAudioProcessor::ProbeSinkCaps() read a valid ELD (ParseEldSinkCaps())

    // ========================================================================
    // === PCM BASELINE ===
    // ========================================================================
    uint8_t pcmMaxChannels{2};    ///< Max linear-PCM channel count from the LPCM SADs; range 2..8
    std::vector<int> pcmRates;    ///< LPCM sample rates (Hz), ascending, unique; empty = {48000}. Diagnostics only
    uint8_t pcmSampleSizes{0x01}; ///< Sizes of all LPCM SADs (byte 2: bit0 16, bit1 20, bit2 24 bits); diagnostics only
    /// Channels of the widest LPCM SAD that takes 20- or 24-bit samples, 0 if none: a SAD pairs its channel count
    /// with its sizes, so a sink may take 24 bits in stereo but only 16 in 7.1.
    uint8_t pcmWideChannels{0};
    /// CEA-861 Speaker Allocation mask (ELD byte 7, bits 6:0), 0 when absent: bit0 FL/FR, bit1 LFE, bit2 FC,
    /// bit3 RL/RR, bit4 RC, bit5 FLC/FRC, bit6 RLC/RRC. Diagnostics only; pcmMaxChannels drives the PCM cap.
    uint8_t speakerAlloc{0};

    // ========================================================================
    // === IEC61937 PASSTHROUGH FORMATS ===
    // ========================================================================
    /// Sink advertises AAC (base AFC 0x06 or an AAC-family EAFC). Diagnostics only: AAC and AAC-LATM (DVB
    /// LOAS/LATM) stay on the PCM path, so Supports() ignores it.
    bool aac{};
    bool ac3{};    ///< Dolby Digital (AC-3)
    bool ac4{};    ///< AC-4
    bool dts{};    ///< DTS core
    bool dtshd{};  ///< DTS-HD: DTS core passthrough too, and the HD carrier for DTS-HD MA / HRA streams
    bool eac3{};   ///< Dolby Digital Plus (E-AC-3)
    bool mpegh{};  ///< MPEG-H 3D Audio
    bool truehd{}; ///< Dolby TrueHD

    // ========================================================================
    // === QUERIES ===
    // ========================================================================
    /// True iff the sink advertises IEC61937 passthrough for @p codec. False for every codec not
    /// listed above (PCM, MP2, ...), which the PCM decode path handles, and for AAC/AAC-LATM.
    [[nodiscard]] auto Supports(AVCodecID codec) const noexcept -> bool;
};

/// Render a CEA-861 speaker-allocation mask (AudioSinkCaps::speakerAlloc) as the speaker groups it
/// advertises, such as "FL/FR,LFE,FC,RL/RR,RC,RLC/RRC"; "unspecified" for zero. For the sink-capabilities log.
[[nodiscard]] auto FormatSpeakerAlloc(uint8_t alloc) noexcept -> std::string;

/// Parse a raw HDMI ELD (the byte blob from the ALSA "ELD" control) into AudioSinkCaps. Pure (no
/// ALSA dependency, unit-testable): decodes the CEA-861 Short Audio Descriptors (passthrough flags,
/// LPCM max channels, rates and sample sizes) and the byte-7 speaker-allocation mask. Returns std::nullopt when
/// @p eld is shorter than the fixed header, all zero (disconnected) or has a truncated SAD block;
/// otherwise @c hasEld is true (a PCM-only sink with zero SADs is still a valid ELD).
[[nodiscard]] auto ParseEldSinkCaps(std::span<const uint8_t> eld) noexcept -> std::optional<AudioSinkCaps>;

#endif // VDR_VAAPIVIDEO_CAPS_H
