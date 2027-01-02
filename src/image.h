// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
/**
 * @file image.h
 * @brief Still pictures for the mediaplayer (photos, cover art) and the one-shot filter graph GRAB shares.
 *
 * LoadStill* decode a picture in software and convert it once into an upright master no larger than UHD: CPU work, to
 * be called off the VDR main thread. RenderStillCanvas() fits the master into an output-size canvas, so a mode change
 * repaints without decoding again.
 */

#ifndef VDR_VAAPIVIDEO_IMAGE_H
#define VDR_VAAPIVIDEO_IMAGE_H

#include "common.h"

// C++ Standard Library
#include <atomic>
#include <memory>
#include <string>
#include <string_view>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/codec_id.h>
#include <libavcodec/codec_par.h>
#include <libavcodec/packet.h>
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}
#pragma GCC diagnostic pop

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/osd.h>
#pragma GCC diagnostic pop

// ============================================================================
// === STILL PICTURES ===
// ============================================================================

/// How RenderStillCanvas() lays a picture out on the output.
struct StillCanvasSpec {
    cRect box;               ///< Area the picture is fitted into, in output pixels
    bool hdrOutput{false};   ///< Keep an HDR master's PQ/HLG (P010 canvas); false tone-maps it to SDR
    int height{0};           ///< Output height
    AspectRatio pixelAspect; ///< Output pixel aspect (64:45 on anamorphic SD)
    int width{0};            ///< Output width
};

/// A decoded picture, upright and fitted to at most 3840x2160 square pixels. An SDR master is yuv444p BT.709 limited
/// range; an HDR master is yuv444p10le BT.2020 limited range and keeps its PQ/HLG transfer, for passthrough or tone
/// mapping.
struct StillImage {
    std::unique_ptr<AVFrame, FreeAVFrame> frame; ///< The master (software frame)
    HdrStreamInfo hdrInfo;                       ///< Static metadata; kind != Sdr marks an HDR master
    double peakNits{0.0};                        ///< HDR master: measured peak light, the top of the SDR tone map
    std::string source;                          ///< Codec, size and transfer as stored, for the file info
};

/// TV-range black canvas in NV12 or P010; nullptr on an allocation failure or another format.
[[nodiscard]] auto AllocateBlackCanvas(int width, int height, AVPixelFormat format)
    -> std::unique_ptr<AVFrame, FreeAVFrame>;

/// True if this FFmpeg build can decode @p codecId in software; AV1 needs libdav1d or libaom-av1.
[[nodiscard]] auto CanDecodeStill(AVCodecID codecId) -> bool;

/// LoadStillFromUri() on a demuxer already opened to tell a picture from a film: no second fetch, and the probed
/// packets come from its buffer. @p formatCtx stays the caller's.
[[nodiscard]] auto LoadStillFromDemuxer(AVFormatContext *formatCtx, std::string_view uri,
                                        const std::atomic<bool> *stopFlag, const std::atomic<bool> *interruptFlag)
    -> std::shared_ptr<const StillImage>;

/// Decode an audio file's cover art (AVStream::attached_pic) into a master; nullptr on failure (logged).
[[nodiscard]] auto LoadStillFromPacket(const AVPacket *packet, const AVCodecParameters *codecpar)
    -> std::shared_ptr<const StillImage>;

/// Decode the first picture of @p uri (a file or URL) into a master; nullptr on failure (logged). @p stopFlag and
/// @p interruptFlag abort the load, blocking network reads included; @p openError gets the AVERROR of a failed open.
[[nodiscard]] auto LoadStillFromUri(std::string_view uri, const std::atomic<bool> *stopFlag = nullptr,
                                    const std::atomic<bool> *interruptFlag = nullptr, int *openError = nullptr)
    -> std::shared_ptr<const StillImage>;

/// Black canvas with @p image (nullptr: none) fitted into @p spec.box: NV12 BT.709 limited range, or P010 for an HDR
/// master when @p spec.hdrOutput. nullptr on failure (logged).
[[nodiscard]] auto RenderStillCanvas(const StillImage *image, const StillCanvasSpec &spec)
    -> std::unique_ptr<AVFrame, FreeAVFrame>;

// ============================================================================
// === ONE-SHOT FILTER ===
// ============================================================================

/// Feed @p in through @p chain and pull one frame in @p outFormat; nullptr on failure. YUV and HDR sources must pass
/// @p srcColorspace and @p srcColorRange even if the frame carries them, as zscale reads them from the link.
[[nodiscard]] auto RunOneShotFilter(AVFrame *in, std::string_view chain, AVPixelFormat outFormat,
                                    AVColorSpace srcColorspace = AVCOL_SPC_UNSPECIFIED,
                                    AVColorRange srcColorRange = AVCOL_RANGE_UNSPECIFIED)
    -> std::unique_ptr<AVFrame, FreeAVFrame>;

#endif // VDR_VAAPIVIDEO_IMAGE_H
