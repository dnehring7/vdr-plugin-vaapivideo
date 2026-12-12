// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file image.h
 * @brief Still pictures for the mediaplayer (photos, cover art) and the one-shot filter graph GRAB shares.
 *
 * A picture is decoded in software, oriented and converted once into a master no larger than UHD (LoadStill*).
 * Each presentation then only fits the master into an output-size canvas (RenderStillCanvas), so a mode change
 * repaints without decoding again.
 */

#ifndef VDR_VAAPIVIDEO_IMAGE_H
#define VDR_VAAPIVIDEO_IMAGE_H

#include "common.h"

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

/// A decoded picture, oriented and fitted to at most 3840x2160 square pixels. SDR masters are yuv444p BT.709
/// limited range; HDR masters stay yuv444p10le BT.2020 limited range with their PQ/HLG transfer, so the
/// presentation can pass them through or tone-map them as the output allows.
struct StillImage {
    std::unique_ptr<AVFrame, FreeAVFrame> frame; ///< The master (software frame)
    HdrStreamInfo hdr;                           ///< kind != Sdr marks an HDR master, with its static metadata
    double peakNits{0.0};                        ///< HDR master: measured peak light, the SDR tone map's top
    /// Codec, size and transfer as stored ("mjpeg 6000x4000"), for the file info
    std::string source;
};

/// How RenderStillCanvas() lays a picture out on the output.
struct StillCanvasSpec {
    cRect box;               ///< Area the picture is fitted into, in output pixels
    bool hdrOutput{false};   ///< Keep an HDR master's PQ/HLG (P010 canvas); false tone-maps it to SDR
    int height{0};           ///< Output height (canvas size)
    AspectRatio pixelAspect; ///< Output pixel aspect (64:45 on anamorphic SD): the fit compensates for it
    int width{0};            ///< Output width (canvas size)
};

/// Output-size canvas of TV-range black: NV12 or P010. nullptr on an allocation failure or another format.
[[nodiscard]] auto AllocBlackCanvas(int width, int height, AVPixelFormat format)
    -> std::unique_ptr<AVFrame, FreeAVFrame>;

/// True if this FFmpeg build can decode pictures of @p codec in software. AV1 needs libdav1d or libaom-av1: the
/// native decoder only drives a hardware accelerator.
[[nodiscard]] auto CanDecodeStill(AVCodecID codec) -> bool;

/// Decode an embedded picture (an audio file's cover art: AVStream::attached_pic) into a master; nullptr on
/// failure (logged). CPU work: call it off the VDR main thread.
[[nodiscard]] auto LoadStillFromPacket(const AVPacket *packet, const AVCodecParameters *codecpar)
    -> std::shared_ptr<const StillImage>;

/// Decode the first picture of @p uri (a file or URL) into a master; nullptr on failure (logged). @p stop and
/// @p interrupt (optional) abort a blocking network read. CPU work: call it off the VDR main thread.
[[nodiscard]] auto LoadStillFromUri(std::string_view uri, const std::atomic<bool> *stop = nullptr,
                                    const std::atomic<bool> *interrupt = nullptr) -> std::shared_ptr<const StillImage>;

/// LoadStillFromUri() on a demuxer already open, such as one probed to tell a picture from a film: no second fetch,
/// and the packets read while probing are decoded from its buffer. @p formatCtx stays the caller's.
[[nodiscard]] auto LoadStillFromDemuxer(AVFormatContext *formatCtx, std::string_view uri, const std::atomic<bool> *stop,
                                        const std::atomic<bool> *interrupt) -> std::shared_ptr<const StillImage>;

/// Black output-size canvas with @p image (nullptr: none) fitted into @p spec.box: NV12 BT.709 limited range, or
/// P010 for an HDR master when @p spec.hdrOutput. nullptr on failure (logged).
[[nodiscard]] auto RenderStillCanvas(const StillImage *image, const StillCanvasSpec &spec)
    -> std::unique_ptr<AVFrame, FreeAVFrame>;

/// One-shot filter graph: feed @p in through @p chain plus a terminal `format=<outFmt>` and pull one frame.
/// @p srcColorspace and @p srcColorRange become buffersrc options; zscale reads them from the link, not the
/// frame, so YUV and HDR sources MUST pass them even if they are stamped on the AVFrame. nullptr on failure.
[[nodiscard]] auto RunOneShotFilter(AVFrame *in, std::string_view chain, AVPixelFormat outFmt,
                                    AVColorSpace srcColorspace = AVCOL_SPC_UNSPECIFIED,
                                    AVColorRange srcColorRange = AVCOL_RANGE_UNSPECIFIED)
    -> std::unique_ptr<AVFrame, FreeAVFrame>;

#endif // VDR_VAAPIVIDEO_IMAGE_H
