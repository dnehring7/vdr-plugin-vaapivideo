// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file image.cpp
 * @brief Still pictures: software decode, orientation, color and HDR handling, canvas rendering.
 *
 * Every pass runs through a one-shot libavfilter graph with explicit color parameters, so a picture shows the
 * colors its file declares: swscale's defaults would read an untagged JPEG as limited range and convert RGB with
 * the BT.601 matrix, both visibly wrong on a BT.709 output.
 */

#include "image.h"
#include "common.h"
#include "display.h"
#include "filter.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavcodec/codec.h>
#include <libavcodec/codec_id.h>
#include <libavcodec/codec_par.h>
#include <libavcodec/packet.h>
#include <libavfilter/avfilter.h>
#include <libavfilter/buffersink.h>
#include <libavfilter/buffersrc.h>
#include <libavformat/avformat.h>
#include <libavformat/avio.h>
#include <libavformat/version.h>
#include <libavutil/avutil.h>
#include <libavutil/common.h>
#include <libavutil/dict.h>
#include <libavutil/display.h>
#include <libavutil/error.h>
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
#include <libavutil/mathematics.h>
#include <libavutil/mem.h>
#include <libavutil/pixdesc.h>
#include <libavutil/pixfmt.h>
#include <libavutil/rational.h>
#include <libavutil/version.h>
}
#pragma GCC diagnostic pop

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/tools.h>
#pragma GCC diagnostic pop

namespace {

// ============================================================================
// === CONSTANTS ===
// ============================================================================

/// Peak of HLG's nominal display (BT.2100); zimg scales HLG to it, so PQ and HLG land in the same linear range.
constexpr double IMAGE_HLG_PEAK_NITS = 1000.0;
/// Diffuse white of an HDR picture (BT.2408 reference white): linear 1.0 of the SDR tone map.
constexpr int IMAGE_HDR_WHITE_NITS = 203;
/// Percentile of the per-pixel max(R,G,B) taken as a picture's peak: a few specular pixels do not darken it all.
constexpr double IMAGE_HDR_PEAK_PERCENTILE = 99.9;
/// Decoder pixel cap (AVCodecContext::max_pixels): a medium-format 100 MP photo still decodes, a crafted header
/// claiming gigapixels is refused before the decoder allocates for it.
constexpr int64_t IMAGE_DECODE_PIXELS_MAX = 100'000'000;
///@{
/// Master size cap: no output needs more than UHD, and every presentation scales from the master.
constexpr int IMAGE_MASTER_HEIGHT_MAX = 2160;
constexpr int IMAGE_MASTER_WIDTH_MAX = 3840;
///@}
/// Slice threads of a one-shot filter graph: a pool as wide as the machine costs more to start than it saves on one
/// frame (faster at UHD too).
constexpr int IMAGE_FILTER_THREAD_LIMIT = 4;
/// Packets read while looking for the picture's own stream (a container may lead with other data).
constexpr int IMAGE_READ_PACKET_LIMIT = 64;
/// swscale flags of every picture pass: lanczos keeps downscaled detail, the rest keep the colors exact.
constexpr std::string_view IMAGE_SCALE_FLAGS = "lanczos+accurate_rnd+full_chroma_int";

// ============================================================================
// === DECODE ===
// ============================================================================

/// Abort flags polled by InterruptStillLoad() during a network read.
struct StillLoadAbort {
    const std::atomic<bool> *interrupt{nullptr}; ///< A pending player command
    const std::atomic<bool> *stop{nullptr};      ///< Player shutdown
};

/// libavformat interrupt_callback; @p opaque is the StillLoadAbort.
// NOLINTNEXTLINE(misc-const-correctness) -- C-API: AVIOInterruptCB fixes the callback as int (*)(void *)
extern "C" auto InterruptStillLoad(void *opaque) -> int {
    const auto *abort = static_cast<const StillLoadAbort *>(opaque);
    if (abort == nullptr) {
        return 0;
    }
    const bool stop = abort->stop != nullptr && abort->stop->load(std::memory_order_acquire);
    const bool interrupt = abort->interrupt != nullptr && abort->interrupt->load(std::memory_order_acquire);
    return (stop || interrupt) ? 1 : 0;
}

/// Software decoder for @p codec. AV1 by name: the native decoder only drives a hardware accelerator.
[[nodiscard]] auto FindStillDecoder(AVCodecID codec) -> const AVCodec * {
    if (codec == AV_CODEC_ID_AV1) {
        constexpr std::array<const char *, 2> kAv1Decoders{{"libdav1d", "libaom-av1"}};
        for (const char *name : kAv1Decoders) {
            if (const AVCodec *decoder = avcodec_find_decoder_by_name(name); decoder != nullptr) {
                return decoder;
            }
        }
        return nullptr;
    }
    return avcodec_find_decoder(codec);
}

/// Software decoder context for the picture stream @p codecpar, opened; nullptr on failure (logged).
[[nodiscard]] auto OpenStillDecoder(const AVCodecParameters *codecpar)
    -> std::unique_ptr<AVCodecContext, FreeAVCodecContext> {
    // Checked here too: not every decoder applies max_pixels before its first allocation.
    if (static_cast<int64_t>(codecpar->width) * codecpar->height > IMAGE_DECODE_PIXELS_MAX) {
        esyslog("vaapivideo/image: %dx%d picture over the size limit", codecpar->width, codecpar->height);
        return nullptr;
    }
    const AVCodec *codec = FindStillDecoder(codecpar->codec_id);
    if (codec == nullptr) {
        esyslog("vaapivideo/image: no software decoder for %s", avcodec_get_name(codecpar->codec_id));
        return nullptr;
    }
    std::unique_ptr<AVCodecContext, FreeAVCodecContext> ctx{avcodec_alloc_context3(codec)};
    if (!ctx) [[unlikely]] {
        esyslog("vaapivideo/image: avcodec_alloc_context3 failed");
        return nullptr;
    }
    if (const int ret = avcodec_parameters_to_context(ctx.get(), codecpar); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/image: avcodec_parameters_to_context failed: %s", AvErr(ret).data());
        return nullptr;
    }
    ctx->max_pixels = IMAGE_DECODE_PIXELS_MAX;
    ctx->thread_count = 0; // auto: a large JPEG or AVIF decodes in slices or tiles, a grid's tiles in parallel
    if (const int ret = avcodec_open2(ctx.get(), codec, nullptr); ret < 0) {
        esyslog("vaapivideo/image: avcodec_open2(%s) failed: %s", codec->name, AvErr(ret).data());
        return nullptr;
    }
    return ctx;
}

/// Decode the single picture in @p packet; nullptr on failure (logged).
[[nodiscard]] auto DecodePicture(const AVCodecParameters *codecpar, const AVPacket *packet)
    -> std::unique_ptr<AVFrame, FreeAVFrame> {
    const auto ctx = OpenStillDecoder(codecpar);
    if (!ctx) {
        return nullptr;
    }
    const AVCodec *codec = ctx->codec;
    if (const int ret = avcodec_send_packet(ctx.get(), packet); ret < 0) {
        esyslog("vaapivideo/image: failed to decode %s: %s", codec->name, AvErr(ret).data());
        return nullptr;
    }
    // Drain: frame-threaded and delaying decoders hand the picture out only at the end of the stream.
    if (const int ret = avcodec_send_packet(ctx.get(), nullptr); ret < 0 && ret != AVERROR_EOF) [[unlikely]] {
        esyslog("vaapivideo/image: failed to drain %s: %s", codec->name, AvErr(ret).data());
        return nullptr;
    }
    std::unique_ptr<AVFrame, FreeAVFrame> frame{av_frame_alloc()};
    if (!frame) [[unlikely]] {
        return nullptr;
    }
    if (const int ret = avcodec_receive_frame(ctx.get(), frame.get()); ret < 0) {
        esyslog("vaapivideo/image: failed to decode %s: %s", codec->name, AvErr(ret).data());
        return nullptr;
    }
    return frame;
}

// ============================================================================
// === ORIENTATION ===
// ============================================================================

/// Filters that show an EXIF orientation (1-8) upright. 5 and 7 mirror across a diagonal.
constexpr std::array<std::string_view, 9> IMAGE_EXIF_ORIENTATION_FILTERS{{
    "",
    "",
    "hflip",
    "hflip,vflip",
    "vflip",
    "transpose=cclock_flip",
    "transpose=clock",
    "transpose=clock_flip",
    "transpose=cclock",
}};

/// Filters that show a picture with display matrix @p matrix upright, decided as fftools' autorotate does; empty
/// for none. Pictures carry only quarter turns and mirrors, so any other angle is ignored.
[[nodiscard]] auto OrientationFromMatrix(const std::array<int32_t, 9> &matrix) -> std::string_view {
    double theta = -std::round(av_display_rotation_get(matrix.data()));
    theta -= 360.0 * std::floor((theta / 360.0) + (0.9 / 360.0));
    if (std::fabs(theta - 90.0) < 1.0) {
        return matrix.at(3) > 0 ? "transpose=cclock_flip" : "transpose=clock";
    }
    if (std::fabs(theta - 180.0) < 1.0) {
        if (matrix.at(0) < 0 && matrix.at(4) < 0) {
            return "hflip,vflip";
        }
        if (matrix.at(0) < 0) {
            return "hflip";
        }
        return matrix.at(4) < 0 ? "vflip" : "";
    }
    if (std::fabs(theta - 270.0) < 1.0) {
        return matrix.at(3) < 0 ? "transpose=clock_flip" : "transpose=cclock";
    }
    return (std::fabs(theta) < 1.0 && matrix.at(4) < 0) ? "vflip" : "";
}

/// Orientation filters of a decoded picture: the frame's display matrix (FFmpeg >= 8.1 derives it from EXIF),
/// else the stream's (HEIF/AVIF irot/imir), else the EXIF tag older FFmpeg leaves in the frame metadata.
[[nodiscard]] auto OrientationOf(const AVFrame *frame, const AVCodecParameters *codecpar) -> std::string_view {
    std::array<int32_t, 9> matrix{};
    if (const AVFrameSideData *sd = av_frame_get_side_data(frame, AV_FRAME_DATA_DISPLAYMATRIX);
        sd != nullptr && sd->size >= sizeof(matrix)) {
        std::memcpy(matrix.data(), sd->data, sizeof(matrix));
        return OrientationFromMatrix(matrix);
    }
    if (const AVPacketSideData *sd =
            av_packet_side_data_get(codecpar->coded_side_data, codecpar->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
        sd != nullptr && sd->size >= sizeof(matrix)) {
        std::memcpy(matrix.data(), sd->data, sizeof(matrix));
        return OrientationFromMatrix(matrix);
    }
    if (const AVDictionaryEntry *tag = av_dict_get(frame->metadata, "Orientation", nullptr, 0);
        tag != nullptr && tag->value != nullptr) {
        const long orientation = std::strtol(tag->value, nullptr, 10);
        if (orientation >= 1 && orientation <= 8) {
            return IMAGE_EXIF_ORIENTATION_FILTERS.at(static_cast<size_t>(orientation));
        }
    }
    return {};
}

// ============================================================================
// === COLOR ===
// ============================================================================

/// swscale's name for the matrix of YUV samples in @p space.
[[nodiscard]] constexpr auto ScaleMatrixName(AVColorSpace space) noexcept -> std::string_view {
    switch (space) {
        case AVCOL_SPC_BT709:
            return "bt709";
        case AVCOL_SPC_BT2020_NCL:
        case AVCOL_SPC_BT2020_CL:
            return "bt2020";
        case AVCOL_SPC_FCC:
            return "fcc";
        case AVCOL_SPC_SMPTE240M:
            return "smpte240m";
        default:
            return "bt601";
    }
}

/// Stamp the color the samples of @p frame are in: what the file declares, else what picture formats mean when
/// they declare nothing. RGB is RGB; untagged YUV is BT.601 (JFIF, WebP and MIAF define it so), and full range,
/// which JPEG and every grayscale format use. True for an RGB frame.
auto ResolveSourceColor(AVFrame *frame, const AVPixFmtDescriptor *desc) noexcept -> bool {
    if ((desc->flags & AV_PIX_FMT_FLAG_RGB) != 0) {
        frame->colorspace = AVCOL_SPC_RGB;
        frame->color_range = AVCOL_RANGE_JPEG;
        return true;
    }
    if (frame->colorspace == AVCOL_SPC_UNSPECIFIED || frame->colorspace == AVCOL_SPC_RESERVED ||
        frame->colorspace == AVCOL_SPC_RGB) {
        frame->colorspace = AVCOL_SPC_BT470BG;
    }
    if (frame->color_range == AVCOL_RANGE_UNSPECIFIED) {
        frame->color_range = AVCOL_RANGE_JPEG;
    }
    return false;
}

/// HDR kind a picture's transfer declares; the primaries are converted to BT.2020 either way.
[[nodiscard]] constexpr auto PictureHdrKind(AVColorTransferCharacteristic trc) noexcept -> StreamHdrKind {
    switch (trc) {
        case AVCOL_TRC_SMPTE2084:
            return StreamHdrKind::Hdr10;
        case AVCOL_TRC_ARIB_STD_B67:
            return StreamHdrKind::Hlg;
        default:
            return StreamHdrKind::Sdr;
    }
}

/// Light in nits of a BT.2100 signal @p signal (0..1) with transfer @p trc (PQ or HLG; HLG through its OOTF).
[[nodiscard]] auto SignalToNits(double signal, AVColorTransferCharacteristic trc) -> double {
    if (trc == AVCOL_TRC_ARIB_STD_B67) {
        constexpr double kA = 0.17883277;
        constexpr double kB = 1.0 - (4.0 * kA);
        const double kC = 0.5 - (kA * std::log(4.0 * kA));
        const double scene = signal <= 0.5 ? signal * signal / 3.0 : (std::exp((signal - kC) / kA) + kB) / 12.0;
        return IMAGE_HLG_PEAK_NITS * std::pow(scene, 1.2);
    }
    constexpr double kM1 = 2610.0 / 16384.0;
    constexpr double kM2 = 2523.0 / 4096.0 * 128.0;
    constexpr double kC1 = 3424.0 / 4096.0;
    constexpr double kC2 = 2413.0 / 4096.0 * 32.0;
    constexpr double kC3 = 2392.0 / 4096.0 * 32.0;
    const double e = std::pow(signal, 1.0 / kM2);
    return 10000.0 * std::pow(std::max(e - kC1, 0.0) / (kC2 - (kC3 * e)), 1.0 / kM1);
}

/// Peak light of an HDR master (yuv444p10le BT.2020 limited range) in nits: IMAGE_HDR_PEAK_PERCENTILE of the
/// per-pixel max(R,G,B). Measured, not read from MaxCLL: pictures rarely carry it, and a still can afford to look.
[[nodiscard]] auto MeasurePeakNits(const AVFrame &master) -> double {
    constexpr int kBins = 1024;
    std::array<uint64_t, kBins> histogram{};
    const auto width = static_cast<size_t>(master.width);
    std::array<std::vector<uint16_t>, 3> rows{};
    for (auto &row : rows) {
        row.resize(width);
    }
    const std::vector<uint16_t> &lumaRow = rows.at(0);
    const std::vector<uint16_t> &cbRow = rows.at(1);
    const std::vector<uint16_t> &crRow = rows.at(2);
    for (int y = 0; y < master.height; ++y) {
        for (size_t plane = 0; plane < rows.size(); ++plane) {
            std::memcpy(rows.at(plane).data(),
                        master.data[plane] + (static_cast<ptrdiff_t>(y) * master.linesize[plane]),
                        width * sizeof(uint16_t));
        }
        for (size_t x = 0; x < width; ++x) {
            // BT.2020 non-constant luminance, limited range 10 bit.
            const double luma = (static_cast<double>(lumaRow.at(x)) - 64.0) / 876.0;
            const double cb = (static_cast<double>(cbRow.at(x)) - 512.0) / 896.0;
            const double cr = (static_cast<double>(crRow.at(x)) - 512.0) / 896.0;
            const double red = luma + (1.4746 * cr);
            const double green = luma - (0.16455 * cb) - (0.57135 * cr);
            const double blue = luma + (1.8814 * cb);
            const double peak = std::clamp(std::max({red, green, blue}), 0.0, 1.0);
            ++histogram.at(static_cast<size_t>(std::lround(peak * (kBins - 1))));
        }
    }
    const auto pixels = static_cast<double>(width) * static_cast<double>(master.height);
    // Rounded up: a picture of a few pixels must count at least one, or its peak reads as black.
    const auto below = static_cast<uint64_t>(std::ceil(pixels * IMAGE_HDR_PEAK_PERCENTILE / 100.0));
    uint64_t count = 0;
    size_t bin = 0;
    for (; bin + 1 < histogram.size(); ++bin) {
        count += histogram.at(bin);
        if (count >= below) {
            break;
        }
    }
    return SignalToNits(static_cast<double>(bin) / (kBins - 1), master.color_trc);
}

// ============================================================================
// === MASTER ===
// ============================================================================

/// True when FFmpeg has zscale (libzimg): HDR pictures and gamut conversions need it.
[[nodiscard]] auto HasZscale() -> bool {
    static const bool available = avfilter_get_by_name("zscale") != nullptr;
    return available;
}

/// True when @p frame declares primaries other than BT.709 and the transfer to reach linear light by.
[[nodiscard]] auto HasOtherGamut(const AVFrame &frame) noexcept -> bool {
    return frame.color_primaries != AVCOL_PRI_UNSPECIFIED && frame.color_primaries != AVCOL_PRI_RESERVED0 &&
           frame.color_primaries != AVCOL_PRI_RESERVED && frame.color_primaries != AVCOL_PRI_BT709 &&
           frame.color_trc != AVCOL_TRC_UNSPECIFIED && frame.color_trc != AVCOL_TRC_RESERVED0 &&
           frame.color_trc != AVCOL_TRC_RESERVED;
}

/// Turn a decoded picture into the master: alpha over black, fitted to UHD in square pixels, upright, and in the
/// master format (see StillImage). @p label names the picture in the log.
[[nodiscard]] auto BuildMaster(AVFrame *decoded, const AVCodecParameters *codecpar, std::string_view label)
    -> std::shared_ptr<const StillImage> {
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(static_cast<AVPixelFormat>(decoded->format));
    // The size again: a decoder that learns it only while decoding may hand out more than the header said.
    if (desc == nullptr || decoded->width <= 0 || decoded->height <= 0 ||
        static_cast<int64_t>(decoded->width) * decoded->height > IMAGE_DECODE_PIXELS_MAX) [[unlikely]] {
        esyslog("vaapivideo/image: %.*s -- unusable decoded picture", static_cast<int>(label.size()), label.data());
        return nullptr;
    }
    const bool rgb = ResolveSourceColor(decoded, desc);
    const bool alpha = (desc->flags & AV_PIX_FMT_FLAG_ALPHA) != 0;
    const StreamHdrKind hdrKind = PictureHdrKind(decoded->color_trc);
    const bool hdr = hdrKind != StreamHdrKind::Sdr;
    if (hdr && !HasZscale()) {
        esyslog("vaapivideo/image: %.*s -- HDR pictures need FFmpeg's zscale filter (libzimg)",
                static_cast<int>(label.size()), label.data());
        return nullptr;
    }
    if (hdr && decoded->color_primaries == AVCOL_PRI_UNSPECIFIED) {
        decoded->color_primaries = AVCOL_PRI_BT2020; // PQ and HLG are defined on BT.2020
    }

    // Size as shown: non-square samples widened, then axes swapped by a quarter turn. Only ever shrunk to UHD; the
    // presentation enlarges to the output itself.
    const std::string_view orientation = OrientationOf(decoded, codecpar);
    const bool swapsAxes = orientation.starts_with("transpose");
    int64_t shownW = decoded->width;
    const int64_t shownH = decoded->height;
    if (const AVRational sar = decoded->sample_aspect_ratio; sar.num > 0 && sar.den > 0 && sar.num != sar.den) {
        shownW = std::max<int64_t>(1, av_rescale(shownW, sar.num, sar.den));
    }
    const int64_t uprightW = swapsAxes ? shownH : shownW;
    const int64_t uprightH = swapsAxes ? shownW : shownH;
    const double shrink = std::min({1.0, static_cast<double>(IMAGE_MASTER_WIDTH_MAX) / static_cast<double>(uprightW),
                                    static_cast<double>(IMAGE_MASTER_HEIGHT_MAX) / static_cast<double>(uprightH)});
    const int fitW = std::max(1, static_cast<int>(std::lround(static_cast<double>(uprightW) * shrink)));
    const int fitH = std::max(1, static_cast<int>(std::lround(static_cast<double>(uprightH) * shrink)));
    // Scaled before the transform, so the scale target is the stored orientation's size.
    const int scaleW = swapsAxes ? fitH : fitW;
    const int scaleH = swapsAxes ? fitW : fitH;

    // Premultiplied alpha dropped by the conversion = the picture composited over black.
    const std::string_view alphaStep = alpha ? "premultiply=inplace=1," : "";
    const auto convert = [&](std::string_view scaleStep,
                             AVPixelFormat format) -> std::unique_ptr<AVFrame, FreeAVFrame> {
        std::string chain = std::format("{}{}", alphaStep, scaleStep);
        if (!orientation.empty()) {
            chain += ',';
            chain += orientation;
        }
        return RunOneShotFilter(decoded, chain, format, decoded->colorspace, decoded->color_range);
    };
    std::unique_ptr<AVFrame, FreeAVFrame> master;
    if (hdr) {
        // zscale keeps the PQ/HLG transfer and converts the gamut in linear light; error diffusion hides the
        // 16-to-10-bit steps of a deep PNG.
        master = convert(
            std::format("zscale=w={}:h={}:f=lanczos:d=error_diffusion:p=2020:m=2020_ncl:r=limited", scaleW, scaleH),
            AV_PIX_FMT_YUV444P10LE);
    } else {
        // Another gamut (Display P3, say) is converted to BT.709 in linear light, or its colors come out too pale. The
        // transfer stays, as for every SDR picture. Primaries zimg does not know fall through to swscale below.
        if (HasOtherGamut(*decoded) && HasZscale()) {
            master = convert(
                std::format("zscale=w={}:h={}:f=lanczos:d=error_diffusion:p=709:m=709:r=limited", scaleW, scaleH),
                AV_PIX_FMT_YUV444P);
        }
        if (!master) {
            std::string scaleStep = std::format("scale={}:{}:flags={}", scaleW, scaleH, IMAGE_SCALE_FLAGS);
            if (!rgb) {
                scaleStep += std::format(":in_color_matrix={}:in_range={}", ScaleMatrixName(decoded->colorspace),
                                         decoded->color_range == AVCOL_RANGE_JPEG ? "pc" : "tv");
            }
            scaleStep += ":out_color_matrix=bt709:out_range=tv";
            master = convert(scaleStep, AV_PIX_FMT_YUV444P);
        }
    }
    if (!master) {
        esyslog("vaapivideo/image: %.*s -- conversion failed", static_cast<int>(label.size()), label.data());
        return nullptr;
    }
    // Stamped, not trusted from the graph: the presentation passes these to its own buffersrc.
    master->colorspace = hdr ? AVCOL_SPC_BT2020_NCL : AVCOL_SPC_BT709;
    master->color_range = AVCOL_RANGE_MPEG;
    master->color_primaries = hdr ? AVCOL_PRI_BT2020 : AVCOL_PRI_BT709;
    master->color_trc = hdr ? decoded->color_trc : AVCOL_TRC_BT709;
    master->sample_aspect_ratio = AVRational{.num = 1, .den = 1};

    auto image = std::make_shared<StillImage>();
    std::string transfer;
    if (hdr) {
        image->hdr = ExtractHdrInfo(master.get());
        image->peakNits = MeasurePeakNits(*master);
        transfer = std::format(" {} {:.0f} nits", hdrKind == StreamHdrKind::Hlg ? "HLG" : "PQ", image->peakNits);
    }
    image->source =
        std::format("{} {}x{}{}", avcodec_get_name(codecpar->codec_id), decoded->width, decoded->height, transfer);
    dsyslog("vaapivideo/image: %.*s -- %s %s -> %dx%d%s%.*s", static_cast<int>(label.size()), label.data(),
            image->source.c_str(), av_get_pix_fmt_name(static_cast<AVPixelFormat>(decoded->format)), master->width,
            master->height, orientation.empty() ? "" : " ", static_cast<int>(orientation.size()), orientation.data());
    image->frame = std::move(master);
    return image;
}

// ============================================================================
// === CANVAS ===
// ============================================================================

/// Copy @p src into @p canvas at (@p x, @p y), clipped; both frames NV12 or both P010, @p x and @p y even.
auto BlitIntoCanvas(const AVFrame &src, const AVFrame &canvas, int x, int y) -> void {
    const int sampleBytes = src.format == AV_PIX_FMT_P010LE ? 2 : 1;
    const int width = std::min(src.width, canvas.width - x);
    const int height = std::min(src.height, canvas.height - y);
    if (width <= 0 || height <= 0) [[unlikely]] {
        return;
    }
    const auto rowBytes = static_cast<size_t>(width) * static_cast<size_t>(sampleBytes);
    const auto xBytes = static_cast<ptrdiff_t>(x) * sampleBytes;
    for (int row = 0; row < height; ++row) {
        std::memcpy(canvas.data[0] + (static_cast<ptrdiff_t>(y + row) * canvas.linesize[0]) + xBytes,
                    src.data[0] + (static_cast<ptrdiff_t>(row) * src.linesize[0]), rowBytes);
    }
    // Interleaved chroma: one U/V pair per two luma columns is the same byte width, on half the rows.
    for (int row = 0; row < height / 2; ++row) {
        std::memcpy(canvas.data[1] + (static_cast<ptrdiff_t>((y / 2) + row) * canvas.linesize[1]) + xBytes,
                    src.data[1] + (static_cast<ptrdiff_t>(row) * src.linesize[1]), rowBytes);
    }
}

/// Fill @p rows rows of @p plane with the repeated little-endian 16-bit @p sample (P010 holds 10 bits in the
/// high bits of each sample).
auto FillPlane16(uint8_t *plane, int linesize, int rows, uint16_t sample) -> void {
    std::vector<uint8_t> line(static_cast<size_t>(linesize));
    for (size_t i = 0; i + 1 < line.size(); i += 2) {
        line.at(i) = static_cast<uint8_t>(sample & 0xFFU);
        line.at(i + 1) = static_cast<uint8_t>(sample >> 8U);
    }
    for (int row = 0; row < rows; ++row) {
        std::memcpy(plane + (static_cast<ptrdiff_t>(row) * linesize), line.data(), line.size());
    }
}

// ============================================================================
// === TILE GRIDS ===
// ============================================================================

/// A tile grid: the stream group that holds the tiles and its layout.
struct TileGrid {
    const AVStreamGroup *group{nullptr};          ///< The tiles are its streams
    const AVStreamGroupTileGrid *layout{nullptr}; ///< Placement of the tiles; nullptr = no grid
};

/// The tile grid a HEIF or AVIF file presents as its primary picture (phone cameras store 512x512 tiles); no
/// layout for a single coded picture.
[[nodiscard]] auto FindTileGrid(const AVFormatContext *formatCtx) noexcept -> TileGrid {
    for (unsigned i = 0; i < formatCtx->nb_stream_groups; ++i) {
        const AVStreamGroup *group = formatCtx->stream_groups[i];
        if (group->type != AV_STREAM_GROUP_PARAMS_TILE_GRID || (group->disposition & AV_DISPOSITION_DEFAULT) == 0 ||
            group->nb_streams == 0) {
            continue;
        }
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) -- C-API: AVStreamGroup.params, tagged by type
        const AVStreamGroupTileGrid *layout = group->params.tile_grid;
        if (layout != nullptr && layout->nb_tiles > 0) {
            return {.group = group, .layout = layout};
        }
    }
    return {};
}

/// Read the packet of each coded tile of @p grid into @p packets, indexed like the group's streams (a tile placed
/// twice is one stream); false if the file ends first (logged).
[[nodiscard]] auto ReadTilePackets(AVFormatContext *formatCtx, const TileGrid &grid,
                                   std::vector<std::unique_ptr<AVPacket, FreeAVPacket>> &packets,
                                   const std::string &path) -> bool {
    const AVStreamGroupTileGrid &layout = *grid.layout;
    std::vector<size_t> tileOfStream(formatCtx->nb_streams, packets.size()); // packets.size() = not a tile
    for (unsigned i = 0; i < layout.nb_tiles; ++i) {
        const unsigned idx = layout.offsets[i].idx;
        if (idx >= grid.group->nb_streams) [[unlikely]] {
            esyslog("vaapivideo/image: cannot show '%s' -- broken tile grid", path.c_str());
            return false;
        }
        tileOfStream.at(static_cast<size_t>(grid.group->streams[idx]->index)) = idx;
    }
    const std::unique_ptr<AVPacket, FreeAVPacket> packet{av_packet_alloc()};
    if (!packet) [[unlikely]] {
        return false;
    }
    // One packet per picture; other pictures (thumbnail, alpha, depth) may come first.
    size_t missing = packets.size();
    for (unsigned n = 0; missing > 0 && n < formatCtx->nb_streams + IMAGE_READ_PACKET_LIMIT; ++n) {
        if (const int ret = av_read_frame(formatCtx, packet.get()); ret < 0) {
            if (ret != AVERROR_EXIT) {
                esyslog("vaapivideo/image: failed to read '%s': %s", path.c_str(), AvErr(ret).data());
            }
            return false;
        }
        const auto stream = static_cast<size_t>(packet->stream_index);
        if (const size_t idx = stream < tileOfStream.size() ? tileOfStream.at(stream) : packets.size();
            idx < packets.size() && !packets.at(idx)) {
            packets.at(idx).reset(av_packet_clone(packet.get()));
            if (!packets.at(idx)) [[unlikely]] {
                return false;
            }
            --missing;
        }
        av_packet_unref(packet.get());
    }
    if (missing > 0) {
        esyslog("vaapivideo/image: '%s' lacks %zu of its %zu tiles", path.c_str(), missing, packets.size());
        return false;
    }
    return true;
}

/// Move every frame @p ctx has ready into @p tiles at the index its pts carries, each charged to @p pixelBudget;
/// 0 once none is left, else the decode error.
[[nodiscard]] auto ReceiveTiles(AVCodecContext *ctx, std::vector<std::unique_ptr<AVFrame, FreeAVFrame>> &tiles,
                                int64_t &pixelBudget) -> int {
    while (true) {
        std::unique_ptr<AVFrame, FreeAVFrame> frame{av_frame_alloc()};
        if (!frame) [[unlikely]] {
            return AVERROR(ENOMEM);
        }
        if (const int ret = avcodec_receive_frame(ctx, frame.get()); ret < 0) {
            return (ret == AVERROR(EAGAIN) || ret == AVERROR_EOF) ? 0 : ret;
        }
        if (frame->pts >= 0 && std::cmp_less(frame->pts, tiles.size())) {
            // Cropped or overlapping tiles can hold far more pixels than the canvas shows.
            pixelBudget -= static_cast<int64_t>(frame->width) * frame->height;
            if (pixelBudget < 0) {
                return AVERROR_INVALIDDATA;
            }
            tiles.at(static_cast<size_t>(frame->pts)) = std::move(frame);
        }
    }
}

/// Decode @p packets, one tile each, on one decoder for @p codecpar; frames in packet order, empty on failure
/// (logged) or once @p abort fires (silent).
[[nodiscard]] auto DecodeTiles(const AVCodecParameters *codecpar,
                               std::vector<std::unique_ptr<AVPacket, FreeAVPacket>> &packets, StillLoadAbort &abort)
    -> std::vector<std::unique_ptr<AVFrame, FreeAVFrame>> {
    const auto ctx = OpenStillDecoder(codecpar);
    if (!ctx) {
        return {};
    }
    // Frame threading decodes the tiles in parallel and hands them out late; the pts names each one's tile.
    std::vector<std::unique_ptr<AVFrame, FreeAVFrame>> tiles(packets.size());
    int64_t pixelBudget = IMAGE_DECODE_PIXELS_MAX;
    int ret = 0;
    for (size_t i = 0; i < packets.size() && ret >= 0; ++i) {
        // A large grid decodes for seconds: a skip or stop must not wait for all of it.
        if (InterruptStillLoad(&abort) != 0) {
            return {};
        }
        AVPacket *packet = packets.at(i).get();
        packet->pts = static_cast<int64_t>(i);
        packet->dts = AV_NOPTS_VALUE;
        while ((ret = avcodec_send_packet(ctx.get(), packet)) == AVERROR(EAGAIN)) {
            if (ret = ReceiveTiles(ctx.get(), tiles, pixelBudget); ret < 0) {
                break;
            }
        }
        if (ret >= 0) {
            ret = ReceiveTiles(ctx.get(), tiles, pixelBudget);
        }
    }
    if (ret >= 0) {
        ret = avcodec_send_packet(ctx.get(), nullptr);
    }
    if (ret >= 0) {
        ret = ReceiveTiles(ctx.get(), tiles, pixelBudget);
    }
    if (ret < 0) {
        esyslog("vaapivideo/image: failed to decode %s tile: %s", ctx->codec->name, AvErr(ret).data());
        return {};
    }
    if (!std::ranges::all_of(tiles, [](const auto &tile) noexcept -> bool { return tile != nullptr; })) {
        esyslog("vaapivideo/image: failed to decode %s tile: no picture", ctx->codec->name);
        return {};
    }
    return tiles;
}

/// Copy @p tile into @p canvas with its top-left corner at (@p x, @p y), clipped to the canvas. Both frames have
/// the format @p desc describes; false if (@p x, @p y) splits its chroma subsampling.
[[nodiscard]] auto PasteTile(const AVFrame &tile, const AVFrame &canvas, int x, int y, const AVPixFmtDescriptor *desc)
    -> bool {
    const int alignX = (1 << desc->log2_chroma_w) - 1;
    const int alignY = (1 << desc->log2_chroma_h) - 1;
    if ((x & alignX) != 0 || (y & alignY) != 0) {
        return false;
    }
    const int x0 = std::max(x, 0);
    const int y0 = std::max(y, 0);
    const int x1 = std::min(av_sat_add32(x, tile.width), canvas.width); // offsets come from the file
    const int y1 = std::min(av_sat_add32(y, tile.height), canvas.height);
    if (x0 >= x1 || y0 >= y1) {
        return true; // outside the presented area
    }
    const int planes = av_pix_fmt_count_planes(static_cast<AVPixelFormat>(tile.format));
    for (int plane = 0; plane < planes; ++plane) {
        // The first component in the plane gives its sample step and subsampling (NV12 carries U and V together).
        int component = 0;
        while (std::cmp_less(component, desc->nb_components) &&
               std::cmp_not_equal(desc->comp[component].plane, plane)) {
            ++component;
        }
        if (std::cmp_equal(component, desc->nb_components)) [[unlikely]] {
            return false;
        }
        const bool chroma = component == 1 || component == 2;
        const int shiftX = chroma ? desc->log2_chroma_w : 0;
        const int shiftY = chroma ? desc->log2_chroma_h : 0;
        const int step = desc->comp[component].step;
        const int px0 = x0 >> shiftX;
        const int py0 = y0 >> shiftY;
        const int px1 = -((-x1) >> shiftX); // rounded up: an odd edge keeps its last chroma sample
        const int py1 = -((-y1) >> shiftY);
        av_image_copy_plane(canvas.data[plane] + (static_cast<ptrdiff_t>(py0) * canvas.linesize[plane]) +
                                (static_cast<ptrdiff_t>(px0) * step),
                            canvas.linesize[plane],
                            tile.data[plane] + (static_cast<ptrdiff_t>(py0 - (y >> shiftY)) * tile.linesize[plane]) +
                                (static_cast<ptrdiff_t>(px0 - (x >> shiftX)) * step),
                            tile.linesize[plane], (px1 - px0) * step, py1 - py0);
    }
    return true;
}

/// The picture of @p grid: its tiles decoded and pasted onto the presented area, with the grid's orientation;
/// nullptr on failure (logged) or once @p abort fires.
[[nodiscard]] auto ComposeTileGrid(AVFormatContext *formatCtx, const TileGrid &grid, const std::string &path,
                                   StillLoadAbort &abort) -> std::unique_ptr<AVFrame, FreeAVFrame> {
    const AVStreamGroupTileGrid &layout = *grid.layout;
    if (layout.width <= 0 || layout.height <= 0 ||
        static_cast<int64_t>(layout.width) * layout.height > IMAGE_DECODE_PIXELS_MAX) {
        esyslog("vaapivideo/image: %dx%d picture over the size limit", layout.width, layout.height);
        return nullptr;
    }
    // One decoder serves every tile, so they must share codec and parameter sets, as cameras write them.
    const AVCodecParameters *codecpar = grid.group->streams[0]->codecpar;
    for (unsigned i = 1; i < grid.group->nb_streams; ++i) {
        const AVCodecParameters *other = grid.group->streams[i]->codecpar;
        if (other->codec_id != codecpar->codec_id || other->extradata_size != codecpar->extradata_size ||
            (codecpar->extradata_size > 0 &&
             std::memcmp(other->extradata, codecpar->extradata, static_cast<size_t>(codecpar->extradata_size)) != 0)) {
            esyslog("vaapivideo/image: cannot show '%s' -- its tiles differ in codec or parameter sets", path.c_str());
            return nullptr;
        }
    }
    std::vector<std::unique_ptr<AVPacket, FreeAVPacket>> packets(grid.group->nb_streams);
    if (!ReadTilePackets(formatCtx, grid, packets, path)) {
        return nullptr;
    }
    const auto tiles = DecodeTiles(codecpar, packets, abort);
    if (tiles.empty()) {
        return nullptr;
    }
    const auto format = static_cast<AVPixelFormat>(tiles.front()->format);
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(format);
    if (desc == nullptr ||
        (desc->flags & (AV_PIX_FMT_FLAG_PAL | AV_PIX_FMT_FLAG_BITSTREAM | AV_PIX_FMT_FLAG_HWACCEL)) != 0 ||
        !std::ranges::all_of(tiles, [format](const auto &tile) noexcept -> bool { return tile->format == format; }))
        [[unlikely]] {
        esyslog("vaapivideo/image: cannot show '%s' -- unusable tile format", path.c_str());
        return nullptr;
    }

    std::unique_ptr<AVFrame, FreeAVFrame> canvas{av_frame_alloc()};
    if (!canvas) [[unlikely]] {
        return nullptr;
    }
    canvas->format = format;
    canvas->width = layout.width;
    canvas->height = layout.height;
    if (const int ret = av_frame_get_buffer(canvas.get(), 0); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/image: av_frame_get_buffer failed: %s", AvErr(ret).data());
        return nullptr;
    }
    // Color, range and pixel aspect from the first tile; a spot no tile covers stays black.
    if (const int ret = av_frame_copy_props(canvas.get(), tiles.front().get()); ret < 0) [[unlikely]] {
        return nullptr;
    }
    std::array<ptrdiff_t, 4> linesizes{};
    std::ranges::copy(canvas->linesize, canvas->linesize + linesizes.size(), linesizes.begin());
    if (const int ret = av_image_fill_black(canvas->data, linesizes.data(), format, canvas->color_range, canvas->width,
                                            canvas->height);
        ret < 0) [[unlikely]] {
        return nullptr;
    }
    for (unsigned i = 0; i < layout.nb_tiles; ++i) {
        if (!PasteTile(*tiles.at(layout.offsets[i].idx), *canvas,
                       av_sat_sub32(layout.offsets[i].horizontal, layout.horizontal_offset),
                       av_sat_sub32(layout.offsets[i].vertical, layout.vertical_offset), desc)) {
            esyslog("vaapivideo/image: cannot show '%s' -- tile %u off the chroma grid", path.c_str(), i);
            return nullptr;
        }
    }
    // The grid, not its tiles, carries the rotation (HEIF irot/imir). FFmpeg 7 does not export it.
#if LIBAVFORMAT_VERSION_INT >= AV_VERSION_INT(61, 9, 100)
    if (const AVPacketSideData *sd =
            av_packet_side_data_get(layout.coded_side_data, layout.nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX);
        sd != nullptr && sd->size > 0) {
        av_frame_remove_side_data(canvas.get(), AV_FRAME_DATA_DISPLAYMATRIX);
        if (const AVFrameSideData *copy = av_frame_new_side_data(canvas.get(), AV_FRAME_DATA_DISPLAYMATRIX, sd->size);
            copy != nullptr) {
            std::memcpy(copy->data, sd->data, sd->size);
        }
    }
#endif
    return canvas;
}

} // namespace

// ============================================================================
// === STILL PICTURES ===
// ============================================================================

auto AllocBlackCanvas(int width, int height, AVPixelFormat format) -> std::unique_ptr<AVFrame, FreeAVFrame> {
    if (width <= 0 || height <= 0 || (format != AV_PIX_FMT_NV12 && format != AV_PIX_FMT_P010LE)) [[unlikely]] {
        return nullptr;
    }
    std::unique_ptr<AVFrame, FreeAVFrame> canvas{av_frame_alloc()};
    if (!canvas) [[unlikely]] {
        return nullptr;
    }
    canvas->format = format;
    canvas->width = width;
    canvas->height = height;
    if (const int ret = av_frame_get_buffer(canvas.get(), 0); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/image: failed to allocate a %dx%d canvas: %s", width, height, AvErr(ret).data());
        return nullptr;
    }
    // TV-range black like the rest of the pipeline (scale_vaapi out_range=tv): code 0 would clip below black.
    const int chromaRows = (height + 1) / 2;
    if (format == AV_PIX_FMT_NV12) {
        std::memset(canvas->data[0], 16, static_cast<size_t>(canvas->linesize[0]) * static_cast<size_t>(height));
        std::memset(canvas->data[1], 128, static_cast<size_t>(canvas->linesize[1]) * static_cast<size_t>(chromaRows));
        canvas->colorspace = AVCOL_SPC_BT709;
    } else {
        FillPlane16(canvas->data[0], canvas->linesize[0], height, 64U << 6U);
        FillPlane16(canvas->data[1], canvas->linesize[1], chromaRows, 512U << 6U);
        canvas->colorspace = AVCOL_SPC_BT2020_NCL;
    }
    canvas->color_range = AVCOL_RANGE_MPEG;
    return canvas;
}

auto CanDecodeStill(AVCodecID codec) -> bool { return FindStillDecoder(codec) != nullptr; }

auto LoadStillFromPacket(const AVPacket *packet, const AVCodecParameters *codecpar)
    -> std::shared_ptr<const StillImage> {
    if (packet == nullptr || packet->size <= 0 || codecpar == nullptr) [[unlikely]] {
        return nullptr;
    }
    const auto frame = DecodePicture(codecpar, packet);
    return frame ? BuildMaster(frame.get(), codecpar, "cover art") : nullptr;
}

auto LoadStillFromUri(std::string_view uri, const std::atomic<bool> *stop, const std::atomic<bool> *interrupt)
    -> std::shared_ptr<const StillImage> {
    const std::string path{uri};
    // Declared before the context it serves, so it outlives the close.
    StillLoadAbort abort{.interrupt = interrupt, .stop = stop};
    AVFormatContext *raw = avformat_alloc_context();
    if (raw == nullptr) [[unlikely]] {
        return nullptr;
    }
    raw->interrupt_callback.callback = InterruptStillLoad;
    raw->interrupt_callback.opaque = &abort;
    // A literal name: image2 would read a "%d" in it as a frame-number pattern.
    AVDictionary *options = nullptr;
    if (av_dict_set(&options, "pattern_type", "none", 0) < 0 ||
        av_dict_set_int(&options, "rw_timeout", NETWORK_IO_TIMEOUT_US, 0) < 0) [[unlikely]] {
        av_dict_free(&options);
        avformat_free_context(raw);
        return nullptr;
    }
    const int openRet = avformat_open_input(&raw, path.c_str(), nullptr, &options); // frees raw on failure
    av_dict_free(&options);
    if (openRet < 0) {
        if (openRet != AVERROR_EXIT) {
            esyslog("vaapivideo/image: failed to open '%s': %s", path.c_str(), AvErr(openRet).data());
        }
        return nullptr;
    }
    const std::unique_ptr<AVFormatContext, FreeAVFormatContext> formatCtx{raw};
    // No avformat_find_stream_info(): picture demuxers know the codec from the header or the name, and probing
    // would decode the picture a second time.
    return LoadStillFromDemuxer(formatCtx.get(), uri, stop, interrupt);
}

auto LoadStillFromDemuxer(AVFormatContext *formatCtx, std::string_view uri, const std::atomic<bool> *stop,
                          const std::atomic<bool> *interrupt) -> std::shared_ptr<const StillImage> {
    const std::string path{uri};
    StillLoadAbort abort{.interrupt = interrupt, .stop = stop};
    const auto slash = uri.find_last_of('/');
    const std::string_view label = slash == std::string_view::npos ? uri : uri.substr(slash + 1);
    if (const TileGrid grid = FindTileGrid(formatCtx); grid.layout != nullptr) {
        const auto frame = ComposeTileGrid(formatCtx, grid, path, abort);
        if (!frame || InterruptStillLoad(&abort) != 0) {
            return nullptr;
        }
        return BuildMaster(frame.get(), grid.group->streams[0]->codecpar, label);
    }
    const int index = av_find_best_stream(formatCtx, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (index < 0) {
        esyslog("vaapivideo/image: no picture in '%s'", path.c_str());
        return nullptr;
    }
    const std::unique_ptr<AVPacket, FreeAVPacket> packet{av_packet_alloc()};
    if (!packet) [[unlikely]] {
        return nullptr;
    }
    bool found = false;
    for (int i = 0; i < IMAGE_READ_PACKET_LIMIT && !found; ++i) {
        if (const int ret = av_read_frame(formatCtx, packet.get()); ret < 0) {
            if (ret != AVERROR_EXIT) {
                esyslog("vaapivideo/image: failed to read '%s': %s", path.c_str(), AvErr(ret).data());
            }
            return nullptr;
        }
        found = packet->stream_index == index;
        if (!found) {
            av_packet_unref(packet.get());
        }
    }
    if (!found) {
        esyslog("vaapivideo/image: no picture data in '%s'", path.c_str());
        return nullptr;
    }
    // Decode and conversion poll no flag: a stop or key is checked between the stages, not only during the read.
    if (InterruptStillLoad(&abort) != 0) {
        return nullptr;
    }
    const AVCodecParameters *codecpar = formatCtx->streams[index]->codecpar;
    const auto frame = DecodePicture(codecpar, packet.get());
    if (!frame || InterruptStillLoad(&abort) != 0) {
        return nullptr;
    }
    return BuildMaster(frame.get(), codecpar, label);
}

auto RenderStillCanvas(const StillImage *image, const StillCanvasSpec &spec) -> std::unique_ptr<AVFrame, FreeAVFrame> {
    const AVFrame *master = (image != nullptr) ? image->frame.get() : nullptr;
    const bool hdrMaster = master != nullptr && image->hdr.kind != StreamHdrKind::Sdr;
    const bool keepHdr = hdrMaster && spec.hdrOutput;
    const AVPixelFormat format = keepHdr ? AV_PIX_FMT_P010LE : AV_PIX_FMT_NV12;
    auto canvas = AllocBlackCanvas(spec.width, spec.height, format);
    if (!canvas || master == nullptr) {
        return canvas;
    }
    // The fit runs in output pixels: on anamorphic SD a square-pixel picture is narrowed by the pixel aspect.
    const AspectRatio par = spec.pixelAspect;
    const uint32_t parNum = par.num > 0 ? par.num : 1;
    const uint32_t parDen = par.den > 0 ? par.den : 1;
    const auto placement = FitVideoToRect(static_cast<uint32_t>(master->width) * parDen,
                                          static_cast<uint32_t>(master->height) * parNum, spec.box);
    if (placement.width == 0) [[unlikely]] {
        return canvas;
    }
    std::string chain;
    if (!hdrMaster) {
        chain =
            std::format("scale={}:{}:flags={}:in_color_matrix=bt709:in_range=tv:out_color_matrix=bt709:out_range=tv",
                        placement.width, placement.height, IMAGE_SCALE_FLAGS);
    } else if (keepHdr) {
        chain = std::format("zscale=w={}:h={}:f=lanczos", placement.width, placement.height);
    } else {
        // Tone-mapped at the output size, so the costly float stages see only shown pixels. Linear 1.0 is diffuse
        // white; mobius stays linear up to 60% of it and rolls the rest into the top, up to the picture's own peak,
        // so highlights keep their detail (hable with peak=1 clips them). desat=0 keeps a photo's highlight colors.
        // Fractions, not decimals: FFmpeg's strtod() follows VDR's locale (see the filter presets).
        chain = std::format("zscale=w={}:h={}:f=lanczos,zscale=t=linear:npl={},format=gbrpf32le,zscale=p=bt709,"
                            "tonemap=mobius:param=3/5:desat=0:peak={:.0f}/1000,zscale=t=bt709:m=bt709:r=limited",
                            placement.width, placement.height, IMAGE_HDR_WHITE_NITS,
                            1000.0 * std::max(1.0, image->peakNits / IMAGE_HDR_WHITE_NITS));
    }
    // A new reference: the graph takes a non-const frame, the master is shared and must stay untouched.
    const std::unique_ptr<AVFrame, FreeAVFrame> input{av_frame_clone(master)};
    if (!input) [[unlikely]] {
        return nullptr;
    }
    const auto scaled = RunOneShotFilter(input.get(), chain, format, master->colorspace, master->color_range);
    if (!scaled) {
        return nullptr;
    }
    BlitIntoCanvas(*scaled, *canvas, static_cast<int>(placement.destX), static_cast<int>(placement.destY));
    return canvas;
}

// ============================================================================
// === ONE-SHOT FILTER ===
// ============================================================================

auto RunOneShotFilter(AVFrame *in, std::string_view chain, AVPixelFormat outFmt, AVColorSpace srcColorspace,
                      AVColorRange srcColorRange) -> std::unique_ptr<AVFrame, FreeAVFrame> {
    if (!in || in->width <= 0 || in->height <= 0) [[unlikely]] {
        return nullptr;
    }

    const std::unique_ptr<AVFilterGraph, FreeAVFilterGraph> graph{avfilter_graph_alloc()};
    if (!graph) [[unlikely]] {
        return nullptr;
    }

    graph->nb_threads = IMAGE_FILTER_THREAD_LIMIT;
    // Numeric pix_fmt / colorspace / range: the names differ across FFmpeg versions, the values do not.
    std::string srcArgs =
        std::format("video_size={}x{}:pix_fmt={}:time_base=1/1:pixel_aspect=1/1", in->width, in->height, in->format);
    if (srcColorspace != AVCOL_SPC_UNSPECIFIED) {
        srcArgs += std::format(":colorspace={}", static_cast<int>(srcColorspace));
    }
    if (srcColorRange != AVCOL_RANGE_UNSPECIFIED) {
        srcArgs += std::format(":range={}", static_cast<int>(srcColorRange));
    }

    AVFilterContext *src = nullptr;
    if (const int ret = avfilter_graph_create_filter(&src, avfilter_get_by_name("buffer"), "in", srcArgs.c_str(),
                                                     nullptr, graph.get());
        ret < 0) [[unlikely]] {
        esyslog("vaapivideo/image: failed to create the filter buffer source: %s", AvErr(ret).data());
        return nullptr;
    }

    AVFilterContext *sink = nullptr;
    if (const int ret = avfilter_graph_create_filter(&sink, avfilter_get_by_name("buffersink"), "out", nullptr, nullptr,
                                                     graph.get());
        ret < 0) [[unlikely]] {
        esyslog("vaapivideo/image: failed to create the filter buffer sink: %s", AvErr(ret).data());
        return nullptr;
    }

    AVFilterInOut *outputs = avfilter_inout_alloc();
    AVFilterInOut *inputs = avfilter_inout_alloc();
    if (!outputs || !inputs) [[unlikely]] {
        avfilter_inout_free(&outputs);
        avfilter_inout_free(&inputs);
        return nullptr;
    }
    outputs->name = av_strdup("in");
    outputs->filter_ctx = src;
    inputs->name = av_strdup("out");
    inputs->filter_ctx = sink;
    if (!outputs->name || !inputs->name) [[unlikely]] {
        avfilter_inout_free(&outputs);
        avfilter_inout_free(&inputs);
        return nullptr;
    }

    // The trailing `format=` fixes the output pixfmt; the sink accepts anything.
    const std::string fullChain = chain.empty() ? std::format("format={}", av_get_pix_fmt_name(outFmt))
                                                : std::format("{},format={}", chain, av_get_pix_fmt_name(outFmt));

    const int parseRet = avfilter_graph_parse_ptr(graph.get(), fullChain.c_str(), &inputs, &outputs, nullptr);
    avfilter_inout_free(&inputs);
    avfilter_inout_free(&outputs);
    if (parseRet < 0) [[unlikely]] {
        esyslog("vaapivideo/image: failed to parse filter chain '%s': %s", fullChain.c_str(), AvErr(parseRet).data());
        return nullptr;
    }

    if (const int ret = avfilter_graph_config(graph.get(), nullptr); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/image: failed to configure filter graph '%s': %s", fullChain.c_str(), AvErr(ret).data());
        return nullptr;
    }

    if (const int ret = av_buffersrc_add_frame_flags(src, in, AV_BUFFERSRC_FLAG_KEEP_REF); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/image: av_buffersrc_add_frame_flags failed: %s", AvErr(ret).data());
        return nullptr;
    }
    // EOS makes buffersink emit the frame. Its error is not actionable (the sink may still hold a frame), but
    // FFmpeg marks the function warn-unused-result.
    [[maybe_unused]] const int eosRet = av_buffersrc_add_frame_flags(src, nullptr, 0);

    std::unique_ptr<AVFrame, FreeAVFrame> out{av_frame_alloc()};
    if (!out) [[unlikely]] {
        return nullptr;
    }
    if (const int ret = av_buffersink_get_frame(sink, out.get()); ret < 0) [[unlikely]] {
        esyslog("vaapivideo/image: av_buffersink_get_frame failed: %s", AvErr(ret).data());
        return nullptr;
    }
    return out;
}
