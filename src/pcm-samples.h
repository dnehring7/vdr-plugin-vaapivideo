// SPDX-License-Identifier: AGPL-3.0-or-later
#ifndef VDR_VAAPIVIDEO_PCM_SAMPLES_H
#define VDR_VAAPIVIDEO_PCM_SAMPLES_H
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace vaapi_pcm {
// FFmpeg native-endian PCM on the existing little-endian ALSA target.
inline auto MatchesGeometry(size_t bytes, unsigned frames, unsigned channels,
                            unsigned width, size_t frameBytes) noexcept -> bool {
    return channels > 0 && channels <= 8 && (width == 2 || width == 4) &&
           frameBytes == static_cast<size_t>(channels) * width &&
           bytes % frameBytes == 0 && bytes / frameBytes == frames;
}

inline auto Permute(std::span<uint8_t> pcm, unsigned frames, unsigned channels,
                    unsigned width, uint64_t packed) noexcept -> bool {
    const size_t frameBytes = static_cast<size_t>(channels) * width;
    if (!MatchesGeometry(pcm.size(), frames, channels, width, frameBytes)) return false;
    if ((packed & 0xFU) != channels || channels <= 2) return true;
    std::array<unsigned, 8> slots{};
    for (unsigned slot = 0; slot < channels; ++slot) {
        slots.at(slot) = static_cast<unsigned>((packed >> (4U * (slot + 1U))) & 0xFU);
        if (slots.at(slot) >= channels) return false;
    }
    std::array<uint8_t, 32> frame{};
    for (size_t pos = 0; pos < pcm.size(); pos += frameBytes) {
        std::memcpy(frame.data(), pcm.data() + pos, frameBytes);
        for (unsigned slot = 0; slot < channels; ++slot)
            std::memcpy(pcm.data() + pos + slot * width, frame.data() + slots.at(slot) * width, width);
    }
    return true;
}

// Exact promotion of signed packed S16 to FFmpeg's full-scale S32.
// Keeping the swr input format constant preserves its delay line across
// 24-bit DVD LPCM groups and 16-bit remainder packets.
inline auto PromoteS16(std::span<const uint8_t> in, std::span<int32_t> out) noexcept -> bool {
    if (in.size() % sizeof(int16_t) != 0 || in.size() / sizeof(int16_t) != out.size()) return false;
    for (size_t i = 0; i < out.size(); ++i) {
        int16_t sample{};
        std::memcpy(&sample, in.data() + i * sizeof(sample), sizeof(sample));
        out[i] = static_cast<int32_t>(sample) * 65536;
    }
    return true;
}

template<class Sample>
inline auto ScaleTyped(std::span<uint8_t> pcm, int volume) noexcept -> void {
    for (size_t pos = 0; pos < pcm.size(); pos += sizeof(Sample)) {
        Sample sample{};
        std::memcpy(&sample, pcm.data() + pos, sizeof(sample));
        sample = static_cast<Sample>((static_cast<int64_t>(sample) * volume) / 255);
        std::memcpy(pcm.data() + pos, &sample, sizeof(sample));
    }
}
inline auto Scale(std::span<uint8_t> pcm, unsigned width, int volume) noexcept -> bool {
    if ((width != 2 && width != 4) || volume < 0 || volume > 255 || pcm.size() % width != 0) return false;
    if (width == 4) ScaleTyped<int32_t>(pcm, volume);
    else ScaleTyped<int16_t>(pcm, volume);
    return true;
}
}
#endif
