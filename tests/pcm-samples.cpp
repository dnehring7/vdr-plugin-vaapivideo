// SPDX-License-Identifier: AGPL-3.0-or-later
#include "src/pcm-samples.h"
#include <cassert>
#include <cstdio>
#include <limits>
#include <vector>

template<class T> auto Bytes(const std::vector<T> &samples) -> std::vector<uint8_t> {
    std::vector<uint8_t> bytes(samples.size() * sizeof(T));
    std::memcpy(bytes.data(), samples.data(), bytes.size());
    return bytes;
}
template<class T> auto Exercise() -> void {
    const std::vector<T> source{std::numeric_limits<T>::min(), std::numeric_limits<T>::max(), T{123}, T{-127}};
    auto bytes = Bytes(source);
    assert(vaapi_pcm::Scale(bytes, sizeof(T), 255) && bytes == Bytes(source));
    assert(vaapi_pcm::Scale(bytes, sizeof(T), 128));
    auto scaled = source;
    for (auto &s : scaled) s = static_cast<T>(static_cast<int64_t>(s) * 128 / 255);
    assert(bytes == Bytes(scaled));
    assert(vaapi_pcm::Scale(bytes, sizeof(T), 0) && bytes == Bytes(std::vector<T>(4, 0)));
    bytes = Bytes(source);
    constexpr uint64_t swap = 0x23014U; // four channels, device order 1,0,3,2
    assert(vaapi_pcm::Permute(bytes, 1, 4, sizeof(T), swap));
    assert(bytes == Bytes(std::vector<T>{source[1], source[0], source[3], source[2]}));
    assert(!vaapi_pcm::Permute(bytes, 2, 4, sizeof(T), swap));
    assert(!vaapi_pcm::Permute(bytes, 1, 4, sizeof(T), 0xF3014U));
}
auto main() -> int {
    Exercise<int16_t>();
    Exercise<int32_t>();
    assert(vaapi_pcm::MatchesGeometry(32, 4, 2, 4, 8));
    assert(!vaapi_pcm::MatchesGeometry(32, 4, 2, 4, 4));
    assert(!vaapi_pcm::MatchesGeometry(32, 8, 2, 4, 8));
    const auto narrow = Bytes(std::vector<int16_t>{-32768, 32767, -1, 0, 1});
    std::array<int32_t, 5> promoted{};
    assert(vaapi_pcm::PromoteS16(narrow, promoted));
    assert(promoted[0] == std::numeric_limits<int32_t>::min());
    assert(promoted[1] == 2147418112);
    assert(promoted[2] == -65536 && promoted[3] == 0 && promoted[4] == 65536);
    assert(!vaapi_pcm::PromoteS16(narrow, std::span<int32_t>(promoted).first(4)));
    std::puts("PCM_SAMPLE_WIDTH_VOLUME_GEOMETRY=PASS");
}
