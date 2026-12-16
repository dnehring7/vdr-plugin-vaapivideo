// SPDX-License-Identifier: AGPL-3.0-or-later
// Offline test of the actual ELD parser. No ALSA device needed.
#include "src/caps.h"
#include <cassert>
#include <cstdio>
#include <vector>

auto main() -> int {
    const AudioSinkCaps empty{};
    assert(!empty.SupportsPcm24(2, 48000));
    std::vector<uint8_t> eld(20, 0);
    eld[0] = 0x10;
    const auto baseline = ParseEldSinkCaps(eld);
    assert(baseline && baseline->hasEld && !baseline->SupportsPcm24(2, 48000));

    eld[5] = 0x30;
    eld.insert(eld.end(), {
        0x09, 0x14, 0x05, // 2ch LPCM, 48/96 kHz, 16/24-bit
        0x0F, 0x04, 0x01, // 8ch LPCM, 48 kHz, 16-bit only
        0x15, 0x04, 0xFF  // AC3; byte 2 is not a PCM depth mask
    });
    const auto parsed = ParseEldSinkCaps(eld);
    assert(parsed && parsed->ac3 && parsed->pcmMaxChannels == 8);
    assert(parsed->pcmProfiles.size() == 2);
    assert(parsed->SupportsPcm24(2, 48000));
    assert(parsed->SupportsPcm24(2, 96000));
    assert(!parsed->SupportsPcm24(6, 48000));
    assert(!parsed->SupportsPcm24(8, 96000));
    assert(!parsed->SupportsPcm24(2, 44100));
    assert(!parsed->SupportsPcm24(0, 48000));
    assert(!parsed->SupportsPcm24(9, 48000));
    eld.pop_back();
    assert(!ParseEldSinkCaps(eld));
    eld = std::vector<uint8_t>(20, 0);
    eld[0] = 0x10;
    eld[5] = 0x10;
    eld.insert(eld.end(), {0x09, 0x04, 0x03});
    const auto twenty = ParseEldSinkCaps(eld);
    assert(twenty && !twenty->SupportsPcm24(2, 48000));
    std::puts("PCM_PRECISION_ELD_CAPS=PASS");
}
