// SPDX-License-Identifier: MIT
#ifndef VDR_LPCM_OUTPUT_SERVICE_H
#define VDR_LPCM_OUTPUT_SERVICE_H
#include <stddef.h>

class cDevice;
#define VDR_LPCM24_SERVICE "VDR-Lpcm24-v1.0"
// Optional, read-only query on the active replay device. True accepted
// means it can decode complete stereo DVD-LPCM 24-bit sample groups and
// interleaved 16-bit tail packets in the same stream. Not a promise of
// the physical sink's precision or rate. Missing service means S16.
struct VdrLpcm24_v1_0 {
    size_t size;
    const cDevice *device;
    bool accepted;
};
#endif
