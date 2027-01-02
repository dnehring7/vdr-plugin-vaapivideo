#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
"""Patch an EDID so that an Intel GPU sends 4K 50/60 Hz as YCbCr 4:2:0, which leaves room for 10 bits.

Who needs it: Intel GPUs from Ice Lake on, with the display on HDMI 2.0 at 4K 50/60 Hz, for HDR or 10-bit output.
The i915 driver takes 8-bit RGB wherever the display accepts it, and offers no choice. So the patch lists these modes
as "4:2:0 only". All others stay as they are, as they have room for 10-bit RGB. DisplayPort does not need it.

Usage: python3 edid420.py IN OUT

1. Save the EDID of the display (or of the AVR in between):
     cat /sys/class/drm/card1-HDMI-A-1/edid > display.bin
2. Patch it:
     python3 edid420.py display.bin display420.bin
3. As root, install it:
     install -D -m 644 display420.bin /usr/lib/firmware/edid/display420.bin
4. Add the kernel option, with the same connector:
     drm.edid_firmware=HDMI-A-1:edid/display420.bin
   If i915 loads from the initramfs, the file belongs in there too. For dracut, put this line into
   /etc/dracut.conf.d/edid.conf and run "dracut -f":
     install_items+=" /usr/lib/firmware/edid/display420.bin "
5. Reboot and set the plugin's "10-bit output" to auto: when it is off, SDR goes out in 4:2:0 with 8 bits, which is
   worse than before. As root, vaapivideo-probe shows the result as "Current link".

Good to know: 4:2:0 halves the color resolution, which only shows on colored text, on the console and the desktop too.
The kernel uses the file whatever is plugged in, so repeat the steps after a change of display or AVR. To undo it all,
remove the kernel option.
"""
import sys

UHD_VICS = (96, 97, 101, 102, 106, 107)  # the CTA-861 numbers of 4K 50/60 Hz
HDMI_OUI = b"\x03\x0C\x00"  # in block byte order, as the next one
HDMI_FORUM_OUI = b"\xD8\x5D\xC4"

# Kinds of data blocks; from 0x100 on with an extended tag
VIDEO = 2
VENDOR = 3
YUV420_ONLY = 0x10E
YUV420_MAP = 0x10F  # one bit for each video mode: 4:2:0 as well as RGB
HF_SCDB = 0x179


def kind(block: bytes) -> int:
    """The tag of a data block."""
    tag = block[0] >> 5
    return 0x100 | block[1] if tag == 7 and len(block) > 1 else tag


def has_3d(block: bytes) -> bool:
    """Whether a data block lists HDMI 3D modes, behind up to two optional pairs of latencies."""
    if kind(block) != VENDOR or block[1:4] != HDMI_OUI or len(block) < 9 or not block[8] & 0x20:
        return False
    video = 9 + 2 * (block[8] >> 7 & 1) + 2 * (block[8] >> 6 & 1)
    return len(block) > video and block[video] & 0x80 != 0


def build(tag: int, payload: bytes) -> bytes:
    """A data block, or nothing for an empty payload."""
    if not payload:
        return b""
    if tag >= 0x100:
        payload = bytes([tag & 0xFF]) + payload
        tag = 7
    return bytes([tag << 5 | len(payload)]) + payload


def split(extension: bytes) -> tuple[list[bytes], bytes]:
    """The data blocks of a CTA-861 extension, and the detailed timings behind them."""
    blocks = []
    pos, end = 4, extension[2] or 127
    while pos < end <= 127:
        size = 1 + (extension[pos] & 0x1F)
        if extension[pos] != 0:  # else padding
            blocks.append(extension[pos:pos + size])
        pos += size
    if pos != end:
        raise ValueError("the data blocks are damaged")
    used = len(extension[end:127].rstrip(b"\0"))
    return blocks, extension[end:min(end + -(-used // 18) * 18, 127)]  # a timing of 18 bytes may end in zeros


def patch(edid: bytes) -> bytes:
    """Move the 4K 50/60 Hz modes from the video modes to those in 4:2:0 only."""
    if len(edid) < 256 or len(edid) % 128 or edid[:8] != b"\0\xff\xff\xff\xff\xff\xff\0":
        raise ValueError("no EDID with an extension")
    if len(edid) < 128 * (edid[126] + 1):
        raise ValueError("the EDID is cut off")
    for base in range(0, len(edid), 128):
        if sum(edid[base:base + 128]) % 256:
            raise ValueError(f"bad checksum in block {base // 128}")
    extensions = {base: split(edid[base:base + 128]) for base in range(128, len(edid), 128) if edid[base] == 0x02}
    blocks = [block for found, _ in extensions.values() for block in found]

    modes = [vic for block in blocks if kind(block) == VIDEO for vic in block[1:]]
    both = set()
    deep = False
    for block in blocks:
        if kind(block) == YUV420_MAP:
            bits = int.from_bytes(block[2:], "little") if len(block) > 2 else -1  # without bits: all modes
            both |= {vic for index, vic in enumerate(modes) if bits >> index & 1}
        elif kind(block) == HF_SCDB or (kind(block) == VENDOR and block[1:4] == HDMI_FORUM_OUI):
            deep = deep or (len(block) > 7 and block[7] & 0x01 != 0)
    moved = [vic for vic in modes if vic in UHD_VICS and vic in both]
    if not moved:
        raise ValueError("nothing to do, the display lists no 4K 50/60 Hz in RGB and 4:2:0")
    if not deep:
        raise ValueError("the display takes no 10 bits in 4:2:0")

    # Other blocks refer to positions in the list of modes, so the last ones fill the gaps. HDMI 3D knows the first 16.
    count = len(modes) - len(moved)
    if count < 16 and any(has_3d(block) for block in blocks):
        raise ValueError("too few modes, the 3D entries would point to the wrong ones")
    spare = [vic for vic in modes[count:] if vic not in moved]
    kept = [spare.pop() if vic in moved else vic for vic in modes[:count]]
    bits = sum(1 << index for index, vic in enumerate(kept) if vic in both)
    yuv420 = build(YUV420_ONLY, bytes(moved)) + build(YUV420_MAP, bits.to_bytes((bits.bit_length() + 7) // 8, "little"))

    patched = bytearray(edid)
    for base, (found, timings) in extensions.items():
        body = b""
        for block in found:
            if kind(block) == VIDEO:
                size = len(block) - 1
                body += build(VIDEO, bytes(kept[:size]))
                kept = kept[size:]
            elif kind(block) == YUV420_MAP:
                body += yuv420
                yuv420 = b""
            else:
                body += block
        if 4 + len(body) + len(timings) > 127:
            raise ValueError("no room left in the extension")
        patched[base + 2] = 4 + len(body)
        patched[base + 4:base + 127] = (body + timings).ljust(123, b"\0")
        patched[base + 127] = -sum(patched[base:base + 127]) & 0xFF
    return bytes(patched)


def main(source: str, target: str) -> None:
    with open(source, "rb") as file:
        edid = file.read()
    try:
        patched = patch(edid)
    except ValueError as error:
        sys.exit(f"{source}: {error}")
    with open(target, "wb") as file:
        file.write(patched)
    print(f"{target}: each 4K 50/60 Hz mode that also takes 4:2:0 is now in 4:2:0 only")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
