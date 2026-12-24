# VDR VAAPI Video Plugin

Hardware-accelerated video output for [VDR](https://www.tvdr.de/) using VAAPI
decode, DRM atomic mode-setting, and ALSA audio. No X11, Wayland, or OpenGL is
required — the plugin runs on the bare console, in a systemd service, or fully
headless.

The video path is zero-copy: VAAPI surfaces are exported as DRM PRIME buffers
and scanned out without ever touching system memory. Audio passthrough formats
are detected automatically from the HDMI sink's EDID. Codecs that lack hardware
decode support on the host GPU fall back to FFmpeg software decoding
transparently. The VAAPI Video Processing Pipeline (VPP) **must** be available —
the plugin refuses to start without it.


## Features

| Component   | Capabilities                                                                                       |
|-------------|----------------------------------------------------------------------------------------------------|
| Decode      | MPEG-2, H.264 (incl. High 10), HEVC (incl. Main 10), AV1 Main / Main 10, VP9 (incl. Profile 2), VVC — hardware (VAAPI) with per-profile software fallback (MPEG-2 4:2:2, as in XDCAM HD422, always decodes in software) |
| Filters     | Deinterlace and DAR-preserving scale — hardware (VAAPI VPP) or software (bwdif, swscale); opt-in denoise and sharpen, hardware or software (hqdn3d, unsharp) |
| Audio       | PCM decode/downmix with sink-driven multichannel output; IEC61937 passthrough (AC-3, E-AC-3, DTS, DTS-HD, TrueHD) |
| Display     | DRM atomic mode-setting, double-buffered page-flip, BT.709 SDR + BT.2020 HDR10/HLG passthrough, optional runtime resolution / refresh-rate matching |
| OSD         | True-color hardware overlay on a dedicated DRM plane, alpha-blended over the video plane           |
| Mediaplayer | Local files (MP4, MKV, TS, MPG, MXF, WebM, raw H.265, …), music with cover art, pictures and slideshows (incl. HEIC/HEIF and HDR AVIF/JXL/PNG), http(s)/ftp URLs, m3u/m3u8 playlists, trick play (fast/slow, forward/backward), audio-track switching, text and bitmap (DVB, PGS, VobSub) subtitles, resume bookmarks — see [Mediaplayer](#mediaplayer) |
| DVD         | Output for the dvd plugin: menus, still frames, DVD subtitles, AC-3/DTS/LPCM/MPEG audio — see [DVD plugin](#dvd-plugin) |
| Ambient light | The video on screen, scaled down on the GPU, sent to a Hyperion.ng server, or one of Hyperion's effects picked by remote — see [Ambient light](#ambient-light) |
| A/V sync    | Audio-mastered, EMA-smoothed, proportional with hard-transient bypass — see [AVSYNC.md](AVSYNC.md) |


## Requirements

| Dependency   | Minimum | Notes                                                                                   |
|--------------|---------|-----------------------------------------------------------------------------------------|
| Linux kernel | 5.15+   | DRM atomic modeset, universal planes, COLOR_ENCODING / COLOR_RANGE, HDR_OUTPUT_METADATA |
| VDR          | 2.6.6+  | `APIVERSNUM >= 20606`                                                                   |
| FFmpeg       | 7.0+    | `libavcodec >= 61.3.100`, built with `--enable-vaapi`                                   |
| libva        | 2.22+   | VA-API 1.22 (`pkg-config` version) for `VAProfileVVCMain10`; VVC hardware is optional   |
| C++ compiler | C++20   | GCC 13+ or Clang 16+ (`std::format`)                                                    |

### Supported VAAPI drivers

| GPU     | Driver package                | Hardware                       |
|---------|-------------------------------|--------------------------------|
| Intel   | `intel-media-driver` (iHD)    | Broadwell and later            |
| AMD     | `mesa-va-drivers` (radeonsi)  | GCN 3 and later                |

NVIDIA GPUs are **not supported**: the third-party `nvidia-vaapi-driver` does
not implement the Video Processing Pipeline (VPP) that this plugin requires.


## Installation

### Pre-built packages

Signed Fedora 45, Debian 13, and Ubuntu 26.04 LTS package repositories are
published on every
[GitHub release](https://github.com/dnehring7/vdr-plugin-vaapivideo/releases)
and served via GitHub Pages. They are signed with the key at
<https://github.com/dnehring7.gpg>, which the Fedora `.repo` file fetches and
the Debian/Ubuntu `.sources` files carry inline.

<details>
<summary>Fedora 45 (x86_64)</summary>

```sh
sudo dnf config-manager addrepo \
  --from-repofile=https://dnehring7.github.io/vdr-plugin-vaapivideo/fedora/45/vdr-vaapivideo.repo
sudo dnf install vdr-vaapivideo
```

</details>

<details>
<summary>Debian 13 / Trixie (amd64)</summary>

```sh
sudo curl -fsSL https://dnehring7.github.io/vdr-plugin-vaapivideo/debian/vdr-vaapivideo.sources \
  -o /etc/apt/sources.list.d/vdr-vaapivideo.sources
sudo apt update
sudo apt install vdr-plugin-vaapivideo
```

</details>

<details>
<summary>Ubuntu 26.04 LTS / Resolute Raccoon (amd64)</summary>

```sh
sudo curl -fsSL https://dnehring7.github.io/vdr-plugin-vaapivideo/ubuntu/vdr-vaapivideo.sources \
  -o /etc/apt/sources.list.d/vdr-vaapivideo.sources
sudo apt update
sudo apt install vdr-plugin-vaapivideo
```

The Ubuntu build links against FFmpeg 8, the Debian Trixie build against
FFmpeg 7.1, so the two packages are not interchangeable — use the repository of
your distribution.

</details>

After installing a package, continue with [Permissions](#3-permissions) and
[Install the VAAPI driver](#4-install-the-vaapi-driver).

### 1. Install build dependencies

<details>
<summary>Fedora / RHEL / openSUSE</summary>

    dnf install gcc-c++ make git pkgconf gettext \
        vdr-devel \
        libdrm-devel \
        alsa-lib-devel \
        ffmpeg-devel \
        libva-devel

</details>

<details>
<summary>Debian / Ubuntu</summary>

    apt install g++ make git pkgconf gettext \
        vdr-dev \
        libdrm-dev \
        libasound2-dev \
        libavcodec-dev \
        libavformat-dev \
        libavfilter-dev \
        libavutil-dev \
        libswresample-dev \
        libva-dev

</details>

<details>
<summary>Gentoo</summary>

    echo "media-fonts/corefonts MSttfEULA" >> /etc/portage/package.license
    emerge -av \
        sys-devel/gcc \
        dev-build/make \
        dev-vcs/git \
        dev-util/pkgconf \
        sys-devel/gettext \
        media-video/vdr \
        x11-libs/libdrm \
        media-libs/alsa-lib \
        media-video/ffmpeg \
        media-libs/libva

</details>

### 2. Build and install

    git clone https://github.com/dnehring7/vdr-plugin-vaapivideo.git
    cd vdr-plugin-vaapivideo
    make
    sudo make install

An RPM spec file (`vdr-vaapivideo.spec`) is included for Fedora/RHEL/openSUSE
packaging: `rpmbuild -ta vdr-vaapivideo-*.tar.gz`

### 3. Permissions

The VDR user needs access to DRM render, video, and ALSA devices:

    sudo usermod -aG video,render,audio vdr

A logout or service restart is required for group changes to take effect.

### 4. Install the VAAPI driver

The plugin requires a VAAPI driver with **Video Processing Pipeline (VPP)**
support — the source of all hardware deinterlacing, scaling, and colorspace
conversion.

<details>
<summary>Fedora / RHEL / openSUSE</summary>

    dnf install intel-media-driver          # Intel (Broadwell+)
    dnf install mesa-va-drivers-freeworld   # AMD (radeonsi)

</details>

<details>
<summary>Debian / Ubuntu</summary>

    apt install intel-media-va-driver                   # Intel (Broadwell+)
    apt install mesa-va-drivers firmware-amd-graphics   # AMD (radeonsi)

</details>

<details>
<summary>Gentoo</summary>

    emerge -av media-libs/intel-media-driver                        # Intel (Broadwell+)
    USE="vaapi" VIDEO_CARDS="radeonsi" emerge -av media-libs/mesa   # AMD (radeonsi)

</details>

### 5. Verify VAAPI

Run `vainfo` as the VDR user, whose permissions the plugin gets; a failed start
logs the render node it uses:

    sudo -u vdr vainfo --display drm --device /dev/dri/renderD128

Look for the VPP entry point in the output:

    VAProfileNone                   : VAEntrypointVideoProc

If `vainfo` fails or this line is missing, the plugin will not start — verify
the driver (step 4) and the render-node permissions (step 3).

For deeper diagnostics, a standalone probe tool reports decode profiles (with
the driver's maximum picture size), VPP filters, surface formats, real 64×64
conversions between P010 and NV12 in both directions (allocating both surfaces
does not prove the 10-bit → 8-bit or the 8-bit → 10-bit path), HDR tone mapping
(including the HLG → HDR10 H2H path), variable refresh rate support (kernel
`vrr_capable` / `VRR_ENABLED` plus the sink's advertised VRR ranges: HDMI 2.1
game-VRR, AMD FreeSync, and VESA range limits), the sink's EDID HDR
capabilities, and per DRM plane its video/OSD formats and the CRTCs it can scan
out on.
For the link, it shows the sink's pixel formats, deep color depths, and maximum
bandwidth, the pixel formats the driver can be asked for, and, for an HDMI sink,
which modes get 10 bpc in RGB or YCbCr 4:2:0 once HDR or 10-bit output asks for
it. It also lists color tables that another program left on the output. Run as
root, it adds the lanes and rate of a DisplayPort link and the depth the link
runs at now, read from the kernel's debugfs (which Secure Boot blocks on AMD).
It is built on demand:

    make probe
    ./vaapivideo-probe                       # the card the plugin picks without -d
    ./vaapivideo-probe -c HDMI-A-1           # one output, on whichever GPU it is
    ./vaapivideo-probe /dev/dri/card1        # a specific GPU
    ./vaapivideo-probe /dev/dri/renderD128   # VAAPI only

Any line showing **no** indicates a missing driver or sink capability; compare
against the plugin log (`vdr -l 3`). A redirected report is plain text, as is
one with `NO_COLOR` set.

### 6. Configure the ALSA audio device

Prefer a device bound **directly to the HDMI/DisplayPort output** — either
`hw:CARD,DEV` (bit-exact) or `plughw:CARD,DEV` (same device plus rate/format
conversion). Both expose the real sink and its channel map, so IEC61937
passthrough and native multichannel PCM both work. Avoid the bare `default`:
it routes through dmix/PulseAudio, downmixes multichannel to stereo, and
blocks the channel-map query used to put surround channels on the right
speakers. TrueHD and DTS-HD Master Audio depend on this choice most: their
8-channel 192 kHz carrier needs the data unconverted and the output's own
non-audio bit set, which neither `default` nor the `hdmi:` alias (it rewrites
the bit) provides. There TrueHD is decoded to PCM and DTS-HD sends its core.
Find the device with:

    aplay -l | grep -E "HDMI|DisplayPort"
    vdr -P 'vaapivideo -a plughw:0,3'


## Configuration

### Command-line options

    vdr -P 'vaapivideo [-a DEV] [-c NAME] [-D] [-d DEV] [-m DIR] [-r WxH@R] [-t]'

| Option                           | Default         | Description                                           |
|----------------------------------|-----------------|-------------------------------------------------------|
| `-a DEV`, `--audio=DEV`          | `default`       | ALSA audio device — prefer `hw:`/`plughw:CARD,DEV`    |
| `-c NAME`, `--connector=NAME`    | first connected | DRM connector name (e.g. `HDMI-A-1`, `DP-2`)          |
| `-D`, `--detached`               | off             | Start without opening the DRM/VAAPI/ALSA hardware     |
| `-d DEV`, `--drm=DEV`            | auto-detect     | DRM device path (`/dev/dri/cardN`)                    |
| `-m DIR`, `--media-dir=DIR`      | `/`             | Mediaplayer file-browser start folder; deletes stay inside it |
| `-r WxH@R`, `--resolution=WxH@R` | `1920x1080@50`  | Default output resolution and refresh rate (whole Hz, 23–120; max 3840×2160) |
| `-t`, `--trace`                  | off             | Emit the A/V-sync and stream-start diagnostics (needs `vdr -l 3`) |

Use `-d` explicitly when multiple GPUs are present, and `-c` to select a
specific output when multiple displays are connected (names as under
`/sys/class/drm/`).

`--resolution` names the **default** mode: it is programmed at startup, is the
fallback for [display mode switching](#display-mode-switching), and is restored
when playback ends. Its rate is whole Hz: where a panel offers both 59.94 and
60.000, `@60` takes 60.000 and falls back to 59.94 only when 60.000 is absent.
A size the connector does not offer falls back to the display's preferred mode.

`--detached` brings VDR up without grabbing the GPU, DRM master, or ALSA
device. Hardware initialization runs on the first primary-device switch after
startup or on SVDRP `PLUG vaapivideo ATTA` — useful for hosts that yield the display to
another application at boot.

### Setup menu

    Setup → Plugins → vaapivideo

Defaults are in **bold**.

| Setting                          | Range            | Description                                                                                          |
|----------------------------------|------------------|------------------------------------------------------------------------------------------------------|
| **Audio** | | |
| `Audio passthrough`              | **auto** / on / off | IEC61937 passthrough policy (see [Audio settings](#audio-settings))                               |
| `PCM channels`                   | **auto** / stereo / multichannel | Decoded-PCM channel layout (see [Audio settings](#audio-settings))                    |
| `PCM audio latency (ms)`         | −200 … 200 (**0**) | A/V offset applied when audio is decoded to PCM                                                    |
| `Passthrough audio latency (ms)` | −200 … 200 (**0**) | A/V offset applied when audio is forwarded as IEC61937                                             |
| **Video** | | |
| `Deinterlacing`                  | **auto** / hardware: motion adaptive / weave / bob / software: bwdif / w3fdif | Deinterlacer policy (see [Post-processing](#post-processing)) |
| `Denoising`                      | **auto** / off / software: light / medium / hardware | Denoise policy                                                                   |
| `Denoising strength`             | 1 … 64 (**4**)   | Strength of `hardware` denoising; listed only while it is selected                                   |
| `Debanding`                      | **off** / on     | Dither away the steps of 8-bit gradients (see [Post-processing](#post-processing))                   |
| `Scaling`                        | **auto (hardware, HQ)** / hardware: fast / software: lanczos (HQ) / bilinear (fast) | Scaler selection                                  |
| `Sharpening`                     | **auto** / off / software: light / medium / hardware | Sharpen policy                                                                   |
| `Sharpening strength`            | 1 … 64 (**20**)  | Strength of `hardware` sharpening; listed only while it is selected                                  |
| `HDR passthrough`                | **auto** / on / off | HDR10 / HLG output policy (see [HDR](#hdr))                                                       |
| `10-bit output`                  | **off** / auto   | 10-bit SDR output where the display carries it (see [Post-processing](#post-processing))             |
| **Display mode** | | |
| `Match refresh rate`             | **off** / on     | Track the source frame rate with the display refresh rate                                            |
| `Match resolution`               | **off** / on     | Track the source coded size with the display resolution                                              |
| `Minimum resolution`             | 576p / **720p** / 1080p / 2160p | Floor for the resolution search; set to the panel's native height to pin the resolution |
| `Maximum refresh rate`           | 50 / **60** / 100 / 120 Hz / unlimited | Ceiling for the refresh-multiple search                                         |
| `Switch for live TV`             | **off** / on     | Allow mode switching while watching live TV                                                          |
| `Switch for recordings`          | **off** / on     | Allow mode switching while replaying recordings                                                      |
| `Switch for mediaplayer`         | **off** / on     | Allow mode switching in the integrated mediaplayer                                                   |
| **Zoom** | | |
| `Zoom level N`                   | 0 … 499 (**344 / 125 / 0 / 0 / 0**) | Zoom-in factor of level N (1–5) in tenths-of-% (`344` = +34.4%); 0 disables the level |
| **Ambient light** | | |
| `Hyperion`                       | **off** / on     | Send the video on screen to a Hyperion.ng server (see [Ambient light](#ambient-light))               |
| `Hyperion server`                | `host[:port]` (**localhost:19400**) | Hyperion's FlatBuffers server, IPv6 in brackets; listed only while `Hyperion` is on |
| **General** | | |
| `Clear display on channel switch`| **off** / on     | Paint a black frame on channel switch instead of keeping the previous channel's last frame           |
| `Quick action`                   | **off** / zoom / mediaplayer / audio passthrough / ambient light | Hide the main-menu entry and let `@vaapivideo` run this one action directly (see [Manual zoom](#manual-zoom)) |

### Audio settings

**`Audio passthrough`** — `auto` (default) reads the HDMI sink's ELD at startup
and forwards a compressed codec as IEC61937 only when the sink advertises
support for it; everything else is decoded to PCM. If the ELD is unreadable at
that point (AVR asleep, TV off), the probe repeats on the next codec change, so
passthrough and multichannel light up as soon as the sink answers — no VDR
restart needed. `on` forces passthrough for every codec FFmpeg's `spdif` muxer
frames (AC-3, E-AC-3, TrueHD, DTS; AC-4 and MPEG-H 3D once it does) and ignores
the ELD — for topologies where the probed capabilities are wrong, typically an
AVR behind a TV whose EDID masks the AVR's real decoders. Make sure the
downstream device really decodes the codec: ALSA cannot detect a silent decode
failure at the sink, you will simply hear nothing. `off` always decodes to PCM,
so VDR's volume control applies (a bitstream bypasses it). A change applies to
what is playing at once, with a short audio gap while the output reopens.

The third line of the plugin menu toggles passthrough without the setup page:
`off` ⇄ the mode it was switched off from (`auto` if VDR started with `off`),
bindable to one key (see [Manual zoom](#manual-zoom)). The toggle is not saved:
VDR restarts with the setup value, unless the setup page is confirmed while
toggled. Typical use: `off` for TV on the TV speakers, one key press for
bitstream when the AVR is switched on.

Passthrough also flips the IEC 60958-3 "non-audio" bit (AES0 bit 1) that tells
the sink a bitstream, not PCM, is coming, and clears it again on every close
(HDMI codecs keep the bit across `snd_pcm_close()`). The control is resolved per
output at startup — HDA cards expose one `IEC958 Playback Default` per digital
converter on `iface=MIXER`, indexed in PCM-device order, so `hw:0,3` (the first
HDMI pin) uses index 0. The log names the element it picked:
`found the IEC958 control on 'hw:0' -- iface=MIXER device=0 index=0`, and every
*change* as
`switched the IEC958 status of 'hw:0' to non-audio -- aes0=0x06 previous=0x04`.
The bit is re-asserted on every device open (the kernel's cached value can drift
from the link across an AVR power-cycle or a hotplug); only a write that changes
it is logged. If the log instead reports `no IEC958 control for …`, the card
exposes no such control (an ALSA `default`/dmix device does not) and the bit is
left alone — passthrough still works on sinks that key off the IEC61937 preamble
alone. TrueHD and DTS-HD Master Audio are the exception: the kernel enables
their 8-channel high-bitrate carrier (192 kHz, 176.4 kHz for the 44.1 kHz
family) only for a non-audio stream, else it plays as full-scale noise. Without
a control resolved for this very output, on a device that rewrites the bit (the
`hdmi:` alias does) or on one that cannot take the carrier unconverted, TrueHD
is decoded to PCM and DTS-HD sends its core.

DTS-HD from a media file goes out whole only to a sink whose ELD lists
DTS-HD, in `on` mode too: Master Audio on the same 8-channel carrier as
TrueHD, High Resolution on a stereo 192 kHz one. Every other sink, a live
DTS stream (it carries no profile) and an HD carrier the device refuses get
the DTS core, which every DTS decoder plays. DTS Express and other streams
without a core are decoded to PCM.

**`PCM channels`** — applies whenever audio is decoded to PCM (no passthrough,
or a codec without IEC61937 framing such as AAC or MP2):

- **auto** (default): native multichannel up to the sink's advertised PCM
  channel count; falls back to stereo when no ELD is readable.
- **stereo**: always downmix to 2.0.
- **multichannel**: force native multichannel even without a readable ELD —
  for sinks whose capabilities are masked but known to handle multichannel PCM.

The output layout follows the decoded stream (a 5.1 broadcast plays as 5.1,
stereo stays stereo — surround is never fabricated) and adapts mid-stream when
a broadcast switches layouts. Correct surround channel ordering requires a
direct `hw:`/`plughw:` device (see
[step 6](#6-configure-the-alsa-audio-device)).

Decoded PCM goes out as 32-bit samples when the sink takes more than 16 bits:
its ELD lists 20- or 24-bit LPCM for the output channel count, or a device
without ELD (analog, USB) accepts 32-bit samples unconverted. 24-bit FLAC and
WAV then reach the sink unrounded, and float decoders (AAC, AC-3) and the
volume control keep their precision. Other sinks get 16-bit, as does an HDMI
sink until its ELD is readable; an ELD read later applies at the next stream
change. Passthrough is unaffected. The log names the format:
`opened 'hw:0,3' -- PCM 44100Hz 2ch S32_LE`.

**Latency** — the two knobs are split because a receiver doing its own
bitstream decode adds a different delay than the PCM path. Adjust them only if
a residual offset remains after the sync controller has settled. See
[AVSYNC.md](AVSYNC.md#steady-state-offset) for the sign convention.

### Post-processing

Deinterlace, denoise, debanding, scaling, and sharpen are independent
policies. By default the GPU deinterlaces and scales on the zero-copy VAAPI VPP
path, with no denoise, no debanding, and no sharpening. Each option's label says where it
runs: `auto`, `off`, and `hardware` choices stay on the GPU; a `software:`
choice moves the frame to system memory once, runs the software filters there,
and uploads the result for the GPU to finish. Because there is only that one
round trip, pipeline order decides what moves along: on interlaced input the
deinterlacer runs in software too (`bwdif` unless `w3fdif` is picked), and
software sharpening takes the scaler with it. Decoding is never affected, and
the software block is bypassed for HDR, UHD, trick play, and still pictures.
Slow motion keeps the chain it starts from: it continues the paused stream, and
a rebuild would lose the pictures the deinterlacer still holds.

- **Deinterlacing** — `auto` picks the best mode the driver advertises
  (motion-compensated when present). `hardware:` requests a specific VAAPI
  mode, clamped to what the driver offers. `software: bwdif` is the quality
  choice for interlaced broadcast on GPUs with a weak hardware deinterlacer
  (notably AMD/Mesa, which leaves visible combing); `software: w3fdif` is a
  lighter alternative for slower CPUs.
- **Denoising** — `auto` and `off` leave the picture alone: a denoiser
  removes the fine grain that hides the steps of 8-bit gradients, and dark
  scenes then band, SD and HD alike. For sources noisy enough to be worth that,
  `hardware` runs the GPU denoiser at `Denoising strength`, and
  `software: light / medium` are `hqdn3d` presets.
- **Debanding** — broadcast encoders leave visible steps in smooth 8-bit
  gradients (skies, sunsets, dark fades); the steps are in the stream, not in
  the GPU's processing. `on` smooths and dithers them with `gradfun` in
  software, before the scaler, so the scaler interpolates the dither instead
  of enlarging the steps. It helps on an 8-bit display too. It is a software
  filter like the `software:` choices, with the same round trip; it runs on
  8-bit SD and HD sources (an HD source upscaled to 4K included), not on UHD
  sources, deeper sources, HDR, trick play, or stills.
- **10-bit output** — `auto` makes the GPU output 10 bits (P010) for SDR and
  allows the link 10 bpc where the video plane, the connector, and the sink
  EDID support it in the current mode. It keeps the in-between levels that
  scaling and debanding produce, which 8-bit output would round back onto the
  source's steps; on its own it cannot remove the steps a source already has.
  SDR stream changes keep the link depth. RGB is used wherever it fits. HDMI
  2.0 has no room for it at 4K 50/60 Hz, so there the plugin sends 10 bits as
  YCbCr 4:2:0, which halves the color resolution (visible only on colored
  menu text). That needs a sink that takes it and a driver with the
  `color format` property (AMD, kernel 7.3+); without them, 4K 50/60 Hz stays
  at 8 bits. YCbCr 4:2:2 is no way out: `i915` does not offer it, and
  `amdgpu` refuses it or, budgeting it like RGB, falls back to 8 bits. HDMI 2.1
  FRL is not taken into account, as no driver tells whether the link runs it.
  AMD GPUs dither down to an 8-bit link, so there 10-bit output pays off on
  any display. Intel GPUs do not, so there SDR output stays at 8 bits on such
  a link, and HDR can show steps in smooth gradients. HDR passthrough picks
  its link the same way, independent of this setting. For each display mode,
  the log says whether 10 bits are possible or what prevents them, and how many
  bits SDR asks for (`10-bit link at …`); `vaapivideo-probe` run as root shows
  the depth the link really runs at.
- **Sharpening** — `auto` and `off` leave the picture alone: a sharpener puts
  dark rims around text and edges and lifts compression noise, and at native
  resolution it only loses detail. For those who prefer a crisper look,
  `hardware` runs the GPU sharpener at `Sharpening strength`, and
  `software: light / medium` are `unsharp` presets.
- **Scaling** — `auto (hardware, HQ)` is high-quality GPU scaling and the right
  choice almost always; the alternatives are niche fallbacks for GPUs whose
  scaler is suspect. A 4K source always gets the fast GPU scaler: 4K decoding
  already loads the GPU.

The `hardware` denoiser and sharpener need a driver that offers them (the
startup log line `VPP -- denoise=… sharpen=…` says so) and leave UHD alone,
where 4K decoding and scaling already load the GPU. Hardware denoising also
pauses while scaling runs in software: it belongs in front of the scaler, and
that slot is then inside the software block.

The software block runs at field rate (1080i25 becomes 50 fps through every
software filter), so a low-power CPU can saturate and drop frames. If playback
can't keep up: use `w3fdif`, drop software denoising and sharpening, or return
to the hardware path.

Changes apply to live playback immediately on leaving the setup menu — the
filter graph is rebuilt in place, no channel switch needed.

### Display mode switching

By default the plugin programs the `--resolution` mode once at startup and
never changes it. **All five switches in this group are off by default**: two
policies decide *what* is tracked, three source switches decide *when* a change
is allowed, and nothing happens until at least one of each is enabled (except
the HDMI 3D variant for a declared-3D file; see [3D](#3d)).

- **Match refresh rate** — picks the highest exact integer multiple of the
  source frame rate at or below `Maximum refresh rate` (default 60 Hz; the
  source's own rate is always allowed): 25p → 50 Hz, 24p → 24
  or 48 Hz, 29.97p → 59.94 Hz. Exact rates are recomputed from the mode
  timings, so 59.94 and 60.000 are distinguished; when no exact multiple
  exists, a 0.5% tolerance retry lets 59.94 content settle on a 60 Hz-only
  panel. Interlaced sources match on their field rate (1080i25 lands on
  50 Hz). Landing on the right rate removes frame-rate resampling entirely —
  the judder of 24p on a 50 Hz mode disappears.
- **Match resolution** — picks the smallest mode that still covers the
  stream's coded size, never below `Minimum resolution` (default 720p).
  Mapping 1:1 lets the TV do the upscale (usually better) and cuts memory
  bandwidth on UHD panels. Setting `Minimum resolution` to the panel's native
  height pins the resolution while leaving refresh matching free. Interlaced
  and off-aspect modes and CEA pixel-repetition rasters (1440×576, 2880×576)
  are filtered out. Anamorphic SD modes (720×576 flagged 16:9) are fully
  compensated: the picture is fitted for the non-square pixels, the OSD stays
  aligned, and `GRAB` screenshots are widened back to square pixels. The mode
  inventory tags such modes `(anamorphic 64:45)`.

Switches happen **proactively** when the mediaplayer opens a file (music and
pictures go back to the default mode), and
**reactively** for live TV and recordings once the stream's timing is stable
(1.5 s stability, at most one switch per 3 s — rapid zapping produces at most
one switch, on the channel you stayed on). Trick play never triggers a switch.
The default mode is restored whenever mode switching is no longer in charge of
what is playing, and 5 s after playback ends in something that shows no video
(radio, a scrambled channel).

A mode change re-trains the HDMI link, so the panel goes black for half a
second to a second — the same blank a source switch on the TV produces. HDMI
audio pauses with it, and the audio output is not reconfigured until the link
is back: on Intel graphics, a TrueHD or DTS-HD Master Audio stream set up in
that pause leaves HDMI audio silent until the sound driver re-initializes. The
OSD re-lays itself out within about a second.

Intel HDMI audio can also get stuck after a TrueHD or DTS-HD stop in a way no
setting reads back: the receiver then gets every bitstream as silent PCM, while
plain PCM still plays. Only powering the sound card down clears it, and with the
display on it never powers down. So the plugin switches the display off before
it opens the audio output, and waits until the card is idle, about a second.
This happens at VDR start and on `ATTA`, so a VDR restart, or `DETA` then
`ATTA`, recovers.

> **Caution:** a **resolution** change resizes the OSD mid-session, a path some
> skins have never had to handle. Enabling only `Match refresh rate` avoids the
> OSD resize entirely. Also note that an AVR locked onto an IEC61937 bitstream may
> briefly drop out of passthrough when the link re-trains.

Use `svdrpsend PLUG vaapivideo MODE` to see the connector's usable modes with
their exact rates, the active and default mode, and the matcher's decision for
the stream currently playing.

### Manual zoom

Five zoom levels magnify the picture to fill the screen — useful for cropping
away black bars baked into the broadcast (2.39:1 scope, 2.00:1, and similar).
Each level is a zoom-in factor in tenths-of-a-percent; aspect is preserved and
the overflow is cropped equally off all sides. Out of the box, level 1 is
+34.4% (fills 2.39:1 on a 16:9 screen) and level 2 is +12.5% (fills 2.00:1);
levels 3–5 are off. The maximum is +49.9%.

Cycling steps Off → 1 → 2 → 3 → 4 → 5 → Off, skipping levels set to 0. The
active stop is transient: it resets to Off on every content change and is
never written to `setup.conf` — only the five level definitions persist.

- **Mediaplayer replay** — the **Blue** key cycles zoom.
- **Live TV** — VDR routes no live-TV keypresses to output plugins, so the
  plugin's main-menu hook (`@vaapivideo`) opens a short menu (**Zoom** /
  **Mediaplayer** / **Audio passthrough**, and **Ambient light** while
  `Hyperion` is on). Bind it in `keymacros.conf`; VDR can append follow-up
  keypresses for one-key actions:

      Blue      @vaapivideo Ok                  # cycle zoom, menu closes itself
      Yellow    @vaapivideo Down Ok             # open the mediaplayer browser
      User3     @vaapivideo Down Down Ok        # toggle audio passthrough
      User4     @vaapivideo Down Down Down Ok   # pick the ambient light

  To keep the main menu free of the entry, set **Quick action** in the setup
  to one of these actions. The entry disappears and `@vaapivideo` runs that
  action straight away, without menu or follow-up keys (`Blue @vaapivideo`).
  VDR gives a plugin only one hook, so the other actions lose their key macro
  (zoom stays on SVDRP `ZOOM` and `Blue` in the mediaplayer, the ambient light
  on SVDRP `AMBI`).

- **Scripting** — `svdrpsend PLUG vaapivideo ZOOM [next|0-5]`.


## Mediaplayer

An integrated player for local files, http(s)/ftp URLs, and m3u/m3u8
playlists: video, music and pictures. Demuxing is done by libavformat; the
demuxed packets feed the same decoder, filter, and display pipeline as live
TV, so HDR passthrough, deinterlacing, and IEC61937 audio passthrough work
identically.

### Starting playback

- **Main menu → VAAPI Video → Mediaplayer** — file browser that starts in
  `--media-dir` (default `/`); `..` and `Back` climb above it, `Stop` leaves
  the browser. Directories enter on `OK`; m3u files launch as playlists;
  media files play directly. `Yellow` deletes the file, playlist or folder
  under the cursor after a confirmation; a folder goes with everything in it,
  hidden files included, in the background. Nothing outside `--media-dir` is
  deleted, and folders only when it is not `/`, which would put the whole
  system in reach. Symlinks are removed, never followed, and a delete stops at
  a mount point. The browser lists video (`.mp4 .mkv .avi .mov .ts .m4v
  .webm .mpg .mpeg .mxf .h265`), music (`.mp3 .flac .ogg .oga .opus .m4a
  .m4b .aac .ac3 .eac3 .dts .wav .aif .aiff .wma .mka .ape .wv .mpc`),
  pictures (`.jpg .jpeg .jfif .png .webp .bmp .gif .tif .tiff .heic .heif`,
  plus `.avif` and `.jxl` when FFmpeg has a software decoder for them) and
  `.m3u/.m3u8`, but no hidden (dot) entries. The extension only decides the
  listing: FFmpeg recognizes the content, so a webcam's `.h265` that holds
  H.264 or MPEG-TS plays too. A raw stream has no timestamps; its frames are
  timed by the frame rate its headers declare, else 25 fps.
  `OK` on a song or a picture plays the folder's files of that kind, starting
  at the one under the cursor. `Blue` lists the resume bookmarks (position,
  file, folder relative to `--media-dir`). For a file the browser lists,
  `OK` there opens its folder with the cursor on the file; a second `OK`
  resumes it.
- **SVDRP** — `PLUG vaapivideo PLAY <uri>` accepts any URI libavformat can
  open: video, music or a picture.
- **Other plugins** — a media browser or remote frontend starts and steers it
  through `MediaPlayer-Control-v1.0` (see
  [Mediaplayer remote control](#mediaplayer-remote-control)).
- **Remote key** — bind `@vaapivideo Down Ok` to a key in `keymacros.conf`,
  or just `@vaapivideo` with **Quick action** set to `mediaplayer`, which
  also hides the main-menu entry (see [Manual zoom](#manual-zoom)).

### Replay controls

| Key                        | Action                                             |
|----------------------------|----------------------------------------------------|
| `OK`                       | Toggle replay-bar OSD                              |
| `Play` / `Up`              | Resume normal playback (from pause or trick play)  |
| `Pause` / `Down`           | Toggle pause; exits trick play into pause          |
| `PlayPause`                | Toggle pause; exits fast trick play into play, slow motion into pause |
| `FastFwd` / `FastRew`      | Trick play (see below)                             |
| `Left` / `Right`           | Seek −/+ 10 s (exits trick play first)             |
| `Green` / `Yellow`         | Seek −/+ 60 s (exits trick play first)             |
| `Blue`                     | Cycle manual zoom                                  |
| `Audio`                    | Audio-track menu                                   |
| `Subtitles`                | Subtitle-track menu                                |
| `Prev` / `Next`            | Jump to start / end; `Prev` in an entry's first 3 s goes to the previous entry, `Next` on a live stream or a song skips to the next one |
| `Back` / `Stop`            | Return to the file browser                         |

Rapid seek presses sum (`Right` three times = +30 s), also after a jump
(`Prev`, `Right` = 0:10). Seeking plays from the requested position: the
stretch from the preceding keyframe is decoded but not shown. `Next`
lands a second before the end, so the file plays out into the next entry.

### Trick play

`FastFwd` / `FastRew` follow VDR's dvbplayer semantics. From normal play they
enter fast forward/rewind, stepping through keyframes at ×2/×4/×8 (repeated
presses step the speed up, shown in the replay bar as `1>>` … `3>>` / `<<1` …
`<<3`); from pause they enter slow motion (`1|>` / `<|1`, audio muted) at
½/¼/⅛ of real time in either direction, which resumes at the shown position.
Slow rewind shows keyframes only, so at ⅛ each picture stays for seconds.
With `Setup → Replay → Multi speed mode` on, pressing the opposite key winds
an active mode back down through normal play/pause. With it off there is a
single speed per mode: holding the key scans until release, and pressing the
opposite key restarts the scan in the new direction. Fast rewind steps keyframes
backward through the container (there is no VDR index file), so the effective
rewind smoothness depends on the file's keyframe interval; audio and
subtitles are off during all trick modes, and reaching the file start while
rewinding resumes normal playback. A live stream, without a known length to
seek in, has slow motion forward only.

### Music

A music file plays over its cover: the picture embedded in the file (ID3,
FLAC, MP4, Ogg, Matroska and WMA covers; the front cover when there are
several), else `cover`, `folder` or `front` (`.jpg`, `.png`, …) from the
file's folder. Below it the title, artist and album and the position in the
playlist are shown; without a cover only the text. The replay title becomes
`Artist - Title` from the file's tags. Music returns the display to its
default mode, since there is no frame rate to match, and the trick-play keys
do nothing. A file that cannot be opened is skipped, so one broken track does
not end the album.

### Pictures

Pictures are decoded in software, so every format FFmpeg reads works the
same: JPEG, PNG, WebP, BMP, GIF (first frame), TIFF, HEIC/HEIF, AVIF and JPEG
XL. The tile grids that cameras write to HEIF and AVIF are put back together at
the file's bit depth. Each picture is converted once into a master of at most
3840×2160 and fitted to the screen from there, so a mode change only repaints
it.

- **Upright** — the EXIF orientation (all eight cases) is applied.
- **Correct colors** — tagged pictures keep their matrix and range, and a
  wider gamut (Display P3) is converted to BT.709; untagged YUV is read as
  BT.601 full range, as JPEG and WebP define it. Transparency is composited
  over black; CMYK, 16-bit and grayscale pictures convert too.
- **HDR** — a PQ or HLG picture (AVIF, JPEG XL, PNG with cICP) goes out as
  HDR where `HDR passthrough` would allow it for video. Otherwise it is tone
  mapped: diffuse white (203 nits) stays near white and everything brighter
  is rolled off up to the picture's own measured peak, so highlights keep
  their detail instead of clipping. HDR pictures and the gamut conversion
  need FFmpeg's `zscale` filter (built with libzimg).

| Key                    | Action                                   |
|------------------------|------------------------------------------|
| `Left`/`Right`, `Prev`/`Next` | Previous / next picture           |
| `Play` / `Up`          | Start the slideshow (5 s per picture)    |
| `Pause` / `Down`       | Stop the slideshow                       |
| `OK`                   | Toggle the replay bar (picture n of N)   |
| `Back` / `Stop`        | Return to the file browser               |

Like music, a picture shows in the default display mode.

### Tracks and subtitles

The **Audio** key opens VDR's standard track menu for files with multiple
audio tracks, listed by codec, layout, and language (e.g. `ac3 5.1 (eng)`).
The initial track follows the VDR audio-language preference; compressed
formats still pass through as IEC61937 when selected. If an audio codec cannot
be opened, playback degrades to video-only instead of refusing the file.

Embedded text subtitles (SubRip, ASS/SSA, mov_text) and bitmap subtitles
(DVB, Blu-ray PGS, DVD VobSub) are selected with the **Subtitles** key via
VDR's standard track chooser and rendered on the OSD, following VDR's subtitle
transparency and offset settings.

### Playlists and resume

Playlists are plain or extended m3u/m3u8: `#EXTINF` titles are honored,
relative paths resolve against the playlist's directory, and http(s) HLS
manifests are forwarded to libavformat rather than parsed locally.

The player keeps resume bookmarks for the five most recently stopped files in
`setup.conf`. Restarting one of them, from the browser or SVDRP `PLAY`,
resumes at its saved position; playing to the end resets it, and a file played
to the end gives up its place, so the slots go to files with something left to
watch. A song played on its own starts over; only music of 20 minutes or more
(an audiobook, a long mix) is resumed. A playlist or a folder started from the
browser remembers the entry it stopped in and the position there, and an m3u
starts again at the most recently stopped of its entries; an entry played
through or skipped gives up its bookmark, so an album usually takes one slot.
A bookmark belongs to the file, shared by every playlist and symlink that names
it. URLs, unseekable streams and pictures always start from the beginning.
In the browser the status line shows the saved position of the file under the
cursor. Each time the browser opens it drops the bookmarks of deleted or
renamed files; bookmarks for files on media that is offline (an unmounted
disk) are kept. The browser opens with the cursor on the last-played file, and
after playback it reopens by itself, so `Stop`, `Yellow`, `OK` deletes a
watched file.

### Frame-rate handling

Sources whose frame rate differs from the display refresh are duplicated or
dropped to real-time speed (no motion interpolation); rates within 0.2% count
as matched and are left alone. Enable
[display mode switching](#display-mode-switching) to move the display to the
source's cadence instead of resampling.


## DVD plugin

The [dvd plugin](https://github.com/vdr-projects/vdr-plugin-dvd) 1.0.0 plays
through this device: menus and still frames, DVD subtitles and menu buttons,
and AC-3, DTS, LPCM and MPEG audio. It hands the audio over undecoded, so this
device decodes it as it does for TV, and AC-3 and DTS can take the passthrough
path like any Dolby track. Subpictures go through VDR's own decoder onto the
OSD plane, timed against the frame on screen rather than the packets being
read, which run over a second ahead.

- Subtitles the disc switches on by itself appear only with the dvd plugin's
  setting *Display subtitles* on (default off). Forced subtitles and a track
  chosen with key 2, VDR's subtitle menu or the disc's menu show regardless.
- Before VDR 2.8.3, leave *Use Dolby Digital* on in VDR's DVB setup: with it
  off, VDR drops the AC-3 and DTS packets before they reach the device.
- A 4:3 title after a 16:9 menu keeps its 4:3 shape. Such menus are often coded
  4:3 with a pan&scan display size, and FFmpeg keeps that size for every later
  sequence that names none; the decoder spells out the default there.
- At the start of a replay the dvd plugin clears the device at its first audio
  packet, usually halfway through the first picture. The decoder keeps that
  picture when the stream continues it, so the replay starts on its first
  frame instead of half a second later.


## ZapCache plugin

With the [zapcache plugin](https://github.com/rellla/vdr-plugin-zapcache)
loaded, a live channel switch to a channel it tunes ahead starts with the
packets it buffered since the last I-frame, so the picture does not wait for
the next one. Nothing to configure; without the plugin nothing changes.


## HDR

HDR10 and HLG streams are detected on the first decoded frame from the color
metadata (BT.2020 primaries, PQ or HLG transfer, ≥10-bit) — codec-agnostic,
with HEVC Main 10 the common case. When passthrough engages, the whole chain
switches in lockstep: the filter graph emits 10-bit P010, the video plane
scans out BT.2020, and the connector carries the stream's HDR metadata to the
sink. SDR streams run the BT.709 pipeline unchanged, and every transition is
atomic — a stream change never leaves stale HDR signaling on the wire.

**`HDR passthrough`** in the setup menu:

- **auto** (default) — engage only when stream, GPU, and display all support
  it, including the sink's EDID advertising the stream's EOTF.
- **on** — skip only the sink-EDID check (for sinks with wrong EDID data);
  combinations that would produce a black screen are still refused.
- **off** — always use the SDR path.

Video is deliberately **not** tone mapped: HDR content forced through the SDR
path shows clipped highlights and washed-out color, which is why `auto` is the
default. HDR pictures are tone mapped (see [Pictures](#pictures)): a still can
measure its own peak, which a stream cannot know in advance. VP9 HDR needs
container color tags (Matroska/WebM), which the mediaplayer forwards to the
decoder; an untagged HDR file cannot be distinguished from SDR and plays as
SDR.

### Dolby Vision

Dolby Vision is **not decoded** — no VAAPI driver exposes a DV entry point,
and FFmpeg decodes only the HEVC base layer. What you get depends on the base
layer's cross-compatibility, which the plugin logs when the file opens:

| DV profile | Base layer compatibility | Result                              |
|------------|--------------------------|-------------------------------------|
| 8.1        | HDR10                    | Plays as HDR10 (no dynamic metadata)|
| 8.2        | SDR                      | Plays as SDR                        |
| 8.4        | HLG                      | Plays as HLG                        |
| 7          | HDR10                    | Base layer plays as HDR10           |
| 4          | SDR                      | Base layer plays as SDR             |
| 5          | none                     | Wrong colors (IPT-PQ base layer)    |

### Dynamic HDR

DVB broadcasts carry dynamic HDR as HDR10+, SL-HDR2, or Dolby Vision. None of
them can be passed through: the kernel's `HDR_OUTPUT_METADATA` property carries
only the static HDR10 metadata infoframe, so the plugin sends the PQ or HLG base
layer and the sink applies its own tone mapping.

`make probe` reports what the sink advertises for each system, read from the
EDID CTA-861 HDR Dynamic Metadata block (HDR10+, SL-HDR1/2/3, ST 2094-10) and
the Dolby vendor block. The Dolby line shows the vendor block's layout version
(0–2), which is an EDID format revision — Dolby Vision 2 has no published EDID
signaling and cannot be detected.


## 3D

A mediaplayer file that declares side-by-side or top/bottom 3D (Matroska
`StereoMode`, MP4 `st3d`) gets the HDMI 3D variant of its output mode, whether
mode matching is on or off. The TV then switches by itself, and Stop returns to
2D. Nothing is guessed from the file name or the picture; a 3D TV's own
detection does that.

- **Which displays.** The kernel offers 3D variants only on a native HDMI port
  to a sink that announces 3D, and only for the timings HDMI 1.4 defines. TVs
  typically take top/bottom at 1080p50/60 but side-by-side only at 1080p24.
  DisplayPort and LSPCON links offer none. Without a variant the file plays as
  encoded.
- **Picture.** The frame stays packed. A full-resolution pair (side-by-side
  2.5:1 or wider, top/bottom narrower than 1.5:1) is scaled to fit the screen.
  The OSD is not drawn per eye.
- **Not supported:** MV-HEVC plays its base view in 2D. FFmpeg decodes the
  second view only in software and outputs it as a separate frame. H.264 MVC
  has no FFmpeg decoder.


## Ambient light

With `Hyperion` on, the plugin sends the video on screen to a
[Hyperion.ng](https://hyperion-project.org) server, which drives the LEDs
behind the TV. The picture is tapped inside the plugin, so live TV,
recordings, the mediaplayer and the dvd plugin all count without a grabber,
and the OSD stays out.

- **Server.** `Hyperion server` names Hyperion's FlatBuffers server
  (`host[:port]`, port 19400 by default, IPv6 in brackets with an optional
  `%zone`); that server speaks TCP only. An entry that is no host and port
  keeps the setup page open for its correction, so Hyperion is not switched on
  with the server used before. The plugin registers as `VDR` with
  priority 150, inside the FlatBuffers range 100–199; in Hyperion a lower
  number wins.
- **Picture.** 256×144 RGB24, 25 times a second. Hyperion snaps each LED's
  area and a detected black border to whole pixels: at 128×72 that put the
  edge LEDs of a letterboxed film up to two rows off, and 256×144 halves the
  color error. 25 Hz is the rate Hyperion's smoothing updates the LEDs at; on
  the network that is about 22 Mbit/s, so a Hyperion on another box is better
  wired than on 2.4 GHz WLAN. The GPU scales the shown surface to 512×288 and
  the CPU averages each 2×2 square: scaled straight down, 7 to 15 times
  smaller, the GPU scaler aliases, and fine detail such as foliage makes the
  LEDs flicker. RGB, not NV12: Hyperion converts NV12 with the BT.601 matrix,
  which shifts BT.709 and BT.2020 colors, and NV12 would halve the color
  detail the LEDs show.
- **HDR.** PQ is mapped to SDR against the 203 cd/m² reference of BT.2408:
  linear up to 75 % of it, then rolled off softly, so highlights keep some
  detail; the reference itself ends up near 96 % of full brightness. HLG passes
  as it is. The BT.2020 primaries are not converted, which leaves HDR colors a
  little less saturated on the LEDs.
- **Idle.** A paused or still picture is repeated twice a second, without GPU
  work, so Hyperion does not drop the connection. Three seconds without a
  current picture (radio, stop, a mode change, or captures that fail) close
  it, which hands the LEDs back to Hyperion's other sources; a zap stays
  within that. An unreachable server is retried every 3 s and logged once.
- **Effects.** **Ambient light** in the plugin's menu (or the quick action of
  that name, or SVDRP `AMBI`) picks what the LEDs show: the video, nothing, or
  one of the effects Hyperion lists. The plugin starts the effect at its own
  priority 150 over Hyperion's JSON-RPC, on the web server port 8090 of the
  same host, so Hyperion needs its effect engine and API access from the local
  network without a token (its default). The pick lasts until VDR stops; VDR
  starts with the video. Stopping VDR or `DETA` clears the effect, `ATTA`
  starts it again, and so does a Hyperion that restarted. **Off** frees
  priority 150, so Hyperion's own sources or its background effect take over.
- **Test pattern.** The same menu opens a test pattern on the whole screen,
  sent to the LEDs at the same moment: *Colors* (red, green, blue, white)
  shows a wrong color order, *Edges* (top red, right green, bottom blue, left
  yellow) a side mixed up, *Position* (a white block running clockwise along
  the edge) where the LED layout's start, direction or count per side is off,
  as only the LEDs beside the block should light up, and *Delay* (black and
  white each second) whether the LEDs change before the picture, as with a TV
  that processes the picture slowly; then raise the delay of Hyperion's
  smoothing. Up/Down switch the pattern, Left/Right step it by hand and hold
  it there, OK or Back end it.
- **Status.** Below the server, the setup page shows what the plugin does
  (sending the video, no video on screen, the effect, off) or why it fails,
  for example a server that refuses the connection; SVDRP `AMBI` reports the
  same.
- **Hyperion's mapping.** Set *Image to LED mapping* to **Mean color
  squared** (`multicolor_mean_squared`). It averages the light of an LED's
  area rather than its code values, so a small bright detail on a dark area
  counts as it looks; plain *Mean color* comes out too dark on mixed areas, at
  the same cost and flicker. The *Dominant color* modes pick a single color
  out of an LED's area, the most frequent exact one or a cluster's, so they
  flicker more and cost more CPU (the whole-image one far more); the *whole
  image* modes paint all LEDs one color.


## SVDRP commands

| Command                        | Description                                                |
|--------------------------------|------------------------------------------------------------|
| `PLUG vaapivideo STAT`         | Device status, active resolution, refresh rate             |
| `PLUG vaapivideo CONF`         | Current configuration summary                              |
| `PLUG vaapivideo MODE`         | Display-mode inventory, active/default mode, current match decision |
| `PLUG vaapivideo DETA`         | Detach from DRM/VAAPI hardware (release for other apps)    |
| `PLUG vaapivideo ATTA`         | Re-attach to DRM/VAAPI hardware as the primary device and resume output |
| `PLUG vaapivideo PLAY <uri>`   | Start mediaplayer on a file (video, music, picture), URL, or `.m3u/.m3u8` playlist |
| `PLUG vaapivideo ZOOM [next\|0-5]` | Cycle manual zoom (`next`) or select a stop (0 = off)  |
| `PLUG vaapivideo TRACE [on\|off]` | Turn A/V-sync and stream-start tracing on or off (no argument queries) |
| `PLUG vaapivideo AMBI [video\|off\|<effect>]` | Show the ambient light, its status and Hyperion's effects, or pick the video, nothing, or an effect (name case-insensitive) |

`DETA` hands the display to another application and `ATTA` reclaims it without
restarting VDR; `ATTA` also makes the plugin the primary device and re-tunes
the current channel so data flows through the fresh pipeline.

There is one DRM master per card, and the plugin can only take it while nobody
holds it. For logind-managed sessions (X, a Wayland compositor) the master
follows the **active VT**, so `ATTA` switches to VDR's VT before opening the card
and retries for up to 1.5 s while logind revokes the previous holder. Drive it in
that order by hand too: `DETA` *before* switching away, `ATTA` only from a VT no
other display server is on. A client that opened the card directly must release
it itself — `ATTA` cannot take it away; see [Sharing the
seat](#sharing-the-seat-with-an-x-server-or-compositor).


## Console and keyboard integration

The plugin uses the Linux console for two things: the **KBD remote** (VDR
reads keypresses from `stdin`, which must be bound to a VT) and **VT
auto-management** (startup and `ATTA` pull VDR's VT to the foreground; `DETA`
yields to `tty1`, override with `VDR_CONSOLE_TTY=N`, so the user lands on a
login shell — this needs `CAP_SYS_TTY_CONFIG`).

A single systemd drop-in covers both. Pick a VT no getty, X server, or
compositor uses — `tty8` here, since `tty7` is the customary display-server VT:

    sudo install -d -m 0755 /etc/systemd/system/vdr.service.d
    sudo tee /etc/systemd/system/vdr.service.d/50-vaapivideo-console.conf > /dev/null <<'EOF'
    [Service]
    User=vdr
    Group=video
    AmbientCapabilities=CAP_SYS_TTY_CONFIG
    StandardInput=tty
    TTYPath=/dev/tty8
    TTYReset=yes
    TTYVHangup=yes
    EOF
    sudo systemctl daemon-reload
    sudo systemctl restart vdr.service

`User=vdr` must be set here: the kernel clears ambient capabilities on any
`setuid()` from root, so a `runvdr -u vdr` wrapper would strip
`CAP_SYS_TTY_CONFIG` before the plugin can use it.

Verify with `journalctl -u vdr -b | grep -E 'kbd|console VT'` — expect
`KBD remote control thread started` and `activated console VT8`. Switch to VDR
with `Ctrl+Alt+F8`, back to a login shell with `Ctrl+Alt+F1`. The plugin logs
`stdin is not a VT` (drop-in missing, KBD disabled) or `VT_ACTIVATE(8) failed`
(capability missing, VT switches manual) when the configuration is incomplete.

### IR receivers and doubled keys

A remote decoded by the kernel's rc-core (`ir-keytable` lists it) is also an
input device, and the console keyboard handler forwards its keys to the
foreground VT, which with the drop-in above is VDR's. VDR then gets every key
that has a console sequence twice: from LIRC (`--lirc`) and from the KBD
remote. With the `rc-rc6-mce` keymap these are the arrow keys (`KEY_UP` arrives
as `ESC [ A`, i.e. `KBD.Up`), and keymaps that use `KEY_ENTER` or `KEY_1`…
double Ok and the digits as well. In a menu the cursor moves two lines per
press.

This happens with lircd's `default` driver, which reads `/dev/lircN` and leaves
the input device to the console. The `devinput` driver grabs the input device
itself, so its keys arrive once, and a second grab would take them away from
it. With the `default` driver, grab the receiver's input device so that its
events reach no input handler; `/dev/lircN` is unaffected, and a keyboard keeps
working through the KBD remote:

    sudo tee /etc/udev/rules.d/70-vdr-ir-grab.rules > /dev/null <<'EOF'
    ACTION!="remove", SUBSYSTEM=="input", KERNEL=="event*", SUBSYSTEMS=="rc", TAG+="systemd", ENV{SYSTEMD_WANTS}+="vdr-ir-grab@%k.service"
    EOF
    sudo tee /etc/systemd/system/vdr-ir-grab@.service > /dev/null <<'EOF'
    [Unit]
    Description=Keep the IR remote's key events (%I) off the console
    BindsTo=dev-input-%i.device
    After=dev-input-%i.device

    [Service]
    ExecStart=/usr/bin/evtest --grab /dev/input/%I
    StandardOutput=null
    Restart=on-failure
    EOF
    sudo systemctl daemon-reload
    sudo udevadm control --reload
    sudo udevadm trigger --action=add --subsystem-match=input

The rule must match every event but `remove`: a `change` event without the
`systemd` tag unplugs the device unit, and `BindsTo=` stops the grab.
`SUBSYSTEMS=="rc"` grabs every rc-core receiver. To grab only the one VDR
uses, match its name instead, e.g. `ATTRS{name}=="ITE8708 CIR transceiver"`
(`ir-keytable` prints it). `evtest` is in the distribution's `evtest` package.
`systemctl status 'vdr-ir-grab@*'` shows the grab, and a second
`sudo evtest --grab /dev/input/eventN` then reports the device as grabbed.
Without a keyboard, `--no-kbd` on VDR's command line is the simpler fix.

### Sharing the seat with an X server or compositor

vaapivideo drives KMS directly and **does not need an X server**. If one shares
the seat anyway — a VDR distribution's frontend setup may start `Xorg :0 vt7`,
for instance — both want the single DRM master, and `ATTA` (or a plugin start)
fails with

    vaapivideo/device: '/dev/dri/card1' opened, but another DRM client holds the display -- ...

Stop that server, or give VDR a VT of its own via the drop-in above and `ATTA`
from there: with VDR's VT in the foreground the other session is paused. That VT
must not be the X server's — usually `tty7`, hence `tty8` above — or logind
hands the display straight back. Without the drop-in VDR has no VT to
switch to, so do it by hand (`Ctrl+Alt+F<n>`) before the `ATTA`.
`sudo fuser -v /dev/dri/card*` lists every process with the card open; the master
is one of them.


## Inter-plugin service API

Other plugins can query device state via VDR's `cPlugin::Service()` interface:

| Service ID                     | Data type                | Description                                     |
|--------------------------------|--------------------------|-------------------------------------------------|
| `VaapiVideo-Available-v1.0`    | `bool *`                 | `true` if a hardware decoder is ready           |
| `VaapiVideo-IsReady-v1.0`      | `bool *`                 | `true` if the device is fully initialized       |
| `VaapiVideo-DeviceType-v1.0`   | `cString *`              | Human-readable device type string               |
| `VaapiVideo-FirstPicture-v1.0` | `uint64_t *`             | Whether the current stream's picture is showing |
| `MediaPlayer-Control-v1.0`     | `MediaPlayerServiceV1 *` | Start and steer the mediaplayer, read its state |

Passing `data == nullptr` acts as a capability probe — `Service()` returns
`true` for any known ID without writing to the buffer.

`VaapiVideo-FirstPicture-v1.0` lets a skin cover the video during a channel
switch until the new picture is there, as the previous channel's last picture
stays on screen until then. Bits 63..1 count stream boundaries (switch, seek,
trick speed, replay track change); bit 0 is set once the current stream's first
decoded video picture is committed, on screen at the next vblank. Painted
screens (black, radio, encrypted notice, mediaplayer pictures) do not count.
Read the value before the switch and uncover once bit 0 is set and bits 63..1
differ; `0` means no picture will come (detached, or not the primary device).

### Mediaplayer remote control

`MediaPlayer-Control-v1.0` lets another plugin, such as a skin's media browser
or a web frontend's bridge, play a file, URL or `.m3u` and steer it, while
the mediaplayer keeps its remote keys, replay bar and resume bookmarks. The
ID names no player, so a caller uses `cPluginManager::CallFirstService()` and
needs no header from this plugin; it declares the layout itself (4480 bytes,
no padding):

```c
struct MediaPlayerServiceV1 {
    uint32_t size;             /* in: sizeof(struct MediaPlayerServiceV1) */
    uint32_t command;          /* in */
    int64_t  value;            /* in: seek target or delta in ms, track index */
    char     returnPlugin[64]; /* in, Play: plugin whose main menu opens at the end */
    uint32_t result;           /* out */
    uint32_t state;            /* out */
    uint32_t kind;             /* out: 0 none, 1 video, 2 audio, 3 picture */
    uint32_t session;          /* out: bumped by every playback start */
    uint32_t entry, entries;   /* out: 1-based entry, playlist length */
    int32_t  positionMs;       /* out */
    int32_t  durationMs;       /* out: 0 = unknown (live stream, picture) */
    int32_t  audioTrack;       /* out: selected audio track, -1 = none */
    uint32_t audioTracks;      /* out */
    int32_t  subtitleTrack;    /* out: selected subtitle track, -1 = off */
    uint32_t subtitleTracks;   /* out */
    char     title[256];       /* out: UTF-8 */
    char     uri[4096];        /* in, Play: file, URL or .m3u; out: the entry playing */
};
```

| Value | `command`      | `result`    | `state`     |
|-------|----------------|-------------|-------------|
| 0     | Status         | Ok          | Idle        |
| 1     | Play           | Inactive    | Opening     |
| 2     | Stop           | Invalid     | Playing     |
| 3     | Pause          | WrongThread | Paused      |
| 4     | Resume         | Failed      | FastForward |
| 5     | SeekAbsolute   |             | FastRewind  |
| 6     | SeekRelative   |             | SlowForward |
| 7     | Next           |             | SlowRewind  |
| 8     | Previous       |             |             |
| 9     | FastForward    |             |             |
| 10    | FastRewind     |             |             |
| 11    | SelectAudio    |             |             |
| 12    | SelectSubtitle |             |             |

- Every call fills in the state, so a command's reply already carries it.
  `Ok` means accepted: Play and Stop take effect in the plugin's
  `MainThreadHook()`, after VDR has finished dispatching the key that may
  have led to the call, and seeks, steps and opens finish on the demux
  thread, so the reply may still show the old phase. `Inactive`: nothing
  plays, or an entry still opens (only Stop, Next and Previous act then).
  `Invalid` also answers a seek or trick command on a picture or on an entry
  without a known length (`durationMs` 0, a live stream). `Failed`: Play
  found no ready vaapivideo device or an empty playlist.
- Play of a local song or picture plays its folder's files of that kind from
  it, sorted by name, as the file browser does: an album plays on, pictures
  step and run as a slideshow.
- SelectAudio and SelectSubtitle (`value` -1 = off) go through VDR's device,
  as its Audio and Subtitles menus, which therefore show the pick. Track `n`
  is VDR's `ttAudioFirst + n` or `ttSubtitleFirst + n`, so
  `cDevice::PrimaryDevice()->GetTrack()` gives its language and description.
- Status works on any thread; off the VDR main thread it answers with the
  state sampled in the last main-loop pass (up to a second old), as the
  control and VDR's setup must not be touched there. Every other command
  needs the main thread (the caller's OSD or `MainThreadHook()`), as it
  drives the state machine of the replay keys; it shows no replay bar, as a
  caller's menu may hold the OSD.
- `returnPlugin` (a plugin name, `""` for the file browser) is opened with
  `cRemote::CallPlugin()` when the viewer leaves with Stop or Back, and at
  the end of playback; its `MainMenuAction()` decides what to show, for
  example the browser again. The Stop command returns to live TV: the caller
  is in charge then. A playback that ends behind an open menu ends without
  that return, which would replace the menu.
- When state, kind, entry, session or a selected track differ from the last
  event, the player calls `CallAllServices("MediaPlayer-Event-v1.0", &state)`
  on the main thread with the same struct, so a listener follows the playback
  without polling and polls Status only for the position. It compares once
  per main-loop pass: two quick changes can arrive as one event, and the last
  event always matches the player. The buffer lives for the call only: copy
  it (`memcpy`) to keep it.

```cpp
MediaPlayerServiceV1 req{};
req.size = sizeof(req);
req.command = 1; // Play
std::snprintf(req.uri, sizeof(req.uri), "%s", path);
std::snprintf(req.returnPlugin, sizeof(req.returnPlugin), "%s", "myskin");
if (cPluginManager::CallFirstService("MediaPlayer-Control-v1.0", &req) && req.result == 0)
    return osEnd; // close the menu, the player takes over
```


## Troubleshooting

| Area    | Symptom                              | Diagnosis and fix                                          |
|---------|--------------------------------------|------------------------------------------------------------|
| Startup | Plugin refuses to start              | VPP missing — `vainfo` must list `VAEntrypointVideoProc`   |
| Startup | DRM device not found                 | `ls -l /dev/dri/`; pass `-d /dev/dri/cardN` explicitly     |
| Startup | No video output                      | Check group membership (`video`, `render`); run `vainfo`   |
| Startup | Black screen after resume            | SVDRP `PLUG vaapivideo DETA` then `ATTA`                   |
| Startup | `ATTA` / start fails: `another DRM client holds the display` | An X server or compositor owns the active VT — `sudo fuser -v /dev/dri/card*`; stop it, or `ATTA` from VDR's own VT (see [Sharing the seat](#sharing-the-seat-with-an-x-server-or-compositor)) |
| Remote  | Arrow keys act twice                 | The IR receiver's keys also reach VDR's VT and the KBD remote — grab its input device (see [IR receivers](#ir-receivers-and-doubled-keys)) |
| Picture | Combing on interlaced (AMD/Mesa)     | Weak HW deinterlacer — `Deinterlacing = software: bwdif` (or `w3fdif`) |
| Picture | Freezes for about 10 s, sound goes on | The log says `picture frozen for …`: the GPU hung, mostly while decoding a damaged stream (weak signal, failing decryption), and the kernel reset it. If it returns on good streams, update kernel and VA-API driver |
| Audio   | No audio                             | `speaker-test -D hw:0,3 -c 2 -r 48000 -t sine -l 1`        |
| Audio   | Passthrough not working              | Use `hw:CARD,DEV`; `/proc/asound/card0/eld#0.N` must be non-empty |
| Audio   | TrueHD plays as PCM, DTS-HD MA as plain DTS | The log names the cause (`… passthrough on 8ch needs the IEC958 …`, `DTS-HD carrier … refused`); use `hw:`/`plughw:CARD,DEV`, not `hdmi:` or `default` |
| Audio   | Multichannel plays as stereo / wrong speakers | Use a direct `hw:`/`plughw:CARD,DEV`, not `default` |
| Audio   | Persistent A/V drift                 | Tune `PCM` / `Passthrough audio latency` (see [AVSYNC.md](AVSYNC.md)) |
| Audio   | Short dropout shortly after a channel switch | ALSA ring ran dry — the log reports `ALSA underrun recovered -- xruns=N`; check `state:`/`avail_max` in `/proc/asound/card0/pcm3p/sub0/status` and see [AVSYNC.md](AVSYNC.md#ring-cushion) |
| Perf    | AMD iGPU stutters / drops            | GPU pinned `low` DPM — `power_dpm_force_performance_level=auto` |
| Perf    | Drops only with `software:` filters  | CPU can't sustain field-rate SW — use `w3fdif`, or set every post-processing option back to `auto` |
| Perf    | High CPU on encrypted HD             | Software CSA descrambling (CAM/softcam), not the plugin — a CI+ CAM offloads it |

Increase the VDR log verbosity with `-l 3` to capture decoder, display, and
audio diagnostics, including the periodic A/V-sync line `sync -- d=… avg=…` — see
[AVSYNC.md](AVSYNC.md#diagnostic-log).

The detailed A/V-sync and channel-switch diagnostics need one switch more,
because they narrate the presentation thread frame by frame: run VDR at `-l 3`
*and* turn tracing on, either with the plugin's `-t` / `--trace` option or at
runtime with `svdrpsend PLUG vaapivideo TRACE on`. That yields

- a line per drop, skip and catch-up, and
- for slow channel switches (picture or sound arriving late), the `trace +Nms …`
  timeline: first audio/video PES, first keyframe, codec open, first decoded /
  presented / committed frame, DAC start, A/V lock, all relative to the same
  switch epoch — see [AVSYNC.md](AVSYNC.md#stream-start-trace).

Faults report themselves without tracing: `catch-up cycling sustained`,
`jitterBuf overflow`, and every warning and error stay at the ordinary levels.


## Development

### Architecture

```
VDR live/replay ──PES──▶ cVaapiDevice ──▶ PES Parser ─┐
                                                       │
Mediaplayer ──libavformat──▶ AVPacket ─────────────────┼──▶ cVaapiDecoder
                                                       │
                                          ┌────────────┴────────────┐
                                          ▼                         ▼
                                    VAAPI HW Decode          FFmpeg SW Decode
                                          │                         │
                                          ▼                         ▼
                                 [deinterlace_vaapi]             [bwdif]
                                   [denoise_vaapi]               [crop]
                                       [crop]                   hwupload
                                          │                  [denoise_vaapi]
                                          │                         │
                                          └────────────┬────────────┘
                                                       ▼
                                                  scale_vaapi
                                     (SDR: BT.709 NV12; HDR: BT.2020 P010)
                                               [sharpness_vaapi]
                                                     [fps]
                                                       │
                                                       ▼
                                           DRM PRIME (zero-copy)
                                                       │
                                          ┌────────────┴────────────┐
                                          ▼                         ▼
                                     Video Plane             OSD Plane (ARGB8888)
                                (NV12 SDR / P010 HDR)
                                          │                         │
                                          └────────────┬────────────┘
                                                       ▼
                                          DRM Atomic Page-Flip ──▶ Display
```

Two input paths share the decoder/filter/display pipeline unchanged: VDR live
and replay traffic enters as PES through `cVaapiDevice::PlayVideo` /
`PlayAudio`; the integrated mediaplayer demuxes with libavformat and pushes
pre-framed access units into the same decoder. Codec selection, HDR routing,
and A/V sync are path-agnostic.

Bracketed filter nodes are conditional: the deinterlacer runs on interlaced
input, `denoise_vaapi` / `sharpness_vaapi` only for a `hardware` strength,
`crop` for manual zoom, and `fps` when the source rate differs from the
display's. A `software:` post-processing choice adds one download → software
filters → upload block in front of `scale_vaapi`, and software scaling replaces
that node — see [AVSYNC.md](AVSYNC.md#filter-pipeline).

Inside `cVaapiDecoder`, decode and presentation run on separate threads: the
decode thread filters frames into a decode-ahead reserve, and a presentation
thread drains it at the audio-synced cadence, so a slow 4K VPP step spends the
reserve instead of stalling the screen. The complete A/V sync design —
threading, buffering, correction regimes, diagnostics — is documented in
[AVSYNC.md](AVSYNC.md).

### Source layout

| File                  | Responsibility                                                                        |
|-----------------------|---------------------------------------------------------------------------------------|
| `vaapivideo.cpp`      | Plugin entry point, VDR lifecycle, setup menu, SVDRP, main-menu hook                  |
| `src/device.cpp`      | VDR device integration, PES routing, hardware init/teardown, mediaplayer feed surface |
| `src/decoder.cpp`     | Decoupled VAAPI decode + presentation threads, A/V sync controller                    |
| `src/filter.cpp`      | FFmpeg filter-graph build (deinterlace / scale; opt-in denoise / sharpen; HW and SW)  |
| `src/display.cpp`     | DRM atomic mode-setting, PRIME import, page-flip thread                               |
| `src/audio.cpp`       | ALSA output (multichannel PCM / downmix, chmap), IEC61937 passthrough, HDMI ELD read  |
| `src/hyperion.cpp`    | Ambient light: displayed surface → VPP 512×288 → 2×2 average → RGB24 → Hyperion.ng FlatBuffers; effects over JSON-RPC |
| `src/osd.cpp`         | DRM dumb-buffer OSD overlay (ARGB8888 plane)                                          |
| `src/mediaplayer.cpp` | libavformat demux, file browser, cControl with OSD replay bar                         |
| `src/subtitle.cpp`    | Mediaplayer subtitle decode (SubRip/ASS/mov_text, DVB/PGS/VobSub) + OSD rendering; DVD subpicture timing |
| `src/stream.cpp`      | Codec detection, shared codec/profile data model, H.264/HEVC SPS probe                |
| `src/pes.cpp`         | PES header parsing                                                                    |
| `src/caps.cpp`        | GPU / display / audio-sink capability probing (VAAPI, EDID, ELD)                      |
| `src/config.cpp`      | Resolution parsing, `setup.conf` storage                                              |
| `src/common.h`        | RAII deleters, `AvErr()` helper, version/API guards                                   |
| `vaapivideo-probe.cpp`| Standalone capability prober (`make probe`); shares no code with the plugin           |

Each `src/*.cpp` has a header of the same name holding its interface.

### Build targets

| Target                | Description                                                            |
|-----------------------|------------------------------------------------------------------------|
| `make`                | Plugin + translations with VDR's compiler flags (from `vdr.pc`)        |
| `make DEV_WARNINGS=1` | The same with strict warnings as errors — the development build        |
| `make install`        | Install plugin and translations                                        |
| `make i18n`           | Refresh `po/*.po` from the sources, build `.mo`                        |
| `make clean`          | Remove build artifacts                                                 |
| `make dist`           | Create source tarball                                                  |
| `make indent`         | Format sources with clang-format                                       |
| `make lint`           | Static analysis with clang-tidy                                        |
| `make docs`           | Doxygen HTML; fails on any undocumented entity, the probe included     |
| `make probe`          | Build the `vaapivideo-probe` diagnostic tool                           |

OSD texts are translated through VDR's gettext catalogs (`po/`: Dutch,
Finnish, French, German, Italian, Spanish); log messages and SVDRP replies stay
English.

For debug builds, `make SANITIZE=address` (ASan + UBSan) or
`make SANITIZE=thread` (TSan) replaces VDR's compiler flags; the two are
mutually exclusive. A changed compiler or flag set (`SANITIZE=`,
`DEV_WARNINGS=`) rebuilds every object by itself. The Makefile comments
document the runtime environment variables. Run with verbose logging via `vdr -l 3 -P vaapivideo`.

The project enforces a strict modern-C++ style — trailing return types,
`[[nodiscard]]`, RAII for every C-API resource, VDR threading primitives. The
full rules are in `.github/copilot-instructions.md`.


## Roadmap

- **VRR presentation** — on displays with variable refresh rate (FreeSync /
  VESA Adaptive-Sync), latch each frame at its PTS deadline instead of
  switching display modes: the existing audio-master pacing goes straight to
  the glass at the source's true cadence (e.g. 50 Hz PAL on a panel with no
  fixed 50 Hz mode). `Match refresh rate` becomes a three-way choice —
  off / mode switch / VRR preferred — falling back to mode switching when the
  display has no usable VRR range.
- **HLG → HDR10 (PQ) mapping** — for HDR panels that accept only the PQ EOTF
  (common on laptop eDP), convert HLG streams to PQ and signal ST 2084 to the
  sink. Uses the driver's VAAPI HDR tone-mapping filter
  (`VAProcFilterHighDynamicRangeToneMapping`, HDR-to-HDR mode) when the GPU
  exposes it; on drivers without it (Mesa `radeonsi`) falls back to a static
  per-channel transfer-function swap in the CRTC gamma LUT at zero per-frame
  cost.


## Credits

- **Author:** Dirk Nehring &lt;<dnehring@gmx.net>&gt;
- **Inspired by:** [vdr-plugin-softhdcuvid](https://github.com/jojo61/vdr-plugin-softhdcuvid)


## License

[AGPL-3.0-or-later](https://github.com/dnehring7/vdr-plugin-vaapivideo/blob/main/LICENSE) — Copyright © 2026 Dirk Nehring.
Modified distributions must publish their source under the same terms.
