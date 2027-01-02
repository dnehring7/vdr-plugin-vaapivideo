# VDR VAAPI Video Plugin

Hardware-accelerated video output for [VDR](https://www.tvdr.de/) with VAAPI decoding, DRM atomic
mode-setting and ALSA audio. It runs on the bare console, in a systemd service or fully headless,
without X11, Wayland or OpenGL.

VAAPI surfaces are exported as DRM PRIME buffers and scanned out without touching system memory.
FFmpeg decodes in software what the GPU cannot, and the audio passthrough formats are read from the
HDMI sink. The VAAPI Video Processing Pipeline (VPP) **must** be available: the plugin refuses to
start without it.


## Features

- **Decode**: MPEG-2, H.264 (incl. High 10), HEVC (incl. Main 10), AV1 Main / Main 10, VP9 (incl.
  Profile 2) and VVC in hardware (VAAPI), with software fallback per profile. Anything but 4:2:0 in
  8 or 10 bits, such as 4:2:2, 4:4:4 or 12 bits, always decodes in software.
- **Filters**: deinterlacing and aspect-preserving scaling, optional denoising and sharpening, all
  in hardware (VAAPI VPP) or software; optional debanding in software.
- **Audio**: PCM with multichannel output or downmix as the sink requires; IEC61937 passthrough
  (AC-3, E-AC-3, DTS, DTS-HD, TrueHD).
- **Display**: DRM atomic mode-setting with double-buffered page flips, BT.709 SDR and BT.2020
  HDR10/HLG, optional resolution and refresh-rate matching.
- **OSD**: true-color hardware overlay on its own DRM plane, alpha-blended over the video.
- **Channels without a picture**: radio shows the channel and its current program; an encrypted
  channel that cannot be decoded says so instead of staying black.
- **[Mediaplayer](#mediaplayer)**: video (MP4, MKV, TS, MPG, MXF, WebM, raw H.265, …), music with
  cover art, and pictures (incl. HEIC/HEIF and HDR AVIF/JXL/PNG) with slideshow, from local files,
  http(s)/ftp URLs and m3u/m3u8 playlists; trick play, audio tracks, text and bitmap subtitles,
  resume bookmarks.
- **[DVD plugin](#dvd-plugin)**: menus, still frames, subtitles and AC-3/DTS/LPCM/MPEG audio.
- **[Picture in picture](#picture-in-picture)**: a second live channel in a corner of the screen,
  over live TV, recordings and the mediaplayer.
- **[Ambient light](#ambient-light)**: the video on screen, or one of Hyperion's effects, sent to a
  Hyperion.ng server.
- **[A/V sync](AVSYNC.md)**: audio is the master; corrections are smoothed and proportional, except
  for hard transients.


## Requirements

- **Linux kernel** 5.15+: DRM atomic modeset, universal planes, `COLOR_ENCODING` / `COLOR_RANGE`,
  `HDR_OUTPUT_METADATA`
- **VDR** 2.6.6+: `APIVERSNUM >= 20606`
- **FFmpeg** 7.1+: `libavcodec >= 61.19.100`, built with `--enable-vaapi`
- **libva** 2.22+: VA-API 1.22 (the `pkg-config` version) for `VAProfileVVCMain10`; VVC hardware is
  optional
- **C++20 compiler**: GCC 13+ or Clang 16+ (`std::format`)

### Supported VAAPI drivers

| GPU   | Driver package               | Hardware            |
|-------|------------------------------|---------------------|
| Intel | `intel-media-driver` (iHD)   | Broadwell and later |
| AMD   | `mesa-va-drivers` (radeonsi) | GCN 3 and later     |

NVIDIA GPUs are **not supported**: the third-party `nvidia-vaapi-driver` does not implement the VPP
that this plugin requires.


## Installation

### Pre-built packages

Every [GitHub release](https://github.com/dnehring7/vdr-plugin-vaapivideo/releases) publishes signed
package repositories for Fedora 45, Debian 13 and Ubuntu 26.04 LTS on GitHub Pages. The signing key
is <https://github.com/dnehring7.gpg>; the Fedora `.repo` file fetches it, the Debian/Ubuntu
`.sources` files carry it inline.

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

</details>

Use the repository of your distribution: the Ubuntu build links against FFmpeg 8, the Debian build
against FFmpeg 7.1. Then continue with [Permissions](#3-permissions) and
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

The included `vdr-vaapivideo.spec` builds Fedora/RHEL/openSUSE packages:
`rpmbuild -ta vdr-vaapivideo-*.tar.gz`

### 3. Permissions

The VDR user needs access to the DRM render, video and ALSA devices:

    sudo usermod -aG video,render,audio vdr

The new groups take effect after a logout or service restart.

### 4. Install the VAAPI driver

The driver must support the **Video Processing Pipeline (VPP)**, which does all hardware
deinterlacing, scaling and colorspace conversion.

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

Run `vainfo` as the VDR user, on the render node that a failed start logs:

    sudo -u vdr vainfo --display drm --device /dev/dri/renderD128

The output must contain the VPP entry point:

    VAProfileNone                   : VAEntrypointVideoProc

If `vainfo` fails or this line is missing, the plugin will not start: check the driver (step 4) and
the render-node permissions (step 3).

For deeper diagnostics, a standalone probe reports

- the GPU: driver, engine versions and clocks;
- decode profiles with the maximum picture size, VPP filters, deinterlacers and HDR tone mapping;
- real 64×64 conversions between P010 and NV12 in both directions and from both to 10-bit RGB
  (XRGB2101010), as allocating the surfaces proves none of them, and a picture-in-picture window
  drawn over 8-bit, 10-bit and HDR video, opaque and translucent, and read back, as a driver can
  draw it wrong without an error;
- every connector with its state, and for a connected one the current mode, the color tables another
  program left on it, the properties the driver offers and the HDMI 3D modes;
- the display's EDID: name and size, HDR formats and luminance, refresh rate ranges (VESA, FreeSync,
  HDMI 2.1 VRR), audio formats, declared latency, pixel formats, deep color and bandwidth;
- for an HDMI display, which modes get 10 bpc (12 on older Intel GPUs) in RGB or YCbCr 4:2:0 once
  HDR or 10-bit output asks for it;
- each DRM plane's formats and CRTCs; the video plane needs P010 for HDR, and P010 or XRGB2101010
  for 10-bit output;
- as root, the lanes and rate of a DisplayPort link and the current depth of the link, on Intel's
  HDMI with its format (RGB or YCbCr 4:2:0), from the kernel's debugfs (which Secure Boot blocks on
  AMD).

It is built on demand:

    make probe
    ./vaapivideo-probe                       # the card the plugin picks without -d
    ./vaapivideo-probe -c HDMI-A-1           # one output, on whichever GPU it is
    ./vaapivideo-probe /dev/dri/card1        # a specific GPU
    ./vaapivideo-probe /dev/dri/renderD128   # VAAPI only

A line showing **no** means a missing driver or display capability; compare it with the plugin log
(`vdr -l 3`). The display's serial number stays out, and so does its free text, which may repeat it:
the report can be posted as it is. A redirected report, or one with `NO_COLOR` set, is plain text.

### 6. Configure the ALSA audio device

Use a device bound **directly to the HDMI/DisplayPort output**: `hw:CARD,DEV` (bit-exact) or
`plughw:CARD,DEV` (the same plus rate and format conversion). Only these expose the real sink and
its channel map, which IEC61937 passthrough and native multichannel PCM need. The bare `default`
routes through dmix/PulseAudio, downmixes multichannel to stereo, and blocks the channel-map query
that puts surround channels on the right speakers.

TrueHD and DTS-HD Master Audio cannot be passed through on `default` nor on the `hdmi:` alias (see
[Audio settings](#audio-settings)). Find the device with:

    aplay -l | grep -E "HDMI|DisplayPort"
    vdr -P 'vaapivideo -a plughw:0,3'


## Configuration

### Command-line options

    vdr -P 'vaapivideo [-a DEV] [-c NAME] [-D] [-d DEV] [-m DIR] [-r WxH@R] [-t]'

- `-a DEV`, `--audio=DEV`: ALSA device (default `default`), best `hw:CARD,DEV` or `plughw:CARD,DEV`,
  see [step 6](#6-configure-the-alsa-audio-device).
- `-c NAME`, `--connector=NAME`: DRM connector as named under `/sys/class/drm/`, such as `HDMI-A-1`
  or `DP-2` (default: the first connected).
- `-D`, `--detached`: start without opening the DRM, VAAPI and ALSA hardware, for hosts that give
  the display to another application at boot. It is opened when VDR first makes the plugin its
  primary device after startup, or on SVDRP `PLUG vaapivideo ATTA`.
- `-d DEV`, `--drm=DEV`: DRM device `/dev/dri/cardN` (default: auto-detect); name it where there are
  several GPUs.
- `-m DIR`, `--media-dir=DIR`: start folder of the mediaplayer's file browser (default `/`); deletes
  stay inside it.
- `-r WxH@R`, `--resolution=WxH@R`: the **default** mode (default `1920x1080@50`), at most 3840×2160
  and 23–240 Hz. It is set at startup, serves as the fallback of
  [display mode switching](#display-mode-switching), and returns when playback ends. The rate is
  whole Hz: `@60` takes 60.000 where the display offers it, else 59.94. If the connector does not
  offer the mode, the display's preferred mode is used. Interlaced modes are never chosen.
- `-t`, `--trace`: log the A/V-sync and stream-start diagnostics; needs `vdr -l 3`, see
  [Troubleshooting](#troubleshooting).

### Setup menu

    Setup → Plugins → vaapivideo

Defaults are in **bold**.

**[Audio](#audio-settings)**

- `Passthrough`: **auto** / on / off. Forward compressed audio as IEC61937.
- `PCM channels`: **auto** / stereo / multichannel. Channel layout of decoded audio.
- `PCM latency (ms)`: −200 … 200 (**0**). A/V offset with decoded audio.
- `Passthrough latency (ms)`: −200 … 200 (**0**). A/V offset with passthrough.

**[Video](#post-processing)**, where `(HW)` runs on the GPU and `(SW)` on the CPU

- `Deinterlacing`: **auto** / adaptive (HW) / weave (HW) / bob (HW) / bwdif (SW) / w3fdif (SW).
- `Denoising`: **auto** / off / light (SW) / medium (SW) / on (HW).
  - `Strength`: 1 … 64 (**4**). Listed only while `Denoising` is `on (HW)`.
- `Debanding`: **off** / on (SW). Dithers away the steps of gradients in 8 bits.
- `Scaling`: **auto** / fast (HW) / lanczos (SW) / bilinear (SW).
- `Sharpening`: **auto** / off / light (SW) / medium (SW) / on (HW).
  - `Strength`: 1 … 64 (**20**). Listed only while `Sharpening` is `on (HW)`.
- `HDR`: **auto** / on / off. HDR10 and HLG output, see [HDR](#hdr).
- `10-bit output`: **off** / auto. 10-bit SDR output where the display carries it.

**[Display mode](#display-mode-switching)**

- `Match refresh rate`: **off** / on. Follow the frame rate of the source.
- `Match resolution`: **off** / on. Follow the coded size of the source.
- `Min. resolution`: 576p / **720p** / 1080p / 2160p. Lowest resolution to switch to.
- `Max. refresh rate`: 50 / **60** / 100 / 120 Hz / unlimited. Limit for multiples of the source
  rate.
- `Switch for live TV`, `Switch for recordings`, `Switch for mediaplayer`: **off** / on. What the
  two matching options apply to.

**[Zoom](#manual-zoom)**

- `Level N (‰)`: 0 … 499 (**344 / 125 / 0 / 0 / 0**). Zoom-in factor of level N (1–5) in tenths of a
  percent (`344` = +34.4%); 0 disables it.

**[Picture in picture](#picture-in-picture)**

- `Size (%)`: 15 … 50 (**25**). Width and height of the window in percent of the screen.
- `Position`: top left / **top right** / bottom right / bottom left. Corner in which it opens.
- `Margin (%)`: 0 … 10 (**1**). Distance to the edges in percent of the screen's width, the same on
  all sides.
- `Opacity (%)`: 10 … 100 (**100**). Below 100 the main picture shines through. Needs a VAAPI driver
  that blends with a global alpha (Intel iHD, Mesa from 26.2); others show the window opaque.

**[Ambient light](#ambient-light)**

- `Hyperion`: **off** / on. Send the video to a Hyperion.ng server.
  - `Server`: `host[:port]` (**localhost:19400**). IPv6 in brackets; listed only while `Hyperion` is
    on.
  - `Status`: what the plugin does there, or why it fails.

**General**

- `Black on channel switch`: **off** / on. Show black instead of the previous channel's last frame.
- `Quick action`: **off** / Zoom / Mediaplayer / Audio passthrough / Ambient light / Picture in
  picture. Hide the main-menu entry and let `@vaapivideo` run this action directly, see
  [Manual zoom](#manual-zoom).

### Audio settings

**`Passthrough`** decides which codecs are forwarded as IEC61937; all other audio is decoded to PCM.
A change applies at once, with a short audio gap while the output reopens.

- **auto** (default): those the HDMI sink lists in its ELD, read at startup and, while it is
  unreadable (AVR asleep, TV off), again on the next codec change. Passthrough and multichannel then
  start without a VDR restart.
- **on**: all that FFmpeg's `spdif` muxer frames (AC-3, E-AC-3, TrueHD, DTS; AC-4 and MPEG-H 3D once
  it does), whatever the ELD says, for example when a TV's EDID masks the decoders of the AVR behind
  it. Make sure the device decodes the codec: ALSA cannot detect that it does not, you simply hear
  nothing.
- **off**: none, so VDR's volume control always applies (a bitstream bypasses it).

The third line of the plugin menu, or one key (see [Manual zoom](#manual-zoom)), toggles between
`off`, for the TV speakers, and the mode it was switched off from (`auto` if VDR started with
`off`), for the AVR. The toggle is not saved unless the setup page is confirmed while toggled.

Passthrough sets the IEC 60958-3 "non-audio" bit (AES0 bit 1), which announces a bitstream to the
sink, and clears it on every close, as HDMI codecs keep it across `snd_pcm_close()`. The control is
looked up for the output at startup: HDA cards expose one `IEC958 Playback Default` per digital
converter on `iface=MIXER`, indexed in PCM-device order, so `hw:0,3` (the first HDMI pin) uses
index 0. The log names the control and every change of the bit:

    found the IEC958 control on 'hw:0' -- iface=MIXER device=0 index=0
    switched the IEC958 status of 'hw:0' to non-audio -- aes0=0x06 previous=0x04

Every device open writes the bit again, as an AVR power cycle or a hotplug can let the kernel's
cached value drift from the link; only a change is logged. `no IEC958 control for …` means that the
card has none (as an ALSA `default`/dmix device) and the bit is left alone. Passthrough then still
works on sinks that go by the IEC61937 preamble.

TrueHD and DTS-HD Master Audio need more: the kernel enables their 8-channel high-bitrate carrier
(192 kHz, 176.4 kHz for the 44.1 kHz family) only for a non-audio stream, else it plays as
full-scale noise. Without a control for this very output, on a device that rewrites the bit (the
`hdmi:` alias) and on one that cannot take the carrier unconverted (`default`), TrueHD is therefore
decoded to PCM and DTS-HD sends its core.

DTS-HD from a media file goes out whole only to a sink whose ELD lists it, in `on` mode too: Master
Audio on the 8-channel carrier, High Resolution on a stereo 192 kHz one. Any other sink, a live DTS
stream (it carries no profile) and a device that refuses the carrier get the DTS core, which every
DTS decoder plays. DTS Express and other streams without a core are decoded to PCM.

**`PCM channels`** applies to audio decoded to PCM:

- **auto** (default): native multichannel up to the PCM channel count in the sink's ELD, stereo
  without a readable ELD.
- **stereo**: always downmix to 2.0.
- **multichannel**: native multichannel even without a readable ELD, for sinks known to handle it.

The output follows the layout of the stream, also when a broadcast switches it; stereo stays stereo.
The right speaker order needs a direct `hw:`/`plughw:` device.

Decoded PCM goes out as 32-bit samples when the sink takes more than 16 bits: its ELD lists 20- or
24-bit LPCM for the output channel count, or a device without ELD (analog, USB) accepts 32-bit
samples unconverted. 24-bit FLAC and WAV then reach the sink unrounded, and float decoders (AAC,
AC-3) and the volume control keep their precision. Other sinks get 16 bits, as does an HDMI sink
until the next stream change after its ELD became readable. The log names the format:
`opened 'hw:0,3' -- PCM 44100Hz 2ch S32_LE`.

**Latency** has two settings, as a receiver that decodes a bitstream adds another delay than the PCM
path. Adjust them only if an offset remains after the sync has settled;
[AVSYNC.md](AVSYNC.md#steady-state-offset) explains the sign.

### Post-processing

By default the GPU deinterlaces and scales on the zero-copy VAAPI VPP path, without denoising,
debanding or sharpening. The label of each choice says where it runs: `auto`, `off` and `(HW)` stay
on the GPU; `(SW)` moves the frame to system memory once, runs the software filters there, and
uploads the result for the GPU to finish. As there is only this one round trip, the pipeline order
decides what moves along: the deinterlacer of interlaced input (`bwdif` unless `w3fdif` is picked)
and, with software sharpening, the scaler. Decoding is never affected, and HDR, UHD, trick play and
still pictures bypass the software block. Slow motion continues the paused stream with its filters,
as a rebuild would lose the pictures the deinterlacer still holds.

- **Deinterlacing**: `auto` picks the best mode the driver offers (motion-compensated where
  present), `adaptive`, `weave` and `bob` a specific VAAPI mode, clamped to what the driver offers;
  `bob` is the fastest. `bwdif` is the quality choice where the hardware deinterlacer is weak
  (notably AMD/Mesa, which leaves visible combing), `w3fdif` the lighter one for slower CPUs.
- **Denoising**: `auto` and `off` leave the picture alone, as denoising removes the grain that hides
  the steps of 8-bit gradients, and dark scenes then band. For very noisy sources, `on (HW)` runs
  the GPU denoiser at the `Strength` below it, `light` and `medium` a `hqdn3d` preset.
- **Debanding**: `on (SW)` smooths and dithers the visible steps that encoders leave in 8-bit
  gradients (skies, sunsets, dark fades), which helps on an 8-bit display too. The software filter
  `gradfun` does this before the scaler, which then interpolates the dither instead of enlarging the
  steps, and only on 8-bit SD and HD sources (also when upscaled to 4K). A 10-bit SD or HD source on
  8-bit output is dithered instead, as the GPU would cut the low bits off and add such steps itself.
- **Scaling**: `auto`, the GPU scaler in high quality, is almost always right; the others are for
  GPUs whose scaler is suspect, `lanczos` for quality and `bilinear` for speed. A 4K source always
  gets the fast GPU scaler, as 4K decoding already loads the GPU.
- **Sharpening**: `auto` and `off` leave the picture alone, as sharpening puts dark rims around
  edges, lifts compression noise, and at native resolution only loses detail. For a crisper look,
  `on (HW)` runs the GPU sharpener at the `Strength` below it, `light` and `medium` an `unsharp`
  preset.
- **10-bit output**: `auto` outputs SDR in 10 bits and allows the link 10 bpc where the video plane,
  the connector and the sink's EDID support it in the current mode. That keeps the in-between levels
  of scaling and debanding, which 8 bits would round back onto the steps of the source; it cannot
  remove steps the source already has. The frames are P010, or 10-bit RGB where the video plane has
  no P010 (Intel before Gemini Lake), which costs the GPU some more work.

The hardware denoiser and sharpener need a driver that offers them (startup log line
`VPP -- denoise=… sharpen=…`) and leave UHD alone, where decoding and scaling already load the GPU.
Hardware denoising also pauses while scaling runs in software: its place in front of the scaler is
then inside the software block.

The software block runs at field rate (1080i25 becomes 50 fps). If a low-power CPU drops frames, use
`w3fdif`, do without software denoising and sharpening, or return to the hardware path. Changes
apply to live playback on leaving the setup menu.

`10-bit output` is about SDR only: HDR always asks for 10 bits. Whether the cable has room for them
depends on the display mode, see [HDMI bandwidth](#hdmi-bandwidth). Without that room the setting
still pays off on AMD GPUs, which dither down to 8 bits; Intel GPUs do not, so SDR stays at 8 bits
there. SDR stream changes keep the link depth.

### Display mode switching

By default the plugin sets the `--resolution` mode at startup and keeps it. **All five switches of
this group are off**: two decide *what* is matched, three *when*, and at least one of each must be
on (except for a file that declares 3D, see [3D](#3d)).

- **Match refresh rate** picks the highest integer multiple of the source frame rate up to
  `Max. refresh rate` (the source's own rate is always allowed): 25p → 50 Hz, 24p → 24 or 48 Hz,
  29.97p → 59.94 Hz. Interlaced sources count with their field rate (1080i25 → 50 Hz). This removes
  frame-rate resampling, such as the judder of 24p at 50 Hz. The rates come from the mode timings,
  so 59.94 and 60.000 differ; without an exact multiple, a tolerance of 0.5% lets 59.94 content
  settle on a 60 Hz-only panel.
- **Match resolution** picks the smallest mode that covers the stream's coded size, but none below
  `Min. resolution`. The TV then does the upscaling, usually better, and the GPU saves memory
  bandwidth. `Min. resolution` at the panel's native height pins the resolution and leaves refresh
  matching free. Interlaced and off-aspect modes and CEA pixel-repetition rasters (1440×576,
  2880×576) are left out. Anamorphic SD modes (720×576 flagged 16:9), listed as
  `(anamorphic 64:45)`, are compensated: the picture is fitted for the non-square pixels, the OSD
  stays aligned, and `GRAB` screenshots are widened to square pixels.

The mediaplayer switches **before** it plays a file; music and pictures return to the default mode.
Live TV and recordings switch once the stream's timing has been stable for 1.5 s, at most once per
3 s, so zapping switches only for the channel you stay on. Trick play never switches. The default
mode returns when mode switching no longer applies to what is playing, and 5 s after playback ends
in something without video (radio, a scrambled channel).

A mode change re-trains the HDMI link: the panel goes black for half a second to a second, HDMI
audio pauses, and the OSD re-lays itself out within about a second. The audio output is not
reconfigured until the link is back: on Intel graphics, a TrueHD or DTS-HD Master Audio stream set
up in that pause leaves HDMI audio silent until the sound driver re-initializes.

Intel HDMI audio can also get stuck after a TrueHD or DTS-HD stop, which no setting shows: the
receiver gets every bitstream as silent PCM, while plain PCM still plays. Only powering the sound
card down clears it, which never happens while the display is on. So at VDR start and on `ATTA` the
plugin switches the display off and waits, about a second, until the card is idle before it opens
the audio output. A VDR restart, or `DETA` and `ATTA`, therefore recovers.

> **Caution:** a **resolution** change resizes the OSD mid-session, which some skins never had to
> handle; `Match refresh rate` alone avoids that. An AVR locked onto a bitstream may briefly drop
> out of passthrough when the link re-trains.

`svdrpsend PLUG vaapivideo MODE` shows the usable modes with their exact rates, the active and the
default mode, and the choice for the current stream.

### Manual zoom

Five zoom levels magnify the picture to crop black bars that are part of the broadcast. Each is a
zoom-in factor in tenths of a percent, at most +49.9%; the aspect is kept, and the overflow is
cropped equally off all sides. By default level 1 (+34.4%) fills a 16:9 screen with 2.39:1 scope,
level 2 (+12.5%) with 2.00:1, and levels 3–5 are off.

Cycling steps Off → 1 → 2 → 3 → 4 → 5 → Off and skips levels set to 0. The zoom resets to Off on
every content change and is never saved.

- **Mediaplayer replay**: the **Blue** key cycles the zoom.
- **Live TV**: VDR passes no live-TV keys to output plugins, so the plugin's main-menu entry
  (`@vaapivideo`) opens a short menu: **Zoom**, **Mediaplayer**, **Audio passthrough**, while
  `Hyperion` is on **Ambient light**, and **Picture in picture**, also on the **Blue** key.
  Follow-up keys in `keymacros.conf` make one-key actions:

      Blue      @vaapivideo Ok                  # cycle zoom, menu closes itself
      Yellow    @vaapivideo Down Ok             # open the mediaplayer browser
      User3     @vaapivideo Down Down Ok        # toggle audio passthrough
      User4     @vaapivideo Down Down Down Ok   # pick the ambient light
      User5     @vaapivideo Blue 1              # picture in picture on/off

  **Quick action** in the setup removes the menu entry and makes `@vaapivideo` run one of these
  actions directly (`Blue @vaapivideo`). As VDR gives a plugin only one such hook, the others lose
  their key macro; zoom stays on SVDRP `ZOOM` and on `Blue` in the mediaplayer, the ambient light on
  SVDRP `AMBI`, picture in picture on SVDRP `PIP`.

- **Scripting**: `svdrpsend PLUG vaapivideo ZOOM [next|0-5]`.


## Mediaplayer

An integrated player for video, music and pictures from local files and folders, URLs of any
protocol FFmpeg was built with (http(s), ftp, udp, rtp, rtsp, rtmp, srt, ...) and m3u/m3u8
playlists. It shares the decoder, filter and display path with live TV, so HDR, deinterlacing and
audio passthrough work alike.

### Starting playback

- **Main menu → VAAPI Video → Mediaplayer** opens the file browser described below.
- **SVDRP**: `PLUG vaapivideo PLAY <path|URL>` takes a file, a folder, a playlist or any URL FFmpeg
  can open. A path is taken literally: a space is a space, not `%20`. A folder plays its songs, else
  its videos, else its pictures, sorted by name and without subfolders. What cannot play is refused
  with the cause.
- **Other plugins** start and steer it through `Mediaplayer-Control-v1.0`, see
  [Mediaplayer remote control](#mediaplayer-remote-control).
- **Remote key**: bind `@vaapivideo Down Ok`, or `@vaapivideo` with **Quick action** set to
  `Mediaplayer`, see [Manual zoom](#manual-zoom).

The file browser starts in `--media-dir`; `..` and `Back` climb above it, `Stop` leaves it. It lists
folders, video (`.mp4 .mkv .avi .mov .ts .m4v .webm .mpg .mpeg .mxf .h265`), music (`.mp3 .flac .ogg
.oga .opus .m4a .m4b .aac .ac3 .eac3 .dts .wav .aif .aiff .wma .mka .ape .wv .mpc`), pictures (`.jpg
.jpeg .jfif .png .webp .bmp .gif .tif .tiff .heic .heif`, plus `.avif` and `.jxl` when FFmpeg has a
software decoder for them) and `.m3u/.m3u8`, but no hidden (dot) entries. The extension only decides
the listing: FFmpeg recognizes the content, so a `.h265` that holds H.264 or MPEG-TS plays too. A
raw stream has no timestamps and plays at the frame rate its headers declare, else at 25 fps.

- `OK` enters a folder and plays a video or a playlist. On a song or a picture it plays the folder's
  files of that kind, starting at the one under the cursor.
- `Green` plays a video, song or playlist from the beginning instead of its bookmark, as in VDR's
  recordings menu.
- `Yellow` deletes the file, playlist or folder under the cursor after a confirmation; a folder goes
  with everything in it, hidden files included, in the background. Nothing outside `--media-dir` is
  deleted, and no folder while that is `/`, as the whole system would be in reach. Symlinks are
  removed, never followed, and a delete stops at a mount point.
- `Blue` lists the resume bookmarks (position, file, folder relative to `--media-dir`). `OK` there
  opens the folder of a file the browser lists, with the cursor on the file; a second `OK` resumes
  it.

### Replay controls

| Key                   | Action                                                                |
|-----------------------|-----------------------------------------------------------------------|
| `OK`                  | Toggle the replay bar                                                 |
| `Play` / `Up`         | Resume normal playback (from pause or trick play)                     |
| `Pause` / `Down`      | Toggle pause; exits trick play into pause                             |
| `PlayPause`           | Toggle pause; exits fast trick play into play, slow motion into pause |
| `FastFwd` / `FastRew` | Trick play (see below)                                                |
| `Left` / `Right`      | Seek −/+ 10 s (exits trick play first)                                |
| `Green` / `Yellow`    | Seek −/+ 60 s (exits trick play first)                                |
| `Blue`                | Cycle the manual zoom                                                 |
| `Audio`               | Audio-track menu                                                      |
| `Subtitles`           | Subtitle-track menu                                                   |
| `Info`                | File information: container, streams, tags                            |
| `Prev` / `Next`       | Jump to the start / end, or to another entry (see below)              |
| `Back` / `Stop`       | Return to the file browser                                            |

`Prev` in the first 3 s of an entry goes to the previous one. `Next` lands a second before the end,
so the file plays out into the next entry; on a live stream or a song it skips there at once. Rapid
seek presses add up (`Right` three times = +30 s), also after a jump (`Prev`, `Right` = 0:10). A
seek is exact, not bound to keyframes. `7` and `9` work as `Prev` and `Next`, also for pictures.

### Trick play

`FastFwd` / `FastRew` work as in VDR's dvbplayer. From normal play they step through keyframes at
×2/×4/×8: each press raises the speed, shown in the replay bar as `1>>` … `3>>` / `<<1` … `<<3`.
From pause they enter slow motion in either direction (`1|>` / `<|1`) at ½/¼/⅛ of real time, which
resumes at the shown position. Slow rewind shows keyframes only, so at ⅛ each picture stays for
seconds.

With `Setup → Replay → Multi speed mode` on, the opposite key winds a mode back down through normal
play or pause. With it off each mode has one speed: a held key scans until its release, and the
opposite key restarts the scan in the new direction.

Rewind steps back through the container's keyframes, as there is no VDR index file, so its
smoothness depends on the keyframe interval; at the start of the file normal playback resumes. All
trick modes run without audio and subtitles. A live stream has no known length to seek in and offers
slow motion forward only.

### Music

A music file plays over its cover: the picture embedded in the file (ID3, FLAC, MP4, Ogg, Matroska
and WMA; the front cover when there are several), else `cover`, `folder` or `front` (`.jpg`, `.png`,
…) from its folder. Title, artist, album and the position in the playlist stand below it, or alone
without a cover. The replay title is `Artist - Title` from the file's tags. The display returns to
its default mode, as there is no frame rate to match, and the trick-play keys do nothing.

### Pictures

Pictures are decoded in software, so every format FFmpeg reads works the same: JPEG, PNG, WebP, BMP,
GIF (first frame), TIFF, HEIC/HEIF, AVIF and JPEG XL. HEIF and AVIF tiles, as cameras write them,
are put back together at the file's bit depth. Each picture is converted once into a master of at
most 3840×2160, so a mode change only repaints it. Like music, pictures show in the default display
mode.

- **Upright**: the EXIF orientation (all eight cases) is applied.
- **Correct colors**: tagged pictures keep their matrix and range, a wider gamut (Display P3) is
  converted to BT.709, and untagged YUV is read as BT.601 full range, as JPEG and WebP define it.
  Transparency is composited over black; CMYK, 16-bit and grayscale pictures convert too.
- **HDR**: a PQ or HLG picture (AVIF, JPEG XL, PNG with cICP) goes out as HDR where the `HDR`
  setting would allow it for video. Otherwise it is tone mapped: diffuse white (203 nits) stays near
  white, and highlights are rolled off up to the picture's own measured peak instead of clipping.
  HDR pictures and the gamut conversion need FFmpeg's `zscale` filter (built with libzimg).

| Key                           | Action                                 |
|-------------------------------|----------------------------------------|
| `Left`/`Right`, `Prev`/`Next` | Previous / next picture                |
| `Play` / `Up`                 | Start the slideshow (5 s per picture)  |
| `Pause` / `Down`              | Stop the slideshow                     |
| `OK`                          | Toggle the replay bar (picture n of N) |
| `Back` / `Stop`               | Return to the file browser             |

### Tracks and subtitles

The **Audio** key opens VDR's track menu for files with several audio tracks, listed by codec,
layout and language (`ac3 5.1 (eng)`). The initial track follows VDR's audio-language preference,
and compressed formats still pass through as IEC61937. If an audio codec cannot be opened, the file
plays without sound.

The **Subtitles** key opens VDR's menu of the embedded text subtitles (SubRip, ASS/SSA, mov_text)
and bitmap subtitles (DVB, Blu-ray PGS, DVD VobSub). They are rendered on the OSD with VDR's
subtitle transparency and offset settings.

### Playlists and resume

Playlists are plain or extended m3u/m3u8: `#EXTINF` titles are honored, and relative paths resolve
against the playlist's directory. A URL goes to libavformat first, which plays HLS manifests itself;
only what it refuses is read as a plain playlist (an internet radio's `.m3u`), its relative rows
resolved against that URL.

When an HTTP server hangs up, as many do during a long pause, the player connects again and goes on
from the same spot, provided that the server supports byte ranges.

An entry that cannot be opened or decoded is skipped, and one that breaks off (a lost connection)
ends there; the log names each with its cause. The cause also shows on screen when nothing could be
played or the last entry broke off.

A URL can hold a user name and password. The log, other plugins and the default title therefore get
only its protocol, host and file name, such as `http://example.com/.../film.mkv`.

The player keeps resume bookmarks for the five most recently stopped files in `setup.conf`:

- Starting such a file again, from the browser or SVDRP `PLAY`, resumes at its saved position.
- A file played to the end or skipped gives up its bookmark, so the slots go to files with something
  left to watch, and an album usually takes one. A file that breaks off resumes from there.
- A playlist or a folder resumes in the most recently stopped of its entries.
- A song played on its own starts over, unless it lasts 20 minutes or more (an audiobook, a long
  mix).
- A bookmark belongs to the file and is shared by every playlist and symlink that names it.
- URLs, unseekable streams and pictures always start from the beginning.

The browser's status line shows the saved position of the file under the cursor. When it opens, the
browser drops the bookmarks of deleted or renamed files, but not of files on offline media (an
unmounted disk), and puts the cursor on the last-played file. It reopens after playback, so `Stop`,
`Yellow`, `OK` deletes a watched file.

### Frame-rate handling

Where the source's frame rate differs from the display's refresh rate, frames are duplicated or
dropped to keep real-time speed, without motion interpolation; rates within 0.2% count as matched.
[Display mode switching](#display-mode-switching) moves the display to the source's cadence instead.


## DVD plugin

The [dvd plugin](https://github.com/vdr-projects/vdr-plugin-dvd) 1.0.2 plays through this device:
menus and their buttons, still frames, DVD subtitles, and AC-3, DTS, LPCM and MPEG audio. It hands
the audio over undecoded, so AC-3 and DTS can be passed through like any Dolby track. VDR's own
decoder draws the subpictures on the OSD, timed against the frame on screen, as the packets being
read run over a second ahead of it.

- Subtitles the disc switches on by itself need the dvd plugin's setting *Display subtitles*
  (default off). Forced subtitles and a track chosen with key 2, VDR's subtitle menu or the disc's
  menu show regardless.
- Before VDR 2.8.3, leave *Use Dolby Digital* on in VDR's DVB setup: with it off, VDR drops the AC-3
  and DTS packets before they reach the device.
- A 4:3 title after a 16:9 menu keeps its shape: FFmpeg would keep the pan&scan display size of such
  menus for every later sequence that names none, so the decoder spells out the default there.
- The dvd plugin clears the device at the first audio packet of a replay, usually halfway through
  the first picture. The decoder keeps that picture if the stream continues it, else the first half
  second would be missing.


## ZapCache plugin

With the [zapcache plugin](https://github.com/rellla/vdr-plugin-zapcache) loaded, a live switch to a
channel it tunes ahead starts with the packets it has buffered since the last I-frame, so the
picture does not wait for the next one. There is nothing to configure.


## HDR

HDR10 and HLG streams of any codec are recognized by the color metadata of the decoded frames
(BT.2020 primaries, PQ or HLG transfer, at least 10 bits). With passthrough the whole chain switches
together: the filter graph emits 10-bit P010, the video plane scans out BT.2020, and the connector
carries the stream's HDR metadata to the sink. Both follow a change within the stream. SDR streams
stay in BT.709. Every transition is atomic, so no stale HDR signaling stays on the link.

**`HDR`** in the setup menu:

- **auto** (default): only when stream, GPU and display all support it, including the stream's EOTF
  in the sink's EDID. A connection with 8 bits is no obstacle.
- **on**: skip the check of the sink's EDID, for sinks with wrong data; combinations that would
  leave the screen black are still refused.
- **off**: always use the SDR path.

HDR video on the SDR path is **not** tone mapped and shows clipped highlights and washed-out colors,
hence the default `auto`. [Pictures](#pictures) are tone mapped, as a still can measure its own
peak, which a stream cannot know in advance. VP9 HDR needs the color tags of the container
(Matroska/WebM); an untagged HDR file cannot be told from SDR and plays as SDR.

### 8-bit and 10-bit displays

**HDR also works with 8 bits**, as HDR and bit depth are two different things:

- **HDR** is how bright and how colorful the picture can get: the PQ or HLG curve, the BT.2020
  colors, and the metadata that switches the display to its HDR mode. The plugin sends all of it
  with 8 and with 10 bits alike.
- **Bit depth** is how finely that range is divided: 256 steps per color with 8 bits, 1024 with 10.
  Too few steps show as bands in smooth gradients such as a sky, but never cost brightness or color.

An HDR stream has at least 10 bits, and the plugin decodes, scales and outputs it with 10; only the
connection to the display may carry 8. AMD GPUs then dither, which hides the bands; Intel GPUs do
not, so bands can show. How many bits the panel itself has does not matter here: an HDR display with
an 8-bit panel takes both signals and converts them itself.

### HDMI bandwidth

Whether 10 bits fit through the cable depends on the display mode and the color format. The TMDS
clock each combination needs, where HDMI 1.4 ends at 340 MHz and HDMI 2.0 at 600 MHz (18 Gbit/s;
it defines 4:2:0 for 4K 50/60 Hz only):

| Display mode   | 8-bit RGB | 10-bit RGB       | 10-bit YCbCr 4:2:0 |
|----------------|-----------|------------------|--------------------|
| 1080p 50/60 Hz | 149 MHz   | 186 MHz          | –                  |
| 4K 24/25/30 Hz | 297 MHz   | 371 MHz          | –                  |
| 4K 50/60 Hz    | 594 MHz   | 743 MHz, no room | 371 MHz            |

- **HDMI 2.0** has room for 10-bit RGB in every mode but 4K 50/60 Hz, the mode of UHD channels.
  There the plugin sends YCbCr 4:2:0, which halves the color resolution (visible only on colored
  menu text). That needs a display that takes it and a driver with the `color format` property (AMD,
  kernel 7.3+). Everywhere else 4K 50/60 Hz runs with 8 bits, in HDR too. YCbCr 4:2:2 is no way out:
  `i915` does not offer it, and `amdgpu` refuses it or falls back to 8 bits.
- **Intel over HDMI 2.0** has no such property and sends 4:2:0 only where the display takes no RGB.
  An EDID that lists 4K 50/60 Hz that way, loaded with the kernel option `drm.edid_firmware`, gets
  these modes to 10 bits. The script `edid420.py` writes it, and its header lists the steps. Then
  `10-bit output` belongs on `auto`: with `off`, SDR goes out in 4:2:0 with 8 bits, which shows more
  bands than RGB.
- **Older Intel GPUs** (up to Comet Lake and Gemini Lake) have no 10 bits on a native HDMI port,
  only 8 or 12, so there the plugin asks for 12. That takes 1.5 times the 8-bit clock: 223 MHz in
  1080p 50/60 Hz, 446 MHz in 4K 24/25/30 Hz. Only Gemini Lake has room for the latter, and of these
  GPUs only it can show HDR; the others have 10-bit output for SDR only.
- **A film with 24 frames** gets its 10 bits over HDMI 2.0 once `Match refresh rate` switches the
  display to 24 Hz.
- **HDMI 2.1** has room for 10-bit RGB even at 4K 120 Hz, but only with its new transmission mode
  FRL (up to 48 Gbit/s). The name alone does not promise it: displays may leave FRL out, `amdgpu`
  keeps it switched off by default, and no driver tells whether the link runs it. So the plugin
  goes by the TMDS clock the display states, which is 600 MHz at most.

For each display mode the log says whether 10 bits are possible or what prevents them, and how many
bits SDR asks for (`10-bit link at …`). `vaapivideo-probe` lists the modes with room for 10 bits;
run as root it shows the depth the link really runs at.

### Dolby Vision

Dolby Vision is **not decoded**: no VAAPI driver exposes a DV entry point, and FFmpeg decodes only
the HEVC base layer. The result depends on the base layer's cross-compatibility, which the plugin
logs when the file opens:

| DV profile | Base layer compatibility | Result                               |
|------------|--------------------------|--------------------------------------|
| 8.1        | HDR10                    | Plays as HDR10 (no dynamic metadata) |
| 8.2        | SDR                      | Plays as SDR                         |
| 8.4        | HLG                      | Plays as HLG                         |
| 7          | HDR10                    | Base layer plays as HDR10            |
| 4          | SDR                      | Base layer plays as SDR              |
| 5          | none                     | Wrong colors (IPT-PQ base layer)     |

### Dynamic HDR

DVB broadcasts carry dynamic HDR as HDR10+, SL-HDR2 or Dolby Vision. The kernel's
`HDR_OUTPUT_METADATA` property takes only the static HDR10 metadata, so the plugin sends the PQ or
HLG base layer and the sink applies its own tone mapping.

`vaapivideo-probe` reports what the sink advertises for each system, read from the EDID's CTA-861
HDR Dynamic Metadata block (HDR10+, SL-HDR1/2/3, ST 2094-10) and the Dolby vendor block. The Dolby
line shows the layout version of that block (0–2), an EDID format revision; Dolby Vision 2 has no
published EDID signaling and cannot be detected.


## 3D

A mediaplayer file that declares side-by-side or top/bottom 3D (Matroska `StereoMode`, MP4 `st3d`)
gets the HDMI 3D variant of its output mode, whether mode matching is on or off. The TV then
switches by itself, and Stop returns to 2D. The plugin never guesses from the file name or the
picture; that is left to the TV's own detection.

- **Displays**: the kernel offers 3D variants only on a native HDMI port of an Intel GPU (`amdgpu`
  has none, nor do DisplayPort and LSPCON) to a sink that announces 3D, and only for the timings
  HDMI 1.4 defines. TVs typically take top/bottom at 1080p50/60 but side-by-side only at 1080p24.
  Without a variant the file plays as encoded.
- **Picture**: the frame stays packed; a full-resolution pair (side-by-side 2.5:1 or wider,
  top/bottom narrower than 1.5:1) is scaled to fit the screen. The OSD is not drawn per eye.
- **Not supported**: MV-HEVC plays its base view in 2D, as FFmpeg decodes the second view only in
  software and as a separate frame. For H.264 MVC FFmpeg has no decoder.


## Picture in picture

A second live channel runs in a corner of the screen, without sound: park a channel during the
commercials, zap on, and swap back when they are over. The window stays open over live TV,
recordings, the mediaplayer and radio.

**Picture in picture** in the plugin's menu, or the quick action of that name, opens this menu. Each
line has a digit and closes the menu, so a key macro such as `@vaapivideo Blue 2` runs it directly
(`@vaapivideo 2` with the quick action). SVDRP `PIP` does the same.

| Digit | Line                       | Action                                                      |
|-------|----------------------------|-------------------------------------------------------------|
| `1`   | Picture in picture: …      | Open the window with the current channel, or close it       |
| `2`   | Swap with the main picture | Exchange the two channels; not during a replay              |
| `3`   | Next channel               | Step the window's channel; a closed window opens with the   |
|       |                            | channel after the main one                                  |
| `4`   | Previous channel           | The same backwards                                          |
| `5`   | Next corner                | Move the window clockwise; not saved                        |
| `6`   | Switch to this channel     | Make it the main one and close the window; ends a replay    |

Stepping skips channels without video or a free tuner.

- **Tuner.** The window needs a tuner of its own, unless its channel shares the transponder with
  another one in use; for an encrypted channel the CAM must be able to decrypt both. It has a lower
  priority than live TV and recordings: when one of them needs the tuner, the window closes with a
  message. It also closes when no picture comes within 15 s.
- **Picture.** The window is drawn into the main picture by the GPU, so it needs no further display
  plane, and screenshots and the ambient light include it. The main picture comes first: the display
  mode follows only it, and the window skips pictures if its frame rate is higher than the
  display's. It is deinterlaced, but not denoised or sharpened.
- **HDR.** Over an HDR10 or HLG picture the window is converted to its brightness and colors on the
  CPU. That needs FFmpeg's `zscale` filter (built with libzimg); without it, the window is hidden. A
  channel of the same HDR kind needs no conversion. Any other HDR channel is treated as SDR and
  looks paler: tone mapping it on the CPU would keep several cores busy.
- **Hidden** while a skin scales the main picture, as in some menus, and in the HDMI 3D modes.


## Ambient light

With `Hyperion` on, the plugin sends the video on screen to a
[Hyperion.ng](https://hyperion-project.org) server, which drives the LEDs behind the TV. The picture
is tapped inside the plugin, so live TV, recordings, the mediaplayer and the dvd plugin work without
a grabber, and the OSD stays out.

- **Server.** `Server` names Hyperion's FlatBuffers server (`host[:port]`, port 19400 by
  default, IPv6 in brackets with an optional `%zone`), which speaks TCP only. A malformed entry
  keeps the setup page open, so Hyperion is not switched on with the server used before. The plugin
  registers as `VDR` with priority 150, inside the FlatBuffers range 100–199; in Hyperion a lower
  number wins.
- **Picture.** 256×144 RGB24 at 25 Hz, the rate at which Hyperion's smoothing updates the LEDs. That
  is about 22 Mbit/s, so connect a Hyperion on another box by wire rather than 2.4 GHz WLAN.
  Hyperion snaps LED areas and black borders to whole pixels: at 128×72 the edge LEDs of a
  letterboxed film were up to two rows off, and the color error was twice as high. The GPU scales to
  512×288 and the CPU averages each 2×2 square, as scaling straight down (7 to 15 times) aliases and
  makes the LEDs flicker on fine detail such as foliage. NV12 would halve the color detail, and
  Hyperion converts it with the BT.601 matrix, which shifts BT.709 and BT.2020 colors.
- **HDR.** PQ is mapped to SDR against the 203 cd/m² reference of BT.2408: linear up to 75% of it,
  then rolled off softly to keep detail in highlights; the reference itself ends up near 96% of full
  brightness. HLG passes as it is. The BT.2020 primaries are not converted, so HDR colors are a
  little less saturated on the LEDs.
- **Idle.** A paused or still picture is repeated twice a second, without GPU work, so that Hyperion
  keeps the connection. After three seconds without a current picture (radio, stop, a mode change,
  failing captures, but not a zap) the plugin closes the connection, which hands the LEDs back to
  Hyperion's other sources. An unreachable server is retried every 3 s and logged once.
- **Effects.** **Ambient light** in the plugin's menu, the quick action of that name or SVDRP `AMBI`
  picks what the LEDs show: the video, nothing, or one of Hyperion's effects. The effect runs at
  priority 150, too, and is started over JSON-RPC on the web server port 8090 of the same host:
  Hyperion needs its effect engine and must allow API access from the local network without a token
  (its default). The pick lasts until VDR stops, and VDR starts with the video. `DETA` or stopping
  VDR clears the effect; `ATTA` or a restart of Hyperion starts it again. **Off** leaves the LEDs to
  Hyperion's own sources or its background effect.
- **Test pattern.** The same menu shows a test pattern on the whole screen and the LEDs at once.
  *Colors* (red, green, blue, white) reveals a wrong color order, *Edges* (top red, right green,
  bottom blue, left yellow) a side mixed up. *Position* moves a white block clockwise along the
  edge; if other LEDs than those beside it light up, the start, direction or count per side of the
  LED layout is wrong. *Delay* turns black and white each second: if the LEDs change before the
  picture, as with a TV that processes it slowly, raise the delay of Hyperion's smoothing. Up/Down
  switch the pattern, Left/Right step it by hand and hold it there, OK or Back end it.
- **Status.** Below the server, the setup page shows what the plugin does (sending video, no
  video, effect, off) or why it fails, such as a refused connection. SVDRP `AMBI` reports the same.
- **Hyperion's mapping.** Set *Image to LED mapping* to **Mean color squared**
  (`multicolor_mean_squared`). It averages the light of an LED's area, not its code values, so a
  small bright detail on a dark area counts as it looks; plain *Mean color* comes out too dark
  there, at the same cost and flicker. The *Dominant color* modes pick one color of the area, so
  they flicker more and cost more CPU; the *whole image* modes paint all LEDs one color.


## SVDRP commands

Each command follows `PLUG vaapivideo`, as in `svdrpsend PLUG vaapivideo STAT`.

- `AMBI [video|off|<effect>]`: show the ambient light, its status and Hyperion's effects, or pick
  the video, nothing or an effect, whose name ignores case.
- `ATTA`: attach to the DRM/VAAPI hardware, become the primary device and re-tune the current
  channel.
- `CONF`: show the current configuration.
- `DETA`: detach from the DRM/VAAPI hardware, releasing it for other applications.
- `MODE`: list the usable display modes, the active and the default mode, and the current match.
- `PIP [on|off|toggle|up|down|swap|show|corner|<number>|<id>]`: control the
  [picture in picture](#picture-in-picture), or open it with a channel, given by its number or ID;
  without an option, show its state.
- `PLAY <path|URL>`: play a file (video, music, picture), a folder, an `.m3u/.m3u8` playlist or a
  URL.
- `STAT`: show the device status, active resolution and refresh rate, and the picture in picture.
- `TRACE [on|off]`: turn A/V-sync and stream-start tracing on or off, or show its state.
- `ZOOM [next|0-5]`: cycle the manual zoom (`next`) or select a stop (0 = off).

`DETA` and `ATTA` hand the display to another application and back without restarting VDR. A card
has one DRM master, and the plugin can take it only while nobody holds it. For logind-managed
sessions (X, a Wayland compositor) the master follows the **active VT**, so `ATTA` switches to VDR's
VT before it opens the card and retries for up to 1.5 s while logind revokes the previous holder. By
hand, keep that order too: `DETA` *before* switching away, `ATTA` only from a VT without another
display server. A client that opened the card directly must release it itself, see
[Sharing the seat](#sharing-the-seat-with-an-x-server-or-compositor).


## Console and keyboard integration

The Linux console serves two purposes: the **KBD remote** (VDR reads keypresses from `stdin`, which
must be bound to a VT) and **VT auto-management**, which needs `CAP_SYS_TTY_CONFIG`: startup and
`ATTA` bring VDR's VT to the foreground, and `DETA` yields to the login shell on `tty1`
(`VDR_CONSOLE_TTY=N` names another).

One systemd drop-in covers both. Pick a VT that no getty, X server or compositor uses, here `tty8`,
as display servers usually take `tty7`:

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

`User=vdr` must be set there: the kernel clears ambient capabilities on any `setuid()` from root, so
a `runvdr -u vdr` wrapper would lose `CAP_SYS_TTY_CONFIG`.

`journalctl -u vdr -b | grep -E 'kbd|console VT'` should then show
`KBD remote control thread started` and `activated console VT8`. `Ctrl+Alt+F8` switches to VDR,
`Ctrl+Alt+F1` back to a login shell. An incomplete configuration logs `stdin is not a VT` (drop-in
missing, KBD disabled) or `VT_ACTIVATE(8) failed` (capability missing, VT switches manual).

### IR receivers and doubled keys

A remote decoded by the kernel's rc-core (`ir-keytable` lists it) is also an input device, whose
keys the console forwards to the foreground VT, here VDR's. VDR then gets every key that has a
console sequence twice, from LIRC (`--lirc`) and from the KBD remote, and a menu cursor moves two
lines per press. With the `rc-rc6-mce` keymap this affects the arrow keys (`KEY_UP` arrives as
`ESC [ A`, i.e. `KBD.Up`); keymaps that use `KEY_ENTER` or `KEY_1`… double Ok and the digits as
well.

This happens with lircd's `default` driver, which reads `/dev/lircN` and leaves the input device to
the console. The `devinput` driver grabs the device itself and must not get a second grab. For the
`default` driver, grab the input device; `/dev/lircN` and a keyboard on the KBD remote keep working:

    sudo tee /etc/udev/rules.d/70-vdr-ir-grab.rules > /dev/null <<'EOF'
    ACTION!="remove", SUBSYSTEM=="input", KERNEL=="event*", SUBSYSTEMS=="rc", \
      TAG+="systemd", ENV{SYSTEMD_WANTS}+="vdr-ir-grab@%k.service"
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

The rule must match every event but `remove`: a `change` event without the `systemd` tag unplugs the
device unit, and `BindsTo=` stops the grab. `SUBSYSTEMS=="rc"` grabs every rc-core receiver; to grab
only one, match its name from `ir-keytable` instead: `ATTRS{name}=="ITE8708 CIR transceiver"`.
`evtest` comes with the package of that name. `systemctl status 'vdr-ir-grab@*'` shows the grab, and
a second `sudo evtest --grab /dev/input/eventN` then reports the device as grabbed. Without a
keyboard, `--no-kbd` on VDR's command line is the simpler fix.

### Sharing the seat with an X server or compositor

The plugin drives KMS directly and **does not need an X server**. If one shares the seat anyway
(some VDR distributions start `Xorg :0 vt7`), both want the single DRM master, and `ATTA` or the
start of the plugin fails with

    vaapivideo/device: '/dev/dri/card1' opened, but another DRM client holds the display
                       (an X server or compositor on the active VT)

Stop that server, or give VDR its own VT with the drop-in above and use `ATTA` from there: with
VDR's VT in the foreground the other session is paused. On the X server's VT, logind would hand the
display straight back. Without the drop-in VDR has no VT to switch to, so switch by hand
(`Ctrl+Alt+F<n>`) before `ATTA`. `sudo fuser -v /dev/dri/card*` lists every process that has the
card open; the master is one of them.


## Inter-plugin service API

Other plugins can use this one through VDR's `cPlugin::Service()` interface, without any header of
this plugin.

**Services you call** with `cPluginManager::CallFirstService()`:

| Service ID                     | Data type                | Answer                              |
|--------------------------------|--------------------------|-------------------------------------|
| `VaapiVideo-Available-v1.0`    | `bool *`                 | Is a hardware decoder ready?        |
| `VaapiVideo-IsReady-v1.0`      | `bool *`                 | Is the device fully initialized?    |
| `VaapiVideo-DeviceType-v1.0`   | `cString *`              | The device type as text             |
| `VaapiVideo-FirstPicture-v1.0` | `uint64_t *`             | Is the new channel's picture there? |
| `Mediaplayer-Control-v1.0`     | `MediaplayerServiceV1 *` | Play, steer, read the state         |

To check only whether a service exists, pass `nullptr` as data: the call returns `true` and writes
nothing.

**Event you receive** in your own `Service()`:

| Service ID                     | Data type                | Sent when                           |
|--------------------------------|--------------------------|-------------------------------------|
| `Mediaplayer-Event-v1.0`       | `MediaplayerServiceV1 *` | The mediaplayer's state changes     |

### First picture after a channel switch

During a channel switch the old channel's last picture stays on screen. A skin can cover it, and
learn from `VaapiVideo-FirstPicture-v1.0` when the new picture is there. The value has two parts:

- **Bits 63..1** count the streams: one more with each channel switch, and in a replay with each
  seek, trick speed or track change.
- **Bit 0** is set once the current stream's first picture is on its way to the screen (next
  vblank).

Read the value `before` the switch, then poll it as `now` and uncover when this is true:

```cpp
(now & 1) != 0 && (now >> 1) != (before >> 1)
```

`0` means that no picture will come, as the device is detached or not the primary one. Limit the
wait: bit 0 also stays clear on a radio channel, on a channel that cannot be decrypted, and for a
picture in the mediaplayer.

### Mediaplayer remote control

With `Mediaplayer-Control-v1.0` another plugin, such as a skin's media browser, can play files and
URLs in the [mediaplayer](#mediaplayer) and steer it. The remote keys, the replay bar and the
bookmarks keep working as usual.

One struct carries the command in and the state out:

1. Zero the struct, then set `size`, `command` and what the command needs. `0` is the default of
   every input.
2. Call the service. `false` means that no plugin offers it, or only with another struct.
3. Check `result`. `0` means accepted; otherwise `message` gives the reason. The other output fields
   hold the current state either way.

This plays a file or URL from a menu:

```cpp
MediaplayerServiceV1 req{};
req.size = sizeof(req);
req.command = 1; // Play
std::snprintf(req.source, sizeof(req.source), "%s", uri);
std::snprintf(req.returnPlugin, sizeof(req.returnPlugin), "%s", "myskin");
if (!cPluginManager::CallFirstService("Mediaplayer-Control-v1.0", &req))
    return osContinue; // no mediaplayer
if (req.result != 0) {
    Skins.QueueMessage(mtError, req.message);
    return osContinue;
}
mySession = req.session; // to recognize its events
return osEnd;            // close the menu, the mediaplayer takes over
```

#### Struct

Copy this declaration into your plugin. It has 9388 bytes and no padding; every text ends with a
NUL.

```c
struct MediaplayerServiceV1 {
    uint32_t size;               /* in and out: sizeof(struct MediaplayerServiceV1) */
    /* in: every command */
    uint32_t command;            /* see "Commands" */
    uint32_t onlySession;        /* act on this playback only, 0 = any; not for Play */
    int32_t  value;              /* position, track or entry, see "Commands" */
    /* in: Play, see "Starting a playback" */
    char     label[256];
    char     returnPlugin[64];
    uint32_t singleFile;
    char     source[4096];       /* out: what was started, a URL shortened */
    uint32_t startEntry;
    int32_t  startPositionMs;
    /* out: errors, see "Errors" */
    uint32_t entryError;         /* why an entry could not be played, 0 = no error */
    char     message[256];       /* the reason in words (English) */
    uint32_t result;             /* why the command was refused, 0 = accepted */
    /* out: playback, see "Following a playback" */
    uint32_t allowedCommands;    /* bit n set = command n is possible now */
    int32_t  endPositionMs;      /* where it ended, 0 = its last entry played through */
    uint32_t endReason;
    uint32_t session;            /* number of the playback, new with every Play */
    uint32_t state;
    int32_t  trickSpeed;         /* speed step, -1 = no trick mode */
    /* out: the current entry */
    char     album[128];         /* songs only */
    char     artist[128];        /* songs only */
    int32_t  durationMs;         /* 0 = unknown (live stream, picture) */
    uint32_t entry;              /* its number, 1 = first */
    uint32_t entryCount;         /* number of entries in the playlist */
    char     entryUri[4096];     /* its path or shortened URL */
    uint32_t kind;               /* 0 = none open, 1 = video, 2 = audio, 3 = picture */
    int32_t  positionMs;
    char     title[256];         /* "Artist - Title" for a tagged song */
    /* out: tracks */
    int32_t  audioTrack;         /* selected one, 0 = first, -1 = none */
    uint32_t audioTrackCount;
    int32_t  subtitleTrack;      /* selected one, 0 = first, -1 = off */
    uint32_t subtitleTrackCount;
    /* out: video, all 0 without one */
    uint32_t videoHeight;        /* in pixels */
    uint32_t videoRateMilliHz;   /* frame rate in 1/1000 Hz, 0 = unknown */
    uint32_t videoWidth;         /* in pixels */
};
```

#### Commands

| `command` | Name           | Effect                                                             |
|-----------|----------------|--------------------------------------------------------------------|
| 0         | Status         | Only reads the state                                               |
| 1         | Play           | Plays `source` instead of what plays now                           |
| 2         | Stop           | Ends the playback, saves the bookmark, returns to live TV          |
| 3         | Pause          | Pauses; stops a picture's slideshow                                |
| 4         | Resume         | Normal play from pause or trick mode; starts a picture's slideshow |
| 5         | SeekAbsolute   | Goes to position `value` (ms)                                      |
| 6         | SeekRelative   | Moves by `value` ms, back if negative                              |
| 7         | Next           | Next entry; after the last one the playback ends                   |
| 8         | Previous       | Previous entry; the first one starts over                          |
| 9         | FastForward    | As the FastFwd key: one speed step, slow motion from pause         |
| 10        | FastRewind     | As the FastRew key: one speed step, slow motion from pause         |
| 11        | SelectAudio    | Selects audio track `value`, 0 = first                             |
| 12        | SelectSubtitle | Selects subtitle track `value`, 0 = first, -1 = off                |
| 13        | SelectEntry    | Goes to entry `value` of the playlist, 1 = first                   |

- **Thread:** call from VDR's main thread, that is from your OSD or `MainThreadHook()`. Only Status
  works on every thread; off the main thread its answer can be a second old.
- **What is possible now:** bit `n` of `allowedCommands` stands for command `n`, so a menu knows
  which buttons to offer. Pictures and live streams cannot seek, and only a video of known length
  has fast forward and rewind.
- **One playback only:** with `onlySession` a command is refused if another playback runs by now. A
  Stop for a playback that has not started yet leaves the running one alone; without `onlySession`
  it ends both.
- **Delay:** a command can finish after the call. Play and Stop wait until VDR is done with the
  current key, seeks and entry changes take a moment.
- **Tracks:** track `n` is VDR's `ttAudioFirst + n` or `ttSubtitleFirst + n`. Language and
  description come from `cDevice::PrimaryDevice()->GetTrack()`.
- **Replay bar:** commands do not show it, as your menu may be using the OSD.

#### Starting a playback

| Input             | Meaning                                                                    |
|-------------------|----------------------------------------------------------------------------|
| `source`          | File, folder, `.m3u`/`.m3u8` playlist, or any URL FFmpeg can open          |
| `label`           | Title of a single file or URL; empty = its name                            |
| `singleFile`      | 0 = a local song or picture brings the others of its folder, 1 = it alone  |
| `startEntry`      | Entry to start with, 1 = first, 0 = default                                |
| `startPositionMs` | Where to start; 0 = at the bookmark, negative = at the beginning           |
| `returnPlugin`    | Plugin whose main menu opens afterwards; empty = the file browser          |

- By default a playlist or folder resumes at its latest bookmark. Without one, or with
  `startPositionMs` set, it starts with its first entry. A song or picture starts with itself.
- A `startPositionMs` past the end, or on a live stream, starts at the beginning.
- `startEntry` works for local lists only. The entries of a remote playlist are known once it is
  open: use SelectEntry then.
- `returnPlugin` opens when the viewer presses Stop or Back, and when everything has been played. It
  does not open after a Stop command, as your plugin is in charge then, nor while another menu is
  open.

#### Following a playback

The reply to Play already holds the new `session` number. Keep it: it tells your playback from
others in every later state and [event](#mediaplayer-events). Do not compare `source` or `entryUri`
with your URL: as it may contain a password, they leave out its user name, folders and query
(`http://example.com/.../film.mkv`). Local paths are complete.

| `state` | Name        | Meaning                                      |
|---------|-------------|----------------------------------------------|
| 0       | Idle        | Nothing plays                                |
| 1       | Opening     | An entry is being opened                     |
| 2       | Playing     | Normal speed; a picture in a slideshow       |
| 3       | Paused      | Paused; a picture without slideshow          |
| 4       | FastForward | Fast forward                                 |
| 5       | FastRewind  | Fast rewind                                  |
| 6       | SlowForward | Slow motion forward                          |
| 7       | SlowRewind  | Slow motion backward                         |

| `endReason` | Name        | Why the playback ended                                         |
|-------------|-------------|----------------------------------------------------------------|
| 0           | None        | It has not ended, or nothing was played yet                    |
| 1           | Finished    | Played to the end                                              |
| 2           | Viewer      | The viewer pressed Stop or Back                                |
| 3           | Command     | A Stop command                                                 |
| 4           | Interrupted | Another playback, a channel switch or `DETA`                   |
| 5           | Failed      | Nothing could be played, or the last entry failed              |

After the end, `session`, `source`, `endReason`, `endPositionMs`, `entryError` and `message` stay
readable until the next Play.

#### Errors

There are two error fields with the same codes:

- `result`: the command was refused. Play reports here only what it can check at once, such as a
  missing file or an empty folder.
- `entryError`: an entry could not be played, for example as the server does not answer. A playlist
  goes on with its next entry, so this can be set while the state is Playing. It clears when that
  next entry is over.

`message` explains `result`, or `entryError` if `result` is 0.

| Code | Name         | Meaning                                                                |
|------|--------------|------------------------------------------------------------------------|
| 0    | None         | No error                                                               |
| 1    | BadRequest   | Wrong input: unknown command or plugin, no `source`, no such entry     |
| 2    | NotPossible  | Not with this medium, such as a seek on a live stream                  |
| 3    | NoPlayback   | Nothing plays                                                          |
| 4    | Opening      | An entry is still being opened; try again when it plays                |
| 5    | OtherSession | The playback given as `onlySession` no longer runs                     |
| 6    | WrongThread  | Not called on VDR's main thread                                        |
| 7    | NoDevice     | vaapivideo is not the primary device, or is detached                   |
| 8    | NotFound     | No such file or folder; HTTP 404                                       |
| 9    | NoAccess     | Not permitted; HTTP 401 or 403                                         |
| 10   | ReadFailed   | Network, server or disk error, or a timeout                            |
| 11   | Unplayable   | Unknown protocol, format or codec; an empty playlist or folder         |

### Mediaplayer events

The mediaplayer sends `Mediaplayer-Event-v1.0` to all plugins, so that they need not poll. The data
is the [struct](#struct) above, filled in as by Status. An event comes when one of these changes:

- the state, the end reason or the session
- the entry or its kind
- the trick speed
- the selected audio or subtitle track

The position is not among them: ask for it with Status.

```cpp
bool cPluginMyskin::Service(const char *Id, void *Data) {
    if (strcmp(Id, "Mediaplayer-Event-v1.0") != 0 || Data == nullptr)
        return false;
    MediaplayerServiceV1 state{};
    if (std::memcpy(&state.size, Data, sizeof(state.size)); state.size != sizeof(state))
        return false; // another struct
    std::memcpy(&state, Data, sizeof(state));
    if (state.session == mySession && state.state == 0) // Idle: it has ended
        ShowEnd(state.endReason, state.message);
    return true;
}
```

- Events come for every playback, whoever started it, and always on VDR's main thread.
- The end of each playback is sent exactly once. Other changes in quick succession can arrive as one
  event.
- Copy the data and do not change it: it is valid only during the call, and the next plugin gets the
  same.

## Troubleshooting

**Startup**

- **Plugin refuses to start**: the VPP is missing; `vainfo` must list `VAEntrypointVideoProc`.
- **DRM device not found**: check `ls -l /dev/dri/` and pass `-d /dev/dri/cardN`.
- **No video output**: check the group membership (`video`, `render`) and run `vainfo`.
- **Black screen after resume**: SVDRP `PLUG vaapivideo DETA`, then `ATTA`.
- **`ATTA` or the start fails with `another DRM client holds the display`**: an X server or
  compositor owns the active VT, see
  [Sharing the seat](#sharing-the-seat-with-an-x-server-or-compositor).

**Remote**

- **Arrow keys act twice**: the IR receiver's keys also arrive through the KBD remote, see
  [IR receivers](#ir-receivers-and-doubled-keys).

**Picture**

- **Combing on interlaced channels (AMD/Mesa)**: set `Deinterlacing` to `bwdif (SW)` (or
  `w3fdif (SW)`), as the hardware deinterlacer is weak.
- **Freezes for about 10 s while the sound goes on**: with `picture frozen for …` in the log the GPU
  hung, mostly while decoding a damaged stream (weak signal, failing decryption), and the kernel
  reset it. If it returns on good streams, update the kernel and the VAAPI driver.

**Audio**

- **No audio**: test the device with `speaker-test -D hw:0,3 -c 2 -r 48000 -t sine -l 1`.
- **Passthrough not working**: use `hw:CARD,DEV`; `/proc/asound/card0/eld#0.N` must not be empty.
- **TrueHD plays as PCM, DTS-HD MA as plain DTS**: the log names the cause
  (`… passthrough on 8ch needs the IEC958 …`, `DTS-HD carrier … refused`). Use
  `hw:`/`plughw:CARD,DEV`, not `hdmi:` or `default`.
- **Multichannel plays as stereo or on the wrong speakers**: use a direct `hw:`/`plughw:CARD,DEV`,
  not `default`.
- **Constant A/V offset**: tune `PCM latency` or `Passthrough latency`, see
  [AVSYNC.md](AVSYNC.md#steady-state-offset).
- **Short dropout shortly after a channel switch**: the ALSA ring ran dry, logged as
  `ALSA underrun recovered -- xruns=N`. Check `state:` and `avail_max` in
  `/proc/asound/card0/pcm3p/sub0/status`, and see [AVSYNC.md](AVSYNC.md#ring-cushion).

**Performance**

- **AMD iGPU stutters or drops frames**: the GPU is pinned to `low`; set
  `power_dpm_force_performance_level` to `auto`.
- **Frame drops only with `(SW)` filters**: the CPU cannot sustain them at field rate; use
  `w3fdif`, or set every post-processing option back to its default.
- **High CPU load on encrypted HD channels**: software CSA descrambling (CAM/softcam), not the
  plugin; a CI+ CAM offloads it.

`vdr -l 3` logs decoder, display and audio diagnostics, including the periodic A/V-sync line
`sync -- d=… avg=…`, see [AVSYNC.md](AVSYNC.md#diagnostic-log). Together with tracing, turned on
with the plugin's `-t` / `--trace` or at runtime with `svdrpsend PLUG vaapivideo TRACE on`, it
narrates the presentation frame by frame:

- a line per drop, skip and catch-up, and
- for slow channel switches (picture or sound arriving late), the `trace +Nms …` timeline: first
  audio/video PES, first keyframe, codec open, first decoded / presented / committed frame, DAC
  start and A/V lock, all relative to the same switch, see
  [AVSYNC.md](AVSYNC.md#stream-start-trace).

Faults need no tracing: `catch-up cycling sustained`, `handoff overflow`, and every warning and
error stay at the ordinary levels.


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
                                                 [scale_vaapi]
                                     (SDR: BT.709 NV12; HDR: BT.2020 P010;
                                      10-bit output: BT.709 P010 or RGB)
                                               [sharpness_vaapi]
                                                     [fps]
                                                       │
                                                       ▼
                                           DRM PRIME (zero-copy)
                                                       │
                                          ┌────────────┴────────────┐
                                          ▼                         ▼
                                     Video Plane             OSD Plane (ARGB8888)
                              (NV12 / P010 / XRGB2101010)
                                          │                         │
                                          └────────────┬────────────┘
                                                       ▼
                                          DRM Atomic Page-Flip ──▶ Display
```

VDR's live and replay traffic enters as PES through `cVaapiDevice::PlayVideo` / `PlayAudio`; the
mediaplayer demuxes with libavformat and pushes complete access units into the same decoder. Codec
selection, HDR routing and A/V sync do not depend on the path.

The filters in brackets are conditional: the deinterlacer for interlaced input, `denoise_vaapi` /
`sharpness_vaapi` for `on (HW)`, `crop` for the manual zoom, `scale_vaapi` unless it would only copy
the picture, and `fps` when the source rate differs from the display's. An `(SW)` choice adds one
download → software filters → upload block in front of `scale_vaapi`, and software scaling replaces
that node, see [AVSYNC.md](AVSYNC.md#filter-pipeline).

A picture in picture has a receiver, a decoder and a small filter chain of its own; the display
thread draws its due picture into the main one in a second VPP pass, which runs only while a window
is open.

`cVaapiDecoder` decodes and presents on separate threads: the decode thread filters frames into a
reserve, which the presentation thread drains at the audio-synced cadence, so a slow 4K VPP step
spends the reserve instead of stalling the screen. [AVSYNC.md](AVSYNC.md) documents the complete A/V
sync design.

### Source layout

| File                   | Responsibility                                                          |
|------------------------|-------------------------------------------------------------------------|
| `vaapivideo.cpp`       | Plugin entry point, VDR lifecycle, setup menu, SVDRP, main-menu hook    |
| `src/audio.cpp`        | ALSA output (PCM, downmix, channel map), IEC61937 passthrough, ELD read |
| `src/caps.cpp`         | Capabilities of GPU, display and audio sink (VAAPI, EDID, ELD)          |
| `src/common.h`         | RAII deleters, `AvErr()`, version and API guards                        |
| `src/config.cpp`       | Resolution parsing, `setup.conf` storage                                |
| `src/decoder.cpp`      | VAAPI decode and presentation threads, A/V sync controller              |
| `src/device.cpp`       | VDR device, PES routing, hardware init/teardown, mediaplayer feed       |
| `src/display.cpp`      | Display modes, HDR output, PRIME import, page-flip thread, PIP blending |
| `src/filter.cpp`       | FFmpeg filter graph, hardware and software; VPP jobs outside of it      |
| `src/hyperion.cpp`     | Ambient light: picture tap, FlatBuffers stream, effects over JSON-RPC   |
| `src/image.cpp`        | Pictures: decode, orientation, colors, one master, letterboxed canvas   |
| `src/kms.cpp`          | libdrm: device nodes, modes, planes, framebuffers, atomic requests      |
| `src/mediaplayer.cpp`  | libavformat demux, file browser, replay control and bar                 |
| `src/osd.cpp`          | OSD overlay in DRM dumb buffers (ARGB8888 plane)                        |
| `src/pes.cpp`          | PES header parsing                                                      |
| `src/pip.cpp`          | Picture in picture: receiver, decoder and pacing of the second channel  |
| `src/stream.cpp`       | Codec detection and data model, decoder choice, H.264/HEVC SPS probe    |
| `src/subtitle.cpp`     | Mediaplayer subtitles (text and bitmap), DVD subpicture timing          |
| `edid420.py`           | EDID patch for 10 bits at 4K 50/60 Hz over HDMI 2.0 on Intel GPUs       |
| `vaapivideo-probe.cpp` | Standalone probe (`make probe`); shares no code with the plugin         |

Each `src/*.cpp` has a header of the same name holding its interface.

### Build targets

| Target                | Description                                                        |
|-----------------------|--------------------------------------------------------------------|
| `make`                | Plugin and translations with VDR's compiler flags (from `vdr.pc`)  |
| `make DEV_WARNINGS=1` | The same with strict warnings as errors: the development build     |
| `make install`        | Install plugin and translations                                    |
| `make i18n`           | Refresh `po/*.po` from the sources, build `.mo`                    |
| `make clean`          | Remove build artifacts                                             |
| `make dist`           | Create the source tarball                                          |
| `make indent`         | Format the sources with clang-format                               |
| `make lint`           | Static analysis with clang-tidy                                    |
| `make docs`           | Doxygen HTML; fails on any undocumented entity, the probe included |
| `make probe`          | Build the `vaapivideo-probe` diagnostic tool                       |

OSD texts are translated through VDR's gettext catalogs (`po/`: Dutch, Finnish, French, German,
Italian, Spanish); log messages and SVDRP replies stay English.

For debug builds, `make SANITIZE=address` (ASan + UBSan) or `make SANITIZE=thread` (TSan) replaces
VDR's compiler flags; the two exclude each other. The Makefile comments document the environment
variables for running them. A changed compiler or flag set rebuilds every object by itself.

The code follows a strict modern-C++ style (trailing return types, `[[nodiscard]]`, RAII for every
C-API resource, VDR threading primitives); the full rules are in `.github/copilot-instructions.md`.


## Roadmap

- **VRR presentation**: on displays with variable refresh rate (FreeSync / VESA Adaptive-Sync),
  latch each frame at its PTS deadline instead of switching display modes, so the source's true
  cadence reaches the screen (e.g. 50 Hz PAL on a panel without a fixed 50 Hz mode).
  `Match refresh rate` becomes a three-way choice, off / mode switch / VRR preferred, which falls
  back to mode switching when the display has no usable VRR range.
- **HLG → HDR10 (PQ) mapping**: convert HLG streams for HDR panels that accept only the PQ EOTF
  (common on laptop eDP) and signal ST 2084, with the driver's VAAPI tone-mapping filter
  (`VAProcFilterHighDynamicRangeToneMapping`, HDR-to-HDR mode) or, where it is missing (Mesa
  `radeonsi`), a static per-channel transfer-function swap in the CRTC gamma LUT.


## Credits

- **Author:** Dirk Nehring &lt;<dnehring@gmx.net>&gt;
- **Inspired by:** [vdr-plugin-softhdcuvid](https://github.com/jojo61/vdr-plugin-softhdcuvid)


## License

[AGPL-3.0-or-later](https://github.com/dnehring7/vdr-plugin-vaapivideo/blob/main/LICENSE) —
Copyright © 2026–2027 Dirk Nehring. Modified distributions must publish their source under the same
terms.
