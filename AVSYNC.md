# A/V Synchronization

How the plugin keeps audio and video in sync, for developers. For setup and configuration see
[README.md](README.md); the only operator knobs are the two latency values under
[Steady-state offset](#steady-state-offset).

Contents:

1. [Problem](#problem)
2. [Architecture](#architecture)
3. [Decode / present decouple](#decode--present-decouple)
4. [Filter pipeline](#filter-pipeline)
5. [Per-frame sync](#per-frame-sync-syncandsubmitframe)
6. [Correction regimes](#correction-regimes)
7. [Sync bypass](#sync-bypass)
8. [Jitter buffer](#jitter-buffer-unified-drain)
9. [Display prerender](#display-prerender)
10. [Picture in picture](#picture-in-picture)
11. [Lifecycle](#lifecycle)
12. [Stream start](#stream-start)
13. [End of stream](#end-of-stream)
14. [Tracing](#tracing)
15. [Diagnostic log](#diagnostic-log)
16. [Stream-start trace](#stream-start-trace)
17. [Constants](#constants)

## Problem

A DVB stream encodes audio and video against one 90 kHz program clock (PCR), but the audio DAC plays
on its own oscillator, typically 5–50 ppm off the broadcaster's and several hundred ppm on poor
SAT>IP gear. Uncorrected, lip-sync drifts by milliseconds per minute. The plugin corrects **video to
the audio clock**: audio plays untouched, video is paced, dropped or delayed to track it.

## Architecture

```
DVB live / replay (PCR)   ─┐
                           ├─▶ 90 kHz PTS ─┬─ audio → ALSA ring → DAC ── GetClock() ── master
Mediaplayer (libavformat) ─┘               └─ video
                                                │
        DECODE thread (Action):         decode → VPP filter → handoffQueue   (generation-stamped)
                                                │
        PRESENT thread (PresentAction): handoffQueue → jitterBuffer → due-gate → SyncAndSubmitFrame
                                                │   (reserve = jitterBuffer + handoffQueue)
                                                ▼
        pendingFrames (DISPLAY_PRERENDER_CAPACITY = 8) → display thread → KMS commit
```

The controller is **input-path-agnostic**: both input paths deliver packets in VDR's 90 kHz PTS
domain, so everything downstream behaves identically.

- **PES** (live TV / dvbplayer replay) is already in that domain, but its 33-bit PTS wraps every
  26.5 h. Read raw, the wrap would flush the audio ring, drop the reserve as a far-future jump and
  make an `fps` node discard every later frame. `PlayVideo()` / `PlayAudio()` therefore unwrap each
  PTS against the last PES of *either* stream (`UnwrapPesPts`), as video crosses the wrap seconds
  before its audio. `Clear()` restarts the timeline; `GetSTC()` returns 33-bit values, as VDR's
  position math expects.
- **Mediaplayer** (libavformat) rescales each container timestamp to 90 kHz and subtracts
  `ptsOrigin90k` (`Rebase90k`). That is the later start time of the video and the chosen audio track
  (`FillStreamInfo` picks the preferred language first), so both begin at rebased PTS 0 together.
  `ReadPacket` drops earlier audio and flags earlier video `AV_PKT_FLAG_DISCARD`: decoded, not
  shown, since it holds the references of the first visible pictures. Subtitles never seed the
  origin, so a stray early cue cannot shift the timeline.

  A seek arms `discardAudioBefore90k`, so audio anchors at the requested position and not at the
  earlier keyframe libavformat lands on, and `discardVideoBefore90k`, which flags the video preroll
  likewise: it neither costs a GOP of VPP work nor replays in slow motion, where no clock gate drops
  it. It ends when the DTS reaches the target, as B-frames from before it still follow the first
  later picture. Fast-forward entry and the reverse steps disarm it (`KeepVideoPreroll()`), as they
  show the keyframe at or below the target. MPEG-TS and MPEG-PS have no index, and libavformat lands
  on any picture there: sound without a picture until the next keyframe, 10 s in many files. So
  `FindKeyframe()` first reads from 1, 2, 4 … 32 s before the target to find the last keyframe up to
  it. See `cVaapiMediaSource` in [src/mediaplayer.cpp](src/mediaplayer.cpp).

Three invariants:

1. **Audio is master.** `cAudioProcessor::GetClock()` returns the PTS at the DAC output:
   `playbackPts + (now − lastClockUpdateMs) × 90`. Every ALSA write (one decoded frame or IEC61937
   burst) republishes `playbackPts` as `endPts − snd_pcm_delay()`; the extrapolation by age keeps
   reads in between smooth to ~1 ms, and a seqlock keeps them lock-free. `GetClock()` is
   `AV_NOPTS_VALUE` while the DAC is not running (below the start threshold a clock would advance
   through audio nobody hears) and once the last write is older than `AUDIO_CLOCK_STALE_MS = 1 s`;
   the controller then holds or freeruns.

   Three write-path commands manage the clock:

   - **`Clear()`** (seek / channel change): `snd_pcm_drop` + `prepare`, empties the packet queue and
     calls `ResetPlaybackClock()`. `GetClock()` goes NOPTS and the decoder freeruns until audio
     re-anchors.
   - **`DropOutput()`** (`Mute()` / `TrickSpeed()`): drops ring and queue likewise but **keeps**
     `playbackPts`, so the decoder is not thrown into freerun. The next write finds the DAC stopped
     and publishes NOPTS: the picture holds until sound is audible, then re-anchors on the real DAC
     position.
   - **`PauseOutput()`** / **`ResumeOutput()`** (Freeze / Play): lose nothing. The players resume
     from their read position, so dropping the ring (up to 800 ms) and the packet queue would cut
     ~1 s of video after `Play()`. `snd_pcm_pause` keeps the ring, the worker stops popping, and
     `GetClock()` is **pinned** at the DAC position until `Play()` restarts both. A packet already
     popped is written first, since in a paused ring it would break the pin. Without hardware pause
     only the ring is dropped, and the clock reads NOPTS after `Play()` until audio restarts, except
     over the EOS tail. VDR enters slow motion from a pause without `Play()`: the trick's
     `DropOutput()` ends the pause (the pin stays until the next write), while `Mute()` leaves a
     paused output alone.

   The audio thread also resets the clock when a packet's PTS jumps more than 5 s from the end of
   the written audio, so paths that bypass `Clear()` re-anchor too. Volume 0 writes digital silence
   (zeroed PCM or IEC61937 burst) instead of stopping ALSA, so the clock keeps advancing while
   muted.

   A lost decoded frame makes the clock jump ahead by its length (24 ms for MP2). The audio parser
   therefore writes into its own context (`parserCodecCtx`): the mpegaudio and AC-3 parsers reset
   the channel layout per frame, and a decode that reads it half-reset fails with `EINVAL`.

   When a decoded frame implies another PCM channel count than the open device (a broadcast
   switching stereo↔5.1, or the operator changing **PCM channels**), `DecodeToPcm()` flags it and
   the audio thread calls `ReconfigurePcmOutput()`, which reopens ALSA once and resets the clock.
   The triggering frame is dropped, the next packet waits for ALSA and swr, and the decoder's
   no-clock hold (1.5 s) covers the gap. Passthrough is never affected, as stream and sink fix its
   IEC61937 carrier.

   Audio-only replay EOF before VDR API 30014 (no `cDevice::Drain()`) is a deliberate exception to
   "keep the clock advancing". VDR core then ends a replay only when `GetSTC()`, here this audio
   clock, reaches the last frame or stalls for 3 s (`StuckAtEof`), while `cDvbPlayer` re-pushes the
   last PES forever to flush the device. `PlayAudio()` therefore drops a PES whose PTS repeats
   exactly (best-effort; every timeline boundary resets the baseline), so the clock goes stale and
   radio replay ends. From API 30014 on, `Drain()` ends it (see [End of stream](#end-of-stream)).

2. **Audio is never *adaptively* resampled.** The PCM path converts format, channels and rate to the
   negotiated ALSA format (44.1 kHz radio to a 48 kHz device), but at a constant ratio, without
   `swr_set_compensation` or a software PLL. That keeps channel switches stateless and avoids the
   feedback instabilities of a PLL.

3. **Video is producer-paced to the display rate.** When the post-deinterlace rate differs from the
   display rate by more than `FILTER_RATE_MATCH_PPM` (0.2 %, so 59.94 fps on a 60 Hz mode counts as
   matched), the filter graph appends `fps=<display rate>`, and the *decoder* consumes source at
   real time. Paced by `SubmitFrame`'s VSync backpressure alone, 60 fps on 50 Hz would consume
   source at 83 %, 24 fps at 208 %. An audio clock would correct that by catch-up drops and
   re-presents, but **video-only** playback (HDR demo files) depends entirely on `fps`, and the
   others are spared the routine drops. The node duplicates or decimates, as VAAPI VPP has no motion
   interpolation. Sources at the display rate (native 50p, 25i→50 via `rate=field`) skip it, as do
   trick play and still pictures, which pace themselves. Either way `SyncAndSubmitFrame` sees one
   cadence, so a single controller fits all.

## Decode / present decouple

Decode and presentation run on **two threads**, so a slow VPP step never stalls the screen: an
upscale to 2160p can spike to ~80 ms, four frame periods, and SW decoders (libdav1d) add their own
variance.

- **Decode thread** (`cVaapiDecoder::Action`): pulls packets, runs VAAPI/SW decode and the filter
  graph, and pushes finished frames onto `handoffQueue`. It never touches the audio clock or the
  sync controller.
- **Present thread** (`PresentAction`, a nested `cPresenter : cThread` declared last so that it is
  destroyed first): splices `handoffQueue` into its private `jitterBuffer`, runs the due-gated drain
  and calls `SyncAndSubmitFrame` at the audio-synced cadence.

The handoff is bounded and **blocking**: `handoffMutex`, with `handoffCondition` waking the present
thread and `handoffSlotCondition` the decode thread. When the next batch (two frames, eight during
the EOS codec drain) would exceed `DECODER_RESERVE_CAPACITY`, counted over the published total
`jitterBuffer + handoffQueue` or `handoffQueue` alone, the decode thread *waits*. Backpressure never
discards decoded frames; the packet queue fills instead, and VDR's flow control stays authoritative.
A drop-oldest exists only as an `[[unlikely]]` memory-safety net for a wedged presenter.

### Decode-ahead reserve

`jitterBuffer` and `handoffQueue` together form the **decode-ahead reserve**, bounded to
`DECODER_RESERVE_CAPACITY` (~1.3 s at 50 fps). In steady replay it sits near that cap, so a VPP
stall of up to ~1.3 s drains the reserve instead of the screen. It is the only cushion in synced
play, as the [display prerender](#display-prerender) then holds at most one frame.

The decode thread's backpressure and the mediaplayer's demux throttle both gate on the *whole*
reserve, published as `publishedReserveSize` (`GetDecodedReserveSize()`). The decode thread adds
each batch at the handoff, so the cap holds while the present thread sits in a VSync wait. The
present thread republishes after every drained frame: without a clock, one drain runs a whole
reserve out at VSync pace, and a stale total would stall the decode thread and the EOS drain.

### Generations

A `Clear()`, seek or trick transition must invalidate frames in flight between the threads without a
lock handshake. The atomic `clearGen` counts the generations:

- `Clear()`, `FlushForSeek()`, `SetTrickSpeed()` on a trick generation boundary other than
  slow-forward entry, and the deferred trick exit (`PerformTrickExit`) bump it.
- The decode thread stamps each frame's `producedGen` from it while holding `codecMutex` for the
  producing decode, so the stamp does not depend on the handoff.
- The present thread snapshots `presentGen = clearGen` once per iteration and drops frames with
  `producedGen < presentGen`, at the splice and again in a front-purge, however the threads race.
  Other control changes are applied at the top of `PresentAction` via atomics (such as
  `jitterFlushRequest`), never by reaching into present-thread state.

Lock order is `codecMutex → parserMutex → packetMutex`. `handoffMutex` is a near-leaf: destroying a
frame under it may drop the last `FilterGraphToken`, whose deleter locks the display's
`vaDriverMutex`. This only outgoing edge is safe, as `vaDriverMutex` never leads back to a
decoder-side lock (see the lock-order comments in decoder.h / display.h). `jitterBuffer` and the
sync controller are private to the present thread. `cAudioProcessor` has locks of its own: under
`alsaMutex`, which the audio thread holds across its ALSA write, it may take `decoderMutex` or
`packetMutex`, so a producer that takes only the latter never waits for the sound card.

## Filter pipeline

`useSwPost` selects one of two domains for the FFmpeg graph. It is true when a `sw-*` denoise, scale
or sharpen preset is active, debanding is on for an 8-bit source or output, or a `sw-*` deinterlacer
meets interlaced input, but never for HDR passthrough, UHD, or the minimal trick / still chain:

```
GPU VPP domain (default; every auto / off / (HW) choice):
  SW decode: [bwdif|yadif] → format=nv12|p010le → [crop] | hwupload → [denoise_vaapi]
             → [convert] → [scale_vaapi] [→ sharpness_vaapi] [→ fps]
  HW decode: [deinterlace_vaapi=rate=field] → [denoise_vaapi] → [convert] → [crop]
             → [scale_vaapi] [→ sharpness_vaapi] [→ fps]

Hybrid SW/HW domain (a sw-* preset or debanding is active) — HW decode adds one download;
all paths end with one hwupload:
  [download (HW decode only)] → [bwdif|w3fdif] → [hqdn3d] → [gradfun] → [crop → swscale]
             → [unsharp] → format=nv12|p010le | hwupload → [denoise_vaapi] → [convert]
             → [crop] → [scale_vaapi] [→ sharpness_vaapi] [→ fps]
```

The display thread needs `vaDriverMutex` for every picture, so the chain holds it as briefly as it
can. The filters before `hwupload` form a graph of their own ("|"), which runs without the mutex.
`SendFrame()` waits for the GPU's decode before it takes the mutex, and `ReceiveFrame()` takes it
anew for each output picture. The download maps the surface where the driver maps normal memory
(iHD), and copies it elsewhere.

Frames leave the chain with the filters' own timestamps, rescaled from the sink's time base (halved
by a field-rate deinterlacer, `1/rate` after `fps`) to 90 kHz. A temporal deinterlacer emits frame N
only once N+1 has arrived, so the input's PTS would label every 1080i frame one frame late. Slow
forward keeps the filters' stamps too, as it paces on the distance between them. Only fast and
reverse trick play count up from the source's PTS, as they pace on its strides. Of two outputs they
keep the second, as the first blends fields of distant pictures (ghosting).

Bracketed nodes are conditional:

- **Upload**: in the GPU VPP domain a SW-decoded frame (`isSoftwareDecode`) is uploaded mid-chain,
  as `p010le` under HDR or for a 10-bit source with 10-bit output, else as `nv12`. A HW-decoded
  frame stays on the GPU.
- **Deinterlacer**: runs on interlaced input at field rate. Trick mode uses one at frame rate
  (`yadif`, or `deinterlace_vaapi` bob); a still picture skips it, since a temporal deinterlacer
  would hold the lone frame back.
- **Denoise, deband, sharpen**: `[gradfun]` runs only with debanding on, `[hqdn3d]` / `[unsharp]`
  only for a `sw-*` preset, `[denoise_vaapi]` / `[sharpness_vaapi]` only for a hardware strength.
  All are off by default: removing the grain lets 8-bit gradients band, sharpening rims edges,
  debanding costs the CPU round trip. The VPP pair skips UHD and the trick / still chain, and
  `denoise_vaapi` drops out when scaling runs in software, whose segment then holds its slot.
- **`[convert]`**: a `scale_vaapi` at source size that turns the BT.601 matrix of SD into BT.709. In
  a pass that also crops or scales, iHD rounds that matrix so coarsely that it tints the grays.
  Without either, and for 10-bit RGB output, the scaler converts by itself.
- **`[crop]`**: only while a manual-zoom preset is active.
- **`scale_vaapi`**: normalizes pixel format and colorimetry even without a resize. It drops out
  where it would only copy what the node before it rendered or uploaded, as with 1080i on a 1080p
  screen in 8-bit output. As the only node it stays, so that no surface of the hardware decoder is
  queued or scanned out. In the hybrid domain, a `sw-*` scale or sharpen pulls scaling into the SW
  segment (`swscale`); the node then returns only to convert to 10-bit RGB, for a video plane
  without P010. Outside HDR passthrough, a `setparams` in front of it tags the primaries to fit the
  source's matrix, as iHD picks the conversion by them.
- **`[fps]`**: per invariant 3. It only duplicates or drops `AVFrame` references; at the chain tail
  it keeps scale, denoise and sharpen at one execution per *input* frame.

### Graph lifetime and rebuild debounce

iHD surfaces hold a raw back-pointer to the VPP context that produced them, and `vaSyncSurface()`
dereferences it. Freeing a graph while up to ~1.3 s of its frames (reserve and display prerender)
are queued would be a driver use-after-free on the display thread's next PRIME export. A rebuilt
graph is therefore retired: every frame carries a `FilterGraphToken`, a shared keep-alive on its
graph, and the last one leaving the pipeline frees the graph under the VA driver mutex.

A picture that differs from the graph's first one in size, aspect ratio, pixel format, matrix,
range or HDR kind (`FrameFormat`) gets a new graph before it is sent, as the old one would keep its
fit and its color conversion. The old graph first hands out the pictures its deinterlacer still
holds, except in trick mode, which shows single pictures anyway.

Rebuild *requests* (`ScaleVideo()` resize, zoom preset change) are debounced on the decode thread:
the rebuild runs once the burst has been quiet for `DECODER_REBUILD_DEBOUNCE_MS` (150 ms), deferred
at most `DECODER_REBUILD_DEFER_MAX_MS` (500 ms) in total. A skin firing several resize calls per
menu transition costs one rebuild. The deferral is invisible, as old-sized frames keep painting at
the old scanout rect until `PresentBuffer` promotes `videoRect` with the first new-sized fb.

## Per-frame sync (`SyncAndSubmitFrame`)

```
rawDelta90k = videoPTS − GetClock() − GetSyncLatency90k()
```

`rawDelta90k > 0` means video is ahead, `< 0` behind. `GetSyncLatency90k()` is an operator knob plus
the time to scanout, which `cVaapiDisplay::GetScanoutDelay90k()` takes from the last page flip: the
next vblank, or the one after once the display has picked a frame or repeat for it. A fixed frame
would be off by up to one vblank with the phase; it only stands in without a recent flip (start,
mode change, pause). The knob is split per output mode and selected per stream via
`cAudioProcessor::IsPassthrough()`:

| Mode                 | `setup.conf` key     | Range       | Default |
| -------------------- | -------------------- | ----------- | ------- |
| PCM (decoded)        | `PcmLatency`         | −200…200 ms | 0       |
| IEC61937 passthrough | `PassthroughLatency` | −200…200 ms | 0       |

### EMA smoother

`rawDelta90k` carries up to ~150 ms of field-alternation aliasing on deinterlaced 50p output, so
soft corrections use an **Exponential Moving Average**, which ignores single-frame spikes but tracks
drift:

```
ema = α × new_value + (1 − α) × previous_ema
```

`α` is `1 / DECODER_SYNC_EMA_SAMPLES = 1/50`, a time constant of 50 samples (~1 s at 50 fps). The
smoother runs in two phases:

1. **Warmup.** The first `DECODER_SYNC_WARMUP_SAMPLES = 50` samples feed a simple mean that seeds
   the EMA. Soft corrections gate on `smoothedDeltaValid`, so none fires off a partial mean.
2. **Steady-state EMA.** The integer form of the formula carries the `diff mod N` remainder in a
   residual accumulator, so it converges exactly to the `rawDelta90k` mean even when `|diff| < N`,
   where a naive step would round to 0.

`ResetSmoothedDelta()` clears warmup, EMA, residual, hard-debounce counters and catch-up state in
one call. It runs on every flush (channel switch, seek) and trick exit, on each freerun or no-clock
frame, and after hard-behind, soft-behind, catch-up exit and `WaitForAudioCatchUp`.

**Fast-start seed.** `FlushForSeek()` (same stream, same pipeline) carries the converged delta
across the flush as `seekHintDelta90k`. The first post-seek frame seeds the EMA from it and skips
the warmup, and catch-up takes it as its exit target. The GPU-vs-audio offset belongs to the
pipeline (decode + VPP + KMS latency vs. ALSA hw_ptr), not to the position. The hint is the
*pre-correction* snapshot `stableDelta90k` while it is younger than one cooldown
(`DECODER_SYNC_HINT_AGE_MAX_MS`, 5 s), since a sleep's predictive EMA bump makes the live value
transient during recovery; else it is the live `smoothedDelta90k`. It is clamped into the soft
corridor. Plain `Clear()` drops it, as other content can have another latency.

## Correction regimes

Soft corrections and hard transients work in both directions. The **smoothed** delta triggers a soft
correction, so a single bad frame cannot; **rawDelta90k** sizes it, to close the actual gap and not
the lagging average.

Below, `CORRIDOR`, `HARD_THRESHOLD` and `HARD_AHEAD_MAX` are short for `DECODER_SYNC_CORRIDOR_90K`,
`DECODER_SYNC_HARD_THRESHOLD_90K` and `DECODER_SYNC_HARD_AHEAD_MAX_MS`; `frameDuration` is that of
the output frame.

### Soft corridor — `|smoothed| > CORRIDOR (50 ms)`, cooldown elapsed

`correctMs = min(|rawDelta90k| / 90, DECODER_SYNC_CORRECTION_MAX_MS = 200)`.

- **Ahead**: `SleepMs(correctMs + frameDuration)`, submit, then
  `smoothed −= (elapsed − frameDuration) × 90`. The padding is load-bearing: the next iteration's
  packet wait absorbs one `frameDuration`, so a bare `SleepMs(correctMs)` would shift by too little
  and re-fire forever.
- **Behind**: drop `N = max(1, round(correctMs / frameDuration))` frames in one burst (one now,
  `N−1` via `pendingDrops`) and reset the EMA, so the next warmup (~1 s) measures the corrected
  state and `d ≈ 0` is reproducible.

`DECODER_SYNC_CORRECTION_MAX_MS` is *derived* from `HARD_THRESHOLD` (200 ms), so one soft event can
close the whole gap.

### Cooldown — `DECODER_SYNC_COOLDOWN_MS = 5 s`

Every soft correction, hard-ahead transient and `WaitForAudioCatchUp` arms it, so the smoother
settles on fresh samples before the next soft event. Catch-up exit and hard-behind do not: the
warmup (~1 s) after their EMA reset is gate enough.

### Hard transients (raw delta, no cooldown gate)

- **Behind**, `rawDelta90k < −HARD_THRESHOLD` (−200 ms): drop
  `N = round(|rawDelta90k| / frameDuration)` frames and reset the EMA.
- **Ahead in replay**, `rawDelta90k > +HARD_THRESHOLD`: `WaitForAudioCatchUp()` blocks until audio
  reaches the head (at most the gap plus 1 s, never over 5 s), then submits, resets the EMA and arms
  the cooldown.
- **Ahead in live TV**, same condition: one sleep of
  `min(rawDelta90k, HARD_AHEAD_MAX = 500 ms) + frameDuration`, submit, `EMA −= measured`, and arm
  the cooldown.

Both directions are **2-sample debounced** (`hardAheadDebounce`, `hardBehindDebounce`): the first
over-threshold sample is submitted unpaced and only the next one confirms. A real PCR discontinuity
shifts every subsequent `pts`, so the correction still fires within ~20 ms, while an isolated
outlier (`snd_pcm_delay` quantization, scheduler hiccup) never costs a 500 ms freeze.

The live path exists because the soft corridor corrects at most ~40 ms/s and a marginal transponder
can drift faster: one glitch beats an indefinite chase. Its 500 ms cap keeps the upstream packet
queue from overflowing during the sleep. `liveMode` selects only this policy; the drain is otherwise
identical for live and replay.

### Catch-up — silent bulk drop

Three entry conditions share one exit (`rawDelta90k > −CORRIDOR`):

- **`spike`**: `rawDelta90k < −2 × HARD_THRESHOLD` (−400 ms), a catastrophic backlog after a cold
  start, a seek or a multi-second decoder stall.
- **`warmup`**: `!smoothedDeltaValid && rawDelta90k < −2 × CORRIDOR` (−100 ms), stale frames left in
  the input queue after a `Clear()`. They would bias the EMA seed and trip soft-behind.
- **`sustained`**: `smoothedDeltaValid && smoothedDelta90k < −2 × CORRIDOR` (−100 ms), a replay
  queue lag that soft-behind cannot clear within its cooldown.

While `catchingUp`, every incoming frame is dropped without a per-event log, EMA update or cooldown.
Two log lines bracket the pass; only the `sustained` entry carries the `avg=` (EMA) that triggered
it:

```
vaapivideo/decoder: catch-up entered (spike) -- raw=-2738ms
vaapivideo/decoder: catch-up entered (sustained) -- avg=-118ms raw=-2738ms
vaapivideo/decoder: catch-up complete -- dropped=143 wall=314ms exit_raw=-38ms follow_up=3
                    target=+10ms hint=no
```

A decoder that is slower than the clock never gets back into the corridor. After
`DECODER_CATCH_UP_FREEZE_MS` (500 ms) without a picture, a late frame is therefore dropped only when
a newer one is cached; otherwise it is shown. The picture then runs late at the speed of the
decoder instead of freezing until the end of the title.

When catch-up *cycles* (such as a VVC SW decode that cannot sustain real time), an entry within 2 s
of the previous one is not logged. The suppressed cycles fold into a
`catch-up cycling sustained -- cycles=… drops=… wall=…` line every 10 s, and the run's remainder,
`catch-up cycling settled -- …`, precedes the next isolated entry.

Entry (−100 ms) and exit (−50 ms) leave `CORRIDOR` of hysteresis. `−CORRIDOR` is also the **highest
exit guaranteed reachable**: catch-up advances `rawDelta90k` only while frames are cached in
`jitterBuffer`, where a drop is a fast pop. Once the cache is empty, each drop waits one VPP cycle
for the next frame, and on marginal hardware (UHD upscale at ~50 fps, the audio rate) PTS and clock
advance equally: a target of `+halfFrame90k` would hang catch-up forever. The residual stays well
below the 80 ms lip-sync perception threshold.

On exit the EMA is reset, the frame at hand is submitted normally, and a **follow-up burst** (≤ 8
drops via `pendingDrops`) moves the head to `target=`: the seek hint, else half a frame ahead of the
clock. It runs only when `jitterBuffer` holds more frames than that, as on a drained pipeline the
drops would gain nothing; the log shows the wanted `follow_up=` either way.
`DropStaleJitterFrames()` keeps one frame, except in the first 500 ms of catching up.

## Sync bypass

These frames are submitted unpaced:

- Trick mode: `SubmitTrickFrame()` paces on its own timer, and audio is dropped.
- Still picture (`StillPicture()`): a lone picture has no clock to align on.
- The freerun window after `Clear()`, trick exit or `NotifyAudioChange()`.
- No audio processor, or a NOPTS frame.
- No audio clock: `GetClock()` is NOPTS until the DAC starts (the ring holds `AUDIO_ALSA_START_MS`),
  on a stream without audio, and once the clock is stale. The frame goes out as `no-clock freerun`
  once the drain's no-clock hold allows.

## Jitter buffer (unified drain)

One drain serves live and replay. It runs on the **present thread**: each iteration splices
`handoffQueue` into the private `jitterBuffer` (`std::deque`) and pops frames when due.

```
splice: handoffQueue → jitterBuffer, up to DECODER_RESERVE_CAPACITY
        (drop frames with producedGen < presentGen)
front-purge: drop jitterBuffer heads with producedGen < presentGen
DropStaleJitterFrames(): bulk-drop heads more than HARD_THRESHOLD behind clock (not paused or trick)
loop:
  if devicePaused and not head.stillPicture:     break              // Freeze: hold, clock pinned
  if display mode change pending:                break              // display refuses frames
  if trick || freerun || pendingDrops || !audio: SyncAndSubmitFrame(head)    // due-gate bypassed
  if stillPicture:                               SyncAndSubmitFrame(head)    // submitted unsynced
  clock = GetClock()
  if clock == NOPTS:                                                // audio not yet anchored
      hold ≤ DECODER_NO_CLOCK_HOLD_MS once audio was queued since the Clear()
      (escape if jitterBuffer near cap), else no-clock freerun submit
  if display queue not empty:                    break              // release into an empty queue
  dueIn = headPts − clock − latency
  if dueIn < −frameDuration and jitterBuffer.size() > 1: drop head; continue // over a frame late
  wake  = GetWakeThreshold90k()                                     // half a refresh period
  if dueIn > wake:
      if dueIn > DECODER_DRAIN_FUTURE_MAX_MS: drop head; continue   // PTS discontinuity
      else:                    break                                // hold (still frame) until due
  else:                        SyncAndSubmitFrame(head)
```

These guards prevent startup, re-anchor and pause stalls:

- **Future limit (`DECODER_DRAIN_FUTURE_MAX_MS = 3 s`).** A head more than 3 s ahead of the audio
  clock is a PTS discontinuity (post-ATTA anchor mismatch, broadcast PCR break, post-seek backlog)
  and dropped. Smaller offsets stay paced.

- **Still-frame hold.** A head beyond the wake threshold but under 3 s ahead, as after a seek or
  trick exit, is held until the freshly anchored clock reaches its PTS, while the freerun frame
  shown after the `Clear()` stays on screen: a brief freeze, not a crawl. A hold outside the
  corridor zeroes `lastDrainMs`, so the resume does not count as a starvation miss.

- **No-clock hold (`DECODER_NO_CLOCK_HOLD_MS = 1.5 s`).** While `GetClock()` is NOPTS (audio priming
  after a `Clear()` or seek), the drain *holds* the buffer. Free-running it at VSync rate would land
  the head far ahead the moment audio anchors, as a TS carries a picture up to ~1 s before its
  audio. If `jitterBuffer` fills up to one batch short of `DECODER_RESERVE_CAPACITY`, it submits
  anyway, so a fast HW decoder cannot overflow while audio fails to start.

  The hold begins only with the first audio packet queued since the `Clear()`: a stream without
  audio (a DVD's silent clip) has no clock to wait for, and a silent lead-in must not use the hold
  up. A still picture (`StillPicture()`) is never held, not even by a pause, since
  `SyncAndSubmitFrame()` submits it unsynced anyway. The still mark rides on each frame, as the
  decoder leaves still mode right after the drain that brings the picture out.

- **Reserve cap (`DECODER_RESERVE_CAPACITY = 64`, ~1.3 s at 50 fps).** A PTS marching ahead of a
  stuck but valid clock would grow `jitterBuffer` without bound, so the splice stops at the cap and
  the decode thread waits. The cap also bounds GPU memory: each held frame pins a 4K NV12 surface
  (~12 MB), so 64 frames are ~0.8 GB GTT, still far more than VPP variance (under 40 ms) needs. If
  replay shows soft- or hard-behind drops, suspect `vaDriverMutex` contention from continuous
  decode; raising the cap trades GTT for headroom.

`Freeze()` (pause) stops the drain directly: while `devicePaused`, the loop breaks without
submitting, so the head's PTS cannot drift against the pinned audio clock (Architecture invariant
1), and `Play()` lifts the hold and the pin together. `devicePaused` is the presentation hold, not
VDR's paused flag: VDR starts slow motion from a pause without `Play()` (`TrickSpeed()` lifts the
hold) and pauses it again with a bare `Freeze()`, which must stop the picture, trick play included.

A display mode change holds the drain in the same way: from the request until the modeset is done
(~250 ms) the display drops its queue and refuses frames. A video-only stream would lose them at
decode speed and play fast; with a clock, held heads that fell behind meet the due-gate. The decode
thread waits too, as the display rejects frames sized for the outgoing mode.

**Release into an empty queue only.** The display queue is past every sync decision and drains at
the arrival rate, so extra depth would stay as lag that `rawDelta90k` never sees: an audio-clock
jump adds a frame, a mode switch at stream start several. The lookahead therefore stays in
`jitterBuffer`. There a head more than one frame late is dropped while a successor is at hand, so
even a lag inside the corridor, which the EMA leaves alone, is gone at the next frame. The margin is
a full frame, as a late frame is the better picture until its successor is due. The release
threshold is half a refresh period, so frames longer than a period (25p on 50 Hz) still land on the
nearest vblank. While the queue is occupied, the estimate is a vblank short, so the presenter sleeps
until just after the display's predicted next pick (`GetPickDelay90k()`).

### Drain bypasses

The due check is bypassed for:

- **Freerun** (`freerunFrames > 0` after `Clear()`, trick exit or an audio codec change), for an
  instant first picture.
- **`pendingDrops`** of a soft- or hard-behind burst or a catch-up follow-up: one drop per drain
  iteration until exhausted.
- **Trick frames and still pictures** (see [Sync bypass](#sync-bypass)).

`DropStaleJitterFrames()` runs at the top of every drain pass, as a bulk drop is cheaper than
routing each stale head through catch-up.

### Steady-state `buf` depth

`buf`, the `jitterBuffer` depth at log emission, reflects the arrival rate minus the gate's release
rate.

- **Live TV.** `GetClock()` lags wall time by about the ring fill, `AUDIO_ALSA_START_MS` (300 ms,
  see [Ring cushion](#ring-cushion)), and head frames wait until the lagged clock catches them:
  `buf ≈ (ringFill + broadcastLead) / frameDuration`. Higher-bitrate streams ship more lead and run
  deeper; with 4K VBR `buf` can swing by ~1 s within seconds, as bitrate peaks stall packet arrival.
- **Replay, cold start.** dvbplayer bursts disk reads to refill an empty PES ring, so the decoder
  builds a backlog of ~40–60 frames; then dvbplayer throttles to playback rate and `buf` stays
  there.
- **Replay, post-`Clear()` (skip / track switch).** The PES ring is drained and dvbplayer feeds at
  real time from frame zero, so `buf` stays near 0.

### Audio packet queue (`aq`)

`aq` is the FIFO between `EnqueueData()` / `EnqueuePacket()` and the audio thread. Its healthy depth
depends on the input path; the real audio cushion is always the ALSA ring.

- **Live**: packets arrive at real time and are written at once, so `aq` sits at **0**. A
  persistently higher value means the audio decoder falls behind real time (CPU contention, ALSA
  write stall).
- **dvbplayer replay**: the feed is held back once `aq` reaches `AUDIO_QUEUE_HIGHWATER` (10), so it
  stays near or below that.
- **Mediaplayer**: the single-cursor demux reads far faster than real time until the audio feed gate
  stops it, and the audio thread takes no packet before the ring has `AUDIO_ALSA_WRITE_ROOM_MS` of
  room. `aq` therefore sits **pegged at `AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER` (32) by design**: that
  is the pre-read lead, not a decoder falling behind.

### Ring cushion

`AUDIO_ALSA_BUFFER_MS` (800 ms) sizes the ALSA ring, but `AUDIO_ALSA_START_MS` (300 ms), the fill
the DAC starts at, sets the level it runs at. A live feed arrives at exactly 1x, so **whatever is in
the ring at the start is the average level for the rest of the stream**; it never grows back. Around
it the level sawtooths with the arrival granularity, because a DVB audio PES carries up to eight
frames: 192 ms in a 4608-byte MP2 payload, 160 ms in a 7680-byte AC-3 payload, each arriving one
period after the last.

The cushion has to clear one PES period plus arrival jitter. With a 133 ms start threshold the level
grazes **8–19 ms** on every PES cycle, and a single late payload underruns it: `snd_pcm_writei`
returns `-EPIPE`, `snd_pcm_recover()` re-prepares, and the DAC stays silent until the threshold
refills. Sound then drops out briefly ~0.5–1 s after a channel switch. The recovery is logged
(rate-limited); otherwise only `state: XRUN` in `/proc/asound/card*/pcm*p/sub*/status` shows it. At
300 ms the level stays above ~200 ms.

The cost is paid once per stream start: DAC and A/V lock come ~150 ms later than with 133 ms. Volume
changes also take up to one ring fill to become audible; mute does not, as `DropOutput()` drops the
ring.

## Display prerender

`SyncAndSubmitFrame` hands the chosen frame to `cVaapiDisplay::SubmitFrame`, which pushes it onto
`pendingFrames` (a `std::deque` of depth `DISPLAY_PRERENDER_CAPACITY = 8`). The display thread pops
one per VSync, maps it via VAAPI→PRIME and commits it via DRM atomic. With all slots full,
`SubmitFrame` **blocks** (up to `DECODER_SUBMIT_TIMEOUT_MS`, 100 ms), which paces the present
thread, and through the handoff the decoder, to the display refresh rate.

Synced play keeps at most one frame queued (see [Jitter buffer](#jitter-buffer-unified-drain)). The
deeper slots serve freerun, no-clock and trick play, which this backpressure paces.

### Queue underrun detection

On a VSync without a fresh frame, the display thread re-presents the previous buffer to keep the
flip cadence and OSD updates alive. Each re-present streak is measured in **wall-clock**, not in
VSyncs, so the printed duration is true even when the loop is preempted or page-flip events arrive
late.

`UnderrunTracker` holds the state of the current streak:

- `gapStartMs`: its first re-present; `0` means "none yet".
- `peakGapMs`: its length so far.

`RepeatFrame()` counts a re-present only after a fresh commit since the last `Clear()`
(`lastFrameCommitMs`), and outside trick play, sync sleep, pause, warmup grace and painted frames
(still picture, notice, black frame), which are held on purpose and reset the tracker:

1. Set `gapStartMs` to now if it is `0`.
2. If the gap is shorter than `DISPLAY_UNDERRUN_IDLE_MAX_MS` (10 s), update `peakGapMs`; if it has
   also reached the threshold and the log cooldown (`DISPLAY_UNDERRUN_LOG_MS`, 2 s) elapsed, log
   `no new frame for Nms -- empty_vsyncs=M`, where M counts such VSyncs since the display thread
   started.
3. Else treat it as paused / stopped: clear `peakGapMs` but keep `gapStartMs`, so a long pause does
   not start a new gap at every VSync.

The threshold is the time of `DISPLAY_UNDERRUN_MIN_VSYNCS` (`DISPLAY_PRERENDER_CAPACITY + 2`)
VSyncs, at 50 Hz `10 × 20 ms = 200 ms`. The `+2` allows one VSync of natural prerender absorption
and one hiccup. The next fresh commit logs a `peakGapMs` from it on as
`new frames again after Nms -- empty_vsyncs=M` and resets the tracker.

A stream switch and a display mode change reset it too, so that they do not surface as a fake
underrun. A `DISPLAY_FLIP_STUCK_MS` (200 ms) watchdog clears `flipPendingSinceMs` if the kernel
swallows the page-flip event.

While the display thread itself stands still, as in a GPU hang, it counts no gap. Its next round
logs `picture frozen for Nms` once that took `DISPLAY_FREEZE_LOG_MIN_MS` (3 s).

### Warmup grace

For `DISPLAY_WARMUP_GRACE_MS` (3 s) after the decoder resumes from idle, the underrun gate is
suppressed; otherwise every `Clear()` would log a spurious underrun while the filter graph rebuilds
and the audio clock anchors. Every display mode change or restore (`RestoreDisplayMode()`) arms the
grace, and so does a fresh commit when:

- `lastFrameCommitMs == 0` (reset by a `Clear()`), or
- `nowMs − lastFrameCommitMs` > `DISPLAY_WARMUP_WINDOW_MS` (500 ms): an idle resume without
  `BeginStreamSwitch` (track switch, post-trick re-anchor).

The 500 ms window only arms this grace; the 10 s idle limit above gates the log.

## Picture in picture

The window has no sound, so it takes no part in the A/V sync: `cVaapiPip` paces it by the system
clock, and the main picture never waits for it.

- **Schedule** (`QueuePicture`): the first picture is shown at once and the schedule starts
  `PIP_START_DELAY_MS` (500 ms) behind it, which evens out the bursts of a variable bit rate. A
  picture more than `PIP_LATE_MAX_MS` late or `PIP_EARLY_MAX_MS` early (a gap, a PTS jump, the drift
  of the clocks) starts a new one. The display gets each picture `PIP_LEAD_MS` ahead of its time;
  until then a backlog stays compressed in the receiver.
- **Choice** (`AdvancePipLocked`): every VSync shows the newest due picture. A due time close to the
  VSync would jitter between two of them, so a picture may come `DISPLAY_PIP_DUE_TOLERANCE_MS` early
  once its predecessor has had its time, and otherwise as much later.
- **Commit** (`BlendPip`): the VPP draws the window into the main picture's frame, so both share one
  commit. A VSync without a new main picture (pause, trick play, radio) repeats the last one under a
  changed window (`PresentPipChange`).

## Lifecycle

| Event                            | EMA                         | Jitter buffer                 |
| -------------------------------- | --------------------------- | ----------------------------- |
| Plugin start                     | invalid                     | empty                         |
| Channel switch (`Clear()`)       | reset                       | flushed, freerun armed        |
| Catch-up enter                   | not updated                 | drained silently to alignment |
| Catch-up exit                    | reset                       | one frame submitted normally  |
| Soft drop                        | reset                       | N frames dropped              |
| Soft sleep                       | `−= measured`               | unchanged                     |
| Hard-behind                      | reset                       | N frames dropped              |
| Hard-ahead (replay)              | reset                       | unchanged                     |
| Hard-ahead (live)                | `−= measured`               | unchanged                     |
| Trick entry (FF/REW/slow REW)    | reset                       | purged, no freerun            |
| Slow-forward entry (from pause)  | unchanged                   | kept, filter graph too        |
| Trick exit → normal (`Play`)     | reset                       | purged, freerun armed         |
| Pause / resume (`Freeze`/`Play`) | unchanged                   | held; queues and ring kept    |
| Audio codec / track change       | reset by freerun            | kept, freerun armed           |
| PCM channel-layout change        | unchanged                   | kept, clock re-anchors        |
| Mediaplayer seek                 | reset, seeded from the hint | flushed, freerun armed        |
| Mediaplayer trick entry/exit     | reset                       | flushed, re-anchored          |
| Mediaplayer playlist advance     | reset on reopen             | flushed, freerun armed        |

Only the [correction regimes](#correction-regimes) touch the cooldown. **Slow-forward entry** keeps
the reserve, because VDR reads on where the pause stopped and never resends it; pacing by PTS
distance × slowdown plays the reserve's field-rate frames and later ones at one speed. A pause
likewise loses nothing; a trick started from it drops the audio and ends the hold.

An **audio codec / track change** keeps the buffer, ~1 s of still-valid video that catch-up realigns
silently against the new clock. The same path runs mid-stream when the audio sink forces a re-detect
after repeated decode-failure cascades without a decoded frame
(`cAudioProcessor::TakeCodecRedetect`, a misdetected or changed codec): the device resets the audio
codec, runs `Clear()` on the sink and calls `NotifyAudioChange()`.

A **mediaplayer seek** calls `cVaapiDevice::FlushForSeek()`, which fans out to
`decoder->FlushForSeek()` and `audioProcessor->Clear()`. It drains like a channel switch, the filter
chain included (a rebuild takes ~5 ms): a deinterlacer would still show a picture from before the
seek and blend it into the next one. Only the converged A/V offset survives, as the fast-start seed.
Opening or closing an entry (playlist advance does both) uses `ClearForMediaplayer()`, which keeps
nothing. `OpenCodecWithInfo()` then tears the codec down fully when codec, HW/SW backend or
extradata differ.

Every **mediaplayer trick transition** re-anchors at the shown position via `SeekToMs()`, the same
path as a seek. This is mandatory: exits and fast/reverse entries purge the decoded reserve (the
`clearGen` bump in `SetTrickSpeed()` / `PerformTrickExit()`), so the demux cursor is a reserve
depth ahead of what the viewer saw, and the pre-trick audio queue must never play into a trick. Two
exceptions:

- An exit followed at once by another repositioning command (jump keys, playlist advance,
  audio-track switch) skips the re-anchor (`ExitTrickInPlace`): that command's own seek or reopen
  does it.
- A **failed** seek on fast-forward or reverse entry, or in a reverse step, leaves trick mode
  (`AbortTrick`) instead of running it on the wrong timeline or retrying forever. After a failed
  slow-forward entry or exit seek, playback continues from the demux cursor.

Fast and slow reverse feed isolated keyframes by stepping `av_seek_frame` backward, as there is no
VDR index file, paced through `IsMediaplayerTrickDue()` (trick timer plus the one-deep trick queue,
as on the PES path). No trick mode feeds audio or subtitle packets; `GetLookahead90k()` returns
NOPTS outside normal play for the same reason.

VDR's dvbplayer feeds keyframes only in fast forward too, as `HasIBPTrickSpeed()` stays false. Fed
with every frame it reads ahead of the screen, and `Play()` would wait for the next keyframe. With
either player `Play()` resumes at the picture shown: `GetLastPts()` moves on only after its
predecessor's hold.

## Stream start

After a zap a viewer waits for the tuner or stream join (outside the plugin: SAT>IP, multicast,
HTTP), the next keyframe (a random position inside the GOP), the pipeline's own startup, and the
moment picture and sound run together. These rules in `cVaapiDevice::PlayVideo` / `PlayAudio` keep
the plugin's share to a few tens of milliseconds:

- **The first keyframe PES opens the codec, unconditionally.** `DetectVideoCodec` only fires on a
  parameter-set-bearing keyframe PES, so whatever it accepts is the first decodable picture of the
  new stream. Never add a guard that waits for a second detection when the codec stays the same: it
  would cost a full GOP on every such switch (0.6–0.9 s on DVB, several seconds on long-GOP IPTV),
  and the old-channel residue it would catch cannot occur in VDR 2.x transfer mode: the old player
  is detached and `PlayTs(NULL)` resets the TS→PES assemblers before the tuner is re-pointed, the
  new player attaches only after the new receiver exists, and the dvb/satip/iptv devices clear their
  TS rings in `OpenDvr()`.

- **The first keyframe's access unit is released as soon as its PES is complete** (live only, once
  per codec open). `av_parser_parse2` holds an AU back until the next AU's start code arrives, for
  the first picture one frame period on DVB and a whole delivery burst on IPTV. In a TS the PES
  boundary is the AU boundary, and VDR chunks an oversized picture into PES packets of at least
  0xFFF0 + 6 bytes (remux.c `MAXPESLENGTH` plus the header), so any shorter video PES ends its
  picture. `PlayVideo` then calls `cVaapiDecoder::ReleaseAccessUnit()`, which drains the parser and
  recreates it (a flushed `AVCodecParser` keeps a stale `frame_start_found` and would cut the next
  AU at its first NAL). Replay is excluded, as the pre-TS PES recording format splits a picture
  across many small packets.

- **Audio confirms from two frames, not necessarily two PES.** One frame can misdetect, so the codec
  needs two corroborated ones, and an in-session `AUDI N` track switch can deliver one complete PES
  of the *old* PID first, which is why the 2-of-2 rule spans payloads. On a **fresh stream**
  (`audioFreshStart`, armed by `SetPlayMode()`) nothing stale can precede the first PES. There a
  `chained` detection, two frame headers linked by an exact frame-length step inside one payload,
  confirms at once and opens the codec ~25–100 ms sooner (the trace says `detection=chained`).
  Weaker evidence (exact fill, Dolby head-span, DTS/TrueHD lone sync) keeps 2-of-2, but the
  candidate PES is held and fed once confirmed, so the wait costs no audio and the ALSA start
  threshold fills one PES sooner. In-session track changes disable both fast paths and drop the
  candidate. The test is "this stream has already delivered an audio PES" (`audioPesSeen`), not "a
  codec was confirmed", as a track change inside the detection window is in-session too.

- **A Dolby track switch outruns VDR's own PID switch.** VDR fires `SetDigitalAudioDevice(true)`
  *before* it assigns `currentAudioTrack` (device.c), so `PlayTs()` keeps routing the **old** PID
  while the plugin's handler runs, tens of milliseconds if `cAudioProcessor::Clear()` waits for
  `alsaMutex`. Those complete PES would win the 2-of-2 vote for the old codec, and the wrong decoder
  would starve on the new bitstream for seconds, until the cascade escalation re-detects. A DVB
  Dolby track always rides in `private_stream_1`, so `PlayAudio()` drops audio PES with any other
  stream id until the switch lands, bounded by `DEVICE_TRACK_SWITCH_GRACE_MS` (500 ms) so that an
  unusual mux costs a hiccup, not the audio. The gate arms only for an **in-session** switch
  (`audioPesSeen`) and looks only at payloads `ParsePes()` accepted, so the PES-shaped garbage of an
  encrypted channel whose CAM has no keys yet cannot time it out. Every other track hook fires
  *after* the assignment, where at most the one PES already complete in `tsToPesAudio` is stale; the
  2-of-2 rule covers that.

The rest is inherent. Decode, VPP build and one VSync take a few tens of ms on progressive channels;
on 1080i a temporal deinterlacer first waits for its reference frames (the VAAPI one never shows the
very first picture, `bwdif` shows it one input later). Then comes the **still-frame hold**: the
first frame is shown unpaced (freerun) the moment it exists, but the audio of its PTS has not
arrived yet. A DVB mux sends video ~0.5–1 s ahead of its PTS and audio only ~0.1–0.2 s, so the
picture freezes for roughly `videoLead − audioLead + AUDIO_ALSA_START_MS` (typically 0.6–1.0 s; the
last term is the [ring cushion](#ring-cushion)) until the audio clock reaches it, and motion starts
A/V-locked. No player can start synced motion before that audio arrives; muting, or crawling the
video, would be worse.

### Before the stream reaches the plugin

VDR attaches a newly launched player only from its main loop, and `cTransfer::Receive()` discards
the new channel's TS until then. That pass can come late: after a key zap the loop first draws the
channel banner (a skin's signal bars block in `FE_GET_PROPERTY`), after an SVDRP or plugin switch it
sleeps in `cRemote::Get(1000)`.

`cVaapiStatusListener` (device.cpp) therefore attaches the transfer player from
`cStatus::ChannelSwitch()`, which VDR fires inside `SetChannel()` right after `cControl::Launch()`;
the main loop's attach becomes a no-op. This also closes a race: on a primary device without a tuner
`HasProgramme()` is true only once a player is attached, so the main loop could re-switch a channel
caught in that gap. Time is gained only where the first packet arrives before the banner is drawn
(SVDRP, fast sources); a slow tuner or CAM hides the gap.

## End of stream

A replay ends when the pipeline has played out, not when the last packet was accepted: decode queue
(~4 s), reserve (~1.3 s), prerender slots, the frame awaiting its flip and the ALSA ring (up to
800 ms) still hold material. Both players drain through the same pair, `RequestEosDrain()` to start
and `GetPendingPlayoutDepth()` to count what is left, and stop at depth 0:

- **VDR replay** (API ≥ 30014): `cDvbPlayer` polls `cDevice::Drain()` every few ms once its file is
  exhausted. `Drain()` first delivers the PES VDR holds back (a video PES is complete only at the
  next payload start, which never comes at EOF), then calls `DrainDevice()`. That requests the drain
  once, as a repeat would re-arm the codec drain and pin the depth above 0. `Clear()` and
  `SetPlayMode()` cancel it; a PES accepted afterward re-arms it, because a growing recording can
  hit eof and resume without a `Clear()`.
- **Mediaplayer**: `DrainTailAtEof()` waits on the same depth at real-time pace and gives up on a
  user command, a stall (`MEDIAPLAYER_DRAIN_STALL_MS`, 1.5 s without progress) or the hard cap
  (`MEDIAPLAYER_DRAIN_TIMEOUT_MS`, 20 s).

The drain releases the AU the video parser withholds, sends the codec its NULL packet once the queue
is empty and flushes the filter chain (a temporal deinterlacer holds the last frame). Audio flushes
parser, codec and resampler the same way and calls `snd_pcm_start()` on a ring still below its start
threshold, since no further write will push it over. The codec drain counts as pending until its
frames reach the reserve, and a popped display frame until its flip lands, so no poll reads 0 with
work in flight.

Audio usually ends first (mux interleave); its clock then keeps extrapolating past the last sample
instead of going stale, so the video tail stays paced. A pause in the tail defers the audio drain
until the pause ends, or the drain would unpin the clock and the video tail would read as late.
`Play()` lifts the pin itself, as no write follows that could. A trick entered from the pause ends
it through `DropOutput()`, or slow motion to the end would never report the drain done.

With [tracing](#tracing) on, the log shows `EOS drain requested` (mediaplayer:
`EOS tail drain requested`), `codec drain`, `audio: EOS drain` and the cancel / re-arm lines. Always
logged, once per end, is `EOS drained -- last frame on screen Nms after the request`, or in the
mediaplayer `EOS tail drained after Nms` / `EOS tail drain abandoned after Nms` with the cause.

## Tracing

The A/V-sync narration and the stream-start milestones go through `tsyslog()` (`src/common.h`), a
gate on top of VDR's `dsyslog`, so **both** switches have to be on:

- the plugin's `-t` / `--trace` startup option, or `svdrpsend PLUG vaapivideo TRACE on` at runtime
  (`TRACE off` turns it off, `TRACE` alone reports the state), **and**
- VDR's `-l 3` log level.

Gated are the per-event correction lines, `sync freerun (no clock)`, the
[stream-start trace](#stream-start-trace), the [end-of-stream](#end-of-stream) narration and the
commands another plugin sends through the Mediaplayer-Control service (a refused one logs without
tracing).

Not gated are the periodic [sync line](#diagnostic-log) `sync -- d=…`, whose `miss` / `drop` /
`skip` counters sum up the gated lines, `catch-up cycling sustained` / `settled`,
`handoff overflow`, the EOS outcome, and every warning and error, so a real fault reports itself.

The gate exists because the correction lines are per-frame. A sustained mismatch would write ~50 of
them a second from the thread that has to hit VSync, and that syslog I/O is itself a pacing hazard.
With tracing off the arguments are never evaluated.

## Diagnostic log

```
sync -- d=+4.8ms avg=+4.9ms av=+812ms lat=27ms buf=40 aq=0 miss=0 drop=0 skip=0
```

- **`d`**: mean of `rawDelta90k` since the last line; comparable to `avg`.
- **`avg`**: EMA-smoothed delta, which drives every soft correction.
- **`av`**: the multiplex's A/V interleave (see [Stream-start trace](#stream-start-trace)), a feed
  property and **not** the lip-sync error (that is `avg`). On live TV it wanders by several hundred
  ms with the encoder's buffer, and `buf` follows it.
- **`lat`**: `GetSyncLatency90k()`, the time to scanout plus the active operator knob; follows the
  vblank phase.
- **`buf`**: `jitterBuffer` depth in frames at log emission.
- **`aq`**: audio packet queue depth.
- **`miss`**: drain gaps over 2 × the output frame period since the last line, i.e. upstream
  starvation. Deliberate sync sleeps (`sleptInLastSubmit`), trick-play holds and the first
  `DECODER_DRAIN_MISS_GRACE_MS` (3 s) after a flush are excluded, the latter as transition cost
  (filter rebuild, mode-switch HDMI retrain, audio re-anchor).
- **`drop`**: frames dropped (video behind) since the last line: soft-behind, hard-behind, catch-up,
  stale-jitter, late heads and pending-drop bursts combined.
- **`skip`**: render delays (video ahead) since the last line: soft sleep and hard-ahead combined.

`d ≈ avg` means the EMA has converged. The line is suppressed during warmup; a request pending from
before fires on the first post-warmup frame. Emission is event-driven: a 2 s timer only *evaluates*.
A line goes out when a counter ticked (`miss` / `drop` / `skip`), when `avg` drifted ≥ 1 ms from the
last emitted line, on a forced request (`Clear()`, trick transitions, audio change, a catch-up
wait), or on the heartbeat (1 min, or 30 s with [tracing](#tracing) on). Skipped evaluations keep
accumulating, so `d` covers the time since the last *emitted* line. The gated
`sync freerun (no clock)` line follows the same heartbeat, as freerun is a state and not an event.

**Healthy steady state:** `avg` inside `±CORRIDOR`, `d ≈ avg`, `miss = drop = skip = 0`. `buf`
varies by input path ([live and replay](#steady-state-buf-depth); mediaplayer: near the reserve
cap), and so does `aq`, the [audio packet queue](#audio-packet-queue-aq).

With [tracing](#tracing) on, each soft / hard event also logs its own line naming the cause
(`soft-ahead`, `soft-behind`, `hard-ahead live`, `hard-ahead replay`, `hard-behind`,
`stale-jitter bulk`, `catch-up entered (spike|warmup|sustained)`, `catch-up complete`,
`head too far in the future`).

### Steady-state offset

The EMA does **not** settle at zero, and the non-zero baseline is **not** drift. The controller
leaves it alone, since correcting a non-drifting bias only introduces visible jank. It depends on
what paces the decoder:

- **Gate-bound** (live TV, or replay with a decoded reserve): the drain releases a frame up to half
  a refresh period before its estimated scanout and drops it only once more than a frame late, so
  `d` settles between `−frameDuration` and `+period/2` (−20…+10 ms at 50 fps on 50 Hz). The position
  in that window is the audio-clock/vblank phase: fixed within a stream at matched rates, different
  per start. `d` is the predicted offset on screen, the knob already applied; a commit that misses
  its vblank shows the frame one period later than predicted.
- **Throughput-bound** (replay post-`Clear()`, `buf ≈ 0`): `d ≈ −frameDuration` (~−20 ms at 50 fps).
  Each frame is submitted as soon as it is decoded, when the audio clock has already passed the
  latency target. The late-head drop needs a successor and stays out; `CORRIDOR` leaves ~30 ms of
  headroom before slow crystal or pipeline drift could trip soft-behind.

To re-center either, tune `PcmLatency` / `PassthroughLatency`. A **positive** value subtracts more
from `rawDelta90k` and releases each frame at an earlier audio-clock value: it delays audio relative
to video.

## Stream-start trace

With [tracing](#tracing) on, every stream start
(`SetPlayMode(pmAudioVideo / pmVideoOnly / pmAudioOnly*)`: channel switch, replay start, mediaplayer
open) arms a one-shot trace in device, decoder, audio processor and display (`StreamStartTrace` in
`src/common.h`, lock-free; `pmNone` disarms it). Each reports its first milestones once, as `+N ms`
after the common switch epoch, so one journal excerpt shows where the latency went:

```
device:  trace +1682ms first video PES -- pts=… bytes=1746
device:  trace +1868ms first audio PES -- pts=… bytes=3840
device:  trace +2012ms opened audio codec mp2 -- output=PCM detection=chained pts=…
audio:   trace +2012ms first ALSA write -- pts=… frames=1152 delay=1193
audio:   trace +2190ms DAC running -- pts=… ring=302ms, clock anchored
device:  trace +2352ms first keyframe PES -- codec=h264 pts=… video_pes=40
device:  trace +2353ms opened video codec h264 -- profile='High' bits=8 pts=…
decoder: trace +2357ms first decoded frame -- pts=… size=1280x720 type=I key=yes packets=1
         filter=pending
decoder: trace +2399ms first frame presented (freerun) -- pts=… clock=… video_ahead=+748ms
         buf=0, still-frame hold …
display: trace +2411ms first frame committed to CRTC -- size=1920x1080
decoder: trace +3170ms A/V locked -- pts=… av=+812ms lat=20ms raw=+17ms buf=31 vbuf=620ms abuf=302ms
```

- `first video PES`: the tuner / stream delivers. The gap to `first keyframe PES` is the GOP
  position (`video_pes=N` pictures were skipped).
- Keyframe → `committed to CRTC`: the plugin's own startup cost. `packets=N` on the first decoded
  frame exposes the decoder's reorder delay; `filter=pending` means the VPP graph was built for this
  frame (the `filter: built graph` line follows).
- `DAC running`: sound becomes audible and the audio clock anchors; nothing is paced before it.
- `video_ahead` on the first presented frame predicts the still-frame hold.
- `A/V locked`: the first frame the audio-clock gate released, where motion starts in sync (see
  [Stream start](#stream-start)); everything before it was freerun.

The `A/V locked` line reports:

- **`av`**: the **multiplex's** A/V interleave: when an audio AU arrives, how far ahead the video
  feed already is (+ = video ahead). Several hundred ms are normal on DVB: it is the encoder's video
  buffer delay, not a fault.
- **`lat`**: the compensation in force, as in the [sync line](#diagnostic-log).
- **`raw`**: the residual the sync gate acts on, `videoPTS − audioClock − lat`, as in the correction
  lines; `d` is its mean.
- **`vbuf`** / **`abuf`**: the cushion on both sides, the jitter buffer (`buf` frames × the output
  frame duration) and the unplayed ALSA tail (end-of-queued PTS minus the DAC clock, so it covers
  PCM and passthrough alike). A lock with `vbuf` near one frame or `abuf` near zero is about to
  underrun. `abuf` reads 0 while the clock has not anchored or after a mute / trick-mode drop
  emptied the ring.

`av` describes the *stream*, `lat` and `raw` the *pipeline*. The jitter buffer has to absorb `av`,
so `vbuf` grows to roughly that size while the pipeline waits for audio. `raw` near zero with a
large `av` is healthy; a large `lat` holding a small `raw` means the operator knob carries the
stream.

`cVaapiDecoder::NoteAudioPts()` samples `av`, called by the device from both audio feed paths
(`PlayAudio()` for PES, `SubmitAudioPacket()` for the mediaplayer) against the video feed position
recorded in `EnqueueData()` / `EnqueuePacket()`. All of these are upstream of the codecs, so no
queue depth, buffer, ALSA tail or latency knob enters the figure. `Clear()` resets it, so a
pre-switch interleave is never reported for the new stream.

## Constants

Every tunable is a named `constexpr`, documented where it is defined.

### Rules

- **Scope**: `inline constexpr` in a header when the header or a second file needs it, or when it
  states part of the header's interface (the count of an enum, a default, a spec value, a codec
  table). Otherwise `constexpr` in the anonymous namespace of the one `.cpp` that uses it, in the
  `CONSTANTS` section or at the head of the single helper block it serves. Function-local
  `constexpr` values are `kCamelCase` and need none of the rules below.
- **Doc comment**: each carries one with purpose and unit, as trailing `///<`, `///` above when
  long, or once above a `///@{ … ///@}` group.
- **Prefix**: the module that defines it: `AUDIO_`, `CONFIG_`, `DECODER_`, `DEVICE_`, `DISPLAY_`,
  `FILTER_`, `HYPERION_`, `IMAGE_`, `MEDIAPLAYER_`, `PIP_`, `STREAM_`, `SUBTITLE_`, and `PROBE_` in
  `vaapivideo-probe`. Values fixed by a specification keep its namespace (`CEA_`, `EDID_`, `ELD_`,
  `HDMI_`, `PES_`), under the same name wherever they are needed. Values taken from VDR carry
  `VDR_`, then VDR's own name where it has one (`VDR_SPEED_MULT` is dvbplayer.c's `SPEED_MULT`).
- **Unit suffix**: time `_US`, `_MS`, `_S`, `_90K` (90 kHz PTS ticks, like the `…90k` variables);
  rate `_HZ`, `_KHZ`, `_PPM`; count `_BYTES`, `_FRAMES`, `_PACKETS`, `_PIXELS`, `_SAMPLES`,
  `_SURFACES`, `_VSYNCS`; other `_NITS`, `_PERCENT`. A pixel size is named for its dimension
  (`_WIDTH` / `_HEIGHT`) and counts as unitless (`CONFIG_VIDEO_WIDTH_MAX`).
- **Kind suffix**, where the kind says more than a unit: `_CAPACITY` the size of a queue, buffer or
  slot table; `_COUNT` the number of values of an enum or option, named after it
  (`CONFIG_MAX_REFRESH_MODE_COUNT` counts `MaxRefreshMode`); `_HIGHWATER` a feed gate; `_LIMIT` a
  budget of retries, iterations or threads.
- **Qualifiers**: `_MIN` / `_MAX` / `_DEFAULT` come right before the unit
  (`DECODER_SYNC_CORRECTION_MAX_MS`, `MEDIAPLAYER_LOOKAHEAD_MAX_90K`), or last for a unitless value
  (`CONFIG_ZOOM_LEVEL_MAX`).
- **Order**: a long `CONSTANTS` section is divided by the topics of its header, in their order, a
  short one not at all. Inside a group by name, a `_MIN` / `_MAX` / `_DEFAULT` family in that order.
  A derived value follows its base and an enum's `_COUNT` its enum; the values of a specification, a
  bit set or a scale keep their own order.
- **Exceptions**: plugin-wide values in `common.h` carry no module prefix (`PLUGIN_NAME`,
  `SHUTDOWN_TIMEOUT_MS`), nor does `PTS_TICKS_PER_MS` (config.h), where `_MS` means *per*
  millisecond. The stream-start milestone bits of every module share `TRACE_` and close its
  `CONSTANTS` section. `AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER` names its scope after the gate suffix.

### Values

The tables list the constants that define latency, buffer depth and when the sync controller acts;
the rest (log cadences, poll slices, retry budgets, watchdogs) is documented only at its definition.
Each constant lives in the module its prefix names, in the header when shared, else in the `.cpp`.
Tables and rows are sorted by name.

**Audio clock and ring** — see [Ring cushion](#ring-cushion) and
[Steady-state offset](#steady-state-offset)

| Constant                      | Value | Purpose                                                |
| ----------------------------- | ----- | ------------------------------------------------------ |
| `AUDIO_ALSA_BUFFER_MS`        | 800   | ALSA ring size, an upper bound and not the level       |
| `AUDIO_ALSA_START_MS`         | 300   | Ring fill the DAC starts at, hence the lasting cushion |
| `AUDIO_ALSA_WRITE_ROOM_MS`    | 200   | Ring room awaited, unlocked, before writing a packet   |
| `AUDIO_CLOCK_STALE_MS`        | 1000  | Age of the last write at which `GetClock()` goes NOPTS |
| `CONFIG_AUDIO_LATENCY_MIN_MS` | −200  | Lower bound of both latency knobs                      |
| `CONFIG_AUDIO_LATENCY_MAX_MS` | 200   | Upper bound of both latency knobs                      |
| `PTS_TICKS_PER_MS`            | 90    | 90 kHz PTS clock: ticks = ms × this                    |

The write room lets a backlog fill the ring to 600 ms, and no waiting write locks `Clear()` out.

**Buffers** — see [Decode-ahead reserve](#decode-ahead-reserve),
[Audio packet queue](#audio-packet-queue-aq) and [Display prerender](#display-prerender)

| Constant                            | Value  | Purpose                                        |
| ----------------------------------- | ------ | ---------------------------------------------- |
| `AUDIO_QUEUE_CAPACITY`              | 100    | Audio packets at most (~3.2 s AC-3)            |
| `AUDIO_QUEUE_HIGHWATER`             | 10     | Holds the dvbplayer replay feed (~320 ms AC-3) |
| `AUDIO_QUEUE_HIGHWATER_MEDIAPLAYER` | 32     | Holds the mediaplayer feed (~1 s AC-3)         |
| `AUDIO_QUEUE_TRUEHD_SCALE`          | 38     | Factor on the three bounds above for TrueHD    |
| `DECODER_QUEUE_CAPACITY`            | 200    | Compressed video packets (~4 s at 50 fps)      |
| `DECODER_RESERVE_CAPACITY`          | 64     | Decoded frames ahead (~1.3 s at 50 fps)        |
| `DEVICE_FEED_RESERVE_FRAMES`        | 48     | Mediaplayer demux gate without an audio clock  |
| `DISPLAY_PRERENDER_CAPACITY`        | 8      | Frames queued for scanout, one in synced play  |
| `MEDIAPLAYER_LOOKAHEAD_MAX_90K`     | 135000 | Demuxed audio lead over the clock (1.5 s)      |

- `AUDIO_QUEUE_CAPACITY` absorbs the channel-switch and codec-prime burst; a packet beyond it is
  dropped. The highwater marks never hold live TV. The mediaplayer's is higher, since one demux
  cursor feeds audio and video.
- `AUDIO_QUEUE_TRUEHD_SCALE`: 38 TrueHD access units of 1/1200 s last as long as one 32 ms AC-3
  packet.
- `DECODER_QUEUE_CAPACITY` holds back replay and the mediaplayer; live drops the oldest beyond it.
- `DEVICE_FEED_RESERVE_FRAMES`, 3/4 of the reserve cap, is the only gate a video-only file has.

**Filter pipeline** — see [Graph lifetime and rebuild
debounce](#graph-lifetime-and-rebuild-debounce) and invariant 3 under [Architecture](#architecture)

| Constant                       | Value | Purpose                                           |
| ------------------------------ | ----- | ------------------------------------------------- |
| `DECODER_REBUILD_DEBOUNCE_MS`  | 150   | Quiet window before a requested rebuild runs      |
| `DECODER_REBUILD_DEFER_MAX_MS` | 500   | Cap on the total deferral of a rebuild            |
| `FILTER_RATE_MATCH_PPM`        | 2000  | Rate mismatch (0.2 %) that inserts the `fps` node |

**Jitter-buffer drain** — see [Jitter buffer](#jitter-buffer-unified-drain)

| Constant                      | Value | Purpose                                      |
| ----------------------------- | ----- | -------------------------------------------- |
| `DECODER_DRAIN_FUTURE_MAX_MS` | 3000  | A head further ahead of the clock is dropped |
| `DECODER_NO_CLOCK_HOLD_MS`    | 1500  | Longest wait of video for the audio clock    |

**Sync controller** — see [Correction regimes](#correction-regimes)

| Constant                          | Value | Purpose                                            |
| --------------------------------- | ----- | -------------------------------------------------- |
| `DECODER_SYNC_COOLDOWN_MS`        | 5000  | Minimum soft-correction gap (5 EMA time constants) |
| `DECODER_SYNC_CORRECTION_MAX_MS`  | 200   | Cap on one soft correction (= hard threshold)      |
| `DECODER_SYNC_CORRIDOR_90K`       | 4500  | Soft corridor half-width (50 ms)                   |
| `DECODER_SYNC_EMA_SAMPLES`        | 50    | EMA divisor (~1 s at 50 fps)                       |
| `DECODER_SYNC_FREERUN_FRAMES`     | 1     | Frames shown unpaced after a disrupting event      |
| `DECODER_SYNC_HARD_AHEAD_MAX_MS`  | 500   | Longest live sleep when video is far ahead         |
| `DECODER_SYNC_HARD_THRESHOLD_90K` | 18000 | Hard threshold (200 ms); 2 × enters catch-up       |
| `DECODER_SYNC_HINT_AGE_MAX_MS`    | 5000  | Age limit of the seek snapshot (= cooldown)        |
| `DECODER_SYNC_WARMUP_SAMPLES`     | 50    | Samples averaged to seed the EMA                   |

**Trick play** — both slow directions run at **1/speed of content time**: each step is held for the
PTS distance it covers × the slowdown (2/4/8), whether it carries a 20 ms field, a 40 ms frame, an
~85 ms audio step or a GOP of keyframe stride in reverse. A step without two PTS counts one output
frame forward, or VDR's nominal 0.4 s stride in reverse, so slow reverse shows one picture per
~0.8 / 1.6 / 3.2 s at /2 / /4 / /8. A fast step holds distance ÷ 2/4/8. A speed change, `Play()` or
`Clear()` cuts a running hold short.

| Constant                        | Value | Purpose                                            |
| ------------------------------- | ----- | -------------------------------------------------- |
| `DECODER_REVERSE_STEP_MAX_MS`   | 1000  | Most content a slow-reverse step counts (~one GOP) |
| `DECODER_REVERSE_STEP_MS`       | 400   | Slow-reverse step without two PTS                  |
| `DECODER_TRICK_HOLD_MIN_MS`     | 10    | Floor on PTS-derived holds, against free-running   |
| `DECODER_TRICK_HOLD_MAX_MS`     | 2000  | Ceiling on fast and slow-forward holds             |
| `DECODER_TRICK_HOLD_DEFAULT_MS` | 20    | Fast hold without two PTS (~one field at 50 Hz)    |
| `DECODER_TRICK_QUEUE_CAPACITY`  | 1     | Decode queue and reserve in trick play             |

The ceilings catch PTS discontinuities, which can measure minutes; the queue depth of one shows each
step at once.
