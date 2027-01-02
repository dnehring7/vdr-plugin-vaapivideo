# Coding Rules

Architecture and build: README.md. A/V sync: AVSYNC.md. RAII deleters, `AvErr()`, `YesNo()`:
`src/common.h`; DRM wrappers: `src/kms.h`. Check every change:

```sh
make DEV_WARNINGS=1   # strict build; plain make is for packaging
make lint             # clang-tidy
make indent           # clang-format
make docs             # fails on any undocumented item, enum values too
```

## C++
- Trailing return types everywhere, also `-> void` and on deleted operators.
- `[[nodiscard]]` on every function that returns a value; `noexcept` on destructors, moves and
  trivial const getters.
- `#ifndef` include guards, no `#pragma once`.
- `std::format`, not `snprintf` into a `std::string`; `std::span`, not pointer and size; `std::` for
  C functions.
- RAII owns every resource. Plain `new`/`delete` only for objects VDR owns or takes over;
  `av_*_free()` and C frees only in deleters, destructors and cleanup or transfer paths.
- Check the result of every C API call. No exceptions; VDR has none.
- Return early. `[[likely]]`/`[[unlikely]]` on hot and error paths.
- Lambdas only for tiny local glue; a named function once it is reused, changes state, locks, calls
  a C API or exceeds ~15 lines. Copy an atomic into a `const` before a lambda, to read it once.
- `NOLINT` only where a C API or VDR forces it, with the check's name and the reason.

## Threads and lifecycle
- VDR primitives only (`cThread`, `cMutex`, `cMutexLock`, `cCondVar`, `cCondWait::SleepMs()`,
  `cTimeMs`), never `std::thread` or `std::mutex`.
- `Running()` is not thread-safe: test the atomics `stopping`/`hasExited` (acquire/release).
- `...Locked()` expects its mutex held.
- `Clear()` resets buffers and keeps resources. `Shutdown()` releases everything and logs the
  statistics, once (`stopping.exchange(true)`). The destructor calls it if nobody has.

## Names
- Compact, whole words, the same word for the same thing in every file. Up to ~22 characters,
  constants ~32; longer only to mirror a setup.conf key or an FFmpeg/DRM type.
- The only short forms: `prev`, `Gen` (generation), `Deint`, `Ext`, `ctx`, `ctl` (ALSA), `ret`,
  `err`, `ec`, `fd`, `fb`, `num`/`den`, `src`/`dst`, `prop`, `caps`, `config`, `params`, `info`,
  `spec`, `pos`, `avg`. DRM properties and spec fields keep their names.
- One name per type, as parameter, local and member: `codec` (`AVCodec`), `codecId` (`AVCodecID`),
  `parserCtx`, `colorspace`, `sampleAspect`, `hdrInfo`, `hdrKind`, `hwDeviceRef`, `vaDisplay`,
  `vaConfig`, `vaContext`, `alsaDevice`. A mutex is named after what it guards (`packetMutex`); a
  plain `mutex` is the only one of its struct.
- Classes start with `c`, interfaces with `I`; structs and enums have no prefix. A deleter is
  `Free<Type>`.
- Functions start with a verb, questions with `Is`, `Has`, `Can` or `Wants`. Only a pure mapping is
  named after its result (`HdrModeName()`, `ModeRefreshMilliHz()`).
- Booleans: an adjective or participle without `is` (`clearing`), a noun with it (`isAudio`). Work
  staged for later is `...Pending`, a "logged once" flag `...Logged`.
- A `cTimeMs` member is a `...Timer`, a counter that a log line resets `...sSinceLog`, a constructor
  parameter that would hide its member `<member>Arg`.
- The unit comes last (`Ms`, `90k`, `MilliHz`, `Bytes`), but `...Pts` and `...Dts` are always 90 kHz
  and carry none. `...RefreshMilliHz` is the display's rate, `...RateMilliHz` the content's.
- Constants: `kCamelCase` inside a function or class, else `UPPERCASE`, module first and unit last
  (`DECODER_SYNC_CORRECTION_MAX_MS`); `inline constexpr` in a header, `constexpr` in a `.cpp`'s
  anonymous namespace. Prefixes, suffixes and order: AVSYNC.md "Constants".

## File layout
- Includes: own header, project headers, then `// C++ Standard Library`, `// POSIX`, `// ALSA`,
  `// DRM/KMS`, `// FFmpeg`, `// VAAPI`, `// VDR`.
- **Groups first, sort only inside a group.** A topic has the same label for public methods, private
  methods and data, in every file. Order in a header: CONSTANTS, TYPES, topics, classes. Order in a
  class:
  1. public: special members, NESTED TYPES, LIFECYCLE, topics, STREAM-START TRACE, overrides
  2. private: INTERNAL TYPES, the topics in the same order
  3. data: SYNCHRONIZATION, THREAD CONTROL, the topics again; in a small class just STATE
- A function belongs to the topic it works on, a member to the topic whose functions write it.
  Objects borrowed by several topics are LIFECYCLE data. Only PLAYBACK CONTROL and PLAYBACK STATUS
  collect public functions by what the caller wants; what they work on stays with its own topic.
- A plain struct has its data first, then operators and functions.
- A `.cpp` repeats its header's labels in the same order.
- Functions go by name, constructor and destructor first. Members go by name, brace-initialized.
  Exceptions: lifetime and lock order (a thread comes last), service structs (ABI), and the rows of
  a table, which start with their key.
- File-local code: anonymous namespace next to its use, one per section, no file-scope `static`.
  Order: constants, types, state, functions by name; a helper another one needs stands right before
  its first user. Exported symbols are global, without a project namespace.
- Rulers: `// === LABEL ===` starts a group, a note on the line below; it stands inside an anonymous
  namespace only where that spans the file. `// --- Label ---` divides a group, a plain struct or a
  long function, never alone. In CONSTANTS it repeats the header's topics in their order, or there
  is none at all.
- Settings follow the setup page everywhere (config, `SetupParse()`, `Store()`, README.md): Audio,
  Video, Display mode, Zoom, Picture in picture, Ambient light, General. SVDRP commands go by name.

## Logging
`"vaapivideo/<file>: <event> -- <details>"`, lowercase start and keys, no final `.` or `...`:

```
opened '/video/a.mkv' -- video=h264 audio=aac duration=60000ms
sync drop (soft-behind) -- pts=8100000 raw=-62ms
avcodec_send_packet failed: Invalid argument -- flushing
cannot seek -- live stream
```

- `esyslog`: something failed or is misconfigured.
- `isyslog`: operator facts, once per event (attach, display mode, codec, user action, a fallback
  that changes behaviour).
- `dsyslog`: developer detail, expected or self-healing conditions, repeats of an `isyslog` line.
- `tsyslog`: per-frame A/V narration, the only level for hot paths (AVSYNC.md "Tracing").
- Event: verb first; a state starts with its subject (`VPP`), a VDR call stays `Name(args)`, a
  variant goes in parentheses.
- Details: `key=value`, then `, ` and the cause or consequence in words; `; ` between groups.
- Failures: as above, or `failed to <step>: cause`. Causes: `AvErr(ret).data()`, `vaErrorStr()`,
  `snd_strerror()`, `%m` or `strerror(errno)` for DRM and POSIX.
- Values: `500ms`, `48000Hz 2ch S16_LE`, `1920x1080@50.000Hz`, `yes`/`no`, `a,b,c`; `'...'` around
  names and paths from the user and values with spaces.

## Comments and Markdown
- Compact: why, not what. Each reason once, where it belongs. Identifiers in full, so that a search
  finds them.
- `///` documents, `//` notes. On its own line: full sentences, wrapped at 120 columns. Trailing: a
  fragment without final period, unless it has several sentences. The shared comment of a `///@{`
  group stands above it.
- `make docs` does not report what Doxygen garbles: it joins indented lines, so columns become a
  list, and it turns `--` into a dash, so an option stands in backticks.
- Markdown wraps at 100 columns, table rows too; a long cell becomes a list.
