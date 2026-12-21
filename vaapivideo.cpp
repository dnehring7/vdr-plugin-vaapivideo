// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file vaapivideo.cpp
 * @brief VDR plugin entry point: argument parsing, device lifecycle, and setup-menu registration.
 *
 * Plugin lifecycle (VDR call order):
 *   1. Constructor    -- no hardware touched
 *   2. ProcessArgs()  -- options stored; no hardware
 *   3. SetupParse()   -- once per setup.conf key
 *   4. Initialize()   -- cVaapiDevice created; hardware opened unless --detached
 *   5. Start()        -- attached: confirm primary; detached: arm the attach gate
 *   6. Housekeeping() -- periodic main-loop tick: saves bookmarks staged off the main thread
 *      MainThreadHook() -- every main-loop pass: runs staged mediaplayer service commands, announces its state
 *   7. Stop()         -- plugin cleanup; VDR still owns cVaapiDevice
 *   8. Destructor     -- trivial; VDR destroys cVaapiDevice via cDevice::Shutdown()
 */

#include "src/common.h"
#include "src/config.h"
#include "src/device.h"
#include "src/hyperion.h"
#include "src/mediaplayer.h"
#include "src/osd.h"

// POSIX
#include <getopt.h>
#include <strings.h>
#include <unistd.h>

// DRM
#include <xf86drm.h>

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

// FFmpeg
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wsign-conversion"
extern "C" {
#include <libavutil/log.h>
}
#pragma GCC diagnostic pop

// VDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wvariadic-macros"
#include <vdr/channels.h>
#include <vdr/device.h>
#include <vdr/font.h>
#include <vdr/i18n.h>
#include <vdr/keys.h>
#include <vdr/menuitems.h>
#include <vdr/osd.h>
#include <vdr/osdbase.h>
#include <vdr/plugin.h>
#include <vdr/remote.h>
#include <vdr/skins.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

namespace {

// ============================================================================
// === SETUP PAGE ===
// ============================================================================

/// Label array of a cMenuEditStraItem.
template <size_t N> using MenuLabels = std::array<const char *, N>;

/// "Status<tab><what the Hyperion client does>", with the reason when it fails, for the setup page.
[[nodiscard]] auto HyperionStatusLabel() -> std::string {
    const HyperionStatus status = vaapiConfig.GetHyperionStatus();
    std::string label = std::format("{}\t{}", tr("Status"), tr(HyperionActivityName(status.activity)));
    if (!status.problem.empty()) {
        label += std::format(" ({})", status.problem);
    }
    return label;
}

/// cMenuEditStraItem shows its strings verbatim, so the setup page hands it translated copies of the English
/// label arrays. Both catalogs return pointers that outlive the page.
template <size_t N> [[nodiscard]] auto TranslateLabels(const MenuLabels<N> &labels) -> MenuLabels<N> {
    MenuLabels<N> out{};
    for (size_t i = 0; i < N; ++i) {
        out.at(i) = TrLabel(labels.at(i));
    }
    return out;
}

/// VDR setup page; edits stay in int scratch copies until Store().
class cMenuSetupVaapi : public cMenuSetupPage {
  public:
    /// Loads the live settings into the scratch copies.
    cMenuSetupVaapi()
        // No clamping: cMenuEditIntItem's ctor (base of every cMenuEditStraItem here) clamps *value into range
        // before first use, so even a corrupt atomic cannot index past a label array.
        : editClearOnChannelSwitch(vaapiConfig.clearOnChannelSwitch.load(std::memory_order_relaxed) ? 1 : 0),
          editDeband(vaapiConfig.deband.load(std::memory_order_relaxed) ? 1 : 0),
          editDeepColor(static_cast<int>(vaapiConfig.deepColor.load(std::memory_order_relaxed))),
          editDeinterlaceMode(static_cast<int>(vaapiConfig.deinterlaceMode.load(std::memory_order_relaxed))),
          editDenoiseLevel(vaapiConfig.denoiseLevel.load(std::memory_order_relaxed)),
          editDenoiseMode(static_cast<int>(vaapiConfig.denoiseMode.load(std::memory_order_relaxed))),
          editHdrMode(static_cast<int>(vaapiConfig.hdrMode.load(std::memory_order_relaxed))),
          editHyperion(vaapiConfig.hyperion.load(std::memory_order_relaxed) ? 1 : 0),
          editMatchRefreshRate(vaapiConfig.matchRefreshRate.load(std::memory_order_relaxed) ? 1 : 0),
          editMatchResolution(vaapiConfig.matchResolution.load(std::memory_order_relaxed) ? 1 : 0),
          editMaxRefreshRate(static_cast<int>(vaapiConfig.maxRefreshRate.load(std::memory_order_relaxed))),
          editMinResolution(static_cast<int>(vaapiConfig.minResolution.load(std::memory_order_relaxed))),
          editModeSwitchLiveTv(vaapiConfig.modeSwitchLiveTv.load(std::memory_order_relaxed) ? 1 : 0),
          editModeSwitchMediaplayer(vaapiConfig.modeSwitchMediaplayer.load(std::memory_order_relaxed) ? 1 : 0),
          editModeSwitchReplay(vaapiConfig.modeSwitchReplay.load(std::memory_order_relaxed) ? 1 : 0),
          editPassthroughLatency(vaapiConfig.passthroughLatency.load(std::memory_order_relaxed)),
          editPassthroughMode(static_cast<int>(vaapiConfig.passthroughMode.load(std::memory_order_relaxed))),
          editPcmChannelMode(static_cast<int>(vaapiConfig.pcmChannelMode.load(std::memory_order_relaxed))),
          editPcmLatency(vaapiConfig.pcmLatency.load(std::memory_order_relaxed)),
          editQuickAction(static_cast<int>(vaapiConfig.quickAction.load(std::memory_order_relaxed))),
          editScaleMode(static_cast<int>(vaapiConfig.scaleMode.load(std::memory_order_relaxed))),
          editSharpenLevel(vaapiConfig.sharpenLevel.load(std::memory_order_relaxed)),
          editSharpenMode(static_cast<int>(vaapiConfig.sharpenMode.load(std::memory_order_relaxed))) {
        SetSection(tr("VAAPI Video"));
        for (size_t i = 0; i < editZoomLevel.size(); ++i) {
            editZoomLevel.at(i) = vaapiConfig.zoomLevel.at(i).load(std::memory_order_relaxed);
        }
        // The array is zeroed, so a copy one byte short of its size stays terminated.
        const std::string server = vaapiConfig.GetHyperionServer();
        server.copy(editHyperionServer.data(), editHyperionServer.size() - 1);
        BuildMenu();
        // Index 0 is the Audio header (non-selectable); start the cursor on the first real entry.
        SetCurrent(Get(1));
    }

    /// Show or hide a strength item when Denoising/Sharpening moves onto or off "hardware", and the server and
    /// status items when Hyperion is switched. Each sits below the edited row, so the cursor index stays valid across
    /// the rebuild. Idle, refresh the Hyperion status.
    [[nodiscard]] auto ProcessKey(eKeys key) -> eOSState override {
        const bool denoiseHw = editDenoiseMode == static_cast<int>(DenoiseMode::Hw);
        const bool sharpenHw = editSharpenMode == static_cast<int>(SharpenMode::Hw);
        const int hyperion = editHyperion;
        const eOSState state = cMenuSetupPage::ProcessKey(key);
        // Store() refused a malformed server: the page stays open, on that item, for its correction.
        if (std::exchange(hyperionServerRefused, false)) {
            if (hyperionServerItem != nullptr) {
                SetCurrent(hyperionServerItem);
            }
            Display();
            return osContinue;
        }
        if (denoiseHw != (editDenoiseMode == static_cast<int>(DenoiseMode::Hw)) ||
            sharpenHw != (editSharpenMode == static_cast<int>(SharpenMode::Hw)) || hyperion != editHyperion) {
            const int row = Current();
            BuildMenu();
            SetCurrent(Get(row));
            Display();
        } else if (key == kNone && hyperionStatusItem != nullptr &&
                   hyperionStatusShown != vaapiConfig.hyperionStatusGeneration.load(std::memory_order_acquire)) {
            // VDR sends kNone about once a second while no key is pressed.
            hyperionStatusShown = vaapiConfig.hyperionStatusGeneration.load(std::memory_order_acquire);
            hyperionStatusItem->SetText(HyperionStatusLabel().c_str());
            DisplayItem(hyperionStatusItem);
        }
        return state;
    }

  protected:
    /// Build the item list from the scratch values: at construction, and again whenever a choice that
    /// shows a dependent item changes (ProcessKey). cMenuEditItem strdup()s its label, so the temporary
    /// cString labels are safe.
    auto BuildMenu() -> void {
        Clear();
        // cMenuEditBoolItem defaults to "no"/"yes"; "off"/"on" match the string-select items.
        const char *const off = TrLabel("off");
        const char *const on = TrLabel("on");
        // Non-selectable section header (VDR core idiom, cf. menu.c): Audio / Video / Display mode / Zoom /
        // Ambient light / General.
        const auto addHeader = [this](const char *label) -> void {
            Add(new cOsdItem(*cString::sprintf("--- %s ---", label), osUnknown, false));
        };

        // --- Audio ---
        addHeader(tr("Audio"));
        Add(new cMenuEditStraItem(tr("Audio passthrough"), &editPassthroughMode, kPassthroughModeCount,
                                  passthroughModeLabels.data()));
        // Ignored while passthrough is active; applies from the next decoded frame, no codec reopen.
        Add(new cMenuEditStraItem(tr("PCM channels"), &editPcmChannelMode, kPcmChannelModeCount,
                                  pcmChannelModeLabels.data()));
        // Separate A/V offsets per path; the config.h bounds are shared with the setup.conf parser.
        Add(new cMenuEditIntItem(tr("PCM audio latency (ms)"), &editPcmLatency, CONFIG_AUDIO_LATENCY_MIN_MS,
                                 CONFIG_AUDIO_LATENCY_MAX_MS));
        Add(new cMenuEditIntItem(tr("Passthrough audio latency (ms)"), &editPassthroughLatency,
                                 CONFIG_AUDIO_LATENCY_MIN_MS, CONFIG_AUDIO_LATENCY_MAX_MS));

        // --- Video ---
        // Post-processing policies: a "software:" choice runs its filter inside one hwdownload->SW->hwupload
        // block (filter.cpp); decoding is unaffected.
        addHeader(tr("Video"));
        Add(new cMenuEditStraItem(tr("Deinterlacing"), &editDeinterlaceMode, kDeinterlaceCount,
                                  deinterlaceLabels.data()));
        Add(new cMenuEditStraItem(tr("Denoising"), &editDenoiseMode, kDenoiseCount, denoiseLabels.data()));
        // A strength only means something for the hardware filter, so it is listed only then.
        if (editDenoiseMode == static_cast<int>(DenoiseMode::Hw)) {
            Add(new cMenuEditIntItem(tr("Denoising strength"), &editDenoiseLevel, CONFIG_DENOISE_LEVEL_MIN,
                                     CONFIG_DENOISE_LEVEL_MAX));
        }
        Add(new cMenuEditBoolItem(tr("Debanding"), &editDeband, off, on));
        Add(new cMenuEditStraItem(tr("Scaling"), &editScaleMode, kScaleCount, scaleLabels.data()));
        Add(new cMenuEditStraItem(tr("Sharpening"), &editSharpenMode, kSharpenCount, sharpenLabels.data()));
        if (editSharpenMode == static_cast<int>(SharpenMode::Hw)) {
            Add(new cMenuEditIntItem(tr("Sharpening strength"), &editSharpenLevel, CONFIG_SHARPEN_LEVEL_MIN,
                                     CONFIG_SHARPEN_LEVEL_MAX));
        }
        Add(new cMenuEditStraItem(tr("HDR passthrough"), &editHdrMode, kHdrModeCount, hdrModeLabels.data()));
        Add(new cMenuEditStraItem(tr("10-bit output"), &editDeepColor, kDeepColorCount, deepColorLabels.data()));

        // --- Display ---
        // Runtime CRTC mode switching. The match policies say WHAT to track, the source switches WHEN; all
        // default to off (fixed --resolution mode). A switch costs an HDMI link retrain (about a second of
        // black), which is why live TV is opt-in separately.
        addHeader(tr("Display mode"));
        Add(new cMenuEditBoolItem(tr("Match refresh rate"), &editMatchRefreshRate, off, on));
        Add(new cMenuEditBoolItem(tr("Match resolution"), &editMatchResolution, off, on));
        Add(new cMenuEditStraItem(tr("Minimum resolution"), &editMinResolution, kMinResolutionCount,
                                  minResolutionLabels.data()));
        Add(new cMenuEditStraItem(tr("Maximum refresh rate"), &editMaxRefreshRate, kMaxRefreshCount,
                                  maxRefreshLabels.data()));
        Add(new cMenuEditBoolItem(tr("Switch for live TV"), &editModeSwitchLiveTv, off, on));
        Add(new cMenuEditBoolItem(tr("Switch for recordings"), &editModeSwitchReplay, off, on));
        Add(new cMenuEditBoolItem(tr("Switch for mediaplayer"), &editModeSwitchMediaplayer, off, on));

        // --- Zoom ---
        // Zoom-in factors in tenths of a percent (344 = +34.4%); 0 disables a level. The active stop is transient
        // and not edited here.
        addHeader(tr("Zoom (in 0.1% steps)"));
        for (size_t i = 0; i < editZoomLevel.size(); ++i) {
            Add(new cMenuEditIntItem(*cString::sprintf(tr("Zoom level %d"), static_cast<int>(i) + 1),
                                     &editZoomLevel.at(i), CONFIG_ZOOM_LEVEL_MIN, CONFIG_ZOOM_LEVEL_MAX));
        }

        // --- Ambient light ---
        // Server and status lines only while Hyperion is on.
        addHeader(tr("Ambient light"));
        Add(new cMenuEditBoolItem(tr("Hyperion"), &editHyperion, off, on));
        hyperionServerItem = nullptr;
        hyperionStatusItem = nullptr;
        if (editHyperion != 0) {
            hyperionServerItem =
                new cMenuEditStrItem(tr("Hyperion server"), editHyperionServer.data(),
                                     static_cast<int>(editHyperionServer.size()), kHyperionServerChars);
            Add(hyperionServerItem);
            // Kept current by ProcessKey(). Generation first: a change in between shows at the next refresh.
            hyperionStatusShown = vaapiConfig.hyperionStatusGeneration.load(std::memory_order_acquire);
            hyperionStatusItem = new cOsdItem(HyperionStatusLabel().c_str(), osUnknown, false);
            Add(hyperionStatusItem);
        }

        // --- General ---
        addHeader(tr("General"));
        Add(new cMenuEditBoolItem(tr("Clear display on channel switch"), &editClearOnChannelSwitch, off, on));
        // Anything but off hides the main-menu entry; VDR rebuilds the main menu on every open, so no live apply.
        Add(new cMenuEditStraItem(tr("Quick action"), &editQuickAction, kQuickActionCount, quickActionLabels.data()));
    }

    /// Commit the scratch values and apply what changed to the running stream at once.
    auto Store() -> void override {
        // First: with Hyperion on, a malformed server stores nothing, instead of leaving Hyperion on the old server
        // unnoticed. With it off the item is hidden, and a malformed entry is dropped.
        if (!vaapiConfig.SetHyperionServer(editHyperionServer.data()) && editHyperion != 0) {
            Skins.Message(mtError, tr("Invalid Hyperion server"));
            hyperionServerRefused = true;
            return;
        }
        // Compare BEFORE the stores, so a bare setup OK does not trigger a (glitchy) live filter rebuild. A
        // strength counts only when its mode is Hw: the other modes ignore it, and an edit left behind after
        // switching away is just stored.
        const bool postProcChanged =
            vaapiConfig.deband.load(std::memory_order_relaxed) != (editDeband != 0) ||
            static_cast<int>(vaapiConfig.deepColor.load(std::memory_order_relaxed)) != editDeepColor ||
            static_cast<int>(vaapiConfig.deinterlaceMode.load(std::memory_order_relaxed)) != editDeinterlaceMode ||
            static_cast<int>(vaapiConfig.denoiseMode.load(std::memory_order_relaxed)) != editDenoiseMode ||
            (editDenoiseMode == static_cast<int>(DenoiseMode::Hw) &&
             vaapiConfig.denoiseLevel.load(std::memory_order_relaxed) != editDenoiseLevel) ||
            static_cast<int>(vaapiConfig.scaleMode.load(std::memory_order_relaxed)) != editScaleMode ||
            static_cast<int>(vaapiConfig.sharpenMode.load(std::memory_order_relaxed)) != editSharpenMode ||
            (editSharpenMode == static_cast<int>(SharpenMode::Hw) &&
             vaapiConfig.sharpenLevel.load(std::memory_order_relaxed) != editSharpenLevel);

        // Same for the display-mode group: a spurious modeset costs a second of black on HDMI.
        const bool displayModeChanged =
            vaapiConfig.matchRefreshRate.load(std::memory_order_relaxed) != (editMatchRefreshRate != 0) ||
            vaapiConfig.matchResolution.load(std::memory_order_relaxed) != (editMatchResolution != 0) ||
            static_cast<int>(vaapiConfig.maxRefreshRate.load(std::memory_order_relaxed)) != editMaxRefreshRate ||
            static_cast<int>(vaapiConfig.minResolution.load(std::memory_order_relaxed)) != editMinResolution ||
            vaapiConfig.modeSwitchLiveTv.load(std::memory_order_relaxed) != (editModeSwitchLiveTv != 0) ||
            vaapiConfig.modeSwitchMediaplayer.load(std::memory_order_relaxed) != (editModeSwitchMediaplayer != 0) ||
            vaapiConfig.modeSwitchReplay.load(std::memory_order_relaxed) != (editModeSwitchReplay != 0);

        vaapiConfig.pcmLatency.store(editPcmLatency, std::memory_order_relaxed);
        vaapiConfig.passthroughLatency.store(editPassthroughLatency, std::memory_order_relaxed);
        const PassthroughMode previousPassthrough = vaapiConfig.passthroughMode.exchange(
            static_cast<PassthroughMode>(editPassthroughMode), std::memory_order_relaxed);
        vaapiConfig.pcmChannelMode.store(static_cast<PcmChannelMode>(editPcmChannelMode), std::memory_order_relaxed);
        const HdrMode previousHdrMode =
            vaapiConfig.hdrMode.exchange(static_cast<HdrMode>(editHdrMode), std::memory_order_relaxed);
        vaapiConfig.clearOnChannelSwitch.store(editClearOnChannelSwitch != 0, std::memory_order_relaxed);
        vaapiConfig.quickAction.store(static_cast<QuickAction>(editQuickAction), std::memory_order_relaxed);
        vaapiConfig.deband.store(editDeband != 0, std::memory_order_relaxed);
        vaapiConfig.deepColor.store(static_cast<DeepColorMode>(editDeepColor), std::memory_order_relaxed);
        vaapiConfig.deinterlaceMode.store(static_cast<DeinterlaceMode>(editDeinterlaceMode), std::memory_order_relaxed);
        vaapiConfig.denoiseLevel.store(editDenoiseLevel, std::memory_order_relaxed);
        vaapiConfig.denoiseMode.store(static_cast<DenoiseMode>(editDenoiseMode), std::memory_order_relaxed);
        vaapiConfig.scaleMode.store(static_cast<ScaleMode>(editScaleMode), std::memory_order_relaxed);
        vaapiConfig.sharpenLevel.store(editSharpenLevel, std::memory_order_relaxed);
        vaapiConfig.sharpenMode.store(static_cast<SharpenMode>(editSharpenMode), std::memory_order_relaxed);
        // The client picks both up within a second, reconnecting for a new server; an emptied field means the default.
        vaapiConfig.hyperion.store(editHyperion != 0, std::memory_order_relaxed);
        SetupStore("Hyperion", editHyperion);
        SetupStore("HyperionServer", vaapiConfig.GetHyperionServer().c_str());
        SetupStore("PcmLatency", editPcmLatency);
        SetupStore("PassthroughLatency", editPassthroughLatency);
        SetupStore("PassthroughMode", editPassthroughMode);
        SetupStore("PcmChannelMode", editPcmChannelMode);
        SetupStore("HdrMode", editHdrMode);
        SetupStore("ClearOnChannelSwitch", editClearOnChannelSwitch);
        SetupStore("QuickAction", editQuickAction);
        // Post-processing policies; applied by the filter rebuild below, or any later rebuild.
        SetupStore("Deband", editDeband);
        SetupStore("DeepColor", editDeepColor);
        SetupStore("DeinterlaceMode", editDeinterlaceMode);
        SetupStore("DenoiseMode", editDenoiseMode);
        SetupStore("DenoiseLevel", editDenoiseLevel);
        SetupStore("SharpenMode", editSharpenMode);
        SetupStore("SharpenLevel", editSharpenLevel);
        SetupStore("ScaleMode", editScaleMode);
        // Display mode switching; applied at the end of Store() via the primary device.
        vaapiConfig.matchRefreshRate.store(editMatchRefreshRate != 0, std::memory_order_relaxed);
        vaapiConfig.matchResolution.store(editMatchResolution != 0, std::memory_order_relaxed);
        vaapiConfig.maxRefreshRate.store(static_cast<MaxRefreshMode>(editMaxRefreshRate), std::memory_order_relaxed);
        vaapiConfig.minResolution.store(static_cast<MinResolutionMode>(editMinResolution), std::memory_order_relaxed);
        vaapiConfig.modeSwitchLiveTv.store(editModeSwitchLiveTv != 0, std::memory_order_relaxed);
        vaapiConfig.modeSwitchMediaplayer.store(editModeSwitchMediaplayer != 0, std::memory_order_relaxed);
        vaapiConfig.modeSwitchReplay.store(editModeSwitchReplay != 0, std::memory_order_relaxed);
        SetupStore("MatchRefreshRate", editMatchRefreshRate);
        SetupStore("MatchResolution", editMatchResolution);
        SetupStore("MaxRefreshRate", editMaxRefreshRate);
        SetupStore("MinResolution", editMinResolution);
        SetupStore("ModeSwitchLiveTv", editModeSwitchLiveTv);
        SetupStore("ModeSwitchMediaplayer", editModeSwitchMediaplayer);
        SetupStore("ModeSwitchReplay", editModeSwitchReplay);
        // Only a changed *live* level warrants a rebuild; compare BEFORE the stores.
        const int activeZoom = vaapiConfig.zoomActive.load(std::memory_order_relaxed);
        bool activePresetChanged = false;
        if (activeZoom >= 1 && activeZoom <= CONFIG_ZOOM_PRESET_COUNT) {
            activePresetChanged =
                editZoomLevel.at(static_cast<size_t>(activeZoom - 1)) != vaapiConfig.GetZoomLevelOfStop(activeZoom);
        }
        // Only the levels persist; zoomActive is transient.
        for (size_t i = 0; i < editZoomLevel.size(); ++i) {
            vaapiConfig.zoomLevel.at(i).store(editZoomLevel.at(i), std::memory_order_relaxed);
            SetupStore(*cString::sprintf("Zoom%zu", i + 1), editZoomLevel.at(i));
        }
        // Apply a changed live preset now rather than at the next zoom or content event; one just set to 0
        // turns zoom off instead. The page holds no device pointer, hence cDevice::PrimaryDevice().
        if (activePresetChanged) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                if (editZoomLevel.at(static_cast<size_t>(activeZoom - 1)) <= 0) {
                    (void)device->SetZoom(0);
                } else {
                    device->RefreshZoom();
                }
            }
        }
        // A post-processing change rebuilds only the filter graph: decoding stays on the GPU for every choice. The
        // 10-bit setting also moves the link depth, which the display applies with its next video commit.
        if (postProcChanged) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                device->RefreshVideoFilters();
            }
        }
        // Apply to the stream playing now. ReevaluateDisplayMode() replays the last published format through
        // the new policy, which restores the default mode when the governing switch is now off (else the output
        // stays on the last match); with no format ever published it resets to the default.
        if (displayModeChanged) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                device->ReevaluateDisplayMode();
            }
        }
        // A held picture follows a new HDR setting at once: nothing else repaints it before the next picture.
        if (static_cast<int>(previousHdrMode) != editHdrMode) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                device->RepaintHeldStill();
            }
        }
        // Recheck passthrough now: audio otherwise re-reads the mode only at the next codec change. A previous
        // non-off mode is what the quick toggle restores.
        if (static_cast<int>(previousPassthrough) != editPassthroughMode) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                device->RefreshPassthrough(previousPassthrough);
            }
        }
        // A menu change bypasses SetupParse() and would otherwise leave no trace in the log.
        isyslog("vaapivideo: setup changed -- %s", vaapiConfig.BuildSummary().c_str());
    }

  private:
    ///@{
    /// Labels from PassthroughModeName(), in enum order: cMenuEditStraItem stores the index, and setup.conf
    /// keeps it as the PassthroughMode value.
    static constexpr std::array kPassthroughModeLabels{
        PassthroughModeName(PassthroughMode::Auto),
        PassthroughModeName(PassthroughMode::On),
        PassthroughModeName(PassthroughMode::Off),
    };
    static constexpr int kPassthroughModeCount = static_cast<int>(kPassthroughModeLabels.size());
    static_assert(kPassthroughModeCount == CONFIG_PASSTHROUGH_MODE_COUNT, "menu labels out of sync with enum");
    ///@}

    ///@{
    /// Same pattern as kPassthroughModeLabels; rooted in PcmChannelModeName().
    static constexpr std::array kPcmChannelModeLabels{
        PcmChannelModeName(PcmChannelMode::Auto),
        PcmChannelModeName(PcmChannelMode::Stereo),
        PcmChannelModeName(PcmChannelMode::Multichannel),
    };
    static constexpr int kPcmChannelModeCount = static_cast<int>(kPcmChannelModeLabels.size());
    static_assert(kPcmChannelModeCount == CONFIG_PCM_CHANNEL_MODE_COUNT, "menu labels out of sync with enum");
    ///@}

    ///@{
    /// Same pattern as kPassthroughModeLabels; rooted in HdrModeName().
    static constexpr std::array kHdrModeLabels{
        HdrModeName(HdrMode::Auto),
        HdrModeName(HdrMode::On),
        HdrModeName(HdrMode::Off),
    };
    static constexpr int kHdrModeCount = static_cast<int>(kHdrModeLabels.size());
    static_assert(kHdrModeCount == CONFIG_HDR_MODE_COUNT, "menu labels out of sync with enum");
    ///@}

    ///@{
    /// Same pattern as kPassthroughModeLabels; rooted in DeepColorModeName().
    static constexpr std::array kDeepColorLabels{
        DeepColorModeName(DeepColorMode::Off),
        DeepColorModeName(DeepColorMode::Auto),
    };
    static constexpr int kDeepColorCount = static_cast<int>(kDeepColorLabels.size());
    static_assert(kDeepColorCount == CONFIG_DEEP_COLOR_MODE_COUNT, "menu labels out of sync with enum");
    ///@}

    ///@{
    /// Post-processing labels; same pattern as kPassthroughModeLabels.
    static constexpr std::array kDeinterlaceLabels{
        DeinterlaceModeName(DeinterlaceMode::Auto),    DeinterlaceModeName(DeinterlaceMode::HwMotionAdaptive),
        DeinterlaceModeName(DeinterlaceMode::HwWeave), DeinterlaceModeName(DeinterlaceMode::HwBob),
        DeinterlaceModeName(DeinterlaceMode::SwBwdif), DeinterlaceModeName(DeinterlaceMode::SwW3fdif),
    };
    static constexpr int kDeinterlaceCount = static_cast<int>(kDeinterlaceLabels.size());
    static_assert(kDeinterlaceCount == CONFIG_DEINTERLACE_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kDenoiseLabels{
        DenoiseModeName(DenoiseMode::Auto),      DenoiseModeName(DenoiseMode::Off),
        DenoiseModeName(DenoiseMode::SwMinimal), DenoiseModeName(DenoiseMode::SwEnhanced),
        DenoiseModeName(DenoiseMode::Hw),
    };
    static constexpr int kDenoiseCount = static_cast<int>(kDenoiseLabels.size());
    static_assert(kDenoiseCount == CONFIG_DENOISE_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kSharpenLabels{
        SharpenModeName(SharpenMode::Auto),     SharpenModeName(SharpenMode::Off), SharpenModeName(SharpenMode::SwMild),
        SharpenModeName(SharpenMode::SwMedium), SharpenModeName(SharpenMode::Hw),
    };
    static constexpr int kSharpenCount = static_cast<int>(kSharpenLabels.size());
    static_assert(kSharpenCount == CONFIG_SHARPEN_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kScaleLabels{
        ScaleModeName(ScaleMode::Auto),
        ScaleModeName(ScaleMode::HwFast),
        ScaleModeName(ScaleMode::SwQuality),
        ScaleModeName(ScaleMode::SwFast),
    };
    static constexpr int kScaleCount = static_cast<int>(kScaleLabels.size());
    static_assert(kScaleCount == CONFIG_SCALE_MODE_COUNT, "menu labels out of sync with enum");
    ///@}

    ///@{
    /// Display-mode labels; same pattern as kPassthroughModeLabels.
    static constexpr std::array kMinResolutionLabels{
        MinResolutionModeName(MinResolutionMode::P576),
        MinResolutionModeName(MinResolutionMode::P720),
        MinResolutionModeName(MinResolutionMode::P1080),
        MinResolutionModeName(MinResolutionMode::P2160),
    };
    static constexpr int kMinResolutionCount = static_cast<int>(kMinResolutionLabels.size());
    static_assert(kMinResolutionCount == CONFIG_MIN_RESOLUTION_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kMaxRefreshLabels{
        MaxRefreshModeName(MaxRefreshMode::Hz50),      MaxRefreshModeName(MaxRefreshMode::Hz60),
        MaxRefreshModeName(MaxRefreshMode::Hz100),     MaxRefreshModeName(MaxRefreshMode::Hz120),
        MaxRefreshModeName(MaxRefreshMode::Unlimited),
    };
    static constexpr int kMaxRefreshCount = static_cast<int>(kMaxRefreshLabels.size());
    static_assert(kMaxRefreshCount == CONFIG_MAX_REFRESH_MODE_COUNT, "menu labels out of sync with enum");
    ///@}

    ///@{
    /// Same pattern as kPassthroughModeLabels; rooted in QuickActionName().
    static constexpr std::array kQuickActionLabels{
        QuickActionName(QuickAction::Off),         QuickActionName(QuickAction::Zoom),
        QuickActionName(QuickAction::Mediaplayer), QuickActionName(QuickAction::Passthrough),
        QuickActionName(QuickAction::Ambient),
    };
    static constexpr int kQuickActionCount = static_cast<int>(kQuickActionLabels.size());
    static_assert(kQuickActionCount == CONFIG_QUICK_ACTION_COUNT, "menu labels out of sync with enum");
    ///@}

    /// What the Hyperion server item accepts: host names, IPv4, and IPv6 in brackets (with an optional "%interface"
    /// scope), each with an optional port.
    static constexpr const char *kHyperionServerChars = "abcdefghijklmnopqrstuvwxyz0123456789-._:%[]";

    ///@{
    /// What the menu items point at: the arrays above, translated. Plain members, so they are built before
    /// the ctor body runs BuildMenu() and live exactly as long as the items that reference them.
    MenuLabels<kDeepColorLabels.size()> deepColorLabels{TranslateLabels(kDeepColorLabels)};
    MenuLabels<kDeinterlaceLabels.size()> deinterlaceLabels{TranslateLabels(kDeinterlaceLabels)};
    MenuLabels<kDenoiseLabels.size()> denoiseLabels{TranslateLabels(kDenoiseLabels)};
    MenuLabels<kHdrModeLabels.size()> hdrModeLabels{TranslateLabels(kHdrModeLabels)};
    MenuLabels<kMaxRefreshLabels.size()> maxRefreshLabels{TranslateLabels(kMaxRefreshLabels)};
    MenuLabels<kMinResolutionLabels.size()> minResolutionLabels{TranslateLabels(kMinResolutionLabels)};
    MenuLabels<kPassthroughModeLabels.size()> passthroughModeLabels{TranslateLabels(kPassthroughModeLabels)};
    MenuLabels<kPcmChannelModeLabels.size()> pcmChannelModeLabels{TranslateLabels(kPcmChannelModeLabels)};
    MenuLabels<kQuickActionLabels.size()> quickActionLabels{TranslateLabels(kQuickActionLabels)};
    MenuLabels<kScaleLabels.size()> scaleLabels{TranslateLabels(kScaleLabels)};
    MenuLabels<kSharpenLabels.size()> sharpenLabels{TranslateLabels(kSharpenLabels)};
    ///@}

    ///@{
    /// Scratch copies of the vaapiConfig fields of the same name, edited in place by the menu items and committed
    /// only in Store(), so Back discards everything. All int, as cMenuEdit*Item binds int: a bool is 0/1, an enum
    /// an index into its `k<Name>Labels` array.
    int editClearOnChannelSwitch;
    int editDeband;
    int editDeepColor;
    int editDeinterlaceMode;
    int editDenoiseLevel;
    int editDenoiseMode;
    int editHdrMode;
    int editHyperion;
    int editMatchRefreshRate;
    int editMatchResolution;
    int editMaxRefreshRate;
    int editMinResolution;
    int editModeSwitchLiveTv;
    int editModeSwitchMediaplayer;
    int editModeSwitchReplay;
    int editPassthroughLatency;
    int editPassthroughMode;
    int editPcmChannelMode;
    int editPcmLatency;
    int editQuickAction;
    int editScaleMode;
    int editSharpenLevel;
    int editSharpenMode;
    ///@}
    /// Scratch copy of the Hyperion server, edited in place by its cMenuEditStrItem.
    std::array<char, CONFIG_HYPERION_SERVER_CAPACITY> editHyperionServer{};
    std::array<int, CONFIG_ZOOM_PRESET_COUNT> editZoomLevel{}; ///< Per-preset zoom level (tenths-of-%).
    cOsdItem *hyperionServerItem{}; ///< The server item while it is listed, else null; owned by the menu
    bool hyperionServerRefused{};   ///< Store() refused editHyperionServer: ProcessKey() keeps the page open
    cOsdItem *hyperionStatusItem{}; ///< The status line while it is listed, else null; owned by the menu
    uint32_t hyperionStatusShown{}; ///< vaapiConfig.hyperionStatusGeneration the status line shows
};

// ============================================================================
// === QUICK ACTIONS ===
// ============================================================================

// The actions are one-shot and shared by the quick menu and a direct main-menu hook (setup "Quick action"). Each
// flashes the new state; the caller closes the OSD. QueueMessage, not Message: MainMenuAction() must not block.

/// "Ambient light: <pick>" for the OSD.
[[nodiscard]] auto AmbientStatusLabel() -> std::string {
    const AmbientSetting pick = vaapiConfig.GetAmbient();
    std::string_view shown = pick.effect;
    if (pick.mode == AmbientMode::Video) {
        shown = tr("Video");
    } else if (pick.mode == AmbientMode::Off) {
        shown = tr("Off");
    }
    return std::format("{}: {}", tr("Ambient light"), shown);
}

/// Cycle the zoom one stop; refused while the device is not attached.
auto CycleZoomAction(cVaapiDevice *device) -> void {
    if (device == nullptr || !device->IsHardwareReady()) {
        Skins.QueueMessage(mtWarning, tr("VAAPI device not ready"));
        return;
    }
    (void)device->CycleZoom();
    Skins.QueueMessage(mtInfo, cVaapiDevice::ZoomStatusLabel().c_str());
}

/// Toggle audio passthrough. A detached device just keeps the new mode for its next audio open, so only a
/// missing device is refused.
auto TogglePassthroughAction(cVaapiDevice *device) -> void {
    if (device == nullptr) {
        Skins.QueueMessage(mtWarning, tr("VAAPI device not ready"));
        return;
    }
    (void)device->TogglePassthrough();
    Skins.QueueMessage(mtInfo, cVaapiDevice::PassthroughStatusLabel().c_str());
}

// ============================================================================
// === HYPERION TEST PATTERN ===
// ============================================================================

/// Full-screen test pattern on the screen and the LEDs at once; Up/Down switch the pattern, Left/Right step it by
/// hand, OK or Back end it. Each phase reaches the client through vaapiConfig.hyperionTest right after the OSD flush,
/// so the Delay pattern shows the LEDs' own delay.
class cVaapiHyperionTest : public cOsdObject {
  public:
    cVaapiHyperionTest() : cOsdObject(true) {} ///< Fast response: each phase starts on time.
    /// Ends the test: the client falls back to the video or effect.
    ~cVaapiHyperionTest() noexcept override { vaapiConfig.hyperionTest.store(0, std::memory_order_release); }
    ///@{
    /// VDR holds the OSD object by pointer: no copies, no moves.
    cVaapiHyperionTest(const cVaapiHyperionTest &) = delete;
    cVaapiHyperionTest(cVaapiHyperionTest &&) noexcept = delete;
    auto operator=(const cVaapiHyperionTest &) -> cVaapiHyperionTest & = delete;
    auto operator=(cVaapiHyperionTest &&) noexcept -> cVaapiHyperionTest & = delete;
    ///@}

    /// Open the OSD over the whole screen, so the edge bands reach the screen's edges, and show the first pattern.
    auto Show() -> void override {
        int width = 0;
        int height = 0;
        double pixelAspect = 1.0;
        cDevice::PrimaryDevice()->GetOsdSize(width, height, pixelAspect);
        osd.reset(cOsdProvider::NewOsd(0, 0));
        const tArea area{.x1 = 0, .y1 = 0, .x2 = width - 1, .y2 = height - 1, .bpp = 32};
        if (width <= 0 || height <= 0 || osd->SetAreas(&area, 1) != oeOk) [[unlikely]] {
            esyslog("vaapivideo: cannot open a %dx%d OSD for the test pattern -- LEDs only", width, height);
            osd.reset();
        }
        Draw();
    }

    /// Up/Down switch the pattern, Left/Right step it and hold it there, OK or Back end the test; idle ticks advance
    /// the phase.
    [[nodiscard]] auto ProcessKey(eKeys key) -> eOSState override {
        switch (key & ~k_Repeat) {
            case kOk:
            case kBack:
                return osEnd;
            case kUp:
            case kDown: {
                const int step = (key & ~k_Repeat) == kUp ? HYPERION_TEST_PATTERN_COUNT - 1 : 1;
                pattern =
                    static_cast<HyperionTestPattern>((static_cast<int>(pattern) + step) % HYPERION_TEST_PATTERN_COUNT);
                phase = 0;
                held = false;
                Draw();
                return osContinue;
            }
            case kLeft:
            case kRight: {
                // Held, as a running pattern would move on before the LEDs can be compared with the screen.
                const unsigned phases = HyperionTestPhases(pattern);
                phase = (phase + ((key & ~k_Repeat) == kLeft ? phases - 1 : 1)) % phases;
                held = true;
                Draw();
                return osContinue;
            }
            default:
                break;
        }
        if (!held && phaseTimer.TimedOut()) {
            phase = (phase + 1) % HyperionTestPhases(pattern);
            Draw();
        }
        return osContinue; // the remote belongs to the test until it ends
    }

  private:
    /// Draw the current phase, with the pattern's name and the keys in a box at the center, then hand it to the
    /// client and start the phase's time.
    auto Draw() -> void {
        const HyperionTestPicture picture = HyperionTestPictureOf(pattern, phase);
        if (osd) {
            const auto argb = [](uint32_t rgb) -> tColor { return 0xFF000000U | rgb; };
            const int width = osd->Width();
            const int height = osd->Height();
            const int bandX = width / HYPERION_TEST_BAND_DIVISOR;
            const int bandY = height / HYPERION_TEST_BAND_DIVISOR;
            osd->DrawRectangle(0, 0, width - 1, height - 1, argb(picture.center));
            osd->DrawRectangle(0, 0, bandX - 1, height - 1, argb(picture.left));
            osd->DrawRectangle(width - bandX, 0, width - 1, height - 1, argb(picture.right));
            osd->DrawRectangle(0, 0, width - 1, bandY - 1, argb(picture.top));
            osd->DrawRectangle(0, height - bandY, width - 1, height - 1, argb(picture.bottom));
            if (picture.markerStep >= 0) {
                const HyperionTestRect marker = HyperionTestMarkerRect(picture.markerStep, width, height);
                osd->DrawRectangle(marker.left, marker.top, marker.right - 1, marker.bottom - 1, argb(picture.marker));
            }

            std::vector<const char *> lines;
            switch (pattern) {
                case HyperionTestPattern::Colors:
                    lines.push_back(tr("Colors: red, green, blue, white"));
                    break;
                case HyperionTestPattern::Edges:
                    lines.push_back(tr("Edges: top red, right green, bottom blue, left yellow"));
                    break;
                case HyperionTestPattern::Position:
                    lines.push_back(tr("Position: a white block runs clockwise along the edge"));
                    lines.push_back(tr("Only the LEDs beside it should light up"));
                    break;
                case HyperionTestPattern::Delay:
                    lines.push_back(tr("Delay: black and white"));
                    lines.push_back(tr("LEDs ahead of the screen: raise Hyperion's smoothing delay"));
                    break;
            }
            lines.push_back(tr("Up/Down: pattern, Left/Right: step, OK/Back: end"));
            const cFont *font = cFont::GetFont(fontOsd);
            const int lineHeight = font->Height();
            int textWidth = 0;
            for (const char *line : lines) {
                textWidth = std::max(textWidth, font->Width(line));
            }
            const int boxWidth = std::min(textWidth + (2 * lineHeight), width);
            const int boxHeight = (static_cast<int>(lines.size()) + 1) * lineHeight;
            const int boxX = (width - boxWidth) / 2;
            int y = (height - boxHeight) / 2;
            osd->DrawRectangle(boxX, y, boxX + boxWidth - 1, y + boxHeight - 1, clrBlack);
            y += lineHeight / 2;
            for (const char *line : lines) {
                osd->DrawText(boxX, y, line, clrWhite, clrBlack, font, boxWidth, lineHeight, taCenter);
                y += lineHeight;
            }
            osd->Flush();
        }
        vaapiConfig.hyperionTest.store(HyperionTestCode(pattern, phase), std::memory_order_release);
        phaseTimer.Set(HyperionTestPhaseMs(pattern));
    }

    bool held{};               ///< Left/Right stopped the phases from advancing on their own
    std::unique_ptr<cOsd> osd; ///< Full-screen OSD; null when it cannot be opened
    HyperionTestPattern pattern{HyperionTestPattern::Colors}; ///< Pattern on screen
    unsigned phase{};                                         ///< Phase of `pattern` on screen
    cTimeMs phaseTimer;                                       ///< Runs out when the next phase is due
};

/// One-shot "open the test pattern" flag: set by the ambient light menu, consumed by MainMenuAction(); both on the
/// main thread, no lock.
[[nodiscard]] auto PendingHyperionTest() -> bool & {
    static bool pending = false;
    return pending;
}

/// Close the menus and open the test pattern through MainMenuAction(): it needs the screen to itself, as an OSD over
/// an open menu loses the screen whenever the skin redraws the menu.
auto RequestHyperionTest() -> void {
    PendingHyperionTest() = true;
    // CallPlugin fails only while another plugin call is pending; then drop the flag, or the next menu open would
    // show the test.
    if (!cRemote::CallPlugin(PLUGIN_NAME)) [[unlikely]] {
        esyslog("vaapivideo: cannot open the test pattern -- CallPlugin busy");
        PendingHyperionTest() = false;
    }
}

// ============================================================================
// === AMBIENT LIGHT MENU ===
// ============================================================================

/// What the ambient light shows: the video, nothing, or an effect Hyperion lists; "Test pattern" opens
/// cVaapiHyperionTest. Opening asks the client for fresh effect names, and the lines are rebuilt when they arrive.
class cVaapiAmbientMenu : public cOsdMenu {
  public:
    /// Asks the client for fresh effect names; the lines are rebuilt when they arrive.
    cVaapiAmbientMenu() : cOsdMenu(tr("Ambient light")) {
        vaapiConfig.hyperionEffectsWanted.store(true, std::memory_order_release);
        BuildMenu();
    }

    /// OK picks the line; an idle tick redraws when the effect names change.
    [[nodiscard]] auto ProcessKey(eKeys key) -> eOSState override {
        const eOSState state = cOsdMenu::ProcessKey(key);
        if (state == osUnknown && (key & ~k_Repeat) == kOk) {
            const int line = Current();
            if (line == 0) {
                vaapiConfig.SetAmbient(AmbientMode::Video);
            } else if (line == 1) {
                vaapiConfig.SetAmbient(AmbientMode::Off);
            } else if (line == 2) {
                RequestHyperionTest();
                return osEnd;
            } else if (line >= kFixedLines && std::cmp_less(line - kFixedLines, effects.size())) {
                vaapiConfig.SetAmbient(AmbientMode::Effect,
                                       std::span{effects}[static_cast<size_t>(line - kFixedLines)]);
            } else {
                return osContinue;
            }
            Skins.QueueMessage(mtInfo, AmbientStatusLabel().c_str());
            return osEnd;
        }
        if (key == kNone && listed != vaapiConfig.hyperionEffectsGeneration.load(std::memory_order_acquire)) {
            BuildMenu();
            Display();
        }
        return state;
    }

  private:
    static constexpr int kFixedLines = 3; ///< Video, Off and the test pattern come before the effects

    /// (Re)build the lines from the effect names the client read; the cursor goes to the current pick.
    auto BuildMenu() -> void {
        listed = vaapiConfig.hyperionEffectsGeneration.load(std::memory_order_acquire);
        effects = vaapiConfig.GetHyperionEffects();
        const AmbientSetting pick = vaapiConfig.GetAmbient();
        Clear();
        Add(new cOsdItem(tr("Video")), pick.mode == AmbientMode::Video);
        Add(new cOsdItem(tr("Off")), pick.mode == AmbientMode::Off);
        Add(new cOsdItem(tr("Test pattern")));
        for (const std::string &name : effects) {
            Add(new cOsdItem(name.c_str()), pick.mode == AmbientMode::Effect && pick.effect == name);
        }
        if (effects.empty()) {
            Add(new cOsdItem(tr("Hyperion lists no effects"), osUnknown, false));
        }
    }

    std::vector<std::string> effects; ///< Names of the effect lines, in menu order
    uint32_t listed{};                ///< hyperionEffectsGeneration the lines were built from
};

// ============================================================================
// === QUICK MENU ===
// ============================================================================

/// The plugin's main menu, three fixed lines and, while Hyperion is on, a fourth. OK on line 1 cycles the zoom one
/// stop and OK on line 3 toggles audio passthrough; both close the OSD at once and flash the new state. OK on line 2
/// opens the mediaplayer, on line 4 the ambient light menu. VDR gives a plugin a single main-menu hook, so key macros
/// reach each action by position (`@vaapivideo Ok` / `Down Ok` / `Down Down Ok`); new lines go at the end. A setup
/// "Quick action" other than off bypasses this menu.
class cVaapiQuickMenu : public cOsdMenu {
  public:
    /// @p vaapiDevice may be null (no device); @p browserRoot is the mediaplayer's browser root.
    cVaapiQuickMenu(cVaapiDevice *vaapiDevice, std::string browserRoot)
        : cOsdMenu(tr("VAAPI Video")), device(vaapiDevice), mediaDir(std::move(browserRoot)) {
        BuildMenu();
    }

    /// OK on a line runs its action; the base menu handles the rest.
    [[nodiscard]] auto ProcessKey(eKeys key) -> eOSState override {
        const eOSState state = cOsdMenu::ProcessKey(key); // handles Up/Down/Back
        if (state == osUnknown && (key & ~k_Repeat) == kOk) {
            switch (Current()) {
                case 0: // Zoom: cycle one stop and leave the menu
                    CycleZoomAction(device);
                    return osEnd;
                case 1: // Mediaplayer
                    return AddSubMenu(new cVaapiFileBrowser(mediaDir));
                case 2: // Audio passthrough: toggle and leave the menu
                    TogglePassthroughAction(device);
                    return osEnd;
                default: // Ambient light
                    return AddSubMenu(new cVaapiAmbientMenu());
            }
        }
        return state;
    }

  private:
    /// (Re)build the lines; the zoom, passthrough and ambient light lines show the current state.
    auto BuildMenu() -> void {
        const int currentItem = Current();
        Clear();
        Add(new cOsdItem(cVaapiDevice::ZoomStatusLabel().c_str()));
        Add(new cOsdItem(tr("Mediaplayer")));
        Add(new cOsdItem(cVaapiDevice::PassthroughStatusLabel().c_str()));
        if (vaapiConfig.hyperion.load(std::memory_order_relaxed)) {
            Add(new cOsdItem(AmbientStatusLabel().c_str()));
        }
        SetCurrent(Get(currentItem < 0 ? 0 : currentItem));
    }

    cVaapiDevice *device; ///< Borrowed; for CycleZoom() / TogglePassthrough().
    std::string mediaDir; ///< Browser root for the mediaplayer item.
};

// ============================================================================
// === PLUGIN ===
// ============================================================================

/// Top-level VDR plugin: arg parsing, lifecycle, setup menu, SVDRP, and service API.
class cVaapiVideoPlugin : public cPlugin {
  public:
    cVaapiVideoPlugin();                    ///< ALSA "default"; no device until Initialize().
    ~cVaapiVideoPlugin() noexcept override; ///< The device is VDR's: its registry deletes it.
    ///@{
    /// VDR loads one instance and holds it by pointer: no copies, no moves.
    cVaapiVideoPlugin(const cVaapiVideoPlugin &) = delete;
    cVaapiVideoPlugin(cVaapiVideoPlugin &&) = delete;
    auto operator=(const cVaapiVideoPlugin &) -> cVaapiVideoPlugin & = delete;
    auto operator=(cVaapiVideoPlugin &&) -> cVaapiVideoPlugin & = delete;
    ///@}

    // ========================================================================
    // === cPlugin OVERRIDES ===
    // ========================================================================
    ///@{
    /// VDR plugin API (see VDR's PLUGINS.html); the lifecycle calls run in the order listed at the top of this file.
    [[nodiscard]] auto CommandLineHelp() -> const char * override;
    [[nodiscard]] auto Description() -> const char * override { return tr(PLUGIN_DESCRIPTION); }
    auto Housekeeping() -> void override;
    [[nodiscard]] auto Initialize() -> bool override;
    [[nodiscard]] auto MainMenuAction() -> cOsdObject * override;
    [[nodiscard]] auto MainMenuEntry() -> const char * override;
    auto MainThreadHook() -> void override;
    [[nodiscard]] auto ProcessArgs(int argc, char **argv) -> bool override;
    [[nodiscard]] auto Service(const char *serviceId, void *data = nullptr) -> bool override;
    [[nodiscard]] auto SetupMenu() -> cMenuSetupPage * override;
    [[nodiscard]] auto SetupParse(const char *Name, const char *Value) -> bool override;
    [[nodiscard]] auto Start() -> bool override;
    auto Stop() -> void override;
    [[nodiscard]] auto SVDRPCommand(const char *command, const char *option, int &replyCode) -> cString override;
    [[nodiscard]] auto SVDRPHelpPages() -> const char ** override;
    [[nodiscard]] auto Version() -> const char * override { return PLUGIN_VERSION; }
    ///@}

  private:
    // ========================================================================
    // === DRM DEVICE LOOKUP ===
    // ========================================================================
    /// Resolves the DRM device path: explicit arg > /dev/dri/card0 > libdrm enumeration.
    /// Returns an empty cString and logs errors on failure.
    [[nodiscard]] auto ResolveDrmDevice() const -> cString;

    // ========================================================================
    // === STATE ===
    // ========================================================================
    cString audioDevice;       ///< ALSA device (-a / --audio); defaults to "default".
    cString connectorName;     ///< DRM connector (-c / --connector); empty = first connected.
    cString drmPath;           ///< DRM device path (-d / --drm); empty = auto-detect.
    cString mediaDir{"/"};     ///< Mediaplayer initial directory (-m / --media-dir); defaults to "/".
    bool startDetached{false}; ///< -D / --detached: no hardware until ATTA or a primary-device switch.

    /// Non-owning pointer. cDevice self-registers with VDR on construction; VDR destroys it
    /// via cDevice::Shutdown() after all Stop() calls. Never delete this pointer.
    cVaapiDevice *vaapiDevice{nullptr};
};

cVaapiVideoPlugin::cVaapiVideoPlugin() : audioDevice("default") { dsyslog("vaapivideo: plugin created"); }

cVaapiVideoPlugin::~cVaapiVideoPlugin() noexcept = default;

// ============================================================================
// === cPlugin OVERRIDES ===
// ============================================================================

auto cVaapiVideoPlugin::CommandLineHelp() -> const char * {
    // Static: VDR prints the text after the call returns.
    static const std::string kHelp =
        std::format("  -a DEV, --audio=DEV         Use ALSA audio device DEV "
                    "(default: 'default')\n"
                    "  -c NAME, --connector=NAME   Use DRM connector NAME "
                    "(default: first connected)\n"
                    "  -D, --detached              Start without opening the "
                    "DRM/VAAPI/ALSA hardware;\n"
                    "                              attach later via the primary-device "
                    "switch or SVDRP ATTA\n"
                    "  -d DEV, --drm=DEV           Use DRM device DEV "
                    "(default: auto-detect)\n"
                    "  -m DIR, --media-dir=DIR     Mediaplayer initial directory "
                    "(default: '/')\n"
                    "  -r RES, --resolution=RES    Output resolution "
                    "WIDTHxHEIGHT@RATE (default: {}x{}@{})\n"
                    "  -t, --trace                 Enable A/V-sync and stream-start tracing "
                    "(needs 'vdr -l 3')\n",
                    CONFIG_DISPLAY_WIDTH_DEFAULT, CONFIG_DISPLAY_HEIGHT_DEFAULT, CONFIG_DISPLAY_REFRESH_DEFAULT_HZ);
    return kHelp.c_str();
}

auto cVaapiVideoPlugin::Housekeeping() -> void {
    FlushPendingBookmarkSave(); // flush bookmarks staged off-thread (SVDRP teardown); else a no-op
}

auto cVaapiVideoPlugin::Initialize() -> bool {
    // PPS/SPS parse errors during initial stream acquisition flood the log; only fatal FFmpeg errors are relevant.
    av_log_set_level(AV_LOG_FATAL);

    // cVaapiDevice is created here, not in Start(): VDR runs every Initialize(), then sets the primary device, then
    // runs every Start(). Skin plugins query cOsdProvider::SupportsTrueColor() in their Start(), which needs the OSD
    // provider MakePrimaryDevice() registers.

    const cString resolvedDrm = ResolveDrmDevice();
    if (isempty(*resolvedDrm)) {
        return false;
    }

    dsyslog("vaapivideo: creating the device (DRM '%s', audio '%s', detached=%d)", *resolvedDrm, *audioDevice,
            startDetached ? 1 : 0);
    vaapiDevice = new cVaapiDevice(); // ownership immediately transferred to VDR's device registry

    if (!vaapiDevice->Initialize(*resolvedDrm, *audioDevice,
                                 isempty(*connectorName) ? std::string_view{} : std::string_view{*connectorName},
                                 startDetached)) {
        esyslog("vaapivideo: device initialization failed -- VDR exits, see the errors above");
        vaapiDevice = nullptr; // VDR still destroys the instance; just relinquish the pointer
        return false;
    }

    dsyslog("vaapivideo: initialized, version %s", PLUGIN_VERSION);
    return true;
}

auto cVaapiVideoPlugin::MainMenuAction() -> cOsdObject * {
    // A test pattern asked for in the ambient light menu, which closed for it.
    if (std::exchange(PendingHyperionTest(), false) && vaapiConfig.hyperion.load(std::memory_order_relaxed)) {
        return new cVaapiHyperionTest();
    }
    std::string dir = isempty(*mediaDir) ? std::string{"/"} : std::string{*mediaDir};
    // A pending browser reopen (Stop in the replay control, or a file ended) opens the browser
    // instead of the quick menu; the browser positions its cursor on the latest bookmark itself.
    if (TakeBrowserReopen()) {
        return new cVaapiFileBrowser(std::move(dir));
    }
    // A quick action runs directly: a NULL return closes the OSD, so one key macro needs no navigation keys.
    switch (vaapiConfig.quickAction.load(std::memory_order_relaxed)) {
        case QuickAction::Zoom:
            CycleZoomAction(vaapiDevice);
            return nullptr;
        case QuickAction::Mediaplayer:
            return new cVaapiFileBrowser(std::move(dir));
        case QuickAction::Passthrough:
            TogglePassthroughAction(vaapiDevice);
            return nullptr;
        case QuickAction::Ambient:
            if (!vaapiConfig.hyperion.load(std::memory_order_relaxed)) {
                Skins.QueueMessage(mtWarning, tr("Hyperion is switched off"));
                return nullptr;
            }
            return new cVaapiAmbientMenu();
        case QuickAction::Off:
            break;
    }
    // Otherwise the quick menu (zoom / mediaplayer / passthrough / ambient light); one @vaapivideo hook exposes all.
    return new cVaapiQuickMenu(vaapiDevice, std::move(dir));
}

auto cVaapiVideoPlugin::MainMenuEntry() -> const char * {
    // A quick action hides the entry; VDR still routes @vaapivideo key macros to MainMenuAction().
    return vaapiConfig.quickAction.load(std::memory_order_relaxed) == QuickAction::Off ? tr("VAAPI Video") : nullptr;
}

auto cVaapiVideoPlugin::MainThreadHook() -> void { MediaPlayerMainThreadHook(); }

auto cVaapiVideoPlugin::ProcessArgs(int argc, char **argv) -> bool {
    static constexpr std::array<option, 8> kLongOptions = {
        {{.name = "audio", .has_arg = required_argument, .flag = nullptr, .val = 'a'},
         {.name = "connector", .has_arg = required_argument, .flag = nullptr, .val = 'c'},
         {.name = "detached", .has_arg = no_argument, .flag = nullptr, .val = 'D'},
         {.name = "drm", .has_arg = required_argument, .flag = nullptr, .val = 'd'},
         {.name = "media-dir", .has_arg = required_argument, .flag = nullptr, .val = 'm'},
         {.name = "resolution", .has_arg = required_argument, .flag = nullptr, .val = 'r'},
         {.name = "trace", .has_arg = no_argument, .flag = nullptr, .val = 't'},
         {.name = nullptr, .has_arg = 0, .flag = nullptr, .val = 0}}};

    // getopt state is process-global. 0, as VDR sets before this call (plugin.c), reinitializes it fully in glibc
    // and musl; 1 would keep the internal state of the previous parse.
    optind = 0;
    int opt{};
    while ((opt = getopt_long(argc, argv, "d:a:c:r:m:Dt", kLongOptions.data(), nullptr)) != -1) {
        switch (opt) {
            case 'd':
                if (optarg == nullptr || *optarg == '\0') {
                    esyslog("vaapivideo: empty DRM device argument");
                    return false;
                }
                drmPath = optarg;
                dsyslog("vaapivideo: DRM device set to '%s'", *drmPath);
                break;
            case 'a':
                if (optarg == nullptr || *optarg == '\0') {
                    esyslog("vaapivideo: empty audio device argument");
                    return false;
                }
                audioDevice = optarg;
                dsyslog("vaapivideo: audio device set to '%s'", *audioDevice);
                break;
            case 'c':
                if (optarg == nullptr || *optarg == '\0') {
                    esyslog("vaapivideo: empty connector argument");
                    return false;
                }
                connectorName = optarg;
                dsyslog("vaapivideo: connector set to '%s'", *connectorName);
                break;
            case 'r':
                if (optarg == nullptr || *optarg == '\0') {
                    esyslog("vaapivideo: empty resolution argument");
                    return false;
                }
                if (!vaapiConfig.display.ParseResolution(optarg)) {
                    esyslog("vaapivideo: failed to parse resolution '%s'", optarg);
                    return false;
                }
                break;
            case 'm':
                if (optarg == nullptr || *optarg == '\0') {
                    esyslog("vaapivideo: empty media-dir argument");
                    return false;
                }
                mediaDir = optarg;
                dsyslog("vaapivideo: mediaplayer start directory '%s'", *mediaDir);
                break;
            case 'D':
                startDetached = true;
                dsyslog("vaapivideo: detached startup requested");
                break;
            case 't':
                vaapiConfig.trace.store(true, std::memory_order_relaxed);
                isyslog("vaapivideo: tracing on (the trace lines need VDR log level 3)");
                break;
            default:
                esyslog("vaapivideo: unrecognized command-line option -- see stderr");
                return false;
        }
    }
    return true;
}

// Inter-plugin service API. data==nullptr is a capability probe; non-null fills the typed result.
//   "VaapiVideo-Available-v1.0"    -- bool*     -- hardware decoder is ready
//   "VaapiVideo-IsReady-v1.0"      -- bool*     -- device fully initialized (not detached)
//   "VaapiVideo-DeviceType-v1.0"   -- cString*  -- device type ("VAAPI"; "N/A" without a device)
//   "VaapiVideo-FirstPicture-v1.0" -- uint64_t* -- stream count << 1 | first picture committed; 0: none to come
//   "MediaPlayer-Control-v1.0"     -- MediaPlayerServiceV1* -- mediaplayer command in, playback state out
auto cVaapiVideoPlugin::Service(const char *serviceId, void *data) -> bool {
    if (serviceId == nullptr) {
        return false;
    }

    if (strcmp(serviceId, "VaapiVideo-Available-v1.0") == 0) {
        if (data != nullptr) {
            *static_cast<bool *>(data) = vaapiDevice != nullptr && vaapiDevice->HasDecoder();
        }
        return true;
    }

    if (strcmp(serviceId, "VaapiVideo-IsReady-v1.0") == 0) {
        if (data != nullptr) {
            *static_cast<bool *>(data) = vaapiDevice != nullptr && vaapiDevice->IsHardwareReady();
        }
        return true;
    }

    if (strcmp(serviceId, "VaapiVideo-DeviceType-v1.0") == 0) {
        if (data != nullptr) {
            *static_cast<cString *>(data) = vaapiDevice ? vaapiDevice->DeviceType() : "N/A";
        }
        return true;
    }

    if (strcmp(serviceId, "VaapiVideo-FirstPicture-v1.0") == 0) {
        if (data != nullptr) {
            *static_cast<uint64_t *>(data) = vaapiDevice ? vaapiDevice->GetFirstPicture() : 0;
        }
        return true;
    }

    // Player-neutral ID: the caller need not know which plugin plays. Another size is another layout: false lets
    // CallFirstService() try the next plugin.
    if (strcmp(serviceId, "MediaPlayer-Control-v1.0") == 0) {
        if (data == nullptr) {
            return true;
        }
        // Copied in and out, not cast: the buffer is an object of the caller's own declaration of the layout.
        uint32_t size = 0;
        std::memcpy(&size, data, sizeof(size));
        if (size != sizeof(MediaPlayerServiceV1)) {
            return false;
        }
        MediaPlayerServiceV1 request;
        std::memcpy(&request, data, sizeof(request));
        ServeMediaPlayerRequest(request);
        std::memcpy(data, &request, sizeof(request));
        return true;
    }

    return false; // unknown ID -- VDR will try other plugins
}

auto cVaapiVideoPlugin::SetupMenu() -> cMenuSetupPage * { return new cMenuSetupVaapi(); }

auto cVaapiVideoPlugin::SetupParse(const char *Name, const char *Value) -> bool {
    return vaapiConfig.SetupParse(Name, Value);
}

auto cVaapiVideoPlugin::Start() -> bool {
    dsyslog("vaapivideo: starting, version %s", PLUGIN_VERSION);

    if (!vaapiDevice) [[unlikely]] {
        esyslog("vaapivideo: cannot start -- device not created");
        return false;
    }
    vaapiDevice->LookupZapCache(); // before VDR's first live switch, which follows every plugin's Start()

    // Detached: MarkStartupComplete() arms the MakePrimaryDevice() gate, so a later primary switch attaches; the
    // setup.conf-driven promotion that already ran does not.
    if (!vaapiDevice->IsHardwareReady()) {
        isyslog("vaapivideo: started detached -- hardware opened on attach");
        vaapiDevice->MarkStartupComplete();
        return true;
    }

    // VDR has already promoted the setup.conf primary; force it if that was not us (first run, misconfigured).
    if (!vaapiDevice->IsPrimaryDevice()) {
        const int primaryIndex = vaapiDevice->DeviceNumber() + 1;
        if (cDevice::SetPrimaryDevice(primaryIndex)) {
            dsyslog("vaapivideo: made primary device %d", primaryIndex);
        } else {
            // SetPrimaryDevice() goes through the global index table; SetPrimary() is the direct fallback when
            // that lookup fails (such as a device registered late).
            dsyslog("vaapivideo: SetPrimaryDevice(%d) failed -- falling back to SetPrimary()", primaryIndex);
            vaapiDevice->SetPrimary(true);
        }
    }

    if (!vaapiDevice->IsPrimaryDevice()) {
        esyslog("vaapivideo: cannot become the primary device -- aborting");
        vaapiDevice = nullptr;
        return false;
    }
    dsyslog("vaapivideo: started as primary device");
    vaapiDevice->MarkStartupComplete();
    return true;
}

auto cVaapiVideoPlugin::Stop() -> void {
    // The folder-delete worker logs and queues OSD messages: end it before VDR tears those down.
    ShutdownFolderDelete();
    // Do not delete vaapiDevice: cDevice::Shutdown() (called from main() after all Stop()s) owns it.
    if (vaapiDevice) {
        // cVaapiOsdProvider holds a raw cVaapiDisplay pointer: detach it before VDR destroys cVaapiDevice, so no
        // OSD teardown reaches a freed display.
        if (auto *provider = cVaapiOsdProvider::GetInstance()) {
            provider->DetachDisplay();
            dsyslog("vaapivideo: OSD provider detached from display");
        }
        vaapiDevice = nullptr;
    }

    isyslog("vaapivideo: stopped");
}

auto cVaapiVideoPlugin::SVDRPCommand(const char *command, const char *option, int &replyCode) -> cString {
    // SVDRP reply codes: 900=success, 550=action not taken, 500=unknown command.

    if (strcasecmp(command, "DETA") == 0) {
        if (!vaapiDevice) [[unlikely]] {
            replyCode = 550;
            return "No VAAPI device";
        }
        if (!vaapiDevice->IsHardwareReady()) [[unlikely]] {
            replyCode = 550;
            return "VAAPI device is already detached";
        }
        const bool vtYielded = vaapiDevice->Detach();
        replyCode = 900;
        if (vtYielded) {
            return "VAAPI device detached from hardware";
        }
        // VT yield failed (no CAP_SYS_TTY_CONFIG, or stdin is not a VT); the log has details.
        return "VAAPI device detached -- press Ctrl+Alt+F<n> to restore the console "
               "(see README: console and keyboard integration)";
    }

    if (strcasecmp(command, "ATTA") == 0) {
        if (!vaapiDevice) [[unlikely]] {
            replyCode = 550;
            return "No VAAPI device";
        }
        if (vaapiDevice->IsHardwareReady()) [[unlikely]] {
            replyCode = 550;
            return "VAAPI device is already attached";
        }
        if (!vaapiDevice->Attach()) {
            replyCode = 550;
            return "VAAPI device attach failed - check logs for details";
        }
        // A non-primary vaapivideo holds the hardware but does not render. SetPrimaryDevice() is synchronous,
        // so the IsPrimaryDevice() gate below sees the new state.
        if (!vaapiDevice->IsPrimaryDevice()) {
            isyslog("vaapivideo: ATTA -- making device %d primary", vaapiDevice->DeviceNumber() + 1);
            cDevice::SetPrimaryDevice(vaapiDevice->DeviceNumber() + 1);
        }
        if (vaapiDevice->IsPrimaryDevice()) {
            LOCK_CHANNELS_READ;
            if (const cChannel *channel = Channels->GetByNumber(cDevice::CurrentChannel())) {
                cDevice::PrimaryDevice()->SwitchChannel(channel, true);
            }
        }
        replyCode = 900;
        return "VAAPI device attached to hardware";
    }

    if (strcasecmp(command, "STAT") == 0) {
        if (!vaapiDevice) [[unlikely]] {
            replyCode = 550;
            return "No VAAPI device";
        }
        if (!vaapiDevice->IsHardwareReady()) [[unlikely]] {
            replyCode = 550;
            return "VAAPI device detached (hardware not attached) -- use ATTA to attach";
        }

        int width = 0;
        int height = 0;
        double aspect = 1.0;
        vaapiDevice->GetOsdSize(width, height, aspect);

        // Report the LIVE mode, not vaapiConfig.display: with mode switching, --resolution is only the default.
        // The rate falls back to the configured one while the display is unavailable.
        const double refreshHz = static_cast<double>(vaapiDevice->GetActiveRefreshMilliHz()) / 1000.0;
        replyCode = 900;
        return cString::sprintf("VAAPI Device Status:\n"
                                "Type: %s\n"
                                "Decoder: %s\n"
                                "Display Resolution: %dx%d\n"
                                "Refresh Rate: %.3f Hz",
                                *vaapiDevice->DeviceType(), vaapiDevice->HasDecoder() ? "Ready" : "Not Ready", width,
                                height, refreshHz);
    }

    if (strcasecmp(command, "AMBI") == 0) {
        if (!vaapiConfig.hyperion.load(std::memory_order_relaxed)) {
            replyCode = 550;
            return "Hyperion is switched off in the setup";
        }
        std::string_view pick = option != nullptr ? std::string_view{option} : std::string_view{};
        while (!pick.empty() && pick.front() == ' ') {
            pick.remove_prefix(1);
        }
        while (!pick.empty() && pick.back() == ' ') {
            pick.remove_suffix(1);
        }
        const std::vector<std::string> effects = vaapiConfig.GetHyperionEffects();
        if (pick.empty()) {
            vaapiConfig.hyperionEffectsWanted.store(true, std::memory_order_release); // fresh for the next query
            const HyperionStatus status = vaapiConfig.GetHyperionStatus();
            std::string reply = std::format("Ambient light: {}\nStatus: {}{}{}{}\nEffects: {}",
                                            AmbientDescription(vaapiConfig.GetAmbient()),
                                            HyperionActivityName(status.activity), status.problem.empty() ? "" : " (",
                                            status.problem, status.problem.empty() ? "" : ")", effects.size());
            for (const std::string &effect : effects) {
                reply += '\n';
                reply += effect;
            }
            replyCode = 900;
            return {reply.c_str()};
        }
        const auto same = [pick](std::string_view word) -> bool {
            return std::ranges::equal(word, pick, [](char a, char b) -> bool {
                return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
            });
        };
        if (same("video")) {
            vaapiConfig.SetAmbient(AmbientMode::Video);
        } else if (same("off")) {
            vaapiConfig.SetAmbient(AmbientMode::Off);
        } else if (const auto listed = std::ranges::find_if(effects, same); listed != effects.end()) {
            vaapiConfig.SetAmbient(AmbientMode::Effect, *listed); // Hyperion's spelling
        } else if (effects.empty()) {
            vaapiConfig.SetAmbient(AmbientMode::Effect, pick); // names not read yet: Hyperion judges it
        } else {
            replyCode = 550;
            return "Hyperion lists no such effect (AMBI without an argument lists them)";
        }
        replyCode = 900;
        return cString::sprintf("Ambient light: %s", AmbientDescription(vaapiConfig.GetAmbient()).c_str());
    }

    if (strcasecmp(command, "MODE") == 0) {
        if (!vaapiDevice) [[unlikely]] {
            replyCode = 550;
            return "No VAAPI device";
        }
        if (!vaapiDevice->IsHardwareReady()) [[unlikely]] {
            replyCode = 550;
            return "VAAPI device detached (hardware not attached) -- use ATTA to attach";
        }
        replyCode = 900;
        return cString::sprintf("%s", vaapiDevice->BuildDisplayModeReport().c_str());
    }

    if (strcasecmp(command, "TRACE") == 0) {
        // No device needed: the flag only gates logging, and it must stay settable while detached.
        if (option != nullptr && *option != '\0') {
            if (strcasecmp(option, "on") == 0) {
                vaapiConfig.trace.store(true, std::memory_order_relaxed);
            } else if (strcasecmp(option, "off") == 0) {
                vaapiConfig.trace.store(false, std::memory_order_relaxed);
            } else {
                replyCode = 550;
                return "TRACE needs 'on', 'off', or no argument to query";
            }
        }
        replyCode = 900;
        if (!IsTraceEnabled()) {
            return "Tracing off";
        }
        // The lines are debug level: say so rather than let a level-2 user wait for output VDR drops.
        if (SysLogLevel <= 2) {
            return "Tracing on -- but VDR runs below log level 3, so the trace lines are discarded";
        }
        return "Tracing on";
    }

    if (strcasecmp(command, "CONF") == 0) {
        replyCode = 900;
        return cString::sprintf("Configuration:\n%s", vaapiConfig.BuildSummary().c_str());
    }

    if (strcasecmp(command, "PLAY") == 0) {
        if (option == nullptr || *option == '\0') {
            replyCode = 550;
            return "PLAY needs a path or URL";
        }
        if (!vaapiDevice || !vaapiDevice->IsHardwareReady()) {
            replyCode = 550;
            return "VAAPI device not ready -- cannot start playback";
        }

        // StartPlayback() expands a .m3u itself and keeps the origin URI for the bookmark.
        switch (StartPlayback(PlaylistEntry{.title = std::string{option}, .uri = std::string{option}})) {
            case StartPlaybackResult::Started:
                replyCode = 900;
                return cString::sprintf("Playback requested: %s", option); // the entry opens later, on the demux thread
            case StartPlaybackResult::EmptyPlaylist:
                replyCode = 550;
                return cString::sprintf("Empty or unreadable playlist: %s", option);
            case StartPlaybackResult::DeviceNotReady:
                replyCode = 550;
                return "Could not start mediaplayer (no primary vaapivideo device?)";
        }
        replyCode = 550;
        return "Could not start mediaplayer";
    }

    if (strcasecmp(command, "ZOOM") == 0) {
        if (!vaapiDevice || !vaapiDevice->IsHardwareReady()) {
            replyCode = 550;
            return "VAAPI device not ready";
        }
        // No arg or "next" cycles; a number selects a stop directly (0 = Off, 1..N = preset).
        if (option == nullptr || *option == '\0' || strcasecmp(option, "next") == 0) {
            (void)vaapiDevice->CycleZoom();
        } else {
            int parsed{};
            const auto *end = option + std::strlen(option);
            const auto [ptr, ec] = std::from_chars(option, end, parsed);
            if (ec != std::errc{} || ptr != end || parsed < 0 || parsed > CONFIG_ZOOM_PRESET_COUNT) {
                replyCode = 550;
                return cString::sprintf("ZOOM needs 'next' or 0-%d", CONFIG_ZOOM_PRESET_COUNT);
            }
            if (parsed > 0 && vaapiConfig.GetZoomLevelOfStop(parsed) <= 0) {
                replyCode = 550;
                return cString::sprintf("Zoom stop %d is disabled (level 0)", parsed);
            }
            (void)vaapiDevice->SetZoom(parsed);
        }
        // Flash the new stop on the OSD too: a key bound to `svdrpsend ... ZOOM next` drives this, and the
        // SVDRP reply alone gives the viewer no feedback. QueueMessage is the variant safe off the main thread.
        Skins.QueueMessage(mtInfo, cVaapiDevice::ZoomStatusLabel().c_str());
        replyCode = 900;
        return cString::sprintf("%s", cVaapiDevice::ZoomStatusLabel(/*localized=*/false).c_str());
    }

    replyCode = 500;
    return {"Unknown SVDRP command"};
}

auto cVaapiVideoPlugin::SVDRPHelpPages() -> const char ** {
    // Built once; *kZoomHelp stays valid for the array's lifetime because the cString is static.
    static const cString kZoomHelp = cString::sprintf(
        "ZOOM [next|0-%d]\n    Cycle manual zoom or pick a stop (0=off, 1-%d=preset). Resets on content change.",
        CONFIG_ZOOM_PRESET_COUNT, CONFIG_ZOOM_PRESET_COUNT);
    // Two-line entry built once so the literal stays a single string (a concatenated pair reads as
    // a missing comma to clang-tidy's bugprone-suspicious-missing-comma).
    static const cString kModeHelp =
        cString::sprintf("MODE\n    List the connector's usable display modes with exact refresh rates, the active "
                         "and default mode, and the mode the matcher would pick for the current stream.");
    // Mutable slots: VDR's interface is const char **, and a const array would need a const_cast to return it.
    static auto helpPages = std::to_array<const char *>({
        "DETA\n    Detach from the DRM/VAAPI hardware, allowing other applications to use the display.",
        "ATTA\n    Re-attach to the DRM/VAAPI hardware and restart all subsystem threads.",
        "STAT\n    Show the device type, decoder state, display resolution and refresh rate.",
        "CONF\n    Display current configuration settings.",
        "TRACE [on|off]\n    Turn A/V-sync and stream-start tracing on or off (no argument queries it).",
        *kModeHelp,
        "PLAY <uri>\n    Play a local file, URL, or .m3u/.m3u8 playlist via the integrated mediaplayer.",
        *kZoomHelp,
        "AMBI [video|off|<effect>]\n    Show the ambient light and Hyperion's effects, or pick the video, nothing, "
        "or an effect.",
        nullptr,
    });
    return helpPages.data();
}

// ============================================================================
// === DRM DEVICE LOOKUP ===
// ============================================================================

auto cVaapiVideoPlugin::ResolveDrmDevice() const -> cString {
    if (!isempty(*drmPath)) {
        dsyslog("vaapivideo: DRM device '%s' (from -d)", *drmPath);
        return drmPath;
    }

    // card0 covers nearly every single-GPU setup; enumerate only when it is absent or inaccessible.
    if (access("/dev/dri/card0", R_OK | W_OK) == 0) {
        dsyslog("vaapivideo: DRM device '/dev/dri/card0' (default)");
        return "/dev/dri/card0";
    }

    dsyslog("vaapivideo: '/dev/dri/card0' not accessible -- enumerating DRM devices");
    DrmDevices drmEnum;
    if (!drmEnum.Enumerate()) {
        esyslog("vaapivideo: cannot enumerate DRM devices -- pass one with -d /dev/dri/cardN");
        return {};
    }

    for (const auto &dev : drmEnum) {
        if (dev && (dev->available_nodes & (1 << DRM_NODE_PRIMARY))) {
            const char *primaryNode = dev->nodes[DRM_NODE_PRIMARY];
            dsyslog("vaapivideo: DRM device '%s' (enumerated)", primaryNode);
            return primaryNode;
        }
    }

    esyslog("vaapivideo: no DRM device with a primary node -- check 'ls -l /dev/dri/'");
    return {};
}

} // namespace

// ============================================================================
// === VDR PLUGIN FACTORY ===
// ============================================================================

/// VDR entry point: expands to the exported factory the plugin loader calls (see PLUGINS.html).
// NOLINTNEXTLINE(misc-const-correctness) -- VDR's macro declares VDRPluginDestroyer(PluginClass *p)
VDRPLUGINCREATOR(cVaapiVideoPlugin);
