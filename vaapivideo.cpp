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
 *   7. Stop()         -- plugin cleanup; VDR still owns cVaapiDevice
 *   8. Destructor     -- trivial; VDR destroys cVaapiDevice via cDevice::Shutdown()
 */

#include "src/common.h"
#include "src/config.h"
#include "src/device.h"
#include "src/mediaplayer.h"
#include "src/osd.h"

// POSIX
#include <getopt.h>
#include <strings.h>
#include <unistd.h>

// DRM
#include <xf86drm.h>

// C++ Standard Library
#include <array>
#include <atomic>
#include <charconv>
#include <cstring>
#include <format>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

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
#include <vdr/i18n.h>
#include <vdr/keys.h>
#include <vdr/menuitems.h>
#include <vdr/osdbase.h>
#include <vdr/plugin.h>
#include <vdr/skins.h>
#include <vdr/tools.h>
#pragma GCC diagnostic pop

namespace {

/// Label array of a cMenuEditStraItem.
template <size_t N> using MenuLabels = std::array<const char *, N>;

/// cMenuEditStraItem shows its strings verbatim, so the setup page hands it translated copies of the English
/// label arrays. Both catalogs return pointers that outlive the page.
template <size_t N> [[nodiscard]] auto TranslateLabels(const MenuLabels<N> &labels) -> MenuLabels<N> {
    MenuLabels<N> out{};
    for (size_t i = 0; i < N; ++i) {
        out.at(i) = TrLabel(labels.at(i));
    }
    return out;
}

// ============================================================================
// === cMenuSetupVaapi ===
// ============================================================================

/// VDR setup page; edits stay in int scratch copies until Store().
class cMenuSetupVaapi : public cMenuSetupPage {
  public:
    cMenuSetupVaapi()
        // No clamping: cMenuEditIntItem's ctor (base of every cMenuEditStraItem here) clamps *value into range
        // before first use, so even a corrupt atomic cannot index past a label array.
        : editClearOnChannelSwitch(vaapiConfig.clearOnChannelSwitch.load(std::memory_order_relaxed) ? 1 : 0),
          editDeinterlaceMode(static_cast<int>(vaapiConfig.deinterlaceMode.load(std::memory_order_relaxed))),
          editDenoiseLevel(vaapiConfig.denoiseLevel.load(std::memory_order_relaxed)),
          editDenoiseMode(static_cast<int>(vaapiConfig.denoiseMode.load(std::memory_order_relaxed))),
          editHdrMode(static_cast<int>(vaapiConfig.hdrMode.load(std::memory_order_relaxed))),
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
        BuildMenu();
        // Index 0 is the Audio header (non-selectable); start the cursor on the first real entry.
        SetCurrent(Get(1));
    }

    /// Show or hide a strength item when Denoising/Sharpening moves onto or off "hardware". The strength
    /// item sits below the edited row, so the cursor index stays valid across the rebuild.
    [[nodiscard]] auto ProcessKey(eKeys key) -> eOSState override {
        const bool denoiseHw = editDenoiseMode == static_cast<int>(DenoiseMode::Hw);
        const bool sharpenHw = editSharpenMode == static_cast<int>(SharpenMode::Hw);
        const eOSState state = cMenuSetupPage::ProcessKey(key);
        if (denoiseHw != (editDenoiseMode == static_cast<int>(DenoiseMode::Hw)) ||
            sharpenHw != (editSharpenMode == static_cast<int>(SharpenMode::Hw))) {
            const int row = Current();
            BuildMenu();
            SetCurrent(Get(row));
            Display();
        }
        return state;
    }

  protected:
    /// Build the item list from the scratch values: at construction, and again whenever a choice that
    /// shows a strength item changes (ProcessKey). cMenuEditItem strdup()s its label, so the temporary
    /// cString labels are safe.
    auto BuildMenu() -> void {
        Clear();
        // cMenuEditBoolItem defaults to "no"/"yes"; "off"/"on" match the string-select items.
        const char *const off = TrLabel("off");
        const char *const on = TrLabel("on");
        // Non-selectable section header (VDR core idiom, cf. menu.c): Audio / Video / Display mode / Zoom / General.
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
        Add(new cMenuEditStraItem(tr("Scaling"), &editScaleMode, kScaleCount, scaleLabels.data()));
        Add(new cMenuEditStraItem(tr("Sharpening"), &editSharpenMode, kSharpenCount, sharpenLabels.data()));
        if (editSharpenMode == static_cast<int>(SharpenMode::Hw)) {
            Add(new cMenuEditIntItem(tr("Sharpening strength"), &editSharpenLevel, CONFIG_SHARPEN_LEVEL_MIN,
                                     CONFIG_SHARPEN_LEVEL_MAX));
        }
        Add(new cMenuEditStraItem(tr("HDR passthrough"), &editHdrMode, kHdrModeCount, hdrModeLabels.data()));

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

        // --- General ---
        addHeader(tr("General"));
        Add(new cMenuEditBoolItem(tr("Clear display on channel switch"), &editClearOnChannelSwitch, off, on));
        // Anything but off hides the main-menu entry; VDR rebuilds the main menu on every open, so no live apply.
        Add(new cMenuEditStraItem(tr("Quick action"), &editQuickAction, kQuickActionCount, quickActionLabels.data()));
    }

    /// Commit the scratch values and apply what changed to the running stream at once.
    auto Store() -> void override {
        // Compare BEFORE the stores, so a bare setup OK does not trigger a (glitchy) live filter rebuild. A
        // strength counts only when its mode is Hw: the other modes ignore it, and an edit left behind after
        // switching away is just stored.
        const bool postProcChanged =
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
        vaapiConfig.hdrMode.store(static_cast<HdrMode>(editHdrMode), std::memory_order_relaxed);
        vaapiConfig.clearOnChannelSwitch.store(editClearOnChannelSwitch != 0, std::memory_order_relaxed);
        vaapiConfig.quickAction.store(static_cast<QuickAction>(editQuickAction), std::memory_order_relaxed);
        vaapiConfig.deinterlaceMode.store(static_cast<DeinterlaceMode>(editDeinterlaceMode), std::memory_order_relaxed);
        vaapiConfig.denoiseLevel.store(editDenoiseLevel, std::memory_order_relaxed);
        vaapiConfig.denoiseMode.store(static_cast<DenoiseMode>(editDenoiseMode), std::memory_order_relaxed);
        vaapiConfig.scaleMode.store(static_cast<ScaleMode>(editScaleMode), std::memory_order_relaxed);
        vaapiConfig.sharpenLevel.store(editSharpenLevel, std::memory_order_relaxed);
        vaapiConfig.sharpenMode.store(static_cast<SharpenMode>(editSharpenMode), std::memory_order_relaxed);
        SetupStore("PcmLatency", editPcmLatency);
        SetupStore("PassthroughLatency", editPassthroughLatency);
        SetupStore("PassthroughMode", editPassthroughMode);
        SetupStore("PcmChannelMode", editPcmChannelMode);
        SetupStore("HdrMode", editHdrMode);
        SetupStore("ClearOnChannelSwitch", editClearOnChannelSwitch);
        SetupStore("QuickAction", editQuickAction);
        // Post-processing policies; applied by the filter rebuild below, or any later rebuild.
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
        // A post-processing change rebuilds only the filter graph: decoding stays on the GPU for every choice.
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
        // Recheck passthrough now: audio otherwise re-reads the mode only at the next codec change. A previous
        // non-off mode is what the quick toggle restores.
        if (static_cast<int>(previousPassthrough) != editPassthroughMode) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                device->RefreshPassthrough(previousPassthrough);
            }
        }
        // A menu change bypasses SetupParse() and would otherwise leave no trace in the log.
        isyslog("vaapivideo/config: %s", vaapiConfig.BuildSummary().c_str());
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
        QuickActionName(QuickAction::Off),
        QuickActionName(QuickAction::Zoom),
        QuickActionName(QuickAction::Mediaplayer),
        QuickActionName(QuickAction::Passthrough),
    };
    static constexpr int kQuickActionCount = static_cast<int>(kQuickActionLabels.size());
    static_assert(kQuickActionCount == CONFIG_QUICK_ACTION_COUNT, "menu labels out of sync with enum");
    ///@}

    ///@{
    /// What the menu items point at: the arrays above, translated. Plain members, so they are built before
    /// the ctor body runs BuildMenu() and live exactly as long as the items that reference them.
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
    int editDeinterlaceMode;
    int editDenoiseLevel;
    int editDenoiseMode;
    int editHdrMode;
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
    std::array<int, CONFIG_ZOOM_PRESET_COUNT> editZoomLevel{}; ///< Per-preset zoom level (tenths-of-%).
};

// ============================================================================
// === QUICK ACTIONS ===
// ============================================================================

// One-shot actions shared by the quick menu and a direct main-menu hook (setup "Quick action"). Each flashes
// the new state; the caller closes the OSD. QueueMessage, not Message: MainMenuAction() must not block.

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
// === cVaapiQuickMenu ===
// ============================================================================

/// The plugin's main menu, three fixed lines. OK on line 1 cycles the zoom one stop and OK on line 3 toggles
/// audio passthrough; both close the OSD at once and flash the new state. OK on line 2 opens the mediaplayer. VDR
/// gives a plugin a single main-menu hook, so key macros reach each action by position (`@vaapivideo Ok` /
/// `Down Ok` / `Down Down Ok`); new lines go at the end. A setup "Quick action" other than off bypasses this menu.
class cVaapiQuickMenu : public cOsdMenu {
  public:
    /// @p device may be null (no device); @p mediaDir is the mediaplayer's browser root.
    cVaapiQuickMenu(cVaapiDevice *device, std::string mediaDir)
        : cOsdMenu(tr("VAAPI Video")), device_(device), mediaDir_(std::move(mediaDir)) {
        BuildMenu();
    }

    /// OK on a line runs its action; the base menu handles the rest.
    [[nodiscard]] auto ProcessKey(eKeys key) -> eOSState override {
        const eOSState state = cOsdMenu::ProcessKey(key); // handles Up/Down/Back
        if (state == osUnknown && (key & ~k_Repeat) == kOk) {
            switch (Current()) {
                case 0: // Zoom: cycle one stop and leave the menu
                    CycleZoomAction(device_);
                    return osEnd;
                case 1: // Mediaplayer
                    return AddSubMenu(new cVaapiFileBrowser(mediaDir_));
                default: // Audio passthrough: toggle and leave the menu
                    TogglePassthroughAction(device_);
                    return osEnd;
            }
        }
        return state;
    }

  private:
    /// (Re)build the three lines; the zoom and passthrough lines show the current state.
    auto BuildMenu() -> void {
        const int currentItem = Current();
        Clear();
        Add(new cOsdItem(cVaapiDevice::ZoomStatusLabel().c_str()));
        Add(new cOsdItem(tr("Mediaplayer")));
        Add(new cOsdItem(cVaapiDevice::PassthroughStatusLabel().c_str()));
        SetCurrent(Get(currentItem < 0 ? 0 : currentItem));
    }

    cVaapiDevice *device_; ///< Borrowed; for CycleZoom() / TogglePassthrough().
    std::string mediaDir_; ///< Browser root for the mediaplayer item.
};

// ============================================================================
// === cVaapiVideoPlugin ===
// ============================================================================

/// Top-level VDR plugin: arg parsing, lifecycle, setup menu, SVDRP, and service API.
class cVaapiVideoPlugin : public cPlugin {
  public:
    cVaapiVideoPlugin();
    ~cVaapiVideoPlugin() noexcept override;
    cVaapiVideoPlugin(const cVaapiVideoPlugin &) = delete;
    cVaapiVideoPlugin(cVaapiVideoPlugin &&) = delete;
    auto operator=(const cVaapiVideoPlugin &) -> cVaapiVideoPlugin & = delete;
    auto operator=(cVaapiVideoPlugin &&) -> cVaapiVideoPlugin & = delete;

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

    cString audioDevice;       ///< ALSA device (-a / --audio); defaults to "default".
    cString connectorName;     ///< DRM connector (-c / --connector); empty = first connected.
    cString drmPath;           ///< DRM device path (-d / --drm); empty = auto-detect.
    cString mediaDir{"/"};     ///< Mediaplayer initial directory (-m / --media-dir); defaults to "/".
    bool startDetached{false}; ///< -D / --detached: no hardware until ATTA or a primary-device switch.

    /// Non-owning pointer. cDevice self-registers with VDR on construction; VDR destroys it
    /// via cDevice::Shutdown() after all Stop() calls. Never delete this pointer.
    cVaapiDevice *vaapiDevice{nullptr};
};

// ============================================================================
// === cVaapiVideoPlugin -- SPECIAL MEMBERS ===
// ============================================================================

cVaapiVideoPlugin::cVaapiVideoPlugin() : audioDevice("default") { dsyslog("vaapivideo: plugin created"); }

cVaapiVideoPlugin::~cVaapiVideoPlugin() noexcept = default;

// ============================================================================
// === cVaapiVideoPlugin -- cPlugin OVERRIDES ===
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

    isyslog("vaapivideo: using audio device: %s", *audioDevice);

    dsyslog("vaapivideo: creating cVaapiDevice (DRM=%s, audio=%s, detached=%d)", *resolvedDrm, *audioDevice,
            startDetached ? 1 : 0);
    vaapiDevice = new cVaapiDevice(); // ownership immediately transferred to VDR's device registry

    if (!vaapiDevice->Initialize(*resolvedDrm, *audioDevice,
                                 isempty(*connectorName) ? std::string_view{} : std::string_view{*connectorName},
                                 startDetached)) {
        esyslog("vaapivideo: ========================================");
        esyslog("vaapivideo: device initialization FAILED");
        esyslog("vaapivideo: plugin will not be available");
        esyslog("vaapivideo: VDR will continue with DVB devices only");
        esyslog("vaapivideo: see error messages above for details");
        esyslog("vaapivideo: ========================================");
        vaapiDevice = nullptr; // VDR still destroys the instance; just relinquish the pointer
        return false;
    }

    isyslog("vaapivideo: initialized, version %s", PLUGIN_VERSION);
    return true;
}

auto cVaapiVideoPlugin::MainMenuAction() -> cOsdObject * {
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
        case QuickAction::Off:
            break;
    }
    // Otherwise the quick menu (zoom / mediaplayer / passthrough); one @vaapivideo hook exposes all three.
    return new cVaapiQuickMenu(vaapiDevice, std::move(dir));
}

auto cVaapiVideoPlugin::MainMenuEntry() -> const char * {
    // A quick action hides the entry; VDR still routes @vaapivideo key macros to MainMenuAction().
    return vaapiConfig.quickAction.load(std::memory_order_relaxed) == QuickAction::Off ? tr("VAAPI Video") : nullptr;
}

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
                dsyslog("vaapivideo: resolution set to %ux%u@%u", vaapiConfig.display.GetWidth(),
                        vaapiConfig.display.GetHeight(), vaapiConfig.display.GetRefreshRate());
                break;
            case 'm':
                if (optarg == nullptr || *optarg == '\0') {
                    esyslog("vaapivideo: empty media-dir argument");
                    return false;
                }
                mediaDir = optarg;
                dsyslog("vaapivideo: mediaplayer initial directory '%s'", *mediaDir);
                break;
            case 'D':
                startDetached = true;
                dsyslog("vaapivideo: detached startup requested");
                break;
            case 't':
                vaapiConfig.trace.store(true, std::memory_order_relaxed);
                isyslog("vaapivideo: tracing enabled (the trace lines need VDR log level 3)");
                break;
            default:
                esyslog("vaapivideo: unrecognized command-line option (see stderr)");
                return false;
        }
    }
    return true;
}

// Inter-plugin service API. data==nullptr is a capability probe; non-null fills the typed result.
//   "VaapiVideo-Available-v1.0"  -- bool*    -- hardware decoder is ready
//   "VaapiVideo-IsReady-v1.0"    -- bool*    -- device fully initialized (not detached)
//   "VaapiVideo-DeviceType-v1.0" -- cString* -- device type ("VAAPI"; "N/A" without a device)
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

    return false; // unknown ID -- VDR will try other plugins
}

auto cVaapiVideoPlugin::SetupMenu() -> cMenuSetupPage * { return new cMenuSetupVaapi(); }

auto cVaapiVideoPlugin::SetupParse(const char *Name, const char *Value) -> bool {
    return vaapiConfig.SetupParse(Name, Value);
}

auto cVaapiVideoPlugin::Start() -> bool {
    isyslog("vaapivideo: starting VAAPI Video Plugin v%s", PLUGIN_VERSION);

    if (!vaapiDevice) [[unlikely]] {
        esyslog("vaapivideo: device not created -- cannot start");
        return false;
    }

    // Detached: MarkStartupComplete() arms the MakePrimaryDevice() gate, so a later primary switch attaches; the
    // setup.conf-driven promotion that already ran does not.
    if (!vaapiDevice->IsHardwareReady()) {
        isyslog("vaapivideo: started detached -- hardware init deferred until attach");
        vaapiDevice->MarkStartupComplete();
        return true;
    }

    // VDR has already promoted the setup.conf primary; force it if that was not us (first run, misconfigured).
    if (!vaapiDevice->IsPrimaryDevice()) {
        const int primaryIndex = vaapiDevice->DeviceNumber() + 1;
        if (cDevice::SetPrimaryDevice(primaryIndex)) {
            isyslog("vaapivideo: set as primary device %d", primaryIndex);
        } else {
            // SetPrimaryDevice() goes through the global index table; SetPrimary() is the direct fallback when
            // that lookup fails (such as a device registered late).
            esyslog("vaapivideo: SetPrimaryDevice(%d) failed, falling back to SetPrimary", primaryIndex);
            vaapiDevice->SetPrimary(true);
        }
    }

    if (!vaapiDevice->IsPrimaryDevice()) {
        esyslog("vaapivideo: could not establish as primary device -- aborting");
        vaapiDevice = nullptr;
        return false;
    }
    isyslog("vaapivideo: primary device confirmed -- startup complete");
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

    isyslog("vaapivideo: plugin stopped");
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
        return "VAAPI device detached -- press Alt+F<n> to restore the console "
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
            isyslog("vaapivideo: ATTA promoting device %d to primary", vaapiDevice->DeviceNumber() + 1);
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
        switch (StartPlayback(PlaylistEntry{.uri = std::string{option}, .title = std::string{option}})) {
            case StartPlaybackResult::Started:
                replyCode = 900;
                return cString::sprintf("Playing %s", option);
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
        nullptr,
    });
    return helpPages.data();
}

// ============================================================================
// === cVaapiVideoPlugin -- DRM DEVICE LOOKUP ===
// ============================================================================

auto cVaapiVideoPlugin::ResolveDrmDevice() const -> cString {
    if (!isempty(*drmPath)) {
        isyslog("vaapivideo: using specified DRM device: %s", *drmPath);
        return drmPath;
    }

    // card0 covers nearly every single-GPU setup; enumerate only when it is absent or inaccessible.
    if (access("/dev/dri/card0", R_OK | W_OK) == 0) {
        isyslog("vaapivideo: auto-detected /dev/dri/card0 (primary GPU)");
        return "/dev/dri/card0";
    }

    dsyslog("vaapivideo: /dev/dri/card0 not accessible, enumerating all DRM "
            "devices...");
    DrmDevices drmEnum;
    if (!drmEnum.Enumerate()) {
        esyslog("vaapivideo: could not enumerate DRM devices");
        esyslog("vaapivideo: specify device explicitly: vdr -P 'vaapivideo -d "
                "/dev/dri/cardX'");
        return {};
    }

    for (const auto &dev : drmEnum) {
        if (dev && (dev->available_nodes & (1 << DRM_NODE_PRIMARY))) {
            const char *primaryNode = dev->nodes[DRM_NODE_PRIMARY];
            dsyslog("vaapivideo: found DRM primary node: %s", primaryNode);
            return primaryNode;
        }
    }

    esyslog("vaapivideo: no DRM device with a primary node found");
    esyslog("vaapivideo: run 'ls -l /dev/dri/' to inspect available devices");
    return {};
}

// ============================================================================
// === VDR PLUGIN FACTORY ===
// ============================================================================

} // namespace

/// VDR entry point: expands to the exported factory the plugin loader calls (see PLUGINS.html).
// NOLINTNEXTLINE(misc-const-correctness) -- VDR's macro declares VDRPluginDestroyer(PluginClass *p)
VDRPLUGINCREATOR(cVaapiVideoPlugin);
