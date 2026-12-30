// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Dirk Nehring <dnehring@gmx.net>
/**
 * @file vaapivideo.cpp
 * @brief VDR plugin entry point: argument parsing, device lifecycle, and setup-menu registration.
 *
 * Plugin lifecycle (VDR call order):
 *   1. Constructor    -- no hardware touched
 *   2. ProcessArgs()  -- options stored
 *   3. SetupParse()   -- once per setup.conf key
 *   4. Initialize()   -- cVaapiDevice created; hardware opened unless `--detached`
 *   5. Start()        -- attached: confirm primary; detached: arm the attach gate
 *   6. MainThreadHook() -- every main-loop pass: runs staged mediaplayer commands, announces its state, watches PIP
 *   7. Housekeeping() -- saves bookmarks staged off the main thread
 *   8. Stop()         -- plugin cleanup
 *   9. Destructor     -- trivial; VDR destroys cVaapiDevice via cDevice::Shutdown()
 */

#include "src/common.h"
#include "src/config.h"
#include "src/device.h"
#include "src/hyperion.h"
#include "src/mediaplayer.h"
#include "src/osd.h"
#include "src/pip.h"

// C++ Standard Library
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

// POSIX
#include <getopt.h>
#include <strings.h>
#include <unistd.h>

// DRM/KMS
#include <xf86drm.h>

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

/// Hyperion status line of the setup page, with the reason when the client fails.
[[nodiscard]] auto HyperionStatusLabel() -> std::string {
    const HyperionStatus status = vaapiConfig.GetHyperionStatus();
    std::string label = std::format("{}\t{}", tr("Status"), tr(HyperionActivityName(status.activity)));
    if (!status.problem.empty()) {
        label += std::format(" ({})", status.problem);
    }
    return label;
}

/// Translated copy of a label array, as cMenuEditStraItem shows its strings verbatim. Both catalogs return pointers
/// that outlive the page.
template <size_t N> [[nodiscard]] auto TranslateLabels(const MenuLabels<N> &labels) -> MenuLabels<N> {
    MenuLabels<N> out{};
    for (size_t i = 0; i < N; ++i) {
        out.at(i) = TranslateLabel(labels.at(i));
    }
    return out;
}

/// VDR setup page; edits stay in int scratch copies until Store().
class cMenuSetupVaapi : public cMenuSetupPage {
  public:
    /// Loads the live settings into the scratch copies.
    cMenuSetupVaapi()
        // No clamping: cMenuEditIntItem's ctor, the base of cMenuEditStraItem, does it before first use, so even a
        // corrupt atomic cannot index past a label array.
        : editClearOnChannelSwitch(vaapiConfig.clearOnChannelSwitch.load(std::memory_order_relaxed) ? 1 : 0),
          editDeband(vaapiConfig.deband.load(std::memory_order_relaxed) ? 1 : 0),
          editDeepColor(static_cast<int>(vaapiConfig.deepColor.load(std::memory_order_relaxed))),
          editDeintMode(static_cast<int>(vaapiConfig.deintMode.load(std::memory_order_relaxed))),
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
          editPipMargin(vaapiConfig.pipMargin.load(std::memory_order_relaxed)),
          editPipOpacity(vaapiConfig.pipOpacity.load(std::memory_order_relaxed)),
          editPipPosition(static_cast<int>(vaapiConfig.pipPosition.load(std::memory_order_relaxed))),
          editPipSize(vaapiConfig.pipSize.load(std::memory_order_relaxed)),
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
        // Index 0 is the Audio header, not selectable.
        SetCurrent(Get(1));
    }

    // ========================================================================
    // === cMenuSetupPage OVERRIDES (public) ===
    // ========================================================================
    /// Shows or hides the strength items when their mode changes to or from "hardware", and server and status when
    /// Hyperion is switched. They sit below the edited row, so the cursor index survives the rebuild.
    [[nodiscard]] auto ProcessKey(eKeys key) -> eOSState override {
        const bool denoiseHw = editDenoiseMode == static_cast<int>(DenoiseMode::Hw);
        const bool sharpenHw = editSharpenMode == static_cast<int>(SharpenMode::Hw);
        const int hyperion = editHyperion;
        const eOSState state = cMenuSetupPage::ProcessKey(key);
        // Store() refused the server: the page stays open, on that item.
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
                   hyperionStatusShown != vaapiConfig.hyperionStatusGen.load(std::memory_order_acquire)) {
            // VDR sends kNone about once a second while no key is pressed.
            hyperionStatusShown = vaapiConfig.hyperionStatusGen.load(std::memory_order_acquire);
            hyperionStatusItem->SetText(HyperionStatusLabel().c_str());
            DisplayItem(hyperionStatusItem);
        }
        return state;
    }

  protected:
    // ========================================================================
    // === cMenuSetupPage OVERRIDES (protected) ===
    // ========================================================================
    /// Commit the scratch values and apply what changed to the running stream at once.
    auto Store() -> void override {
        // First: with Hyperion on, a malformed server is refused before anything is stored, or Hyperion would keep the
        // old one unnoticed. With it off the item is hidden, and a malformed entry is dropped.
        if (!vaapiConfig.SetHyperionServer(editHyperionServer.data()) && editHyperion != 0) {
            Skins.Message(mtError, tr("Invalid Hyperion server"));
            hyperionServerRefused = true;
            return;
        }
        // Compare BEFORE the stores, so a bare OK does not rebuild the filters, which glitches. A strength counts only
        // while its mode is Hw: the other modes ignore it.
        const bool postProcChanged =
            vaapiConfig.deband.load(std::memory_order_relaxed) != (editDeband != 0) ||
            static_cast<int>(vaapiConfig.deepColor.load(std::memory_order_relaxed)) != editDeepColor ||
            static_cast<int>(vaapiConfig.deintMode.load(std::memory_order_relaxed)) != editDeintMode ||
            static_cast<int>(vaapiConfig.denoiseMode.load(std::memory_order_relaxed)) != editDenoiseMode ||
            (editDenoiseMode == static_cast<int>(DenoiseMode::Hw) &&
             vaapiConfig.denoiseLevel.load(std::memory_order_relaxed) != editDenoiseLevel) ||
            static_cast<int>(vaapiConfig.scaleMode.load(std::memory_order_relaxed)) != editScaleMode ||
            static_cast<int>(vaapiConfig.sharpenMode.load(std::memory_order_relaxed)) != editSharpenMode ||
            (editSharpenMode == static_cast<int>(SharpenMode::Hw) &&
             vaapiConfig.sharpenLevel.load(std::memory_order_relaxed) != editSharpenLevel);

        // Same for the display mode: a modeset costs a second of black on HDMI.
        const bool displayModeChanged =
            vaapiConfig.matchRefreshRate.load(std::memory_order_relaxed) != (editMatchRefreshRate != 0) ||
            vaapiConfig.matchResolution.load(std::memory_order_relaxed) != (editMatchResolution != 0) ||
            static_cast<int>(vaapiConfig.maxRefreshRate.load(std::memory_order_relaxed)) != editMaxRefreshRate ||
            static_cast<int>(vaapiConfig.minResolution.load(std::memory_order_relaxed)) != editMinResolution ||
            vaapiConfig.modeSwitchLiveTv.load(std::memory_order_relaxed) != (editModeSwitchLiveTv != 0) ||
            vaapiConfig.modeSwitchMediaplayer.load(std::memory_order_relaxed) != (editModeSwitchMediaplayer != 0) ||
            vaapiConfig.modeSwitchReplay.load(std::memory_order_relaxed) != (editModeSwitchReplay != 0);

        // Only the level in use warrants a rebuild.
        const int activeZoom = vaapiConfig.zoomActive.load(std::memory_order_relaxed);
        bool activePresetChanged = false;
        if (activeZoom >= 1 && activeZoom <= CONFIG_ZOOM_PRESET_COUNT) {
            activePresetChanged =
                editZoomLevel.at(static_cast<size_t>(activeZoom - 1)) != vaapiConfig.GetZoomLevelOfStop(activeZoom);
        }

        // --- Audio ---
        const PassthroughMode prevPassthrough = vaapiConfig.passthroughMode.exchange(
            static_cast<PassthroughMode>(editPassthroughMode), std::memory_order_relaxed);
        vaapiConfig.pcmChannelMode.store(static_cast<PcmChannelMode>(editPcmChannelMode), std::memory_order_relaxed);
        vaapiConfig.pcmLatency.store(editPcmLatency, std::memory_order_relaxed);
        vaapiConfig.passthroughLatency.store(editPassthroughLatency, std::memory_order_relaxed);
        SetupStore("PassthroughMode", editPassthroughMode);
        SetupStore("PcmChannelMode", editPcmChannelMode);
        SetupStore("PcmLatency", editPcmLatency);
        SetupStore("PassthroughLatency", editPassthroughLatency);

        // --- Video ---
        vaapiConfig.deintMode.store(static_cast<DeintMode>(editDeintMode), std::memory_order_relaxed);
        vaapiConfig.denoiseMode.store(static_cast<DenoiseMode>(editDenoiseMode), std::memory_order_relaxed);
        vaapiConfig.denoiseLevel.store(editDenoiseLevel, std::memory_order_relaxed);
        vaapiConfig.deband.store(editDeband != 0, std::memory_order_relaxed);
        vaapiConfig.scaleMode.store(static_cast<ScaleMode>(editScaleMode), std::memory_order_relaxed);
        vaapiConfig.sharpenMode.store(static_cast<SharpenMode>(editSharpenMode), std::memory_order_relaxed);
        vaapiConfig.sharpenLevel.store(editSharpenLevel, std::memory_order_relaxed);
        const HdrMode prevHdrMode =
            vaapiConfig.hdrMode.exchange(static_cast<HdrMode>(editHdrMode), std::memory_order_relaxed);
        vaapiConfig.deepColor.store(static_cast<DeepColorMode>(editDeepColor), std::memory_order_relaxed);
        SetupStore("DeinterlaceMode", editDeintMode);
        SetupStore("DenoiseMode", editDenoiseMode);
        SetupStore("DenoiseLevel", editDenoiseLevel);
        SetupStore("Deband", editDeband);
        SetupStore("ScaleMode", editScaleMode);
        SetupStore("SharpenMode", editSharpenMode);
        SetupStore("SharpenLevel", editSharpenLevel);
        SetupStore("HdrMode", editHdrMode);
        SetupStore("DeepColor", editDeepColor);

        // --- Display mode ---
        vaapiConfig.matchRefreshRate.store(editMatchRefreshRate != 0, std::memory_order_relaxed);
        vaapiConfig.matchResolution.store(editMatchResolution != 0, std::memory_order_relaxed);
        vaapiConfig.minResolution.store(static_cast<MinResolutionMode>(editMinResolution), std::memory_order_relaxed);
        vaapiConfig.maxRefreshRate.store(static_cast<MaxRefreshMode>(editMaxRefreshRate), std::memory_order_relaxed);
        vaapiConfig.modeSwitchLiveTv.store(editModeSwitchLiveTv != 0, std::memory_order_relaxed);
        vaapiConfig.modeSwitchReplay.store(editModeSwitchReplay != 0, std::memory_order_relaxed);
        vaapiConfig.modeSwitchMediaplayer.store(editModeSwitchMediaplayer != 0, std::memory_order_relaxed);
        SetupStore("MatchRefreshRate", editMatchRefreshRate);
        SetupStore("MatchResolution", editMatchResolution);
        SetupStore("MinResolution", editMinResolution);
        SetupStore("MaxRefreshRate", editMaxRefreshRate);
        SetupStore("ModeSwitchLiveTv", editModeSwitchLiveTv);
        SetupStore("ModeSwitchReplay", editModeSwitchReplay);
        SetupStore("ModeSwitchMediaplayer", editModeSwitchMediaplayer);

        // --- Zoom ---
        // Only the levels persist; zoomActive is transient.
        for (size_t i = 0; i < editZoomLevel.size(); ++i) {
            vaapiConfig.zoomLevel.at(i).store(editZoomLevel.at(i), std::memory_order_relaxed);
            SetupStore(*cString::sprintf("Zoom%zu", i + 1), editZoomLevel.at(i));
        }

        // --- Picture in picture ---
        // An open window takes a new size, margin or opacity with its next picture.
        vaapiConfig.pipSize.store(editPipSize, std::memory_order_relaxed);
        const PipPosition prevPipPosition =
            vaapiConfig.pipPosition.exchange(static_cast<PipPosition>(editPipPosition), std::memory_order_relaxed);
        vaapiConfig.pipMargin.store(editPipMargin, std::memory_order_relaxed);
        vaapiConfig.pipOpacity.store(editPipOpacity, std::memory_order_relaxed);
        SetupStore("PipSize", editPipSize);
        SetupStore("PipPosition", editPipPosition);
        SetupStore("PipMargin", editPipMargin);
        SetupStore("PipOpacity", editPipOpacity);

        // --- Ambient light ---
        // The client picks both up within a second, reconnecting for a new server; an emptied field means the default.
        vaapiConfig.hyperion.store(editHyperion != 0, std::memory_order_relaxed);
        SetupStore("Hyperion", editHyperion);
        SetupStore("HyperionServer", vaapiConfig.GetHyperionServer().c_str());

        // --- General ---
        vaapiConfig.clearOnChannelSwitch.store(editClearOnChannelSwitch != 0, std::memory_order_relaxed);
        vaapiConfig.quickAction.store(static_cast<QuickAction>(editQuickAction), std::memory_order_relaxed);
        SetupStore("ClearOnChannelSwitch", editClearOnChannelSwitch);
        SetupStore("QuickAction", editQuickAction);

        // --- Apply ---
        // A changed live preset acts now, not at the next zoom or content event; one set to 0 turns zoom off. The page
        // holds no device pointer, hence cDevice::PrimaryDevice().
        if (activePresetChanged) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                if (editZoomLevel.at(static_cast<size_t>(activeZoom - 1)) <= 0) {
                    (void)device->SetZoom(0);
                } else {
                    device->RefreshZoom();
                }
            }
        }
        // An unchanged corner leaves the window where the PIP menu moved it.
        if (static_cast<int>(prevPipPosition) != editPipPosition) {
            if (const auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                device->GetPip().ResetPosition();
            }
        }
        // Rebuilds only the filter graph. The 10-bit setting also moves the link depth, which the display applies with
        // its next video commit.
        if (postProcChanged) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                device->RefreshVideoFilters();
            }
        }
        // Runs the last published format through the new policy, or the output would stay on the last match.
        if (displayModeChanged) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                device->ReevaluateDisplayMode();
            }
        }
        // Nothing else repaints a held picture before the next one.
        if (static_cast<int>(prevHdrMode) != editHdrMode) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                device->RepaintHeldStill();
            }
        }
        // Audio otherwise re-reads the mode only at the next codec change. The quick toggle restores a previous non-off
        // mode.
        if (static_cast<int>(prevPassthrough) != editPassthroughMode) {
            if (auto *device = dynamic_cast<cVaapiDevice *>(cDevice::PrimaryDevice()); device != nullptr) {
                device->RefreshPassthrough(prevPassthrough);
            }
        }
        // A menu change bypasses SetupParse() and would leave no trace in the log.
        isyslog("vaapivideo: setup changed -- %s", vaapiConfig.BuildSummary().c_str());
    }

  private:
    // ========================================================================
    // === MENU ITEMS ===
    // ========================================================================
    /// Build the item list from the scratch values: at construction and when a choice shows or hides other items.
    /// cMenuEditItem strdup()s its label, so the temporary cString labels are safe.
    auto BuildMenu() -> void {
        Clear();
        // cMenuEditBoolItem defaults to "no"/"yes"; "off"/"on" match the string-select items.
        const char *const off = TranslateLabel("off");
        const char *const on = TranslateLabel("on");
        // Non-selectable section header, as in VDR's menu.c.
        const auto addHeader = [this](const char *label) -> void {
            Add(new cOsdItem(*cString::sprintf("--- %s ---", label), osUnknown, false));
        };

        // --- Audio ---
        addHeader(tr("Audio"));
        Add(new cMenuEditStraItem(tr("Audio passthrough"), &editPassthroughMode, kPassthroughCount,
                                  passthroughLabels.data()));
        // Ignored while passthrough is active; applies from the next decoded frame.
        Add(new cMenuEditStraItem(tr("PCM channels"), &editPcmChannelMode, kPcmChannelCount, pcmChannelLabels.data()));
        Add(new cMenuEditIntItem(tr("PCM audio latency (ms)"), &editPcmLatency, CONFIG_AUDIO_LATENCY_MIN_MS,
                                 CONFIG_AUDIO_LATENCY_MAX_MS));
        Add(new cMenuEditIntItem(tr("Passthrough audio latency (ms)"), &editPassthroughLatency,
                                 CONFIG_AUDIO_LATENCY_MIN_MS, CONFIG_AUDIO_LATENCY_MAX_MS));

        // --- Video ---
        // A "software:" choice runs its filter between hwdownload and hwupload (filter.cpp).
        addHeader(tr("Video"));
        Add(new cMenuEditStraItem(tr("Deinterlacing"), &editDeintMode, kDeintCount, deintLabels.data()));
        Add(new cMenuEditStraItem(tr("Denoising"), &editDenoiseMode, kDenoiseCount, denoiseLabels.data()));
        // Only the hardware filter takes a strength.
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
        Add(new cMenuEditStraItem(tr("HDR passthrough"), &editHdrMode, kHdrCount, hdrLabels.data()));
        Add(new cMenuEditStraItem(tr("10-bit output"), &editDeepColor, kDeepColorCount, deepColorLabels.data()));

        // --- Display mode ---
        // The match policies say WHAT to track, the source switches WHEN; all are off by default (fixed --resolution
        // mode). A switch costs about a second of black (HDMI link retrain), so live TV has its own.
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
        // Zoom-in factors in tenths of a percent (344 = +34.4%); 0 disables a level.
        addHeader(tr("Zoom (in 0.1% steps)"));
        for (size_t i = 0; i < editZoomLevel.size(); ++i) {
            Add(new cMenuEditIntItem(*cString::sprintf(tr("Zoom level %d"), static_cast<int>(i) + 1),
                                     &editZoomLevel.at(i), CONFIG_ZOOM_LEVEL_MIN, CONFIG_ZOOM_LEVEL_MAX));
        }

        // --- Picture in picture ---
        addHeader(tr("Picture in picture"));
        Add(new cMenuEditIntItem(tr("Size (% of the screen)"), &editPipSize, CONFIG_PIP_SIZE_MIN, CONFIG_PIP_SIZE_MAX));
        Add(new cMenuEditStraItem(tr("Position"), &editPipPosition, kPipPositionCount, pipPositionLabels.data()));
        Add(new cMenuEditIntItem(tr("Margin (% of the screen)"), &editPipMargin, CONFIG_PIP_MARGIN_MIN,
                                 CONFIG_PIP_MARGIN_MAX));
        Add(new cMenuEditIntItem(tr("Opacity (%)"), &editPipOpacity, CONFIG_PIP_OPACITY_MIN, CONFIG_PIP_OPACITY_MAX));

        // --- Ambient light ---
        addHeader(tr("Ambient light"));
        Add(new cMenuEditBoolItem(tr("Hyperion"), &editHyperion, off, on));
        hyperionServerItem = nullptr;
        hyperionStatusItem = nullptr;
        if (editHyperion != 0) {
            hyperionServerItem =
                new cMenuEditStrItem(tr("Hyperion server"), editHyperionServer.data(),
                                     static_cast<int>(editHyperionServer.size()), kHyperionServerChars);
            Add(hyperionServerItem);
            // Generation first: a change in between shows at the next refresh in ProcessKey().
            hyperionStatusShown = vaapiConfig.hyperionStatusGen.load(std::memory_order_acquire);
            hyperionStatusItem = new cOsdItem(HyperionStatusLabel().c_str(), osUnknown, false);
            Add(hyperionStatusItem);
        }

        // --- General ---
        addHeader(tr("General"));
        Add(new cMenuEditBoolItem(tr("Clear display on channel switch"), &editClearOnChannelSwitch, off, on));
        // Anything but off hides the main-menu entry the next time VDR builds that menu, which is on every open.
        Add(new cMenuEditStraItem(tr("Quick action"), &editQuickAction, kQuickActionCount, quickActionLabels.data()));
    }

    // ========================================================================
    // === LABELS ===
    // ========================================================================
    /// Menu words in enum order: cMenuEditStraItem stores the index, which setup.conf keeps as the enum value.
    ///@{
    static constexpr std::array kDeepColorLabels{
        DeepColorModeName(DeepColorMode::Off),
        DeepColorModeName(DeepColorMode::Auto),
    };
    static constexpr int kDeepColorCount = static_cast<int>(kDeepColorLabels.size());
    static_assert(kDeepColorCount == CONFIG_DEEP_COLOR_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kDeintLabels{
        DeintModeName(DeintMode::Auto),  DeintModeName(DeintMode::HwMotionAdaptive), DeintModeName(DeintMode::HwWeave),
        DeintModeName(DeintMode::HwBob), DeintModeName(DeintMode::SwBwdif),          DeintModeName(DeintMode::SwW3fdif),
    };
    static constexpr int kDeintCount = static_cast<int>(kDeintLabels.size());
    static_assert(kDeintCount == CONFIG_DEINT_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kDenoiseLabels{
        DenoiseModeName(DenoiseMode::Auto),      DenoiseModeName(DenoiseMode::Off),
        DenoiseModeName(DenoiseMode::SwMinimal), DenoiseModeName(DenoiseMode::SwEnhanced),
        DenoiseModeName(DenoiseMode::Hw),
    };
    static constexpr int kDenoiseCount = static_cast<int>(kDenoiseLabels.size());
    static_assert(kDenoiseCount == CONFIG_DENOISE_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kHdrLabels{
        HdrModeName(HdrMode::Auto),
        HdrModeName(HdrMode::On),
        HdrModeName(HdrMode::Off),
    };
    static constexpr int kHdrCount = static_cast<int>(kHdrLabels.size());
    static_assert(kHdrCount == CONFIG_HDR_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kMaxRefreshLabels{
        MaxRefreshModeName(MaxRefreshMode::Hz50),      MaxRefreshModeName(MaxRefreshMode::Hz60),
        MaxRefreshModeName(MaxRefreshMode::Hz100),     MaxRefreshModeName(MaxRefreshMode::Hz120),
        MaxRefreshModeName(MaxRefreshMode::Unlimited),
    };
    static constexpr int kMaxRefreshCount = static_cast<int>(kMaxRefreshLabels.size());
    static_assert(kMaxRefreshCount == CONFIG_MAX_REFRESH_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kMinResolutionLabels{
        MinResolutionModeName(MinResolutionMode::P576),
        MinResolutionModeName(MinResolutionMode::P720),
        MinResolutionModeName(MinResolutionMode::P1080),
        MinResolutionModeName(MinResolutionMode::P2160),
    };
    static constexpr int kMinResolutionCount = static_cast<int>(kMinResolutionLabels.size());
    static_assert(kMinResolutionCount == CONFIG_MIN_RESOLUTION_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kPassthroughLabels{
        PassthroughModeName(PassthroughMode::Auto),
        PassthroughModeName(PassthroughMode::On),
        PassthroughModeName(PassthroughMode::Off),
    };
    static constexpr int kPassthroughCount = static_cast<int>(kPassthroughLabels.size());
    static_assert(kPassthroughCount == CONFIG_PASSTHROUGH_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kPcmChannelLabels{
        PcmChannelModeName(PcmChannelMode::Auto),
        PcmChannelModeName(PcmChannelMode::Stereo),
        PcmChannelModeName(PcmChannelMode::Multichannel),
    };
    static constexpr int kPcmChannelCount = static_cast<int>(kPcmChannelLabels.size());
    static_assert(kPcmChannelCount == CONFIG_PCM_CHANNEL_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kPipPositionLabels{
        PipPositionName(PipPosition::TopLeft),
        PipPositionName(PipPosition::TopRight),
        PipPositionName(PipPosition::BottomRight),
        PipPositionName(PipPosition::BottomLeft),
    };
    static constexpr int kPipPositionCount = static_cast<int>(kPipPositionLabels.size());
    static_assert(kPipPositionCount == CONFIG_PIP_POSITION_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kQuickActionLabels{
        QuickActionName(QuickAction::Off),         QuickActionName(QuickAction::Zoom),
        QuickActionName(QuickAction::Mediaplayer), QuickActionName(QuickAction::Passthrough),
        QuickActionName(QuickAction::Ambient),     QuickActionName(QuickAction::Pip),
    };
    static constexpr int kQuickActionCount = static_cast<int>(kQuickActionLabels.size());
    static_assert(kQuickActionCount == CONFIG_QUICK_ACTION_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kScaleLabels{
        ScaleModeName(ScaleMode::Auto),
        ScaleModeName(ScaleMode::HwFast),
        ScaleModeName(ScaleMode::SwQuality),
        ScaleModeName(ScaleMode::SwFast),
    };
    static constexpr int kScaleCount = static_cast<int>(kScaleLabels.size());
    static_assert(kScaleCount == CONFIG_SCALE_MODE_COUNT, "menu labels out of sync with enum");
    static constexpr std::array kSharpenLabels{
        SharpenModeName(SharpenMode::Auto),     SharpenModeName(SharpenMode::Off), SharpenModeName(SharpenMode::SwMild),
        SharpenModeName(SharpenMode::SwMedium), SharpenModeName(SharpenMode::Hw),
    };
    static constexpr int kSharpenCount = static_cast<int>(kSharpenLabels.size());
    static_assert(kSharpenCount == CONFIG_SHARPEN_MODE_COUNT, "menu labels out of sync with enum");
    ///@}
    /// Characters of the Hyperion server item: host names, IPv4, and IPv6 in brackets with an optional "%interface"
    /// scope, each with an optional port.
    static constexpr const char *kHyperionServerChars = "abcdefghijklmnopqrstuvwxyz0123456789-._:%[]";
    /// The arrays above, translated. Plain members, so they exist before the ctor body runs BuildMenu() and live as
    /// long as the items that point at them.
    ///@{
    MenuLabels<kDeepColorLabels.size()> deepColorLabels{TranslateLabels(kDeepColorLabels)};
    MenuLabels<kDeintLabels.size()> deintLabels{TranslateLabels(kDeintLabels)};
    MenuLabels<kDenoiseLabels.size()> denoiseLabels{TranslateLabels(kDenoiseLabels)};
    MenuLabels<kHdrLabels.size()> hdrLabels{TranslateLabels(kHdrLabels)};
    MenuLabels<kMaxRefreshLabels.size()> maxRefreshLabels{TranslateLabels(kMaxRefreshLabels)};
    MenuLabels<kMinResolutionLabels.size()> minResolutionLabels{TranslateLabels(kMinResolutionLabels)};
    MenuLabels<kPassthroughLabels.size()> passthroughLabels{TranslateLabels(kPassthroughLabels)};
    MenuLabels<kPcmChannelLabels.size()> pcmChannelLabels{TranslateLabels(kPcmChannelLabels)};
    MenuLabels<kPipPositionLabels.size()> pipPositionLabels{TranslateLabels(kPipPositionLabels)};
    MenuLabels<kQuickActionLabels.size()> quickActionLabels{TranslateLabels(kQuickActionLabels)};
    MenuLabels<kScaleLabels.size()> scaleLabels{TranslateLabels(kScaleLabels)};
    MenuLabels<kSharpenLabels.size()> sharpenLabels{TranslateLabels(kSharpenLabels)};
    ///@}

    // ========================================================================
    // === SCRATCH COPIES ===
    // ========================================================================
    /// Scratch copies of the vaapiConfig fields of the same name, committed only in Store(), so Back discards
    /// everything. All int, as cMenuEdit*Item binds int: a bool is 0/1, an enum an index into its `k<Name>Labels`
    /// array.
    ///@{
    int editClearOnChannelSwitch;
    int editDeband;
    int editDeepColor;
    int editDeintMode;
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
    int editPipMargin;
    int editPipOpacity;
    int editPipPosition;
    int editPipSize;
    int editQuickAction;
    int editScaleMode;
    int editSharpenLevel;
    int editSharpenMode;
    ///@}
    /// Scratch copy of the Hyperion server, always terminated.
    std::array<char, CONFIG_HYPERION_SERVER_CAPACITY> editHyperionServer{};
    std::array<int, CONFIG_ZOOM_PRESET_COUNT> editZoomLevel{}; ///< Per-preset zoom level (tenths-of-%)

    // ========================================================================
    // === STATE ===
    // ========================================================================
    cOsdItem *hyperionServerItem{}; ///< The server item while it is listed, else null; owned by the menu
    bool hyperionServerRefused{};   ///< Store() refused editHyperionServer: ProcessKey() keeps the page open
    cOsdItem *hyperionStatusItem{}; ///< The status line while it is listed, else null; owned by the menu
    uint32_t hyperionStatusShown{}; ///< vaapiConfig.hyperionStatusGen the status line shows
};

// ============================================================================
// === QUICK ACTIONS ===
// ============================================================================

// The quick menu and the setup's "Quick action" share these one-shot actions. Each flashes the new state; the caller
// closes the OSD. QueueMessage(), as MainMenuAction() must not block.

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

/// "Picture in picture: <channel or off>" for the OSD.
[[nodiscard]] auto PipStatusLabel(const cVaapiDevice *device) -> std::string {
    const std::string channel = device != nullptr ? device->GetPip().GetChannelLabel() : std::string{};
    return std::format("{}: {}", tr("Picture in picture"), channel.empty() ? tr("off") : channel.c_str());
}

/// Toggle audio passthrough. A detached device keeps the new mode for its next audio open, so only a missing one is
/// refused.
auto RunPassthroughAction(cVaapiDevice *device) -> void {
    if (device == nullptr) {
        Skins.QueueMessage(mtWarning, tr("VAAPI device not ready"));
        return;
    }
    (void)device->TogglePassthrough();
    Skins.QueueMessage(mtInfo, cVaapiDevice::PassthroughStatusLabel().c_str());
}

/// Run the option of the SVDRP command PIP: a verb, a channel number or a channel ID.
[[nodiscard]] auto RunPipCommand(cVaapiPip &pip, const char *option) -> PipResult {
    if (strcasecmp(option, "on") == 0) {
        return pip.Toggle(/*keepOpen=*/true);
    }
    if (strcasecmp(option, "off") == 0) {
        pip.Close();
        return PipResult::Ok;
    }
    if (strcasecmp(option, "toggle") == 0) {
        return pip.Toggle();
    }
    if (strcasecmp(option, "up") == 0) {
        return pip.StepChannel(1);
    }
    if (strcasecmp(option, "down") == 0) {
        return pip.StepChannel(-1);
    }
    if (strcasecmp(option, "swap") == 0) {
        return pip.Swap();
    }
    if (strcasecmp(option, "show") == 0) {
        return pip.Show();
    }
    if (strcasecmp(option, "corner") == 0) {
        return pip.CycleCorner();
    }
    tChannelID channelID = tChannelID::FromString(option);
    if (isnumber(option)) {
        const std::string_view digits{option};
        int number = 0; // stays 0, which is no channel, when the digits exceed an int
        (void)std::from_chars(digits.data(), digits.data() + digits.size(), number);
        LOCK_CHANNELS_READ;
        const cChannel *channel = Channels->GetByNumber(number);
        channelID = channel != nullptr ? channel->GetChannelID() : tChannelID::InvalidID;
    }
    return pip.Open(channelID);
}

/// Cycle the zoom one stop; refused while detached.
auto RunZoomAction(cVaapiDevice *device) -> void {
    if (device == nullptr || !device->IsHardwareReady()) {
        Skins.QueueMessage(mtWarning, tr("VAAPI device not ready"));
        return;
    }
    (void)device->CycleZoom();
    Skins.QueueMessage(mtInfo, cVaapiDevice::ZoomStatusLabel().c_str());
}

// ============================================================================
// === TEST PATTERNS ===
// ============================================================================

/// Full-screen test pattern on the screen and the LEDs at once. Each phase reaches the client through
/// vaapiConfig.hyperionTest right after the OSD flush, so the Delay pattern shows the LEDs' own delay.
class cVaapiHyperionTest : public cOsdObject {
  public:
    cVaapiHyperionTest() : cOsdObject(true) {} ///< Fast response: each phase starts on time
    /// Ends the test: the client falls back to the video or effect.
    ~cVaapiHyperionTest() noexcept override { vaapiConfig.hyperionTest.store(0, std::memory_order_release); }
    /// VDR holds the OSD object by pointer: no copies, no moves.
    ///@{
    cVaapiHyperionTest(const cVaapiHyperionTest &) = delete;
    cVaapiHyperionTest(cVaapiHyperionTest &&) noexcept = delete;
    auto operator=(const cVaapiHyperionTest &) -> cVaapiHyperionTest & = delete;
    auto operator=(cVaapiHyperionTest &&) noexcept -> cVaapiHyperionTest & = delete;
    ///@}

    /// Up/Down switch the pattern, Left/Right step and hold it, OK or Back end the test; idle ticks advance the phase.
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
                // A running pattern would move on before the LEDs can be compared with the screen.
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

    /// Open the OSD over the whole screen, so the bands reach its edges, and show the first pattern.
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

  private:
    /// Draw the current phase with the pattern's name and the keys in a centered box, hand it to the client and start
    /// its time.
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

    bool held{};                                              ///< Left/Right stopped the phases from advancing
    std::unique_ptr<cOsd> osd;                                ///< Full-screen OSD; null when it cannot be opened
    HyperionTestPattern pattern{HyperionTestPattern::Colors}; ///< Pattern on screen
    unsigned phase{};                                         ///< Phase of `pattern` on screen
    cTimeMs phaseTimer;                                       ///< Runs out when the next phase is due
};

/// A test pattern is wanted: set by the ambient light menu, consumed by MainMenuAction(), both on the main thread.
[[nodiscard]] auto PendingHyperionTest() -> bool & {
    static bool pending = false;
    return pending;
}

/// Close the menus and open the test pattern through MainMenuAction(): over an open menu it would lose the screen
/// whenever the skin redraws the menu.
auto RequestHyperionTest() -> void {
    PendingHyperionTest() = true;
    // CallPlugin() fails only while another call is pending. A flag left set would show the test at the next menu open.
    if (!cRemote::CallPlugin(PLUGIN_NAME)) [[unlikely]] {
        esyslog("vaapivideo: cannot open the test pattern -- CallPlugin busy");
        PendingHyperionTest() = false;
    }
}

// ============================================================================
// === AMBIENT LIGHT MENU ===
// ============================================================================

/// What the ambient light shows: the video, nothing, or an effect Hyperion lists; "Test pattern" opens
/// cVaapiHyperionTest.
class cVaapiAmbientMenu : public cOsdMenu {
  public:
    /// Asks the client for fresh effect names.
    cVaapiAmbientMenu() : cOsdMenu(tr("Ambient light")) {
        vaapiConfig.hyperionEffectsPending.store(true, std::memory_order_release);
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
        if (key == kNone && listed != vaapiConfig.hyperionEffectsGen.load(std::memory_order_acquire)) {
            BuildMenu();
            Display();
        }
        return state;
    }

  private:
    static constexpr int kFixedLines = 3; ///< Video, Off and the test pattern come before the effects

    /// (Re)build the lines; the cursor goes to the current pick.
    auto BuildMenu() -> void {
        listed = vaapiConfig.hyperionEffectsGen.load(std::memory_order_acquire);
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
    uint32_t listed{};                ///< hyperionEffectsGen the lines were built from
};

// ============================================================================
// === PICTURE IN PICTURE MENU ===
// ============================================================================

/// Controls the picture-in-picture window. Each line has a digit for key macros and closes the menu, or it would cover
/// the window.
class cVaapiPipMenu : public cOsdMenu {
  public:
    /// @p deviceArg may be null (no device).
    explicit cVaapiPipMenu(cVaapiDevice *deviceArg) : cOsdMenu(tr("Picture in picture")), device(deviceArg) {
        SetHasHotkeys();
        Add(new cOsdItem(hk(PipStatusLabel(device).c_str())));
        Add(new cOsdItem(hk(tr("Swap with the main picture"))));
        Add(new cOsdItem(hk(tr("Next channel"))));
        Add(new cOsdItem(hk(tr("Previous channel"))));
        Add(new cOsdItem(hk(tr("Next corner"))));
        Add(new cOsdItem(hk(tr("Switch to this channel"))));
    }

    /// OK, or the digit of a line, runs it.
    [[nodiscard]] auto ProcessKey(eKeys key) -> eOSState override {
        const eOSState state = cOsdMenu::ProcessKey(key);
        if (state == osUnknown && (key & ~k_Repeat) == kOk) {
            const PipResult result = device != nullptr ? RunLine() : PipResult::NoDevice;
            // Success shows in the window itself, and VDR drops a key pressed during a message: only report failures.
            if (result != PipResult::Ok) {
                Skins.QueueMessage(mtWarning, tr(PipResultText(result)));
            }
            return osEnd;
        }
        return state;
    }

  private:
    /// Run the current line.
    [[nodiscard]] auto RunLine() -> PipResult {
        cVaapiPip &pip = device->GetPip();
        switch (Current()) {
            case 0:
                return pip.Toggle();
            case 1:
                return pip.Swap();
            case 2:
                return pip.StepChannel(1);
            case 3:
                return pip.StepChannel(-1);
            case 4:
                return pip.CycleCorner();
            default:
                return pip.Show();
        }
    }

    cVaapiDevice *device; ///< Borrowed; null without a device
};

// ============================================================================
// === QUICK MENU ===
// ============================================================================

/// The plugin's main menu, which a setup "Quick action" bypasses. VDR gives a plugin a single menu hook, so key macros
/// reach a line by its position (such as `@vaapivideo Down Ok`): new lines go at the end. Picture in picture has the
/// Blue key too, as its position depends on Hyperion.
class cVaapiQuickMenu : public cOsdMenu {
  public:
    /// @p deviceArg may be null (no device); @p mediaDirArg is the mediaplayer's browser root.
    cVaapiQuickMenu(cVaapiDevice *deviceArg, std::string mediaDirArg)
        : cOsdMenu(tr("VAAPI Video")), device(deviceArg), mediaDir(std::move(mediaDirArg)) {
        BuildMenu();
        SetHelp(nullptr, nullptr, nullptr, "PIP");
    }

    /// OK runs the action of the line, Blue opens the picture-in-picture menu.
    [[nodiscard]] auto ProcessKey(eKeys key) -> eOSState override {
        const eOSState state = cOsdMenu::ProcessKey(key);
        if (HasSubMenu()) {
            return state; // the key was the submenu's
        }
        if (state == osUnknown && key == kBlue) {
            return AddSubMenu(new cVaapiPipMenu(device));
        }
        if (state == osUnknown && (key & ~k_Repeat) == kOk) {
            switch (Current()) {
                case 0: // Zoom
                    RunZoomAction(device);
                    return osEnd;
                case 1: // Mediaplayer
                    return AddSubMenu(new cVaapiFileBrowser(mediaDir));
                case 2: // Audio passthrough
                    RunPassthroughAction(device);
                    return osEnd;
                default: // Ambient light, picture in picture
                    if (Current() == Count() - 1) {
                        return AddSubMenu(new cVaapiPipMenu(device));
                    }
                    return AddSubMenu(new cVaapiAmbientMenu());
            }
        }
        return state;
    }

  private:
    /// (Re)build the lines, which show the current state.
    auto BuildMenu() -> void {
        const int currentItem = Current();
        Clear();
        Add(new cOsdItem(cVaapiDevice::ZoomStatusLabel().c_str()));
        Add(new cOsdItem(tr("Mediaplayer")));
        Add(new cOsdItem(cVaapiDevice::PassthroughStatusLabel().c_str()));
        if (vaapiConfig.hyperion.load(std::memory_order_relaxed)) {
            Add(new cOsdItem(AmbientStatusLabel().c_str()));
        }
        Add(new cOsdItem(PipStatusLabel(device).c_str()));
        SetCurrent(Get(currentItem < 0 ? 0 : currentItem));
    }

    cVaapiDevice *device; ///< Borrowed; null without a device
    std::string mediaDir; ///< Browser root for the mediaplayer item
};

// ============================================================================
// === PLUGIN ===
// ============================================================================

/// The VDR plugin: command line, lifecycle, setup menu, SVDRP and services.
class cVaapiVideoPlugin : public cPlugin {
  public:
    cVaapiVideoPlugin();                    ///< ALSA "default"; no device until Initialize()
    ~cVaapiVideoPlugin() noexcept override; ///< Trivial: VDR deletes the device
    /// VDR loads one instance and holds it by pointer: no copies, no moves.
    ///@{
    cVaapiVideoPlugin(const cVaapiVideoPlugin &) = delete;
    cVaapiVideoPlugin(cVaapiVideoPlugin &&) = delete;
    auto operator=(const cVaapiVideoPlugin &) -> cVaapiVideoPlugin & = delete;
    auto operator=(cVaapiVideoPlugin &&) -> cVaapiVideoPlugin & = delete;
    ///@}

    // ========================================================================
    // === cPlugin OVERRIDES ===
    // ========================================================================
    /// VDR plugin API (see VDR's PLUGINS.html); the top of this file lists the call order.
    ///@{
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
    /// The DRM device: -d, else /dev/dri/card0, else the first primary node libdrm lists. Empty, with the reason
    /// logged, on failure.
    [[nodiscard]] auto ResolveDrmDevice() const -> cString;

    // ========================================================================
    // === STATE ===
    // ========================================================================
    cString audioDevice;   ///< ALSA device (-a)
    cString connectorName; ///< DRM connector (-c); empty = first connected
    /// Non-owning: cDevice registers itself with VDR on construction, and cDevice::Shutdown() deletes it after every
    /// Stop().
    cVaapiDevice *device{nullptr};
    cString drmPath;           ///< DRM device path (-d); empty = auto-detect
    cString mediaDir{"/"};     ///< Mediaplayer start directory (-m)
    bool startDetached{false}; ///< -D: no hardware until ATTA or a primary-device switch
};

cVaapiVideoPlugin::cVaapiVideoPlugin() : audioDevice("default") {}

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
    FlushBookmarks(); // staged off-thread by an SVDRP teardown
}

auto cVaapiVideoPlugin::Initialize() -> bool {
    // PPS/SPS parse errors at the start of every stream would flood the log.
    av_log_set_level(AV_LOG_FATAL);

    // cVaapiDevice is created here, not in Start(): VDR sets the primary device between all Initialize() and all
    // Start() calls, and skins query cOsdProvider::SupportsTrueColor() in their Start(), which needs the OSD provider
    // that MakePrimaryDevice() registers.

    const cString resolvedDrm = ResolveDrmDevice();
    if (isempty(*resolvedDrm)) {
        return false;
    }

    device = new cVaapiDevice(); // VDR's device registry owns it from here on

    if (!device->Initialize(*resolvedDrm, *audioDevice,
                            isempty(*connectorName) ? std::string_view{} : std::string_view{*connectorName},
                            startDetached)) {
        esyslog("vaapivideo: device initialization failed -- VDR exits, see the errors above");
        device = nullptr; // VDR still destroys the instance
        return false;
    }
    return true;
}

auto cVaapiVideoPlugin::MainMenuAction() -> cOsdObject * {
    // Requested by the ambient light menu, which closed for it.
    if (std::exchange(PendingHyperionTest(), false) && vaapiConfig.hyperion.load(std::memory_order_relaxed)) {
        return new cVaapiHyperionTest();
    }
    std::string dir = isempty(*mediaDir) ? std::string{"/"} : std::string{*mediaDir};
    // Stop in the replay control and the end of a file lead back to the browser.
    if (TakeBrowserReopen()) {
        return new cVaapiFileBrowser(std::move(dir));
    }
    // A quick action runs directly, so a key macro needs no navigation keys; a null return closes the OSD.
    switch (vaapiConfig.quickAction.load(std::memory_order_relaxed)) {
        case QuickAction::Zoom:
            RunZoomAction(device);
            return nullptr;
        case QuickAction::Mediaplayer:
            return new cVaapiFileBrowser(std::move(dir));
        case QuickAction::Passthrough:
            RunPassthroughAction(device);
            return nullptr;
        case QuickAction::Ambient:
            if (!vaapiConfig.hyperion.load(std::memory_order_relaxed)) {
                Skins.QueueMessage(mtWarning, tr("Hyperion is switched off"));
                return nullptr;
            }
            return new cVaapiAmbientMenu();
        case QuickAction::Pip:
            return new cVaapiPipMenu(device);
        case QuickAction::Off:
            break;
    }
    return new cVaapiQuickMenu(device, std::move(dir));
}

auto cVaapiVideoPlugin::MainMenuEntry() -> const char * {
    // A quick action hides the entry; VDR still routes @vaapivideo key macros to MainMenuAction().
    return vaapiConfig.quickAction.load(std::memory_order_relaxed) == QuickAction::Off ? tr("VAAPI Video") : nullptr;
}

auto cVaapiVideoPlugin::MainThreadHook() -> void {
    PollMediaplayer();
    if (device != nullptr) [[likely]] {
        device->GetPip().Poll();
    }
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

    // getopt state is process-global. As in VDR's plugin.c, 0 reinitializes it fully in glibc and musl; 1 would keep
    // the state of the previous parse.
    optind = 0;
    int option{};
    while ((option = getopt_long(argc, argv, "d:a:c:r:m:Dt", kLongOptions.data(), nullptr)) != -1) {
        switch (option) {
            case 'd':
                if (optarg == nullptr || *optarg == '\0') {
                    esyslog("vaapivideo: empty DRM device argument");
                    return false;
                }
                drmPath = optarg;
                break;
            case 'a':
                if (optarg == nullptr || *optarg == '\0') {
                    esyslog("vaapivideo: empty audio device argument");
                    return false;
                }
                audioDevice = optarg;
                break;
            case 'c':
                if (optarg == nullptr || *optarg == '\0') {
                    esyslog("vaapivideo: empty connector argument");
                    return false;
                }
                connectorName = optarg;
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
                dsyslog("vaapivideo: set mediaplayer start directory '%s'", *mediaDir);
                break;
            case 'D':
                startDetached = true;
                break;
            case 't':
                vaapiConfig.trace.store(true, std::memory_order_relaxed);
                isyslog("vaapivideo: tracing on -- the trace lines need VDR log level 3");
                break;
            default:
                esyslog("vaapivideo: unrecognized command-line option -- see stderr");
                return false;
        }
    }
    return true;
}

// Service API. A null data only asks whether the service exists; otherwise the typed result is filled in.
//   "VaapiVideo-Available-v1.0"    -- bool*     -- hardware decoder is ready
//   "VaapiVideo-IsReady-v1.0"      -- bool*     -- device fully initialized (not detached)
//   "VaapiVideo-DeviceType-v1.0"   -- cString*  -- device type ("VAAPI"; "N/A" without a device)
//   "VaapiVideo-FirstPicture-v1.0" -- uint64_t* -- stream count << 1 | first picture committed; 0: none to come
//   "Mediaplayer-Control-v1.0"     -- MediaplayerServiceV1* -- mediaplayer command in, playback state out
auto cVaapiVideoPlugin::Service(const char *serviceId, void *data) -> bool {
    if (serviceId == nullptr) {
        return false;
    }

    if (strcmp(serviceId, "VaapiVideo-Available-v1.0") == 0) {
        if (data != nullptr) {
            *static_cast<bool *>(data) = device != nullptr && device->HasDecoder();
        }
        return true;
    }

    if (strcmp(serviceId, "VaapiVideo-IsReady-v1.0") == 0) {
        if (data != nullptr) {
            *static_cast<bool *>(data) = device != nullptr && device->IsHardwareReady();
        }
        return true;
    }

    if (strcmp(serviceId, "VaapiVideo-DeviceType-v1.0") == 0) {
        if (data != nullptr) {
            *static_cast<cString *>(data) = device ? device->DeviceType() : "N/A";
        }
        return true;
    }

    if (strcmp(serviceId, "VaapiVideo-FirstPicture-v1.0") == 0) {
        if (data != nullptr) {
            *static_cast<uint64_t *>(data) = device ? device->GetFirstPicture() : 0;
        }
        return true;
    }

    // Player-neutral ID: the caller need not know which plugin plays.
    if (strcmp(serviceId, "Mediaplayer-Control-v1.0") == 0) {
        if (data != nullptr) {
            // Copied, not cast, as the buffer is an object of the caller's own declaration; its size tells that layout
            // from another one before anything is written.
            uint32_t size = 0;
            std::memcpy(&size, data, sizeof(size));
            if (size != sizeof(MediaplayerServiceV1)) {
                return false;
            }
            MediaplayerServiceV1 request;
            std::memcpy(&request, data, sizeof(request));
            ServeMediaplayer(request);
            std::memcpy(data, &request, sizeof(request));
        }
        return true;
    }

    return false; // VDR asks the other plugins
}

auto cVaapiVideoPlugin::SetupMenu() -> cMenuSetupPage * { return new cMenuSetupVaapi(); }

auto cVaapiVideoPlugin::SetupParse(const char *Name, const char *Value) -> bool {
    return vaapiConfig.SetupParse(Name, Value);
}

auto cVaapiVideoPlugin::Start() -> bool {
    if (!device) [[unlikely]] {
        esyslog("vaapivideo: cannot start -- device not created");
        return false;
    }
    device->FindZapCache(); // before VDR's first live switch, which follows every plugin's Start()

    // Detached: arms the MakePrimaryDevice() gate, so a later primary switch attaches; the promotion from setup.conf,
    // which has already run, did not.
    if (!device->IsHardwareReady()) {
        device->MarkStartupComplete();
        return true;
    }

    // VDR has already promoted the setup.conf primary; take over if that is another device (first run, misconfigured).
    if (!device->IsPrimaryDevice()) {
        const int primaryIndex = device->DeviceNumber() + 1;
        if (!cDevice::SetPrimaryDevice(primaryIndex)) {
            // SetPrimaryDevice() looks the device up in VDR's table; SetPrimary() calls MakePrimaryDevice() without it,
            // for a device registered late.
            dsyslog("vaapivideo: SetPrimaryDevice(%d) failed -- falling back to SetPrimary()", primaryIndex);
            device->SetPrimary(true);
        }
    }

    if (!device->IsPrimaryDevice()) {
        esyslog("vaapivideo: cannot become the primary device -- aborting");
        device = nullptr;
        return false;
    }
    device->MarkStartupComplete();
    return true;
}

auto cVaapiVideoPlugin::Stop() -> void {
    // The folder-delete worker logs and queues OSD messages: end it before VDR tears those down.
    ShutdownFolderDelete();
    if (device) {
        device->GetPip().Close(); // frees its tuner before VDR deletes the devices
        // Before VDR destroys cVaapiDevice, so that no OSD teardown reaches a freed display.
        if (auto *provider = cVaapiOsdProvider::GetInstance()) {
            provider->DetachDisplay();
        }
        device = nullptr;
    }

    isyslog("vaapivideo: stopped");
}

auto cVaapiVideoPlugin::SVDRPCommand(const char *command, const char *option, int &replyCode) -> cString {
    // SVDRP reply codes: 900=success, 550=action not taken, 500=unknown command.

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
            vaapiConfig.hyperionEffectsPending.store(true, std::memory_order_release); // fresh for the next query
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
        const auto same = [pick](std::string_view word) -> bool { return IsEqualIgnoringCase(word, pick); };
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

    if (strcasecmp(command, "ATTA") == 0) {
        if (!device) [[unlikely]] {
            replyCode = 550;
            return "No VAAPI device";
        }
        if (device->IsHardwareReady()) [[unlikely]] {
            replyCode = 550;
            return "VAAPI device is already attached";
        }
        if (!device->Attach()) {
            replyCode = 550;
            return "VAAPI device attach failed - check logs for details";
        }
        // A device that is not primary would hold the hardware but not render. SetPrimaryDevice() is synchronous.
        if (!device->IsPrimaryDevice()) {
            isyslog("vaapivideo: ATTA -- making device %d primary", device->DeviceNumber() + 1);
            cDevice::SetPrimaryDevice(device->DeviceNumber() + 1);
        }
        if (device->IsPrimaryDevice()) {
            LOCK_CHANNELS_READ;
            if (const cChannel *channel = Channels->GetByNumber(cDevice::CurrentChannel())) {
                cDevice::PrimaryDevice()->SwitchChannel(channel, true);
            }
        }
        replyCode = 900;
        return "VAAPI device attached to hardware";
    }

    if (strcasecmp(command, "CONF") == 0) {
        replyCode = 900;
        return cString::sprintf("Configuration:\n%s", vaapiConfig.BuildSummary().c_str());
    }

    if (strcasecmp(command, "DETA") == 0) {
        if (!device) [[unlikely]] {
            replyCode = 550;
            return "No VAAPI device";
        }
        if (!device->IsHardwareReady()) [[unlikely]] {
            replyCode = 550;
            return "VAAPI device is already detached";
        }
        const bool vtYielded = device->Detach();
        replyCode = 900;
        if (vtYielded) {
            return "VAAPI device detached from hardware";
        }
        // The VT yield failed (no CAP_SYS_TTY_CONFIG, or stdin is not a VT); the log has details.
        return "VAAPI device detached -- press Ctrl+Alt+F<n> to restore the console "
               "(see README: console and keyboard integration)";
    }

    if (strcasecmp(command, "MODE") == 0) {
        if (!device) [[unlikely]] {
            replyCode = 550;
            return "No VAAPI device";
        }
        if (!device->IsHardwareReady()) [[unlikely]] {
            replyCode = 550;
            return "VAAPI device detached (hardware not attached) -- use ATTA to attach";
        }
        replyCode = 900;
        return cString::sprintf("%s", device->BuildDisplayModeReport().c_str());
    }

    if (strcasecmp(command, "PIP") == 0) {
        if (!device || !device->IsHardwareReady()) {
            replyCode = 550;
            return "VAAPI device not ready";
        }
        cVaapiPip &pip = device->GetPip();
        if (option != nullptr && *option != '\0') {
            const PipResult result = RunPipCommand(pip, option);
            if (result != PipResult::Ok) {
                Skins.QueueMessage(mtWarning, tr(PipResultText(result)));
                replyCode = 550;
                return PipResultText(result);
            }
        }
        replyCode = 900;
        return cString::sprintf("Picture in picture: %s", pip.GetStatus().c_str());
    }

    if (strcasecmp(command, "PLAY") == 0) {
        if (option == nullptr || *option == '\0') {
            replyCode = 550;
            return "PLAY needs a path or URL";
        }
        if (const MediaplayerFault fault = StartPlayback({.title = {}, .uri = option});
            fault.code != MediaplayerError::None) {
            replyCode = 550;
            return cString::sprintf("Cannot play %s: %s", option, fault.text.c_str());
        }
        replyCode = 900;
        return cString::sprintf("Playback requested: %s", option); // the entry opens later, on the demux thread
    }

    if (strcasecmp(command, "STAT") == 0) {
        if (!device) [[unlikely]] {
            replyCode = 550;
            return "No VAAPI device";
        }
        if (!device->IsHardwareReady()) [[unlikely]] {
            replyCode = 550;
            return "VAAPI device detached (hardware not attached) -- use ATTA to attach";
        }

        int width = 0;
        int height = 0;
        double aspect = 1.0;
        device->GetOsdSize(width, height, aspect);

        // The LIVE mode, not vaapiConfig.display: with mode switching, --resolution is only the default.
        const double refreshHz = static_cast<double>(device->GetActiveRefreshMilliHz()) / 1000.0;
        replyCode = 900;
        return cString::sprintf("VAAPI Device Status:\n"
                                "Type: %s\n"
                                "Decoder: %s\n"
                                "Display Resolution: %dx%d\n"
                                "Refresh Rate: %.3f Hz\n"
                                "Picture in Picture: %s",
                                *device->DeviceType(), device->HasDecoder() ? "Ready" : "Not Ready", width, height,
                                refreshHz, device->GetPip().GetStatus().c_str());
    }

    if (strcasecmp(command, "TRACE") == 0) {
        // Works while detached too: the flag only gates logging.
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
        if (SysLogLevel <= 2) {
            return "Tracing on -- but VDR runs below log level 3, so the trace lines are discarded";
        }
        return "Tracing on";
    }

    if (strcasecmp(command, "ZOOM") == 0) {
        if (!device || !device->IsHardwareReady()) {
            replyCode = 550;
            return "VAAPI device not ready";
        }
        if (option == nullptr || *option == '\0' || strcasecmp(option, "next") == 0) {
            (void)device->CycleZoom();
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
            (void)device->SetZoom(parsed);
        }
        // On the OSD too, as a key bound to `svdrpsend ... ZOOM next` shows no reply. QueueMessage() is safe off the
        // main thread.
        Skins.QueueMessage(mtInfo, cVaapiDevice::ZoomStatusLabel().c_str());
        replyCode = 900;
        return cString::sprintf("%s", cVaapiDevice::ZoomStatusLabel(/*localized=*/false).c_str());
    }

    replyCode = 500;
    return {"Unknown SVDRP command"};
}

auto cVaapiVideoPlugin::SVDRPHelpPages() -> const char ** {
    // Built apart, as clang-tidy's bugprone-suspicious-missing-comma takes a concatenated pair in the array for a
    // missing comma.
    static const cString kModeHelp =
        cString::sprintf("MODE\n    List the connector's usable display modes with exact refresh rates, the active "
                         "and default mode, and the mode the matcher would pick for the current stream.");
    // Static, as the array keeps a pointer into it.
    static const cString kZoomHelp = cString::sprintf(
        "ZOOM [next|0-%d]\n    Cycle manual zoom or pick a stop (0=off, 1-%d=preset). Resets on content change.",
        CONFIG_ZOOM_PRESET_COUNT, CONFIG_ZOOM_PRESET_COUNT);
    // Not const: VDR's interface is const char **.
    static auto helpPages = std::to_array<const char *>({
        "AMBI [video|off|<effect>]\n    Show the ambient light and Hyperion's effects, or pick the video, nothing, "
        "or an effect.",
        "ATTA\n    Re-attach to the DRM/VAAPI hardware and restart all subsystem threads.",
        "CONF\n    Display current configuration settings.",
        "DETA\n    Detach from the DRM/VAAPI hardware, allowing other applications to use the display.",
        *kModeHelp,
        "PIP [on|off|toggle|up|down|swap|show|corner|<number>|<id>]\n"
        "    Open the picture-in-picture window with the current or the given channel, or close it; step its channel,\n"
        "    swap it with the main one, switch to it, or move it to the next corner (no argument shows its state).",
        "PLAY <path|URL>\n    Play a local file or folder, an .m3u/.m3u8 playlist, or a URL in the mediaplayer.",
        "STAT\n    Show the device type, decoder state, display resolution, refresh rate and picture in picture.",
        "TRACE [on|off]\n    Turn A/V-sync and stream-start tracing on or off (no argument queries it).",
        *kZoomHelp,
        nullptr,
    });
    return helpPages.data();
}

// ============================================================================
// === DRM DEVICE LOOKUP ===
// ============================================================================

auto cVaapiVideoPlugin::ResolveDrmDevice() const -> cString {
    if (!isempty(*drmPath)) {
        return drmPath;
    }

    // card0 is right on nearly every single-GPU system.
    if (access("/dev/dri/card0", R_OK | W_OK) == 0) {
        return "/dev/dri/card0";
    }
    const int card0Error = errno; // mostly ENOENT: the boot framebuffer (simpledrm) took number 0 and is gone

    cDrmDevices drmEnum;
    if (!drmEnum.Enumerate()) {
        esyslog("vaapivideo: cannot enumerate DRM devices -- pass one with -d /dev/dri/cardN");
        return {};
    }

    for (const auto &drmDevice : drmEnum) {
        if (drmDevice && (drmDevice->available_nodes & (1 << DRM_NODE_PRIMARY))) {
            const char *primaryNode = drmDevice->nodes[DRM_NODE_PRIMARY];
            dsyslog("vaapivideo: using '%s' -- first DRM device found, cannot use '/dev/dri/card0': %s", primaryNode,
                    std::strerror(card0Error));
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

/// Exports the factory that VDR's plugin loader calls (see PLUGINS.html).
// NOLINTNEXTLINE(misc-const-correctness) -- VDR's macro declares VDRPluginDestroyer(PluginClass *p)
VDRPLUGINCREATOR(cVaapiVideoPlugin);
