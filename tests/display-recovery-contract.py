#!/usr/bin/env python3
"""Exercise the production mode-drift recovery with a fake DRM CRTC."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
src = (root / "src/display.cpp").read_text()
init = src[src.index("auto cVaapiDisplay::Initialize("):src.index("auto cVaapiDisplay::IsInitialized(")]
assert "ApplyDisplayMode(displayMode, /*blankPlanes=*/true)" in init
assert init.index("displayRecoveryPending = true;") < init.index("Start();")
action = src[src.index("auto cVaapiDisplay::Action("):src.index("auto cVaapiDisplay::BindDrmPlane(")]
assert action.index("if (displayRecoveryPending)") > action.index("frameInFlight.store(false")
assert "wantsEvent && (origErrno == ENOSPC || origErrno == EINVAL)" in src
start = src.index("auto cVaapiDisplay::RecoverDisplayMode()")
end = src.index("auto cVaapiDisplay::PerformDisplayModeChange()", start)
method = src[start:end]
prefix = r'''
#include <atomic>
#include <cassert>
#include <cstdint>
#include <memory>
struct cMutex {};
struct cMutexLock { explicit cMutexLock(cMutex*) {} };
struct drmModeModeInfo { unsigned hdisplay{}, vdisplay{}, rate{}; };
struct drmModeCrtc { bool mode_valid{}; drmModeModeInfo mode{}; };
static drmModeCrtc live{true, {3840, 2160, 30000}};
static bool readOk = true;
auto drmModeGetCrtc(int, uint32_t) -> drmModeCrtc* { return readOk ? new drmModeCrtc(live) : nullptr; }
void drmModeFreeCrtc(drmModeCrtc* p) { delete p; }
bool IsSameOutputMode(const drmModeModeInfo& a, const drmModeModeInfo& b) {
    return a.hdisplay == b.hdisplay && a.vdisplay == b.vdisplay && a.rate == b.rate;
}
unsigned ModeRefreshMilliHz(const drmModeModeInfo& mode) { return mode.rate; }
template<class... Args> void isyslog(const char*, Args...) {}
struct cVaapiDisplay {
    cMutex modeRequestMutex, osdMutex;
    drmModeModeInfo activeMode{1920,1080,50000};
    int drmFd = 1;
    uint32_t crtcId = 77;
    bool accept = true, osdDirty = false;
    int attempts = 0, resets = 0;
    uint32_t lastCommittedOsdFbId = 182, osdGeneration = 4;
    std::atomic<bool> videoPlaneDetached{false};
    bool ApplyDisplayMode(const drmModeModeInfo& wanted, bool blank) {
        ++attempts;
        assert(blank);
        if (!accept) return false;
        live = {true, wanted};
        return true;
    }
    void ResetPlaneStateCaches() { ++resets; }
    void RecoverDisplayMode();
};
'''
suffix = r'''
int main() {
    cVaapiDisplay d;
    readOk = false; d.RecoverDisplayMode(); assert(d.attempts == 0);
    readOk = true;
    d.accept = false; d.RecoverDisplayMode();
    assert(d.attempts == 1 && d.resets == 0 && d.lastCommittedOsdFbId == 182);
    assert(!d.osdDirty && !d.videoPlaneDetached && d.osdGeneration == 4);
    d.accept = true; d.RecoverDisplayMode();
    assert(d.attempts == 2 && d.resets == 1 && d.lastCommittedOsdFbId == 0);
    assert(d.osdDirty && d.videoPlaneDetached && d.osdGeneration == 5);
    assert(IsSameOutputMode(live.mode, d.activeMode));
    d.RecoverDisplayMode(); assert(d.attempts == 2);
    live.mode_valid = false; d.RecoverDisplayMode(); assert(d.attempts == 3);
}
'''
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "contract.cpp"
    p.write_text(prefix + method + suffix)
    exe = Path(d) / "contract"
    subprocess.run(["g++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                    str(p), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
print("VAAPIVIDEO_DISPLAY_RECOVERY_CONTRACT=PASS")
