// host/overlay_layers.h keep(): which layer each Overlays mode lets in.
#include "host/overlay_layers.h"

#include <cstdio>
#include <cstring>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}
const char* g_running = "";
bool running(const char* exe) { return std::strstr(g_running, exe) != nullptr; }
}  // namespace

int main() {
    using overlay_layers::keep;
    using overlay_layers::Mode;
    overlay_layers::Facts f;
    f.running = running;
    const auto in = [&](const char* layer, Mode m) { return keep(layer, m, f, nullptr); };

    g_running = "";
    check(!in("VK_LAYER_RTSS", Mode::Auto), "Auto: RTSS out with RTSS not running");
    check(!in("VK_LAYER_OBS_HOOK", Mode::Auto), "Auto: OBS out with OBS not running");
    check(!in("VK_LAYER_CAPFRAMEX_overlay", Mode::Auto), "Auto: CapFrameX out with it not running");
    check(!in("VK_LAYER_reshade", Mode::Auto), "Auto: ReShade out with no ReShade.ini");
    check(!in("VK_LAYER_VALVE_steam_overlay", Mode::Auto), "Auto: Steam's overlay out when Steam did not start the game");
    check(in("VK_LAYER_AMD_switchable_graphics", Mode::Auto), "Auto: AMD's switchable graphics in");
    check(in("VK_LAYER_NV_optimus", Mode::None), "None: NVIDIA's Optimus in");
    check(in("VK_LAYER_VALVE_steam_fossilize", Mode::None), "fossilize left to its own rule");
    check(in("VK_LAYER_SOMETHING_new", Mode::Auto), "Auto: an unknown layer stays in");
    check(!in("VK_LAYER_SOMETHING_new", Mode::None), "None: an unknown layer out");
    check(in("VK_LAYER_RTSS", Mode::All), "All: RTSS in");

    g_running = "rtss.exe obs64.exe capframex.exe";
    check(in("VK_LAYER_RTSS", Mode::Auto), "Auto: RTSS in with RTSS running");
    check(in("VK_LAYER_OBS_HOOK", Mode::Auto), "Auto: OBS in with OBS running");
    check(in("VK_LAYER_CAPFRAMEX_overlay", Mode::Auto), "Auto: CapFrameX in with it running");
    check(!in("VK_LAYER_RTSS", Mode::None), "None: RTSS out even running");
    f.steam = true;
    f.reshade_ini = true;
    check(in("VK_LAYER_VALVE_steam_overlay", Mode::Auto), "Auto: Steam's overlay in when Steam started the game");
    check(in("VK_LAYER_reshade", Mode::Auto), "Auto: ReShade in with a ReShade.ini");

    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
