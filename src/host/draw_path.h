// Bindless descriptors and Upload heap in place (PC Settings: Off, the
// default, or On; each applied at the next start): each decided once, at its
// first ask, its environment switch over the setting - host/bindless.cpp's
// bindless_wanted, host/gxvk_arena.cpp's arena mode. tests/draw_path_test.cpp
// checks the rule.
//
// Off by default: on a graphics card either one makes the draw pool's commits
// and the run commit refuse every draw (render.cpp list_config_ok_locked,
// run_config_refused), so the recording thread records every draw itself, and
// the heap in place has the GPU read the game's memory over PCIe - with both
// on, v0.2.38 ran 14-44% slower than v0.2.37 at 1080p on an RTX 3070 Ti Laptop
// and an RTX 4070 (2026-12-19). On saves the command processor work on an
// integrated GPU where the CPU is the limit (a Radeon 8060S uncapped).
#pragma once

#include <cstring>

namespace draw_path {

// What decided a switch: its environment variable, or the setting.
enum By : int { kByEnv, kBySetting };
struct Answer {
    int mode = 0;  // 0 off, 1 on; the heap's 2: compare (BBHOST_GXVK_ARENA=compare)
    By by = kBySetting;
};
// `env`, the environment switch's value (null or empty: unset): 1 on, 0 or
// anything else off, and for the heap "compare" (`compare_ok`). Unset, the
// setting's index: 1 On, anything else (0 Off, no file) off.
inline Answer decide(const char* env, int setting, bool compare_ok = false) {
    if (env && *env) {
        if (compare_ok && std::strcmp(env, "compare") == 0) return {2, kByEnv};
        return {env[0] == '1' ? 1 : 0, kByEnv};
    }
    return {setting == 1 ? 1 : 0, kBySetting};
}

}  // namespace draw_path
