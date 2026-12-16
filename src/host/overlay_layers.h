// Third-party overlay layers (Kyo, 2026-12-16): the implicit Vulkan layers that
// overlay and capture tools install go into every Vulkan program, running or
// not, and wrap its Vulkan calls. At Central Yharnam at 1080p, full-screen and
// uncapped on a Ryzen AI Max+ 395, the ones on Kyo's PC (ReShade, OBS's hook,
// CapFrameX's overlay, RTSS, Steam's overlay) took the frame from 113 to 98 fps,
// the command processor the limit either way.
//
// Graphics' Overlays setting (host/options.cpp "overlays"), read once before
// the first Vulkan instance (the loader reads its variables then):
//  - Auto (the default): a known overlay's layer is let in only while its tool
//    can use it - RTSS, OBS or CapFrameX running, Steam having started the game,
//    a ReShade.ini beside bbhost.exe; any layer bbhost does not know is left in.
//  - All: every layer in, as before.
//  - None: every layer out but the GPU makers' own (AMD's switchable graphics,
//    NVIDIA's Optimus, Mesa's device select, Intel's), which pick the GPU.
// A player who sets VK_INSTANCE_LAYERS or VK_LOADER_LAYERS_ENABLE themself
// keeps their own say: nothing is changed. A VK_LOADER_LAYERS_DISABLE of their
// own (or fossilize's, gpu.cpp) is kept, the layers left out added to it.
#pragma once

#include <string>
#include <vector>

namespace overlay_layers {

enum class Mode { Auto, All, None };

// What one layer gets under a mode, `running` saying whether a process of that
// name runs (case ignored), `steam` whether Steam started the game, `reshade_ini`
// whether a ReShade.ini sits beside the exe. Pure: tests/overlay_layers_test.cpp.
struct Facts {
    bool (*running)(const char* exe) = nullptr;
    bool steam = false;
    bool reshade_ini = false;
};
// The layer's verdict and, out, why (for the log).
bool keep(const std::string& layer, Mode mode, const Facts& facts, std::string* why);

// Decides for the installed layers and sets the loader's variables; logs the
// verdicts. Call once, before any instance is made.
void apply(const std::vector<std::string>& layers, Mode mode);

}  // namespace overlay_layers
