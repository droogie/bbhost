#pragma once

#include <string>

// Other programs' code loaded into bbhost: the overlays and capture tools that
// hook a game's graphics (OBS game capture, RivaTuner, the Steam and Discord
// overlays...), most of them through an implicit Vulkan layer that loads into
// every Vulkan program. Their names, "OBS game capture (graphics-hook64.dll)",
// comma-separated; "" when there are none. Said at the start and when the GPU
// is lost, which such a hook can cause.
std::string host_foreign_hooks();

// Overlays: None (host/overlay_layers.h) also keeps the hooks that come in by
// injection rather than as a layer (Kyo, 2026-12-18: OBS's graphics-hook64.dll,
// RivaTuner's and the rest crashed players' games): Windows' extension points -
// global window hooks, AppInit DLLs - are turned off for the process, and a known
// hook DLL loaded anyway (another program's CreateRemoteThread) has its entry
// point answered before it runs, so it starts no thread and patches nothing.
// Steam's overlay is left be (its DLL carries Steam Input) and ReShade (put in by
// the player on purpose). Call once the Overlays setting is read, as early as can
// be; a second call does nothing. Windows only.
void host_foreign_hooks_guard(bool on);

// True when OBS's game capture is among them: the device-loss message names
// its own switch (DISABLE_VULKAN_OBS_CAPTURE=1).
bool host_foreign_hooks_obs();

// The overlays among them that draw inside vkQueuePresentKHR on the present's
// queue (RivaTuner's OSD, the Steam, Discord and Epic overlays, ReShade):
// their names as host_foreign_hooks says them, "" when none. Cheap enough to
// ask every few seconds (a module lookup each).
std::string host_foreign_hooks_present_overlay();

// Windows' graphics modules in this process ("dxgi.dll d3d12.dll ...", ""
// when none or not Windows). Said before and after the swapchain is made: a
// Vulkan driver that presents through DXGI loads them inside
// vkCreateSwapchainKHR, and that path decides what Windows' per-process GPU
// counters see of the presents (host/gpu_busy.cpp).
std::string host_graphics_modules();
