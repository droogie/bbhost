#include "host/overlay_layers.h"

#include "core/config.h"
#include "log.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <tlhelp32.h>
#endif

namespace overlay_layers {
namespace {

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
bool has(const std::string& lowered, const char* part) { return lowered.find(part) != std::string::npos; }

// The GPU makers' own layers: they choose the GPU (a laptop's two), never out.
bool vendor_layer(const std::string& l) {
    return has(l, "amd_switchable") || has(l, "nv_optimus") || has(l, "mesa_device_select") || has(l, "intel");
}

// A known overlay: the part of its layer's name, the processes whose running
// lets it in (Auto), and the manifest's own switch, set beside the loader's.
struct Known {
    const char* part;
    const char* exes[3];
    const char* disable_env;
};
constexpr Known kKnown[] = {
    {"rtss", {"rtss.exe", nullptr, nullptr}, nullptr},
    {"capframex", {"capframex.exe", nullptr, nullptr}, nullptr},
    {"obs", {"obs64.exe", "obs32.exe", "obs.exe"}, "DISABLE_VULKAN_OBS_CAPTURE"},
    {"bandicam", {"bdcam.exe", nullptr, nullptr}, nullptr},
    {"fraps", {"fraps.exe", nullptr, nullptr}, nullptr},
};

#if defined(_WIN32)
bool process_running(const char* exe) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return true;  // cannot tell: the layer stays in
    PROCESSENTRY32W e{};
    e.dwSize = sizeof(e);
    bool found = false;
    wchar_t want[64] = {};
    for (int i = 0; exe[i] && i < 63; ++i) want[i] = static_cast<wchar_t>(exe[i]);
    for (BOOL ok = Process32FirstW(snap, &e); ok && !found; ok = Process32NextW(snap, &e))
        found = _wcsicmp(e.szExeFile, want) == 0;
    CloseHandle(snap);
    return found;
}
void set_env(const char* name, const char* value) { _putenv_s(name, value); }
#else
bool process_running(const char*) { return true; }
void set_env(const char* name, const char* value) { setenv(name, value, 1); }
#endif

}  // namespace

bool keep(const std::string& layer, Mode mode, const Facts& facts, std::string* why) {
    const std::string l = lower(layer);
    const auto say = [&](const char* w) { if (why) *why = w; };
    if (mode == Mode::All) return say("Overlays: All"), true;
    if (vendor_layer(l)) return say("the GPU maker's"), true;
    // Steam's fossilize layer has its own rule (gpu.cpp, video.steam_fossilize).
    if (has(l, "steam_fossilize")) return say("its own rule"), true;
    if (mode == Mode::None) return say("Overlays: None"), false;
    if (has(l, "steam_overlay")) return facts.steam ? (say("Steam started the game"), true) : (say("not started from Steam"), false);
    if (has(l, "reshade")) return facts.reshade_ini ? (say("ReShade.ini beside bbhost.exe"), true) : (say("no ReShade.ini beside bbhost.exe"), false);
    for (const Known& k : kKnown) {
        if (!has(l, k.part)) continue;
        for (const char* exe : k.exes) {
            if (exe && facts.running && facts.running(exe)) {
                if (why) *why = std::string(exe) + " running";
                return true;
            }
        }
        if (why) *why = std::string(k.exes[0]) + " not running";
        return false;
    }
    return say("not a known overlay"), true;
}

void apply(const std::vector<std::string>& layers, Mode mode) {
    for (const char* own : {"VK_INSTANCE_LAYERS", "VK_LOADER_LAYERS_ENABLE", "VK_LOADER_LAYERS_DISABLE"}) {
        const char* e = std::getenv(own);
        if (e && *e && std::strcmp(own, "VK_LOADER_LAYERS_DISABLE") != 0) {
            host_log("gpu: overlay layers left as they are (%s is set)", own);
            return;
        }
    }
    Facts facts;
    facts.running = process_running;
    facts.steam = std::getenv("SteamGameId") || std::getenv("SteamAppId");
    std::error_code ec;
    facts.reshade_ini = std::filesystem::exists(std::filesystem::path(config_exe_dir()) / "ReShade.ini", ec);
    std::string off, in_list, out_list;
    for (const std::string& layer : layers) {
        std::string why;
        const bool in = keep(layer, mode, facts, &why);
        std::string& list = in ? in_list : out_list;
        // Explicit layers (the SDK's) load only when asked for: not worth a line.
        if (lower(layer).find("lunarg") != std::string::npos || lower(layer).find("khronos") != std::string::npos) continue;
        if (!list.empty()) list += ", ";
        list += layer + " (" + why + ")";
        if (in) continue;
        if (!off.empty()) off += ",";
        off += layer;
        const std::string l = lower(layer);
        if (has(l, "reshade")) set_env("DISABLE_VK_LAYER_reshade_1", "1");
        if (has(l, "steam_overlay")) set_env("DISABLE_VK_LAYER_VALVE_steam_overlay_1", "1");
        for (const Known& k : kKnown)
            if (k.disable_env && has(l, k.part)) set_env(k.disable_env, "1");
    }
    host_log("gpu: overlay layers (Overlays: %s): in %s; out %s", mode == Mode::Auto ? "Auto" : mode == Mode::All ? "All" : "None",
             in_list.empty() ? "none" : in_list.c_str(), out_list.empty() ? "none" : out_list.c_str());
    if (off.empty()) return;
    if (const char* e = std::getenv("VK_LOADER_LAYERS_DISABLE"); e && *e) off = std::string(e) + "," + off;
    set_env("VK_LOADER_LAYERS_DISABLE", off.c_str());
}

}  // namespace overlay_layers
