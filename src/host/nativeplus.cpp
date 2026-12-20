// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+ HDR (host/nativeplus.h, docs/nativeplus.md): the settings, the game shaders it acts on,
// their replacements built on the lifted game shaders' interface, the 16-bit chain's targets and
// the settings buffer the replacements read.

#include "host/nativeplus.h"

#include "core/config.h"
#include "host/gpu_internal.h"
#include "host/nativeplus_variants.h"
#include "host/options.h"
#include "host/shaders/nativeplus/nativeplus_spv.h"
#include "host/translation_cache.h"
#include "log.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace nativeplus {

// ---------------------------------------------------------------- settings

namespace {

Values g_values;

// The presets' settings (hdr_preset1..3: "key=value;key=value..."), and whether the file had a
// preset choice (a file from before the presets: its settings become Preset #1).
std::mutex g_slot_mu;
std::array<std::string, kPresetCount - 1> g_slots;
bool g_loaded_preset = false;
std::string g_path;

float clampf(float v, float lo, float hi, float fallback) {
    if (!std::isfinite(v)) v = fallback;
    return std::clamp(v, lo, hi);
}

void set_key(Values& v, const std::string& key, const std::string& value) {
    const int i = std::atoi(value.c_str());
    const float f = static_cast<float>(std::atof(value.c_str()));
    if (key == "hdr") {
        v.hdr = i != 0;
    } else if (key == "hdr_output") {
        v.hdr_output = i == OutputScRgb ? OutputScRgb : OutputHdr10;
    } else if (key == "hdr_paper_white") {
        v.hdr_paper_white = clampf(f, kPaperWhiteMin, kPaperWhiteMax, kPaperWhiteDefault);
    } else if (key == "hdr_peak") {
        v.hdr_peak = clampf(f, kPeakMin, kPeakMax, kPeakDefault);
    } else if (key == "hdr_peak_auto") {
        v.hdr_peak_auto = i != 0;
    } else if (key == "hdr_preset") {
        if (!value.empty()) v.hdr_preset = std::clamp(i, 0, kPresetCount - 1);
        g_loaded_preset = true;
    } else if (key == "hdr_settings_mode") {
        if (!value.empty()) v.hdr_settings_mode = std::clamp(i, 0, 2);
    } else if (key.size() == 11 && key.compare(0, 10, "hdr_preset") == 0 && key[10] >= '1' && key[10] <= '0' + kPresetCount - 1) {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        g_slots[static_cast<std::size_t>(key[10] - '1')] = value;
    } else if (key == "hdr_ui_nits") {
        v.hdr_ui_nits = clampf(f, kUiNitsMin, kUiNitsMax, kUiNitsDefault);
    } else if (key == "hdr_ui_brightness") {
        // Lantern's earlier setting, times paper white (written after it): in nits. hdr_ui_nits,
        // when the same text has it, comes later and wins.
        const float ratio = clampf(f, 0.5f, 2.0f, 1.0f);
        v.hdr_ui_nits = std::clamp(std::round(ratio * v.hdr_paper_white.load()), kUiNitsMin, kUiNitsMax);
    } else if (key == "hdr_highlight_boost") {
        v.hdr_highlight_boost = clampf(f, kHighlightBoostMin, kHighlightBoostMax, kHighlightBoostMin);
    } else if (key == "hdr_exposure") {
        v.hdr_exposure = clampf(f, 0.0f, 2.0f, 1.0f);
    } else if (key == "hdr_contrast") {
        v.hdr_contrast = clampf(f, 0.0f, 100.0f, 50.0f);
    } else if (key == "hdr_grade_highlights") {
        v.hdr_grade_highlights = clampf(f, 0.0f, 100.0f, 50.0f);
    } else if (key == "hdr_shadows") {
        v.hdr_shadows = clampf(f, 0.0f, 100.0f, 50.0f);
    } else if (key == "hdr_saturation") {
        v.hdr_saturation = clampf(f, 0.0f, 100.0f, 50.0f);
    } else if (key == "hdr_bloom") {
        v.hdr_bloom = clampf(f, 0.0f, 100.0f, 50.0f);
    } else if (key == "hdr_scene_grading") {
        v.hdr_scene_grading = clampf(f, 0.0f, 100.0f, 100.0f);
    } else if (key == "hdr_black_floor") {
        v.hdr_black_floor = clampf(f, 0.0f, 2.0f, 0.0f);
    } else if (key == "hdr_hue_correction") {
        // Below 0 (a test build's "not set") or not a number: left as it is (the default, or
        // 100 % from hdr_tonemapper=7 read before it).
        if (std::isfinite(f) && f >= 0.0f) v.hdr_hue_correction = std::clamp(f, 0.0f, 100.0f);
    } else if (key == "hdr_vplus_highlights") {
        v.hdr_vplus_highlights = clampf(f, 0.0f, 100.0f, 0.0f);
    } else if (key == "hdr_vplus_shadows") {
        v.hdr_vplus_shadows = clampf(f, 0.0f, 100.0f, 0.0f);
    } else if (key == "hdr_vplus_shadows_deeper") {
        v.hdr_vplus_shadows_deeper = i != 0;
    } else if (key == "hdr_tonemapper") {
        // PsychoV or Vanilla+. 7, Lantern 0.9.38.2's PsychoV (Vanilla+'s curve above mid grey and
        // its hues), is PsychoV with both sliders at 100 %; the earlier Vanilla, Hybrid, Neutwo
        // and PsychoV-17 read as Vanilla+.
        if (i == kToneMapperPsychoVPlus) {
            v.hdr_vplus_highlights = 100.0f;
            v.hdr_hue_correction = 100.0f;
        }
        v.hdr_tonemapper = i == kToneMapperPsychoV || i == kToneMapperPsychoVPlus ? kToneMapperPsychoV : kToneMapperVanillaPlus;
    }
}

// The Native+ settings a preset holds, as the file writes them, separated by `sep` (Lantern's).
std::string preset_text(const Values& v, char sep) {
    std::string out;
    char item[64];
    const auto add = [&](const char* format, auto... args) {
        std::snprintf(item, sizeof(item), format, args...);
        out += item;
        out += sep;
    };
    add("hdr_paper_white=%.0f", v.hdr_paper_white.load());
    add("hdr_peak=%.0f", v.hdr_peak.load());
    add("hdr_peak_auto=%d", v.hdr_peak_auto.load() ? 1 : 0);
    add("hdr_ui_nits=%.0f", v.hdr_ui_nits.load());
    add("hdr_highlight_boost=%.2f", v.hdr_highlight_boost.load());
    add("hdr_tonemapper=%d", v.hdr_tonemapper.load());
    add("hdr_exposure=%.2f", v.hdr_exposure.load());
    add("hdr_contrast=%.0f", v.hdr_contrast.load());
    add("hdr_grade_highlights=%.0f", v.hdr_grade_highlights.load());
    add("hdr_shadows=%.0f", v.hdr_shadows.load());
    add("hdr_saturation=%.0f", v.hdr_saturation.load());
    add("hdr_bloom=%.0f", v.hdr_bloom.load());
    add("hdr_scene_grading=%.0f", v.hdr_scene_grading.load());
    add("hdr_black_floor=%.2f", v.hdr_black_floor.load());
    add("hdr_hue_correction=%.0f", v.hdr_hue_correction.load());
    add("hdr_vplus_highlights=%.0f", v.hdr_vplus_highlights.load());
    add("hdr_vplus_shadows=%.0f", v.hdr_vplus_shadows.load());
    add("hdr_vplus_shadows_deeper=%d", v.hdr_vplus_shadows_deeper.load() ? 1 : 0);
    return out;
}

void apply_preset_text(Values& v, const std::string& text) {
    std::size_t start = 0;
    while (start < text.size()) {
        std::size_t end = text.find(';', start);
        if (end == std::string::npos) end = text.size();
        const std::string item = text.substr(start, end - start);
        if (const std::size_t eq = item.find('=');
            eq != std::string::npos && item.compare(0, 4, "hdr_") == 0 && item.compare(0, 10, "hdr_preset") != 0) {
            set_key(v, item.substr(0, eq), item.substr(eq + 1));
        }
        start = end + 1;
    }
}

void reset_values(Values& v) {
    v.hdr_paper_white = kPaperWhiteDefault;
    v.hdr_peak = default_peak_nits();
    v.hdr_peak_auto = true;
    v.hdr_ui_nits = kUiNitsDefault;
    v.hdr_highlight_boost = kHighlightBoostMin;
    v.hdr_tonemapper = kToneMapperVanillaPlus;
    v.hdr_exposure = 1.0f;
    v.hdr_contrast = 50.0f;
    v.hdr_grade_highlights = 50.0f;
    v.hdr_shadows = 50.0f;
    v.hdr_saturation = 50.0f;
    v.hdr_bloom = 50.0f;
    v.hdr_scene_grading = 100.0f;
    v.hdr_black_floor = 0.0f;
    v.hdr_hue_correction = 0.0f;
    v.hdr_vplus_highlights = 0.0f;
    v.hdr_vplus_shadows = 0.0f;
    v.hdr_vplus_shadows_deeper = false;
}

std::string ini_path() {
    if (const char* e = std::getenv("BBHOST_NATIVEPLUS_INI"); e && e[0]) return e;
    return host_options_dir() + "/nativeplus.ini";
}

}  // namespace

Values& settings() { return g_values; }

void load() {
    Values& v = g_values;
    g_path = ini_path();
    g_loaded_preset = false;
    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        g_slots = {};
    }
    std::ifstream in(g_path);
    std::string line;
    bool read = false;
    while (in && std::getline(in, line)) {
        read = true;
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) continue;
        std::string key = line.substr(0, eq);
        while (!key.empty() && (key.back() == ' ' || key.back() == '\t')) key.pop_back();
        std::size_t k0 = key.find_first_not_of(" \t");
        key = k0 == std::string::npos ? std::string() : key.substr(k0);
        std::string value = line.substr(eq + 1);
        const std::size_t v0 = value.find_first_not_of(" \t");
        value = v0 == std::string::npos ? std::string() : value.substr(v0);
        set_key(v, key, value);
    }
    // A file from before the presets (Lantern's lantern.ini lines pasted in): its HDR settings
    // become Preset #1.
    if (!g_loaded_preset) {
        v.hdr_preset = 1;
        std::lock_guard<std::mutex> lk(g_slot_mu);
        if (g_slots[0].empty()) g_slots[0] = preset_text(v, ';');
    }
    if (const char* e = std::getenv("BBHOST_HDR"); e && (e[0] == '0' || e[0] == '1')) v.hdr = e[0] == '1';
    v.startup_hdr = v.hdr;
    host_log("Native+: %s (%s%s)", v.startup_hdr ? "HDR output on, Native+ HDR at the swapchain's start" : "HDR output off",
             g_path.c_str(), read ? "" : ", not found: defaults");
}

void setup_saved() {
#if defined(BBHOST_HAVE_SDL3)
    if (menu_take_dirty()) save();  // the menu (nativeplus_menu.cpp) is built with SDL alone
#endif
    Values& v = g_values;
    if (const char* e = std::getenv("BBHOST_HDR"); e && (e[0] == '0' || e[0] == '1')) return;
    if (v.startup_hdr != v.hdr.load()) {
        v.startup_hdr = v.hdr.load();
        host_log("Native+: HDR output %s from the setup window", v.startup_hdr ? "on" : "off");
    }
}

void save() {
    Values& v = g_values;
    if (g_path.empty()) g_path = ini_path();
    std::string out =
        "# Native+ HDR (docs/nativeplus.md). The HDR page (setup window or F9) writes this file; the keys are\n"
        "# Lantern Native+ HDR's (lantern.ini), its HDR lines can be pasted here.\n";
    char line[96];
    const auto put = [&](const char* format, auto... args) {
        std::snprintf(line, sizeof(line), format, args...);
        out += line;
        out += '\n';
    };
    put("hdr=%d", v.hdr.load() ? 1 : 0);
    put("hdr_output=%d", v.hdr_output.load());
    out += preset_text(v, '\n');
    put("hdr_preset=%d", v.hdr_preset.load());
    put("hdr_settings_mode=%d", v.hdr_settings_mode.load());
    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        if (const int preset = v.hdr_preset; preset > 0) g_slots[static_cast<std::size_t>(preset - 1)] = preset_text(v, ';');
        for (std::size_t s = 0; s < g_slots.size(); ++s) {
            if (!g_slots[s].empty()) out += "hdr_preset" + std::to_string(s + 1) + "=" + g_slots[s] + "\n";
        }
    }
    const std::string tmp = g_path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            host_log("Native+: cannot write %s", tmp.c_str());
            return;
        }
        f << out;
    }
    std::remove(g_path.c_str());
    if (std::rename(tmp.c_str(), g_path.c_str()) != 0) host_log("Native+: cannot write %s", g_path.c_str());
}

void select_preset(int preset) {
    Values& v = g_values;
    preset = std::clamp(preset, 0, kPresetCount - 1);
    const int previous = v.hdr_preset;
    if (preset == previous) return;
    std::string text;
    {
        std::lock_guard<std::mutex> lk(g_slot_mu);
        if (previous > 0) g_slots[static_cast<std::size_t>(previous - 1)] = preset_text(v, ';');
        if (preset > 0) text = g_slots[static_cast<std::size_t>(preset - 1)];
    }
    if (preset > 0) {
        reset_values(v);  // a preset never saved starts from the defaults; a saved one sets them all
        apply_preset_text(v, text);
    }
    v.hdr_preset = preset;
}

void reset_preset() { reset_values(g_values); }

float default_peak_nits() {
    const float peak = g_values.hdr_display_peak.load();
    return peak >= kPeakMin ? std::clamp(std::round(peak), 200.0f, kPeakMax) : kPeakDefault;
}

float peak_nits() {
    const Values& v = g_values;
    const float display = v.hdr_display_peak.load(std::memory_order_relaxed);
    const float peak = v.hdr_peak_auto.load(std::memory_order_relaxed) && display >= kPeakMin ? display : v.hdr_peak.load(std::memory_order_relaxed);
    return std::clamp(peak, kPeakMin, kPeakMax);
}

float hue_correction_percent() { return std::clamp(g_values.hdr_hue_correction.load(), 0.0f, 100.0f); }
float vplus_highlights_percent() { return std::clamp(g_values.hdr_vplus_highlights.load(), 0.0f, 100.0f); }
float vplus_shadows_percent() { return std::clamp(g_values.hdr_vplus_shadows.load(), 0.0f, 100.0f); }

bool forced();
namespace {
std::atomic<int> g_output{-1};  // -1 not known yet, 0 SDR swapchain, 1 HDR
}  // namespace

// The game's own look: preset Off, Compare on SDR, or a run that started in HDR whose swapchain
// is SDR now (the window moved to a display without HDR, or Windows HDR was switched off). The
// chain stays 16-bit for the run (on() is fixed), so it then carries the game's SDR picture
// rather than the HDR one clipped at white.
bool game_look() {
    return g_values.hdr_preset.load(std::memory_order_relaxed) == 0 || g_values.hdr16_compare.load(std::memory_order_relaxed) == CompareSdr ||
           (!forced() && g_output.load(std::memory_order_relaxed) == 0);
}

void toggle_compare() {
    const int now = g_values.hdr16_compare.load() == CompareSdr ? CompareHdr : CompareSdr;
    g_values.hdr16_compare.store(now);
    host_log("Native+: Compare %s", now == CompareSdr ? "SDR (the game's own picture)" : "HDR");
}

// ---------------------------------------------------------------- whether it runs

// BBHOST_NATIVEPLUS=1 (checks): the chain and its passes on whatever the swapchain, or without
// one (BBHOST_HEADLESS: F12 captures read its RGBA16F targets); an SDR swapchain then shows the
// chain's frame clipped at white.
bool forced() {
    static const bool f = [] {
        const char* e = std::getenv("BBHOST_NATIVEPLUS");
        const bool on = e && e[0] == '1';
        if (on) host_log("Native+: on whatever the swapchain (BBHOST_NATIVEPLUS=1)");
        return on;
    }();
    return f;
}

bool wanted() { return g_values.startup_hdr || forced(); }

void set_output(bool hdr_swapchain) {
    const int was = g_output.exchange(hdr_swapchain ? 1 : 0);
    if (was != (hdr_swapchain ? 1 : 0)) {
        host_log("Native+: %s", hdr_swapchain ? "on (the swapchain is HDR)" : wanted() ? "off: the display offers no HDR swapchain (Windows HDR off?)" : "off");
    }
}

bool on() {
    // Fixed from the first draw that asks: a chain half made in one mode and half in the other
    // would mix 8-bit and 16-bit targets.
    static std::atomic<int> fixed{-1};
    int f = fixed.load(std::memory_order_relaxed);
    if (f >= 0) return f != 0;
    const int out = forced() ? 1 : g_output.load(std::memory_order_relaxed);
    if (out < 0) return false;  // the swapchain is not made yet: nothing is drawn either
    int expected = -1;
    fixed.compare_exchange_strong(expected, wanted() && out == 1 ? 1 : 0);
    return fixed.load() != 0;
}

// ---------------------------------------------------------------- the game shaders

namespace {
constexpr std::uint32_t kColorGrading = 0xed4c7668, kDisplayCopy = 0x38d65b32, kGlowSource = 0x57f3b8c2, kGlowAdd = 0x8c08444c,
                        kCopy = 0xf7229091, kDlaa = 0xda1faca9;

const TonemapVariant* find_variant(std::uint32_t hash) {
    const auto it = std::lower_bound(kTonemapVariants.begin(), kTonemapVariants.end(), hash,
                                     [](const TonemapVariant& v, std::uint32_t h) { return v.hash < h; });
    return it != kTonemapVariants.end() && it->hash == hash ? &*it : nullptr;
}
}  // namespace

std::uint32_t hash_of_name(const std::string& name) {
    if (name.size() < 8) return 0;
    std::uint32_t h = 0;
    for (std::size_t i = name.size() - 8; i < name.size(); ++i) {
        const char c = name[i];
        const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) return 0;
        h = h << 4 | static_cast<std::uint32_t>(d);
    }
    return h;
}

Pass pass_of(std::uint32_t ps_hash) {
    switch (ps_hash) {
    case kColorGrading: return Pass::ColorGrading;
    case kDisplayCopy: return Pass::DisplayCopy;
    case kGlowSource: return Pass::GlowSource;
    case kGlowAdd: return Pass::GlowAdd;
    case kCopy: return Pass::Copy;
    case kDlaa: return Pass::Dlaa;
    default: break;
    }
    const TonemapVariant* v = find_variant(ps_hash);
    return v && v->standard && !v->additive ? Pass::Composite : Pass::None;
}

// ---------------------------------------------------------------- SPIR-V patching

namespace {
constexpr std::uint32_t kOpName = 5, kOpDecorate = 71, kOpVariable = 59, kOpSpecConstantTrue = 48, kOpSpecConstantFalse = 49,
                        kOpSpecConstant = 50;
constexpr std::uint32_t kDecSpecId = 1, kDecLocation = 30, kDecBinding = 33, kDecSet = 34, kDecBuiltIn = 11;
constexpr std::uint32_t kStorageInput = 1;

// A module's names (OpName) and decorations.
struct Interface {
    std::unordered_map<std::string, std::vector<std::uint32_t>> ids;
    std::unordered_map<std::uint32_t, std::uint32_t> binding, set, location;
    std::unordered_set<std::uint32_t> builtin;
    std::vector<std::uint32_t> inputs;  // Input-storage variables

    std::optional<std::uint32_t> find(const std::string& name, const std::unordered_map<std::uint32_t, std::uint32_t>& d) const {
        const auto it = ids.find(name);
        if (it == ids.end()) return std::nullopt;
        for (const std::uint32_t id : it->second) {
            if (const auto f = d.find(id); f != d.end()) return f->second;
        }
        return std::nullopt;
    }
};

Interface read_interface(std::span<const std::uint32_t> spv) {
    Interface out;
    for (std::size_t i = 5; i < spv.size();) {
        const std::uint32_t count = spv[i] >> 16, op = spv[i] & 0xffff;
        if (count == 0 || i + count > spv.size()) break;
        if (op == kOpName && count >= 3) {
            const char* text = reinterpret_cast<const char*>(&spv[i + 2]);
            out.ids[std::string(text, strnlen(text, (count - 2) * 4))].push_back(spv[i + 1]);
        } else if (op == kOpDecorate && count >= 3) {
            const std::uint32_t id = spv[i + 1], dec = spv[i + 2];
            if (dec == kDecBinding && count >= 4) out.binding[id] = spv[i + 3];
            if (dec == kDecSet && count >= 4) out.set[id] = spv[i + 3];
            if (dec == kDecLocation && count >= 4) out.location[id] = spv[i + 3];
            if (dec == kDecBuiltIn) out.builtin.insert(id);
        } else if (op == kOpVariable && count >= 4 && spv[i + 3] == kStorageInput) {
            out.inputs.push_back(spv[i + 2]);
        }
        i += count;
    }
    return out;
}

// Sets the `decoration` literal of every variable called `name`; false if there is none.
bool set_decoration(std::vector<std::uint32_t>& spv, const Interface& names, const std::string& name, std::uint32_t decoration,
                    std::uint32_t value) {
    const auto it = names.ids.find(name);
    if (it == names.ids.end()) return false;
    bool done = false;
    for (std::size_t i = 5; i < spv.size();) {
        const std::uint32_t count = spv[i] >> 16, op = spv[i] & 0xffff;
        if (count == 0) break;
        if (op == kOpDecorate && count >= 4 && spv[i + 2] == decoration &&
            std::find(it->second.begin(), it->second.end(), spv[i + 1]) != it->second.end()) {
            spv[i + 3] = value;
            done = true;
        }
        i += count;
    }
    return done;
}

// Input variables of the same type given the same Location (two of the composite's images read
// with one of the game's inputs, or no vignette input): one variable each Location, as Vulkan
// asks (VUID-StandaloneSpirv-OpEntryPoint-08721). A later one's loads and access chains read the
// first one, and its OpVariable, names, decorations and interface entry go. `vars`: the
// variables, in order, with the Location each was given.
void merge_shared_inputs(std::vector<std::uint32_t>& spv, const std::vector<std::pair<std::uint32_t, std::uint32_t>>& vars) {
    constexpr std::uint32_t kOpEntryPoint = 15, kOpLoad = 61, kOpAccessChain = 65, kOpInBoundsAccessChain = 66;
    std::unordered_map<std::uint32_t, std::uint32_t> first_at, alias;  // Location -> variable; dropped -> kept
    for (const auto& [id, location] : vars) {
        const auto [it, fresh] = first_at.emplace(location, id);
        if (!fresh && it->second != id) alias[id] = it->second;
    }
    if (alias.empty()) return;
    std::vector<std::uint32_t> out(spv.begin(), spv.begin() + 5);
    out.reserve(spv.size());
    for (std::size_t i = 5; i < spv.size();) {
        const std::uint32_t count = spv[i] >> 16, op = spv[i] & 0xffff;
        if (count == 0 || i + count > spv.size()) {
            out.insert(out.end(), spv.begin() + static_cast<std::ptrdiff_t>(i), spv.end());
            break;
        }
        std::vector<std::uint32_t> ins(spv.begin() + static_cast<std::ptrdiff_t>(i), spv.begin() + static_cast<std::ptrdiff_t>(i + count));
        i += count;
        if ((op == kOpName || op == kOpDecorate) && count >= 2 && alias.count(ins[1])) continue;
        if (op == kOpVariable && count >= 3 && alias.count(ins[2])) continue;
        if (op == kOpEntryPoint && count >= 4) {
            // execution model, entry id, its name (a nul-terminated string), then the interface.
            std::size_t w = 3;
            while (w < ins.size() && (ins[w] >> 24) != 0 && (ins[w] & 0xff) && (ins[w] >> 8 & 0xff) && (ins[w] >> 16 & 0xff)) ++w;
            ++w;  // the word holding the nul
            std::vector<std::uint32_t> kept(ins.begin(), ins.begin() + static_cast<std::ptrdiff_t>(std::min(w, ins.size())));
            for (std::size_t k = w; k < ins.size(); ++k) {
                if (!alias.count(ins[k])) kept.push_back(ins[k]);
            }
            kept[0] = static_cast<std::uint32_t>(kept.size()) << 16 | op;
            ins.swap(kept);
        } else if ((op == kOpLoad || op == kOpAccessChain || op == kOpInBoundsAccessChain) && count >= 4) {
            if (const auto a = alias.find(ins[3]); a != alias.end()) ins[3] = a->second;
        }
        out.insert(out.end(), ins.begin(), ins.end());
    }
    spv.swap(out);
}

// Sets a scalar specialization constant (OpSpecConstant, 32-bit) or a boolean one.
void set_spec(std::vector<std::uint32_t>& spv, std::uint32_t spec_id, std::uint32_t value, bool boolean) {
    std::uint32_t target = 0;
    for (std::size_t i = 5; i < spv.size();) {
        const std::uint32_t count = spv[i] >> 16, op = spv[i] & 0xffff;
        if (count == 0) return;
        if (op == kOpDecorate && count >= 4 && spv[i + 2] == kDecSpecId && spv[i + 3] == spec_id) {
            target = spv[i + 1];
        } else if (target && boolean && (op == kOpSpecConstantTrue || op == kOpSpecConstantFalse) && count == 3 && spv[i + 2] == target) {
            spv[i] = (count << 16) | (value ? kOpSpecConstantTrue : kOpSpecConstantFalse);
            return;
        } else if (target && !boolean && op == kOpSpecConstant && count == 4 && spv[i + 2] == target) {
            spv[i + 3] = value;
            return;
        }
        i += count;
    }
}

void set_settings_address(std::vector<std::uint32_t>& spv) {
    const VkDeviceAddress a = gpu_settings_address();
    set_spec(spv, 200, static_cast<std::uint32_t>(a & 0xffffffffu), false);
    set_spec(spv, 201, static_cast<std::uint32_t>(a >> 32), false);
}

// The game stage's interface as the lift names it: DXC's module (the HLSL path) declares the
// lift's interface, which the lift itself names.
Interface game_interface(const gcn::TranslateResult& game) {
    std::vector<std::uint32_t> lift;
    if (gpu::hlsl_lift_of(game.spirv, lift)) return read_interface(lift);
    return read_interface(game.spirv);
}

// The game stage's input variable called `name` (attrN, In_vScreenPosition...), or its only
// non-builtin input: the Location the lift gave it.
std::optional<std::uint32_t> game_input_location(const Interface& game, const std::string& name) {
    if (const auto l = game.find(name, game.location)) return l;
    std::optional<std::uint32_t> only;
    int n = 0;
    for (const std::uint32_t id : game.inputs) {
        if (game.builtin.count(id)) continue;
        if (const auto l = game.location.find(id); l != game.location.end()) {
            only = l->second;
            ++n;
        }
    }
    return n == 1 ? only : std::nullopt;
}

std::mutex g_stage_mu;
std::unordered_map<std::uint64_t, Stage> g_stages;  // by the game stage's words and the pass
std::set<std::uint32_t> g_refused;                   // logged once each

VkShaderModule make_shader_module(const std::vector<std::uint32_t>& words) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = words.size() * 4;
    ci.pCode = words.data();
    VkShaderModule m = VK_NULL_HANDLE;
    return vkCreateShaderModule(gpu::g.device, &ci, nullptr, &m) == VK_SUCCESS ? m : VK_NULL_HANDLE;
}

std::uint64_t stage_key(const gcn::TranslateResult& game, std::uint32_t salt) {
    std::uint64_t h = 1469598103934665603ull ^ salt;
    for (const std::uint32_t w : game.spirv) h = (h ^ w) * 1099511628211ull;
    return h;
}

Stage finish(std::uint64_t key, const gcn::TranslateResult& game, std::vector<std::uint32_t> words) {
    auto meta = std::make_shared<gcn::TranslateResult>(game);
    meta->spirv = std::move(words);
    Stage st;
    st.module = make_shader_module(meta->spirv);
    if (!st.module) return {};
    st.meta = std::move(meta);
    std::lock_guard<std::mutex> lk(g_stage_mu);
    const auto [it, fresh] = g_stages.emplace(key, st);
    if (!fresh) vkDestroyShaderModule(gpu::g.device, st.module, nullptr);  // another thread made it first
    return it->second;
}

std::optional<Stage> cached(std::uint64_t key) {
    std::lock_guard<std::mutex> lk(g_stage_mu);
    if (const auto it = g_stages.find(key); it != g_stages.end()) return it->second;
    return std::nullopt;
}

void refuse(std::uint32_t ps_hash, const char* what, const std::string& why) {
    std::lock_guard<std::mutex> lk(g_stage_mu);
    if (g_refused.insert(ps_hash).second) host_log("Native+: %s %08x left as the game's: %s", what, ps_hash, why.c_str());
}

// The game image k's or sampler k's binding, checked against the set.
bool image_binding(const gcn::TranslateResult& game, std::size_t k, std::uint32_t& binding) {
    if (game.bindless || k >= game.images.size() || game.images[k].storage) return false;
    binding = game.images[k].binding;
    return true;
}
bool sampler_binding(const gcn::TranslateResult& game, std::size_t k, std::uint32_t& binding) {
    if (game.bindless || k >= game.samplers.size()) return false;
    binding = game.samplers[k].binding;
    return true;
}
}  // namespace

Stage replacement_stage(Pass pass, std::uint32_t ps_hash, const gcn::TranslateResult& game, std::uint32_t cb_set) {
    (void)cb_set;
    if (!on()) return {};
    const std::uint64_t key = stage_key(game, static_cast<std::uint32_t>(pass));
    if (auto hit = cached(key)) return *hit;
    const Interface in = game_interface(game);
    std::vector<std::uint32_t> spv;
    std::vector<std::pair<const char*, std::size_t>> images, samplers;  // our name, the game's index
    bool reads_input = true;
    const char* what = "";
    std::uint32_t binding = 0;
    switch (pass) {
    case Pass::ColorGrading:
        what = "color table";
        if (game.images.size() != 2 || game.samplers.size() != 2) return refuse(ps_hash, what, "another interface"), Stage{};
        if (game.images[1].dim != 2 /* spv::Dim3D */) return refuse(ps_hash, what, "its table is not a 3D image"), Stage{};
        spv.assign(std::begin(nativeplus_spv::k_np_color_grading_frag), std::end(nativeplus_spv::k_np_color_grading_frag));
        images = {{"fs_img0", 0}, {"fs_img1", 1}};
        samplers = {{"fs_samp0", 0}, {"fs_samp1", 1}};
        break;
    case Pass::DisplayCopy: {
        what = "display copy";
        if (game.images.size() != 2 || game.samplers.size() != 1) return refuse(ps_hash, what, "another interface"), Stage{};
        const gcn::ImageBinding& table = game.images[1];
        if (table.dim == 0 /* spv::Dim1D */ && table.arrayed) {
            spv.assign(std::begin(nativeplus_spv::k_np_display_copy_frag), std::end(nativeplus_spv::k_np_display_copy_frag));
        } else if (table.dim == 1 /* spv::Dim2D */ && table.arrayed) {
            spv.assign(std::begin(nativeplus_spv::k_np_display_copy_2d_frag), std::end(nativeplus_spv::k_np_display_copy_2d_frag));
        } else {
            return refuse(ps_hash, what, "its table is neither a 1D nor a 2D array"), Stage{};
        }
        images = {{"fs_img0", 0}, {"fs_img1", 1}};
        samplers = {{"fs_samp0", 0}};
        reads_input = false;
        break;
    }
    case Pass::GlowSource:
        what = "glow source";
        if (game.images.size() != 1 || game.samplers.size() != 1) return refuse(ps_hash, what, "another interface"), Stage{};
        spv.assign(std::begin(nativeplus_spv::k_np_glow_source_frag), std::end(nativeplus_spv::k_np_glow_source_frag));
        images = {{"fs_img0", 0}};
        samplers = {{"fs_samp0", 0}};
        break;
    default:
        return {};
    }
    const Interface ours = read_interface(spv);
    bool ok = true;
    for (const auto& [name, k] : images) ok = ok && image_binding(game, k, binding) && set_decoration(spv, ours, name, kDecBinding, binding);
    for (const auto& [name, k] : samplers) ok = ok && sampler_binding(game, k, binding) && set_decoration(spv, ours, name, kDecBinding, binding);
    if (ok && reads_input) {
        const auto location = game_input_location(in, "In_vScreenPosition");
        ok = location && set_decoration(spv, ours, "fs_in_attr0", kDecLocation, *location);
    }
    if (!ok) return refuse(ps_hash, what, "its bindings or input were not found"), Stage{};
    set_settings_address(spv);
    Stage st = finish(key, game, std::move(spv));
    if (st.module) host_log("Native+: %s %08x replaced (Native+'s, on the lifted shader's interface)", what, ps_hash);
    return st;
}

Stage composite_stage(std::uint32_t ps_hash, const gcn::TranslateResult& game, std::uint32_t cb_set) {
    if (!on()) return {};
    const TonemapVariant* v = find_variant(ps_hash);
    if (!v || !v->standard || v->additive) return {};
    const std::uint64_t key = stage_key(game, 0x7c0000u);
    if (auto hit = cached(key)) return *hit;
    const char* what = "composite";
    if (game.bindless) return refuse(ps_hash, what, "bindless descriptors (BBHOST_BINDLESS)"), Stage{};
    // The constant buffer the words 600 and up are read from: the lift's second (cb1) in every
    // variant (checked against the 1380 lifts, gcn2hlsl).
    constexpr std::size_t kCb = 1;
    if (game.buffers.size() <= kCb) return refuse(ps_hash, what, "no second constant buffer"), Stage{};
    const Interface in = game_interface(game);
    std::vector<std::uint32_t> spv(std::begin(nativeplus_spv::k_np_composite_frag), std::end(nativeplus_spv::k_np_composite_frag));
    const Interface ours = read_interface(spv);
    std::uint32_t b = 0;
    bool ok = set_decoration(spv, ours, "bb_ssbo", kDecBinding, game.buffers[kCb].binding) &&
              set_decoration(spv, ours, "bb_ssbo", kDecSet, cb_set);
    const std::pair<const char*, int> images[] = {{"bb_img_scene", v->img_scene}, {"bb_img_mult", v->img_mult}, {"bb_img_bloom", v->img_bloom}};
    const std::pair<const char*, int> samplers[] = {{"bb_samp_scene", v->img_scene}, {"bb_samp_mult", v->img_mult}, {"bb_samp_bloom", v->img_bloom}};
    for (const auto& [name, k] : images) ok = ok && k >= 0 && image_binding(game, static_cast<std::size_t>(k), b) && set_decoration(spv, ours, name, kDecBinding, b);
    for (const auto& [name, k] : samplers) ok = ok && k >= 0 && sampler_binding(game, static_cast<std::size_t>(k), b) && set_decoration(spv, ours, name, kDecBinding, b);
    if (!ok) return refuse(ps_hash, what, "its bindings were not found"), Stage{};
    // Inputs: the lift's attrN at the location it gave them (546 variants read an input at
    // another location than its number).
    const int vig = v->attr_vig >= 0 ? v->attr_vig : v->attr_scene;
    const std::pair<const char*, int> inputs[] = {{"bb_in_scene", v->attr_scene}, {"bb_in_mult", v->attr_mult}, {"bb_in_bloom", v->attr_bloom}, {"bb_in_vig", vig}};
    std::vector<std::pair<std::uint32_t, std::uint32_t>> input_vars;  // variable, Location
    for (const auto& [name, attr] : inputs) {
        const auto location = attr >= 0 ? in.find("attr" + std::to_string(attr), in.location) : std::nullopt;
        ok = ok && location && set_decoration(spv, ours, name, kDecLocation, *location);
        if (ok) input_vars.emplace_back(ours.ids.at(name).front(), *location);
    }
    if (!ok) return refuse(ps_hash, what, "its inputs were not found"), Stage{};
    merge_shared_inputs(spv, input_vars);
    set_spec(spv, 10, v->curve, false);
    set_spec(spv, 11, v->luminance, true);
    set_spec(spv, 12, v->pre, false);
    set_spec(spv, 13, v->pre_luminance, true);
    set_spec(spv, 14, v->cos4, true);
    set_spec(spv, 15, v->vig888, true);
    set_spec(spv, 16, v->gamma, true);
    set_spec(spv, 17, v->additive, true);
    set_spec(spv, 18, static_cast<std::uint32_t>(kCb), false);
    set_spec(spv, 20, v->gain, true);
    set_spec(spv, 21, v->floor, true);
    set_spec(spv, 22, v->scene_mat, true);
    set_spec(spv, 23, v->glow_mat, true);
    set_spec(spv, 24, v->grade, true);
    set_settings_address(spv);
    Stage st = finish(key, game, std::move(spv));
    static constexpr const char* kCurves[] = {"exp curve", "extended Reinhard", "log curve", "no curve"};
    if (st.module) {
        host_log("Native+: composite variant %08x ready (%s%s)", ps_hash, kCurves[std::min<int>(v->curve, 3)], v->luminance ? " on luminance" : "");
    }
    return st;
}

VkPipelineColorBlendAttachmentState delta_blend() {
    VkPipelineColorBlendAttachmentState b{};
    b.blendEnable = VK_TRUE;
    b.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    b.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    b.colorBlendOp = VK_BLEND_OP_ADD;
    b.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    b.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    b.alphaBlendOp = VK_BLEND_OP_ADD;
    b.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
    return b;
}

bool glow_add_blend(VkPipelineColorBlendAttachmentState& b) {
    if (!on() || !b.blendEnable || b.colorBlendOp != VK_BLEND_OP_ADD || b.dstColorBlendFactor != VK_BLEND_FACTOR_ONE ||
        (b.srcColorBlendFactor != VK_BLEND_FACTOR_SRC_ALPHA && b.srcColorBlendFactor != VK_BLEND_FACTOR_ONE)) {
        return false;
    }
    b.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
    return true;
}

float glow_add_constant() {
    if (game_look()) return 1.0f;
    return std::clamp(g_values.hdr_bloom.load(std::memory_order_relaxed), 0.0f, 100.0f) / 50.0f;
}

bool delta_wanted() { return on() && !game_look(); }

// ---------------------------------------------------------------- the chain

namespace {
std::mutex g_chain_mu;
// The chain's targets by base, with the size each joined at (a target the game makes again at
// that address in another size is not one). The scene's are the composite's size; with live
// resolution changes the output's - the target the scene is copied into for its HUD, the display
// buffers - are the largest display's, the picture in their top left corner.
std::unordered_map<std::uint64_t, std::uint64_t> g_chain;
std::atomic<std::uint32_t> g_chain_count{0};
std::uint32_t g_chain_w = 0, g_chain_h = 0;  // the composite's target's size

std::uint64_t size_key(std::uint32_t w, std::uint32_t h) { return static_cast<std::uint64_t>(w) << 32 | h; }

bool eight_bit(VkFormat f) {
    return f == VK_FORMAT_R8G8B8A8_UNORM || f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_B8G8R8A8_SRGB;
}
}  // namespace

bool note_target(std::uint32_t ps_hash, std::uint64_t base, std::uint32_t width, std::uint32_t height, VkFormat format) {
    if (!on() || !base) return false;
    const Pass pass = pass_of(ps_hash);
    if (pass == Pass::None) return false;
    std::lock_guard<std::mutex> lk(g_chain_mu);
    if (pass == Pass::Composite) {
        if (g_chain_w != width || g_chain_h != height) {
            if (g_chain_w) host_log("Native+: the chain's size is now %ux%u (was %ux%u)", width, height, g_chain_w, g_chain_h);
            g_chain_w = width;
            g_chain_h = height;
        }
    } else if (pass == Pass::DisplayCopy) {
        if (width < g_chain_w || height < g_chain_h) return false;  // the display buffers: the picture or larger
    } else if (width != g_chain_w || height != g_chain_h) {
        return false;  // another size than the composite's: not the chain (the glow's pyramid...)
    }
    if (!eight_bit(format) && format != kChainFormat) return false;
    if (const auto it = g_chain.find(base); it != g_chain.end() && it->second == size_key(width, height)) return false;
    g_chain[base] = size_key(width, height);
    g_chain_count.store(static_cast<std::uint32_t>(g_chain.size()), std::memory_order_release);
    host_log("Native+: target 0x%llx (%ux%u, from ps %08x) is RGBA16F from now on", static_cast<unsigned long long>(base), width, height, ps_hash);
    return true;
}

bool note_copy(std::uint64_t src, std::uint64_t dst, std::uint32_t width, std::uint32_t height, VkFormat dst_format) {
    if (!on() || !in_chain(src) || in_chain(dst) || !eight_bit(dst_format)) return false;
    std::lock_guard<std::mutex> lk(g_chain_mu);
    // The scene's size or larger: the output's target a live resolution copies the picture into.
    if (width < g_chain_w || height < g_chain_h) return false;
    g_chain[dst] = size_key(width, height);
    g_chain_count.store(static_cast<std::uint32_t>(g_chain.size()), std::memory_order_release);
    host_log("Native+: target 0x%llx (a copy of 0x%llx) is RGBA16F from now on", static_cast<unsigned long long>(dst),
             static_cast<unsigned long long>(src));
    return true;
}

bool in_chain(std::uint64_t base) {
    if (g_chain_count.load(std::memory_order_acquire) == 0) return false;
    std::lock_guard<std::mutex> lk(g_chain_mu);
    return g_chain.count(base) != 0;
}

VkFormat chain_format(std::uint64_t base, std::uint32_t width, std::uint32_t height, VkFormat format) {
    if (!eight_bit(format) || g_chain_count.load(std::memory_order_acquire) == 0) return format;
    std::lock_guard<std::mutex> lk(g_chain_mu);
    const auto it = g_chain.find(base);
    return it != g_chain.end() && it->second == size_key(width, height) ? kChainFormat : format;
}

// ---------------------------------------------------------------- the settings buffer

namespace {
std::mutex g_gpu_mu;
gpu::DevBuffer g_settings_buffer;
bool g_settings_tried = false;
}  // namespace

VkDeviceAddress gpu_settings_address() {
    std::lock_guard<std::mutex> lk(g_gpu_mu);
    if (!g_settings_tried && gpu::g.device) {
        g_settings_tried = true;
        if (!gpu::create_dev_buffer(g_settings_buffer, 256, true) || !g_settings_buffer.map) {
            host_log("Native+: no settings buffer: the replacements keep their defaults");
            g_settings_buffer = gpu::DevBuffer{};
        } else {
            std::memset(g_settings_buffer.map, 0, 256);
        }
    }
    return g_settings_buffer.address;
}

void gpu_settings_update() {
    void* map = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_gpu_mu);
        map = g_settings_buffer.map;
    }
    if (!map) return;
    const Values& s = g_values;
    const auto bits = [](float f) { return std::bit_cast<std::uint32_t>(f) + 1u; };
    const auto half = [](float slider) { return std::clamp(slider, 0.0f, 100.0f) / 50.0f; };
    const bool psychov = s.hdr_tonemapper == kToneMapperPsychoV;
    const std::uint32_t highlights = static_cast<std::uint32_t>(std::lround(vplus_highlights_percent())) << 8u;
    const std::uint32_t shadows = (static_cast<std::uint32_t>(std::lround(vplus_shadows_percent())) << 16u) |
                                  (s.hdr_vplus_shadows_deeper.load() ? 1u << 23u : 0u);
    const float paper = std::max(s.hdr_paper_white.load(), 1.0f);
    const bool look = game_look();
    // np_game.glsl's words: the menu's Bloom, then Lantern's bb_hdr2 (the peak in units of Game
    // Brightness, PsychoV-30's or RenoDX's grading over 50, BT.2020 + the tone mapper and
    // PsychoV's Vanilla+ Blend, its Hue Correction), the Color Grade Strength (the game's in its
    // own look), the game's look and Vanilla+'s Highlight Boost.
    const std::uint32_t words[12] = {
        bits(half(s.hdr_bloom)),
        bits(std::clamp(peak_nits(), 200.0f, 10000.0f) / paper),
        bits(std::clamp(s.hdr_exposure.load(), 0.0f, 2.0f)),
        bits(half(s.hdr_grade_highlights)),
        bits(half(s.hdr_shadows)),
        bits(half(s.hdr_contrast)),
        bits(half(s.hdr_saturation)),
        1u /* BT.2020, RenoDX's HDR target */ + (psychov ? 16u + highlights + shadows : 4u) + 1u,
        bits(psychov ? hue_correction_percent() / 100.0f : 0.0f),
        look ? 0u : bits(std::clamp(s.hdr_scene_grading.load(), 0.0f, 100.0f) / 100.0f),
        look ? 1u : 0u,
        bits(std::clamp(s.hdr_highlight_boost.load(), kHighlightBoostMin, kHighlightBoostMax)),
    };
    auto* w = static_cast<volatile std::uint32_t*>(map);
    for (std::size_t i = 0; i < 12; ++i) w[i] = words[i];
}

}  // namespace nativeplus
