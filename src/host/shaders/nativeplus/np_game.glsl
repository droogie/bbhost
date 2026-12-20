// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+ (docs/nativeplus.md): what a replacement of a game pass reads besides the game's own
// resources. Each replacement takes the game shader's own interface - its descriptor bindings and
// stage locations are copied onto the decorations named np_* here (host/nativeplus.cpp) - so it
// draws with the game's pipeline layout and the descriptors the game's draw bound. Two things the
// game's draw has no room for come another way:
//   - the menu's settings, from a buffer of the host's read through its device address, which is
//     patched into the module as two specialization constants (NpGpuSettings, nativeplus.cpp): one
//     address for the run, so a pipeline is never rebuilt when a slider moves;
//   - the game's constant-buffer bias (the V#'s base inside its bound range), from the stage's
//     params block (gcn::StageParams::cb_bias_dw), as the lifted shader reads it.

#ifndef NP_GAME_GLSL
#define NP_GAME_GLSL

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer NpSettingsRef {
    uint w[];
};
// The settings buffer's device address (nativeplus.cpp patches both words).
layout(constant_id = 200) const uint NP_SETTINGS_LO = 0u;
layout(constant_id = 201) const uint NP_SETTINGS_HI = 0u;

// The words of the settings buffer (NpGpuSettings::Word in nativeplus.cpp): each a float's bits
// plus one where it says so (0: not set, the shader's default).
const uint NP_W_BLOOM = 0u;        // the menu's Bloom over 50 (1: the game's), bits + 1
const uint NP_W_PEAK = 1u;         // the display's peak in units of Game Brightness, bits + 1
const uint NP_W_EXPOSURE = 2u;     // bits + 1
const uint NP_W_HIGHLIGHTS = 3u;   // the slider over 50, bits + 1
const uint NP_W_SHADOWS = 4u;      // the slider over 50, bits + 1
const uint NP_W_CONTRAST = 5u;     // the slider over 50, bits + 1
const uint NP_W_SATURATION = 6u;   // the slider over 50, bits + 1
const uint NP_W_TONEMAPPER = 7u;   // gamut + 4 Vanilla+ or 16 PsychoV (+ blend percents), + 1
const uint NP_W_HUE = 8u;          // PsychoV's Hue Correction 0..1, bits + 1
const uint NP_W_GRADE = 9u;        // Color Grade Strength 0..1, bits + 1 (0: the game's)
const uint NP_W_GAME_LOOK = 10u;   // 1: the game's own SDR look (preset Off, Compare SDR)
const uint NP_W_BOOST = 11u;       // Vanilla+'s Highlight Boost 1..3, bits + 1

uint np_setting(uint word) {
    NpSettingsRef s = NpSettingsRef(uvec2(NP_SETTINGS_LO, NP_SETTINGS_HI));
    return (NP_SETTINGS_LO | NP_SETTINGS_HI) == 0u ? 0u : s.w[word];
}

// The game stage's params block (gcn::StageParams, std140): only what is read here.
layout(set = 1, binding = 0, std140) uniform NpParams {
    layout(offset = 80) uint cb_valid;
    layout(offset = 96) uvec4 cb_bias_dw[4];
} np_params;

uint np_cb_bias(uint index) {
    return np_params.cb_bias_dw[index >> 2u][index & 3u];
}

bool np_cb_bound(uint index) {
    return ((np_params.cb_valid >> index) & 1u) != 0u;
}

#endif
