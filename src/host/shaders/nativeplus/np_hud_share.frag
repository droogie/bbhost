// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+: the HUD's share of each pixel's light (render.cpp, np_share_record_locked), drawn into
// the display buffer's own R8 image beside the game's display copy, so the presenter
// (np_output.frag) reads it with the picture it belongs to. `now` is the target the display copy
// reads - the frame with its HUD - and `before` its copy from just before the frame's first
// Scaleform draw; the two are the same pixels wherever the HUD drew nothing, so no tolerance is
// needed. Both hold the chain's values: the game's signal (gamma 2.2), above 1 for the HDR part,
// or linear values when the game's target is an sRGB one (FLAG_LINEAR).
//
// What the HUD did to a pixel is told from how it changed (BBsuite's compare, for a chain that
// goes above white): it got darker - a see-through panel took that part of the scene's light
// away - or brighter - the HUD's own light covered that part of what was left up to white. The
// larger of the two is how much of the pixel the HUD covers; the scene's light that still shows
// through is the rest of `before`, and the HUD's share is what the pixel holds beyond it. Exact
// for black see-through panels (share 0: the scene behind them keeps its light, highlights
// included) and for white text (the text's coverage); a soft edge gets the share of its coverage,
// so nothing is darkened around it.

#version 450
#extension GL_EXT_samplerless_texture_functions : require

layout(location = 0) out float share;

layout(set = 0, binding = 0) uniform texture2D now;
layout(set = 0, binding = 1) uniform texture2D before;

layout(push_constant) uniform NpHudShare {
    uint flags;
} hud;

const uint FLAG_LINEAR = 1u;  // the values are linear light (the game's target is sRGB)

float max3(vec3 v) {
    return max(max(v.x, v.y), v.z);
}

vec3 light(vec3 v) {
    return (hud.flags & FLAG_LINEAR) != 0u ? v : pow(v, vec3(2.2));
}

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    // Channels below 0 (a BT.2020 target's colors outside BT.709) hold no light to share.
    vec3 a = max(texelFetch(now, at, 0).rgb, 0.0);
    vec3 b = max(texelFetch(before, at, 0).rgb, 0.0);
    vec3 darker = max(b - a, 0.0) / max(b, vec3(0.1));
    // The HUD's white is the game's: a pixel at or above it already has no room for the HUD to
    // cover, and what is added there is added to the scene (no cover; the share is the added part).
    vec3 room = 1.0 - min(b, 1.0);
    vec3 brighter = max(a - b, 0.0) / max(room, vec3(0.1)) * clamp(room * 10.0, 0.0, 1.0);
    float cover = clamp(max(max3(darker), max3(brighter)), 0.0, 1.0);
    vec3 pixel = light(a);
    vec3 through = light(b * (1.0 - cover));
    float top = max3(pixel);
    share = top > 0.0 ? clamp(max3(max(pixel - through, 0.0)) / top, 0.0, 1.0) : 0.0;
}
