// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+ (the 16-bit chain): replaces the game's EmissiveToGlowPS (57f3b8c2), a copy of the
// finished image into the glow's source. The copy is clamped to the game's white, so the glow
// (added back over the image after the tone mapping) stays as the game draws it while the image
// itself carries HDR light. The interface is the lifted game shader's (g_SourceTex,
// SS_ClampLinear, In_vScreenPosition): nativeplus.cpp copies its bindings and location onto these
// names. Lantern Native+'s hdr/bb_glow_source.frag, the channels in the lift's order.

#version 450

layout(set = 1, binding = 16) uniform texture2D fs_img0;
layout(set = 1, binding = 48) uniform sampler fs_samp0;

layout(location = 0) in vec4 fs_in_attr0;
layout(location = 0) out vec4 frag_color0;

void main() {
    vec4 c = textureLod(sampler2D(fs_img0, fs_samp0), fs_in_attr0.xy, 0.0);
    frag_color0 = vec4(min(c.xyz, vec3(1.0)), c.w);
}
