// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+ (the 16-bit chain): replaces the game's display copy (38d65b32), which copies its
// finished image into the display buffer through its brightness curve (a 1D table per channel,
// a row each). The table covers 0..1; above the game's white the value goes on as the table's
// value at white times the input (still in the chain's gamma encoding: the final pass decodes
// it, np_output.frag). Below 0 (PsychoV-30 with a BT.2020 target: a channel of a color outside
// BT.709) the curve is continued point-symmetric about its value at 0. The interface is the lifted
// game shader's (img0 read at the pixel, img1 the table, smp0): nativeplus.cpp copies its
// bindings onto these names. The lift binds the table as a 1D array (NP_TABLE_2D: a 2D array of
// height 1, a build of its own). Lantern Native+'s hdr/bb_display_copy.frag, the channels in the
// lift's order (row 0 the first channel).

#version 450
#extension GL_EXT_samplerless_texture_functions : require

layout(set = 1, binding = 16) uniform texture2D fs_img0;
#ifdef NP_TABLE_2D
layout(set = 1, binding = 17) uniform texture2DArray fs_img1;
#else
layout(set = 1, binding = 17) uniform texture1DArray fs_img1;
#endif
layout(set = 1, binding = 48) uniform sampler fs_samp0;

layout(location = 0) out vec4 frag_color0;

float lookup(float v, float row) {
#ifdef NP_TABLE_2D
    return texture(sampler2DArray(fs_img1, fs_samp0), vec3(v, 0.5, row)).x;
#else
    return texture(sampler1DArray(fs_img1, fs_samp0), vec2(v, row)).x;
#endif
}

float table(float v, float row) {
    if (v <= 1.0) {
        return lookup(v, row);
    }
    return lookup(1.0, row) * v;
}

float brightness(float v, float row) {
    return v >= 0.0 ? table(v, row) : 2.0 * table(0.0, row) - table(-v, row);
}

void main() {
    vec4 v = texelFetch(fs_img0, ivec2(floor(gl_FragCoord.xy)), 0);
    frag_color0 = vec4(brightness(v.x, 0.0), brightness(v.y, 1.0), brightness(v.z, 2.0), v.w);
}
