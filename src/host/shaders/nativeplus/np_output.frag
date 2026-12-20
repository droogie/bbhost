// SPDX-FileCopyrightText: Copyright 2026 LRF17 (Native+ HDR)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Native+: the presenter's pass in HDR (host/nativeplus_present.cpp), one triangle over the whole
// swapchain image. The game's display image - the 16-bit chain's frame, RGBA16F, the game's white
// at 1 - is shown in its rectangle (black around it), the host's overlay and menus (drawn into a
// layer of their own, premultiplied alpha, sRGB encoded) over everything, and the result encoded
// as HDR10 (BT.2020 primaries, PQ) or scRGB (linear BT.709, 1.0 = 80 nits). This is the Native+
// part of Lantern Native+'s hdr_output.frag: up to the game's white the frame is the game's SDR
// signal, decoded with a 2.2 power (the piecewise sRGB curve lifts Bloodborne's shadows into
// grey); above it, the chain's values (the composite's output, gamma 2.2 encoded), already tone
// mapped to the peak by the composite, are only decoded and encoded here. The HUD's share of each
// pixel's light (np_hud_share.frag, made beside the display copy that drew the picture) is shown
// at HUD Brightness, the rest of the pixel - the scene, and what of it shows through the HUD - as
// it is: with HUD Brightness at Game Brightness the frame is shown exactly as the chain holds it.

#version 450
#extension GL_EXT_samplerless_texture_functions : require

layout(location = 0) out vec4 color;

layout(set = 0, binding = 0) uniform sampler2D game;      // the display image (linear filter)
layout(set = 0, binding = 1) uniform sampler2D hud_share; // the HUD's share of the light, R8 (FLAG_SHARE)
layout(set = 0, binding = 2) uniform texture2D overlay;   // the overlay and menus' layer (FLAG_OVERLAY)

layout(push_constant) uniform NpOutput {
    vec4 rect;         // the picture's rectangle in the swapchain image: x, y, 1 / width, 1 / height
    vec4 uv;           // the display image's region shown: u0, v0, u1, v1
    float paper_white; // nits of the game's white (Game Brightness)
    float peak;        // nits the display reaches
    float ui_white;    // HUD Brightness, times paper white
    float black_floor; // the game's black level taken to 0, in units of paper white
    uint flags;
} hdr;

const uint FLAG_SCRGB = 1u;     // scRGB output, else HDR10
const uint FLAG_OVERLAY = 2u;   // the layer has something drawn
const uint FLAG_DEBUG = 8u;     // BBHOST_HDR_DEBUG: the HUD found shown in red
const uint FLAG_PICTURE = 64u;  // a display image to show (else black, the menus alone)
const uint FLAG_ENCODED = 128u; // the frame's SDR part is the game's signal (else linear)
const uint FLAG_SHARE = 256u;     // the display image's HUD share is bound (`hud_share`)
const uint FLAG_GAME_LOOK = 512u; // shown as the game's SDR (preset Off, Compare SDR)

// BT.709 -> BT.2020 primaries (columns).
const mat3 BT709_TO_BT2020 = mat3(
    0.6274, 0.0691, 0.0164,
    0.3293, 0.9195, 0.0880,
    0.0433, 0.0114, 0.8956);

// The game's picture is made for SDR displays, which show it with a 2.2 power curve.
vec3 SdrToLinear(vec3 c) {
    return pow(max(c, vec3(0.0)), vec3(2.2));
}

// SMPTE ST 2084 inverse EOTF; y: luminance / 10000 nits.
vec3 PqEncode(vec3 y) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    vec3 ym = pow(clamp(y, 0.0, 1.0), vec3(m1));
    return pow((c1 + c2 * ym) / (1.0 + c3 * ym), vec3(m2));
}

// The game's black level (its darkest grey, lifted by its brightness curve) taken down to 0, less
// and less up to white; above white unchanged.
vec3 BlackFloor(vec3 v) {
    float f = clamp(hdr.black_floor, 0.0, 0.5);
    if (f <= 0.0) {
        return v;
    }
    vec3 lowered = max(v - f, 0.0) / (1.0 - f);
    return mix(lowered, v, greaterThan(v, vec3(1.0)));
}

// The sRGB encoding (a linear chain frame's SDR part, as the game encodes its own).
vec3 SrgbEncode(vec3 rgb) {
    return mix(1.055 * pow(rgb, vec3(1.0 / 2.4)) - 0.055, 12.92 * rgb,
               lessThan(rgb, vec3(0.0031308)));
}

// An SDR signal as an SDR display shows it, in BT.2020 nits with its white at `white`.
vec3 SdrNits(vec3 signal, float white) {
    return max(BT709_TO_BT2020 * SdrToLinear(signal), vec3(0.0)) * white;
}

// The 16-bit chain's frame. Channels below 0 (a BT.2020 target: colors outside BT.709) are kept
// apart, decoded with their sign and added back before the BT.2020 conversion, which drops what
// is still negative there.
vec3 NativePlusNits(vec3 v, vec2 uv, out vec3 signal) {
    vec3 below = min(v, 0.0);
    v = max(v, 0.0);
    vec3 sdr = min(v, 1.0);
    bool encoded = (hdr.flags & FLAG_ENCODED) != 0u;
    signal = encoded ? sdr : clamp(SrgbEncode(sdr), 0.0, 1.0);
    if ((hdr.flags & FLAG_GAME_LOOK) != 0u) {
        return SdrNits(signal, hdr.paper_white);
    }
    vec3 light = SdrToLinear(signal) * mix(vec3(1.0), pow(v, vec3(2.2)), greaterThan(v, vec3(1.0)));
    vec3 under = encoded ? -pow(-below, vec3(2.2)) : below;
    // Black Floor lowers the positive part only, and the scene's alone.
    vec3 nits = min(max(BT709_TO_BT2020 * (BlackFloor(light) + under), vec3(0.0)) * hdr.paper_white,
                    vec3(hdr.peak));
    if ((hdr.flags & FLAG_SHARE) != 0u) {
        // The HUD's share of the pixel's light at HUD Brightness - all of it alike, not its
        // bright parts alone - and the rest as the scene: what shows through a see-through panel
        // keeps its highlights, and a soft edge is its share of each, with no dark rim. The share
        // is the picture's own (sampled as the picture is, linearly where it is magnified).
        float share = textureLod(hud_share, uv, 0.0).r;
        vec3 ui = min(max(BT709_TO_BT2020 * (light + under), vec3(0.0)) *
                          (hdr.ui_white * hdr.paper_white),
                      vec3(hdr.peak));
        nits = mix(nits, ui, share);
        if ((hdr.flags & FLAG_DEBUG) != 0u) {
            nits = mix(nits, vec3(hdr.paper_white, 0.0, 0.0), 0.6 * share); // the HUD in red
        }
    }
    return nits;
}

void main() {
    vec2 frag = gl_FragCoord.xy;
    vec2 local = (frag - hdr.rect.xy) * hdr.rect.zw;  // 0..1 inside the picture
    bool inside = (hdr.flags & FLAG_PICTURE) != 0u && all(greaterThanEqual(local, vec2(0.0))) &&
                  all(lessThan(local, vec2(1.0)));
    vec3 nits = vec3(0.0);
    vec3 signal = vec3(0.0);  // the game's SDR signal under the menus
    if (inside) {
        vec2 uv = mix(hdr.uv.xy, hdr.uv.zw, local);
        nits = NativePlusNits(textureLod(game, uv, 0.0).rgb, uv, signal);
    }
    if ((hdr.flags & FLAG_OVERLAY) != 0u) {
        // The menus over the frame as the SDR path draws them (blended in sRGB), at paper white.
        vec4 menu = texelFetch(overlay, ivec2(frag), 0);
        if (menu.a > 0.0) {
            vec3 menu_signal = clamp(menu.rgb + signal * (1.0 - menu.a), 0.0, 1.0);
            nits = mix(nits, SdrNits(menu_signal, hdr.paper_white), clamp(menu.a * 4.0, 0.0, 1.0));
        }
    }
    if ((hdr.flags & FLAG_SCRGB) != 0u) {
        // BT.2020 nits -> linear BT.709 scRGB (one unit = 80 nits).
        const mat3 inv = mat3(1.660491, -0.1245505, -0.0181508,
            -0.587641, 1.1328999, -0.1005789, -0.0728499, -0.0083494, 1.1187297);
        color = vec4(inv * nits / 80.0, 1.0);
    } else {
        color = vec4(PqEncode(nits / 10000.0), 1.0);
    }
}
