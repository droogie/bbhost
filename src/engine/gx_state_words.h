// GX's state descriptions (engine/gx_state.h) from Gnm register words: the
// state of a draw GX did not build - YEBIS's, Scaleform's, the wrapper's own -
// which its builder or the wrapper's setters wrote as registers.
//
// The reading is the register path's (render.cpp fixed_state and
// fixed_raster_depth): a description made here gives, through the
// description path, the Vulkan state the words gave through the register
// path, field for field (tests/gx_state_words_test.cpp checks every value of
// every field; BBHOST_GX_STATE=2 checks the game's draws). So:
//   CB_BLENDn_CONTROL: ENABLE (30) and, unless CB_COLORn_INFO's BLEND_BYPASS
//     (16) is set, the target blends; the colour factors and function, and
//     the alpha ones with SEPARATE_ALPHA_BLEND (29), else the colour's. GCN's
//     factors 11, 12 and 21-31 read as ONE; 19 and 20 (CONSTANT_ALPHA,
//     ONE_MINUS_CONSTANT_ALPHA) are the host's GX values 17 and 18, which
//     D3D11 has not got. CB_TARGET_MASK gives each target's write mask.
//   DB_DEPTH_CONTROL: stencil (0), depth test (1) and write (2), bounds (3),
//     ZFUNC (4-6), the stencil functions (8-10, back 20-22 with
//     BACKFACE_ENABLE, 7, else the front's); DB_STENCIL_CONTROL's operations
//     as Vulkan's (ONES reads as KEEP, both REPLACEs as REPLACE, 10-15 as
//     KEEP); DB_STENCILREFMASK's test and write masks.
//   PA_SU_SC_MODE_CNTL: CULL_FRONT and CULL_BACK (both: the host's cull 3),
//     FACE (1: clockwise front), lines where POLY_MODE's bit 4 is set and the
//     front type is lines (1); PA_CL_CLIP_CNTL: depth clip off where z is not
//     clipped (host/clip_control.h, BBHOST_CLIP_CONTROL), GL's clip space where
//     DX_CLIP_SPACE_DEF is clear. No depth bias: the register path never reads
//     PA_SU_POLY_OFFSET_*. Fields no pipeline reads (scissor, multisample,
//     alpha to coverage) are 0.
// Total: every word makes a description.
#pragma once

#include "engine/gx_state.h"
#include "host/clip_control.h"

#include <cstdint>

namespace gx_words {

// GCN's BLEND_* factor as GX's (D3D11's 0-based, 17 and 18 the host's).
inline std::uint8_t blend_factor(std::uint32_t gcn) {
    static constexpr std::uint8_t k[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 1, 11, 12, 13,
                                           14, 15, 16, 17, 18, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    return k[gcn & 0x1f];
}
// GCN's COMB_* function as GX's (Vulkan's order: ADD SUBTRACT REV_SUBTRACT MIN MAX).
inline std::uint8_t blend_op(std::uint32_t gcn) {
    static constexpr std::uint8_t k[8] = {0, 1, 3, 4, 2, 0, 0, 0};
    return k[gcn & 7];
}
// GCN's STENCIL_* operation as GX's (Vulkan's order: KEEP ZERO REPLACE
// INCR_SAT DECR_SAT INVERT INCR DECR).
inline std::uint8_t stencil_op(std::uint32_t gcn) {
    static constexpr std::uint8_t k[16] = {0, 1, 0, 2, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0};
    return k[gcn & 0xf];
}

inline void blend(const GxStateWords& w, GxBlendDesc& d) {
    d = GxBlendDesc{};
    d.independent = 1;
    for (int t = 0; t < 8; ++t) {
        const std::uint32_t bc = w.blend[t];
        GxBlendTarget& rt = d.rt[t];
        rt.enable = ((bc >> 30) & 1) && !((w.color_info[t] >> 16) & 1) ? 1 : 0;
        rt.mask = static_cast<std::uint8_t>((w.target_mask >> (4 * t)) & 0xf);
        rt.src = blend_factor(bc);
        rt.op = blend_op(bc >> 5);
        rt.dst = blend_factor(bc >> 8);
        const std::uint32_t a = (bc >> 29) & 1 ? bc >> 16 : bc;  // SEPARATE_ALPHA_BLEND, else the colour's
        rt.src_alpha = blend_factor(a);
        rt.op_alpha = blend_op(a >> 5);
        rt.dst_alpha = blend_factor(a >> 8);
    }
}

inline void depth_stencil(const GxStateWords& w, GxDepthStencilDesc& d) {
    d = GxDepthStencilDesc{};
    const std::uint32_t dc = w.depth_control, sc = w.stencil_control;
    d.stencil_enable = static_cast<std::uint8_t>(dc & 1);
    d.depth_enable = static_cast<std::uint8_t>((dc >> 1) & 1);
    d.depth_write = static_cast<std::uint8_t>((dc >> 2) & 1);
    d.bounds = static_cast<std::uint8_t>((dc >> 3) & 1);
    d.depth_func = static_cast<std::uint8_t>((dc >> 4) & 7);
    d.read_mask = static_cast<std::uint8_t>(w.stencil_ref >> 8);
    d.write_mask = static_cast<std::uint8_t>(w.stencil_ref >> 16);
    d.front.fail = stencil_op(sc);
    d.front.pass = stencil_op(sc >> 4);
    d.front.depth_fail = stencil_op(sc >> 8);
    d.front.func = static_cast<std::uint8_t>((dc >> 8) & 7);
    d.back = d.front;
    if ((dc >> 7) & 1) {  // BACKFACE_ENABLE
        d.back.fail = stencil_op(sc >> 12);
        d.back.pass = stencil_op(sc >> 16);
        d.back.depth_fail = stencil_op(sc >> 20);
        d.back.func = static_cast<std::uint8_t>((dc >> 20) & 7);
    }
}

// `clip_control`: host/clip_control.h's decode (clip_control_on()).
inline void raster(const GxStateWords& w, bool clip_control, GxRasterDesc& d) {
    d = GxRasterDesc{};
    const std::uint32_t m = w.su_sc_mode;
    d.cull = static_cast<std::uint8_t>(m & 3);  // 1 front, 2 back, 3 both
    d.front_ccw = (m >> 2) & 1 ? 0 : 1;
    d.fill = (m & 0x10) && ((m >> 5) & 7) == 1 ? 1 : 0;
    d.depth_clip = gpu::clip_control_state(w.clip_cntl, clip_control).depth_clamp ? 0 : 1;
    d.gl_clip_space = w.clip_cntl & gpu::kDxClipSpaceDef ? 0 : 1;
}

}  // namespace gx_words
