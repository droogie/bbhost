#pragma once

// The sun's far shadow cascades redrawn at a set rate above it, not every frame.
//
// sub_269cb70 draws the directional light's four cascades into one atlas a
// view, a pass a cascade (its loop 0x269cfc0..0x269d267: sub_12ac540 fits the
// cascade's camera, sub_26d4fd0 begins its pass, sub_12ac680 queues its
// projector's set-up - the matrices the lighting reads - and the view's draw
// callback draws the casters). Its 2x2 atlas: cascade c at quadrant
// ((c & 1) * W/2, (c >> 1) * H/2). Cascades 2 and 3 cover the far shadows,
// some 8 m to 30 m away; their casters are a fifth of the frame's draws in
// Central Yharnam, and where the CPU limits (640x360 there, the command
// processor 99% busy) leaving them out entirely gave +7% frames (119-122 ->
// 125-130 fps, alternating runs, 2026-12-19).
//
// Here the main view's cascades 2 and 3 are drawn when their image would
// otherwise be older than 1/rate s at the next frame, at most one of them a
// frame (the other a frame later, unless that makes it 1.5/rate s old), and
// always when the camera has turned more than ~2 degrees or moved more than
// half a metre since that cascade was drawn, when the light, the splits or the
// atlas changed, or after a gap of more than 0.1 s. A cascade left out keeps
// its quadrant and its matrices (the projector's, which the lighting reads,
// are only written by its own set-up), so its shadows are last time's, drawn
// and read consistently. At 60 the default rate draws them every frame, as
// the game does; at 120 every other frame (60 a second), at 240 every fourth.
// Cascades 0 and 1 (the hunter, enemies near) are drawn every frame.
//
// The atlas was cleared whole at cascade 0 (sub_12acb30 op 0's `sete` into
// the projector's +0x118, which sub_12b0d90 reads); with this on each drawn
// cascade's set-up clears its own quadrant instead (a rectangle clear token,
// hle_gx_depth_clear_rect_next), so a quadrant left out is not emptied. The
// four of a frame that draws every cascade become one clear of the atlas again
// in the renderer (host/clear_parts.h): four of a quadrant took 0.48 ms of a
// Steam Deck's frame, one of all of it 0.01.
// Where that cannot be done - depth clears that are not clear tokens, a
// quadrant's clear that reached the renderer as a whole clear, another view
// drawing into the main view's atlas - every cascade is drawn every frame
// for the rest of the run, and the log says why.
//
// BBHOST_CSM_RATE=<Hz>: the far cascades' rate (60; 30 with Performance mode;
// 0 every frame, as the game). BBHOST_CSM_TRACE=1: a line every 600 frames
// with what was drawn, left out and why. BBHOST_CSM_SKIP=<mask> (a
// measurement): the main view's cascades in the mask are never drawn - their
// shadows go - for what drawing them costs.

#include <cmath>
#include <cstdint>

#ifdef SHADOW_CADENCE_MUTANTS
extern int g_shadow_cadence_mutant;
#define SHADOW_CADENCE_MUTANT(n) (g_shadow_cadence_mutant == (n))
#else
#define SHADOW_CADENCE_MUTANT(n) false
#endif

namespace shadow_cadence {

// One far cascade's state for the rule (pure; tests/shadow_cadence_test.cpp).
struct Far {
    double drawn_s = -1.0;                          // when it was last drawn (seconds), < 0 never
    float row0[3] = {}, row2[3] = {}, pos[3] = {};  // the camera then
};

// Why a cascade is drawn this frame.
enum Why : int { kNotDrawn = 0, kDue, kForced, kMoved, kOverdue };

inline float cos3(const float a[3], const float b[3]) {
    const float d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const float l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) * (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
    return l > 1e-12f ? d / std::sqrt(l) : -1.0f;
}

// Whether the camera now (`row0`, `row2` its right and forward axes, `pos`)
// is far enough from where it was when `f` was drawn that its fit may no
// longer cover the view: turned ~2 degrees (either axis' cosine below
// 0.9994) or moved half a metre.
inline bool moved(const Far& f, const float row0[3], const float row2[3], const float pos[3]) {
    if (SHADOW_CADENCE_MUTANT(1)) return false;  // mutant 1: the camera's turns never redraw
    const float dx = pos[0] - f.pos[0], dy = pos[1] - f.pos[1], dz = pos[2] - f.pos[2];
    return cos3(row0, f.row0) < 0.9994f || cos3(row2, f.row2) < 0.9994f || !(dx * dx + dy * dy + dz * dz <= 0.25f);
}

// The far cascades' draws this frame at `now_s`, the frame before `dt_s`
// long, `period_s` = 1/rate. `force`: both drawn (a change, a gap, the first
// frame). A cascade is due when it would be more than a period old at the
// next frame; of two due, the older is drawn and the other waits a frame
// unless it would then be 1.5 periods old. A cascade the camera has moved
// away from (moved) is drawn whatever its age. Each one's Why in `why`.
inline void decide(Far far[2], double now_s, double dt_s, double period_s, bool force, const float row0[3], const float row2[3],
                   const float pos[3], int why[2]) {
    bool due[2], over[2];
    for (int i = 0; i < 2; ++i) {
        why[i] = kNotDrawn;
        const double next_age = now_s - far[i].drawn_s + dt_s;
        due[i] = far[i].drawn_s < 0.0 || next_age > period_s * (SHADOW_CADENCE_MUTANT(2) ? 3.0 : 1.02);  // mutant 2: a third the rate
        over[i] = far[i].drawn_s < 0.0 || next_age > period_s * 1.5;
        if (force || SHADOW_CADENCE_MUTANT(3)) why[i] = kForced;  // mutant 3: every frame, as the game
        else if (moved(far[i], row0, row2, pos)) why[i] = kMoved;
    }
    const bool any_drawn = why[0] || why[1];
    if (!why[0] && !why[1] && due[0] && due[1] && !SHADOW_CADENCE_MUTANT(4)) {  // mutant 4: both at once
        const int older = far[1].drawn_s < far[0].drawn_s ? 1 : 0;
        why[older] = kDue;
        if (over[1 - older]) why[1 - older] = kOverdue;
    } else {
        for (int i = 0; i < 2; ++i) {
            if (why[i] || !due[i]) continue;
            why[i] = any_drawn && !over[i] ? kNotDrawn : (any_drawn ? kOverdue : kDue);
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (!why[i]) continue;
        far[i].drawn_s = now_s;
        for (int k = 0; k < 3; ++k) {
            far[i].row0[k] = row0[k];
            far[i].row2[k] = row2[k];
            far[i].pos[k] = pos[k];
        }
    }
}

}  // namespace shadow_cadence

struct ElfImage;

bool shadow_cadence_install(ElfImage* image);
