#pragma once

// Frame timing's Fixed timestep (host/settings.h fixed_timestep) as a pure
// rule, which engine/frame_rate.cpp's each_frame applies every frame and
// tests/frame_timing_test.cpp checks: the step each frame moves the game, or 0
// for Delta time (the frame's own length).

namespace frame_timing {

struct Inputs {
    bool fixed = false;   // the setting: Fixed timestep
    int frame_cap = 0;    // the Frame rate setting's rate; 0: Display-Limited
    int game_fps = 0;     // the rate the game was converted to
    unsigned others = 0;  // other players connected to this world (cooperators, invaders)
};

// 0 - Delta time - with the setting off, at Display-Limited (no rate of its
// own to hold) and while another player is in this world: every game in a
// session runs at the same speed. Otherwise one frame of the frame rate,
// whatever the frame took.
inline float fixed_step(const Inputs& in) {
    if (!in.fixed || in.frame_cap <= 0 || in.game_fps <= 0 || in.others > 0) return 0.0f;
    return 1.0f / static_cast<float>(in.game_fps);
}

}  // namespace frame_timing
