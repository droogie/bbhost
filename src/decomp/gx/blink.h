#pragma once

// The GX lights' blink at 30's pace (decomp/gx/blink.cpp).

// The frame-rate code's schedule for the frame about to run (engine/
// frame_rate.cpp's each_frame): whether it falls between whole 1/30 s steps
// of game time. False before it was told (at 30, where no frame rate is
// converted): every frame the game's.
void decomp_gx_blink_frame(bool between);
