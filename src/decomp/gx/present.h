#pragma once

#include <cstdint>

// The table the display buffer's picture goes through, while the copy to that
// buffer is being recorded, 0 at any other time (gx_swap_chain_present_frame,
// present.cpp): the swap chain's own copy of it (+0x3b8), float[1025][3],
// which SetGammaRamp (0x2ad6b20) writes together with the texture the copy
// reads it from. That is the game's brightness setting. Read by the draw
// hook on the thread that records the copy, as the copy's draw goes past
// (hle/gx_trace.cpp).
extern std::uint64_t g_gx_present_table;
