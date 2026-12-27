#pragma once

// The game's last pass draws the finished picture, through the brightness's table, into the display buffer that is shown next -
// into all of it. The display buffers are made once, for the largest size a change in play may reach
// (engine/live_resolution.h), and the picture lies in their top left corner (hle_video_set_picture): at 1920x1080 the pass
// filled 5120x2160, eleven million pixels for two. So it is held to the picture and kAround pixels past its right and bottom
// edges, more than the filter of a presenter that scales the picture reaches.
//
// By the viewport's scissor, which is a draw's own: the screen's and the generic one tell how large the target is
// (render.cpp draw_targets).

#include <algorithm>
#include <cstdint>

namespace screen_pass {

constexpr std::uint32_t kAround = 16;

// PA_SC_VPORT_SCISSOR_0_TL and _BR (15 bits each of x, and of y from bit 16; TL's top bit: no window offset), and
// PA_SC_MODE_CNTL_0, whose bit 1 switches it on.
constexpr std::uint32_t kNoOffset = 0x80000000u, kOn = 2, kMost = 0x7fff;

inline void hold(std::uint32_t scissor[2], std::uint32_t& mode, std::uint32_t w, std::uint32_t h) {
    if (!(mode & kOn)) {
        scissor[0] = kNoOffset;
        scissor[1] = kMost | kMost << 16;
        mode |= kOn;
    }
    scissor[1] = std::min(scissor[1] & kMost, w + kAround) | std::min(scissor[1] >> 16 & kMost, h + kAround) << 16;
}

}  // namespace screen_pass
