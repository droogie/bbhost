// A depth target's clears of parts of it, one after another, as one clear.
//
// The sun's shadow atlas is cleared a quadrant at a time, so that a cascade a
// frame leaves out keeps its shadows (engine/shadow_cadence.h). At 60 fps and
// below none is left out: the four quadrants are cleared in a row, which is
// the whole atlas. To the driver that is not the same thing. A clear of all of
// an image can leave its texels alone and mark them cleared in the depth's
// tile data; a clear of a part is drawn, every texel of it. On a Steam Deck
// the four took 0.48 ms of every frame, and one clear of the 4096x4096 atlas
// takes 0.01.
//
// So a part's clear is owed to the image as a whole one is (render.cpp, lazy
// clears), with the parts it covers, and once these cover the image it is a
// clear of all of it, which the pass that draws the first cascade takes as its
// load op. Whatever uses the image before that has the parts cleared one by
// one first, as they always were.
//
// tests/clear_parts_test.cpp
#pragma once

#include <array>
#include <cstdint>

namespace gpu::clear_parts {

// x, y, width, height, inside the image.
using Rect = std::array<std::uint16_t, 4>;

inline bool inside(const Rect& a, const Rect& b) {
    return a[0] >= b[0] && a[1] >= b[1] && a[0] + a[2] <= b[0] + b[2] && a[1] + a[3] <= b[1] + b[3];
}
inline bool apart(const Rect& a, const Rect& b) {
    return a[0] + a[2] <= b[0] || b[0] + b[2] <= a[0] || a[1] + a[3] <= b[1] || b[1] + b[3] <= a[1];
}

// What an owed clear covers. None: all of the image.
struct Parts {
    static constexpr int kMost = 4;
    int n = 0;
    std::array<Rect, kMost> rect{};

    // Adds one, cleared to the value the others are. False when there is no
    // room for it: the ones here are to be made first.
    bool add(const Rect& r) {
        int kept = 0;
        for (int i = 0; i < n; ++i) {
            if (inside(r, rect[i])) return true;
        }
        for (int i = 0; i < n; ++i) {
            if (!inside(rect[i], r)) rect[kept++] = rect[i];
        }
        n = kept;
        if (n == kMost) return false;
        rect[n++] = r;
        return true;
    }

    // Whether they are all of a w x h image: no two meet, and they have as many
    // texels as it. (Some that overlap may be too, and stay parts.)
    bool all_of(std::uint32_t w, std::uint32_t h) const {
        std::uint64_t texels = 0;
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < i; ++k) {
                if (!apart(rect[i], rect[k])) return false;
            }
            texels += static_cast<std::uint64_t>(rect[i][2]) * rect[i][3];
        }
        return n && texels == static_cast<std::uint64_t>(w) * h;
    }
};

}  // namespace gpu::clear_parts
