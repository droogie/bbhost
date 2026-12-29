#pragma once

// What tests/glow_regions_test.cpp and tests/glow_regions_gpu_test.cpp check the
// glow by regions against (host/glow_regions.h): the sort of
// shaders/glow_regions.comp in plain C++, images with something shining in
// them, and the constants of the game's blurs and of its addition.

#include "host/glow_regions.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace glow_regions_test {

using Texel = std::array<std::uint8_t, 4>;
// What a first image holds where nothing shines: black with the alpha 0 of the scene's glow, or with 1.
constexpr Texel black(int ground) { return {0, 0, 0, static_cast<std::uint8_t>(255 * ground)}; }
struct Image {
    int w = 0, h = 0;
    std::vector<Texel> t;
    Image() = default;
    Image(int width, int height, Texel fill) : w(width), h(height), t(static_cast<std::size_t>(width * height), fill) {}
    Texel& at(int x, int y) { return t[static_cast<std::size_t>(y * w + x)]; }
    const Texel& at(int x, int y) const { return t[static_cast<std::size_t>(y * w + x)]; }
};

// Black, with `lights` spots of a few texels in it: some of them a single texel one step from black. On a ground of alpha
// 0 what shines has an alpha of its own, and one or the other of the spots nothing else.
inline Image shining(int w, int h, int lights, std::uint32_t seed, int ground) {
    std::mt19937 r(seed);
    Image a(w, h, black(ground));
    for (int n = 0; n < lights; ++n) {
        const int cx = static_cast<int>(r() % static_cast<std::uint32_t>(w)), cy = static_cast<int>(r() % static_cast<std::uint32_t>(h));
        const int radius = static_cast<int>(r() % 4);
        for (int y = std::max(0, cy - radius); y <= std::min(h - 1, cy + radius); ++y) {
            for (int x = std::max(0, cx - radius); x <= std::min(w - 1, cx + radius); ++x) {
                Texel& t = a.at(x, y);
                if (n % 3 == 0) {
                    t[r() % (ground ? 3 : 4)] = 1;
                } else {
                    for (int c = 0; c < (ground ? 3 : 4); ++c) t[static_cast<std::size_t>(c)] = static_cast<std::uint8_t>(r());
                }
            }
        }
    }
    return a;
}

// The constants of blur `n` (0 to 3) and of the addition (4) for a source, as
// the game fills them: the offsets along one axis (the addition's along both),
// up to `spread` texels, and the size of a texel.
struct Constants {
    std::array<std::uint32_t, glow_regions::kTapWords> taps{};
    std::array<std::uint32_t, 8> filter{};
};
inline Constants constants(int n, float spread, int source_w, int source_h) {
    Constants c;
    const auto put = [](std::uint32_t& at, float v) { std::memcpy(&at, &v, 4); };
    double sum = 0;
    float weight[glow_regions::kTaps];
    for (std::uint32_t k = 0; k < glow_regions::kTaps; ++k) {
        const float at = (static_cast<float>(k) - 6.0f) / 6.0f;
        weight[k] = std::exp(-2.0f * at * at);
        sum += weight[k];
    }
    for (std::uint32_t k = 0; k < glow_regions::kTaps; ++k) {
        const float at = (static_cast<float>(k) - 6.0f) / 6.0f * spread;
        put(c.taps[4 * k], n == 4 ? 0.67f * at : n % 2 ? 0.0f : at);
        put(c.taps[4 * k + 1], n == 4 ? 0.47f * at : n % 2 ? at : 0.0f);
        put(c.taps[4 * k + 2], static_cast<float>(weight[k] / sum * 0.9999999));
    }
    put(c.filter[4], 1.0f / static_cast<float>(source_w));
    put(c.filter[5], 1.0f / static_cast<float>(source_h));
    return c;
}

// The regions something in `first` comes within `reach` of, as the shader finds them.
inline std::uint64_t regions(const Image& first, const glow_regions::Reach& reach, int ground) {
    const glow_regions::Sort s = glow_regions::sort_of(static_cast<std::uint32_t>(first.w), static_cast<std::uint32_t>(first.h), reach, ground);
    const Texel none = black(ground);
    std::uint64_t mask = 0;
    for (std::uint32_t ty = 0; ty < glow_regions::groups(s.height); ++ty) {
        for (std::uint32_t tx = 0; tx < glow_regions::groups(s.width); ++tx) {
            bool lit = false;
            for (std::uint32_t y = ty * glow_regions::kTile; y < std::min((ty + 1) * glow_regions::kTile, s.height) && !lit; ++y) {
                for (std::uint32_t x = tx * glow_regions::kTile; x < std::min((tx + 1) * glow_regions::kTile, s.width) && !lit; ++x) {
                    lit = first.t[static_cast<std::size_t>(y) * s.width + x] != none;
                }
            }
            if (lit) mask |= glow_regions::regions_of_tile(s, tx, ty);
        }
    }
    return mask;
}
// The region a pixel of a target is in.
inline std::uint32_t region_of(int x, int y, int w, int h) {
    std::uint32_t rx = 0, ry = 0;
    while (rx + 1 < glow_regions::kSide && static_cast<std::uint32_t>(x) >= glow_regions::edge(rx + 1, static_cast<std::uint32_t>(w))) ++rx;
    while (ry + 1 < glow_regions::kSide && static_cast<std::uint32_t>(y) >= glow_regions::edge(ry + 1, static_cast<std::uint32_t>(h))) ++ry;
    return rx + glow_regions::kSide * ry;
}

}  // namespace glow_regions_test
