#pragma once

// What tests/post_tiles_test.cpp and tests/post_tiles_gpu_test.cpp check the sun
// shadow's blur by tiles against (host/post_tiles.h): the sort of
// shaders/post_tiles.comp in plain C++, images to sort, and a blur of the same
// kind as the game's - 13 texels, weighted by distance and by how near their
// depth is.

#include "host/post_tiles.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace post_tiles_test {

using Texel = std::array<std::uint8_t, 4>;  // the depth in the first three, the shadow in the last
struct Image {
    int w = 0, h = 0;
    std::vector<Texel> t;
    Image() = default;
    Image(int width, int height, Texel fill = {}) : w(width), h(height), t(static_cast<std::size_t>(width) * height, fill) {}
    Texel& at(int x, int y) { return t[static_cast<std::size_t>(y) * w + x]; }
    const Texel& edge(int x, int y) const {  // past the edge, the edge's
        return t[static_cast<std::size_t>(std::clamp(y, 0, h - 1)) * w + std::clamp(x, 0, w - 1)];
    }
};

// The blur's constants at an image's size as the game computes them: the 12
// texels within two steps of the centre, `radius` texels a step.
inline std::array<std::uint32_t, post_tiles::kBlurWords> constants(float radius, std::uint32_t passes, int w, int h) {
    std::array<std::uint32_t, post_tiles::kBlurWords> c{};
    const auto put = [&c](std::uint32_t at, float v) { std::memcpy(&c[at], &v, 4); };
    put(0, 1.0000167f);
    put(1, -1.669e-05f);
    c[3] = passes;
    std::uint32_t n = 4;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            const int d = std::abs(dx) + std::abs(dy);
            if (d == 0 || d > 2) continue;
            put(n, radius * (static_cast<float>(dx) / static_cast<float>(w)));
            put(n + 1, radius * (static_cast<float>(dy) / static_cast<float>(h)));
            put(n + 2, std::exp(-0.5f * static_cast<float>(dx * dx + dy * dy)) / 2.5066283f);
            n += 4;
        }
    }
    return c;
}

// Which tiles each pass draws, a byte a tile, as the shader sorts them.
struct Tiles {
    std::vector<std::uint8_t> drawn[2];
    std::uint32_t count(int pass) const { return static_cast<std::uint32_t>(std::count(drawn[pass].begin(), drawn[pass].end(), 1)); }
};
inline Tiles sort(const Image& a, std::uint32_t around) {
    const post_tiles::Grid g = post_tiles::grid_of(static_cast<std::uint32_t>(a.w), static_cast<std::uint32_t>(a.h));
    Tiles out;
    for (auto& d : out.drawn) d.assign(static_cast<std::size_t>(g.tiles_x) * g.tiles_y, 0);
    const int margin = static_cast<int>(around * post_tiles::kBlock), tile = static_cast<int>(post_tiles::kTile);
    const int tx = static_cast<int>(g.tiles_x), ty = static_cast<int>(g.tiles_y);
    for (int y = 0; y < ty; ++y) {
        for (int x = 0; x < tx; ++x) {
            const std::uint8_t first = a.edge(x * tile - margin, y * tile - margin)[3];
            bool two = false;
            for (int v = y * tile - margin; v < (y + 1) * tile + margin && !two; ++v) {
                for (int u = x * tile - margin; u < (x + 1) * tile + margin && !two; ++u) two = a.edge(u, v)[3] != first;
            }
            if (!two) continue;
            out.drawn[1][static_cast<std::size_t>(y) * tx + x] = 1;
            for (int v = std::max(0, y - 1); v <= std::min(ty - 1, y + 1); ++v) {
                for (int u = std::max(0, x - 1); u <= std::min(tx - 1, x + 1); ++u) out.drawn[0][static_cast<std::size_t>(v) * tx + u] = 1;
            }
        }
    }
    return out;
}

// Images of the kinds the blur meets: depths everywhere, and a shadow of one
// value with `shapes` rectangles, thin lines and single texels of others in it.
inline Image shadows(int w, int h, int shapes, std::uint32_t seed) {
    std::mt19937 r(seed);
    const auto pick = [&r](int lo, int hi) { return lo + static_cast<int>(r() % static_cast<std::uint32_t>(hi - lo + 1)); };
    Image a(w, h);
    const auto lit = static_cast<std::uint8_t>(pick(0, 255));
    for (Texel& t : a.t) t = {static_cast<std::uint8_t>(r()), static_cast<std::uint8_t>(r() % 255), static_cast<std::uint8_t>(250 + r() % 5), lit};
    for (int n = 0; n < shapes; ++n) {
        const int kind = pick(0, 3), x0 = pick(0, w - 1), y0 = pick(0, h - 1);
        const int x1 = std::min(w - 1, x0 + (kind == 0 || kind == 1 ? pick(0, std::max(1, w / 4)) : 0));
        const int y1 = std::min(h - 1, y0 + (kind == 0 || kind == 2 ? pick(0, std::max(1, h / 4)) : 0));
        const auto v = static_cast<std::uint8_t>(pick(0, 255));
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) a.at(x, y)[3] = v;
        }
    }
    return a;
}

}  // namespace post_tiles_test
