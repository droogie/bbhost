#pragma once

// What tests/motion_tiles_test.cpp and tests/motion_tiles_gpu_test.cpp check the
// motion blur by tiles against (host/motion_tiles.h): the sort of
// shaders/motion_tiles.comp in plain C++, velocity maps and pictures to blur, and
// the constants of the blur at a picture's size.

#include "host/motion_tiles.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace motion_tiles_test {

// A half float, and the largest one no further from 0 than a float: how the
// game's shaders cut what they write.
inline float half_value(std::uint16_t h) {
    static const std::vector<float> values = [] {
        std::vector<float> all(65536);
        for (int k = 0; k < 65536; ++k) {
            const int e = k >> 10 & 31, m = k & 1023;
            const float v = e == 31 ? (m ? std::nanf("") : HUGE_VALF) : e ? std::ldexp(static_cast<float>(1024 + m), e - 25) : std::ldexp(static_cast<float>(m), -24);
            all[static_cast<std::size_t>(k)] = k & 0x8000 ? -v : v;
        }
        return all;
    }();
    return values[h];
}
inline std::uint16_t half_of(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint16_t sign = static_cast<std::uint16_t>(u >> 16 & 0x8000u);
    const float a = std::fabs(f);
    if (std::isnan(f)) return static_cast<std::uint16_t>(sign | 0x7e00);
    if (std::isinf(f)) return static_cast<std::uint16_t>(sign | 0x7c00);
    if (a >= 65504.0f) return static_cast<std::uint16_t>(sign | 0x7bff);
    if (a < 1.0f / 16384) return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(a * 16777216.0f));
    return static_cast<std::uint16_t>(sign | ((u & 0x7fffffffu) - (112u << 23)) >> 13);
}

using Texel = std::array<std::uint16_t, 4>;  // half floats
struct Image {
    int w = 0, h = 0;
    std::vector<Texel> t;
    Image() = default;
    Image(int width, int height, Texel fill = {}) : w(width), h(height), t(static_cast<std::size_t>(width) * height, fill) {}
    Texel& at(int x, int y) { return t[static_cast<std::size_t>(y) * w + x]; }
    const Texel& edge(int x, int y) const {  // past the edge, the edge's (a map that mirrors there has the same texel next to it)
        return t[static_cast<std::size_t>(std::clamp(y, 0, h - 1)) * w + std::clamp(x, 0, w - 1)];
    }
};

// The words of the blur's buffer from motion_tiles::kFirst on, for one of its two
// passes (1 or 2) by the shader of `steps` texels on either side. At 1 the scales
// are the game's (1280x800: the second pass reads 22.8 pixels far at most); another
// `strength` makes every motion as many times as long, another `stride` its steps
// alone.
constexpr float kLeast = 0.0025f;
constexpr std::uint32_t kAll = 20;  // to the end of what the shader reads
inline std::array<std::uint32_t, kAll> constants(int pass, std::uint32_t steps, float strength = 1.0f, float stride = 1.0f) {
    std::array<std::uint32_t, kAll> c{};
    const auto put = [&c](std::uint32_t at, float v) { std::memcpy(&c[at], &v, 4); };
    const float speed = 0.152f * strength, longer = pass == 2 ? static_cast<float>(motion_tiles::longer(steps)) : 1.0f;
    const float step = strength * stride * longer / static_cast<float>(steps), x = 0.011875f * step, y = 0.019f * step;
    const float all[kAll] = {speed, speed, -speed / 2, -speed / 2, x, y, -x / 2, -y / 2, 0, 0, kLeast, 0, 0.5f, -0.002f, 0, 0, 2, 2, -1, -1};
    for (std::uint32_t k = 0; k < kAll; ++k) put(k, all[k]);
    return c;
}

// The marks of one sort over a buffer's words, as the shader leaves them.
struct Marks {
    motion_tiles::Counts counts{};
    std::vector<std::uint32_t> tile;
    int level(std::size_t t, std::uint32_t number) const { return static_cast<int>(motion_tiles::level_of(tile[t], counts.all, number)); }
};
// The texels of the map that pixels p0 to p1 - 1 are looked up among, along one axis.
struct Span {
    int lo, hi;
};
inline Span span_of(int p0, int p1, float ratio, int texels) {
    return {std::max(static_cast<int>(std::floor(static_cast<float>(p0) * ratio)) - 1, 0), std::min(static_cast<int>(std::ceil(static_cast<float>(p1) * ratio)), texels - 1)};
}
// `around` a control's: how many tiles around one that moves are marked at most (-1: as the shader does).
inline void sort(const Image& map, const motion_tiles::Sort& s, Marks& m, int around = -1) {
    m.tile.resize(std::max<std::size_t>(m.tile.size(), std::size_t{s.tiles[0]} * s.tiles[1]), 0);
    const auto mark = [&m, &s](std::uint32_t x, std::uint32_t y, std::uint32_t with) {
        std::uint32_t& word = m.tile[std::size_t{y} * s.tiles[0] + x];
        if (word < s.number) ++m.counts.marked;
        word = std::max(word, with);
    };
    for (std::uint32_t ty = 0; ty < s.tiles[1]; ++ty) {
        for (std::uint32_t tx = 0; tx < s.tiles[0]; ++tx) {
            const std::uint32_t own[2] = {tx, ty};
            int p0[2], p1[2], lo[2], hi[2];
            for (int k = 0; k < 2; ++k) {
                p0[k] = static_cast<int>(own[k] << s.shift);
                p1[k] = static_cast<int>(std::min((own[k] + 1) << s.shift, s.size[k]));
                const Span span = span_of(p0[k], p1[k], s.ratio[k], static_cast<int>(s.texels[k]));
                lo[k] = span.lo;
                hi[k] = span.hi;
            }
            bool moves = false;
            int far[2] = {0, 0};
            for (int y = lo[1]; y <= hi[1]; ++y) {
                for (int x = lo[0]; x <= hi[0]; ++x) {
                    const Texel& t = map.edge(x, y);
                    const float v[2] = {half_value(t[0]), half_value(t[1])};
                    const bool odd = !std::isfinite(v[0]) || !std::isfinite(v[1]);
                    const float motion = std::fabs(v[0] * s.speed[0] + s.speed[2]) + std::fabs(v[1] * s.speed[1] + s.speed[3]);
                    if (odd || !(motion < s.still)) moves = true;
                    for (int k = 0; k < 2; ++k) {
                        far[k] = std::max(far[k], odd ? 0xffff : static_cast<int>(std::min(std::fabs(v[k] * s.reach[k] + s.reach[k + 2]), 65535.0f)) + 3);
                    }
                }
            }
            if (!moves) continue;
            mark(tx, ty, s.number | motion_tiles::kMoves);
            ++m.counts.moving;
            int a[2], b[2];
            for (int k = 0; k < 2; ++k) {
                a[k] = std::max(p0[k] - far[k], 0) >> s.shift;
                b[k] = std::min(p1[k] - 1 + far[k], static_cast<int>(s.size[k]) - 1) >> s.shift;
            }
            if (b[0] - a[0] > static_cast<int>(2 * s.most) || b[1] - a[1] > static_cast<int>(2 * s.most)) {
                m.counts.all = std::max(m.counts.all, s.number);
                continue;
            }
            for (int k = 0; k < 2 && around >= 0; ++k) {
                a[k] = std::max(a[k], static_cast<int>(own[k]) - around);
                b[k] = std::min(b[k], static_cast<int>(own[k]) + around);
            }
            for (int y = a[1]; y <= b[1]; ++y) {
                for (int x = a[0]; x <= b[0]; ++x) mark(static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y), s.number);
            }
        }
    }
}

// A velocity map: 0.5 is no motion; `shapes` rectangles that move, a few single
// texels that do, and everywhere a motion of up to `drift` parts of the least that
// is blurred.
inline Image velocities(int w, int h, int shapes, float drift, std::uint32_t seed) {
    std::mt19937 r(seed);
    const auto pick = [&r](int lo, int hi) { return lo + static_cast<int>(r() % static_cast<std::uint32_t>(hi - lo + 1)); };
    const auto part = [&r] { return static_cast<float>(r() % 20001) / 10000.0f - 1.0f; };
    const float unit = kLeast / 0.152f;
    Image a(w, h);
    for (Texel& t : a.t) {
        const float x = part() * drift, y = (drift - std::fabs(x)) * (r() & 1 ? 1.0f : -1.0f);
        t = {half_of(0.5f + x * unit), half_of(0.5f + y * unit), half_of(0.25f), half_of(1.0f)};
    }
    for (int n = 0; n < shapes; ++n) {
        const int rw = pick(1, std::max(1, w / 3)), rh = pick(1, std::max(1, h / 3)), x0 = pick(0, w - 1), y0 = pick(0, h - 1);
        const Texel t = {half_of(0.5f + 0.5f * part()), half_of(0.5f + 0.5f * part()), half_of(0.25f), half_of(1.0f)};
        for (int y = y0; y < std::min(h, y0 + rh); ++y) {
            for (int x = x0; x < std::min(w, x0 + rw); ++x) a.at(x, y) = t;
        }
        a.at(pick(0, w - 1), pick(0, h - 1)) = {half_of(0.5f + 0.5f * part()), half_of(0.5f + 0.5f * part()), half_of(0.25f), half_of(1.0f)};
    }
    return a;
}
// A picture no two texels of which are alike.
inline Image noise(int w, int h, std::uint32_t seed) {
    std::mt19937 r(seed);
    Image a(w, h);
    for (Texel& t : a.t) {
        for (int k = 0; k < 4; ++k) t[k] = half_of(static_cast<float>(r() % 1000003) / (k == 3 ? 1000003.0f : 60000.0f));
    }
    return a;
}

}  // namespace motion_tiles_test
