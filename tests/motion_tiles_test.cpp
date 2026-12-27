// The motion blur by tiles (host/motion_tiles.h), without the game or a GPU:
// which constants the tiles are right for, which second pass belongs to a first,
// a picture's tiles, the marks' numbers and counters, when a pair is worth its
// sort - and the claim itself: the picture's image with the second pass drawn
// into the tiles that move, from a second image that holds no number where the
// first pass was not drawn, is what both passes drawn whole leave. With a sampler
// that rounds as far out as the rule allows. Then the same with sorts that are
// wrong in one thing, which must be caught.
#include "motion_tiles_reference.h"

#include <cstddef>
#include <cstdio>
#include <limits>

using namespace motion_tiles;
using namespace motion_tiles_test;

namespace {
int g_failures = 0;
#define CHECK(x)                                                       \
    do {                                                               \
        if (!(x)) {                                                    \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            ++g_failures;                                              \
        }                                                              \
    } while (0)

const float kNan = std::numeric_limits<float>::quiet_NaN(), kInf = std::numeric_limits<float>::infinity();

void modes() {
    CHECK(kDefault == kTiles);
    CHECK(mode_of(nullptr) == kDefault);
    CHECK(mode_of("") == kDefault);
    CHECK(mode_of("0") == kWhole);
    CHECK(mode_of("1") == kTiles);
    CHECK(mode_of("compare") == kCompare);
    CHECK(mode_of("2") == kCompare);
    CHECK(steps_of("7d668276+e0305cef") == 1);
    CHECK(steps_of("7d668276+29e06868") == 2);
    CHECK(steps_of("7d668276+fbe7c4b6") == 0 && steps_of("4c37ae6d+e0305cef") == 0 && steps_of("7d668276+e0305cef~1") == 0 && steps_of("") == 0);
    CHECK(longer(1) == 3 && longer(2) == 5);
}

constexpr std::uint32_t kSizes[][2] = {{1280, 800},  {1366, 768}, {1600, 900}, {1920, 1080}, {2560, 1600}, {3440, 1440}, {3840, 2160}, {5120, 2160}, {5120, 2880},
                                       {7680, 4320}, {960, 600},  {853, 533},  {640, 360},   {1130, 636},  {16, 16},     {17, 16},     {1, 1},       {7, 129}};

void rules() {
    for (const std::uint32_t steps : {1u, 2u}) {
        const Blur first = blur_of(constants(1, steps).data()), second = blur_of(constants(2, steps).data());
        CHECK(first.speed[0] == 0.152f && first.speed[3] == -0.076f && first.least == kLeast);
        CHECK(std::fabs(first.step[1] * static_cast<float>(steps) - 0.019f) < 1e-8f && first.step[2] == -first.step[0] / 2);
        // Which second pass belongs to it.
        CHECK(follows(first, second, steps));
        CHECK(!follows(first, first, steps) && !follows(second, first, steps));
        CHECK(!follows(first, second, 3 - steps));
        for (int k = 0; k < 4; ++k) {
            Blur b = second;
            b.speed[k] = std::nextafter(b.speed[k], 1.0f);
            CHECK(!follows(first, b, steps));
            b = second;
            b.step[k] *= 1.00005f;
            CHECK(follows(first, b, steps));
            b.step[k] = second.step[k] * 1.001f;
            CHECK(!follows(first, b, steps));
            b.step[k] = kNan;
            CHECK(!follows(first, b, steps));
        }
        Blur b = second;
        b.least = std::nextafter(b.least, 1.0f);
        CHECK(!follows(first, b, steps));
        // Which first pass the tiles are right for.
        for (const auto& s : kSizes) {
            const Grid g = grid_of(s[0], s[1]);
            const std::uint32_t mw = (s[0] + 1) / 2, mh = (s[1] + 1) / 2;
            CHECK(refusal(first, steps, g, mw, mh) == nullptr);
            CHECK(refusal(first, steps, g, s[0], s[1]) == nullptr);
            CHECK(refusal(first, 0, g, mw, mh) && refusal(first, steps, g, s[0] + 1, mh) && refusal(first, steps, g, mw, s[1] + 1));
            CHECK(refusal(first, steps, g, 0, mh) && refusal(first, steps, g, mw, 0));
        }
        CHECK(refusal(first, steps, Grid{}, 1, 1));
        const Grid g = grid_of(1280, 800);
        const auto with = [&](auto&& change) {
            Blur c = first;
            change(c);
            return refusal(c, steps, g, 640, 400) != nullptr;
        };
        for (int k = 0; k < 4; ++k) {
            for (const float bad : {kNan, kInf, -kInf}) {
                CHECK(with([&](Blur& c) { c.speed[k] = bad; }));
                CHECK(with([&](Blur& c) { c.step[k] = bad; }));
            }
        }
        for (const float bad : {0.0f, -0.0f, -1.0f, kNan, kInf}) CHECK(with([&](Blur& c) { c.least = bad; }));
        // The sampler's rounding: the longer the offsets, or the finer the limit, the less of the limit is a still tile's;
        // with offsets this long too little is left.
        CHECK(!with([&](Blur& c) { c.speed[2] = c.speed[3] = -0.46f; }));
        CHECK(with([&](Blur& c) { c.speed[2] = c.speed[3] = -0.48f; }));
        CHECK(!with([&](Blur& c) { c.speed[2] = 0.86f; }) && !with([&](Blur& c) { c.speed[3] = 0.86f; }));
        CHECK(with([&](Blur& c) { c.speed[2] = 0.87f; }) && with([&](Blur& c) { c.speed[3] = 0.87f; }));
        CHECK(with([&](Blur& c) { c.least = 1e-30f; }) && with([&](Blur& c) { c.least = std::numeric_limits<float>::denorm_min(); }));
        CHECK(still_part(first) == kStill);
        for (const float offset : {0.0f, 0.076f, 0.15f, 0.17f, 0.3f, 0.46f}) {
            Blur c = first;
            c.speed[2] = -offset;
            c.speed[3] = offset;
            const float part = still_part(c);
            CHECK(part > kStillLeast && part <= kStill && (offset < 0.15f) == (part == kStill));
            // What the sampler may round by fits above it, with a hundredth of the limit to spare.
            CHECK(static_cast<double>(part) * c.least + (static_cast<double>(c.least) + 2.0 * offset) / 512 < 0.99 * c.least);
        }
        // The game's limit is two pixels of the picture's height: at every size up to 7680x4320 there is enough.
        for (const auto& s : kSizes) {
            Blur c = first;
            c.least = 2.0f / static_cast<float>(s[1]);
            CHECK(refusal(c, steps, grid_of(s[0], s[1]), (s[0] + 1) / 2, (s[1] + 1) / 2) == nullptr);
            CHECK((s[1] >= 1600) == (still_part(c) < kStill));
        }
        CHECK(with([&](Blur& c) { c.step[2] = 1.0f; }) && with([&](Blur& c) { c.step[3] = -1.0f; }));
        CHECK(!with([&](Blur& c) { c.step[2] = 510.0f / 1280 / static_cast<float>(steps * longer(steps)); }));
        CHECK(with([&](Blur& c) { c.step[2] = 514.0f / 1280 / static_cast<float>(steps * longer(steps)); }));
        CHECK(!with([&](Blur& c) { c.step[3] = 510.0f / 800 / static_cast<float>(steps * longer(steps)); }));
        CHECK(with([&](Blur& c) { c.step[3] = 514.0f / 800 / static_cast<float>(steps * longer(steps)); }));
    }
}

void grid() {
    CHECK(grid_of(1280, 800).shift == 4 && grid_of(1280, 800).tiles_x == 80 && grid_of(1280, 800).tiles_y == 50);
    CHECK(grid_of(1920, 1080).shift == 4 && grid_of(1920, 1080).tiles() == 8160);
    CHECK(grid_of(2560, 1440).shift == 5 && grid_of(2560, 1440).tiles() == 3600);
    CHECK(grid_of(3840, 2160).shift == 5 && grid_of(5120, 2160).shift == 6);
    CHECK(grid_of(kMostSize, kMostSize).tiles() == 4096 && grid_of(kMostSize, kMostSize).shift == 8);
    CHECK(!grid_of(0, 800).tiles() && !grid_of(1280, 0).tiles() && !grid_of(kMostSize + 1, 8).tiles() && !grid_of(8, kMostSize + 1).tiles());
    for (const auto& s : kSizes) {
        const Grid g = grid_of(s[0], s[1]);
        CHECK(g.tiles() > 0 && g.tiles() <= kMostTiles && g.side() == 1u << g.shift);
        CHECK(g.tiles_x * g.side() >= g.width && (g.tiles_x - 1) * g.side() < g.width);
        CHECK(g.tiles_y * g.side() >= g.height && (g.tiles_y - 1) * g.side() < g.height);
        CHECK(g.shift == kLeastShift || ((g.width + g.side() / 2 - 1) / (g.side() / 2)) * ((g.height + g.side() / 2 - 1) / (g.side() / 2)) > kMostTiles);
        // Where shaders/motion_tiles_mask.vert puts a tile's corner on the screen: at the pixel's own corner, well inside
        // the 1/256 of a pixel a rasterizer snaps to, the last column's and row's at the picture's edge.
        for (int axis = 0; axis < 2; ++axis) {
            const std::uint32_t size = axis ? g.height : g.width, tiles = axis ? g.tiles_y : g.tiles_x;
            std::uint32_t last = 0;
            for (std::uint32_t t = 0; t < tiles; ++t) {
                for (std::uint32_t c = 0; c < 2; ++c) {
                    const std::uint32_t p = std::min((t + c) << g.shift, size);
                    const float ndc = 2.0f * static_cast<float>(p) / static_cast<float>(size) - 1.0f;
                    const float window = static_cast<float>(size) / 2 * ndc + static_cast<float>(size) / 2;
                    CHECK(std::fabs(window - static_cast<float>(p)) < 1.0f / 512);
                    CHECK(c || p == last);
                    last = p;
                }
            }
            CHECK(last == size);
        }
    }
    // The buffer has room for every tile.
    CHECK(kBufferBytes == 16 + 4 * 8192 && sizeof(Counts) == 16);
}

// The push constants, where the shaders have them (std430), and what is in them.
void pushed() {
    static_assert(offsetof(Sort, speed) == 0 && offsetof(Sort, reach) == 16 && offsetof(Sort, size) == 32 && offsetof(Sort, texels) == 40 && offsetof(Sort, tiles) == 48);
    static_assert(offsetof(Sort, ratio) == 56 && offsetof(Sort, still) == 64 && offsetof(Sort, shift) == 68 && offsetof(Sort, number) == 72 && offsetof(Sort, most) == 76 && sizeof(Sort) == 80);
    static_assert(offsetof(Mask, size) == 0 && offsetof(Mask, shift) == 8 && offsetof(Mask, across) == 12 && offsetof(Mask, number) == 16 && sizeof(Mask) == 20);
    for (const std::uint32_t steps : {1u, 2u}) {
        const Grid g = grid_of(1366, 768);
        const Blur first = blur_of(constants(1, steps).data()), second = blur_of(constants(2, steps).data());
        const Sort s = sort_of(first, steps, g, 683, 384, 46);
        CHECK(s.size[0] == 1366 && s.size[1] == 768 && s.texels[0] == 683 && s.texels[1] == 384 && s.tiles[0] == g.tiles_x && s.tiles[1] == g.tiles_y);
        CHECK(s.shift == g.shift && s.number == 46 && s.most == kMostAround && s.still == 0.75f * kLeast);
        CHECK(s.ratio[0] == 0.5f && s.ratio[1] == 0.5f && sort_of(first, steps, g, 456, 256, 46).ratio[0] == 456.0f / 1366.0f && sort_of(first, steps, g, 456, 256, 46).ratio[1] == 256.0f / 768.0f);
        for (int k = 0; k < 4; ++k) {
            CHECK(s.speed[k] == first.speed[k]);
            // The furthest read of the second pass, in pixels.
            const float want = second.step[k] * static_cast<float>(steps) * (k & 1 ? 768.0f : 1366.0f);
            CHECK(std::fabs(s.reach[k] - want) <= 1e-5f * std::fabs(want));
        }
        const Mask m = mask_of(g, 46);
        CHECK(m.size[0] == 1366 && m.size[1] == 768 && m.shift == g.shift && m.across == g.tiles_x && m.number == 46);
    }
}

void marks() {
    CHECK(kFirstNumber % 2 == 0 && kLastNumber % 2 == 0);
    CHECK(level_of(0, 0, 2) == 0);                                          // never marked
    CHECK(level_of(10, 0, 12) == 0 && level_of(11, 10, 12) == 0);           // by the last sort, a mover's and a far reader's
    CHECK(level_of(12, 0, 12) == 1 && level_of(13, 0, 12) == 2);            // by this one
    CHECK(level_of(11, 12, 12) == 1 && level_of(13, 12, 12) == 2);          // and where a tile's pixels read too far
    // The depths the passes are drawn at: behind the level of what they leave out and before the others', in 16 bits too.
    for (const auto& [depth, least] : {std::pair{kFirstDepth, 1u}, std::pair{kSecondDepth, 2u}}) {
        for (std::uint32_t level = 0; level <= 2; ++level) {
            for (const float off : {-1.0f / 65535, 0.0f, 1.0f / 65535}) CHECK((depth < static_cast<float>(level) / 2 + off) == (level >= least));
        }
    }
    const Counts before{100, 40, 8, 0};
    CHECK(shares_of(before, {150, 60, 8, 0}, 10, 200).first == 0.25f);
    CHECK(shares_of(before, {150, 60, 8, 0}, 10, 200).second == 0.1f);
    CHECK(shares_of(before, {150, 60, 10, 0}, 10, 200).first == 1.0f && shares_of(before, {150, 60, 10, 0}, 10, 200).second == 0.1f);
    CHECK(shares_of(before, before, 10, 200).mean() == 0.0f && shares_of(before, {300, 240, 8, 0}, 10, 200).mean() == 1.0f);
    CHECK(shares_of({0xfffffff0u, 0xfffffff8u, 0, 0}, {0x10, 0x8, 0, 0}, 10, 64).first == 0.5f);  // (the counters may run over)
    CHECK(shares_of({}, {}, 2, 0).mean() == 1.0f);
}

void worth() {
    Worth w;
    for (int n = 0; n < 20; ++n) CHECK(w.ask());  // nothing known yet
    w.told({0.9f, 0.7f});
    for (int n = 0; n < 20; ++n) CHECK(w.ask());
    // Nearly everything moves: one in eight.
    w.told({1.0f, 0.9f});
    for (std::uint32_t n = 1; n <= 40; ++n) CHECK(w.ask() == (n % kTry == 0));
    // And again every time once less does.
    w.told({0.5f, 0.4f});
    for (int n = 0; n < 20; ++n) CHECK(w.ask());

    Known k;
    const Chain one{1, 2, 3}, two{1, 2, 4};
    CHECK(!k.is(one) && !k.is(Chain{}));
    for (std::uint32_t n = 0; n < kPairs; ++n) {
        CHECK(!k.is(one));
        k.saw(one);
    }
    CHECK(k.is(one) && !k.is(two) && !k.is({3, 2, 1}));
    CHECK(k.expects(1, 2) && k.target() == 3 && !k.expects(1, 3) && !k.expects(2, 2));
    k.saw(one);
    CHECK(k.is(one));
    k.saw(two);
    CHECK(!k.is(one) && !k.is(two));
    for (std::uint32_t n = 1; n < kPairs; ++n) k.saw(two);
    CHECK(k.is(two) && !k.is(one));
    k.forget();
    CHECK(!k.is(two) && !k.expects(1, 2));
    for (std::uint32_t n = 0; n < kPairs - 1; ++n) k.saw(two);
    CHECK(!k.is(two));
    k.saw(two);
    CHECK(k.is(two));
}

// Every texel the sampler takes for a tile's pixels is among those the sort looks
// at, also with a ratio a few last bits off.
void texels() {
    const auto floor_div = [](std::int64_t a, std::int64_t b) { return static_cast<int>(a >= 0 ? a / b : -((-a + b - 1) / b)); };
    for (const auto& s : kSizes) {
        const Grid g = grid_of(s[0], s[1]);
        for (int axis = 0; axis < 2; ++axis) {
            const std::uint32_t size = s[axis], tiles = axis ? g.tiles_y : g.tiles_x;
            for (const std::uint32_t map : {(size + 1) / 2, std::max(size / 2, 1u), size, (size + 2) / 3, std::max(size * 3 / 4, 1u), 1u}) {
                for (const float off : {1.0f - 3e-7f, 1.0f, 1.0f + 3e-7f}) {
                    const float ratio = static_cast<float>(map) / static_cast<float>(size) * off;
                    for (std::uint32_t t = 0; t < tiles; ++t) {
                        const std::int64_t p0 = t << g.shift, p1 = std::min((t + 1) << g.shift, size);
                        const Span span = span_of(static_cast<int>(p0), static_cast<int>(p1), ratio, static_cast<int>(map));
                        // (p + 1/2) * map / size - 1/2, rounded down, and the next one.
                        const std::int64_t two = 2 * static_cast<std::int64_t>(size);
                        const int lo = std::max(floor_div((2 * p0 + 1) * map - size, two), 0);
                        const int hi = std::min(floor_div((2 * p1 - 1) * map - size, two) + 1, static_cast<int>(map) - 1);
                        CHECK(span.lo <= lo && span.hi >= hi);
                        CHECK(span.lo >= lo - 2 && span.hi <= hi + 2);
                    }
                }
            }
        }
    }
}

// The blur itself, as the game's shaders do it.
using Colour = std::array<float, 4>;
Colour sample(const Image& a, float u, float v, float* largest = nullptr) {
    // The place among the texels in steps of 1/256, and a mean of four by it.
    const float x = std::floor((u * static_cast<float>(a.w) - 0.5f) * 256 + 0.5f) / 256, y = std::floor((v * static_cast<float>(a.h) - 0.5f) * 256 + 0.5f) / 256;
    const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(x0), fy = y - static_cast<float>(y0);
    Colour c{};
    for (int k = 0; k < 4; ++k) {
        const float t[4] = {half_value(a.edge(x0, y0)[k]), half_value(a.edge(x0 + 1, y0)[k]), half_value(a.edge(x0, y0 + 1)[k]), half_value(a.edge(x0 + 1, y0 + 1)[k])};
        c[k] = static_cast<float>(static_cast<double>(t[0]) * (1 - fx) * (1 - fy) + static_cast<double>(t[1]) * fx * (1 - fy) + static_cast<double>(t[2]) * (1 - fx) * fy +
                                  static_cast<double>(t[3]) * fx * fy);
        if (largest) largest[k] = std::max({std::fabs(t[0]), std::fabs(t[1]), std::fabs(t[2]), std::fabs(t[3])});
    }
    return c;
}
struct Pass {
    std::array<float, kAll> c{};
    std::uint32_t steps = 1;
    Pass(int pass, std::uint32_t n, float strength, float stride) : steps(n) {
        const auto words = constants(pass, n, strength, stride);
        std::memcpy(c.data(), words.data(), sizeof(c));
    }
    // The map's value there, rounded by a 1024th of its largest texel to the side that makes the motion longer.
    std::array<float, 2> velocity(const Image& map, float u, float v) const {
        float largest[4];
        const Colour s = sample(map, u, v, largest);
        std::array<float, 2> out{};
        for (int k = 0; k < 2; ++k) out[k] = s[k] + std::copysign(largest[k] / 1024, c[k] * s[k] + c[k + 2]);
        return out;
    }
    Texel at(const Image& picture, const Image& map, int px, int py) const {
        const float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(picture.w), v = (static_cast<float>(py) + 0.5f) / static_cast<float>(picture.h);
        const Colour base = sample(picture, u, v);
        const auto s = velocity(map, u, v);
        const float mx = std::fma(c[0], s[0], c[2]), my = std::fma(c[1], s[1], c[3]);
        const auto cut = [](const Colour& f) { return Texel{half_of(f[0]), half_of(f[1]), half_of(f[2]), half_of(f[3])}; };
        if (!(c[10] <= std::fabs(mx) + std::fabs(my))) return cut(base);
        const float ox = std::fma(c[4], s[0], c[6]), oy = std::fma(c[5], s[1], c[7]);
        const float along = c[12] * (mx * mx + my * my), alpha = c[13] + base[3];
        Colour sum = base;
        float count = 1;
        for (std::uint32_t k = 1; k <= steps; ++k) {
            for (const float side : {-static_cast<float>(k), static_cast<float>(k)}) {
                const float tu = u + side * ox, tv = v + side * oy;
                if (!(std::fabs(std::fma(c[16], tu, c[18])) <= 1.0f && std::fabs(std::fma(c[17], tv, c[19])) <= 1.0f)) continue;
                const auto there = velocity(map, tu, tv);
                const Colour t = sample(picture, tu, tv);
                const float dot = mx * std::fma(c[0], there[0], c[2]) + my * std::fma(c[1], there[1], c[3]);
                // (A texel the first pass left out would be no number: it is one of the sum's then, whatever it is.)
                if (!(t[3] >= alpha || dot > along) && t[3] == t[3]) continue;
                for (int n = 0; n < 4; ++n) sum[n] += t[n];
                count += 1;
            }
        }
        for (float& f : sum) f *= 1.0f / count;
        return cut(sum);
    }
    // Drawn into the tiles of `least` and more, or whole.
    void draw(const Image& picture, const Image& map, Image& out, const Marks* m = nullptr, const Sort* s = nullptr, int least = 0) const {
        for (int y = 0; y < out.h; ++y) {
            for (int x = 0; x < out.w; ++x) {
                if (m && m->level(static_cast<std::size_t>(y >> s->shift) * s->tiles[0] + static_cast<std::size_t>(x >> s->shift), s->number) < least) continue;
                out.at(x, y) = at(picture, map, x, y);
            }
        }
    }
};

struct Pair {
    const Image &picture, &map;
    std::uint32_t steps;
    float strength, stride;
    Pass first, second;
    Image whole;
    Pair(const Image& p, const Image& v, std::uint32_t n, float strong = 1.0f, float wide = 1.0f)
        : picture(p), map(v), steps(n), strength(strong), stride(wide), first(1, n, strong, wide), second(2, n, strong, wide), whole(p.w, p.h) {
        Image between(p.w, p.h);
        first.draw(picture, map, between);
        second.draw(between, map, whole);
    }
    Sort sorted(std::uint32_t number) const {
        const Blur b = blur_of(constants(1, steps, strength, stride).data());
        const Grid g = grid_of(static_cast<std::uint32_t>(picture.w), static_cast<std::uint32_t>(picture.h));
        CHECK(refusal(b, steps, g, static_cast<std::uint32_t>(map.w), static_cast<std::uint32_t>(map.h)) == nullptr);
        return sort_of(b, steps, g, static_cast<std::uint32_t>(map.w), static_cast<std::uint32_t>(map.h), number);
    }
    // How many pixels come out other than whole, by these tiles.
    int differ(const Sort& s, const Marks& m) const {
        Image between(picture.w, picture.h, {0x7e00, 0x7e00, 0x7e00, 0x7e00}), out = picture;  // (the picture's image is the target now)
        first.draw(picture, map, between, &m, &s, 1);
        second.draw(between, map, out, &m, &s, 2);
        int n = 0;
        for (std::size_t k = 0; k < out.t.size(); ++k) n += out.t[k] != whole.t[k];
        return n;
    }
};

void blur() {
    CHECK(half_of(1.0f) == 0x3c00 && half_of(-2.0f) == 0xc000 && half_of(65504.0f) == 0x7bff && half_of(1e9f) == 0x7bff && half_of(0.0f) == 0);
    for (std::uint32_t h = 0; h < 0x7c00; ++h) CHECK(half_of(half_value(static_cast<std::uint16_t>(h))) == h);
    CHECK(half_of(std::nextafter(1.0f, 2.0f)) == 0x3c00 && half_of(std::nextafter(1.0f, 0.0f)) == 0x3bff);

    std::uint64_t tiles = 0, first = 0, second = 0, runs = 0, everywhere = 0;
    int alone = 0, near = 0, short_reach = 0, high = 0, still_pixels = 0;
    std::uint32_t seed = 1, number = kFirstNumber;
    Marks m;  // one buffer for all of them, as in the game: older sorts' marks stay
    for (const auto& size : {std::array<int, 2>{1, 1}, {16, 16}, {33, 17}, {200, 120}, {333, 187}}) {
        const int w = size[0], h = size[1];
        for (const std::uint32_t steps : {1u, 2u}) {
            // (Three times the motions for the same limit: as at 3840x2160. Six times: next to the rule's end.)
            for (const auto& [strength, stride] :
                 {std::pair{1.0f, 1.0f}, std::pair{0.5f, 4.0f}, std::pair{1.9f, 2.0f}, std::pair{1.0f, 9.0f}, std::pair{3.0f, 1.0f}, std::pair{6.0f, 1.0f}}) {
                for (const auto& [mw, mh] : {std::pair{(w + 1) / 2, (h + 1) / 2}, std::pair{std::max(w * 3 / 8, 1), std::max(h * 3 / 8, 1)}, std::pair{w, h}}) {
                    for (const int shapes : {0, 1, 4}) {
                        const Image picture = noise(w, h, seed), map = velocities(mw, mh, shapes, 0.7f / strength, seed * 7);
                        ++seed;
                        const Pair pair(picture, map, steps, strength, stride);
                        const Sort s = pair.sorted(number);
                        const Counts before = m.counts;
                        sort(map, s, m);
                        CHECK(pair.differ(s, m) == 0);
                        // The counters are what the marks say.
                        const std::uint32_t all = s.tiles[0] * s.tiles[1];
                        std::uint32_t level[3] = {};
                        for (std::uint32_t t = 0; t < all; ++t) ++level[m.level(t, number)];
                        const Shares share = shares_of(before, m.counts, number, all);
                        CHECK(std::fabs(share.first * static_cast<float>(all) - static_cast<float>(level[1] + level[2])) < 0.5f);
                        CHECK(std::fabs(share.second * static_cast<float>(all) - static_cast<float>(level[2])) < 0.5f);
                        CHECK(shapes || !level[1]);
                        tiles += all;
                        first += level[1] + level[2];
                        second += level[2];
                        ++runs;
                        everywhere += level[2] == all;
                        // The controls: the tiles that move alone, or with only the ones next to them; the first pass's own
                        // reach instead of the second's; and a limit that leaves the sampler nothing.
                        Marks c;
                        sort(map, s, c, 0);
                        alone += pair.differ(s, c) > 0;
                        c = Marks{};
                        sort(map, s, c, 1);
                        near += pair.differ(s, c) > 0;
                        Sort less = s;
                        for (float& r : less.reach) r /= static_cast<float>(longer(steps));
                        c = Marks{};
                        sort(map, less, c);
                        short_reach += pair.differ(less, c) > 0;
                        number += 2;
                    }
                }
            }
        }
    }
    // One slow motion everywhere: still by the rule up to its part of the limit; from there on drawn, though the shader
    // leaves some of it still; and with the whole limit instead some is left out that it moves, as this sampler rounds, as
    // there is with three quarters of it where the motions are long for the limit.
    int fixed = 0;
    for (const float strength : {1.0f, 3.0f, 6.0f}) {
        const float speed = 0.152f * strength;
        for (const std::uint32_t steps : {1u, 2u}) {
            const float part = still_part(blur_of(constants(1, steps, strength).data()));
            for (int k = 5; k < 120; k += 3) {
                const float along = half_value(half_of(0.5f + static_cast<float>(k) / 100 * kLeast / speed));
                const float motion = (along * speed - speed / 2) / kLeast;  // of the limit
                const Image picture = noise(48, 48, seed++), map(24, 24, {half_of(along), half_of(0.5f), 0, 0});
                const Pair pair(picture, map, steps, strength);
                Sort s = pair.sorted(kFirstNumber);
                Marks c;
                sort(map, s, c);
                CHECK(pair.differ(s, c) == 0);
                CHECK(motion > part - 0.01f || c.counts.moving == 0);
                CHECK(motion < part + 0.01f || c.counts.moving == s.tiles[0] * s.tiles[1]);
                still_pixels += motion >= part + 0.01f && pair.whole.t == picture.t;
                s.still = kLeast;
                c = Marks{};
                sort(map, s, c);
                high += pair.differ(s, c) > 0;
                s.still = kStill * kLeast;
                c = Marks{};
                sort(map, s, c);
                fixed += pair.differ(s, c) > 0;
                CHECK(strength > 1.0f || pair.differ(s, c) == 0);
            }
        }
    }
    CHECK(still_pixels > 0 && fixed > 0);
    CHECK(tiles && second < first && first < tiles && second > tiles / 50);
    CHECK(alone > 0 && near > 0 && short_reach > 0 && high > 0);
    // A step that reads past the marks' room: every tile is the first pass's. (Texels of the map may be of any size.)
    {
        const Image picture = noise(400, 300, 5);
        Image map = velocities(200, 150, 0, 0.5f, 6);
        map.at(100, 70) = {half_of(19.0f), half_of(0.5f), 0, 0};
        const Pair pair(picture, map, 1);
        const Sort s = pair.sorted(number);
        sort(map, s, m);
        CHECK(m.counts.all == number && pair.differ(s, m) == 0);
        CHECK(m.level(0, number) == 1);
        number += 2;
        // And no number: likewise.
        map.at(100, 70) = {0x7e00, half_of(0.5f), 0, 0};
        const Sort odd = pair.sorted(number);
        const std::uint32_t moving = m.counts.moving;
        sort(map, odd, m);
        CHECK(m.counts.all == number && m.counts.moving > moving);
    }
    std::printf("motion tiles: %llu pairs exact; %.1f%% of their tiles drawn by the first pass, %.1f%% by the second; %llu wholly\n", static_cast<unsigned long long>(runs),
                100.0 * static_cast<double>(first) / static_cast<double>(tiles), 100.0 * static_cast<double>(second) / static_cast<double>(tiles),
                static_cast<unsigned long long>(everywhere));
    std::printf("motion tiles: controls caught: none around %d, one around %d, the first pass's reach %d, the whole limit %d, three quarters of it always %d\n", alone, near,
                short_reach, high, fixed);
}
}  // namespace

int main() {
    modes();
    rules();
    grid();
    pushed();
    marks();
    worth();
    texels();
    blur();
    if (g_failures) return 1;
    std::printf("motion tiles: ok\n");
    return 0;
}
