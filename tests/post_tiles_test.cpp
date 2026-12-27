// The sun shadow's blur by tiles (host/post_tiles.h), without the game or a
// GPU: which of its constants the tiles are right for, an image's tiles at sizes
// 8 does not divide, the buffer's places, where a tile's corners land - and the
// claim itself: both passes drawn by the tiles the sort picks, over a second
// image full of other texels, leave the first image as both drawn whole do; and
// one pass drawn by its tiles, over a copy of what it reads, leaves what it does
// drawn whole. Then the same with sorts that look less far, which must be caught.
#include "post_tiles_reference.h"

#include <cstdio>
#include <limits>

using namespace post_tiles;
using namespace post_tiles_test;

namespace {
int g_failures = 0;
#define CHECK(x)                                                       \
    do {                                                               \
        if (!(x)) {                                                    \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            ++g_failures;                                              \
        }                                                              \
    } while (0)

void modes() {
    CHECK(kDefault == kTiles);
    CHECK(mode_of(nullptr) == kDefault);
    CHECK(mode_of("") == kDefault);
    CHECK(mode_of("0") == kWhole);
    CHECK(mode_of("1") == kTiles);
    CHECK(mode_of("compare") == kCompare);
    CHECK(mode_of("2") == kCompare);
}

constexpr int kSizes[][2] = {{1280, 800}, {1366, 768}, {1600, 900}, {1920, 1080}, {2560, 1600}, {3440, 1440}, {3840, 2160}, {5120, 2160},
                             {5120, 2880}, {960, 600}, {852, 480}, {640, 360}, {1130, 636}, {8, 8}, {9, 8}, {1, 1}, {7, 129}};

void reach() {
    for (const auto& s : kSizes) {
        const auto w = static_cast<std::uint32_t>(s[0]), h = static_cast<std::uint32_t>(s[1]);
        for (int radius = 1; radius <= 4; ++radius) {
            const auto c = constants(static_cast<float>(radius), 2, s[0], s[1]);
            const Blur b = blur_of(c.data(), w, h);
            CHECK(b.reach == 2 * radius);
            CHECK(b.passes == 2);
        }
        CHECK(blur_of(constants(5, 2, s[0], s[1]).data(), w, h).reach == 0);     // further than a tile
        CHECK(blur_of(constants(0, 2, s[0], s[1]).data(), w, h).reach == 0);     // no blur at all
        CHECK(blur_of(constants(2.5f, 1, s[0], s[1]).data(), w, h).reach == 0);  // between two texels
        CHECK(blur_of(constants(2.5f, 1, s[0], s[1]).data(), w, h).passes == 1);
    }
    // Another image's size in the constants: the texels are not this one's.
    CHECK(blur_of(constants(2, 2, 1280, 800).data(), 1366, 768).reach == 0);
    // Constants no weight is a number with, or weights that are not a mean's.
    const auto with = [](std::uint32_t at, float v) {
        auto c = constants(2, 2, 1920, 1080);
        std::memcpy(&c[at], &v, 4);
        return blur_of(c.data(), 1920, 1080).reach;
    };
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    CHECK(with(3, 0.0f) == 4);
    for (const float a : {1.0f, 0.5f, -1.0f, 3.0f, nan, inf}) CHECK(with(0, a) == 0);
    for (const float b : {0.0f, 1e-20f, 2.0f, nan, inf}) CHECK(with(1, b) == 0);
    for (std::uint32_t n = 1; n <= kBlurTexels; ++n) {
        for (const float o : {nan, inf, 1.0f, 1.5f / 1920}) CHECK(with(4 * n, o) == 0);
        for (const float o : {nan, inf, -1.0f, 1.5f / 1080}) CHECK(with(4 * n + 1, o) == 0);
        for (const float v : {nan, inf, -0.01f, 1.5f}) CHECK(with(4 * n + 2, v) == 0);
        CHECK(with(4 * n + 2, 0.0f) == 4);
        CHECK(with(4 * n + 3, nan) == 4);  // (the shader reads no fourth word of a texel)
    }
    // The passes' reach in blocks of four texels, never short of it.
    for (int r = 1; r <= kMostReach; ++r) {
        for (std::uint32_t passes = 1; passes <= kPasses; ++passes) {
            const std::uint32_t texels = passes * static_cast<std::uint32_t>(r);
            CHECK(blocks_around(r, passes) * kBlock >= texels);
            CHECK(blocks_around(r, passes) * kBlock < texels + kBlock);
        }
        CHECK(blocks_around(r) == blocks_around(r, 2));
    }
    CHECK(blocks_around(kMostReach) == 4);  // what the shader has room for
    // The lists: a blur's only pass draws the second's.
    CHECK(list_of(kFirst) == 0 && list_of(kSecond) == 1 && list_of(kOnly) == 1);
}

void grid() {
    CHECK(grid_of(1366, 768).tiles_x == 171 && grid_of(1366, 768).tiles_y == 96);
    CHECK(grid_of(1366, 768).groups_x == 11 && grid_of(1366, 768).groups_y == 6);
    CHECK(grid_of(3440, 1440).tiles_x == 430 && grid_of(3440, 1440).tiles_y == 180);
    CHECK(grid_of(3440, 1440).groups_x == 27 && grid_of(3440, 1440).groups_y == 12);
    CHECK(grid_of(1, 1).tiles_x == 1 && grid_of(1, 1).groups_y == 1);
    CHECK(!grid_of(0, 1080).fits && !grid_of(1920, 0).fits && !grid_of(20000, 8).fits);
    CHECK(grid_of(5120, 2880).fits && !grid_of(5121, 2880).fits && !grid_of(7680, 4320).fits);
    for (const auto& s : kSizes) {
        const Grid g = grid_of(static_cast<std::uint32_t>(s[0]), static_cast<std::uint32_t>(s[1]));
        CHECK(g.fits);
        // Every pixel in a tile, no tile without one, every tile in a workgroup.
        CHECK(g.tiles_x * kTile >= g.width && (g.tiles_x - 1) * kTile < g.width);
        CHECK(g.tiles_y * kTile >= g.height && (g.tiles_y - 1) * kTile < g.height);
        CHECK(g.groups_x * kGroupTiles >= g.tiles_x && (g.groups_x - 1) * kGroupTiles < g.tiles_x);
        CHECK(g.groups_y * kGroupTiles >= g.tiles_y && (g.groups_y - 1) * kGroupTiles < g.tiles_y);
        // Every tile in both lists: they do not run into each other or past the
        // buffer, and the vertices of all of them are a count a draw takes.
        const std::uint64_t all = std::uint64_t{g.tiles_x} * g.tiles_y;
        for (std::uint32_t p = 0; p < kPasses; ++p) {
            CHECK(list_at(p) + kListHeaderBytes + 4 * all <= (p + 1 < kPasses ? list_at(p + 1) : kBufferBytes));
            CHECK(command_at(p) + kCommandBytes <= list_at(0));
            CHECK(list_at(p) % 16 == 0);
        }
        CHECK(all * kTileVertices <= std::numeric_limits<std::uint32_t>::max());
        const Sort push = sort_of(g, 4);
        CHECK(push.lists[0] * 4ull == list_at(0) && push.lists[1] * 4ull == list_at(1) && push.around == 2);
        CHECK(sort_of(g, 4, 1).around == 1 && sort_of(g, 5, 1).around == 2 && sort_of(g, 4, 1).lists[1] == push.lists[1]);
        CHECK(sizeof(push) == 28);
    }
    // No tiles: the commands before the sort draw nothing.
    for (std::uint32_t p = 0; p < kPasses; ++p) {
        const std::uint32_t* c = kNoTiles + command_at(p) / 4;
        CHECK(c[0] == 0 && c[1] == 1 && c[2] == 0 && c[3] == 0);
    }
}

// Where shaders/post_tiles.vert puts a tile's corner on the screen: at the
// pixel's own corner, well inside the 1/256 of a pixel a rasterizer snaps to,
// the last column's and row's at the image's edge.
void corners() {
    for (const auto& s : kSizes) {
        const Grid g = grid_of(static_cast<std::uint32_t>(s[0]), static_cast<std::uint32_t>(s[1]));
        for (int axis = 0; axis < 2; ++axis) {
            const std::uint32_t size = axis ? g.height : g.width, tiles = axis ? g.tiles_y : g.tiles_x;
            std::uint32_t last = 0;
            for (std::uint32_t t = 0; t < tiles; ++t) {
                for (std::uint32_t c = 0; c < 2; ++c) {
                    const std::uint32_t p = std::min((t + c) * kTile, size);
                    const float uv = static_cast<float>(p) / static_cast<float>(size);
                    // The viewport as the draw has it: x from 0 over the width, y from the height up.
                    const float ndc = axis ? 1.0f - 2.0f * uv : 2.0f * uv - 1.0f;
                    const float extent = axis ? -static_cast<float>(size) : static_cast<float>(size), from = axis ? static_cast<float>(size) : 0.0f;
                    const float window = extent / 2 * ndc + (from + extent / 2);
                    CHECK(std::fabs(window - static_cast<float>(p)) < 1.0f / 1024);
                    CHECK(c || p == last);
                    last = p;
                }
            }
            CHECK(last == size);
        }
    }
}

// A value written to an 8-bit channel by a shader that cuts it to half
// precision first, as the game's do.
std::uint8_t store(float v) {
    if (!(v > 0.0f)) return 0;
    int e = 0;
    const float m = std::frexp(std::min(v, 1.0f), &e);  // 11 bits of the mantissa kept
    const float half = std::ldexp(std::floor(m * 2048.0f), e - 11);
    return static_cast<std::uint8_t>(half * 255.0f + 0.5f);
}
Texel blurred(const Image& from, int x, int y, const std::uint32_t* words) {
    const auto c = [words](std::uint32_t k) {
        float f;
        std::memcpy(&f, words + k, 4);
        return f;
    };
    const auto distance = [&](const Texel& t) {
        const float d = static_cast<float>(t[2]) / 255.0f + static_cast<float>(t[1]) / 65025.0f + static_cast<float>(t[0]) / 16581375.0f;
        return -c(1) / (c(0) - d);
    };
    const Texel& centre = from.edge(x, y);
    const float z = distance(centre);
    float sum = static_cast<float>(centre[3]) / 255.0f, weights = 1.0f;
    for (std::uint32_t n = 1; n <= kBlurTexels; ++n) {
        const int dx = static_cast<int>(std::floor(c(4 * n) * static_cast<float>(from.w) + 0.5f));
        const int dy = static_cast<int>(std::floor(c(4 * n + 1) * static_cast<float>(from.h) + 0.5f));
        const Texel& t = from.edge(x + dx, y + dy);
        const float off = (distance(t) - z) / z;
        const float w = c(4 * n + 2) * std::exp(-100.0f * off * off);
        sum += static_cast<float>(t[3]) / 255.0f * w;
        weights += w;
    }
    return {store(static_cast<float>(centre[0]) / 255.0f), store(static_cast<float>(centre[1]) / 255.0f), store(static_cast<float>(centre[2]) / 255.0f),
            store(sum / weights)};
}
void pass(const Image& from, Image& to, const std::uint32_t* words, const std::vector<std::uint8_t>* drawn) {
    const int tiles_x = static_cast<int>(grid_of(static_cast<std::uint32_t>(from.w), static_cast<std::uint32_t>(from.h)).tiles_x);
    for (int y = 0; y < from.h; ++y) {
        for (int x = 0; x < from.w; ++x) {
            if (drawn && !(*drawn)[static_cast<std::size_t>(y / 8) * tiles_x + x / 8]) continue;
            to.at(x, y) = blurred(from, x, y, words);
        }
    }
}

// Both passes drawn whole, once an image; then by tiles, over a second image
// full of other texels: how many texels of the first come out different. And the
// first pass alone, whole and by tiles over a copy of the image: how many of the
// second.
struct Blurred {
    const Image& a;
    std::array<std::uint32_t, kBlurWords> c;
    Image whole, once;
    Blurred(const Image& image, int radius) : a(image), c(constants(static_cast<float>(radius), 2, image.w, image.h)), whole(image), once(a.w, a.h) {
        pass(whole, once, c.data(), nullptr);
        pass(once, whole, c.data(), nullptr);
    }
    int differ_once(const Tiles& tiles) const {
        Image by_tiles = a;
        pass(a, by_tiles, c.data(), &tiles.drawn[list_of(kOnly)]);
        int n = 0;
        for (std::size_t k = 0; k < once.t.size(); ++k) n += once.t[k] != by_tiles.t[k];
        return n;
    }
    int differ(const Tiles& tiles) const {
        Image by_tiles = a, stale(a.w, a.h);
        std::mt19937 r(7);
        for (Texel& t : stale.t) {
            const std::uint32_t v = static_cast<std::uint32_t>(r());
            std::memcpy(t.data(), &v, 4);
        }
        pass(by_tiles, stale, c.data(), &tiles.drawn[0]);
        pass(stale, by_tiles, c.data(), &tiles.drawn[1]);
        int n = 0;
        for (std::size_t k = 0; k < whole.t.size(); ++k) n += whole.t[k] != by_tiles.t[k];
        return n;
    }
};

void blur() {
    // One alpha: nothing to draw, and the image is what both passes would leave.
    for (int v = 0; v < 256; ++v) {
        Image flat(24, 17, {static_cast<std::uint8_t>(v * 7), static_cast<std::uint8_t>(v % 255), 254, static_cast<std::uint8_t>(v)});
        flat.at(5, 5)[2] = 3;  // (two depths: the weights differ, the mean does not)
        const Tiles t = sort(flat, blocks_around(4));
        CHECK(t.count(0) == 0 && t.count(1) == 0);
        CHECK(Blurred(flat, 2).differ(t) == 0);
        CHECK(Blurred(flat, 2).differ_once(sort(flat, blocks_around(4, 1))) == 0);
    }
    // Two alphas everywhere: every tile in both passes.
    Image check(133, 71);
    for (int y = 0; y < check.h; ++y) {
        for (int x = 0; x < check.w; ++x) check.at(x, y) = {0, 0, 252, static_cast<std::uint8_t>((x + y) & 1 ? 255 : 0)};
    }
    const Tiles every = sort(check, blocks_around(4));
    CHECK(every.count(0) == every.drawn[0].size() && every.count(1) == every.drawn[1].size());
    // One texel of another alpha at each place of a tile and at the image's
    // corners, then images with shapes, at sizes 8 divides and does not.
    std::uint64_t left_out = 0, left_out_once = 0;
    int short_caught[3] = {}, narrow_caught = 0, once_caught[2] = {};
    std::uint32_t seed = 1;
    const auto check_image = [&](const Image& a, int radius) {
        const Tiles t = sort(a, blocks_around(2 * radius));
        const Blurred whole(a, radius);
        CHECK(whole.differ(t) == 0);
        left_out += t.drawn[1].size() - t.count(1);
        for (std::size_t k = 0; k < t.drawn[1].size(); ++k) CHECK(!t.drawn[1][k] || t.drawn[0][k]);  // the first draws what the second does
        // The controls: a sort that looks once the reach, or a block, or not at
        // all around a tile; and a first pass that draws the second's tiles alone.
        const std::uint32_t less[3] = {(2 * static_cast<std::uint32_t>(radius) + 3) / 4, 1, 0};
        for (int k = 0; k < 3; ++k) {
            if (less[k] < blocks_around(2 * radius)) short_caught[k] += whole.differ(sort(a, less[k])) > 0;
        }
        Tiles narrow = t;
        narrow.drawn[0] = t.drawn[1];
        narrow_caught += whole.differ(narrow) > 0;
        // One pass: the tiles within its own reach, which are among the two passes'; and sorts that look less far.
        const Tiles o = sort(a, blocks_around(2 * radius, 1));
        CHECK(whole.differ_once(o) == 0);
        left_out_once += o.drawn[1].size() - o.count(1);
        CHECK(o.count(1) <= t.count(1));
        if (blocks_around(2 * radius, 1) > 1) once_caught[0] += whole.differ_once(sort(a, 1)) > 0;
        once_caught[1] += whole.differ_once(sort(a, 0)) > 0;
    };
    for (int at = 0; at < 64; at += 3) {
        Image a(61, 45, {9, 100, 253, 255});
        a.at(24 + at % 8, 16 + at / 8)[3] = 0;
        check_image(a, 1 + at % 4);
    }
    for (int corner = 0; corner < 4; ++corner) {
        Image a(67, 43, {200, 3, 251, 40});
        a.at(corner & 1 ? a.w - 1 : 0, corner & 2 ? a.h - 1 : 0)[3] = 41;
        check_image(a, 4);
    }
    for (const auto& s : {std::array<int, 2>{1, 1}, {8, 8}, {7, 5}, {9, 17}, {129, 65}, {128, 128}, {333, 187}, {271, 304}}) {
        for (int radius = 1; radius <= 4; ++radius) {
            for (const int shapes : {1, 4, 12}) check_image(shadows(s[0], s[1], shapes, seed++), radius);
        }
    }
    CHECK(left_out > 20000 && left_out_once > left_out);
    CHECK(short_caught[1] > 0 && short_caught[2] > 0 && short_caught[0] > 0);
    CHECK(narrow_caught > 0);
    CHECK(once_caught[0] > 0 && once_caught[1] > 0);
    // A screen, once.
    {
        const Image a = shadows(1366, 768, 6, 99);
        const Tiles t = sort(a, blocks_around(6));
        const Tiles o = sort(a, blocks_around(6, 1));
        CHECK(t.count(1) > 0 && t.count(0) < t.drawn[0].size());
        const Blurred whole(a, 3);
        CHECK(whole.differ(t) == 0);
        CHECK(whole.differ_once(o) == 0);
        std::printf("post tiles: 1366x768 with 6 shapes: %u and %u of %zu tiles drawn, and %u by one pass\n", t.count(0), t.count(1), t.drawn[0].size(),
                    o.count(1));
    }
    std::printf("post tiles: controls caught: once the reach %d, a block %d, none around %d; the first pass no wider %d; of one pass a block %d, none "
                "around %d\n",
                short_caught[0], short_caught[1], short_caught[2], narrow_caught, once_caught[0], once_caught[1]);
}
}  // namespace

int main() {
    modes();
    reach();
    grid();
    corners();
    blur();
    if (g_failures) return 1;
    std::printf("post tiles: ok\n");
    return 0;
}
