#pragma once

// The motion blur drawn only where something moves (BBHOST_MOTION_TILES;
// host/motion_tiles.cpp, render.cpp).
//
// The motion blur is two full-screen passes of one pixel shader, one behind the
// other. The first reads the picture B and writes C: a pixel that moves becomes
// the mean of itself and of texels on both sides of it, along its motion. The
// second does the same from C into A, with steps three or five times as long,
// which the first pass has filled in between. What moves the shader takes from a
// velocity map of half the picture's size.
//
// Why most pixels may be left out. The shader works out the pixel's motion from
// the map first. Under a constant's length the pixel is still, and what the
// shader writes is the picture's own texel: read at its middle, all four
// channels, cut to the half precision it has anyway. (At its middle as far as
// the filter can tell, which is so up to 3,900 texels across or down,
// full_write::filter_steady: above that both passes are drawn whole.) Both
// passes judge by the same map and the same constants, so a still pixel ends in
// A as it was in B.
// The renderer lets A and B exchange their images, which costs nothing, and
// draws the second pass, from C, only into the tiles with a pixel that moves;
// the first, from B into C, only into those and the tiles the second reads from.
// The rest of C keeps what an earlier frame left there: the blur's second pass
// is the only one that reads that image. (The renderer has seen several pairs
// drawn whole, and nothing else read, before it goes by tiles, and it goes on
// watching.)
//
// How they are left out. By a depth test: a compute pass marks the tiles
// (shaders/motion_tiles.comp), a pass without colours draws them into a depth
// image of the picture's size (shaders/motion_tiles_mask.vert) - 0 where neither
// pass has to draw, 1/2 where the first has to, 1 where both have to -, and the
// game's own triangle, with the game's own two shaders, is drawn at a depth
// between two of those. So every pixel drawn gets what it gets when the pass is
// drawn whole: a tile's own corners would give it coordinates a rounding apart.
//
// The rules here are all that is decided apart from the renderer:
// tests/motion_tiles_test.cpp checks them, the sort and the blur itself without
// the game, tests/motion_tiles_gpu_test.cpp the shaders.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace motion_tiles {

// BBHOST_MOTION_TILES: 1, the default, by tiles; 0 both passes drawn whole, as
// the game asks for them; compare by tiles, and each pass drawn whole as well,
// into images of its own, with the two results compared on the GPU (the exit
// report: none differs).
enum Mode : int { kWhole = 0, kTiles = 1, kCompare = 2 };
constexpr int kDefault = kTiles;
inline int mode_of(const char* value) {
    if (!value || !*value) return kDefault;
    if (std::strcmp(value, "compare") == 0 || std::strcmp(value, "2") == 0) return kCompare;
    return value[0] == '0' ? kWhole : kTiles;
}

// The blur's two pixel shaders behind the vertex shader that draws them, by the
// renderer's name for the pipeline: how many texels each reads on either side of
// a pixel, a step apart. 0: another pipeline.
inline std::uint32_t steps_of(const char* pipeline) {
    if (std::strcmp(pipeline, "7d668276+e0305cef") == 0) return 1;
    if (std::strcmp(pipeline, "7d668276+29e06868") == 0) return 2;
    return 0;
}
// How much longer the second pass's steps are than the first's: as many as the
// first pass has read texels for each of its own.
constexpr std::uint32_t longer(std::uint32_t steps) { return 2 * steps + 1; }

// The constants of a pass that decide which pixels move and how far it reads,
// words kFirst to kFirst + kWords of the shader's buffer (c186 to c188). A texel
// s of the velocity map is the motion s.xy * speed.xy + speed.zw - a pixel is
// blurred where |x| + |y| of it comes to `least` - and a step of s.xy * step.xy +
// step.zw through the picture, whose width and height are both 1 in it.
constexpr std::uint32_t kFirst = 744, kWords = 12;
struct Blur {
    float speed[4] = {}, step[4] = {};
    float least = 0;
};
inline Blur blur_of(const std::uint32_t* words) {
    Blur b;
    std::memcpy(b.speed, words, sizeof(b.speed));
    std::memcpy(b.step, words + 4, sizeof(b.step));
    std::memcpy(&b.least, words + 10, sizeof(b.least));
    return b;
}

// The second pass of a pair: what moves is the same for both, and its steps are
// the first's as many times as the shader needs.
inline bool follows(const Blur& first, const Blur& second, std::uint32_t steps) {
    if (std::memcmp(first.speed, second.speed, sizeof(first.speed)) != 0) return false;
    if (std::memcmp(&first.least, &second.least, sizeof(first.least)) != 0) return false;
    for (int k = 0; k < 4; ++k) {
        const float want = first.step[k] * static_cast<float>(longer(steps));
        if (!(std::fabs(second.step[k] - want) <= 1e-4f * std::fabs(want) + 1e-7f)) return false;
    }
    return true;
}

// A picture's tiles, the last column and row cut by its edge. Their side is the
// smallest power of two, from 16 pixels on, that makes them no more than
// kMostTiles.
constexpr std::uint32_t kLeastShift = 4;
constexpr std::uint32_t kMostTiles = 8192;
constexpr std::uint32_t kMostSize = 16384;
struct Grid {
    std::uint32_t width = 0, height = 0;
    std::uint32_t shift = 0;  // a tile's side is 1 << shift pixels
    std::uint32_t tiles_x = 0, tiles_y = 0;
    constexpr std::uint32_t tiles() const { return tiles_x * tiles_y; }
    constexpr std::uint32_t side() const { return 1u << shift; }
};
constexpr Grid grid_of(std::uint32_t width, std::uint32_t height) {
    Grid g;
    if (!width || !height || width > kMostSize || height > kMostSize) return g;  // no tiles
    g.width = width;
    g.height = height;
    for (g.shift = kLeastShift;; ++g.shift) {
        g.tiles_x = (width + g.side() - 1) >> g.shift;
        g.tiles_y = (height + g.side() - 1) >> g.shift;
        if (g.tiles() <= kMostTiles) return g;
    }
}

// A tile is still when every texel of the map that its pixels read gives less
// than a part of `least` (still_part). A pixel's motion is a mean of four texels',
// and the |x| + |y| of a mean is no more than the most of the four; what is left
// up to `least` is for the sampler, which rounds the mean. It keeps ten bits of it
// at least (a half float has eleven), so the motion is out by no more than
// (least + |speed.z| + |speed.w|) / 512. `least` is a length of some two pixels,
// and what the motions are measured by is not: the larger the picture, the more of
// `least` the rounding takes, an eighth at 1280x800 and a third at 3840x2160.
constexpr float kStill = 0.75f;       // that part at most,
constexpr float kStillLeast = 0.25f;  // and at least: with less of it pairs are drawn whole
constexpr float kRounding = 1.0f / 512;
constexpr float kSpare = 1.0f / 64;  // for the last bits of the shader's sums and the sort's, many times over
inline float still_part(const Blur& b) {
    return std::min(kStill, 1.0f - kSpare - (b.least + std::fabs(b.speed[2]) + std::fabs(b.speed[3])) * kRounding / b.least);
}
// The tiles around one that the marks may reach, on each side; a tile whose
// pixels read further has every tile drawn by the first pass.
constexpr std::uint32_t kMostAround = 8;

// Why a first pass with these constants is not drawn by tiles; nullptr: it may be.
inline const char* refusal(const Blur& b, std::uint32_t steps, const Grid& g, std::uint32_t map_w, std::uint32_t map_h) {
    if (!steps) return "another shader";
    if (!g.tiles()) return "the picture's size";
    if (!map_w || !map_h || map_w > g.width || map_h > g.height) return "the velocity map's size";
    for (int k = 0; k < 4; ++k) {
        if (!std::isfinite(b.speed[k]) || !std::isfinite(b.step[k])) return "constants that are no numbers";
    }
    if (!(b.least > 0.0f) || !std::isfinite(b.least)) return "every pixel moves";
    if (!(still_part(b) >= kStillLeast)) return "too fine a limit for the sampler";
    // The furthest texel likewise: at 512 pixels the rounding comes to one, and the sort adds that.
    const float far = static_cast<float>(steps * longer(steps));
    if (!(std::fabs(b.step[2]) * far * static_cast<float>(g.width) <= 512.0f && std::fabs(b.step[3]) * far * static_cast<float>(g.height) <= 512.0f)) {
        return "steps too long";
    }
    return nullptr;
}

// The buffer of the marks: four counters, then a word a tile. Nothing in it is
// ever cleared. Each sort has a number of its own, two above the last one's, and
// marks a tile by raising its word to that number - or to the number and 1 where
// a pixel of the tile moves. An older mark is a smaller word. The counters only
// grow: how many tiles were marked, and how many of those move; `all` is the
// number of the last sort in which a tile's pixels read too far for marks.
struct Counts {
    std::uint32_t marked, moving, all, unused;
};
constexpr std::uint64_t kBufferBytes = sizeof(Counts) + 4ull * kMostTiles;
constexpr std::uint32_t kFirstNumber = 2, kLastNumber = 0xfffffff0u;
constexpr std::uint32_t kMoves = 1;
// What a tile's word says after sort `number`: 0 nothing to draw, 1 the first
// pass, 2 both (shaders/motion_tiles_mask.vert has the same). The mask holds half
// of it, and the passes are drawn at the depths between.
constexpr std::uint32_t level_of(std::uint32_t mark, std::uint32_t all, std::uint32_t number) {
    return mark >= number ? 1 + (mark & kMoves) : all >= number ? 1 : 0;
}
constexpr float kFirstDepth = 0.25f, kSecondDepth = 0.75f;

// The sort's push constants (shaders/motion_tiles.comp).
struct Sort {
    float speed[4];
    float reach[4];  // of a texel s: the furthest its pixels read in the second pass, |s.xy * reach.xy + reach.zw| pixels
    std::uint32_t size[2];   // the picture's
    std::uint32_t texels[2];  // and the map's
    std::uint32_t tiles[2];
    float ratio[2];  // texels a pixel: divided here, because GPUs' divisions differ in their last bits
    float still;
    std::uint32_t shift;
    std::uint32_t number;
    std::uint32_t most;  // kMostAround
};
inline Sort sort_of(const Blur& first, std::uint32_t steps, const Grid& g, std::uint32_t map_w, std::uint32_t map_h, std::uint32_t number) {
    Sort s{};
    std::memcpy(s.speed, first.speed, sizeof(s.speed));
    const float far = static_cast<float>(steps * longer(steps));
    for (int k = 0; k < 4; ++k) s.reach[k] = first.step[k] * far * static_cast<float>(k & 1 ? g.height : g.width);
    s.size[0] = g.width;
    s.size[1] = g.height;
    s.texels[0] = map_w;
    s.texels[1] = map_h;
    s.tiles[0] = g.tiles_x;
    s.tiles[1] = g.tiles_y;
    for (int k = 0; k < 2; ++k) s.ratio[k] = static_cast<float>(s.texels[k]) / static_cast<float>(s.size[k]);
    s.still = still_part(first) * first.least;
    s.shift = g.shift;
    s.number = number;
    s.most = kMostAround;
    return s;
}
// The mask's (shaders/motion_tiles_mask.vert): six vertices a tile, every tile.
struct Mask {
    std::uint32_t size[2];
    std::uint32_t shift;
    std::uint32_t across;  // tiles_x
    std::uint32_t number;
};
constexpr std::uint32_t kTileVertices = 6;
constexpr Mask mask_of(const Grid& g, std::uint32_t number) { return {{g.width, g.height}, g.shift, g.tiles_x, number}; }

// The part of the picture each pass is drawn over, from the counters as two
// sorts behind each other left them.
struct Shares {
    float first = 1, second = 1;
    constexpr float mean() const { return (first + second) / 2; }
};
constexpr Shares shares_of(const Counts& before, const Counts& after, std::uint32_t number, std::uint32_t tiles) {
    if (!tiles) return {};
    const auto part = [tiles](std::uint32_t n) { return n >= tiles ? 1.0f : static_cast<float>(n) / static_cast<float>(tiles); };
    return {after.all == number ? 1.0f : part(after.marked - before.marked), part(after.moving - before.moving)};
}

// Whether a pair is worth its sort. The sort and the mask cost about a fifteenth
// of both passes drawn whole, so where almost everything moves - the camera
// turns - both are drawn whole, and only every kTry-th frame is sorted, to see
// whether that is over.
constexpr float kWorth = 0.85f;
constexpr std::uint32_t kTry = 8;
class Worth {
public:
    bool ask() {
        if (share_ <= kWorth || ++since_ >= kTry) {
            since_ = 0;
            return true;
        }
        return false;
    }
    void told(const Shares& s) { share_ = s.mean(); }

private:
    float share_ = 0;
    std::uint32_t since_ = 0;
};

// The three images of a pair, by their addresses. Pairs in the same three have to
// have been drawn whole, kPairs in a row and with nothing strange about them,
// before one goes by tiles.
struct Chain {
    std::uint64_t picture = 0, between = 0, target = 0;  // B, C, A
    constexpr bool operator==(const Chain&) const = default;
};
constexpr std::uint32_t kPairs = 8;
class Known {
public:
    bool is(const Chain& c) const { return pairs_ >= kPairs && c == chain_; }
    // A first pass from `picture` into `between`, whose second has not come yet: whether it goes into target().
    bool expects(std::uint64_t picture, std::uint64_t between) const { return is({picture, between, chain_.target}); }
    std::uint64_t target() const { return chain_.target; }
    void saw(const Chain& c) {
        if (c != chain_) forget();
        chain_ = c;
        if (pairs_ < kPairs) ++pairs_;
    }
    void forget() { pairs_ = 0; }

private:
    Chain chain_;
    std::uint32_t pairs_ = 0;
};

}  // namespace motion_tiles
