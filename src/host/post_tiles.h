#pragma once

// The sun shadow's blur drawn only where a shadow's edge is near
// (BBHOST_POST_TILES; host/post_tiles.cpp, render.cpp).
//
// The renderer draws the sun's shadow over the screen into an 8-bit image -
// the depth in red, green and blue, the shadow in alpha - and softens the alpha
// with GXScreenSpaceShadow_Blur: a weighted mean of 13 texels, from that image
// into a second one and, where the area's Blur Count is 2, back into the first.
// Most of the screen is wholly lit or wholly shaded; there the two passes put
// back what was in the image before them.
//
// Why those pixels may be left out. A pass copies its centre texel's colour,
// and its alpha is a mean whose weights are never negative and come to 1 at
// least (the centre's own). Where the 13 alphas are one value, the mean is that
// value to a few units in the last place, the shader's cut to half precision
// takes an eighth of a step of 255 at most, and the 8-bit image stores the
// value again. So a tile with one alpha in it and around it, twice the passes'
// reach on every side, holds its final texels already: the first pass leaves
// that alpha within the reach of the tile, and the second, which reads no
// further, writes it back.
//
// Where the Blur Count is 1 the blur ends in the second image. Its one pass is
// drawn by tiles over a copy of the image it reads: a tile with one alpha in it
// and once the reach around it would be written as that image has it.
//
// What is drawn. The second pass draws every tile of 8x8 pixels that has two
// alphas or more within twice the reach; the first every tile whose texels
// those read: the same ones and the tiles around them (the reach is a tile at
// most). The game's own pixel shader draws both. A compute pass sorts the tiles
// and writes the two draws' indirect arguments (shaders/post_tiles.comp), and a
// vertex shader of ours places them (shaders/post_tiles.vert). In the second
// image the tiles left out keep what an earlier frame left there: the game makes
// that image for this blur, and nothing but its second pass reads it (the debug
// menu's list of textures shows it, as "Shadow Buffer2"). A blur of one pass
// draws the tiles that have two alphas or more within the reach.
//
// The rules here are all that is decided apart from the renderer:
// tests/post_tiles_test.cpp checks them, the sort and the blur itself without
// the game, tests/post_tiles_gpu_test.cpp the two shaders.

#include <cmath>
#include <cstdint>
#include <cstring>

namespace post_tiles {

// BBHOST_POST_TILES: 1, the default, by tiles; 0 both passes drawn whole, as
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

constexpr std::uint32_t kTile = 8;               // a tile's side in pixels
constexpr std::uint32_t kBlock = 4;              // the sort looks at blocks of 4x4 texels
constexpr std::uint32_t kGroupTiles = 16;        // a workgroup of the sort takes 16x16 tiles
constexpr int kMostReach = 8;                    // the furthest texel a pass may read along an axis: a tile
constexpr std::uint32_t kMostTiles = 640 * 360;  // a list's room (5120x2880); a larger image is blurred whole
constexpr std::uint32_t kPasses = 2;              // of a blur whose second pass goes back, and the lists the sort makes
constexpr std::uint32_t kTileVertices = 6;       // two triangles

// A pass by tiles: the first or the second of two, or the only one. The last
// draws the second's list, sorted for its own reach alone.
enum Pass : int { kFirst = 0, kSecond = 1, kOnly = 2 };
constexpr std::uint32_t list_of(int pass) { return pass == kFirst ? 0 : 1; }

// The blur's constants as the game fills them (cbBlurParam, sub_12af4b0):
// {A, B, 0, 0}, where a depth d is -B / (A - d) from the eye, then for each of
// the 12 texels around the centre {dx, dy, weight, 0}, dx and dy in texture
// coordinates. With tiles on, the first vector's last word carries the Blur
// Count, which the game otherwise keeps to itself (graphics_patch.cpp).
constexpr std::uint32_t kBlurTexels = 12;
constexpr std::uint32_t kBlurWords = 4 + 4 * kBlurTexels;
struct Blur {
    int reach = 0;             // texels, along either axis; 0: not a blur the tiles are right for
    std::uint32_t passes = 0;  // the Blur Count; 0: not known
};
inline Blur blur_of(const std::uint32_t* words, std::uint32_t width, std::uint32_t height) {
    const auto value = [words](std::uint32_t k) {
        float f;
        std::memcpy(&f, words + k, sizeof(f));
        return f;
    };
    Blur b;
    b.passes = words[3];
    // The weights are numbers for every depth the image can hold (0 to 1): with
    // A above 1 no texel is infinitely far, and with B no odder than this no
    // square of a distance is 0 or infinite.
    const float a = value(0), scale = std::fabs(value(1));
    if (!(a >= 1.000001f && a <= 2.0f) || !(scale >= 1e-12f && scale <= 1.0f)) return b;
    int reach = 0;
    for (std::uint32_t n = 1; n <= kBlurTexels; ++n) {
        const float weight = value(4 * n + 2);
        if (!(weight >= 0.0f && weight <= 1.0f)) return b;
        // Each offset a whole number of texels, so that every read is the
        // middle of a texel, the same one from a tile as from the whole quad.
        const float off[2] = {value(4 * n) * static_cast<float>(width), value(4 * n + 1) * static_cast<float>(height)};
        for (const float o : off) {
            const float whole = std::floor(o + 0.5f);
            if (!(std::fabs(o - whole) <= 1.0f / 64) || !(std::fabs(whole) <= static_cast<float>(kMostReach))) return b;
            const int texels = static_cast<int>(std::fabs(whole));
            if (texels > reach) reach = texels;
        }
    }
    b.reach = reach;
    return b;
}

// An image's tiles - the last column and row cut by its edge - and the sort's
// workgroups over them.
struct Grid {
    std::uint32_t width = 0, height = 0;
    std::uint32_t tiles_x = 0, tiles_y = 0;
    std::uint32_t groups_x = 0, groups_y = 0;
    bool fits = false;  // a list has room for every tile
};
constexpr Grid grid_of(std::uint32_t width, std::uint32_t height) {
    Grid g;
    g.width = width;
    g.height = height;
    if (!width || !height || width > 16384 || height > 16384) return g;
    g.tiles_x = (width + kTile - 1) / kTile;
    g.tiles_y = (height + kTile - 1) / kTile;
    g.groups_x = (g.tiles_x + kGroupTiles - 1) / kGroupTiles;
    g.groups_y = (g.tiles_y + kGroupTiles - 1) / kGroupTiles;
    g.fits = g.tiles_x * g.tiles_y <= kMostTiles;
    return g;
}

// The blocks looked at on each side of a tile: the reach of all the blur's passes, rounded up.
constexpr std::uint32_t blocks_around(int reach, std::uint32_t passes = kPasses) {
    return (passes * static_cast<std::uint32_t>(reach) + kBlock - 1) / kBlock;
}

// The buffer the sort writes: the two passes' VkDrawIndirectCommands, then for
// each pass its list - the image's size, which the vertex shader places the
// tiles by, two unused words, and the tiles as x | y << 16.
constexpr std::uint32_t kCommandBytes = 16;
constexpr std::uint32_t kListHeaderBytes = 16;
constexpr std::uint64_t command_at(std::uint32_t pass) { return std::uint64_t{kCommandBytes} * pass; }
constexpr std::uint64_t list_at(std::uint32_t pass) {
    return std::uint64_t{kCommandBytes} * kPasses + pass * (kListHeaderBytes + 4ull * kMostTiles);
}
constexpr std::uint64_t kBufferBytes = list_at(kPasses);
// The two commands before the sort: no vertices, one instance.
constexpr std::uint32_t kNoTiles[4 * kPasses] = {0, 1, 0, 0, 0, 1, 0, 0};

// The sort's push constants (shaders/post_tiles.comp).
struct Sort {
    std::uint32_t width, height;
    std::uint32_t tiles_x, tiles_y;
    std::uint32_t lists[kPasses];  // each list's place in the buffer, in words
    std::uint32_t around;          // blocks_around
};
constexpr Sort sort_of(const Grid& g, int reach, std::uint32_t passes = kPasses) {
    return {g.width, g.height, g.tiles_x, g.tiles_y, {static_cast<std::uint32_t>(list_at(0) / 4), static_cast<std::uint32_t>(list_at(1) / 4)},
            blocks_around(reach, passes)};
}

}  // namespace post_tiles
