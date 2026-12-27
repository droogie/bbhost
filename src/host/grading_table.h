#pragma once

// The colour grading's table in a format that a GPU filters fast
// (BBHOST_GRADING_TABLE; host/grading_table.cpp, gpu.cpp, render.cpp).
//
// The last pass over the scene before the HUD looks each pixel's colour up in a
// table of 16x16x16 colours and mixes the eight around it. In the game's files
// an area's table is a small picture of 8-bit colours (map/mXX/mXX_cgrading.tpf,
// 16x256). Each frame a compute program copies the one the area asks for into
// the 3D texture the pass reads, made once in the post-effect setup (0x25d38f8),
// and that one holds a colour as four 32-bit floats: sixteen bytes a texel, eight
// texels a pixel, in the format GPUs take longest to filter.
//
// So the same program is run a second time, into a 3D texture of 16-bit
// fractions, and the pass reads that one. The colours in it are the same:
//   - What the program writes is a texel of an 8-bit image as a fetch gives it:
//     k / 255, for a whole k. In 16 bits that is 257 k / 65535, the same number.
//   - The pass mixes the same eight colours by the same weights. How a GPU rounds
//     inside its filter may depend on the format, and the result is stored in 8
//     bits; so a pixel whose colour lies on the edge between two of those can
//     come out as its neighbour, and no pixel further off than that. (A Steam
//     Deck: 10 of 13.6 billion; an RTX 4070, whose filter goes over 32-bit
//     floats in another way: one in 217. A table of 8-bit fractions holds the
//     colours too and is no faster on the Deck, but 263,459 of as many moved
//     with it: the filter rounds what it mixes to fewer digits.)
// Everything else keeps the game's table: two areas' tables blended, as the game
// does while the light of one goes over into the next's; a table of a mod's in
// another format; an edited program.
//
// tests/grading_table_test.cpp holds the rules against the game's programs;
// BBHOST_GRADING_TABLE=compare draws every pass both ways and counts the pixels.

#include "host/copy_pass.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace grading_table {

// BBHOST_GRADING_TABLE: 1 the small table; 0 the game's alone; compare the small one, and the pass drawn with the game's as
// well, into another image, with the two compared on the GPU.
enum Mode : int { kGame = 0, kSmall = 1, kCompare = 2 };
constexpr int kDefault = kSmall;
inline int mode_of(const char* value) {
    if (!value || !*value) return kDefault;
    if (std::strncmp(value, "compare", 7) == 0 || std::strcmp(value, "2") == 0) return kCompare;
    return value[0] == '0' ? kGame : kSmall;
}
inline const char* mode_name(int mode) { return mode == kCompare ? "compare" : mode == kSmall ? "1" : "0"; }

constexpr std::uint32_t kSize = 16;  // colours each way
// The pass: ScreenSpaceQuadShader and ColorGrading.ppo, each the only program of its code (tests/copy_pass_test.cpp).
constexpr const char* kPass = "0b0acf50+ed4c7668";

// The program that copies an area's table (LutCopy2DTo3DCs.cpo), known by its code: texel (x, 16 z + y) of its one image to
// (x, y, z) of its one storage image, for every x and y below 16 and z its group's number.
constexpr std::size_t kCopyWords = 23;
constexpr std::uint64_t kCopyCode = 0x74fcaa4b04677238ull;
inline bool is_copy(const std::vector<std::uint32_t>& words) {
    return words.size() == kCopyWords && copy_pass::code_of(words.data(), kCopyWords) == kCopyCode;
}
// Whether a dispatch of it writes the whole table: a group a layer.
inline bool writes_whole(const std::uint32_t (&groups)[3]) { return groups[0] >= 1 && groups[1] >= 1 && groups[2] >= kSize; }

// The table by its T#: 3D, 16x16x16, 32_32_32_32 float. Nothing else the game draws with has that shape.
inline bool is_table(const std::uint32_t* t) {
    return (t[3] >> 28) == 10 && (t[2] & 0x3fff) == kSize - 1 && ((t[2] >> 14) & 0x3fff) == kSize - 1 && (t[4] & 0x1fff) == kSize - 1 &&
           ((t[1] >> 20) & 0x3f) == 14 && ((t[1] >> 26) & 0xf) == 7;
}
// ... with its channels in their own places, X Y Z W: in the small table they lie as in memory.
inline bool channels_in_place(const std::uint32_t* t) { return (t[3] & 0xfff) == 0xfac; }
// An image of 8-bit fractions, by its T#: 8_8_8_8 unorm.
inline bool is_eight_bit(const std::uint32_t* t) { return ((t[1] >> 20) & 0x3f) == 10 && ((t[1] >> 26) & 0xf) == 0; }

// What the small table holds: the colours of the game's table at an address, from the second run of the copy up to the pass
// that reads them. In the order of the command stream.
class Held {
public:
    // The table at `at` has been written: by the copy, which ran a second time into the small one (`twice`), or otherwise.
    void written(std::uint64_t at, bool twice) { at_ = twice ? at : 0; }
    // The pass reads the table at `at`: whether the small one holds its colours. Good for one pass, as the game copies for
    // each: a pass without a copy before it reads the game's.
    bool take(std::uint64_t at) { return at && std::exchange(at_, 0) == at; }

private:
    std::uint64_t at_ = 0;  // 0: none
};

}  // namespace grading_table
