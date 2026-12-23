#pragma once

// Two draws over the whole screen made one (BBHOST_MERGE_DRAWS; host/merge_draws.cpp, render.cpp).
//
// The game's depth of field works on a picture with the scene's colour in its first three channels and, in its alpha, how
// far out of focus each pixel is. It makes that picture in two draws: the first copies the scene into all four channels,
// the second writes the alpha alone, over every pixel. A pixel's colour is written, and then every pixel is visited again
// for one channel, which costs a GPU nearly as much as the first time.
//
// The second draw can do both. Its pixel shader gets the copy's colour beside its own alpha (with_copy below): the scene's
// texel at the pixel's own place, fetched, at least 0 as the copy's shader makes it. Nothing else of it changes, and its
// draw then writes four channels instead of one. The copy is not drawn.
//
// Why the picture is the same to the bit:
//   - The copy reads each pixel's own texel, through a nearest filter (full_write::texel_exact proves it for the draw):
//     what a fetch at that place gives.
//   - It stores max(0, texel), as this does. The scene's formats (11_11_10F, RGBA16F) hold no value that the picture's
//     RGBA16F does not, so nothing is rounded.
//   - What the copy leaves in the alpha is written over by the second draw, in every pixel (full_write.h), and that
//     draw's own colour never reaches the picture: its write mask leaves it out.
//   - Nothing comes between the two. The recorder keeps the copy's call back until something is recorded after it
//     (DrawCmds::draw_held) and leaves it out only for the second draw itself.
// An image the second shader reads for its colour alone is free: the scene is bound in its place, so its descriptors keep
// their shape. (The game's shader has one, read under a flag of its constants, and its colour goes nowhere either way.)
//
// The rewrite is checked by tests/merge_draws_test.cpp, and the two ways of drawing against each other on a device by
// tests/merge_draws_gpu_test.cpp.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace merge_draws {

// BBHOST_MERGE_DRAWS: 0 both draws as the game asks for them; 1 made one; compare made one, and both drawn as well, into
// another image, with the two compared on the GPU (the exit report: none differs).
enum Mode : int { kApart = 0, kMerged = 1, kCompare = 2 };
constexpr int kDefault = kApart;
inline int mode_of(const char* value) {
    if (!value || !*value) return kDefault;
    if (std::strcmp(value, "compare") == 0 || std::strcmp(value, "2") == 0) return kCompare;
    return value[0] == '0' ? kApart : kMerged;
}

// The fragment stage `spirv`, whose one output is a vec4 at location 0, given the colour of a copy: r, g and b become
// max(0, texel) of an image of its own whose texels do not reach the alpha, fetched at the pixel's place; the alpha stays
// what it was. `set` and `binding` name that image, which the draw then binds the copy's source to. `aside`: a control,
// one texel to the right (BBHOST_MERGE_DRAWS_MUTANT).
// False, the module untouched and `why` set, where it cannot be shown to be so: a pixel it may leave out, an output not
// written once on every path, another one, no such image, an instruction it does not know.
bool with_copy(std::vector<std::uint32_t>& spirv, std::uint32_t& set, std::uint32_t& binding, std::string* why = nullptr, bool aside = false);

}  // namespace merge_draws
