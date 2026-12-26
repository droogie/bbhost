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
// Where the 3D is drawn smaller than the picture and no upscaler brings it up, the copy does (render.cpp, stretch_samplers): a
// colour of the picture is four of the scene's then, weighed by a linear filter. The second draw samples the scene in the same
// way (Filtered below): through the copy's sampler, at its own texture coordinates, and makes the colour a 16-bit float as the
// copy's shader does, since it is no value of the scene's any more. The two draws' coordinates are the same numbers at the
// target's corners; between them they are worked out across two triangles in the one and across a single large one in the other,
// and may differ in their last digits. The filter takes a coordinate to 1/256 of a texel, the nearest one, so both find the same
// colour unless a pixel's is nearly half way between two such steps: full_write::filter_steady says for which sizes none is.
//
// Later in the frame the blurred picture is laid over the scene in two draws again: the first mixes the two in all four
// channels, the second writes the alpha alone, how far out of focus each pixel is, for what comes after. Here the work is in
// the first one's shader, which is one of dozens, and the second's comes down to one line: a scale times the pixel's depth
// and an offset. So the first does both. It is drawn at the second's place, with the second's line in its pixel shader in
// the place of its own alpha (with_alpha below). The depth and the two numbers come from the second draw's own descriptor
// set, bound beside the first's. The reasons are the ones above with the two draws changed about: the second reads each
// pixel's own texel of the depth, and what it computes is worked out and put out here by the same operations. (But for a
// depth that is not a number, with nothing in the digits a 16-bit float keeps: it comes out infinite. A depth buffer holds
// none.)
//
// The rewrite is checked by tests/merge_draws_test.cpp, and the two ways of drawing against each other on a device by
// tests/merge_draws_gpu_test.cpp.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace merge_draws {

// BBHOST_MERGE_DRAWS: 1, the default, made one; 0 both draws as the game asks for them; compare made one, and both drawn as
// well, into another image, with the two compared on the GPU (the exit report: none differs); copy and mix the scene's copy or
// the mix made one with the draw behind it, the other pair not (what each is worth).
enum Mode : int { kApart = 0, kMerged = 1, kCompare = 2, kCopyAlone = 3, kMixAlone = 4 };
constexpr int kDefault = kMerged;
inline int mode_of(const char* value) {
    if (!value || !*value) return kDefault;
    if (std::strcmp(value, "compare") == 0 || std::strcmp(value, "2") == 0) return kCompare;
    if (std::strcmp(value, "copy") == 0) return kCopyAlone;
    if (std::strcmp(value, "mix") == 0) return kMixAlone;
    return value[0] == '0' ? kApart : kMerged;
}
inline const char* mode_name(int mode) {
    static constexpr const char* kNames[] = {"0", "1", "compare", "copy", "mix"};
    return mode >= 0 && mode < 5 ? kNames[mode] : "?";
}

// The fragment stage `spirv`, whose one output is a vec4 at location 0, given the colour of a copy: r, g and b become
// max(0, texel) of an image of its own whose texels do not reach the alpha, fetched at the pixel's place; the alpha stays
// what it was, rounded to a 16-bit float for good before it is put out (merge_draws.cpp, Addition::halved). `set` and
// `binding` name that image, which the draw then binds the copy's source to. `aside`: a control, one texel to the right
// (BBHOST_MERGE_DRAWS_MUTANT).
// False, the module untouched and `why` set, where it cannot be shown to be so: a pixel it may leave out, an output not
// written once on every path, another one, no such image, an instruction it does not know.
// With `filtered` the colour is max(0, a sample of that image) at the coordinates the stage is given in x and y of the vec4 at
// location 0, through the sampler the image alone is sampled with, which the draw then binds the copy's own to (`set` and
// `binding` there name it); made a 16-bit float as the stage makes its others: by the device's conversion, or cut by the
// specialization constant `wide_spec`. False too where the image has no sampler to itself, or there are no such coordinates.
struct Filtered {
    std::uint32_t wide_spec = 0;
    std::uint32_t set = 0, binding = 0;
};
bool with_copy(std::vector<std::uint32_t>& spirv, std::uint32_t& set, std::uint32_t& binding, std::string* why = nullptr, bool aside = false,
               Filtered* filtered = nullptr);

// Where the second draw's descriptor set has what its alpha comes from: the depth, a sampled image, and a uniform block with
// four floats at byte `offset`: the scale, the offset, and the depth's width and height over the target's (1 and 1, or the 3D
// is drawn smaller). `device_halves`: that draw's stage puts a pair of 16-bit floats out by the device's own conversion
// (gcn/half.h native_half_rtz), not by the lift's arithmetic.
struct AlphaFrom {
    std::uint32_t set = 0, image = 0, block = 0, offset = 0;
    bool device_halves = false;
};
// The fragment stage `spirv`, whose one output is a vec4 at location 0, given another alpha: the scale times the depth's
// texel at the pixel's own place and the offset, one fused multiply-add, made a 16-bit float as the second draw's stage does
// it: by the device's conversion, or cut by the specialization constant `wide_spec`. Every stage with such an output has the
// one or the other. Its colour stays what it was. `aside`: a control, the depth one texel to the right.
// False, the module untouched and `why` set, where it cannot be shown to be so: as with_copy, the set is one it uses, it
// makes its halves in the other way, or its own alpha is one a driver may have rounded together with its blue.
bool with_alpha(std::vector<std::uint32_t>& spirv, const AlphaFrom& from, std::uint32_t wide_spec, std::string* why = nullptr, bool aside = false);

}  // namespace merge_draws
