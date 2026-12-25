#pragma once

// The game's plain copy pass: a screen-space quad (ScreenSpaceQuadShader) whose
// pixel program writes a sample of its one image, as every colour output is
// written, and nothing else.
//
// The game holds that pixel program under thirteen names, word for word the
// same: PointSampleColor1, SampleColor1, EmissiveToGlowPS, ToneMap_NonePS and
// ToneMap_DownSample2x2PS in its post effects' bundle, and eight more in the
// executable. What differs lies on the game's side of a program, such as the
// slot it sets a sampler in. A pipeline of ours is found by its programs' words,
// so all of them share one for each state and kind of target, and that one goes
// by the name of whichever drew with it first. Which one does depends on the
// settings and on where a session begins: PointSampleColor1 without an upscaler;
// with one EmissiveToGlowPS, unless the session's first place has an ambient
// occlusion that keeps a history, which PointSampleColor1 copies from the first
// frame on.
//
// What looks for this pass - the glow by regions, the copies left undrawn -
// therefore asks for the program and not for a name. tests/copy_pass_test.cpp
// holds this against the game's bundles.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace copy_pass {

// A program's words as one number: the 64-bit FNV-1a of their bytes, each word's
// lowest first.
constexpr std::uint64_t code_of(const std::uint32_t* words, std::size_t n) {
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (std::size_t i = 0; i < n; ++i) {
        for (int byte = 0; byte < 4; ++byte) h = (h ^ ((words[i] >> (8 * byte)) & 0xff)) * 0x100000001b3ull;
    }
    return h;
}

constexpr const char* kVertexShader = "0b0acf50";  // ScreenSpaceQuadShader, the one program of its code
constexpr std::size_t kWords = 15;                 // the pixel program's
constexpr std::uint64_t kCode = 0xe16da7044fa72deaull;

// Whether a draw with the vertex program of this name and a pixel program of these words is that pass.
inline bool is(const std::string& vertex_shader, const std::vector<std::uint32_t>& pixel_words) {
    return pixel_words.size() == kWords && vertex_shader == kVertexShader && code_of(pixel_words.data(), kWords) == kCode;
}

}  // namespace copy_pass
