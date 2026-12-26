// The velocity vertex shaders of the game's cloth (GXFlver's *_Cloth_Velo*, their
// matrices in constant buffer 6) by their GX names: sixteen names for four programs.
// A lifted stage is found by its program's words, whichever name drew with it first,
// so the list holds every name of the four: with one left out, that name's draws and
// its siblings' would share a module that only some of them bind the inputs of
// (translation_cache.cpp velo_cloth_prev, render.cpp velo_cloth_twin_locked).
// tests/copy_pass_test.cpp holds it against the game's bundle.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string_view>

namespace velo_cloth {
constexpr std::string_view kVertexShaders[] = {
    "095e6d2b", "1be9c3dd", "1eca71f5", "551aa62f", "6242b6f6", "6a86aaf9", "be79c622", "f11aa82f",   // on one bone
    "2b6c1d92", "40c7002a", "5bfbf07a", "7b29bebe", "80482b7f", "8bc6ea32", "e247297f", "e8a0fce6"};  // skinned

// Asked for every draw: the eight characters as one number.
constexpr std::uint64_t number(std::string_view v) {
    std::uint64_t n = 0;
    for (std::size_t i = 0; i < 8; ++i) n |= static_cast<std::uint64_t>(static_cast<unsigned char>(v[i])) << 8 * i;
    return n;
}
constexpr auto kNumbers = [] {
    std::array<std::uint64_t, std::size(kVertexShaders)> all{};
    for (std::size_t i = 0; i < all.size(); ++i) all[i] = number(kVertexShaders[i]);
    return all;
}();

constexpr bool is(std::string_view vertex_shader) {
    if (vertex_shader.size() != 8) return false;
    const std::uint64_t n = number(vertex_shader);
    bool any = false;
    for (const std::uint64_t k : kNumbers) any |= n == k;
    return any;
}
}  // namespace velo_cloth
