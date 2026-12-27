// How the renderer knows a pass of the game's by its shaders. The plain copy
// pass goes by its program's code (host/copy_pass.h): the game has that code
// under thirteen names, five in its shader bundles and eight in the executable,
// and a draw with any of them is that pass. The others go by name (render.cpp),
// which only holds for a program whose code no other name has: a pipeline is
// found by the code, and goes by the name of the first program that drew with it.
// The cloth's velocity shaders go by a list of names (host/velo_cloth.h), which has
// to hold all of each program's.
//
// The rule on programs made up here always; the game's where the dump is there
// (BBHOST_APP0), and the executable's with it (BBHOST_EBOOT, or
// eboot-109-decrypted.bin in the checkout).
#include "test_app0.h"

#include "gcn/container.h"
#include "host/copy_pass.h"
#include "host/shader_bundles.h"
#include "host/velo_cloth.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <string>
#include <vector>

#ifndef BBHOST_SOURCE_DIR
#error "BBHOST_SOURCE_DIR: the tree eboot-109-decrypted.bin is looked for in"
#endif

// The bundles as the renderer's reader finds them (host/shader_bundles.cpp): under the dump.
std::string hle_fs_map_path(const char* guest) { return test_app0_file(guest + sizeof("/app0/") - 1); }

namespace {
int g_failures = 0;
#define CHECK(x)                                                       \
    do {                                                               \
        if (!(x)) {                                                    \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            ++g_failures;                                              \
        }                                                              \
    } while (0)

using Words = std::vector<std::uint32_t>;

void code() {
    // As FNV-1a is: its basis for nothing, and byte by byte over "foobar" and two zeros, a word's lowest byte first.
    CHECK(copy_pass::code_of(nullptr, 0) == 0xcbf29ce484222325ull);
    const std::uint32_t foobar[] = {0x626f6f66, 0x00007261};
    std::uint64_t h = 0xcbf29ce484222325ull;
    for (const char c : std::string("foobar\0\0", 8)) h = (h ^ static_cast<unsigned char>(c)) * 0x100000001b3ull;
    CHECK(copy_pass::code_of(foobar, 2) == h);
    CHECK(copy_pass::code_of(foobar, 1) != copy_pass::code_of(foobar, 2));
    const std::uint32_t swapped[] = {foobar[1], foobar[0]};
    CHECK(copy_pass::code_of(swapped, 2) != copy_pass::code_of(foobar, 2));
    // Another program of that length is not the copy, nor is none.
    CHECK(!copy_pass::is(copy_pass::kVertexShader, Words(copy_pass::kWords, 0xbf800000u)));
    CHECK(!copy_pass::is(copy_pass::kVertexShader, Words()));
    CHECK(!velo_cloth::is("8bc6ea3") && !velo_cloth::is("") && !velo_cloth::is("8bc6ea321"));
    for (const std::string_view v : velo_cloth::kVertexShaders) {
        CHECK(velo_cloth::is(v));
        for (std::size_t i = 0; i < v.size(); ++i) {
            std::string other(v);
            other[i] = 'x';
            CHECK(!velo_cloth::is(other));
        }
    }
}

// What render.cpp asks for by name.
constexpr const char* kVertexNames[] = {
    "0b0acf50", "dc609f83",              // the screen quads'
    "7d668276", "4c37ae6d", "d3ca03f3"};  // the depth of field's
constexpr const char* kPixelNames[] = {
    "da1faca9", "a61e325d", "8c08444c",  // the glow's: DLAA, the blur, the addition
    "ccbf44a6", "fbe7c4b6", "bf368417",  // the scene's copy, and what the depth of field draws over it and over the mix
    "11ffdfb5",                           // the sun shadow's blur
    "ed4c7668"};                          // the colour grading

struct Programs {
    std::map<Words, std::set<std::string>> names;  // of a code
    std::map<std::string, Words> codes;
    std::map<std::string, std::string> files;  // a bundle's program: the entry it comes from
};

void add(const std::vector<gpu::BundleShader>& list, Programs& vertex, Programs& pixel) {
    for (const gpu::BundleShader& s : list) {
        gcn::ShaderCode c;
        if ((s.type != 1 && s.type != 2) || !s.container || !gcn::shader_code(*s.container, c)) continue;
        Programs& p = s.type == 1 ? vertex : pixel;
        p.names[c.words].insert(s.name);
        p.codes[s.name] = c.words;
        p.files[s.name] = s.file;
    }
}

// Every velocity vertex shader of a cloth in the bundles is on the list, with every name of its code, and nothing else is.
void cloth(const Programs& vertex) {
    std::set<std::string> expected, listed;
    std::size_t codes = 0;
    for (const auto& [words, names] : vertex.names) {
        bool any = false;
        for (const std::string& n : names) any |= vertex.files.at(n).find("_Cloth_Velo") != std::string::npos;
        if (any) expected.insert(names.begin(), names.end());
        codes += any;
    }
    for (const std::string_view v : velo_cloth::kVertexShaders) listed.emplace(v);
    CHECK(listed.size() == std::size(velo_cloth::kVertexShaders));
    CHECK(listed == expected);
    for (const auto& [name, words] : vertex.codes) CHECK(velo_cloth::is(name) == (expected.count(name) != 0));
    std::printf("copy_pass_test: %zu names of the cloth's %zu velocity programs\n", expected.size(), codes);
}

// A name the renderer goes by is a program's, and the only one of its code.
void alone(const char* name, const Programs& p, bool all) {
    const auto it = p.codes.find(name);
    if (it == p.codes.end()) {
        if (all) std::fprintf(stderr, "%s: no such program\n", name);
        CHECK(!all);
        return;
    }
    const std::set<std::string>& names = p.names.at(it->second);
    if (names.size() != 1) std::fprintf(stderr, "%s: %zu names have its code\n", name, names.size());
    CHECK(names.size() == 1);
}

void game() {
    if (!gpu::shader_bundles_load()) {
        std::printf("copy_pass_test: the game's bundles are not there (BBHOST_APP0): the rule alone\n");
        return;
    }
    Programs vertex, pixel;
    add(gpu::shader_bundles_list(), vertex, pixel);
    const char* const env = std::getenv("BBHOST_EBOOT");
    const std::vector<gpu::BundleShader> own = gpu::eboot_shaders(env && *env ? env : BBHOST_SOURCE_DIR "/eboot-109-decrypted.bin");
    const bool all = !own.empty();
    add(own, vertex, pixel);

    std::set<std::string> copies, expected = {"57f3b8c2", "86e96401", "b8b0c759", "e02eed2e", "f7229091"};
    if (all) expected.insert({"22f32a44", "514bf92b", "734ae341", "7ef0e890", "c96fcd03", "dcbc7bfa", "e243d1f8", "e601fb22"});
    std::size_t shared = 0;
    for (const auto& [words, names] : pixel.names) {
        shared += names.size() > 1;
        if (copy_pass::is(copy_pass::kVertexShader, words)) copies.insert(names.begin(), names.end());
        CHECK(!copy_pass::is("dc609f83", words));  // behind another vertex shader it is no such pass
    }
    CHECK(copies == expected);
    // One word changed, left off or put behind it is another program.
    const Words copy = pixel.codes["f7229091"];
    CHECK(copy.size() == copy_pass::kWords);
    for (std::size_t i = 0; i < copy.size(); ++i) {
        Words other = copy;
        other[i] ^= 1u << (i % 32);
        CHECK(!copy_pass::is(copy_pass::kVertexShader, other));
    }
    if (!copy.empty()) CHECK(!copy_pass::is(copy_pass::kVertexShader, Words(copy.begin(), copy.end() - 1)));
    Words longer = copy;
    longer.push_back(0);
    CHECK(!copy_pass::is(copy_pass::kVertexShader, longer));

    cloth(vertex);
    for (const char* n : kVertexNames) alone(n, vertex, all);
    for (const char* n : kPixelNames) alone(n, pixel, all);
    std::printf("copy_pass_test: %zu vertex and %zu pixel programs%s; %zu pixel codes have more than one name, the plain copy's %zu\n",
                vertex.codes.size(), pixel.codes.size(), all ? ", the executable's among them" : "", shared, copies.size());
}
}  // namespace

int main() {
    code();
    game();
    if (g_failures) return 1;
    std::printf("copy_pass_test ok\n");
    return 0;
}
