// The rules of the colour grading's small table (host/grading_table.h): the
// switch; which T# is the table, and which its source; that a texel of an 8-bit
// image is the same number in 16 bits; what the small table holds after
// any order of copies, blends and passes, against a model that keeps both
// tables' contents; and the program that makes the table by its code, against the
// game's programs where the dump is there (BBHOST_APP0, BBHOST_EBOOT).
#include "test_app0.h"

#include "gcn/container.h"
#include "host/grading_table.h"
#include "host/shader_bundles.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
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

using namespace grading_table;
using Words = std::vector<std::uint32_t>;

void modes() {
    CHECK(mode_of(nullptr) == kDefault && mode_of("") == kDefault);
    CHECK(kDefault == kSmall && mode_of("0") == kGame && mode_of("1") == kSmall);
    CHECK(mode_of("compare") == kCompare && mode_of("2") == kCompare);
    for (const int m : {kGame, kSmall, kCompare}) CHECK(mode_of(mode_name(m)) == m);
}

// A T# as the game's: base >> 8 and its top bits, the format, the size, the channels, the type, the depth.
struct Texture {
    std::uint32_t dfmt, nfmt, width, height, depth, type, channels = 0xfac;
    void words(std::uint32_t (&t)[8]) const {
        const std::uint32_t made[8] = {0x00123456, 0x78 | dfmt << 20 | nfmt << 26, (width - 1) | (height - 1) << 14, channels | 13u << 20 | type << 28,
                                       (depth - 1) | (width - 1) << 13, 0, 0, 0};
        for (int i = 0; i < 8; ++i) t[i] = made[i];
    }
};
bool table(const Texture& x) {
    std::uint32_t t[8];
    x.words(t);
    return is_table(t);
}

void textures() {
    const Texture game{14, 7, 16, 16, 16, 10};
    CHECK(table(game));
    for (std::uint32_t v = 0; v < 64; ++v) {
        Texture x = game;
        x.dfmt = v;
        CHECK(table(x) == (v == 14));
        x = game;
        x.nfmt = v & 15;
        CHECK(table(x) == ((v & 15) == 7));
        x = game;
        x.type = v & 15;
        CHECK(table(x) == ((v & 15) == 10));
    }
    for (const std::uint32_t n : {1u, 8u, 15u, 17u, 32u, 272u, 4096u}) {
        for (int side = 0; side < 3; ++side) {
            Texture x = game;
            (side == 0 ? x.width : side == 1 ? x.height : x.depth) = n;
            CHECK(!table(x));
        }
    }
    std::uint32_t t[8];
    game.words(t);
    CHECK(channels_in_place(t) && !is_eight_bit(t));
    for (std::uint32_t bit = 0; bit < 12; ++bit) {
        Texture x = game;
        x.channels ^= 1u << bit;
        x.words(t);
        CHECK(is_table(t) && !channels_in_place(t));
    }
    const Texture source{10, 0, 16, 256, 1, 9};
    source.words(t);
    CHECK(is_eight_bit(t) && !is_table(t));
    for (std::uint32_t v = 0; v < 64; ++v) {
        Texture x = source;
        x.dfmt = v;
        x.words(t);
        CHECK(is_eight_bit(t) == (v == 10));
        x = source;
        x.nfmt = v & 15;
        x.words(t);
        CHECK(is_eight_bit(t) == ((v & 15) == 0));
    }
}

// k / 255, as a fetch of an 8-bit image gives it, stored in 16 bits as Vulkan has it (times the largest, to the nearest), is k / 255.
void numbers() {
    for (std::uint32_t k = 0; k < 256; ++k) {
        const float fetched = static_cast<float>(k) / 255.0f;
        const auto in16 = static_cast<std::uint32_t>(std::lround(static_cast<double>(fetched) * 65535.0));
        CHECK(in16 == 257 * k && in16 * 255 == k * 65535);  // the same fraction, whatever makes a float of it
        // ... and never near the middle of two, where a device may round either way.
        CHECK(std::fabs(static_cast<double>(fetched) * 65535.0 - in16) < 0.01);
    }
}

void groups() {
    CHECK(writes_whole({1, 1, 16}) && writes_whole({1, 1, 17}) && writes_whole({2, 3, 16}));
    CHECK(!writes_whole({1, 1, 15}) && !writes_whole({0, 1, 16}) && !writes_whole({1, 0, 16}) && !writes_whole({1, 1, 0}));
}

// Copies, blends and passes over two tables in any order, against what each table and the small one hold.
void order() {
    std::mt19937 rng(20261226);
    std::size_t taken = 0, passes = 0;
    for (int round = 0; round < 2000; ++round) {
        Held held;
        int next = 1;                                  // the contents, by number
        std::map<std::uint64_t, int> game;             // what is in the game's table at an address
        int small = 0;                                 // ... and in the small one
        std::uint64_t last = 0;                        // the last write: a copy into both of this table, not read yet
        CHECK(!held.take(0x1000) && !held.take(0));
        for (int step = 0; step < 40; ++step) {
            const std::uint64_t at = rng() % 8 ? 0x1000 : 0x2000;
            switch (rng() % 4) {
            case 0: case 1:  // the copy, run twice
                small = game[at] = next++;
                held.written(at, true);
                last = at;
                break;
            case 2:  // a blend, or a copy that is not as the rule asks
                game[at] = next++;
                held.written(at, false);
                last = 0;
                break;
            default: {
                const bool t = held.take(at);
                CHECK(!t || (small && small == game[at]));  // it reads the colours the game's table has
                CHECK(t == (last == at));                   // and does so whenever the copy was the last thing before it
                last = 0;
                taken += t;
                ++passes;
            }
            }
        }
    }
    CHECK(taken > passes / 4 && taken < passes);
}

void game() {
    CHECK(!is_copy(Words()) && !is_copy(Words(kCopyWords, 0xbf800000u)));
    if (!gpu::shader_bundles_load()) {
        std::printf("grading_table_test: the game's bundles are not there (BBHOST_APP0): the rules alone\n");
        return;
    }
    const char* const env = std::getenv("BBHOST_EBOOT");
    std::vector<gpu::BundleShader> all = gpu::shader_bundles_list();
    const std::vector<gpu::BundleShader> own = gpu::eboot_shaders(env && *env ? env : BBHOST_SOURCE_DIR "/eboot-109-decrypted.bin");
    all.insert(all.end(), own.begin(), own.end());
    std::set<std::string> names;
    Words copy;
    std::size_t programs = 0;
    for (const gpu::BundleShader& s : all) {
        gcn::ShaderCode c;
        if (s.type != 4 || !s.container || !gcn::shader_code(*s.container, c)) continue;
        ++programs;
        if (!is_copy(c.words)) continue;
        names.insert(s.name);
        copy = c.words;
    }
    if (own.empty() && names.empty()) {
        std::printf("grading_table_test: the copy is in the executable, and that is not there (BBHOST_EBOOT)\n");
        return;
    }
    CHECK(names.size() == 1);
    // One word changed, left off or put behind it is another program.
    for (std::size_t i = 0; i < copy.size(); ++i) {
        Words other = copy;
        other[i] ^= 1u << (i % 32);
        CHECK(!is_copy(other));
    }
    if (!copy.empty()) CHECK(!is_copy(Words(copy.begin(), copy.end() - 1)));
    copy.push_back(0);
    CHECK(!is_copy(copy));
    std::printf("grading_table_test: the copy is %s, of %zu compute programs\n", names.empty() ? "none" : names.begin()->c_str(), programs);
}
}  // namespace

int main() {
    modes();
    textures();
    numbers();
    groups();
    order();
    game();
    if (g_failures) return 1;
    std::printf("grading_table_test ok\n");
    return 0;
}
