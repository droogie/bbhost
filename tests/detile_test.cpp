// The CPU's detile (host/detile.h): the row form every upload runs against
// the per-element reference, over the tiling modes the game's textures use
// (linear, 1D thin, 2D thin), every element size the formats have (1, 2, 4,
// 8, 12, 16 bytes), widths and heights that are and are not whole tiles,
// pitches wider than the level, sources cut short (a level that reaches past
// its slice), and rows split into bands as the untile pool splits them. Then
// tile and detile round trips, the mode switch, and four mutants of the row
// form's fast paths, each of which a case here must catch. Last, the speed of
// the row form against the reference on a 2048x2048 BC7 level, 1D thin
// (printed, not checked: a slow machine must not fail it).
#include "host/detile.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

using namespace gpu::detile;

// A slice's tiled size as the texture cache lays a level out (host/textures.cpp compute_levels): the pitch in
// elements padded to the tiling, the height to whole micro or macro tiles.
std::size_t slice_bytes(std::uint32_t tiling, std::uint32_t pitch_e, std::uint32_t height_e, std::uint32_t esize) {
    if (is_linear(tiling)) return static_cast<std::size_t>(pitch_e) * height_e * esize;
    if (is_1d_thin(tiling)) return static_cast<std::size_t>((pitch_e + 7) / 8 * 8) * ((height_e + 7) / 8 * 8) * esize;
    const MacroMode mm = macro_mode_for(esize);
    const std::uint32_t mp = 8 * 8 * mm.aspect, mh = 8 * mm.bank_height * mm.banks / mm.aspect;
    return static_cast<std::size_t>((pitch_e + mp - 1) / mp * mp) * ((height_e + mh - 1) / mh * mh) * esize;
}

using RowsFn = bool (*)(std::uint8_t*, const std::uint8_t*, std::size_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t,
                        std::uint32_t, std::uint32_t);

struct Case {
    std::uint32_t tiling, width_e, height_e, pitch_e, esize;
    std::size_t avail;
};

// Rows by `rows` (whole, then in bands of `band`) against the reference; true when they agree. Both outputs start
// zeroed, as the uploads' spans do for the reference's 2D elements outside the surface.
bool agrees(RowsFn rows, const Case& c, const std::vector<std::uint8_t>& src, std::uint32_t band) {
    const std::size_t out_bytes = static_cast<std::size_t>(c.width_e) * c.height_e * c.esize;
    std::vector<std::uint8_t> ref(out_bytes, 0), got(out_bytes, 0);
    const bool ref_ok = untile_slice_reference(ref.data(), src.data(), c.avail, c.tiling, c.width_e, c.height_e, c.pitch_e, c.esize);
    bool ok = true;
    if (!band) {
        ok = rows(got.data(), src.data(), c.avail, c.tiling, c.width_e, c.pitch_e, c.esize, 0, c.height_e);
    } else {
        for (std::uint32_t y = 0; y < c.height_e; y += band) {
            if (!rows(got.data(), src.data(), c.avail, c.tiling, c.width_e, c.pitch_e, c.esize, y, std::min(c.height_e, y + band))) ok = false;
        }
    }
    if (ok != ref_ok) return false;
    return !ok || got == ref;
}

std::vector<Case> cases() {
    std::vector<Case> out;
    const std::uint32_t tilings[] = {8, 9, 13, 5, 0, 14, 10, 2};
    const std::uint32_t esizes[] = {1, 2, 4, 8, 12, 16};
    const std::uint32_t widths[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 33, 64, 65, 130};
    const std::uint32_t heights[] = {1, 3, 8, 9, 17, 64, 66};
    for (std::uint32_t t : tilings) {
        for (std::uint32_t e : esizes) {
            for (std::uint32_t w : widths) {
                for (std::uint32_t h : heights) {
                    // A pitch the width needs, one padded to whole tiles, and a wider one.
                    for (std::uint32_t pitch : {w, (w + 7) / 8 * 8, (w + 7) / 8 * 8 + 64}) {
                        const std::size_t full = slice_bytes(t, pitch, h, e);
                        out.push_back({t, w, h, pitch, e, full});
                        // Cut short: by one element, by half, to a third.
                        if (full > e) out.push_back({t, w, h, pitch, e, full - e});
                        out.push_back({t, w, h, pitch, e, full / 2});
                        out.push_back({t, w, h, pitch, e, full / 3});
                    }
                }
            }
        }
    }
    return out;
}

// The row form, whole: the function under test.
bool rows_real(std::uint8_t* d, const std::uint8_t* s, std::size_t a, std::uint32_t t, std::uint32_t w, std::uint32_t p, std::uint32_t e,
               std::uint32_t y0, std::uint32_t y1) {
    return untile_rows(d, s, a, t, w, p, e, y0, y1);
}

// Mutants of the fast paths: each must be told apart from the reference by some case.
// 1. The 1D pairs in the wrong order (the second and third swapped).
template <std::uint32_t E>
void bad_tile_row(std::uint8_t* out, const std::uint8_t* t) {
    std::memcpy(out, t, 2 * E);
    std::memcpy(out + 2 * E, t + 16 * E, 2 * E);
    std::memcpy(out + 4 * E, t + 4 * E, 2 * E);
    std::memcpy(out + 6 * E, t + 20 * E, 2 * E);
}
bool rows_mutant_order(std::uint8_t* d, const std::uint8_t* s, std::size_t a, std::uint32_t t, std::uint32_t w, std::uint32_t p,
                       std::uint32_t e, std::uint32_t y0, std::uint32_t y1) {
    if (!is_1d_thin(t) || e != 8) return untile_rows(d, s, a, t, w, p, e, y0, y1);
    const std::size_t tiles_per_row = (p + 7) / 8;
    for (std::uint32_t y = y0; y < y1; ++y) {
        const std::size_t row_tiles = static_cast<std::size_t>(y >> 3) * tiles_per_row;
        std::uint8_t* out = d + static_cast<std::size_t>(y) * w * 8;
        std::uint32_t x = 0;
        if (w / 8 && (row_tiles + w / 8) * 512 <= a) {
            for (std::uint32_t tx = 0; tx < w / 8; ++tx) bad_tile_row<8>(out + tx * 64, s + (row_tiles + tx) * 512 + kThin[y & 7][0] * 8);
            x = w / 8 * 8;
        }
        for (; x < w; ++x) {
            const std::size_t off = (row_tiles + x / 8) * 512 + kThin[y & 7][x & 7] * 8;
            if (off + 8 > a) return false;
            std::memcpy(out + x * 8, s + off, 8);
        }
    }
    return true;
}
// 2. The 1D fast path's bounds check one tile short (it reads the row's last whole tile unchecked).
bool rows_mutant_bounds(std::uint8_t* d, const std::uint8_t* s, std::size_t a, std::uint32_t t, std::uint32_t w, std::uint32_t p,
                        std::uint32_t e, std::uint32_t y0, std::uint32_t y1) {
    if (!is_1d_thin(t) || e != 4) return untile_rows(d, s, a, t, w, p, e, y0, y1);
    const std::size_t tiles_per_row = (p + 7) / 8;
    for (std::uint32_t y = y0; y < y1; ++y) {
        const std::size_t row_tiles = static_cast<std::size_t>(y >> 3) * tiles_per_row;
        std::uint8_t* out = d + static_cast<std::size_t>(y) * w * 4;
        std::uint32_t x = 0;
        if (w / 8 && (row_tiles + w / 8 - 1) * 256 <= a) {  // the last whole tile itself not checked
            for (std::uint32_t tx = 0; tx < w / 8; ++tx) {
                const std::uint8_t* tile = s + (row_tiles + tx) * 256;
                for (std::uint32_t k = 0; k < 8; ++k) {
                    const std::size_t off = (row_tiles + tx) * 256 + kThin[y & 7][k] * 4;
                    if (off + 4 > a) continue;  // (kept in memory; its element simply not copied)
                    std::memcpy(out + (tx * 8 + k) * 4, tile + kThin[y & 7][k] * 4, 4);
                }
            }
            x = w / 8 * 8;
        }
        for (; x < w; ++x) {
            const std::size_t off = (row_tiles + x / 8) * 256 + kThin[y & 7][x & 7] * 4;
            if (off + 4 > a) return false;
            std::memcpy(out + x * 4, s + off, 4);
        }
    }
    return true;
}
// 3. The 2D pair at the pipe interleave's edge taken as two whole elements even when the second is outside the surface.
bool rows_mutant_2d_edge(std::uint8_t* d, const std::uint8_t* s, std::size_t a, std::uint32_t t, std::uint32_t w, std::uint32_t p,
                         std::uint32_t e, std::uint32_t y0, std::uint32_t y1) {
    if (!is_2d_thin(t) || e != 16) return untile_rows(d, s, a, t, w, p, e, y0, y1);
    // The reference's element order, but an element that starts inside the source is copied whole.
    const MacroMode mm = macro_mode_for(e);
    for (std::uint32_t y = y0; y < y1; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::size_t off = tiled2d_offset(x, y, p, e, mm);
            std::uint8_t* o = d + (static_cast<std::size_t>(y) * w + x) * e;
            if (off >= a) {
                std::memset(o, 0, e);
                continue;
            }
            std::memset(o, 0xab, e);  // (a partial element: what an unchecked copy would leave)
            std::memcpy(o, s + off, std::min<std::size_t>(e, a - off));
        }
    }
    return true;
}
// 4. 2D thin with the bank bits' shift one short.
bool rows_mutant_2d_bank(std::uint8_t* d, const std::uint8_t* s, std::size_t a, std::uint32_t t, std::uint32_t w, std::uint32_t p,
                         std::uint32_t e, std::uint32_t y0, std::uint32_t y1) {
    if (!is_2d_thin(t) || e != 8) return untile_rows(d, s, a, t, w, p, e, y0, y1);
    const MacroMode mm = macro_mode_for(e);
    for (std::uint32_t y = y0; y < y1; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            std::size_t off = tiled2d_offset(x, y, p, e, mm);
            off = ((off >> 11) << 10) | (off & 0x3ff);  // drops a bit of the bank field
            std::uint8_t* o = d + (static_cast<std::size_t>(y) * w + x) * e;
            if (off + e > a) {
                std::memset(o, 0, e);
                continue;
            }
            std::memcpy(o, s + off, e);
        }
    }
    return true;
}

int mismatches(RowsFn rows, const std::vector<Case>& all, std::mt19937& rng, bool log) {
    int bad = 0;
    for (const Case& c : all) {
        std::vector<std::uint8_t> src(c.avail + 64);
        for (auto& b : src) b = static_cast<std::uint8_t>(rng());
        for (std::uint32_t band : {0u, 8u, 3u}) {
            if (!agrees(rows, c, src, band)) {
                if (log && bad < 8) {
                    std::fprintf(stderr, "differs: tiling %u %ux%u pitch %u esize %u avail %zu band %u\n", c.tiling, c.width_e, c.height_e,
                                 c.pitch_e, c.esize, c.avail, band);
                }
                ++bad;
                break;
            }
        }
    }
    return bad;
}

// Linear and 1D at any size; 2D within one macro tile (64x64 elements fit every element size's): past it the 2D
// address keeps the whole macro tile's bytes as its stride where each pipe and bank hold their share only, and its
// bank comes from the coordinates whole - what the GPU's untile computes too (shaders/untile.comp) - so elements of a
// second macro tile land past the slice and a round trip through it is not lossless.
void round_trips(std::mt19937& rng) {
    int n = 0;
    for (std::uint32_t t : {8u, 13u, 14u}) {
        for (std::uint32_t e : {1u, 4u, 8u, 16u}) {
            for (std::uint32_t w : {5u, 64u, 200u}) {
                for (std::uint32_t h : {7u, 64u, 130u}) {
                    if (is_2d_thin(t) && (w > 64 || h > 64)) continue;
                    const std::uint32_t pitch = (w + 7) / 8 * 8;
                    const std::size_t bytes = slice_bytes(t, pitch, h, e);
                    std::vector<std::uint8_t> linear(static_cast<std::size_t>(w) * h * e), tiled(bytes, 0), back(linear.size(), 0);
                    for (auto& b : linear) b = static_cast<std::uint8_t>(rng());
                    CHECK(tile_slice(tiled.data(), tiled.size(), linear.data(), t, w, h, pitch, e));
                    CHECK(untile_rows(back.data(), tiled.data(), tiled.size(), t, w, pitch, e, 0, h));
                    CHECK(back == linear);
                    ++n;
                }
            }
        }
    }
    std::printf("round trips: %d\n", n);
}

void modes() {
    CHECK(mode_from(nullptr, nullptr, false) == Mode::kCpu);
    CHECK(mode_from(nullptr, nullptr, true) == Mode::kGpu);  // integrated: the GPU's untile until measured otherwise
    CHECK(mode_from("", "", true) == Mode::kGpu);
    CHECK(mode_from("cpu", nullptr, true) == Mode::kCpu);
    CHECK(mode_from("gpu", nullptr, false) == Mode::kGpu);
    CHECK(mode_from("compare", nullptr, false) == Mode::kCompare);
    CHECK(mode_from("compare", "1", true) == Mode::kCompare);  // BBHOST_TEX_DETILE first
    CHECK(mode_from(nullptr, "1", false) == Mode::kGpu);  // an explicit BBHOST_GPU_UNTILE=1 or 2: the GPU's, as before
    CHECK(mode_from(nullptr, "2", false) == Mode::kGpu);
    CHECK(mode_from(nullptr, "0", true) == Mode::kCpu);
    CHECK(mode_from("bogus", nullptr, false) == Mode::kCpu);
    CHECK(std::strcmp(mode_name(Mode::kCompare), "compare") == 0);
}

void speed() {
    // 2048x2048 texels of BC7: 512x512 elements of 16 bytes, 4 MiB, 1D thin (94% of the game's surfaces).
    for (std::uint32_t t : {13u}) {
        const std::uint32_t w = 512, h = 512, e = 16;
        const std::size_t bytes = slice_bytes(t, w, h, e);
        std::vector<std::uint8_t> src(bytes), dst(static_cast<std::size_t>(w) * h * e);
        for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<std::uint8_t>(i * 131 + (i >> 9));
        auto time = [&](auto&& fn) {
            double best = 1e9;
            for (int i = 0; i < 5; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                fn();
                best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            return best;
        };
        volatile std::uint8_t sink = 0;  // the output read, so that the work is not optimized away
        const double rows = time([&] {
            untile_rows(dst.data(), src.data(), bytes, t, w, w, e, 0, h);
            sink = sink ^ dst[dst.size() / 3];
        });
        const double ref = time([&] {
            untile_slice_reference(dst.data(), src.data(), bytes, t, w, h, w, e);
            sink = sink ^ dst[dst.size() / 3];
        });
        std::printf("mode %u, 4 MiB of 16-byte blocks: rows %.2f ms (%.1f GB/s), reference %.2f ms\n", t, rows, bytes / rows / 1e6, ref);
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20261221);
    const std::vector<Case> all = cases();
    const int bad = mismatches(rows_real, all, rng, true);
    std::printf("%zu cases against the reference: %d differ\n", all.size(), bad);
    CHECK(bad == 0);
    round_trips(rng);
    modes();
    const RowsFn mutants[] = {rows_mutant_order, rows_mutant_bounds, rows_mutant_2d_edge, rows_mutant_2d_bank};
    for (int m = 0; m < 4; ++m) {
        const int caught = mismatches(mutants[m], all, rng, false);
        std::printf("mutant %d: caught by %d cases\n", m + 1, caught);
        CHECK(caught > 0);
    }
    speed();
    if (g_failures) {
        std::fprintf(stderr, "detile_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("detile_test: ok\n");
    return 0;
}
