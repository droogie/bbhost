// The CPU's detile (host/detile.h): the row form every upload runs against
// the per-element reference, over the tiling modes the game's textures use
// (linear, 1D thin, 2D thin), every element size the formats have (1, 2, 4,
// 8, 12, 16 bytes), widths and heights that are and are not whole tiles,
// pitches wider than the level, sources cut short (a level that reaches past
// its slice), and rows split into bands as the untile pool splits them. Then
// tile and detile round trips, linear levels of small elements as the GPU's
// untile takes them (whole words), the mode switch, and four mutants of the row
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
                        std::uint32_t, std::uint32_t, std::uint32_t);

struct Case {
    std::uint32_t tiling, width_e, height_e, pitch_e, esize;
    std::size_t avail;
    std::uint32_t slice = 0;
};

// Rows by `rows` (whole, then in bands of `band`) against the reference; true when they agree. Both outputs start
// zeroed, as the uploads' spans do for the reference's 2D elements outside the surface.
bool agrees(RowsFn rows, const Case& c, const std::vector<std::uint8_t>& src, std::uint32_t band) {
    const std::size_t out_bytes = static_cast<std::size_t>(c.width_e) * c.height_e * c.esize;
    std::vector<std::uint8_t> ref(out_bytes, 0), got(out_bytes, 0);
    const bool ref_ok = untile_slice_reference(ref.data(), src.data(), c.avail, c.tiling, c.width_e, c.height_e, c.pitch_e, c.esize, c.slice);
    bool ok = true;
    if (!band) {
        ok = rows(got.data(), src.data(), c.avail, c.tiling, c.width_e, c.pitch_e, c.esize, 0, c.height_e, c.slice);
    } else {
        for (std::uint32_t y = 0; y < c.height_e; y += band) {
            if (!rows(got.data(), src.data(), c.avail, c.tiling, c.width_e, c.pitch_e, c.esize, y, std::min(c.height_e, y + band), c.slice)) ok = false;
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
                        if (is_2d_thin(t)) out.push_back({t, w, h, pitch, e, full, 3});  // a later slice: its banks rotated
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
               std::uint32_t y0, std::uint32_t y1, std::uint32_t sl) {
    return untile_rows(d, s, a, t, w, p, e, y0, y1, sl);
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
                       std::uint32_t e, std::uint32_t y0, std::uint32_t y1, std::uint32_t sl) {
    if (!is_1d_thin(t) || e != 8) return untile_rows(d, s, a, t, w, p, e, y0, y1, sl);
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
                        std::uint32_t e, std::uint32_t y0, std::uint32_t y1, std::uint32_t sl) {
    if (!is_1d_thin(t) || e != 4) return untile_rows(d, s, a, t, w, p, e, y0, y1, sl);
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
                         std::uint32_t e, std::uint32_t y0, std::uint32_t y1, std::uint32_t sl) {
    if (!is_2d_thin(t) || e != 16) return untile_rows(d, s, a, t, w, p, e, y0, y1, sl);
    // The reference's element order, but an element that starts inside the source is copied whole.
    const MacroMode mm = macro_mode_for(e);
    for (std::uint32_t y = y0; y < y1; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            const std::size_t off = tiled2d_offset(x, y, p, e, mm, sl);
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
                         std::uint32_t e, std::uint32_t y0, std::uint32_t y1, std::uint32_t sl) {
    if (!is_2d_thin(t) || e != 8) return untile_rows(d, s, a, t, w, p, e, y0, y1, sl);
    const MacroMode mm = macro_mode_for(e);
    for (std::uint32_t y = y0; y < y1; ++y) {
        for (std::uint32_t x = 0; x < w; ++x) {
            std::size_t off = tiled2d_offset(x, y, p, e, mm, sl);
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

// Round trips through the tiling back, at sizes over several macro tiles and later slices: every address inside the
// padded slice, so nothing is lost.
void round_trips(std::mt19937& rng) {
    int n = 0;
    for (std::uint32_t t : {8u, 13u, 14u}) {
        for (std::uint32_t e : {1u, 4u, 8u, 16u}) {
            for (std::uint32_t w : {5u, 64u, 200u, 300u}) {
                for (std::uint32_t h : {7u, 64u, 130u}) {
                    for (std::uint32_t slice : {0u, 1u, 5u}) {
                        if (slice && !is_2d_thin(t)) continue;
                        const std::uint32_t pitch = (w + 7) / 8 * 8;
                        const std::size_t bytes = slice_bytes(t, pitch, h, e);
                        std::vector<std::uint8_t> linear(static_cast<std::size_t>(w) * h * e), tiled(bytes, 0), back(linear.size(), 0);
                        for (auto& b : linear) b = static_cast<std::uint8_t>(rng());
                        CHECK(tile_slice(tiled.data(), tiled.size(), linear.data(), t, w, h, pitch, e, slice));
                        CHECK(untile_rows(back.data(), tiled.data(), tiled.size(), t, w, pitch, e, 0, h, slice));
                        CHECK(back == linear);
                        ++n;
                    }
                }
            }
        }
    }
    std::printf("round trips: %d\n", n);
}

// The 2D thin address by the address library's steps, written out one at a time and apart from host/detile.h's: the
// macro tile's bytes in one pipe and bank (micro tile bytes x its micro tiles / (pipes x banks)), the macro tile's,
// the slice's and the micro tile row's offsets there, the pipe from the micro tile's coordinates (P8_32x32_8x16), the
// bank from the bank tile's (bank width 1), rotated (banks / 2 - 1) a slice, and the sum spread 256 bytes at a time.
std::uint64_t addr_2d_by_steps(std::uint32_t x, std::uint32_t y, std::uint32_t slice, std::uint32_t pitch, std::uint32_t height,
                               std::uint32_t bytes_per_element) {
    const MacroMode mm = macro_mode_for(bytes_per_element);
    const std::uint64_t micro_tile_bytes = 64ull * bytes_per_element;
    const std::uint64_t macro_tile_pitch = 8ull * 1 * 8 * mm.aspect;
    const std::uint64_t macro_tile_height = 8ull * mm.bank_height * mm.banks / mm.aspect;
    const std::uint64_t macro_tile_bytes = micro_tile_bytes * (macro_tile_pitch / 8) * (macro_tile_height / 8) / (8ull * mm.banks);
    const std::uint64_t padded_pitch = (pitch + macro_tile_pitch - 1) / macro_tile_pitch * macro_tile_pitch;
    const std::uint64_t padded_height = (height + macro_tile_height - 1) / macro_tile_height * macro_tile_height;
    const std::uint64_t macro_tiles_per_row = padded_pitch / macro_tile_pitch;
    const std::uint64_t slice_bytes = macro_tiles_per_row * (padded_height / macro_tile_height) * macro_tile_bytes;
    const std::uint64_t macro_tile_offset = ((y / macro_tile_height) * macro_tiles_per_row + x / macro_tile_pitch) * macro_tile_bytes;
    const std::uint64_t tile_offset = ((y / 8) % mm.bank_height) * micro_tile_bytes;
    const std::uint64_t element_offset = static_cast<std::uint64_t>(thin_index(x % 8, y % 8)) * bytes_per_element;
    const std::uint64_t total = slice_bytes * slice + macro_tile_offset + tile_offset + element_offset;
    auto bit = [](std::uint64_t v, int b) { return static_cast<std::uint32_t>((v >> b) & 1); };
    const std::uint64_t tx = x / 8, ty = y / 8;
    const std::uint32_t pipe = (bit(tx, 1) ^ bit(ty, 0) ^ bit(tx, 2)) | ((bit(tx, 0) ^ bit(ty, 1)) << 1) | ((bit(tx, 2) ^ bit(ty, 2)) << 2);
    const std::uint64_t bx = x / 8 / 8, by = y / 8 / mm.bank_height;
    std::uint32_t bank = 0, bank_bits = 0;
    if (mm.banks == 16) {
        bank = (bit(bx, 0) ^ bit(by, 3)) | ((bit(bx, 1) ^ bit(by, 2) ^ bit(by, 3)) << 1) | ((bit(bx, 2) ^ bit(by, 1)) << 2) |
               ((bit(bx, 3) ^ bit(by, 0)) << 3);
        bank_bits = 4;
    } else {
        bank = (bit(bx, 0) ^ bit(by, 2)) | ((bit(bx, 1) ^ bit(by, 1) ^ bit(by, 2)) << 1) | ((bit(bx, 2) ^ bit(by, 0)) << 2);
        bank_bits = 3;
    }
    bank = (bank ^ (mm.banks / 2 - 1) * slice) & (mm.banks - 1);
    return ((total >> 8) << (8 + 3 + bank_bits)) | (static_cast<std::uint64_t>(bank) << (8 + 3)) | (static_cast<std::uint64_t>(pipe) << 8) |
           (total & 255);
}

void addresses_2d() {
    // Known addresses, worked by hand from those steps. 16-byte elements (BC7's blocks): macro mode 1x1_8, 64x64
    // elements a macro tile, 1 KiB of it in each of the 64 pipe-bank pairs; a 128-element pitch is two macro tiles.
    const MacroMode m16 = macro_mode_for(16);
    CHECK(m16.banks == 8 && m16.bank_height == 1 && m16.aspect == 1);
    CHECK(tiled2d_offset(0, 0, 128, 16, m16) == 0);
    CHECK(tiled2d_offset(1, 0, 128, 16, m16) == 16);       // the next element of the micro tile
    CHECK(tiled2d_offset(8, 0, 128, 16, m16) == 0x200);    // the next micro tile: pipe 2
    CHECK(tiled2d_offset(0, 8, 128, 16, m16) == 0x2100);   // the row of micro tiles below: pipe 1, bank 4
    CHECK(tiled2d_offset(64, 0, 128, 16, m16) == 0x10800); // the second macro tile: 1 KiB on in each pipe and bank, bank 1
    CHECK(tiled2d_offset(0, 64, 128, 16, m16) == 0x20000); // the macro tile below: 2 KiB on
    CHECK(tiled2d_offset(0, 0, 128, 16, m16, 1) == 0x1800); // slice 1: the bank rotated by 3
    // 4-byte elements (RGBA8): macro mode 1x1_16, 128x64 elements a macro tile, 16 banks.
    const MacroMode m4 = macro_mode_for(4);
    CHECK(m4.banks == 16 && m4.bank_height == 1 && m4.aspect == 2);
    CHECK(tiled2d_offset(128, 0, 256, 4, m4) == ((256ull >> 8) << 15) + (2ull << 11)); // the second macro tile: 256 B on, bank 2
    // Every address of a slice inside the padded slice, against the steps written out, over sizes of many macro tiles,
    // every element size and four slices.
    int n = 0, bad = 0;
    for (std::uint32_t e : {1u, 2u, 4u, 8u, 16u}) {
        const MacroMode mm = macro_mode_for(e);
        for (std::uint32_t w : {64u, 200u, 513u}) {
            for (std::uint32_t h : {64u, 130u, 300u}) {
                const std::uint32_t mp = 8 * 8 * mm.aspect, mh = 8 * mm.bank_height * mm.banks / mm.aspect;
                const std::uint32_t pitch = (w + mp - 1) / mp * mp;
                const std::uint64_t slice_full = static_cast<std::uint64_t>(pitch) * ((h + mh - 1) / mh * mh) * e;
                for (std::uint32_t sl = 0; sl < 4; ++sl) {
                    for (std::uint32_t y = 0; y < h; y += 3) {
                        for (std::uint32_t x = 0; x < w; x += 5) {
                            const std::uint64_t want = addr_2d_by_steps(x, y, sl, pitch, h, e);
                            const std::uint64_t got = slice_full * sl + tiled2d_offset(x, y, pitch, e, mm, sl);
                            if (got != want || tiled2d_offset(x, y, pitch, e, mm, sl) + e > slice_full) ++bad;
                            ++n;
                        }
                    }
                }
            }
        }
    }
    std::printf("2D addresses: %d against the steps, %d differ or fall past the slice\n", n, bad);
    CHECK(bad == 0);
    // The modes not detiled here are refused, not guessed.
    std::vector<std::uint8_t> src(4096, 1), dst(64 * 4, 0);
    for (std::uint32_t t : {0u, 2u, 3u, 4u, 9u, 10u, 19u}) CHECK(!untile_rows(dst.data(), src.data(), src.size(), t, 8, 8, 4, 0, 8));
}

// Linear levels as the GPU's untile takes them (gpu_elements_together): the shader's mode 0 written out here
// (host/shaders/untile.comp: whole words, an element at a time, nothing past the slice), with the pass
// host/textures.cpp makes of the level - width and pitch divided, element size multiplied - against the reference; and
// the levels it must refuse, whose rows are not whole words.
bool words_agree(std::uint32_t esize, std::uint32_t w, std::uint32_t pitch, std::uint32_t h, std::uint32_t together, const std::vector<std::uint8_t>& src) {
    const std::uint32_t we = w / together, pe = pitch / together, ee = esize * together;
    std::vector<std::uint8_t> ref(static_cast<std::size_t>(w) * h * esize, 0), got(ref.size(), 0);
    if (!untile_slice_reference(ref.data(), src.data(), src.size(), 8, w, h, pitch, esize)) return false;
    for (std::uint32_t y = 0; y < h; ++y) {
        for (std::uint32_t x = 0; x < we; ++x) {
            const std::size_t off = (static_cast<std::size_t>(y) * pe + x) * ee;
            if (off + ee > src.size()) continue;
            const std::size_t to = (static_cast<std::size_t>(y) * we + x) * ee;
            for (std::uint32_t k = 0; k < (ee >> 2); ++k) {
                if (to + k * 4 + 4 <= got.size()) std::memcpy(got.data() + to + k * 4, src.data() + off + k * 4, 4);
            }
        }
    }
    return got == ref;
}
void words(std::mt19937& rng) {
    int taken = 0, refused = 0, wrong = 0;
    for (std::uint32_t e : {1u, 2u, 4u, 8u, 16u}) {
        for (std::uint32_t w : {2u, 4u, 6u, 7u, 64u, 962u, 1920u}) {
            for (std::uint32_t wider : {0u, 2u, 4u, 61u, 64u}) {
                const std::uint32_t pitch = w + wider, h = 9;
                std::vector<std::uint8_t> src(slice_bytes(8, pitch, h, e));
                for (auto& b : src) b = static_cast<std::uint8_t>(rng());
                const std::uint32_t n = gpu_elements_together(8, e, w, pitch, 0, 0, src.size(), static_cast<std::uint64_t>(w) * h * e, 1);
                CHECK((n != 0) == (w * e % 4 == 0 && pitch * e % 4 == 0));
                if (!n) {
                    ++refused;
                    // Taken all the same, it would come out wrong: the refusal is needed.
                    if (!words_agree(e, w, pitch, h, 4 / e, src)) ++wrong;
                    continue;
                }
                ++taken;
                CHECK(words_agree(e, w, pitch, h, n, src));
            }
        }
    }
    CHECK(wrong == refused);
    // The movies' planes: luma R8, chroma R8G8, 1920 bytes a row each.
    CHECK(gpu_elements_together(8, 1, 1920, 1920, 0, 0, 1920 * 1080, 1920 * 1080, 1) == 4);
    CHECK(gpu_elements_together(8, 2, 960, 960, 0, 0, 960 * 540 * 2, 960 * 540 * 2, 1) == 2);
    // Tiled small elements, places that are not whole words, slices whose sizes are not, an element size nothing takes.
    CHECK(gpu_elements_together(13, 1, 64, 64, 0, 0, 4096, 4096, 1) == 0 && gpu_elements_together(14, 2, 64, 64, 0, 0, 8192, 8192, 1) == 0);
    CHECK(gpu_elements_together(8, 1, 64, 64, 2, 0, 4096, 4096, 1) == 0 && gpu_elements_together(8, 1, 64, 64, 0, 2, 4096, 4096, 1) == 0);
    CHECK(gpu_elements_together(8, 1, 64, 64, 0, 0, 4098, 4096, 2) == 0 && gpu_elements_together(8, 1, 64, 64, 0, 0, 4098, 4096, 1) == 4);
    CHECK(gpu_elements_together(8, 12, 64, 64, 0, 0, 49152, 49152, 1) == 0);
    CHECK(gpu_elements_together(13, 8, 5, 8, 0, 0, 512, 320, 1) == 1 && gpu_elements_together(14, 16, 64, 64, 0, 0, 65536, 65536, 6) == 1);
    std::printf("linear levels as words: %d taken, %d refused\n", taken, refused);
}

void modes() {
    CHECK(mode_from(nullptr, nullptr) == Mode::kCpu);  // the default, on every device
    CHECK(mode_from("", "") == Mode::kCpu);
    CHECK(mode_from("cpu", nullptr) == Mode::kCpu);
    CHECK(mode_from("gpu", nullptr) == Mode::kGpu);
    CHECK(mode_from("compare", nullptr) == Mode::kCompare);
    CHECK(mode_from("compare", "1") == Mode::kCompare);  // BBHOST_TEX_DETILE first
    CHECK(mode_from(nullptr, "1") == Mode::kGpu);  // an explicit BBHOST_GPU_UNTILE=1 or 2: the GPU's, as before
    CHECK(mode_from(nullptr, "2") == Mode::kGpu);
    CHECK(mode_from(nullptr, "0") == Mode::kCpu);
    CHECK(mode_from("bogus", nullptr) == Mode::kCpu);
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
    addresses_2d();
    words(rng);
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
