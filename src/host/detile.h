// The game's tiled textures in linear order, on the CPU: the address math of
// the GCN tiling modes the game's textures use, element by element (the
// reference) and row by row (what uploads run). Pure functions, no Vulkan:
// host/textures.cpp detiles every upload with them, tests/detile_test.cpp
// checks the row form against the reference.
//
// Modes: 8 and 9 linear (rows `pitch` elements apart); 13, 5 and 0 1D tiled
// thin (8x8-element micro tiles, row-major by tile, the elements of a tile in
// the thin order below); 14, 10 and 2-4 2D tiled thin (micro tiles spread
// over 8 pipes and up to 16 banks: 256 bytes of a micro tile at a time, in
// the macro tile's pipe and bank); 19 1D tiled thick (8x8x4 micro tiles).
// For a block-compressed format the element is the 8- or 16-byte block: no
// block is decoded, only reordered.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace gpu {
namespace detile {

// Element index inside an 8x8 micro tile for the "thin" (non-displayable)
// micro tile mode: x0 y0 x1 y1 x2 y2.
inline std::uint32_t thin_index(std::uint32_t x, std::uint32_t y) {
    return (x & 1) | ((y & 1) << 1) | ((x & 2) << 1) | ((y & 2) << 2) | ((x & 4) << 2) | ((y & 4) << 3);
}

inline std::uint32_t thick_index(std::uint32_t x, std::uint32_t y, std::uint32_t z) {
    return (x & 1) | ((y & 1) << 1) | ((z & 1) << 2) | ((x & 2) << 2) | ((y & 2) << 3) | ((z & 2) << 4) | ((x & 4) << 4) |
           ((y & 4) << 5);
}

// thin_index by row: kThin[y][x].
inline constexpr std::uint8_t kThin[8][8] = {
    {0, 1, 4, 5, 16, 17, 20, 21},     {2, 3, 6, 7, 18, 19, 22, 23},     {8, 9, 12, 13, 24, 25, 28, 29},  {10, 11, 14, 15, 26, 27, 30, 31},
    {32, 33, 36, 37, 48, 49, 52, 53}, {34, 35, 38, 39, 50, 51, 54, 55}, {40, 41, 44, 45, 56, 57, 60, 61}, {42, 43, 46, 47, 58, 59, 62, 63}};

// 2D tiled thin (ARRAY_2D_TILED_THIN1) on the game's GPU: 8 pipes in the
// P8_32x32_8x16 configuration, 256-byte pipe interleave, and the macro tile
// mode picked from the micro tile size (tile split 1 KiB). Bank width is 1 in
// every mode used, bank height/aspect/banks follow the macro tile table.
//
// The address, as the hardware's address library defines it: within one pipe
// and bank a macro tile holds bank_height micro tiles, so macro tiles follow
// one another micro_bytes * bank_height apart in that pipe-and-bank space;
// the slice, the macro tile, the micro tile within the bank (its row of
// micro tiles) and the element within the micro tile add up there, and the
// sum is spread over the pipes and banks 256 bytes at a time: its low byte,
// then the pipe (3 bits), the bank, and the rest above. The pipe and the
// bank come from the element's coordinates in the slice, whole (only the
// partially resident modes reduce them to the macro tile), and the bank is
// rotated by (banks / 2 - 1) a slice.
constexpr std::uint32_t kPipes = 8, kPipeBits = 3;
struct MacroMode {
    std::uint32_t bank_height, aspect, banks;
};
inline MacroMode macro_mode_for(std::uint32_t esize) {
    const std::uint32_t micro_bytes = 64 * esize;
    const std::uint32_t split = std::min<std::uint32_t>(1024, micro_bytes);
    switch (split / 64) {  // 1, 2, 4, 8, 16
    case 1: return {4, 4, 16};   // 1x4_16
    case 2: return {2, 2, 16};   // 1x2_16
    case 4: return {1, 2, 16};   // 1x1_16
    case 8: return {1, 2, 16};   // 1x1_16_dup
    default: return {1, 1, 8};   // 1x1_8
    }
}

// The bank of the element at (x, y) of slice `slice` (before the rotation's mask), from its bank tile's coordinates.
inline std::uint32_t bank_of(std::uint32_t x, std::uint32_t y, std::uint32_t slice, const MacroMode& mm) {
    std::uint32_t bh_shift = 0;
    while ((1u << bh_shift) < mm.bank_height) ++bh_shift;
    const std::uint32_t bx = x >> (3 + kPipeBits);  // bank width 1, 8 pipes
    const std::uint32_t by = y >> (3 + bh_shift);
    const std::uint32_t bx3 = bx & 1, bx4 = (bx >> 1) & 1, bx5 = (bx >> 2) & 1, bx6 = (bx >> 3) & 1;
    const std::uint32_t by3 = by & 1, by4 = (by >> 1) & 1, by5 = (by >> 2) & 1, by6 = (by >> 3) & 1;
    std::uint32_t bank = 0;
    switch (mm.banks) {
    case 16: bank = (bx3 ^ by6) | ((bx4 ^ by5 ^ by6) << 1) | ((bx5 ^ by4) << 2) | ((bx6 ^ by3) << 3); break;
    case 8: bank = (bx3 ^ by5) | ((bx4 ^ by4 ^ by5) << 1) | ((bx5 ^ by3) << 2); break;
    case 4: bank = (bx3 ^ by4) | ((bx4 ^ by3) << 1); break;
    default: bank = bx3 ^ by3; break;
    }
    return (bank ^ ((mm.banks / 2 - 1) * slice)) & (mm.banks - 1);
}
inline std::uint32_t bank_bits_of(const MacroMode& mm) { return mm.banks == 16 ? 4 : mm.banks == 8 ? 3 : mm.banks == 4 ? 2 : 1; }

inline std::size_t tiled2d_offset(std::uint32_t x, std::uint32_t y, std::uint32_t pitch_e, std::uint32_t esize, const MacroMode& mm,
                                  std::uint32_t slice = 0) {
    const std::uint32_t micro_bytes = 64 * esize;
    const std::uint32_t macro_pitch = 8 * 1 * kPipes * mm.aspect;                  // elements
    const std::uint32_t macro_height = 8 * mm.bank_height * mm.banks / mm.aspect;  // elements
    // A macro tile's share of one pipe and bank: bank_height micro tiles.
    const std::size_t macro_bytes = static_cast<std::size_t>(micro_bytes) * mm.bank_height;
    const std::uint32_t macros_per_row = std::max(1u, (pitch_e + macro_pitch - 1) / macro_pitch);
    const std::size_t macro_offset = (static_cast<std::size_t>(y / macro_height) * macros_per_row + x / macro_pitch) * macro_bytes;
    // pipe from the micro tile coordinates
    const std::uint32_t tx = x >> 3, ty = y >> 3;
    const std::uint32_t x3 = tx & 1, x4 = (tx >> 1) & 1, x5 = (tx >> 2) & 1;
    const std::uint32_t y3 = ty & 1, y4 = (ty >> 1) & 1, y5 = (ty >> 2) & 1;
    const std::uint32_t pipe = (x4 ^ y3 ^ x5) | ((x3 ^ y4) << 1) | ((x5 ^ y5) << 2);
    const std::uint32_t bank = bank_of(x, y, slice, mm), bank_bits = bank_bits_of(mm);
    // element within the micro tile, plus the micro tile within the bank tile
    const std::size_t elem = static_cast<std::size_t>(thin_index(x & 7, y & 7)) * esize +
                             static_cast<std::size_t>(ty & (mm.bank_height - 1)) * micro_bytes;
    const std::size_t total = macro_offset + elem;
    const std::size_t low = total & 255;
    const std::size_t high = (total >> 8) << (8 + kPipeBits + bank_bits);
    return high | (static_cast<std::size_t>(bank) << (8 + kPipeBits)) | (static_cast<std::size_t>(pipe) << 8) | low;
}

// The tiling modes detiled here, by their index in the game's tile mode table: 8 linear, 13 and 5 1D thin (the thin
// element order; 5 the depth mode's, the same order), 14 2D thin. The others the game's surfaces could name - 9 and 10
// (1D and 2D in the displayable element order, another order a micro tile), 0 and 2-4 (depth 2D, with tile splits of
// 64 to 1024 bytes) - are refused (false): uploaded as zeros, counted and logged, never detiled by a guess.
inline bool is_linear(std::uint32_t tiling) { return tiling == 8; }
inline bool is_1d_thin(std::uint32_t tiling) { return tiling == 13 || tiling == 5; }
inline bool is_2d_thin(std::uint32_t tiling) { return tiling == 14; }

// The GPU's untile (host/shaders/untile.comp) reads and writes 4-byte words, so it takes elements of 4, 8 and 16 bytes -
// and rows of one- and two-byte elements where they are whole words in both places: a linear level, its width, pitch
// and offsets multiples of four bytes (the movies' planes, R8 and R8G8). How many of the level's elements one of the
// shader's then stands for (its width and pitch divided by it, its element size times it): 1 for those that go as they
// are, 0 for a level it cannot take.
inline std::uint32_t gpu_elements_together(std::uint32_t tiling, std::uint32_t esize, std::uint32_t width_e, std::uint32_t pitch_e,
                                           std::uint64_t src_off, std::uint64_t dst_off, std::uint64_t src_slice_bytes,
                                           std::uint64_t dst_slice_bytes, std::uint32_t slices) {
    if (esize == 4 || esize == 8 || esize == 16) return 1;
    if ((esize != 1 && esize != 2) || !is_linear(tiling)) return 0;
    const std::uint32_t n = 4 / esize;
    if (width_e % n || pitch_e % n || ((src_off | dst_off) & 3)) return 0;
    if (slices > 1 && ((src_slice_bytes | dst_slice_bytes) & 3)) return 0;
    return n;
}

// 1D thick tiling: micro tiles of 8x8x4 elements; `src` points at the start
// of the 4-slice group and `z` is the slice within it.
inline bool untile_thick_slice(std::uint8_t* dst, const std::uint8_t* src, std::size_t src_avail, std::uint32_t width_e,
                               std::uint32_t height_e, std::uint32_t pitch_e, std::uint32_t z, std::uint32_t esize) {
    const std::uint32_t tiles_per_row = (pitch_e + 7) / 8;
    const std::size_t tile_bytes = 256ull * esize;
    for (std::uint32_t y = 0; y < height_e; ++y) {
        for (std::uint32_t x = 0; x < width_e; ++x) {
            const std::size_t tile = static_cast<std::size_t>(y / 8) * tiles_per_row + (x / 8);
            const std::size_t off = tile * tile_bytes + static_cast<std::size_t>(thick_index(x & 7, y & 7, z & 3)) * esize;
            if (off + esize > src_avail) return false;
            std::memcpy(dst + (static_cast<std::size_t>(y) * width_e + x) * esize, src + off, esize);
        }
    }
    return true;
}

// The per-element untiling: what the row form below must equal (the unit
// test, and BBHOST_UNTILE_CHECK=1 at run time). Linear and 1D levels whose
// elements reach past `src_avail` are refused (false); 2D elements past it
// are left as they are (the row form writes zeros there, into a buffer the
// callers zero first).
inline bool untile_slice_reference(std::uint8_t* dst, const std::uint8_t* src, std::size_t src_avail, std::uint32_t tiling,
                                   std::uint32_t width_e, std::uint32_t height_e, std::uint32_t pitch_e, std::uint32_t esize,
                                   std::uint32_t slice = 0) {
    if (is_linear(tiling)) {
        for (std::uint32_t y = 0; y < height_e; ++y) {
            const std::size_t off = static_cast<std::size_t>(y) * pitch_e * esize;
            if (off + static_cast<std::size_t>(width_e) * esize > src_avail) return false;
            std::memcpy(dst + static_cast<std::size_t>(y) * width_e * esize, src + off, static_cast<std::size_t>(width_e) * esize);
        }
        return true;
    }
    if (is_1d_thin(tiling)) {
        const std::uint32_t tiles_per_row = (pitch_e + 7) / 8;
        const std::size_t tile_bytes = 64ull * esize;
        for (std::uint32_t y = 0; y < height_e; ++y) {
            for (std::uint32_t x = 0; x < width_e; ++x) {
                const std::size_t tile = static_cast<std::size_t>(y / 8) * tiles_per_row + (x / 8);
                const std::size_t off = tile * tile_bytes + static_cast<std::size_t>(thin_index(x & 7, y & 7)) * esize;
                if (off + esize > src_avail) return false;
                std::memcpy(dst + (static_cast<std::size_t>(y) * width_e + x) * esize, src + off, esize);
            }
        }
        return true;
    }
    if (is_2d_thin(tiling)) {
        const MacroMode mm = macro_mode_for(esize);
        for (std::uint32_t y = 0; y < height_e; ++y) {
            for (std::uint32_t x = 0; x < width_e; ++x) {
                const std::size_t off = tiled2d_offset(x, y, pitch_e, esize, mm, slice);
                if (off + esize > src_avail) continue;  // outside the padded surface: leave black
                std::memcpy(dst + (static_cast<std::size_t>(y) * width_e + x) * esize, src + off, esize);
            }
        }
        return true;
    }
    return false;
}

inline void copy_element(std::uint8_t* dst, const std::uint8_t* src, std::uint32_t esize) {
    switch (esize) {
    case 1: *dst = *src; break;
    case 2: std::memcpy(dst, src, 2); break;
    case 4: std::memcpy(dst, src, 4); break;
    case 8: std::memcpy(dst, src, 8); break;
    case 16: std::memcpy(dst, src, 16); break;
    default: std::memcpy(dst, src, esize); break;
    }
}

// A tile row's eight elements in a 1D or 2D thin micro tile are four pairs of
// neighbours in memory: x and x + 1 (x even) differ only in the thin index's
// lowest bit. From the row's first element (kThin[ly][0]) the pairs start 0,
// 4, 16 and 20 elements on.
inline constexpr std::uint32_t kPairs[4] = {0, 4, 16, 20};

// One whole 1D tile row of E-byte elements: `t` is the tile's row start
// (tile + kThin[ly][0] * E), `out` the row's 8 elements.
template <std::uint32_t E>
inline void thin_tile_row(std::uint8_t* out, const std::uint8_t* t) {
    std::memcpy(out, t, 2 * E);
    std::memcpy(out + 2 * E, t + 4 * E, 2 * E);
    std::memcpy(out + 4 * E, t + 16 * E, 2 * E);
    std::memcpy(out + 6 * E, t + 20 * E, 2 * E);
}

// 1D thin rows [y0, y1) of E-byte elements: whole tiles a pair at a time once
// the row's last whole tile is known to be inside `src_avail`; the rest, and
// a row that reaches past it, element by element (refused as the reference
// refuses it).
template <std::uint32_t E>
inline bool thin_rows(std::uint8_t* dst, const std::uint8_t* src, std::size_t src_avail, std::uint32_t width_e, std::uint32_t pitch_e,
                      std::uint32_t y0, std::uint32_t y1) {
    const std::size_t row_bytes = static_cast<std::size_t>(width_e) * E;
    const std::size_t tiles_per_row = (pitch_e + 7) / 8;
    constexpr std::size_t kTileBytes = 64ull * E;
    const std::uint32_t whole = width_e / 8;
    for (std::uint32_t y = y0; y < y1; ++y) {
        const std::uint32_t ly = y & 7;
        const std::size_t row_tiles = static_cast<std::size_t>(y >> 3) * tiles_per_row;
        std::uint8_t* out = dst + static_cast<std::size_t>(y) * row_bytes;
        std::uint32_t x = 0;
        // The furthest byte the whole tiles of this row read: the last one's element kThin[ly][7].
        if (whole && (row_tiles + whole - 1) * kTileBytes + (static_cast<std::size_t>(kThin[ly][7]) + 1) * E <= src_avail) {
            const std::uint8_t* t = src + row_tiles * kTileBytes + static_cast<std::size_t>(kThin[ly][0]) * E;
            for (std::uint32_t tx = 0; tx < whole; ++tx, t += kTileBytes) thin_tile_row<E>(out + static_cast<std::size_t>(tx) * 8 * E, t);
            x = whole * 8;
        }
        for (; x < width_e; ++x) {
            const std::size_t off = (row_tiles + x / 8) * kTileBytes + static_cast<std::size_t>(kThin[ly][x & 7]) * E;
            if (off + E > src_avail) return false;
            copy_element(out + static_cast<std::size_t>(x) * E, src + off, E);
        }
    }
    return true;
}

// 2D thin rows [y0, y1) of `esize`-byte elements. A pair of neighbours is
// never split by the 256-byte pipe interleave: the micro tile starts on a
// multiple of 64 elements' bytes and a pair on a multiple of two, which 256
// is a multiple of for every element size up to 16 bytes - so E > 0 copies
// pairs, E == 0 (another size) goes element by element.
template <std::uint32_t E>
inline void thin2d_rows(std::uint8_t* dst, const std::uint8_t* src, std::size_t src_avail, std::uint32_t width_e, std::uint32_t pitch_e,
                        std::uint32_t esize, std::uint32_t y0, std::uint32_t y1, std::uint32_t slice) {
    if (E) esize = E;
    const std::size_t row_bytes = static_cast<std::size_t>(width_e) * esize;
    const std::uint32_t tiles_wide = (width_e + 7) / 8;
    const MacroMode mm = macro_mode_for(esize);
    const std::size_t micro_bytes = 64ull * esize;
    const std::uint32_t macro_pitch = 8 * 8 * mm.aspect;
    const std::uint32_t macro_height = 8 * mm.bank_height * mm.banks / mm.aspect;
    const std::size_t macro_bytes = micro_bytes * mm.bank_height;  // a macro tile's share of one pipe and bank
    const std::size_t macros_per_row = std::max(1u, (pitch_e + macro_pitch - 1) / macro_pitch);
    const std::uint32_t bank_bits = bank_bits_of(mm);
    for (std::uint32_t y = y0; y < y1; ++y) {
        const std::uint32_t ly = y & 7, ty = y >> 3;
        const std::uint32_t y3 = ty & 1, y4 = (ty >> 1) & 1, y5 = (ty >> 2) & 1;
        const std::size_t macro_row = static_cast<std::size_t>(y / macro_height) * macros_per_row;
        const std::size_t tile_row_bytes = static_cast<std::size_t>(ty & (mm.bank_height - 1)) * micro_bytes;
        std::uint8_t* out = dst + static_cast<std::size_t>(y) * row_bytes;
        for (std::uint32_t tx = 0; tx < tiles_wide; ++tx) {
            const std::uint32_t xs = tx * 8, xe = std::min(width_e, xs + 8);
            const std::uint32_t x3 = tx & 1, x4 = (tx >> 1) & 1, x5 = (tx >> 2) & 1;
            const std::size_t pipe = (x4 ^ y3 ^ x5) | ((x3 ^ y4) << 1) | ((x5 ^ y5) << 2);
            const std::size_t bank = bank_of(xs, y, slice, mm);
            const std::size_t macro_offset = (macro_row + xs / macro_pitch) * macro_bytes + tile_row_bytes;
            const std::size_t fixed = (bank << (8 + kPipeBits)) | (pipe << 8);
            auto at = [&](std::uint32_t e) {
                const std::size_t total = macro_offset + static_cast<std::size_t>(e) * esize;
                return ((total >> 8) << (8 + kPipeBits + bank_bits)) | fixed | (total & 255);
            };
            if (E && xe - xs == 8) {
                for (std::uint32_t k = 0; k < 4; ++k) {
                    const std::size_t off = at(kThin[ly][0] + kPairs[k]);
                    std::uint8_t* o = out + static_cast<std::size_t>(xs + 2 * k) * E;
                    if (off + 2 * E <= src_avail) {
                        std::memcpy(o, src + off, 2 * E);
                    } else {
                        // Outside the padded surface: black (staging chunks are reused, so the zeros are written).
                        if (off + E <= src_avail) std::memcpy(o, src + off, E);
                        else std::memset(o, 0, E);
                        std::memset(o + E, 0, E);
                    }
                }
                continue;
            }
            for (std::uint32_t x = xs; x < xe; ++x) {
                const std::size_t off = at(kThin[ly][x - xs]);
                if (off + esize > src_avail) {
                    std::memset(out + static_cast<std::size_t>(x) * esize, 0, esize);
                    continue;
                }
                copy_element(out + static_cast<std::size_t>(x) * esize, src + off, esize);
            }
        }
    }
}

// Rows [y0, y1) of one slice, into `dst` (the slice's rows, tightly packed).
// The same bytes as untile_slice_reference, except that 2D elements outside
// the padded surface are written as zeros. False for a mode it does not know
// and for a linear or 1D level that reaches past `src_avail`.
inline bool untile_rows(std::uint8_t* dst, const std::uint8_t* src, std::size_t src_avail, std::uint32_t tiling, std::uint32_t width_e,
                        std::uint32_t pitch_e, std::uint32_t esize, std::uint32_t y0, std::uint32_t y1, std::uint32_t slice = 0) {
    const std::size_t row_bytes = static_cast<std::size_t>(width_e) * esize;
    if (is_linear(tiling)) {
        for (std::uint32_t y = y0; y < y1; ++y) {
            const std::size_t off = static_cast<std::size_t>(y) * pitch_e * esize;
            if (off + row_bytes > src_avail) return false;
            std::memcpy(dst + static_cast<std::size_t>(y) * row_bytes, src + off, row_bytes);
        }
        return true;
    }
    if (is_1d_thin(tiling)) {
        switch (esize) {
        case 1: return thin_rows<1>(dst, src, src_avail, width_e, pitch_e, y0, y1);
        case 2: return thin_rows<2>(dst, src, src_avail, width_e, pitch_e, y0, y1);
        case 4: return thin_rows<4>(dst, src, src_avail, width_e, pitch_e, y0, y1);
        case 8: return thin_rows<8>(dst, src, src_avail, width_e, pitch_e, y0, y1);
        case 16: return thin_rows<16>(dst, src, src_avail, width_e, pitch_e, y0, y1);
        default: break;
        }
        const std::size_t tiles_per_row = (pitch_e + 7) / 8;
        const std::size_t tile_bytes = 64ull * esize;
        for (std::uint32_t y = y0; y < y1; ++y) {
            const std::uint32_t ly = y & 7;
            const std::size_t row_tiles = static_cast<std::size_t>(y >> 3) * tiles_per_row;
            std::uint8_t* out = dst + static_cast<std::size_t>(y) * row_bytes;
            for (std::uint32_t x = 0; x < width_e; ++x) {
                const std::size_t off = (row_tiles + x / 8) * tile_bytes + static_cast<std::size_t>(kThin[ly][x & 7]) * esize;
                if (off + esize > src_avail) return false;
                copy_element(out + static_cast<std::size_t>(x) * esize, src + off, esize);
            }
        }
        return true;
    }
    if (is_2d_thin(tiling)) {
        switch (esize) {
        case 1: thin2d_rows<1>(dst, src, src_avail, width_e, pitch_e, esize, y0, y1, slice); break;
        case 2: thin2d_rows<2>(dst, src, src_avail, width_e, pitch_e, esize, y0, y1, slice); break;
        case 4: thin2d_rows<4>(dst, src, src_avail, width_e, pitch_e, esize, y0, y1, slice); break;
        case 8: thin2d_rows<8>(dst, src, src_avail, width_e, pitch_e, esize, y0, y1, slice); break;
        case 16: thin2d_rows<16>(dst, src, src_avail, width_e, pitch_e, esize, y0, y1, slice); break;
        default: thin2d_rows<0>(dst, src, src_avail, width_e, pitch_e, esize, y0, y1, slice); break;
        }
        return true;
    }
    return false;
}

// Tiles a linear slice back into guest memory (the inverse of the above).
inline bool tile_slice(std::uint8_t* dst, std::size_t dst_avail, const std::uint8_t* src, std::uint32_t tiling, std::uint32_t width_e,
                       std::uint32_t height_e, std::uint32_t pitch_e, std::uint32_t esize, std::uint32_t slice = 0) {
    if (is_linear(tiling)) {
        for (std::uint32_t y = 0; y < height_e; ++y) {
            const std::size_t off = static_cast<std::size_t>(y) * pitch_e * esize;
            if (off + static_cast<std::size_t>(width_e) * esize > dst_avail) return false;
            std::memcpy(dst + off, src + static_cast<std::size_t>(y) * width_e * esize, static_cast<std::size_t>(width_e) * esize);
        }
        return true;
    }
    if (is_1d_thin(tiling)) {
        const std::uint32_t tiles_per_row = (pitch_e + 7) / 8;
        const std::size_t tile_bytes = 64ull * esize;
        for (std::uint32_t y = 0; y < height_e; ++y) {
            for (std::uint32_t x = 0; x < width_e; ++x) {
                const std::size_t tile = static_cast<std::size_t>(y / 8) * tiles_per_row + (x / 8);
                const std::size_t off = tile * tile_bytes + static_cast<std::size_t>(thin_index(x & 7, y & 7)) * esize;
                if (off + esize > dst_avail) return false;
                std::memcpy(dst + off, src + (static_cast<std::size_t>(y) * width_e + x) * esize, esize);
            }
        }
        return true;
    }
    if (is_2d_thin(tiling)) {
        const MacroMode mm = macro_mode_for(esize);
        for (std::uint32_t y = 0; y < height_e; ++y) {
            for (std::uint32_t x = 0; x < width_e; ++x) {
                const std::size_t off = tiled2d_offset(x, y, pitch_e, esize, mm, slice);
                if (off + esize > dst_avail) continue;
                std::memcpy(dst + off, src + (static_cast<std::size_t>(y) * width_e + x) * esize, esize);
            }
        }
        return true;
    }
    return false;
}

// BBHOST_TEX_DETILE, decided once the device is known: how an upload's tiled
// bytes become its image's.
enum class Mode : int {
    kCpu,      // detiled on the CPU, straight into the upload's staging
    kGpu,      // untiled by the GPU at every upload (gpu_untile.cpp), as up to v0.2.40
    kCompare,  // the CPU's feeds the image, the GPU untiles the same bytes beside it, both compared
};
// `detile`: BBHOST_TEX_DETILE (cpu, gpu, compare; null or empty: unset), `gpu_untile`: BBHOST_GPU_UNTILE (an explicit
// 1 or 2 asks for the GPU's untile, 0 for the CPU's). The CPU's is the default on every device: against the GPU's on a
// discrete and on an integrated GPU (whose video memory is the system memory a detile and a copy cross twice) it
// loaded no slower, lost less time to long frames after a load and held less video memory.
inline Mode mode_from(const char* detile, const char* gpu_untile) {
    if (detile && *detile) {
        if (!std::strcmp(detile, "gpu") || !std::strcmp(detile, "0")) return Mode::kGpu;
        if (!std::strcmp(detile, "compare") || !std::strcmp(detile, "2")) return Mode::kCompare;
        if (!std::strcmp(detile, "cpu") || !std::strcmp(detile, "1")) return Mode::kCpu;
    }
    if (gpu_untile && *gpu_untile) return gpu_untile[0] == '0' ? Mode::kCpu : Mode::kGpu;
    return Mode::kCpu;
}
inline const char* mode_name(Mode m) { return m == Mode::kGpu ? "gpu" : m == Mode::kCompare ? "compare" : "cpu"; }

}  // namespace detile
}  // namespace gpu
