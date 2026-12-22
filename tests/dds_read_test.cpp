// The DDS reader (host/dds.h, read): the files players put in the mods folder to
// replace the game's textures are untrusted input. Good files of every accepted
// format - with the DX10 header and with the legacy FourCCs and masks - read to
// the format, size, levels, layers and level offsets they hold; every shorter
// prefix of a good file, oversized and zero sides, too many levels or layers,
// volumes, partial cubes, a zero-length file and random headers are refused,
// and nothing is read outside the bytes handed over. Built under ASan and UBSan
// as well (tools: cmake -DCMAKE_CXX_FLAGS=-fsanitize=address,undefined), where
// an over-read would stop it.
#include "host/dds.h"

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

using gpu::dds::Info;
using gpu::dds::Level;
using gpu::dds::Refusal;

void put(std::vector<std::uint8_t>& f, std::size_t at, std::uint32_t v) { std::memcpy(f.data() + at, &v, 4); }

// Read from a copy of exactly the bytes given, so ASan sees any read past them.
Refusal read_exact(const std::vector<std::uint8_t>& f, std::size_t n, std::uint64_t file_size, Info* out) {
    std::vector<std::uint8_t> copy(f.begin(), f.begin() + static_cast<std::ptrdiff_t>(n));
    return gpu::dds::read(copy.empty() ? nullptr : copy.data(), copy.size(), file_size, out);
}
Refusal read_all(const std::vector<std::uint8_t>& f, Info* out) { return read_exact(f, f.size(), f.size(), out); }

// A DX10 file with the writer: `levels` levels of each of `layers` layers, each level's bytes its index.
std::vector<std::uint8_t> dx10(std::uint32_t dxgi, std::uint32_t w, std::uint32_t h, std::uint32_t mips, std::uint32_t layers, bool cube) {
    std::uint32_t block = 1;
    const std::uint32_t bb = gpu::dds::format_block_bytes(dxgi, &block);
    std::vector<std::vector<std::uint8_t>> keep;
    std::vector<Level> levels;
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        for (std::uint32_t l = 0; l < mips; ++l) {
            const std::uint32_t lw = w >> l ? w >> l : 1, lh = h >> l ? h >> l : 1;
            keep.emplace_back(static_cast<std::size_t>((lw + block - 1) / block) * ((lh + block - 1) / block) * bb,
                              static_cast<std::uint8_t>(layer * 16 + l));
        }
    }
    for (const auto& k : keep) levels.push_back(Level{k.data(), k.size()});
    return gpu::dds::file(dxgi, w, h, mips, layers, cube, bb, block, levels);
}

// A legacy file (no DX10 header): the pixel format by FourCC or by masks, `bytes` of texel data after the header.
std::vector<std::uint8_t> legacy(std::uint32_t w, std::uint32_t h, std::uint32_t mips, std::uint32_t fourcc, std::uint32_t rmask,
                                 std::uint32_t bmask, std::uint32_t caps2, std::size_t bytes) {
    std::vector<std::uint8_t> f(4 + 124 + bytes, 0x5a);
    std::memset(f.data(), 0, 128);
    put(f, 0, 0x20534444u);
    put(f, 4, 124);
    put(f, 4 + 4, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000);
    put(f, 4 + 8, h);
    put(f, 4 + 12, w);
    put(f, 4 + 24, mips);
    put(f, 4 + 72, 32);
    if (fourcc) {
        put(f, 4 + 76, 0x4);
        put(f, 4 + 80, fourcc);
    } else {
        put(f, 4 + 76, 0x40 | 0x1);  // RGB, ALPHAPIXELS
        put(f, 4 + 84, 32);
        put(f, 4 + 88, rmask);
        put(f, 4 + 92, 0xff00u);
        put(f, 4 + 96, bmask);
        put(f, 4 + 100, 0xff000000u);
    }
    put(f, 4 + 104, 0x1000);
    put(f, 4 + 108, caps2);
    return f;
}

// Every shorter prefix of a good file is refused, and the whole of it with a file length one short.
void truncations(const std::vector<std::uint8_t>& f) {
    Info i;
    for (std::size_t n = 0; n < f.size(); ++n) {
        const Refusal r = read_exact(f, n, n, &i);
        CHECK(r == Refusal::kShort || r == Refusal::kTruncated);
        CHECK(i.data_bytes == 0);
    }
    CHECK(read_exact(f, f.size() - 1, f.size() - 1, &i) == Refusal::kTruncated);
    // The header whole but a file shorter than its levels (the length known apart from the bytes read).
    CHECK(read_exact(f, 148 < f.size() ? 148 : f.size(), f.size() - 1, &i) != Refusal::kNone);
}

}  // namespace

int main() {
    Info i;
    // ---- Good files ----
    // Every accepted DXGI format, DX10 header: 37x19 with 6 levels (37x19 down to 1x1 is 6), 2 layers.
    const std::uint32_t formats[] = {70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 94, 95, 96, 97, 98, 99, 28, 29, 87, 91};
    for (std::uint32_t dxgi : formats) {
        const std::vector<std::uint8_t> f = dx10(dxgi, 37, 19, 6, 2, false);
        CHECK(read_all(f, &i) == Refusal::kNone);
        CHECK(i.dxgi == dxgi && i.width == 37 && i.height == 19 && i.levels == 6 && i.layers == 2 && !i.cube);
        CHECK(i.data_offset == 148 && i.data_offset + i.data_bytes == f.size());
        // Each level starts where the writer put it: its bytes are its layer * 16 + level.
        for (std::uint32_t layer = 0; layer < 2; ++layer) {
            for (std::uint32_t l = 0; l < 6; ++l) {
                const std::uint64_t at = gpu::dds::level_offset(i, layer, l);
                CHECK(at + gpu::dds::level_bytes(i, l) <= f.size());
                CHECK(f[at] == layer * 16 + l && f[at + gpu::dds::level_bytes(i, l) - 1] == layer * 16 + l);
            }
        }
        CHECK(gpu::dds::fits(i, f.size()) && !gpu::dds::fits(i, f.size() - 1));
    }
    // A BC7 cube with its chain (64x64, 7 levels), and two cubes in an array: 6 and 12 layers.
    {
        std::vector<std::uint8_t> f = dx10(98, 64, 64, 7, 6, true);
        CHECK(read_all(f, &i) == Refusal::kNone && i.cube && i.layers == 6 && i.levels == 7);
        f = dx10(71, 16, 16, 1, 12, true);
        CHECK(read_all(f, &i) == Refusal::kNone && i.cube && i.layers == 12);
    }
    // Mip count 0 is one level; the largest size taken, one level of BC1 (128 MiB).
    {
        std::vector<std::uint8_t> f = dx10(71, 8, 8, 1, 1, false);
        put(f, 4 + 24, 0);
        CHECK(read_all(f, &i) == Refusal::kNone && i.levels == 1);
        std::vector<std::uint8_t> h(148);
        std::memcpy(h.data(), f.data(), 148);
        put(h, 4 + 8, 16384);
        put(h, 4 + 12, 16384);
        const std::uint64_t bytes = std::uint64_t{16384 / 4} * (16384 / 4) * 8;
        CHECK(read_exact(h, 148, 148 + bytes, &i) == Refusal::kNone && i.data_bytes == bytes);
        CHECK(read_exact(h, 148, 148 + bytes - 1, &i) == Refusal::kTruncated);
    }
    // Legacy headers: the FourCCs, RGBA and BGRA masks, and a legacy cube.
    {
        struct { std::uint32_t fourcc, dxgi, bb; } fcc[] = {{0x31545844u, 71, 8},  {0x32545844u, 74, 16}, {0x33545844u, 74, 16},
                                                           {0x34545844u, 77, 16}, {0x35545844u, 77, 16}, {0x31495441u, 80, 8},
                                                           {0x55344342u, 80, 8},  {0x53344342u, 81, 8},  {0x32495441u, 83, 16},
                                                           {0x55354342u, 83, 16}, {0x53354342u, 84, 16}};
        for (const auto& c : fcc) {
            const std::size_t bytes = (16 / 4) * (8 / 4) * c.bb + (8 / 4) * (4 / 4) * c.bb;  // 16x8 and 8x4
            const std::vector<std::uint8_t> f = legacy(16, 8, 2, c.fourcc, 0, 0, 0, bytes);
            CHECK(read_all(f, &i) == Refusal::kNone && i.dxgi == c.dxgi && i.data_offset == 128 && i.data_bytes == bytes);
            truncations(f);
        }
        std::vector<std::uint8_t> f = legacy(5, 3, 1, 0, 0xffu, 0xff0000u, 0, 5 * 3 * 4);
        CHECK(read_all(f, &i) == Refusal::kNone && i.dxgi == 28 && i.block == 1 && i.block_bytes == 4);
        f = legacy(5, 3, 1, 0, 0xff0000u, 0xffu, 0, 5 * 3 * 4);
        CHECK(read_all(f, &i) == Refusal::kNone && i.dxgi == 87);
        f = legacy(8, 8, 1, 0x31545844u, 0, 0, 0x200 | 0xfc00, 6 * 2 * 2 * 8);
        CHECK(read_all(f, &i) == Refusal::kNone && i.cube && i.layers == 6);
        truncations(f);
    }
    // ---- Refused ----
    {
        const std::vector<std::uint8_t> good = dx10(98, 64, 32, 7, 1, false);
        truncations(good);
        CHECK(read_exact(good, 0, 0, &i) == Refusal::kShort);  // a zero-length file
        CHECK(gpu::dds::read(nullptr, 0, 0, &i) == Refusal::kShort);
        auto with = [&](std::size_t at, std::uint32_t v) {
            std::vector<std::uint8_t> f = good;
            put(f, at, v);
            return f;
        };
        CHECK(read_all(with(0, 0x20534445u), &i) == Refusal::kMagic);
        CHECK(read_all(with(4, 120), &i) == Refusal::kMagic);
        CHECK(read_all(with(4 + 72, 24), &i) == Refusal::kMagic);
        CHECK(read_all(with(4 + 12, 0), &i) == Refusal::kSize);       // width 0
        CHECK(read_all(with(4 + 8, 0), &i) == Refusal::kSize);        // height 0
        CHECK(read_all(with(4 + 12, 16385), &i) == Refusal::kSize);
        CHECK(read_all(with(4 + 8, 0xffffffffu), &i) == Refusal::kSize);
        CHECK(read_all(with(4 + 24, 8), &i) == Refusal::kLevels);      // 64x32 has 7
        CHECK(read_all(with(4 + 24, 16), &i) == Refusal::kLevels);
        CHECK(read_all(with(4 + 24, 0xffffffffu), &i) == Refusal::kLevels);
        CHECK(read_all(with(4 + 20, 2), &i) == Refusal::kDimension);   // depth
        CHECK(read_all(with(128, 2), &i) == Refusal::kFormat);         // R32G32B32A32_FLOAT
        CHECK(read_all(with(128, 0), &i) == Refusal::kFormat);
        CHECK(read_all(with(132, 4), &i) == Refusal::kDimension);      // TEXTURE3D
        CHECK(read_all(with(132, 2), &i) == Refusal::kDimension);      // TEXTURE1D
        CHECK(read_all(with(140, 0), &i) == Refusal::kLayers);
        CHECK(read_all(with(140, 2049), &i) == Refusal::kLayers);
        CHECK(read_all(with(140, 0xffffffffu), &i) == Refusal::kLayers);
        CHECK(read_all(with(140, 2), &i) == Refusal::kTruncated);      // a second layer the file does not hold
        CHECK(read_all(with(136, 4), &i) == Refusal::kDimension);      // a cube that is not square
        {
            std::vector<std::uint8_t> f = dx10(98, 64, 64, 1, 6, true);
            put(f, 140, 342);  // 342 cubes: 2052 faces
            CHECK(read_all(f, &i) == Refusal::kLayers);
        }
        // Too many bytes: 16384 x 16384 RGBA8 with its chain, 2048 layers - refused before any length is trusted.
        {
            std::vector<std::uint8_t> f = dx10(28, 4, 4, 1, 1, false);
            f.resize(148);
            put(f, 4 + 8, 16384);
            put(f, 4 + 12, 16384);
            put(f, 4 + 24, 15);
            put(f, 140, 2048);
            CHECK(read_exact(f, 148, ~std::uint64_t{0}, &i) == Refusal::kTooBig);
        }
        // A legacy volume and a partial cube; legacy formats not taken.
        CHECK(read_all(legacy(8, 8, 1, 0x31545844u, 0, 0, 0x200000, 32), &i) == Refusal::kDimension);
        CHECK(read_all(legacy(8, 8, 1, 0x31545844u, 0, 0, 0x200 | 0x400, 32), &i) == Refusal::kDimension);
        CHECK(read_all(legacy(8, 8, 1, 113, 0, 0, 0, 512), &i) == Refusal::kFormat);  // D3DFMT_A16B16G16R16F
        CHECK(read_all(legacy(8, 8, 1, 0, 0xffu, 0xffu, 0, 256), &i) == Refusal::kFormat);
        // A DX10 header cut off after the legacy one.
        CHECK(read_exact(good, 140, 140, &i) == Refusal::kShort);
    }
    // ---- Random headers ----
    // "DDS " and the two sizes fixed (to get past the first check), every other byte of the 148 random, the file length
    // random up to 64 KiB past the header: whatever is taken must lie inside the file.
    {
        std::mt19937_64 rng(0x7e541u);
        int taken = 0;
        for (int k = 0; k < 200000; ++k) {
            std::vector<std::uint8_t> f(148);
            for (auto& b : f) b = static_cast<std::uint8_t>(rng());
            put(f, 0, 0x20534444u);
            put(f, 4, 124);
            put(f, 4 + 72, 32);
            if (k & 1) {  // half with small sides, levels and layers, so some are taken
                put(f, 4 + 8, 1 + static_cast<std::uint32_t>(rng() % 64));
                put(f, 4 + 12, 1 + static_cast<std::uint32_t>(rng() % 64));
                put(f, 4 + 20, static_cast<std::uint32_t>(rng() % 2));
                put(f, 4 + 24, static_cast<std::uint32_t>(rng() % 8));
                put(f, 4 + 76, (k & 2) ? 0x4u : 0x41u);
                put(f, 4 + 80, (k & 4) ? 0x30315844u : 0x35545844u);
                put(f, 128, formats[rng() % (sizeof(formats) / sizeof(formats[0]))]);
                put(f, 132, 3);
                put(f, 140, 1 + static_cast<std::uint32_t>(rng() % 4));
            }
            const std::size_t n = static_cast<std::size_t>(rng() % 149);
            const std::uint64_t file = n + rng() % 65536;
            if (read_exact(f, n, file, &i) == Refusal::kNone) {
                ++taken;
                CHECK(i.width >= 1 && i.width <= 16384 && i.height >= 1 && i.height <= 16384);
                CHECK(i.levels >= 1 && i.levels <= 15 && i.layers >= 1 && i.layers <= 2048);
                CHECK(i.data_offset + i.data_bytes <= file);
                CHECK(gpu::dds::level_offset(i, i.layers - 1, i.levels - 1) + gpu::dds::level_bytes(i, i.levels - 1) ==
                      i.data_offset + i.data_bytes);
            }
        }
        CHECK(taken > 0);
        std::printf("dds_read_test: %d of 200000 random headers taken, every one inside its file\n", taken);
    }
    if (g_failures) {
        std::fprintf(stderr, "dds_read_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("dds_read_test: ok\n");
    return 0;
}
