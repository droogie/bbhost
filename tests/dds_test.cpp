// The texture dump's DDS files (host/dds.h): the header's fields where the
// format's readers look for them, the DX10 extension, a cube's flags and
// count, and the levels in DDS order (each layer's levels in turn) from the
// layer-and-level list the dump hands over.
#include "host/dds.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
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

std::uint32_t at(const std::vector<std::uint8_t>& f, std::size_t off) {
    std::uint32_t v = 0;
    std::memcpy(&v, f.data() + off, 4);
    return v;
}

}  // namespace

int main() {
    using gpu::dds::Level;
    // A BC7 64x32 texture with 3 levels: 16x8, 8x4 and 4x2 blocks of 16 bytes.
    std::vector<std::uint8_t> l0(16 * 8 * 16, 0xa0), l1(8 * 4 * 16, 0xa1), l2(4 * 2 * 16, 0xa2);
    const std::vector<std::uint8_t> f =
        gpu::dds::file(98, 64, 32, 3, 1, false, 16, 4, {Level{l0.data(), l0.size()}, Level{l1.data(), l1.size()}, Level{l2.data(), l2.size()}});
    CHECK(f.size() == 4 + 124 + 20 + l0.size() + l1.size() + l2.size());
    CHECK(at(f, 0) == 0x20534444u);           // "DDS "
    CHECK(at(f, 4) == 124);                   // dwSize
    CHECK((at(f, 8) & 0x100f) == 0x1007);     // CAPS, HEIGHT, WIDTH, PIXELFORMAT; not PITCH
    CHECK((at(f, 8) & 0xa0000) == 0xa0000);   // MIPMAPCOUNT, LINEARSIZE
    CHECK(at(f, 12) == 32 && at(f, 16) == 64);  // height, width
    CHECK(at(f, 20) == l0.size());            // the first level's bytes
    CHECK(at(f, 28) == 3);                    // mip count
    CHECK(at(f, 76) == 32 && at(f, 80) == 0x4 && at(f, 84) == 0x30315844u);  // pixel format: size, FOURCC, "DX10"
    CHECK(at(f, 108) == (0x1000u | 0x400000u | 0x8u));  // TEXTURE, MIPMAP, COMPLEX
    CHECK(at(f, 112) == 0);                   // not a cube
    CHECK(at(f, 128) == 98 && at(f, 132) == 3 && at(f, 136) == 0 && at(f, 140) == 1);  // BC7, TEXTURE2D, no flags, one layer
    CHECK(f[148] == 0xa0 && f[148 + l0.size()] == 0xa1 && f[148 + l0.size() + l1.size()] == 0xa2 && f.back() == 0xa2);

    // An uncompressed R8G8B8A8 5x3, one level: the pitch, not a linear size.
    std::vector<std::uint8_t> px(5 * 3 * 4, 7);
    const std::vector<std::uint8_t> g = gpu::dds::file(28, 5, 3, 1, 1, false, 4, 1, {Level{px.data(), px.size()}});
    CHECK((at(g, 8) & 0x8) && !(at(g, 8) & 0x80000));
    CHECK(at(g, 20) == 20);  // 5 texels of 4 bytes
    CHECK(at(g, 108) == 0x1000u);

    // A cube of BC1 8x8, one level, six faces in order: the cube's flags and one cube in the DX10 header.
    std::vector<std::vector<std::uint8_t>> faces;
    std::vector<Level> levels;
    for (int i = 0; i < 6; ++i) faces.emplace_back(2 * 2 * 8, static_cast<std::uint8_t>(0xc0 + i));
    for (const auto& face : faces) levels.push_back({face.data(), face.size()});
    const std::vector<std::uint8_t> c = gpu::dds::file(71, 8, 8, 1, 6, true, 8, 4, levels);
    CHECK(at(c, 112) == 0xfe00u);              // CUBEMAP and every face
    CHECK((at(c, 108) & 0x8) != 0);            // COMPLEX
    CHECK(at(c, 136) == 0x4 && at(c, 140) == 1);  // TEXTURECUBE, one cube
    for (int i = 0; i < 6; ++i) CHECK(c[148 + i * 32] == 0xc0 + i);

    if (g_failures) {
        std::fprintf(stderr, "dds_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("dds_test: ok\n");
    return 0;
}
