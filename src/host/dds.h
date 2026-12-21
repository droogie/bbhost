// A texture as a DDS file: the header with the DX10 extension (the format by
// its DXGI number, which every block-compressed format the game uses has) and
// the levels in DDS order - each array layer's (or cube face's) levels in
// turn. The texture dump (BBHOST_TEX_DUMP, host/textures.cpp) writes the
// game's textures with it as they are detiled; tests/dds_test.cpp checks the
// layout. Pure functions, no Vulkan (the format comes as its DXGI number).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace gpu {
namespace dds {

// One level of one layer: where its bytes are, how many.
struct Level {
    const std::uint8_t* data;
    std::size_t bytes;
};

// The file: `levels[layer * mips + mip]`, `layers` array layers (6 a cube, faces in order), `width` x `height` the
// first level's texels, `block_bytes` an element's (a block's) size and `block` its edge in texels (4 compressed, 1
// not), for the pitch the header gives the first level.
inline std::vector<std::uint8_t> file(std::uint32_t dxgi, std::uint32_t width, std::uint32_t height, std::uint32_t mips, std::uint32_t layers,
                                      bool cube, std::uint32_t block_bytes, std::uint32_t block, const std::vector<Level>& levels) {
    std::vector<std::uint8_t> out(4 + 124 + 20);
    auto put = [&](std::size_t at, std::uint32_t v) { std::memcpy(out.data() + at, &v, 4); };
    put(0, 0x20534444u);  // "DDS "
    const std::size_t h = 4;
    put(h + 0, 124);  // dwSize
    const bool compressed = block > 1;
    // CAPS, HEIGHT, WIDTH, PIXELFORMAT, MIPMAPCOUNT, and LINEARSIZE (compressed) or PITCH
    put(h + 4, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | (compressed ? 0x80000 : 0x8));
    put(h + 8, height);
    put(h + 12, width);
    const std::uint32_t row = (width + block - 1) / block * block_bytes;
    put(h + 16, compressed ? row * ((height + block - 1) / block) : row);
    put(h + 20, 0);  // depth
    put(h + 24, mips);
    // the pixel format at +72: size 32, FOURCC, "DX10"
    put(h + 72, 32);
    put(h + 76, 0x4);
    put(h + 80, 0x30315844u);
    put(h + 104, 0x1000 | (mips > 1 ? 0x400000 | 0x8 : 0) | (cube ? 0x8 : 0));  // TEXTURE, MIPMAP + COMPLEX, COMPLEX for a cube
    put(h + 108, cube ? 0xfe00u : 0);                                                // every cube face
    const std::size_t x = 4 + 124;
    put(x + 0, dxgi);
    put(x + 4, 3);  // TEXTURE2D
    put(x + 8, cube ? 0x4 : 0);
    put(x + 12, cube ? layers / 6 : layers);
    put(x + 16, 0);
    for (const Level& l : levels) out.insert(out.end(), l.data, l.data + l.bytes);
    return out;
}

}  // namespace dds
}  // namespace gpu
