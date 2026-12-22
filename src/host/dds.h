// A texture as a DDS file: the header with the DX10 extension (the format by
// its DXGI number, which every block-compressed format the game uses has) and
// the levels in DDS order - each array layer's (or cube face's) levels in
// turn. The texture dump (BBHOST_TEX_DUMP, host/textures.cpp) writes the
// game's textures with it as they are detiled; tests/dds_test.cpp checks the
// layout. Pure functions, no Vulkan (the format comes as its DXGI number).
//
// The reader (read, below) takes the files players put in the mods folder to
// replace the game's textures: untrusted input. It checks every field it uses
// in 64-bit arithmetic against fixed bounds and against the file's length, and
// takes no size from the header that it cannot work out itself (the pitch and
// linear size fields are not read). tests/dds_read_test.cpp runs it over good
// files of every accepted format and over truncated, oversized, zero-sized and
// random headers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace gpu {
namespace dds {

// ---- The reader ----

// What a replacement may be: a 2D texture, an array of them, or cubes, from 1 to kMaxEdge texels on a side, with its
// whole chain or the top of it (at most kMaxLevels levels), at most kMaxLayers layers (a cube's six faces count six),
// and at most kMaxBytes of texels in all.
constexpr std::uint32_t kMaxEdge = 16384;
constexpr std::uint32_t kMaxLevels = 15;  // 16384 to 1
constexpr std::uint32_t kMaxLayers = 2048;
constexpr std::uint64_t kMaxBytes = std::uint64_t{2} << 30;
constexpr std::uint32_t kMagic = 0x20534444u;  // "DDS "
constexpr std::uint64_t kHeaderBytes = 4 + 124;  // the magic and DDS_HEADER
constexpr std::uint64_t kDx10Bytes = 20;         // DDS_HEADER_DXT10

// Why a file was not taken.
enum class Refusal : std::uint8_t {
    kNone = 0,
    kShort,      // shorter than its header
    kMagic,      // not "DDS " with a 124-byte header and a 32-byte pixel format
    kFormat,     // a format not accepted (accepted: BC1-BC7, R8G8B8A8 and B8G8R8A8)
    kDimension,  // a volume, a 1D texture, or a cube without its six faces
    kSize,       // a side of 0 or past kMaxEdge
    kLevels,     // more levels than kMaxLevels or than the size has
    kLayers,     // no layers, or more than kMaxLayers
    kTooBig,     // more than kMaxBytes of texels
    kTruncated,  // its levels run past the end of the file
    kCount
};
inline const char* refusal_text(Refusal r) {
    switch (r) {
    case Refusal::kNone: return "taken";
    case Refusal::kShort: return "shorter than its header";
    case Refusal::kMagic: return "not a DDS file";
    case Refusal::kFormat: return "a format not taken (BC1-BC7, R8G8B8A8, B8G8R8A8 are)";
    case Refusal::kDimension: return "a volume, a 1D texture or a partial cube";
    case Refusal::kSize: return "a side of 0 or past 16384";
    case Refusal::kLevels: return "more levels than its size has";
    case Refusal::kLayers: return "no layers or too many";
    case Refusal::kTooBig: return "more than 2 GiB of texels";
    case Refusal::kTruncated: return "its levels run past the end of the file";
    default: return "?";
    }
}

// A file's texture as read: its format by DXGI number (a legacy header's FourCC or masks mapped to one), the first
// level's size, the levels and layers it holds, where they start and how many bytes they take.
struct Info {
    std::uint32_t dxgi = 0;
    std::uint32_t width = 0, height = 0;
    std::uint32_t levels = 0;
    std::uint32_t layers = 0;      // array layers; a cube's faces counted one a layer (6 a cube)
    bool cube = false;
    std::uint32_t block = 1;       // the block's edge in texels: 4 compressed, 1 not
    std::uint32_t block_bytes = 0; // a block's (or a texel's) bytes
    std::uint64_t data_offset = 0; // where the first layer's first level starts
    std::uint64_t data_bytes = 0;  // every layer's levels
};

// The formats taken, by DXGI number: the block edge and bytes, and whether it is a typeless one read as UNORM. 0 bytes:
// not taken.
inline std::uint32_t format_block_bytes(std::uint32_t dxgi, std::uint32_t* block) {
    *block = 4;
    switch (dxgi) {
    case 70: case 71: case 72:  // BC1 typeless, UNORM, SRGB
    case 79: case 80: case 81:  // BC4 typeless, UNORM, SNORM
        return 8;
    case 73: case 74: case 75:  // BC2
    case 76: case 77: case 78:  // BC3
    case 82: case 83: case 84:  // BC5 typeless, UNORM, SNORM
    case 94: case 95: case 96:  // BC6H typeless, UF16, SF16
    case 97: case 98: case 99:  // BC7 typeless, UNORM, SRGB
        return 16;
    case 28: case 29:  // R8G8B8A8 UNORM, SRGB
    case 87: case 91:  // B8G8R8A8 UNORM, SRGB
        *block = 1;
        return 4;
    default:
        *block = 1;
        return 0;
    }
}

// One level's bytes in one layer (64-bit: a 16384 x 16384 level of 4-byte texels is 1 GiB).
inline std::uint64_t level_bytes(const Info& i, std::uint32_t level) {
    const std::uint64_t w = i.width >> level ? i.width >> level : 1, h = i.height >> level ? i.height >> level : 1;
    return ((w + i.block - 1) / i.block) * ((h + i.block - 1) / i.block) * i.block_bytes;
}
// A layer's levels.
inline std::uint64_t layer_bytes(const Info& i) {
    std::uint64_t n = 0;
    for (std::uint32_t l = 0; l < i.levels; ++l) n += level_bytes(i, l);
    return n;
}
// Where layer `layer`'s level `level` starts in the file (DDS order: each layer's levels in turn).
inline std::uint64_t level_offset(const Info& i, std::uint32_t layer, std::uint32_t level) {
    std::uint64_t at = i.data_offset + static_cast<std::uint64_t>(layer) * layer_bytes(i);
    for (std::uint32_t l = 0; l < level; ++l) at += level_bytes(i, l);
    return at;
}
// Whether every level lies inside a file `file_size` bytes long: true at the index for the length then, and asked
// again of the length when the levels are read (the file may have changed since).
inline bool fits(const Info& i, std::uint64_t file_size) {
    return i.data_offset <= file_size && i.data_bytes <= file_size - i.data_offset;
}

// The header of a DDS file `file_size` bytes long, from its first `n` bytes at `p` (the first 148 bytes are enough;
// fewer only where the file is that short). Nothing is read past p + n.
inline Refusal read(const std::uint8_t* p, std::size_t n, std::uint64_t file_size, Info* out) {
    *out = Info{};
    if (n > file_size) n = static_cast<std::size_t>(file_size);
    if (!p || n < kHeaderBytes) return Refusal::kShort;
    auto u32 = [&](std::uint64_t at) {
        std::uint32_t v = 0;
        std::memcpy(&v, p + at, 4);
        return v;
    };
    if (u32(0) != kMagic || u32(4) != 124 || u32(4 + 72) != 32) return Refusal::kMagic;
    const std::uint32_t height = u32(4 + 8), width = u32(4 + 12), depth = u32(4 + 20), mips = u32(4 + 24);
    const std::uint32_t pf_flags = u32(4 + 76), fourcc = u32(4 + 80), bits = u32(4 + 84);
    const std::uint32_t rmask = u32(4 + 88), gmask = u32(4 + 92), bmask = u32(4 + 96), amask = u32(4 + 100);
    const std::uint32_t caps2 = u32(4 + 108);
    Info i;
    std::uint32_t array = 1;
    if ((pf_flags & 0x4) && fourcc == 0x30315844u) {  // "DX10"
        if (n < kHeaderBytes + kDx10Bytes) return Refusal::kShort;
        const std::uint32_t dxgi = u32(128), dim = u32(132), misc = u32(136);
        array = u32(140);
        if (dim != 3) return Refusal::kDimension;  // TEXTURE2D only
        i.dxgi = dxgi;
        i.cube = (misc & 0x4) != 0;
        i.data_offset = kHeaderBytes + kDx10Bytes;
    } else {
        if (caps2 & 0x200000) return Refusal::kDimension;  // a volume
        if (caps2 & 0x200) {                               // a cube: all six faces or none
            if ((caps2 & 0xfc00) != 0xfc00) return Refusal::kDimension;
            i.cube = true;
        }
        if (pf_flags & 0x4) {
            switch (fourcc) {
            case 0x31545844u: i.dxgi = 71; break;                     // DXT1
            case 0x32545844u: case 0x33545844u: i.dxgi = 74; break;  // DXT2, DXT3
            case 0x34545844u: case 0x35545844u: i.dxgi = 77; break;  // DXT4, DXT5
            case 0x31495441u: case 0x55344342u: i.dxgi = 80; break;  // ATI1, BC4U
            case 0x53344342u: i.dxgi = 81; break;                     // BC4S
            case 0x32495441u: case 0x55354342u: i.dxgi = 83; break;  // ATI2, BC5U
            case 0x53354342u: i.dxgi = 84; break;                     // BC5S
            default: return Refusal::kFormat;
            }
        } else if ((pf_flags & 0x40) && bits == 32 && amask == 0xff000000u && gmask == 0xff00u) {
            if (rmask == 0xffu && bmask == 0xff0000u) i.dxgi = 28;       // R8G8B8A8
            else if (rmask == 0xff0000u && bmask == 0xffu) i.dxgi = 87;  // B8G8R8A8
            else return Refusal::kFormat;
        } else {
            return Refusal::kFormat;
        }
        i.data_offset = kHeaderBytes;
    }
    i.block_bytes = format_block_bytes(i.dxgi, &i.block);
    if (!i.block_bytes) return Refusal::kFormat;
    if (depth > 1) return Refusal::kDimension;
    if (width < 1 || height < 1 || width > kMaxEdge || height > kMaxEdge) return Refusal::kSize;
    i.width = width;
    i.height = height;
    std::uint32_t most = 1;  // the levels the size has: down to 1 x 1
    for (std::uint32_t e = width > height ? width : height; e > 1; e >>= 1) ++most;
    i.levels = mips ? mips : 1;
    if (i.levels > kMaxLevels || i.levels > most) return Refusal::kLevels;
    if (array < 1 || array > kMaxLayers) return Refusal::kLayers;
    const std::uint64_t layers = static_cast<std::uint64_t>(array) * (i.cube ? 6 : 1);
    if (layers > kMaxLayers) return Refusal::kLayers;
    if (i.cube && width != height) return Refusal::kDimension;
    i.layers = static_cast<std::uint32_t>(layers);
    const std::uint64_t one = layer_bytes(i);  // bounded: at most kMaxLevels levels of a kMaxEdge square of 4-byte texels
    if (one > kMaxBytes || one * layers > kMaxBytes) return Refusal::kTooBig;
    i.data_bytes = one * layers;
    if (!fits(i, file_size)) return Refusal::kTruncated;
    *out = i;
    return Refusal::kNone;
}

// ---- The writer ----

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
