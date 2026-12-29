#pragma once

// The directions of an area's lights, right on every processor and for good.
//
// An area's file gives each of its lights two angles, and once a frame the
// set of them (sub_26e0860) makes the light's direction of the angles, divides
// it by its length, and then makes the angles of that direction again and
// keeps those for the next frame. Both halves of the round are approximate.
//
// The length is made with rsqrtps, an estimate every maker of processors
// rounds its own way: for a light straight up or down two Newton steps make 1
// of it on an AMD Zen 2 and 0.99999994 on an Intel Cascade Lake, where the
// direction's y is then 1.0000001. The arcsine the game's compiler put inline
// divides, with a = |x|, by sqrt(1.0000001 - a) - 1.0000001 so that 1 still
// gives an angle. There it divides by 0, the angle is infinite, and from the
// next frame on the light has no direction and lights nothing for as long as
// the area stays. 225 of the 4,836 angles of the game's files are such ones:
// the pillars by the door of the Astral Clocktower stood dark (but not from
// v0.2.27 to v0.3.1, when a patch had the files' angles written anew every
// frame).
//
// And the arcsine is up to 0.00015 off, so the angles moved a little with
// every round. Most came to rest at once; those within a few degrees of the
// vertical crept on to it, a step a frame: at 120 fps four times as fast as
// at 30.
//
// Placed:
//   - An x past 1 counts as 1, and one past -1 as -1, at each of the 17
//     places of that arcsine: the angle a processor gets whose length comes
//     out as 1. Nothing else changes by a bit. (An eighteenth copy, the follow
//     camera's at 0x183c0b8, runs only behind a test for |x| < 1.)
//   - The set of lights keeps the angles it was given. (The files' all lie
//     within a quarter turn up or down and a half turn around, as the arcsine
//     and the arctangent would give them.)
//
// BBHOST_LIGHT_ANGLES=0: the game's own.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>

struct ElfImage;

namespace light_angles {

// Where a copy takes its |x| (Binary Ninja addresses), and the xmm register
// its x is in: vmovd eax, x; and eax, 0x7fffffff; vmovd xmm1, eax. Behind it
// nothing reads eax or the flags.
struct Site {
    std::uint32_t at;
    std::uint8_t x;
};
inline constexpr Site kSites[] = {
    {0x24b5340, 0},                  // the arcsine as a function of its own
    {0x24b53d0, 0},                  // the arccosine
    {0x263eb98, 0},                  // GX's light bank, its update (sub_263ea40)
    {0x263fbbd, 0}, {0x2640dc7, 0},  // sub_263f3a0
    {0x26dd1b7, 0},                  // sub_26dceb0, and the light set's other functions:
    {0x26dd6a4, 0}, {0x26dd898, 0}, {0x26dd9aa, 0}, {0x26ddc39, 0}, {0x26ddf82, 0}, {0x26de33e, 0}, {0x26de419, 5},
    {0x26e0a19, 0},                  // its update (sub_26e0860)
    {0x26e3574, 0}, {0x26e5f6f, 0}, {0x26e632f, 0},
};
inline constexpr std::size_t kSiteBytes = 13;

// Where the set of lights keeps the angles of the direction: vmovss [r14 +
// rbx + 0x70], xmm1; vmovss [r14 + rbx + 0x74], xmm0. In their place two nops
// as long.
inline constexpr std::uint64_t kKept = 0x26e0ac5;
inline constexpr std::uint8_t kKeptBytes[14] = {0xc4, 0xc1, 0x7a, 0x11, 0x4c, 0x1e, 0x70, 0xc4, 0xc1, 0x7a, 0x11, 0x44, 0x1e, 0x74};
inline constexpr std::uint8_t kLeftBytes[14] = {0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00};

// The bytes there.
inline void site_bytes(std::uint8_t x, std::uint8_t (&out)[kSiteBytes]) {
    constexpr std::uint8_t kBytes[kSiteBytes] = {0xc5, 0xf9, 0x7e, 0xc0, 0x25, 0xff, 0xff, 0xff, 0x7f, 0xc5, 0xf9, 0x6e, 0xc8};
    std::memcpy(out, kBytes, sizeof(out));
    out[3] = static_cast<std::uint8_t>(out[3] | x << 3);
}

inline bool rel32(std::uint64_t from_end, std::uint64_t to, std::uint8_t* out) {
    const std::int64_t d = static_cast<std::int64_t>(to) - static_cast<std::int64_t>(from_end);
    if (d < INT32_MIN || d > INT32_MAX) return false;
    const auto v = static_cast<std::int32_t>(d);
    std::memcpy(out, &v, 4);
    return true;
}

// What a stub keeps of x past 1: the sign, and the other three lanes whole.
alignas(16) inline constexpr std::uint32_t kKeep[4] = {0x80000000u, ~0u, ~0u, ~0u};

// A site's stub, written to `out` to run at `at`: what the site has, but with
// 1 < |x| <= infinity x becomes 1 of its sign and *held counts one. A NaN
// stays one. `keep_at`: where kKeep lies, 16-byte aligned; `back`: where the
// site goes on. The bytes written, kStubBytes; 0 when something is out of reach.
inline constexpr std::size_t kStubBytes = 66;
inline std::size_t stub(std::uint8_t* out, std::uint64_t at, std::uint8_t x, std::uint64_t keep_at, std::uint64_t back, const void* held) {
    std::size_t n = 0;
    const auto put = [&](std::initializer_list<std::uint8_t> b) {
        for (const std::uint8_t v : b) out[n++] = v;
    };
    const auto reg = static_cast<std::uint8_t>(x << 3);                // x as ModRM's reg
    const auto src = static_cast<std::uint8_t>(0xf8 - (x << 3));       // as the VEX prefix's first source
    const auto held_at = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(held));
    put({0xc5, 0xf9, 0x7e, static_cast<std::uint8_t>(0xc0 | reg)});    // vmovd eax, x
    put({0x25, 0xff, 0xff, 0xff, 0x7f});                               // and eax, 0x7fffffff
    put({0x3d, 0x00, 0x00, 0x80, 0x3f});                               // cmp eax, 1.0f
    put({0x76, 41});                                                   // jbe same
    put({0x3d, 0x00, 0x00, 0x80, 0x7f});                               // cmp eax, infinity
    put({0x77, 34});                                                   // ja same
    put({0x48, 0xb8});                                                 // movabs rax, held
    std::memcpy(out + n, &held_at, 8);
    n += 8;
    put({0xf0, 0xff, 0x00});                                           // lock inc dword [rax]
    put({0xb8, 0x00, 0x00, 0x80, 0x3f});                               // mov eax, 1.0f
    put({0xc5, 0xf9, 0x6e, 0xc8});                                     // vmovd xmm1, eax
    put({0xc5, src, 0x54, static_cast<std::uint8_t>(0x05 | reg)});     // vandps x, x, [rip + kKeep]
    if (!rel32(at + n + 4, keep_at, out + n)) return 0;
    n += 4;
    put({0xc5, src, 0x56, static_cast<std::uint8_t>(0xc1 | reg)});     // vorps x, x, xmm1
    put({0xc5, 0xf9, 0x6e, 0xc8});                                     // same: vmovd xmm1, eax
    put({0xe9});                                                       // jmp back
    if (!rel32(at + n + 4, back, out + n)) return 0;
    return n + 4;
}

// The jump to it, over the site's bytes.
inline bool jump(std::uint8_t (&out)[kSiteBytes], std::uint64_t site_at, std::uint64_t stub_at) {
    constexpr std::uint8_t kJump[kSiteBytes] = {0xe9, 0, 0, 0, 0, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00};  // jmp; nop
    std::memcpy(out, kJump, sizeof(out));
    return rel32(site_at + 5, stub_at, out + 1);
}

}  // namespace light_angles

void light_angles_install(ElfImage* image);
// The exit report: how often an x past 1 was held. Nothing when not placed.
void light_angles_report();
