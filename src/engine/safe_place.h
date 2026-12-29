#pragma once

// The player's last safe place, kept by game time instead of by frames.
//
// While the player stands on ground that counts, the in-game update
// (sub_1d3ac10, at 0x1d4183d) puts where they are into a ring of five, once a
// frame - MoveMapStep's +0x170 how many it holds, +0x174 the newest, +0x180
// the places: position, direction, the map and its area - and makes the
// oldest of the five GameStateMan's last safe place (+0x15b0 to +0x15e0). A
// save keeps that one, and Continue puts the character back to it. At the
// game's 30 it is where they were 0.13 s before: half a metre back from an
// edge they run off. At 60 it was half as far, and at 240 seven centimetres.
//
// Placed, a frame puts its place into the ring only where it begins a 30 fps
// frame of game time (frame_clock::ticks30: every frame at 30, every other
// one at 60), so the oldest of the five is as old as at 30 at every rate.
//
// BBHOST_SAFE_PLACE_STEP=0: a place every frame, as before.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>

struct ElfImage;

namespace safe_place {

// The game's code (Binary Ninja addresses): where the push begins, with xmm0
// the frame's step, eax and r14d the area and the map and rcx free; where it
// goes on behind the two instructions the jump to the stub takes; and where
// the ring's count is looked at, below 2 of it nothing being written.
inline constexpr std::uint64_t kPush = 0x1d4183d, kPushOn = 0x1d41845, kCounted = 0x1d41915;
// vmovdqa xmm2, xmm0; mov rcx, [rbx + 0x58]
inline constexpr std::uint8_t kPushBytes[] = {0xc5, 0xf9, 0x6f, 0xd0, 0x48, 0x8b, 0x4b, 0x58};
// cmp ecx, 2; vmovdqa xmm0, xmm2; lea r15, [rip + 0x3bf97fd]; jl 0x1d419ca
inline constexpr std::uint8_t kCountedBytes[] = {0x83, 0xf9, 0x02, 0xc5, 0xf9, 0x6f, 0xc2, 0x4c, 0x8d, 0x3d,
                                                 0xfd, 0x97, 0xbf, 0x03, 0x0f, 0x8c, 0xa1, 0x00, 0x00, 0x00};

inline bool rel32(std::uint64_t from_end, std::uint64_t to, std::uint8_t* out) {
    const std::int64_t d = static_cast<std::int64_t>(to) - static_cast<std::int64_t>(from_end);
    if (d < INT32_MIN || d > INT32_MAX) return false;
    const auto v = static_cast<std::int32_t>(d);
    std::memcpy(out, &v, 4);
    return true;
}

// The stub, written to `out` to run at `at`: with *ticks 0 on to kCounted with
// a count of 0 (nothing put in, nothing written), else the push as the game
// has it. `slide`: what the image's addresses lie above the ones here. The
// bytes written, kStubBytes; 0 when a jump does not reach.
inline constexpr std::size_t kStubBytes = 39;
inline std::size_t stub(std::uint8_t* out, std::uint64_t at, std::uint64_t slide, const void* ticks) {
    std::size_t n = 0;
    const auto put = [&](std::initializer_list<std::uint8_t> b) {
        for (const std::uint8_t x : b) out[n++] = x;
    };
    const auto ticks_at = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ticks));
    put({0x48, 0xb9});  // movabs rcx, ticks
    std::memcpy(out + n, &ticks_at, 8);
    n += 8;
    put({0x83, 0x39, 0x00});              // cmp dword [rcx], 0
    put({0x74, sizeof(kPushBytes) + 5});  // je past the push
    std::memcpy(out + n, kPushBytes, sizeof(kPushBytes));
    n += sizeof(kPushBytes);
    put({0xe9});  // jmp kPushOn
    if (!rel32(at + n + 4, slide + kPushOn, out + n)) return 0;
    n += 4;
    put({0xc5, 0xf9, 0x6f, 0xd0});  // vmovdqa xmm2, xmm0: the step, which kCounted takes back
    put({0x31, 0xc9});              // xor ecx, ecx
    put({0xe9});                    // jmp kCounted
    if (!rel32(at + n + 4, slide + kCounted, out + n)) return 0;
    return n + 4;
}

// The jump to it, over kPushBytes.
inline bool jump(std::uint8_t (&out)[sizeof(kPushBytes)], std::uint64_t slide, std::uint64_t stub_at) {
    std::memset(out, 0x90, sizeof(out));
    out[0] = 0xe9;
    return rel32(slide + kPush + 5, stub_at, out + 1);
}

}  // namespace safe_place

// At a converted rate, the frame clock published (engine/frame_rate.cpp).
// False, and nothing changed, where the code is not the game's.
bool safe_place_install(ElfImage* image);
