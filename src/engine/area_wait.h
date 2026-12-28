#pragma once

// The wait between the last of an old area and the first of a new one.
//
// The world lets an area's files be asked for only once nothing is left of
// those no longer wanted, and then 0.1 s later still: its update (sub_1965450,
// once a frame) sets a countdown (+0x2b28) back to 0.1 s (+0x2b2c) while
// something of an old area is there, takes the frame's time off it otherwise,
// and tells every area to hold until it is down. At the console's 30 frames a
// second that is three frames, for what the game gives back some frames after
// it has let go of it.
//
// On a loading screen a frame takes us 3 to 7 ms, and in those 0.1 s 15 to 30
// of them go by with nothing asked for - after some 25 in which the loading
// screen has put the new area's step in the old one's place. So a frame of a
// loading screen counts as one of the console's there, 1/30 s: three frames
// again, however short they are. In play the countdown takes the frame's own
// time, as the game has it.
//
// BBHOST_LOADING_WAIT=100: the whole 100 ms there too.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace area_wait {

// The game's code (Binary Ninja addresses): the countdown read into xmm1, the
// frame's time in xmm0, and the difference made behind it. rax holds nothing
// there, and the frame's time has been put by for the areas already.
inline constexpr std::uint64_t kRead = 0x19656dd, kReadOn = 0x19656e6;
inline constexpr std::uint8_t kReadBytes[] = {0xc4, 0xc1, 0x7a, 0x10, 0x8e, 0x28, 0x2b, 0x00, 0x00};  // vmovss xmm1, [r14+0x2b28]
// vsubss xmm0, xmm1, xmm0; vxorps xmm1, xmm1, xmm1; vucomiss xmm0, xmm1; seta r15b; vmaxss xmm0, xmm0, xmm1; vmovss [r14+0x2b28], xmm0
inline constexpr std::uint8_t kOnBytes[] = {0xc5, 0xf2, 0x5c, 0xc0, 0xc5, 0xf0, 0x57, 0xc9, 0xc5, 0xf8, 0x2e, 0xc1, 0x41, 0x0f, 0x97, 0xc7,
                                            0xc5, 0xfa, 0x5f, 0xc1, 0xc4, 0xc1, 0x7a, 0x11, 0x86, 0x28, 0x2b, 0x00, 0x00};

// The least a frame counts for, in seconds: what the stub reads.
inline constexpr float kInPlay = 0.0f, kOnLoadingScreens = 1.0f / 30.0f;

inline bool rel32(std::uint64_t from_end, std::uint64_t to, std::uint8_t* out) {
    const std::int64_t d = static_cast<std::int64_t>(to) - static_cast<std::int64_t>(from_end);
    if (d < INT32_MIN || d > INT32_MAX) return false;
    const auto v = static_cast<std::int32_t>(d);
    std::memcpy(out, &v, 4);
    return true;
}

// The stub, written to `out` to run at `at`: the frame's time, or *least where
// that is more, and on behind the game's own read of the countdown. `slide`:
// what the image's addresses lie above the ones here. The bytes written,
// kStubBytes; 0 when the jump does not reach.
inline constexpr std::size_t kStubBytes = 32;
inline std::size_t stub(std::uint8_t* out, std::uint64_t at, std::uint64_t slide, const std::atomic<float>* least) {
    const auto from = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(least));
    out[0] = 0x48, out[1] = 0xb8;  // movabs rax, least
    std::memcpy(out + 2, &from, 8);
    static constexpr std::uint8_t kMost[] = {0xc5, 0xfa, 0x10, 0x08, 0xc5, 0xfa, 0x5f, 0xc1};  // vmovss xmm1, [rax]; vmaxss xmm0, xmm0, xmm1
    std::memcpy(out + 10, kMost, sizeof(kMost));
    std::memcpy(out + 18, kReadBytes, sizeof(kReadBytes));
    out[27] = 0xe9;  // jmp kReadOn
    return rel32(at + kStubBytes, slide + kReadOn, out + 28) ? kStubBytes : 0;
}

// The jump to it, over the read.
inline bool jump(std::uint8_t (&out)[sizeof(kReadBytes)], std::uint64_t slide, std::uint64_t stub_at) {
    std::memset(out, 0x90, sizeof(out));
    out[0] = 0xe9;
    return rel32(slide + kRead + 5, stub_at, out + 1);
}

}  // namespace area_wait
