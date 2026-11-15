// The host-completion tokens GX's completion writers put where the game's
// labels went (decomp/gx/block_release.cpp, decomp/gx/arena_retire.cpp;
// host/host_completions.h): the room asked for as the game's packet writers ask
// for it, the token's four dwords, and the game's end-of-pipe label for the
// compare mode. Leaf-safe: the game's memory only.
#pragma once

#include "decomp/guest.h"

#include <cstdint>

namespace decomp_gx {

using namespace decomp;

// The room for `need` dwords, as the game's writers check it (decomp/gx/labels.cpp
// make_room): the low 32 bits of the dwords left against the size; with too few, the
// refill (cb, dwords, its argument, the room left as a 64-bit count) and the write
// pointer read again; false with the refill's result when it gave nothing.
__attribute__((always_inline)) inline bool completion_room(u64 cb, u32 need, u64* wp, u64* failed) {
    using Refill = GUEST_ABI u64 (*)(u64 cb, u32 dwords, u64 arg, u64 room);
    u64 p = load<u64>(cb + 0x10);
    const u64 room = (load<u64>(cb + 0x8) - p) >> 2;
    if (static_cast<u32>(room) < need) {
        const auto refill = reinterpret_cast<Refill>(static_cast<std::uintptr_t>(load<u64>(cb + 0x18)));
        const u64 r = refill(cb, need, load<u64>(cb + 0x20), room);
        if (static_cast<u8>(r) == 0) {
            *failed = r;
            return false;
        }
        p = load<u64>(cb + 0x10);
    }
    *wp = p;
    return true;
}

// The token's four dwords at `at`: a NOP with three dwords of body, the magic, the address.
__attribute__((always_inline)) inline void put_completion_token(u64 at, u32 magic, u64 va) {
    store<u32>(at, 0xc0021000u);
    store<u32>(at + 4, magic);
    store<u32>(at + 8, static_cast<u32>(va));
    store<u32>(at + 12, static_cast<u32>(va >> 32));
}

// The game's EVENT_WRITE_EOP as its writer (0x14778f0) lays it out, flags 0.
__attribute__((always_inline)) inline void put_end_of_pipe(u64 at, u32 event, u64 addr, u32 data_sel, u64 value, u32 cache_action,
                                                           u32 cache_policy) {
    store<u32>(at, 0xc0044700u);
    store<u32>(at + 4, (event & 0x3f) | ((cache_action & 0x3f) << 12) | ((cache_policy & 3) << 25) | 0x500u);
    store<u32>(at + 8, static_cast<u32>(addr) & 0xfffffff8u);
    store<u32>(at + 12, (data_sel << 29) | static_cast<u32>((addr >> 32) & 0xffff));
    store<u32>(at + 16, static_cast<u32>(value));
    store<u32>(at + 20, static_cast<u32>(value >> 32));
}

}  // namespace decomp_gx
