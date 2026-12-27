#pragma once

// The tokens YEBIS's context writes into its command buffer in place of the
// game's packets. The barrier token its drains and shader waits are written as
// (decomp/yebis/context.cpp's header): where the game embeds an 8-byte label
// in the command buffer itself, has an end-of-pipe or end-of-shader event
// write 1 into it and the GPU wait until it reads 1, ours writes a two-dword
// NOP {kGxBarrierMagic} at the write pointer - as the game's packet writers
// write, after the command buffer's refill (cb, dwords, its argument, room
// left) when there is no room - and notes it for the host lists. The
// renderer orders its own work, so the token has nothing to wait for: it is
// counted (decomp/gx/drain_token.cpp says why it is written at all). Shared by
// the context's drains and waits and the compute clear's wait
// (decomp/yebis/clear.cpp), whose clear itself is a token too. For leaves: no
// host TLS, and the counts are relaxed atomics.

#include "decomp/guest.h"
#include "hle/modules.h"
#include "host/host_lists.h"

#include <atomic>
#include <cstdint>

namespace decomp {

// Tokens written (those after a refill among them), tokens not written: the
// refill gave no room. The context's report prints them
// (decomp/yebis/context.cpp).
inline std::atomic<std::uint64_t> g_yebis_tokens{0}, g_yebis_token_refills{0}, g_yebis_token_refused{0};

// A NOP whose body is `n` dwords. Whether it was written.
__attribute__((always_inline)) inline bool yebis_token(u64 cb, const std::uint32_t* body, u32 n) {
    using Refill = GUEST_ABI u8 (*)(u64 cb, u32 dwords, u64 arg, u32 room);
    const u64 bytes = 4 + 4ull * n;
    u64 wp = load<u64>(cb + 0x10);
    const u64 end = load<u64>(cb + 0x8);
    if (!load<u64>(cb) || end < wp + bytes) {
        const auto refill = reinterpret_cast<Refill>(static_cast<std::uintptr_t>(load<u64>(cb + 0x18)));
        const u32 room = end > wp ? static_cast<u32>((end - wp) >> 2) : 0;
        if (!refill || !refill(cb, n + 1, load<u64>(cb + 0x20), room) || load<u64>(cb + 0x8) < load<u64>(cb + 0x10) + bytes) {
            g_yebis_token_refused.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        wp = load<u64>(cb + 0x10);
        g_yebis_token_refills.fetch_add(1, std::memory_order_relaxed);
    }
    store<u32>(wp, 0xc0001000u | (n - 1) << 16);  // NOP, n dwords of body
    for (u32 k = 0; k < n; ++k) store<u32>(wp + 4 + 4ull * k, body[k]);
    store<u64>(cb + 0x10, wp + bytes);
    host_lists::note(cb, wp, 0x10);
    g_yebis_tokens.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// `magic` is kGxBarrierMagic; the decomp tests' mutants hand another.
__attribute__((always_inline)) inline bool yebis_barrier_token(u64 cb, std::uint32_t magic = kGxBarrierMagic) { return yebis_token(cb, &magic, 1); }

}  // namespace decomp
