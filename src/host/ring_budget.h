// Whether one of the rings the CPU writes and the GPU reads every draw (the
// params ring, the constant-buffer copies, the rewritten vertex data) may go in
// video memory the CPU can write, by the heap's budget (host/gpu.cpp
// ring_fits_budget, which reads the numbers from VK_EXT_memory_budget).
//
// On a discrete GPU without resizable BAR that heap is a 256 MiB window every
// process on the machine shares: an RTX 4070's (Linux, 2026-10-16) had 218 MiB
// of budget with 27 MiB of it bbhost's own, and the three rings are 160 MiB -
// all three went there and the heap ran over its budget (187 MiB used against
// a budget of 58), while every allocation still succeeded, so the "host memory
// when it is full" fallback never ran. So a ring goes there only while the
// budget leaves room for it and a margin for the rest of the system: 32 MiB or
// an eighth of the budget, whichever is more. Room is the budget less what is
// in use (the extension's meaning); a driver whose budget already leaves out
// what is in use (NVIDIA's for that window: it fell by each allocation) is
// read as having less room than it has, which errs towards host memory.
// Without the extension only a heap of 1 GiB or more takes a ring (resizable
// BAR, or an integrated GPU's memory): a smaller one is a shared window whose
// room nothing says.
#pragma once

#include <algorithm>
#include <cstdint>

struct RingBudget {
    bool fits = false;
    std::uint64_t room = 0;  // bytes the budget leaves (the heap's size without a budget)
    std::uint64_t keep = 0;  // bytes kept free for the rest of the system
};

inline RingBudget ring_budget_fits(std::uint64_t heap_size, bool have_budget, std::uint64_t budget, std::uint64_t used,
                                   std::uint64_t bytes) {
    RingBudget r;
    if (!have_budget) {
        r.room = heap_size;
        r.fits = heap_size >= (1ull << 30) && bytes <= heap_size / 4;
        return r;
    }
    r.room = budget > used ? budget - used : 0;
    r.keep = std::max<std::uint64_t>(32ull << 20, budget / 8);
    r.fits = r.room >= bytes + r.keep;
    return r;
}

// Whether the rings are offered to video memory the CPU writes at all, before
// the budget is asked (host/gpu.cpp rings_in_vram, where the evidence is;
// BBHOST_RINGS_IN_VRAM overrides it): on a discrete GPU, except NVIDIA's
// under Windows (an RTX 3070 Ti Laptop GPU lost the device in loading screens
// with them there); never on an integrated GPU, whose video memory is the
// same RAM. NVIDIA's under Linux keep video memory: no such loss was seen
// there, and host memory cost an RTX 4070 5-17% of its frame rate uncapped.
inline bool rings_in_vram_by_default(bool integrated, std::uint32_t vendor_id, bool windows_host) {
    if (integrated) return false;
    return !(windows_host && vendor_id == 0x10de);  // NVIDIA
}
