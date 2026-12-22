#include "guest_abi.h"
#include "engine/facegen_jobs.h"

#include "core/elf.h"
#include "core/host_clock.h"
#include "core/memory.h"
#include "core/portable.h"
#include "core/thunk.h"
#include "engine/addr.h"
#include "engine/graphics_patch.h"
#include "log.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace {

constexpr std::uint64_t kTryCall = 0x1c4b921;  // sub_1c4b740's: test eax, eax; jne (the list to delete later)
constexpr std::uint64_t kTryLock = 0x247ef80;  // DLPlainMutex's: 0, or -2 with the lock held
constexpr std::uint64_t kLock = 0x247ee90;     // the same mutex's: 0 once it has it
constexpr std::uint64_t kJobCall = 0x1c4bd74;  // the thread's: a job run, the lock held
constexpr std::uint64_t kJob = 0x1c56290;

std::uint64_t g_slide = 0;
bool g_placed = false;
std::uint64_t g_slow_us = 0;
std::atomic<std::uint64_t> g_removals{0}, g_busy{0}, g_waited_ns{0}, g_longest_ns{0};

void* at(std::uint64_t bn) { return reinterpret_cast<void*>(static_cast<std::uintptr_t>(g_slide + bn)); }

// The removal's try of the lock. `saved`: r9, r8, rcx, rdx, rsi, rdi; a skipped
// call returns saved[-1], 0 to start (core/thunk.h).
GUEST_ABI std::int64_t try_lock_hook(std::uint64_t, std::uint64_t* saved) {
    const std::uint64_t mutex = saved[5];
    g_removals.fetch_add(1, std::memory_order_relaxed);
    if (hle_call_guest<std::int32_t>(at(kTryLock), mutex) == 0) return 1;
    const std::uint64_t t0 = host_clock_monotonic_ns();
    const std::int32_t r = hle_call_guest<std::int32_t>(at(kLock), mutex);
    const std::uint64_t ns = host_clock_monotonic_ns() - t0;
    g_busy.fetch_add(1, std::memory_order_relaxed);
    g_waited_ns.fetch_add(ns, std::memory_order_relaxed);
    std::uint64_t longest = g_longest_ns.load(std::memory_order_relaxed);
    while (ns > longest && !g_longest_ns.compare_exchange_weak(longest, ns, std::memory_order_relaxed)) {
    }
    saved[-1] = static_cast<std::uint64_t>(static_cast<std::int64_t>(r));  // (0: held; else the game's way with a lock it did not get)
    return 1;
}

GUEST_ABI std::int64_t slow_job_hook(std::uint64_t, std::uint64_t*) {
    host_sleep_us(g_slow_us);
    return 0;
}

}  // namespace

void facegen_jobs_install(ElfImage* image) {
    g_slide = image->mem.slide - kPreferredGuestSlide;
    if (const char* e = std::getenv("BBHOST_TEST_FACEGEN_SLOW"); e && *e) {
        g_slow_us = std::strtoull(e, nullptr, 10) * 1000;
        if (g_slow_us && engine_call_site_hook(image, g_slide + kJobCall, g_slide + kJob, reinterpret_cast<void*>(&slow_job_hook)))
            host_log("facegen: a test: the face thread sleeps %llu ms before each job (BBHOST_TEST_FACEGEN_SLOW)",
                     static_cast<unsigned long long>(g_slow_us / 1000));
    }
    if (const char* e = std::getenv("BBHOST_FACEGEN_WAIT"); e && e[0] == '0') {
        host_log("facegen: a face job's removal does not wait for the thread that runs it, as the game has it (BBHOST_FACEGEN_WAIT=0)");
        return;
    }
    g_placed = engine_call_site_hook(image, g_slide + kTryCall, g_slide + kTryLock, reinterpret_cast<void*>(&try_lock_hook));
    if (!g_placed)
        host_log("facegen: 0x%llx is not the removal's try of the lock; a face job can still outlive what it reads",
                 static_cast<unsigned long long>(kTryCall));
}

void facegen_jobs_report() {
    if (!g_placed || !g_removals.load(std::memory_order_relaxed)) return;
    host_log("facegen: %llu face jobs taken off the list, %llu of them while the thread was in its jobs, waited for (%.1f ms in all, the "
             "longest %.1f ms; BBHOST_FACEGEN_WAIT=0: not waited for)",
             static_cast<unsigned long long>(g_removals.load(std::memory_order_relaxed)),
             static_cast<unsigned long long>(g_busy.load(std::memory_order_relaxed)),
             static_cast<double>(g_waited_ns.load(std::memory_order_relaxed)) / 1e6,
             static_cast<double>(g_longest_ns.load(std::memory_order_relaxed)) / 1e6);
}
