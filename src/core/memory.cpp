#include "core/memory.h"
#include "log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "core/win_vm.h"
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

// BBHOST_GUEST_FALLBACK=1 (a check): the address the image asks for treated as taken, as it is on every Windows PC, so that
// a game address used without the image's slide fails on Linux too.
static bool preferred_treated_as_taken() {
    const char* e = std::getenv("BBHOST_GUEST_FALLBACK");
    return e && e[0] == '1';
}

bool guest_alloc(GuestMemory* mem, std::uint64_t slide, std::size_t size) {
    mem->slide = slide;
    mem->size = size;
    const bool taken = preferred_treated_as_taken();
#if defined(_WIN32)
    // The preferred slide when it is free - it never has been: something of
    // the process's lies there before main runs, on Windows as under wine -
    // else the window below, else anywhere below 4 GiB: every address-based
    // patch, hook and read converts through the real slide.
    const std::size_t round = (size + 0xffff) & ~std::size_t(0xffff);
    mem->base = taken ? nullptr : VirtualAlloc(reinterpret_cast<void*>(slide), round, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!mem->base) {
        // The fixed fallback window kernel.cpp reserved (0x300000000), else anywhere below 4 GiB.
        mem->base = win_vm_commit(reinterpret_cast<void*>(0x300000000ull), round, PAGE_READWRITE, 0xffffffffull);
        if (!mem->base) mem->base = win_vm_commit(nullptr, round, PAGE_READWRITE, 0xffffffffull);
        if (mem->base) {
            mem->slide = reinterpret_cast<std::uint64_t>(mem->base);
            host_log("guest slide is 0x%llx (preferred 0x%llx was taken)", static_cast<unsigned long long>(mem->slide),
                     static_cast<unsigned long long>(slide));
        }
    }
    if (!mem->base) {
        host_log("VirtualAlloc(0x%llx, %zu) failed: %lu",
                 static_cast<unsigned long long>(slide), size, GetLastError());
        return false;
    }
#else
    mem->base = mmap(taken ? nullptr : reinterpret_cast<void*>(slide), size,
                     PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem->base == MAP_FAILED) {
        host_log("mmap(%zu) failed", size);
        mem->base = nullptr;
        return false;
    }
    if (mem->base != reinterpret_cast<void*>(slide)) {
        // The fixed fallback home Windows reserves for it (0x300000000), so a
        // run's guest addresses are the same every time. Linux takes it here
        // rather than reserving it at the start: the image is mapped before
        // the game's Vulkan device and the upscaler bridge come up. Else
        // where the kernel put it.
        void* const fallback = reinterpret_cast<void*>(0x300000000ull);
        void* fb = mmap(fallback, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (fb == fallback) {
            munmap(mem->base, size);
            mem->base = fb;
        } else if (fb != MAP_FAILED) {
            munmap(fb, size);  // a kernel before 4.17 takes MAP_FIXED_NOREPLACE for a hint
        }
        mem->slide = reinterpret_cast<std::uint64_t>(mem->base);
        host_log("guest slide is 0x%llx (preferred 0x%llx was a hint)",
                 static_cast<unsigned long long>(mem->slide),
                 static_cast<unsigned long long>(slide));
    }
#endif
    std::memset(mem->base, 0, size);
    return true;
}

void guest_free(GuestMemory* mem) {
    if (!mem->base) {
        return;
    }
#if defined(_WIN32)
    VirtualFree(mem->base, 0, MEM_RELEASE);
#else
    munmap(mem->base, mem->size);
#endif
    mem->base = nullptr;
}

#if defined(_WIN32)
static bool win_protect(void* p, std::size_t size, DWORD prot) {
    DWORD old = 0;
    return VirtualProtect(p, size, prot, &old) != 0;
}
#endif

// How often each page of code (a host address) is open. A page opened for good, for a value on it, is never closed.
static std::mutex g_open_mu;
static std::unordered_map<std::uintptr_t, std::uint64_t> g_open;  // under g_open_mu, as the change of protection it goes with

// The pages guest_keep_writable keeps writable (host addresses), and their
// protection given back after a change that covered one.
static std::mutex g_kept_mu;
static std::vector<std::uintptr_t> g_kept;

static void protect_page_rwx(std::uintptr_t page) {
#if defined(_WIN32)
    win_protect(reinterpret_cast<void*>(page), 0x1000, PAGE_EXECUTE_READWRITE);
#else
    mprotect(reinterpret_cast<void*>(page), 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC);
#endif
}

static void keep_kept_writable(const void* p, std::size_t size) {
    std::lock_guard<std::mutex> lock(g_kept_mu);
    const auto lo = reinterpret_cast<std::uintptr_t>(p), hi = lo + size;
    for (const std::uintptr_t page : g_kept) {
        if (page < hi && page + 0x1000 > lo) protect_page_rwx(page);
    }
}

void guest_keep_writable(GuestMemory* mem, std::uint64_t va) {
    const auto page = reinterpret_cast<std::uintptr_t>(guest_ptr(*mem, va & ~0xfffull));
    bool have = false;
    {
        std::lock_guard<std::mutex> lock(g_kept_mu);
        for (const std::uintptr_t k : g_kept) have = have || k == page;
        if (!have) g_kept.push_back(page);
    }
    std::lock_guard<std::mutex> open(g_open_mu);
    if (!have) ++g_open[page];  // for good: no other writer's closing closes it, not for a moment
    protect_page_rwx(page);
}

static void count_open_locked(std::uintptr_t lo, std::uintptr_t hi) {
    for (std::uintptr_t page = lo & ~std::uintptr_t{0xfff}; page < hi; page += 0x1000) ++g_open[page];
}

static bool protect_rx(std::uintptr_t lo, std::uintptr_t hi) {
#if defined(_WIN32)
    return win_protect(reinterpret_cast<void*>(lo), hi - lo, PAGE_EXECUTE_READ);
#else
    return mprotect(reinterpret_cast<void*>(lo), hi - lo, PROT_READ | PROT_EXEC) == 0;
#endif
}

bool guest_protect_rx(GuestMemory* mem, std::uint64_t va, std::size_t size) {
    void* p = guest_ptr(*mem, va);
    const auto lo = reinterpret_cast<std::uintptr_t>(p), hi = lo + size;
    {
        std::lock_guard<std::mutex> lock(g_open_mu);
        std::uintptr_t from = lo;  // [from, page): closed by this call, in one piece
        bool ok = true;
        for (std::uintptr_t page = lo & ~std::uintptr_t{0xfff}; page < hi && !g_open.empty(); page += 0x1000) {
            const auto it = g_open.find(page);
            if (it == g_open.end()) continue;
            if (--it->second == 0) {
                g_open.erase(it);
                continue;
            }
            if (page > from) ok = protect_rx(from, page) && ok;  // (this one is another's still)
            from = page + 0x1000;
        }
        if (from < hi) ok = protect_rx(from, hi) && ok;
        if (!ok) {
            host_log("read-only and executable: failed at 0x%llx", static_cast<unsigned long long>(va));
            return false;
        }
    }
    keep_kept_writable(p, size);
    return true;
}

// The executable segments guest_mark_executable named (host addresses).
static std::vector<std::pair<std::uintptr_t, std::uintptr_t>> g_exec;

void guest_mark_executable(GuestMemory* mem, std::uint64_t va, std::size_t size) {
    const auto lo = reinterpret_cast<std::uintptr_t>(guest_ptr(*mem, va));
    std::lock_guard<std::mutex> lock(g_kept_mu);
    g_exec.emplace_back(lo, lo + size);
}

static bool protect_rw_range(void* p, std::size_t size, bool exec) {
#if defined(_WIN32)
    return win_protect(p, size, exec ? PAGE_EXECUTE_READWRITE : PAGE_READWRITE);
#else
    return mprotect(p, size, PROT_READ | PROT_WRITE | (exec ? PROT_EXEC : 0)) == 0;
#endif
}

bool guest_protect_rw(GuestMemory* mem, std::uint64_t va, std::size_t size) {
    void* p = guest_ptr(*mem, va);
    // Within an executable segment the pages keep execute (guest_mark_executable).
    const auto lo = reinterpret_cast<std::uintptr_t>(p), hi = lo + size;
    constexpr std::uintptr_t kPage = 0xfff;
    std::uintptr_t elo = 0, ehi = 0;  // the executable part, in whole pages
    {
        std::lock_guard<std::mutex> lock(g_kept_mu);
        for (const auto& [a, b] : g_exec) {
            if (a < hi && lo < b) {
                elo = std::max(a, lo) & ~kPage;
                ehi = (std::min(b, hi) + kPage) & ~kPage;
                break;
            }
        }
    }
    std::lock_guard<std::mutex> open(g_open_mu);
    bool ok = true;
    if (ehi <= elo) {
        ok = protect_rw_range(p, size, false);
    } else {
        if (elo > lo) ok = protect_rw_range(p, elo - lo, false);
        ok = protect_rw_range(reinterpret_cast<void*>(elo), ehi - elo, true) && ok;
        if (ehi < hi) ok = protect_rw_range(reinterpret_cast<void*>(ehi), hi - ehi, false) && ok;
        if (ok) count_open_locked(elo, ehi);
    }
    keep_kept_writable(p, size);
    return ok;
}

bool guest_protect_rwx(GuestMemory* mem, std::uint64_t va, std::size_t size) {
    void* p = guest_ptr(*mem, va);
    std::lock_guard<std::mutex> lock(g_open_mu);
#if defined(_WIN32)
    if (!win_protect(p, size, PAGE_EXECUTE_READWRITE)) return false;
#else
    if (mprotect(p, size, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) return false;
#endif
    count_open_locked(reinterpret_cast<std::uintptr_t>(p), reinterpret_cast<std::uintptr_t>(p) + size);
    return true;
}
