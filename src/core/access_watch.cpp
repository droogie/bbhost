// The CPU's accesses to memory the host wrote early; see the header.
#include "core/access_watch.h"

#include "core/write_watch.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#if defined(_WIN32)

bool access_watch_on() { return false; }
bool access_watch_copybacks_on() { return false; }
bool access_watch_known_on() { return false; }
std::uint64_t access_watch_open(const std::uint64_t*, int, std::uint64_t, std::uint64_t) { return 0; }
void access_watch_close(std::uint64_t) {}
void access_watch_forget(std::uint64_t, std::uint64_t) {}
bool access_watch_on_fault(std::uint64_t, bool, void*) { return false; }
bool access_watch_on_trap(void*) { return false; }
bool access_watch_touched(std::uint64_t) { return false; }
void access_watch_host_thread() {}
void access_watch_map_own(std::uint64_t, std::uint64_t) {}
std::string access_watch_report() { return {}; }

#else

#include <signal.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>

namespace {

using ull = unsigned long long;

const bool g_copybacks = [] {
    const char* e = std::getenv("BBHOST_COPYBACK_WATCH");
    return e && e[0] == '1';
}();
const bool g_known = [] {
    const char* e = std::getenv("BBHOST_KNOWN_WATCH");
    return e && e[0] == '1';
}();
const bool g_on = g_copybacks || g_known;

constexpr unsigned kPageShift = 12;
constexpr unsigned kChunkShift = 16;  // 64 Ki pages a chunk
constexpr std::uint64_t kChunkPages = 1ull << kChunkShift;
constexpr std::uint64_t kChunks = 1ull << (40 - kPageShift - kChunkShift);  // guest addresses are 40-bit

// By page: the open windows over it (0: not watched now). Chunks are made by
// opens, under g_mu, and never freed, so the handlers read them without a lock.
// A page's count of 0x8000 or more: a page that was watched once (the bit
// stays), so a protection a late single step left on it is recognised.
using Count = std::atomic<std::uint16_t>;
constexpr std::uint16_t kEver = 0x8000;
std::atomic<Count*> g_counts[kChunks];
std::mutex g_mu;

__attribute__((no_stack_protector, always_inline)) inline Count* count_of(std::uint64_t page) {
    const std::uint64_t c = page >> kChunkShift;
    if (c >= kChunks) return nullptr;
    Count* chunk = g_counts[c].load(std::memory_order_acquire);
    return chunk ? &chunk[page & (kChunkPages - 1)] : nullptr;
}

// Without libc in the handlers: its wrappers set errno through FS, which on a
// guest thread is the guest's.
__attribute__((no_stack_protector, always_inline)) inline long raw_mprotect(std::uint64_t addr, std::uint64_t len, long prot) {
    long ret;
    asm volatile("syscall" : "=a"(ret) : "0"(static_cast<long>(SYS_mprotect)), "D"(addr), "S"(len), "d"(prot) : "rcx", "r11", "memory");
    return ret;
}
__attribute__((no_stack_protector, always_inline)) inline std::int32_t raw_gettid() {
    long ret;
    asm volatile("syscall" : "=a"(ret) : "0"(static_cast<long>(SYS_gettid)) : "rcx", "r11", "memory");
    return static_cast<std::int32_t>(ret);
}

// The windows: up to four views of one range each. Written under g_mu, read by
// the fault handler (which needs only whether an address lies in one).
constexpr int kViews = 4;
constexpr int kWindows = 16384;
struct Window {
    std::atomic<std::uint64_t> token{0};  // 0: free
    std::atomic<std::uint64_t> key{0};
    std::atomic<std::uint64_t> lo[kViews] = {}, hi[kViews] = {};
    std::atomic<int> n{0};
    bool forgotten = false;  // under g_mu: the guest remapped or reprotected it meanwhile
};
Window g_win[kWindows];
std::uint64_t g_next_token = 1;  // under g_mu
int g_next_slot = 0;              // under g_mu

// Single steps in flight: the thread, and the pages its faulting instruction opened.
constexpr int kSteps = 256, kStepPages = 4;
struct Step {
    std::atomic<std::int32_t> tid{0};
    std::atomic<std::uint64_t> page[kStepPages] = {};
    std::atomic<int> n{0};
};
Step g_steps[kSteps];

// Buffers the CPU reached in a window: an open-addressed set of keys.
constexpr int kTouched = 4096;
std::atomic<std::uint64_t> g_touched[kTouched];

std::atomic<std::int32_t> g_host_tid{0};

// Counts. Faults by [in the range, beside it on the page][read, write][the guest's or another host thread, the
// command processor].
std::atomic<std::uint64_t> g_faults[2][2][2] = {};
std::atomic<std::uint64_t> g_opened{0}, g_closed{0}, g_pages_open{0}, g_pages_max{0}, g_bytes{0}, g_late{0}, g_steps_full{0},
    g_maps_open{0}, g_maps_checked{0}, g_forgot{0}, g_touched_n{0};
enum Refuse : int { kRefNoRoom, kRefWritten, kRefProtect, kRefViews, kRefuses };
const char* const kRefuseName[kRefuses] = {"no window free", "a page the write watch holds", "a protection refused", "no view"};
std::atomic<std::uint64_t> g_refused[kRefuses] = {};

// The first accesses, for the report.
constexpr int kHits = 64;
struct Hit {
    std::atomic<std::uint64_t> addr{0}, pc{0}, key{0};
    std::atomic<std::int32_t> tid{0};
    std::atomic<std::uint32_t> flags{0};  // 1 write, 2 in the range, 4 the command processor
};
Hit g_hits[kHits];
std::atomic<std::uint32_t> g_hit_n{0};

__attribute__((no_stack_protector)) void touch(std::uint64_t key) {
    if (!key) return;
    std::uint32_t h = static_cast<std::uint32_t>((key * 0x9e3779b97f4a7c15ull) >> 52) % kTouched;
    for (int k = 0; k < kTouched; ++k, h = (h + 1) % kTouched) {
        std::uint64_t cur = g_touched[h].load(std::memory_order_acquire);
        if (cur == key) return;
        if (!cur && g_touched[h].compare_exchange_strong(cur, key, std::memory_order_acq_rel)) {
            g_touched_n.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (cur == key) return;
    }
}

// The window an address lies in (its key), or 0 beside every open one.
__attribute__((no_stack_protector)) std::uint64_t window_key_at(std::uint64_t addr) {
    for (int i = 0; i < kWindows; ++i) {
        if (!g_win[i].token.load(std::memory_order_acquire)) continue;
        const int n = g_win[i].n.load(std::memory_order_relaxed);
        for (int v = 0; v < n && v < kViews; ++v) {
            if (addr >= g_win[i].lo[v].load(std::memory_order_relaxed) && addr < g_win[i].hi[v].load(std::memory_order_relaxed))
                return g_win[i].key.load(std::memory_order_relaxed) | 1;  // (never 0)
        }
    }
    return 0;
}

// Under g_mu: the pages of [lo, hi) one window more (open) or one fewer (close).
bool pages_add_locked(std::uint64_t lo, std::uint64_t hi) {
    const std::uint64_t p0 = lo >> kPageShift, p1 = (hi - 1) >> kPageShift;
    if ((p1 >> kChunkShift) >= kChunks) return false;
    for (std::uint64_t c = p0 >> kChunkShift; c <= p1 >> kChunkShift; ++c) {
        if (!g_counts[c].load(std::memory_order_relaxed)) g_counts[c].store(new Count[kChunkPages](), std::memory_order_release);
    }
    for (std::uint64_t p = p0; p <= p1; ++p) {
        if (write_watch_page_armed(p << kPageShift)) {
            g_refused[kRefWritten].fetch_add(1, std::memory_order_relaxed);
            return false;
        }
    }
    for (std::uint64_t p = p0; p <= p1; ++p) {
        Count* c = count_of(p);
        const std::uint16_t was = c->fetch_add(1, std::memory_order_acq_rel);
        c->fetch_or(kEver, std::memory_order_acq_rel);
        if ((was & ~kEver) == 0) {
            if (raw_mprotect(p << kPageShift, 1ull << kPageShift, PROT_NONE) != 0) {
                g_refused[kRefProtect].fetch_add(1, std::memory_order_relaxed);
                c->fetch_sub(1, std::memory_order_acq_rel);
                for (std::uint64_t q = p0; q < p; ++q) {  // undo the pages before it
                    Count* d = count_of(q);
                    if (((d->fetch_sub(1, std::memory_order_acq_rel) - 1) & ~kEver) == 0)
                        raw_mprotect(q << kPageShift, 1ull << kPageShift, PROT_READ | PROT_WRITE);
                }
                return false;
            }
            const std::uint64_t now = g_pages_open.fetch_add(1, std::memory_order_relaxed) + 1;
            if (now > g_pages_max.load(std::memory_order_relaxed)) g_pages_max.store(now, std::memory_order_relaxed);
        }
    }
    return true;
}
void pages_drop_locked(std::uint64_t lo, std::uint64_t hi, bool reprotect) {
    const std::uint64_t p0 = lo >> kPageShift, p1 = (hi - 1) >> kPageShift;
    for (std::uint64_t p = p0; p <= p1; ++p) {
        Count* c = count_of(p);
        if (!c || (c->load(std::memory_order_acquire) & ~kEver) == 0) continue;
        if (((c->fetch_sub(1, std::memory_order_acq_rel) - 1) & ~kEver) == 0) {
            g_pages_open.fetch_sub(1, std::memory_order_relaxed);
            if (reprotect) raw_mprotect(p << kPageShift, 1ull << kPageShift, PROT_READ | PROT_WRITE);
        }
    }
}

}  // namespace

bool access_watch_on() { return g_on; }
bool access_watch_copybacks_on() { return g_copybacks; }
bool access_watch_known_on() { return g_known; }

void access_watch_host_thread() { g_host_tid.store(raw_gettid(), std::memory_order_release); }

std::uint64_t access_watch_open(const std::uint64_t* views, int n, std::uint64_t len, std::uint64_t key) {
    if (!g_on || !len) return 0;
    if (n <= 0) {
        g_refused[kRefViews].fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    if (n > kViews) n = kViews;
    std::lock_guard<std::mutex> lk(g_mu);
    int slot = -1;
    for (int k = 0; k < kWindows; ++k) {
        const int i = (g_next_slot + k) % kWindows;
        if (!g_win[i].token.load(std::memory_order_relaxed)) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        g_refused[kRefNoRoom].fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    g_next_slot = (slot + 1) % kWindows;
    int added = 0;
    for (; added < n; ++added) {
        if (!pages_add_locked(views[added], views[added] + len)) break;
    }
    if (added < n) {
        for (int v = 0; v < added; ++v) pages_drop_locked(views[v], views[v] + len, true);
        return 0;
    }
    Window& w = g_win[slot];
    w.key.store(key, std::memory_order_relaxed);
    for (int v = 0; v < n; ++v) {
        w.lo[v].store(views[v], std::memory_order_relaxed);
        w.hi[v].store(views[v] + len, std::memory_order_relaxed);
    }
    w.n.store(n, std::memory_order_relaxed);
    w.forgotten = false;
    const std::uint64_t token = (g_next_token++ << 14) | static_cast<std::uint64_t>(slot);
    w.token.store(token, std::memory_order_release);
    g_opened.fetch_add(1, std::memory_order_relaxed);
    g_bytes.fetch_add(len, std::memory_order_relaxed);
    return token;
}

void access_watch_close(std::uint64_t token) {
    if (!token) return;
    std::lock_guard<std::mutex> lk(g_mu);
    Window& w = g_win[token & (kWindows - 1)];
    if (w.token.load(std::memory_order_relaxed) != token) return;
    const int n = w.n.load(std::memory_order_relaxed);
    if (!w.forgotten) {
        for (int v = 0; v < n; ++v) pages_drop_locked(w.lo[v].load(std::memory_order_relaxed), w.hi[v].load(std::memory_order_relaxed), true);
    }
    w.n.store(0, std::memory_order_relaxed);
    w.token.store(0, std::memory_order_release);
    g_closed.fetch_add(1, std::memory_order_relaxed);
}

void access_watch_forget(std::uint64_t va, std::uint64_t len) {
    if (!g_on || !len) return;
    std::lock_guard<std::mutex> lk(g_mu);
    // Pages watched once and not now are the guest's again: a fault on one is not this watch's to open.
    const std::uint64_t p0 = va >> kPageShift, p1 = (va + len - 1) >> kPageShift;
    for (std::uint64_t c = p0 >> kChunkShift; c <= p1 >> kChunkShift && c < kChunks; ++c) {
        Count* chunk = g_counts[c].load(std::memory_order_relaxed);
        if (!chunk) continue;
        const std::uint64_t lo = std::max(p0, c << kChunkShift), hi = std::min(p1, ((c + 1) << kChunkShift) - 1);
        for (std::uint64_t p = lo; p <= hi; ++p) {
            Count& e = chunk[p & (kChunkPages - 1)];
            if (e.load(std::memory_order_relaxed) == kEver) e.store(0, std::memory_order_relaxed);
        }
    }
    for (Window& w : g_win) {
        if (!w.token.load(std::memory_order_relaxed) || w.forgotten) continue;
        const int n = w.n.load(std::memory_order_relaxed);
        bool meets = false;
        for (int v = 0; v < n; ++v) meets |= va < w.hi[v].load(std::memory_order_relaxed) && w.lo[v].load(std::memory_order_relaxed) < va + len;
        if (!meets) continue;
        // The guest's mapping or protection is its own from now on: the window's pages leave it alone.
        for (int v = 0; v < n; ++v) {
            const std::uint64_t lo = w.lo[v].load(std::memory_order_relaxed), hi = w.hi[v].load(std::memory_order_relaxed);
            pages_drop_locked(lo, hi, false);
            for (std::uint64_t p = lo >> kPageShift; p <= (hi - 1) >> kPageShift; ++p) {
                Count* e = count_of(p);
                if (e && e->load(std::memory_order_relaxed) == kEver) e->store(0, std::memory_order_relaxed);
            }
        }
        w.forgotten = true;
        g_forgot.fetch_add(1, std::memory_order_relaxed);
    }
}

__attribute__((no_stack_protector)) bool access_watch_on_fault(std::uint64_t addr, bool is_write, void* ucontext) {
    if (!g_on) return false;
    const std::uint64_t page = addr >> kPageShift;
    Count* c = count_of(page);
    if (!c) return false;
    const std::uint16_t v = c->load(std::memory_order_acquire);
    if (!v) return false;
    auto* uc = static_cast<ucontext_t*>(ucontext);
    if ((v & ~kEver) == 0) {
        // Watched once, not now: a single step re-protected it after its window closed. Opened, and retried.
        raw_mprotect(page << kPageShift, 1ull << kPageShift, PROT_READ | PROT_WRITE);
        g_late.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    const std::int32_t tid = raw_gettid();
    const bool host = tid == g_host_tid.load(std::memory_order_acquire);
    const std::uint64_t key = window_key_at(addr);
    const bool in = key != 0;
    g_faults[in ? 0 : 1][is_write ? 1 : 0][host ? 1 : 0].fetch_add(1, std::memory_order_relaxed);
    if (in && !host) touch(key & ~1ull);
    if (!host) {
        const std::uint32_t i = g_hit_n.fetch_add(1, std::memory_order_relaxed);
        if (i < kHits) {
            g_hits[i].addr.store(addr, std::memory_order_relaxed);
            g_hits[i].pc.store(static_cast<std::uint64_t>(uc->uc_mcontext.gregs[REG_RIP]), std::memory_order_relaxed);
            g_hits[i].key.store(key & ~1ull, std::memory_order_relaxed);
            g_hits[i].tid.store(tid, std::memory_order_relaxed);
            g_hits[i].flags.store((is_write ? 1u : 0u) | (in ? 2u : 0u) | (host ? 4u : 0u), std::memory_order_relaxed);
        }
    }
    // Let this instruction through: the page open for one step, closed again at the trap.
    Step* s = nullptr;
    for (Step& t : g_steps) {
        if (t.tid.load(std::memory_order_acquire) == tid) {
            s = &t;
            break;
        }
    }
    if (!s) {
        for (Step& t : g_steps) {
            std::int32_t zero = 0;
            if (t.tid.compare_exchange_strong(zero, tid, std::memory_order_acq_rel)) {
                t.n.store(0, std::memory_order_relaxed);
                s = &t;
                break;
            }
        }
    }
    raw_mprotect(page << kPageShift, 1ull << kPageShift, PROT_READ | PROT_WRITE);
    if (!s) {
        g_steps_full.fetch_add(1, std::memory_order_relaxed);  // left open: the window's close re-protects nothing it did not
        return true;
    }
    const int k = s->n.load(std::memory_order_relaxed);
    if (k < kStepPages) {
        s->page[k].store(page, std::memory_order_relaxed);
        s->n.store(k + 1, std::memory_order_release);
    } else {
        g_steps_full.fetch_add(1, std::memory_order_relaxed);
    }
    uc->uc_mcontext.gregs[REG_EFL] |= 0x100;  // the trap flag: one instruction, then SIGTRAP
    return true;
}

__attribute__((no_stack_protector)) bool access_watch_on_trap(void* ucontext) {
    if (!g_on) return false;
    const std::int32_t tid = raw_gettid();
    for (Step& t : g_steps) {
        if (t.tid.load(std::memory_order_acquire) != tid) continue;
        const int n = t.n.load(std::memory_order_acquire);
        for (int k = 0; k < n && k < kStepPages; ++k) {
            const std::uint64_t page = t.page[k].load(std::memory_order_relaxed);
            Count* c = count_of(page);
            if (c && (c->load(std::memory_order_acquire) & ~kEver) != 0) raw_mprotect(page << kPageShift, 1ull << kPageShift, PROT_NONE);
        }
        t.n.store(0, std::memory_order_relaxed);
        t.tid.store(0, std::memory_order_release);
        static_cast<ucontext_t*>(ucontext)->uc_mcontext.gregs[REG_EFL] &= ~0x100ll;
        return true;
    }
    return false;
}

bool access_watch_touched(std::uint64_t key) {
    if (!g_on || !key || !g_touched_n.load(std::memory_order_acquire)) return false;
    std::uint32_t h = static_cast<std::uint32_t>((key * 0x9e3779b97f4a7c15ull) >> 52) % kTouched;
    for (int k = 0; k < kTouched; ++k, h = (h + 1) % kTouched) {
        const std::uint64_t cur = g_touched[h].load(std::memory_order_acquire);
        if (cur == key) return true;
        if (!cur) return false;
    }
    return false;
}

void access_watch_map_own(std::uint64_t va, std::uint64_t bytes) {
    if (!g_on || !bytes) return;
    g_maps_checked.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_mu);
    for (const Window& w : g_win) {
        if (!w.token.load(std::memory_order_relaxed) || w.forgotten) continue;
        const int n = w.n.load(std::memory_order_relaxed);
        for (int v = 0; v < n; ++v) {
            if (va < w.hi[v].load(std::memory_order_relaxed) && w.lo[v].load(std::memory_order_relaxed) < va + bytes) {
                g_maps_open.fetch_add(1, std::memory_order_relaxed);
                touch(w.key.load(std::memory_order_relaxed));
                if (g_maps_open.load(std::memory_order_relaxed) <= 8)
                    host_log("access watch: a Map handed out 0x%llx (%llu bytes) of a buffer's own memory while a copy-back's early write "
                             "over it is still to land (window over 0x%llx)",
                             static_cast<ull>(va), static_cast<ull>(bytes), static_cast<ull>(w.lo[v].load(std::memory_order_relaxed)));
                return;
            }
        }
    }
}

std::string access_watch_report() {
    if (!g_on) return {};
    const auto f = [](int in, int wr, int host) { return static_cast<ull>(g_faults[in][wr][host].load()); };
    char b[1200];
    std::snprintf(b, sizeof(b),
                  "access watch (%s): %s, watched until their submission had run: %llu windows (%llu MiB), %llu closed, %llu "
                  "forgotten (the guest remapped them), pages watched at once at most %llu; CPU accesses in a watched range: "
                  "guest/other threads reads %llu, writes %llu; the command processor's reads %llu, writes %llu; beside a range on a "
                  "watched page: guest/other reads %llu, writes %llu, the command processor's %llu; buffers reached %llu; Maps of a "
                  "buffer's own memory checked %llu, handed out while a window was open %llu; late re-protections %llu, steps "
                  "without a slot %llu; not watched: %s %llu, %s %llu, %s %llu, %s %llu",
                  g_copybacks && g_known ? "BBHOST_COPYBACK_WATCH, BBHOST_KNOWN_WATCH"
                  : g_copybacks          ? "BBHOST_COPYBACK_WATCH"
                                         : "BBHOST_KNOWN_WATCH",
                  g_copybacks && g_known ? "copy-backs the command processor made early and the middleware's vertex records copied as "
                                           "known memory"
                  : g_copybacks          ? "copy-backs the command processor made early"
                                         : "the middleware's vertex records copied as known memory",
                  static_cast<ull>(g_opened.load()), static_cast<ull>(g_bytes.load() >> 20), static_cast<ull>(g_closed.load()),
                  static_cast<ull>(g_forgot.load()), static_cast<ull>(g_pages_max.load()), f(0, 0, 0), f(0, 1, 0), f(0, 0, 1), f(0, 1, 1),
                  f(1, 0, 0), f(1, 1, 0), f(1, 0, 1) + f(1, 1, 1), static_cast<ull>(g_touched_n.load()), static_cast<ull>(g_maps_checked.load()),
                  static_cast<ull>(g_maps_open.load()), static_cast<ull>(g_late.load()), static_cast<ull>(g_steps_full.load()),
                  kRefuseName[0], static_cast<ull>(g_refused[0].load()), kRefuseName[1], static_cast<ull>(g_refused[1].load()), kRefuseName[2],
                  static_cast<ull>(g_refused[2].load()), kRefuseName[3], static_cast<ull>(g_refused[3].load()));
    std::string out = b;
    const std::uint32_t n = std::min<std::uint32_t>(g_hit_n.load(), kHits);
    for (std::uint32_t i = 0; i < n && i < 16; ++i) {
        char t[64] = "?";
        char path[64];
        std::snprintf(path, sizeof(path), "/proc/self/task/%d/comm", g_hits[i].tid.load());
        if (std::FILE* fp = std::fopen(path, "rb")) {
            const std::size_t k = std::fread(t, 1, sizeof(t) - 1, fp);
            t[k] = 0;
            if (k && t[k - 1] == '\n') t[k - 1] = 0;
            std::fclose(fp);
        }
        const std::uint32_t fl = g_hits[i].flags.load();
        char h[256];
        std::snprintf(h, sizeof(h), "\n  access watch: %s %s at 0x%llx (%s) by thread %d (%s), pc 0x%llx, buffer 0x%llx", fl & 1 ? "write" : "read",
                      fl & 2 ? "in a watched range" : "beside one", static_cast<ull>(g_hits[i].addr.load()),
                      fl & 4 ? "the command processor" : "guest or other host", g_hits[i].tid.load(), t,
                      static_cast<ull>(g_hits[i].pc.load()), static_cast<ull>(g_hits[i].key.load()));
        out += h;
    }
    return out;
}

#endif
