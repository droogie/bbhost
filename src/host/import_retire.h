#pragma once
// Window imports let go while idle (gpu.cpp retire_idle_imports_locked,
// BBHOST_IMPORT_RETIRE): the switch, and which imports a check lets go. Kept
// apart from Vulkan so a test can drive them.
//
// Every window import stays until bbhost ends: a window an area's arrival
// imported for its meshes, its constant buffers' copy-backs or a prefetch the
// draws never used is pinned memory - which Windows counts as the process's
// shared GPU memory - long after the game has gone elsewhere. A check after a
// submission, once a second, lets go of an import none of whose windows
// anything used - a binding, a copy, a device address, a walk - for the
// switch's seconds: its windows' page-table entries point at the sink at once
// (an idle window is read by no work in flight, and the sink is memory every
// submission has seen since the start, so no walk under way is handed an
// address its job cannot see yet - the reason a merge's switch waits for the
// queue, host/import_table.h), and the import is freed once the work recorded
// so far has run, as a merge's. The window's next use imports it again by the
// path every first use takes, with its fallbacks if that import fails: no
// draw is skipped for it.
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace import_retire {

enum Mode : int { kOff = 0, kOn = 1, kCount = 2 };  // kCount: what kOn would let go, counted; nothing let go

struct Switch {
    int mode = kOff;
    std::uint64_t after_ms = 60000;          // a window's time without a use before its import goes
    std::uint64_t per_check = 128ull << 20;  // at most this much let go a check (a second): the frees spread
};

// BBHOST_IMPORT_RETIRE (`mode`: 1 on, 2 counted, 0 off; unset or anything
// else: `dflt`), BBHOST_IMPORT_RETIRE_S (`secs`: 1 or more, else 60) and
// BBHOST_IMPORT_RETIRE_MB (`mb`: 16 or more, else 128).
inline Switch parse(const char* mode, const char* secs, const char* mb, int dflt = kOff) {
    Switch s;
    s.mode = dflt;
    if (mode && (mode[0] == '0' || mode[0] == '1' || mode[0] == '2') && mode[1] == 0) s.mode = mode[0] - '0';
    if (secs && *secs) {
        const double v = std::atof(secs);
        if (v >= 1) s.after_ms = static_cast<std::uint64_t>(v * 1000);
    }
    if (mb && *mb) {
        const unsigned long long v = std::strtoull(mb, nullptr, 10);
        if (v >= 16) s.per_check = static_cast<std::uint64_t>(v) << 20;
    }
    return s;
}

// Whether import `c`, over windows [a, b] of a chunk, is idle at `now`: both
// views of each window name it - `window`, the import each window's bindings
// take, and `table`, the one its page-table entries name (none yet is fine: a
// fresh window's entries) - and none of them was used within `after_ms`. A
// window not stamped yet (0: made before the clock's first tick) is stamped
// `now`, so it counts as just used.
template <class C>
inline bool idle(C* const* window, C* const* table, std::atomic<std::uint64_t>* used, std::uint32_t a, std::uint32_t b, const C* c,
                 std::uint64_t now, std::uint64_t after_ms) {
    bool ok = a <= b;
    for (std::uint32_t w = a; w <= b; ++w) {
        if (window[w] != c || (table[w] && table[w] != c)) ok = false;  // a merge's view still moving over it
        const std::uint64_t u = used[w].load(std::memory_order_relaxed);
        if (!u) used[w].store(now, std::memory_order_relaxed);
        if (!u || now < u || now - u < after_ms) ok = false;
    }
    return ok;
}

// Whether a check that has let go of `so_far` bytes lets go of another
// (the first always: `so_far` is 0).
inline bool fits(std::uint64_t so_far, std::uint64_t per_check) { return so_far < per_check; }

// When the idle imports go (BBHOST_IMPORT_RETIRE_AT; `when`):
// - kAnytime: any check, in play too - an import none of whose windows was
//   used for after_ms (as before 2026-11-16).
// - kLoads: while a loading screen is up (from kLoadSettleMs into it), the
//   idle rule above, up to kLoadPerCheck a check; in play, only while the
//   imports' heap holds more than kPlayLinePct of the driver's budget for it,
//   by the idle rule, one window's worth (kPlayPerCheck) at most every
//   kPlayGapMs. (A first version let go at a load of whatever the area left
//   behind had used - unused since the load began: on a Steam Deck it let go
//   2.5-3.7 GB a run and 1.5-2.6 GB of it was imported again, the next area
//   reusing the same memory, one import 290 ms; the idle rule's let-gos are
//   imported again 2-9 windows a run.)
//   Why: on a Steam Deck each in-play let-go was followed within a second or
//   two by the kernel migrating 70-280K pages, and both 227-236 ms
//   submissions in play of 16 runs (Old Yharnam, ~32 s after the arrival)
//   fell there; with every window kept no submission in play took 50 ms, but
//   the imports' heap held up to 2.76 of its 3 GiB after three places. At a
//   load the frees and what follows them are behind its screen; in play they
//   come only to stay under the budget, a window at a time.
enum When : int { kAnytime = 0, kLoads = 1 };
constexpr std::uint64_t kLoadSettleMs = 2000;
constexpr std::uint64_t kLoadPerCheck = 256ull << 20;
constexpr std::uint64_t kPlayLinePct = 85;
constexpr std::uint64_t kPlayPerCheck = 16ull << 20;
constexpr std::uint64_t kPlayGapMs = 4000;

// BBHOST_IMPORT_RETIRE_AT (`text`): "loads" kLoads, "anytime" kAnytime;
// unset or anything else `dflt`.
inline int when_of(const char* text, int dflt) {
    if (!text || !*text) return dflt;
    if (std::strcmp(text, "loads") == 0) return kLoads;
    if (std::strcmp(text, "anytime") == 0) return kAnytime;
    return dflt;
}

// What a check at `now` does: none (`check` false), or let go of the imports
// idle for `after_ms`, up to `per_check`. `loading`: a loading screen is up
// since `load_began` (steady ms); `heap_used`/`heap_budget`: the driver's
// numbers for the imports' heap (a budget of 0: not known, nothing let go in
// play with kLoads); `last_play_let_go`: when a check in play last let one go
// (0: never).
struct Plan {
    bool check = false;
    bool at_load = false;
    std::uint64_t after_ms = 0;
    std::uint64_t per_check = 0;
};
inline Plan plan_at(const Switch& s, int when, bool loading, std::uint64_t now, std::uint64_t load_began, std::uint64_t heap_used,
                    std::uint64_t heap_budget, std::uint64_t last_play_let_go = 0) {
    Plan p;
    if (when != kLoads) {
        p.check = true;
        p.after_ms = s.after_ms;
        p.per_check = s.per_check;
        return p;
    }
    if (loading) {
        if (now < load_began + kLoadSettleMs) return p;
        p.check = p.at_load = true;
        p.after_ms = s.after_ms;
        p.per_check = std::max(kLoadPerCheck, s.per_check);
        return p;
    }
    if (heap_budget && heap_used * 100 > heap_budget * kPlayLinePct && (!last_play_let_go || now >= last_play_let_go + kPlayGapMs)) {
        p.check = true;
        p.after_ms = s.after_ms;
        p.per_check = kPlayPerCheck;
    }
    return p;
}

}  // namespace import_retire
