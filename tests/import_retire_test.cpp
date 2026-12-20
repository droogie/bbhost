// Window imports let go while idle (host/import_retire.h): the switch, which
// imports a check finds idle - both views naming them, no window used within
// the time, a window not stamped yet counted as used now - the check's cap,
// and when a check lets go (BBHOST_IMPORT_RETIRE_AT: any check, or at loads
// and in play only over the driver's budget line).
#include "host/import_retire.h"

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace {

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

struct Imp {
    int id = 0;
};

constexpr std::uint32_t kN = 64;

struct Chunk {
    Imp* window[kN] = {};
    Imp* table[kN] = {};
    std::atomic<std::uint64_t> used[kN] = {};
    void cover(std::uint32_t a, std::uint32_t b, Imp* c, std::uint64_t at) {
        for (std::uint32_t w = a; w <= b; ++w) {
            window[w] = table[w] = c;
            used[w].store(at);
        }
    }
    bool idle(std::uint32_t a, std::uint32_t b, const Imp* c, std::uint64_t now, std::uint64_t after = 60000) {
        return import_retire::idle(window, table, used, a, b, c, now, after);
    }
};

void test_parse() {
    using import_retire::parse;
    import_retire::Switch s = parse(nullptr, nullptr, nullptr);
    CHECK(s.mode == import_retire::kOff && s.after_ms == 60000 && s.per_check == (128ull << 20));
    CHECK(parse("1", nullptr, nullptr).mode == import_retire::kOn);
    CHECK(parse("2", nullptr, nullptr).mode == import_retire::kCount);
    CHECK(parse("0", nullptr, nullptr, import_retire::kOn).mode == import_retire::kOff);  // the switch over the default
    CHECK(parse(nullptr, nullptr, nullptr, import_retire::kOn).mode == import_retire::kOn);
    CHECK(parse("", nullptr, nullptr, import_retire::kOn).mode == import_retire::kOn);
    CHECK(parse("12", nullptr, nullptr).mode == import_retire::kOff);  // not a mode: the default
    CHECK(parse("yes", nullptr, nullptr, import_retire::kCount).mode == import_retire::kCount);
    CHECK(parse("1", "30", nullptr).after_ms == 30000);
    CHECK(parse("1", "2.5", nullptr).after_ms == 2500);
    CHECK(parse("1", "0.5", nullptr).after_ms == 60000);  // under a second: the default
    CHECK(parse("1", "x", nullptr).after_ms == 60000);
    CHECK(parse("1", nullptr, "64").per_check == (64ull << 20));
    CHECK(parse("1", nullptr, "8").per_check == (128ull << 20));  // under 16 MiB: the default
}

void test_idle() {
    Imp c{1};
    Chunk k;
    k.cover(3, 5, &c, 1000);
    CHECK(!k.idle(3, 5, &c, 1000 + 59999));
    CHECK(k.idle(3, 5, &c, 1000 + 60000));
    CHECK(k.idle(3, 5, &c, 1000 + 600000));
    // One window used later keeps the whole import.
    k.used[4].store(50000);
    CHECK(!k.idle(3, 5, &c, 1000 + 60000));
    CHECK(k.idle(3, 5, &c, 50000 + 60000));
    // The time of its own.
    CHECK(!k.idle(3, 5, &c, 50000 + 1000, 2000));
    CHECK(k.idle(3, 5, &c, 50000 + 2000, 2000));
    // A clock behind a stamp (no wrap to a huge age).
    Chunk late;
    late.cover(3, 5, &c, 50000);
    CHECK(!late.idle(3, 5, &c, 40000));
}

void test_views() {
    Imp c{1}, older{2}, newer{3};
    Chunk k;
    k.cover(10, 12, &c, 1000);
    CHECK(k.idle(10, 12, &c, 100000));
    // A window whose page-table entries still name an older import (a merge the queue has not seen): not yet.
    k.table[11] = &older;
    CHECK(!k.idle(10, 12, &c, 100000));
    // Entries naming nothing yet (the sink) are fine.
    k.table[11] = nullptr;
    CHECK(k.idle(10, 12, &c, 100000));
    // A window another import took over: this one is a merge's older view, not the window's.
    k.window[12] = &newer;
    CHECK(!k.idle(10, 12, &c, 100000));
    // The older import of a merge, named only by the page-table view.
    Chunk m;
    m.cover(0, 1, &newer, 1000);
    m.table[0] = &older;
    CHECK(!m.idle(0, 1, &older, 100000));
    // An empty range never.
    CHECK(!k.idle(5, 4, &c, 100000));
}

void test_unstamped() {
    Imp c{1};
    Chunk k;
    k.cover(0, 2, &c, 1000);
    k.used[1].store(0);  // made before the clock's first tick
    CHECK(!k.idle(0, 2, &c, 100000));
    CHECK(k.used[1].load() == 100000);  // stamped now: its time starts
    CHECK(!k.idle(0, 2, &c, 100000 + 59999));
    CHECK(k.idle(0, 2, &c, 100000 + 60000));
    // Every unstamped window of an import is stamped by one check, not only the first.
    Chunk m;
    m.cover(0, 3, &c, 0);
    CHECK(!m.idle(0, 3, &c, 5000));
    for (std::uint32_t w = 0; w <= 3; ++w) CHECK(m.used[w].load() == 5000);
}

void test_fits() {
    CHECK(import_retire::fits(0, 128ull << 20));
    CHECK(import_retire::fits((128ull << 20) - 1, 128ull << 20));
    CHECK(!import_retire::fits(128ull << 20, 128ull << 20));
    // The first import fits whatever its size: a check lets go of at least one.
    std::uint64_t so_far = 0, n = 0;
    const std::uint64_t sizes[] = {512ull << 20, 16ull << 20, 16ull << 20};
    for (const std::uint64_t s : sizes) {
        if (!import_retire::fits(so_far, 128ull << 20)) continue;
        so_far += s;
        ++n;
    }
    CHECK(n == 1 && so_far == (512ull << 20));
}

// BBHOST_IMPORT_RETIRE_AT, and what a check does with each: any check as before; with "loads", at a load by the idle
// rule (from its third second, a bigger amount a check), in play only over the line of the driver's budget, a window's
// worth at most every four seconds.
void test_when() {
    using namespace import_retire;
    CHECK(when_of(nullptr, kAnytime) == kAnytime && when_of("", kLoads) == kLoads);
    CHECK(when_of("loads", kAnytime) == kLoads && when_of("anytime", kLoads) == kAnytime && when_of("load", kAnytime) == kAnytime);
    const Switch s = parse("1", nullptr, nullptr);
    const std::uint64_t gib = 1ull << 30;
    // Before: every check, in play or at a load, by the idle time.
    Plan p = plan_at(s, kAnytime, false, 500000, 0, 3 * gib, 3 * gib);
    CHECK(p.check && !p.at_load && p.after_ms == 60000 && p.per_check == (128ull << 20));
    p = plan_at(s, kAnytime, true, 500000, 499000, 0, 0);
    CHECK(p.check && !p.at_load && p.after_ms == 60000);
    // At a load: nothing in its first two seconds, then the idle rule (no import the next area may still want: one used
    // since the load began, or in the minute before it, stays), up to 256 MiB a check.
    const std::uint64_t began = 400000;
    CHECK(!plan_at(s, kLoads, true, began + 1999, began, 0, 0).check);
    p = plan_at(s, kLoads, true, began + 2000, began, 0, 0);
    CHECK(p.check && p.at_load && p.after_ms == 60000 && p.per_check == (256ull << 20));
    {
        Chunk c;
        Imp stale, left, loader;
        c.cover(0, 1, &stale, began - 70000);  // unused for over a minute before the load: goes
        c.cover(2, 3, &left, began - 5000);    // the area left behind's: stays (the next area may reuse its memory)
        c.cover(4, 5, &loader, began + 3000);  // the loader's: stays
        const std::uint64_t now = began + 6000;
        p = plan_at(s, kLoads, true, now, began, 0, 0);
        CHECK(c.idle(0, 1, &stale, now, p.after_ms));
        CHECK(!c.idle(2, 3, &left, now, p.after_ms));
        CHECK(!c.idle(4, 5, &loader, now, p.after_ms));
    }
    // A bigger cap given wins at a load too.
    CHECK(plan_at(parse("1", nullptr, "512"), kLoads, true, began + 5000, began, 0, 0).per_check == (512ull << 20));
    // In play: only over 85% of the budget, by the idle time, 16 MiB a check at most every 4 s; a budget not known
    // lets nothing go.
    CHECK(!plan_at(s, kLoads, false, 500000, began, 2 * gib, 3 * gib).check);
    CHECK(!plan_at(s, kLoads, false, 500000, began, 3 * gib * 85 / 100, 3 * gib).check);
    const std::uint64_t over = 3 * gib * 85 / 100 + 1;
    p = plan_at(s, kLoads, false, 500000, began, over, 3 * gib);
    CHECK(p.check && !p.at_load && p.after_ms == 60000 && p.per_check == (16ull << 20));
    CHECK(!plan_at(s, kLoads, false, 500000, began, 3 * gib, 0).check);
    CHECK(!plan_at(s, kLoads, false, 503999, began, over, 3 * gib, 500000).check);  // 4 s after the last in-play let-go
    CHECK(plan_at(s, kLoads, false, 504000, began, over, 3 * gib, 500000).check);
    CHECK(plan_at(s, kAnytime, false, 500100, began, 0, 0, 500000).check);  // (anytime: no pace)
}

}  // namespace

int main() {
    test_parse();
    test_when();
    test_idle();
    test_views();
    test_unstamped();
    test_fits();
    if (g_fail) {
        std::printf("import_retire_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("import_retire_test: ok\n");
    return 0;
}
