// Stage 4b.3c's index of live homes by address (host/gxvk_homes_index.h),
// without the game or a GPU: homes made, ended and made again over the same
// memory - small constant buffers packed in a few pages, as GX's heaps hold
// them, a page shared by several, ranges that run across pages - and every
// answer the command processor asks of it (meets, holding, straddles, and the
// filter's "no") checked against a plain list of the live ranges. The filter
// may say "maybe" where nothing is; it may never say "no" where a home is.
// The pool's threads' view of it (read_meets, the published lists) gives the
// same answers, single-threaded; beside a writer thread changing it in batches,
// readers find every home that stays, nothing where nothing ever was, one of
// the two homes a batch swaps (never neither: a batch's middle), and only homes
// the writer put where they are (no freed list read back); every list retired
// is freed once the readers are done (concurrent_test).
// The handle's packing is checked too (host/gxvk_homes.h), and the default's
// rule (default_off, BBHOST_GXVK_HOMES_RATE=0's: on only with a card with room
// or 5,000 MiB of small video memory free and a frame rate above 60 - at any
// frame rate where the run commit is on by the platform's default, and with
// the rate's switch unset since v0.2.36 (kRuleSwitchesUnset); a card under
// 5,000 MiB free in host memory with _SMALL unset since v0.2.40,
// BBHOST_GXVK_HOMES_SMALL=0 the switch back, while a card with tight memory
// keeps the old path (and Windows' run commit) unless _SMALL is set - the
// variables as read (rule_switches); any number of threads;
// small_refused; homes_bound and run_commit_gives_way: Windows' run commit
// gives way wherever the homes are bound, by the rule or BBHOST_GXVK_HOMES=1). The splice's second look at the homes a
// pool thread's draw read (splice_holds) is played against the command processor's own answers (splice_model_test).
#include "host/gxvk_homes.h"
#include "host/gxvk_homes_index.h"
#include "host/gxvk_homes_settle.h"
#include "host/list_resolve.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <thread>
#include <vector>

namespace {

struct Live {
    std::uint32_t index;
    std::uint64_t memory;
    std::uint32_t bytes;
};

std::atomic<int> g_failures{0};  // (the concurrent test's threads check too)
void check(bool ok, const char* what, std::uint64_t va, std::uint64_t bytes) {
    if (ok) return;
    if (++g_failures <= 12) std::printf("FAIL: %s at 0x%llx + %llu\n", what, static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
}

// The model: the live homes meeting [va, +bytes), and whether one holds it whole.
void model(const std::vector<Live>& live, std::uint64_t va, std::uint64_t bytes, bool* meets, bool* holding, bool* straddles,
           const Live** first) {
    *meets = *holding = *straddles = false;
    *first = nullptr;
    for (const Live& l : live) {
        if (l.memory < va + bytes && va < l.memory + l.bytes) {
            *meets = true;
            if (va >= l.memory && va + bytes <= l.memory + l.bytes) *holding = true;
            if (!*first || l.memory < (*first)->memory) *first = &l;
        }
    }
    *straddles = *meets && !*holding;
}

// The index a home gets in concurrent_test: from its memory and size, so a reader tells a real entry from bytes that
// are not one.
std::uint32_t index_of(std::uint64_t memory, std::uint32_t bytes) {
    return static_cast<std::uint32_t>(((memory >> 4) * 2654435761ull) ^ (bytes * 40503u)) & gxvk_homes::kIndexMask;
}

// The meets memo's stamp (HomeIndex::region_stamp): an answer kept beside it must be the answer while the stamp stands.
// Homes made and ended at random over 64 MiB (sizes 16 B..96 KiB, a few across region edges); queries of vertex-record
// shape (64 B..4 MiB, some reaching into the next regions, a few past 16 MiB); a memo of 512 answers keyed by
// (va, bytes, stamp) checked against the map on every query - a stale answer is a failure.
void region_stamp_test() {
    using gxvk_homes::HomeIndex;
    HomeIndex ix;
    const std::uint64_t base = 0x200000000ull;
    std::mt19937_64 r(7);
    std::vector<std::pair<std::uint64_t, std::uint32_t>> live;  // memory, bytes
    struct Memo {
        std::uint64_t va = ~0ull, bytes = 0, stamp = ~0ull;
        bool hit = false;
        std::uint64_t memory = 0;
    };
    std::vector<Memo> memo(512);
    std::uint64_t queries = 0, kept = 0, stale = 0, empties = 0;
    const auto overlaps = [&](std::uint64_t m, std::uint32_t b) {
        for (const auto& l : live)
            if (m < l.first + l.second && l.first < m + b) return true;
        return false;
    };
    for (int step = 0; step < 200000; ++step) {
        const int what = static_cast<int>(r() % 16);
        if (what == 0 && live.size() < 400) {  // a home made
            const std::uint64_t m = base + ((r() % (64ull << 20)) & ~0xfull);
            const std::uint32_t b = static_cast<std::uint32_t>(16 + (r() % 4 == 0 ? r() % 98304 : r() % 2048)) & ~0xfu;
            if (!b || overlaps(m, b)) continue;
            ix.insert(index_of(m, b), m, b);
            live.push_back({m, b});
        } else if (what == 1 && !live.empty()) {  // a home ended
            const std::size_t k = r() % live.size();
            if (!ix.erase(index_of(live[k].first, live[k].second), live[k].first)) check(false, "the stamp test's erase", live[k].first, 0);
            live[k] = live.back();
            live.pop_back();
        } else {  // a query, often one asked before
            std::uint64_t va, bytes;
            if (r() % 4 && queries) {
                const Memo& old = memo[r() % memo.size()];
                if (old.va == ~0ull) continue;
                va = old.va;
                bytes = old.bytes;
            } else {
                va = base + (r() % (64ull << 20));
                const int k = static_cast<int>(r() % 32);
                bytes = k == 0 ? (17ull << 20) + r() % (4ull << 20) : 64 + r() % (k < 8 ? (4ull << 20) : 65536);
            }
            ++queries;
            HomeIndex::Hit h;
            const bool truth = ix.meets(va, bytes, &h);
            if (truth && ix.region_empty(va, bytes)) ++stale;  // the regions' "no home" must be exact
            if (!truth && ix.region_empty(va, bytes)) ++empties;
            Memo& m = memo[((va >> 4) ^ bytes) % memo.size()];
            const std::uint64_t stamp = ix.region_stamp(va, bytes);
            if (m.va == va && m.bytes == bytes && m.stamp == stamp) {
                ++kept;
                if (m.hit != truth || (truth && m.memory != h.memory)) ++stale;
            } else {
                m.va = va;
                m.bytes = bytes;
                m.stamp = stamp;
                m.hit = truth;
                m.memory = truth ? h.memory : 0;
            }
        }
    }
    check(stale == 0, "an answer kept beside the region stamp is the map's answer", stale, kept);
    check(kept > queries / 10, "the stamp keeps answers across changes elsewhere", kept, queries);
    {  // the regions' count, deterministic: a home at +3 MiB, another across the 9/10 MiB edge; queries near and far
        HomeIndex e;
        const std::uint64_t b0 = 0x400000000ull;
        e.insert(index_of(b0 + (3ull << 20) + 64, 256), b0 + (3ull << 20) + 64, 256);
        e.insert(index_of(b0 + (10ull << 20) - 128, 512), b0 + (10ull << 20) - 128, 512);
        check(e.region_empty(b0 + (5ull << 20), 64 << 10) && e.region_empty(b0, 2ull << 20), "no home in the regions: empty", 5, 0);
        check(!e.region_empty(b0 + (3ull << 20) + 4096, 4096), "a region with a home is not empty, even away from the home", 3, 0);
        check(!e.region_empty(b0 + (10ull << 20) + 256, 64), "both regions of a home across their edge count it", 10, 0);
        check(!e.region_empty(b0 + (8ull << 20), 2ull << 20), "a range reaching into a region with a home", 8, 0);
        e.erase(index_of(b0 + (3ull << 20) + 64, 256), b0 + (3ull << 20) + 64);
        check(e.region_empty(b0 + (3ull << 20), 1ull << 20), "the region empty again once its home ended", 3, 1);
    }
    std::printf("gxvk_homes_test: region stamps: %llu queries, %llu answers kept, %llu stale, %llu answered by the regions' count\n",
                static_cast<unsigned long long>(queries), static_cast<unsigned long long>(kept), static_cast<unsigned long long>(stale),
                static_cast<unsigned long long>(empties));
}

// The writer's exact view (HomeIndex::exact: a bit per page while its list holds a home, a summary bit per word of 64
// pages, the lists): homes made and ended at random over two 16 MiB spans - one across a 1 GiB leaf's edge, one 64 MiB
// past it - sizes 16 B..96 KiB; queries near a home or anywhere from 40 MiB below the edge to 100 MiB above it, of any
// length up to 64 MiB (across words, summary words and the leaf's edge); every answer checked against the model, and
// may_meet against "a home touches one of the range's pages" (the bits' own answer, exact); the bits checked against the
// lists as it goes. Then a home past the lists' reach (2^40): the map answers while it lives, and exactly.
void page_bits_test() {
    using gxvk_homes::HomeIndex;
    HomeIndex ix;
    std::mt19937_64 r(11);
    std::vector<Live> live;
    std::uint32_t next = 1;
    const std::uint64_t edge = 0x140000000ull;  // a leaf's edge (1 GiB)
    const std::uint64_t spans[2] = {edge - (8ull << 20), edge + (64ull << 20)};
    const auto overlaps = [&](std::uint64_t m, std::uint64_t n) {
        for (const Live& l : live)
            if (l.memory < m + n && m < l.memory + l.bytes) return true;
        return false;
    };
    const auto touches_page = [&](std::uint64_t va, std::uint64_t bytes) {
        const std::uint64_t first = va >> 12, last = (va + bytes - 1) >> 12;
        for (const Live& l : live)
            if ((l.memory >> 12) <= last && first <= ((l.memory + l.bytes - 1) >> 12)) return true;
        return false;
    };
    std::uint64_t queries = 0, hits = 0, longs = 0;
    const auto ask = [&](std::uint64_t va, std::uint64_t bytes) {
        bool m = false, h = false, s = false;
        const Live* first = nullptr;
        model(live, va, bytes, &m, &h, &s, &first);
        check(ix.exact(va, bytes), "the lists reach every home and the range", va, bytes);
        HomeIndex::Hit hit;
        const bool im = ix.meets(va, bytes, &hit);
        check(im == m, "exact: meets", va, bytes);
        check(ix.holding(va, bytes, nullptr) == h, "exact: holding", va, bytes);
        check(ix.straddles(va, bytes) == s, "exact: straddles", va, bytes);
        // (may_meet's "no" is exact at the pages: a "maybe" only where a home touches one of the range's pages; its quick
        // test of the homes' bounds may say "no" on such a page past them)
        check(!ix.may_meet(va, bytes) || touches_page(va, bytes), "exact: may_meet only where a home touches one of the range's pages", va, bytes);
        check(!m || ix.may_meet(va, bytes), "exact: may_meet where a home meets the range", va, bytes);
        if (im) {
            // the one holding va, else the lowest starting inside the range
            const Live* want = nullptr;
            for (const Live& l : live)
                if (l.memory <= va && va < l.memory + l.bytes) want = &l;
            if (!want) want = first;
            check(want && hit.index == want->index && hit.memory == want->memory && hit.bytes == want->bytes, "exact: the home named", va, bytes);
        }
        ++queries;
        hits += m;
        longs += bytes > (1ull << 20);
    };
    for (int step = 0; step < 150000; ++step) {
        const int what = static_cast<int>(r() % 8);
        if (what < 2 && live.size() < 600) {  // a home made
            const std::uint64_t m = spans[r() % 2] + ((r() % (16ull << 20)) & ~0xfull);
            const std::uint32_t b = static_cast<std::uint32_t>(16 + (r() % 4 == 0 ? r() % 98304 : r() % 2048)) & ~0xfu;
            if (!b || overlaps(m, b)) continue;
            ix.insert(next, m, b);
            live.push_back({next++, m, b});
        } else if (what == 2 && !live.empty()) {  // a home ended
            const std::size_t k = r() % live.size();
            check(ix.erase(live[k].index, live[k].memory), "exact: erase", live[k].memory, live[k].bytes);
            live[k] = live.back();
            live.pop_back();
        } else {  // a query
            std::uint64_t va, bytes;
            const int k = static_cast<int>(r() % 32);
            bytes = k == 0 ? (1ull << 20) + r() % (64ull << 20) : k < 8 ? 64 + r() % (4ull << 20) : 4 + r() % 65536;
            if (!live.empty() && r() % 2) {
                const Live& l = live[r() % live.size()];
                const int where = static_cast<int>(r() % 6);
                va = where == 0   ? l.memory
                     : where == 1 ? l.memory + r() % l.bytes
                     : where == 2 ? l.memory + l.bytes - 4
                     : where == 3 ? l.memory + l.bytes
                     : where == 4 ? l.memory - std::min<std::uint64_t>(bytes, l.memory)  // ending at its start
                                  : l.memory - 16;
            } else {
                va = edge - (40ull << 20) + r() % (140ull << 20);
            }
            ask(va, bytes);
        }
        if (step % 15000 == 0) check(ix.bits_consistent(), "the pages' bits and summary bits match the lists", step, live.size());
    }
    check(ix.bits_consistent(), "the pages' bits and summary bits match the lists at the end", 0, live.size());
    {  // deterministic: a home across the leaf's edge, one 60 MiB above it; long ranges over empty words and summary words
        HomeIndex e;
        live.clear();
        const auto put = [&](std::uint64_t m, std::uint32_t b) {
            e.insert(next, m, b);
            live.push_back({next++, m, b});
        };
        put(edge - 64, 128);
        put(edge + (60ull << 20) + 4096, 256);
        put(edge + (8ull << 20) + 2048, 256);
        HomeIndex::Hit h;
        check(e.meets(edge, 4, &h) && h.memory == edge - 64 && e.holding(edge, 4, nullptr), "a home across the leaf's edge holds its far side", 1, 4);
        check(e.straddles(edge - 4096, 4096) && e.meets(edge - 4096, 4096, &h) && h.memory == edge - 64, "a range up to the edge meets it", 1, 4096);
        check(e.meets(edge - (32ull << 20), 64ull << 20, &h) && h.memory == edge - 64, "a 64 MiB range around the edge: the first home inside it", 2, 64);
        check(e.meets(edge + (9ull << 20), 52ull << 20, &h) && h.memory == edge + (60ull << 20) + 4096, "past empty words and summary words to the far home", 3, 52);
        check(e.meets(edge + 128, 61ull << 20, &h) && h.memory == edge + (8ull << 20) + 2048, "the first home inside a long range", 3, 61);
        check(!e.meets(edge + (9ull << 20), (51ull << 20) + 4096, &h) && !e.may_meet(edge + (9ull << 20), (51ull << 20) + 4096) &&
                  !e.may_meet(edge + 4096, (8ull << 20) - 4096),
              "a range ending at a home's page meets nothing, may not", 4, 60);
        check(!e.meets(edge + (8ull << 20) + 1024, 64, nullptr) && e.may_meet(edge + (8ull << 20) + 1024, 64),
              "just before a home on its page: may (the page), meets not", 5, 0);
        check(e.meets(edge - (1ull << 20), 2ull << 20, &h) && h.memory == edge - 64, "from the leaf below into the next", 6, 2);
        // A home past the lists' reach: the map answers, exactly; ended, the lists again.
        const std::uint64_t top = 1ull << 40;
        e.insert(next, top - 64, 128);
        check(!e.exact(edge, 4) && e.meets(top - 32, 16, &h) && h.memory == top - 64 && e.meets(edge, 4, &h) && h.memory == edge - 64 &&
                  !e.meets(edge + 4096, 64, nullptr),
              "a home past 2^40: the map answers every range", 7, 0);
        check(e.bits_consistent(), "the far home counted", 7, 1);
        check(e.erase(next, top - 64), "the far home ended", 7, 2);
        check(e.exact(edge, 4) && e.bits_consistent(), "the lists answer again", 7, 3);
        for (const Live& l : live) check(e.erase(l.index, l.memory), "erase", l.memory, l.bytes);
        check(!e.may_meet(edge - 64, 128) && !e.meets(edge - (32ull << 20), 64ull << 20, nullptr) && e.bits_consistent(),
              "every home ended: no bit left", 8, 0);
        live.clear();
    }
    std::printf("gxvk_homes_test: the pages' bits: %llu queries (%llu meeting a home, %llu over 1 MiB), the lists' answers exact\n",
                static_cast<unsigned long long>(queries), static_cast<unsigned long long>(hits), static_cast<unsigned long long>(longs));
}

// The per-thread memo of the homes meeting a range (RangeMemo, from HomeIndex::collect): homes made by events a drain
// takes in (the GX threads'), homes made and ended by the command processor itself, small homes packed close (a
// vertex record's extent running on into one), queries often inside the last range asked about (a vertex record's
// later lookups) - every collect checked against the plain list of the live homes (all of them, in address order, or
// -1 only past the memo's room), and every answer the memo gives checked against the index after a drain: the same
// first home, or none. A stale answer is a failure.
void range_memo_test() {
    using gxvk_homes::HomeIndex;
    using gxvk_homes::RangeMemo;
    HomeIndex ix;
    RangeMemo memo;
    std::mt19937_64 r(5);
    const std::uint64_t base = 0x300000000ull;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> live, events;
    std::uint64_t made = 0, seen = 0, queries = 0, kept = 0, kept_meeting = 0, stale = 0, collected = 0, over = 0, wrong_collect = 0;
    const auto taken = [&](std::uint64_t m, std::uint32_t b) {
        for (const auto& l : live)
            if (m < l.first + l.second && l.first < m + b) return true;
        for (const auto& l : events)
            if (m < l.first + l.second && l.first < m + b) return true;
        return false;
    };
    const auto drain = [&]() {
        for (const auto& e : events) {
            ix.insert(index_of(e.first, e.second), e.first, e.second);
            live.push_back(e);
        }
        events.clear();
        seen = made;
    };
    // A new home's place: half the time inside the range the memo holds (the change it must not miss), and small homes
    // a fifth of the time near the last query's end (a record's extent running on into a constant buffer).
    std::uint64_t last_end = base;
    const auto place = [&]() -> std::uint64_t {
        const int k = static_cast<int>(r() % 10);
        if (k < 5 && memo.lo <= memo.hi && memo.hi - memo.lo > 32) return (memo.lo + r() % (memo.hi - memo.lo)) & ~0xfull;
        if (k < 7) return (last_end - 2048 + r() % 4096) & ~0xfull;
        return base + ((r() % (16ull << 20)) & ~0xfull);
    };
    // A quarter of the homes hold bytes other than their memory's (a copy into them since their fill): across()'s model.
    const auto differs = [](const HomeIndex::Hit& h) { return (index_of(h.memory, h.bytes) & 3) == 0; };
    const auto across_live = [&](std::uint64_t va, std::uint64_t bytes) {
        int r = 0;
        for (const auto& l : live) {
            if (!(l.first < va + bytes && va < l.first + l.second)) continue;
            if (va >= l.first && va + bytes <= l.first + l.second) return 0;
            if (r < 2) r = differs(HomeIndex::Hit{index_of(l.first, l.second), l.first, l.second}) ? 2 : 1;
        }
        return r;
    };
    std::uint64_t across_checked = 0, across_by[3] = {};
    const auto first_live = [&](std::uint64_t va, std::uint64_t bytes, std::uint64_t* m, std::uint32_t* b) {
        bool any = false;
        for (const auto& l : live) {
            if (l.first < va + bytes && va < l.first + l.second && (!any || l.first < *m)) {
                *m = l.first;
                *b = l.second;
                any = true;
            }
        }
        return any;
    };
    for (int step = 0; step < 300000; ++step) {
        const int what = static_cast<int>(r() % 32);
        if (what < 3) {  // a GX thread makes a home: an event, taken in at the next drain
            const std::uint64_t m = place();
            const std::uint32_t b = static_cast<std::uint32_t>(16 + r() % (r() % 2 ? 1024 : 4096)) & ~0xfu;
            if (b && !taken(m, b)) {
                events.push_back({m, b});
                ++made;
            }
        } else if (what == 3) {  // the command processor makes one itself (as a home made again would be)
            const std::uint64_t m = place();
            const std::uint32_t b = static_cast<std::uint32_t>(16 + r() % 4096) & ~0xfu;
            if (b && !taken(m, b)) {
                ix.insert(index_of(m, b), m, b);
                live.push_back({m, b});
            }
        } else if (what < 6 && !live.empty()) {  // ... or ends one (an edge)
            const std::size_t k = r() % live.size();
            ix.erase(index_of(live[k].first, live[k].second), live[k].first);
            live[k] = live.back();
            live.pop_back();
        } else if (what == 6) {
            drain();
        } else {  // a lookup, often inside the last range asked about
            std::uint64_t va, bytes;
            if (r() % 2 && memo.lo <= memo.hi && memo.hi - memo.lo > 4) {
                va = memo.lo + r() % (memo.hi - memo.lo);
                bytes = 1 + r() % (memo.hi - va + (r() % 8 == 0 ? 4096 : 0));
            } else {
                va = base + r() % (16ull << 20);
                bytes = 4 + r() % (r() % 4 ? 4096 : (r() % 4 ? 65536 : (1u << 20)));
            }
            last_end = va + bytes;
            ++queries;
            if (memo.known(va, bytes, ix.version(), made)) {
                ++kept;
                HomeIndex::Hit got, want;
                const bool g = memo.meets(va, bytes, &got);
                drain();
                const bool w = ix.meets(va, bytes, &want);
                if (g) ++kept_meeting;
                if (g != w || (g && (got.index != want.index || got.memory != want.memory || got.bytes != want.bytes))) ++stale;
                const int a = memo.across(va, bytes, differs);
                ++across_checked;
                ++across_by[a];
                if (a != across_live(va, bytes)) ++stale;
            } else {
                drain();
                HomeIndex::Hit hits[RangeMemo::kMost];
                std::uint64_t upto = 0;
                const int n = ix.collect(va, bytes, hits, RangeMemo::kMost, &upto);
                std::vector<std::pair<std::uint64_t, std::uint32_t>> m;
                for (const auto& l : live)
                    if (l.first < va + bytes && va < l.first + l.second) m.push_back(l);
                std::sort(m.begin(), m.end());
                if (n < 0) {
                    ++wrong_collect;  // (every query here is inside the pages' reach)
                } else {
                    ++collected;
                    const std::size_t most = RangeMemo::kMost;
                    if (m.size() > most) ++over;
                    bool same = static_cast<std::size_t>(n) == std::min(m.size(), most) && upto == (m.size() > most ? m[most].first : va + bytes) && upto > va;
                    for (int k = 0; same && k < n; ++k)
                        same = hits[k].memory == m[k].first && hits[k].bytes == m[k].second && hits[k].index == index_of(m[k].first, m[k].second);
                    if (!same) ++wrong_collect;
                    memo.note(va, upto - va, ix.version(), seen, hits, n);
                    std::uint64_t fm = 0;
                    std::uint32_t fb = 0;
                    HomeIndex::Hit h;
                    const bool fl = first_live(va, bytes, &fm, &fb);
                    if (memo.meets(va, bytes, &h) != fl || (fl && (h.memory != fm || h.bytes != fb))) ++stale;
                    if (upto == va + bytes) {  // (the memo holds the whole range: across() answers it)
                        const int a = memo.across(va, bytes, differs);
                        ++across_checked;
                        ++across_by[a];
                        if (a != across_live(va, bytes)) ++stale;
                    }
                }
            }
        }
    }
    check(stale == 0, "every answer the memo gave is the index's", stale, kept);
    check(wrong_collect == 0, "collect: the live homes meeting the range, in order, up to the first past the memo's room", wrong_collect, collected);
    check(kept > queries / 8 && kept_meeting > queries / 100, "the memo answers a vertex record's later lookups, those meeting a home too", kept, kept_meeting);
    check(over > 0, "some ranges met more homes than the memo keeps", over, 0);
    check(across_by[1] > 100 && across_by[2] > 100, "across(): ranges across homes holding their memory's bytes and across others", across_by[1],
          across_by[2]);
    {  // deterministic: a home made inside the memo's range by an event (not drained yet) or by the command processor
        HomeIndex e;
        RangeMemo m;
        const std::uint64_t b0 = 0x400000000ull;
        e.insert(index_of(b0, 64), b0, 64);
        std::uint64_t ev = 0;
        HomeIndex::Hit hs[RangeMemo::kMost];
        std::uint64_t up = 0;
        check(e.collect(b0 + 4096, 1u << 16, hs, RangeMemo::kMost, &up) == 0 && up == b0 + 4096 + (1u << 16), "deterministic: none there", 1, 0);
        m.note(b0 + 4096, 1u << 16, e.version(), ev, hs, 0);
        check(m.known(b0 + 8192, 4096, e.version(), ev) && !m.known(b0 + 4096, (1u << 16) + 16, e.version(), ev) &&
                  !m.known(b0 + 4000, 4096, e.version(), ev) && !m.meets(b0 + 8192, 4096, nullptr),
              "deterministic: inside the range known (none), past either end not", 2, 0);
        ++ev;  // an event: a home made at b0 + 8192, not drained yet
        check(!m.known(b0 + 8192, 4096, e.version(), ev), "deterministic: an event made since: not known", 3, 0);
        e.insert(index_of(b0 + 8192, 64), b0 + 8192, 64);  // drained
        check(e.collect(b0 + 16384, 4096, hs, RangeMemo::kMost, &up) == 0, "deterministic: none at b0 + 16 KiB", 4, 0);
        m.note(b0 + 16384, 4096, e.version(), ev, hs, 0);
        e.insert(index_of(b0 + 16384 + 1024, 64), b0 + 16384 + 1024, 64);  // the command processor's own
        check(!m.known(b0 + 16384, 4096, e.version(), ev) && e.meets(b0 + 16384, 4096, nullptr),
              "deterministic: a home made by the command processor since: not known", 5, 0);
        // A record's extent [b0 + 16 KiB, +12 KiB) running on into two homes, one across a page edge: both kept, in order,
        // and the answers inside it - before them none, across the first's edge the first, between them none, inside the
        // second the second.
        e.insert(index_of(b0 + 24576 - 32, 96), b0 + 24576 - 32, 96);
        const int n = e.collect(b0 + 16384, 12288, hs, RangeMemo::kMost, &up);
        check(n == 2 && up == b0 + 16384 + 12288 && hs[0].memory == b0 + 16384 + 1024 && hs[0].bytes == 64 && hs[1].memory == b0 + 24576 - 32 &&
                  hs[1].bytes == 96,
              "deterministic: collect over two homes", static_cast<std::uint64_t>(n), 0);
        m.note(b0 + 16384, 12288, e.version(), ev, hs, n);
        HomeIndex::Hit h;
        check(m.known(b0 + 16384, 512, e.version(), ev) && !m.meets(b0 + 16384, 512, nullptr), "deterministic: before the first home: none", 6, 0);
        check(m.meets(b0 + 16384 + 1000, 64, &h) && h.memory == b0 + 16384 + 1024, "deterministic: across the first home's start: it", 7, 0);
        check(!m.meets(b0 + 16384 + 2048, 1024, nullptr), "deterministic: between the homes: none", 8, 0);
        check(!m.meets(b0 + 16384, 1024, nullptr) && !m.meets(b0 + 16384 + 1024 + 64, 64, nullptr),
              "deterministic: a range ending at a home's start, or starting at its end: none", 10, 0);
        check(e.collect(b0 + 16384 + 1024 + 64, 64, hs, RangeMemo::kMost, &up) == 0 && e.collect(b0 + 16384, 1024, hs, RangeMemo::kMost, &up) == 0,
              "deterministic: collect - a range at a home's end or up to its start meets none", 11, 0);
        check(m.meets(b0 + 24576, 16, &h) && h.memory == b0 + 24576 - 32 && h.bytes == 96, "deterministic: inside the second (its second page): it", 9, 0);
        // across(): the first home differs, the second holds its memory's bytes.
        const auto first_differs = [&](const HomeIndex::Hit& x) { return x.memory == b0 + 16384 + 1024; };
        check(m.across(b0 + 16384, 512, first_differs) == 0 && m.across(b0 + 16384 + 1024 + 8, 16, first_differs) == 0 &&
                  m.across(b0 + 16384 + 1000, 64, first_differs) == 2 && m.across(b0 + 24576 - 64, 64, first_differs) == 1 &&
                  m.across(b0 + 16384 + 1000, 8192, first_differs) == 2 && m.across(b0 + 16384 + 2048, 8192, first_differs) == 1,
              "deterministic: across() - none, inside one, across the one that differs, across the other, across both", 12, 0);
    }
    std::printf("gxvk_homes_test: range memo: %llu lookups, %llu answered by the memo (%llu meeting a home), %llu stale; %llu collected "
                "exactly, %llu over the memo's room; across() %llu checked (none %llu, homes holding their memory's bytes %llu, "
                "others %llu)\n",
                static_cast<unsigned long long>(queries), static_cast<unsigned long long>(kept), static_cast<unsigned long long>(kept_meeting),
                static_cast<unsigned long long>(stale), static_cast<unsigned long long>(collected), static_cast<unsigned long long>(over),
                static_cast<unsigned long long>(across_checked), static_cast<unsigned long long>(across_by[0]),
                static_cast<unsigned long long>(across_by[1]), static_cast<unsigned long long>(across_by[2]));
}

// A vertex record's lookups as the command processor makes them (gxvk_homes_vk.cpp homes_read_locked, render.cpp
// plan_vertex_input): draws of a few records each, every record a few elements whose ranges lie inside its extent; an
// element is answered by the draw's clear records (ClearRecords, while the homes' stamp - the index's version plus the
// events made - stands), else by the memo (known), else the homes' events are drained and collected over the record's
// extent into the memo; an element meeting no home whose record's extent the memo now holds clear (RangeMemo::none_over,
// at the stamp read with it) is noted for the draw. Homes made by the GX threads' events - often inside a record's
// extent a draw already found clear, the change it must not miss - by the command processor, ended. Every answer is
// checked against the live homes after a drain: a home meeting the element's range missed, or one reported where none
// is, is a failure.
void clear_records_test() {
    using gxvk_homes::ClearRecords;
    using gxvk_homes::HomeIndex;
    using gxvk_homes::RangeMemo;
    HomeIndex ix;
    RangeMemo memo;
    std::mt19937_64 r(31);
    const std::uint64_t base = 0x700000000ull;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> live, events;
    std::uint64_t made = 0, seen = 0, elements = 0, by_clear = 0, by_memo = 0, collected = 0, noted = 0, wrong = 0;
    const auto taken = [&](std::uint64_t m, std::uint32_t b) {
        for (const auto& l : live)
            if (m < l.first + l.second && l.first < m + b) return true;
        for (const auto& l : events)
            if (m < l.first + l.second && l.first < m + b) return true;
        return false;
    };
    const auto drain = [&]() {
        for (const auto& e : events) {
            ix.insert(index_of(e.first, e.second), e.first, e.second);
            live.push_back(e);
        }
        events.clear();
        seen = made;
    };
    const auto stamp = [&]() { return ix.version() + made; };
    std::vector<std::pair<std::uint64_t, std::uint64_t>> recs;  // the draw's records' extents
    ClearRecords clear;
    for (int step = 0; step < 300000; ++step) {
        const int what = static_cast<int>(r() % 40);
        if (what < 3) {  // a GX thread makes a home: an event - half the time inside one of the draw's records
            std::uint64_t m = base + ((r() % (32ull << 20)) & ~0xfull);
            if (!recs.empty() && r() % 2) {
                const auto& x = recs[r() % recs.size()];
                m = (x.first + r() % (x.second - x.first)) & ~0xfull;
            }
            const std::uint32_t b = static_cast<std::uint32_t>(16 + r() % 2048) & ~0xfu;
            if (b && !taken(m, b)) {
                events.push_back({m, b});
                ++made;
            }
        } else if (what == 3) {  // the command processor makes one itself
            std::uint64_t m = base + ((r() % (32ull << 20)) & ~0xfull);
            if (!recs.empty() && r() % 2) m = (recs[0].first + r() % (recs[0].second - recs[0].first)) & ~0xfull;
            const std::uint32_t b = static_cast<std::uint32_t>(16 + r() % 1024) & ~0xfu;
            if (b && !taken(m, b)) {
                ix.insert(index_of(m, b), m, b);
                live.push_back({m, b});
            }
        } else if (what < 6 && !live.empty()) {  // ... or ends one
            const std::size_t k = r() % live.size();
            ix.erase(index_of(live[k].first, live[k].second), live[k].first);
            live[k] = live.back();
            live.pop_back();
        } else if (what == 6 || recs.empty()) {  // a new draw: 1-4 records, their clear list empty
            recs.clear();
            clear = ClearRecords{};
            for (int k = 1 + static_cast<int>(r() % 4); k > 0; --k) {
                const std::uint64_t lo = base + ((r() % (32ull << 20)) & ~0xfull);
                recs.push_back({lo, lo + 64 + r() % (r() % 4 ? 8192 : (1u << 18))});
            }
        } else {  // an element of one of the draw's records
            const auto& x = recs[r() % recs.size()];
            const std::uint64_t off = r() % std::min<std::uint64_t>(64, x.second - x.first - 1);
            const std::uint64_t va = x.first + off, bytes = 1 + r() % (x.second - va);
            ++elements;
            bool got = false;  // a home meets the element's range
            if (clear.clear(va, bytes, stamp())) {
                ++by_clear;
            } else {
                HomeIndex::Hit h;
                if (memo.known(va, bytes, ix.version(), made)) {
                    ++by_memo;
                    got = memo.meets(va, bytes, &h);
                } else {
                    ++collected;
                    drain();
                    std::uint64_t upto = 0;
                    int n = ix.collect(x.first, x.second - x.first, memo.hit, RangeMemo::kMost, &upto);
                    std::uint64_t lo = x.first;
                    if (n >= 0 && upto < va + bytes && lo < va) {
                        n = ix.collect(va, bytes, memo.hit, RangeMemo::kMost, &upto);
                        lo = va;
                    }
                    memo.set(lo, upto - lo, ix.version(), seen, n);
                    got = memo.meets(va, bytes, &h);
                }
                if (!got && memo.none_over(x.first, x.second, ix.version(), made)) {
                    clear.note(x.first, x.second, stamp());
                    ++noted;
                }
            }
            drain();
            bool want = false;
            for (const auto& l : live)
                if (l.first < va + bytes && va < l.first + l.second) want = true;
            if (got != want) ++wrong;
        }
    }
    check(wrong == 0, "every element's answer is the index's after a drain", wrong, elements);
    check(by_clear > elements / 10 && noted > 1000 && by_memo > 1000, "the draws' clear records and the memo both answer elements", by_clear, by_memo);
    {  // deterministic: a record noted clear, then a home made inside it by an event (not drained) and by the CP itself
        HomeIndex e;
        RangeMemo m;
        ClearRecords c;
        const std::uint64_t b0 = 0x800000000ull;
        std::uint64_t ev = 0, up = 0;
        const int n = e.collect(b0, 4096, m.hit, RangeMemo::kMost, &up);
        m.set(b0, up - b0, e.version(), ev, n);
        check(n == 0 && m.none_over(b0, b0 + 4096, e.version(), ev) && !m.none_over(b0, b0 + 4097, e.version(), ev),
              "deterministic: the extent clear; a longer range not known", 1, 0);
        c.note(b0, b0 + 4096, e.version() + ev);
        check(c.clear(b0, 4096, e.version() + ev) && c.clear(b0 + 12, 4084, e.version() + ev) && c.clear(b0 + 16, 64, e.version() + ev) &&
                  !c.clear(b0, 4097, e.version() + ev) && !c.clear(b0 + 12, 4085, e.version() + ev) && !c.clear(b0 - 4, 64, e.version() + ev),
              "deterministic: clear for ranges inside that extent only", 2, 0);
        ++ev;  // a home made inside it by a GX thread
        check(!c.clear(b0 + 12, 64, e.version() + ev) && !m.none_over(b0, b0 + 4096, e.version(), ev), "deterministic: an event since: not clear", 3, 0);
        e.insert(index_of(b0 + 1024, 64), b0 + 1024, 64);
        check(!c.clear(b0 + 12, 64, e.version() + ev - 1), "deterministic: a home put in the index since: not clear", 4, 0);
        const int n2 = e.collect(b0, 4096, m.hit, RangeMemo::kMost, &up);
        m.set(b0, up - b0, e.version(), ev, n2);
        check(n2 == 1 && !m.none_over(b0, b0 + 4096, e.version(), ev) && m.none_over(b0, b0 + 1024, e.version(), ev),
              "deterministic: a home inside: the extent not clear, the part before it clear", 5, 0);
    }
    std::printf("gxvk_homes_test: clear records: %llu elements, %llu answered by the draw's clear records, %llu by the memo, %llu collected "
                "(%llu records noted clear), %llu wrong\n",
                static_cast<unsigned long long>(elements), static_cast<unsigned long long>(by_clear), static_cast<unsigned long long>(by_memo),
                static_cast<unsigned long long>(collected), static_cast<unsigned long long>(noted), static_cast<unsigned long long>(wrong));
}

// Settled homes (host/gxvk_homes_settle.h, BBHOST_GXVK_HOMES_FLUSH=cpu) against a GPU that runs the submissions behind
// the command processor: homes holding a value each, a ring of a few pieces of captures that the GX thread writes again
// once a piece's tokens were walked and the newest submission that read one of its captures has completed (as
// host/cb_capture.cpp's), copy-backs captured or not (the ring busy: the GPU path, a staged copy), bindings of a home's
// own bytes or its capture, bindings past the capture's bytes and copies back to guest memory (the capture put in place
// on the GPU first), GPU copies pending and recorded at flush points, submissions run one to three behind and retired
// in order - each retire settling the ready homes before the GX thread may reuse a piece. Every read the GPU makes
// must find the value the copy-backs' order gives at the point the binding was recorded; at the end every home holds
// its newest value, none settling, the list empty.
void settle_model_test() {
    using namespace gxvk_homes;
    constexpr int kHomes = 24, kPieces = 6, kPerPiece = 4;
    std::mt19937_64 r(29);
    struct Loc {
        int kind = 0;  // 0 a home's bytes, 1 a ring slot, 2 a staged copy (never written again)
        int a = 0, b = 0;
    };
    struct Cmd {
        bool copy = false;
        Loc loc;              // read: where; copy: the source
        int dst = -1;         // copy: the home
        std::uint64_t want = 0;
    };
    std::uint64_t home_mem[kHomes] = {}, logical[kHomes] = {};
    Settle st[kHomes];
    SettleList list;
    std::uint64_t ring[kPieces][kPerPiece] = {};
    std::uint32_t lap[kPieces] = {}, tokens[kPieces] = {};
    std::uint64_t pserial[kPieces] = {};
    int cur = -1, slot_n = kPerPiece;
    std::vector<std::uint64_t> staged;
    struct Pend {
        int home;
        Loc src;
    };
    std::vector<Pend> pending;
    std::vector<Cmd> rec;
    std::deque<std::pair<std::uint64_t, std::vector<Cmd>>> flight;  // submitted, not yet run
    std::uint64_t flushes = 0, executed = 0, completed = 0, published = 0, next_value = 1;
    std::uint64_t bad_reads = 0, reads = 0, settles = 0, captured = 0, missed = 0, edges = 0, cap_reads = 0;
    const auto value_at = [&](const Loc& l) -> std::uint64_t {
        return l.kind == 0 ? home_mem[l.a] : l.kind == 1 ? ring[l.a][l.b] : staged[static_cast<std::size_t>(l.a)];
    };
    const auto bound = [&](std::uint32_t piece, std::uint64_t serial) {
        const int p = static_cast<int>(piece & 0xffff);
        if ((piece >> 16) == lap[p] && pserial[p] < serial + 1) pserial[p] = serial + 1;
    };
    const auto capture = [&](std::uint64_t v, std::uint32_t* at, std::uint32_t* piece) {
        if (cur < 0 || slot_n == kPerPiece) {
            const int p = (cur + 1) % kPieces;
            if (tokens[p] != 0 || pserial[p] > published) return false;  // still in use: not captured
            cur = p;
            slot_n = 0;
            ++lap[p];
            pserial[p] = 0;
        }
        ring[cur][slot_n] = v;
        ++tokens[cur];
        *at = static_cast<std::uint32_t>(cur * kPerPiece + slot_n++);
        *piece = (lap[cur] << 16) | static_cast<std::uint32_t>(cur);
        return true;
    };
    const auto cap_loc = [&](std::uint32_t at) { return Loc{1, static_cast<int>(at) / kPerPiece, static_cast<int>(at) % kPerPiece}; };
    const auto flush = [&]() {
        for (const Pend& p : pending) {
            rec.push_back(Cmd{true, p.src, p.home, 0});
            st[p.home].stamp_gpu(flushes);
        }
        pending.clear();
    };
    const auto unsettle = [&](int h) {
        if (!st[h].settling()) return;
        pending.push_back({h, cap_loc(st[h].at)});
        bound(st[h].piece, flushes);
        st[h].clear();
        ++edges;
    };
    const auto read = [&](const Loc& l, int h) {
        rec.push_back(Cmd{false, l, -1, logical[h]});
        ++reads;
    };
    const auto submit = [&]() {
        flush();
        flight.emplace_back(flushes++, std::move(rec));
        rec.clear();
    };
    const auto run_one = [&]() {
        if (flight.empty()) return;
        for (const Cmd& c : flight.front().second) {
            if (c.copy) {
                home_mem[c.dst] = value_at(c.loc);
            } else if (value_at(c.loc) != c.want) {
                if (++bad_reads <= 4) std::printf("FAIL: settle model: a read in submission %llu found %llu, wanted %llu (loc %d/%d/%d)\n",
                                                  static_cast<unsigned long long>(flight.front().first), static_cast<unsigned long long>(value_at(c.loc)),
                                                  static_cast<unsigned long long>(c.want), c.loc.kind, c.loc.a, c.loc.b);
            }
        }
        flight.pop_front();
        ++executed;
    };
    const auto retire = [&]() {
        if (completed >= executed) return;
        ++completed;
        settles += list.retire(
            completed, [&](std::uint32_t index) -> Settle* { return &st[index]; },
            [&](std::uint32_t index, Settle& s) { home_mem[index] = ring[s.at / kPerPiece][s.at % kPerPiece]; });
        published = completed;  // (after the settles: the GX thread may reuse a piece from here on)
    };
    for (int step = 0; step < 400000; ++step) {
        const int what = static_cast<int>(r() % 100);
        const int h = static_cast<int>(r() % kHomes);
        if (what < 18) {  // a copy-back of home h, a new value
            const std::uint64_t v = next_value++;
            std::uint32_t at = 0, piece = 0;
            const bool whole = r() % 16 != 0;
            bool gpu_pending = false;  // a GPU copy into it pending (homes_settle_in_locked leaves the copy-back to the GPU path)
            for (const Pend& p : pending) gpu_pending |= p.home == h;
            const bool took = capture(v, &at, &piece);
            if (took && whole && !gpu_pending && settle_takes(0, 64, 64)) {
                st[h].set(at, piece, 64);
                list.add(static_cast<std::uint32_t>(h), st[h]);
                bound(piece, flushes);
                ++captured;
            } else {  // the GPU path: the capture (or, the ring busy, a staged copy) copied in, after the slot's capture
                unsettle(h);
                if (took) {
                    pending.push_back({h, cap_loc(at)});
                    bound(piece, flushes);
                } else {
                    staged.push_back(v);
                    pending.push_back({h, Loc{2, static_cast<int>(staged.size() - 1), 0}});
                }
                ++missed;
            }
            if (took) --tokens[piece & 0xffff];  // (its token walked)
            logical[h] = v;
        } else if (what < 70) {  // a binding of home h (by handle or by address: the same choice)
            const bool past = r() % 32 == 0;
            const SettleBind b = settle_bind(st[h], 0, past ? 80 : 64);
            if (past && st[h].settling()) check(b == SettleBind::kPast, "settle: a binding past the capture's bytes", static_cast<std::uint64_t>(h), 80);
            if (b == SettleBind::kCapture) {
                read(cap_loc(st[h].at), h);
                bound(st[h].piece, flushes);
                ++cap_reads;
            } else {
                if (b == SettleBind::kPast) {
                    unsettle(h);
                    flush();
                }
                // a GPU copy into it pending (the GPU path): the binding takes its source, as homes_bind_locked's
                const Pend* newest = nullptr;
                for (const Pend& p : pending)
                    if (p.home == h) newest = &p;
                if (newest) {
                    read(newest->src, h);
                    if (newest->src.kind == 1) bound((lap[newest->src.a] << 16) | static_cast<std::uint32_t>(newest->src.a), flushes);
                } else {
                    read(Loc{0, h, 0}, h);
                    st[h].stamp_read(flushes);
                }
            }
        } else if (what < 73) {  // home h copied back to guest memory (a GPU copy reading it, in stream order)
            unsettle(h);
            flush();
            read(Loc{0, h, 0}, h);
            st[h].stamp_read(flushes);
        } else if (what < 80) {
            flush();
        } else if (what < 88 || rec.size() > 64) {
            submit();
        } else if (what < 96 || flight.size() > 3) {
            run_one();
        } else {
            retire();
        }
        if (flight.size() > 3) run_one();
        if (r() % 2) retire();
    }
    submit();
    while (!flight.empty()) run_one();
    while (completed < executed) retire();
    submit();  // (the settles' homes read once more, by a recording after them)
    for (int h = 0; h < kHomes; ++h) {
        read(Loc{0, h, 0}, h);
        check(!st[h].settling(), "settle: every home settled at the end", static_cast<std::uint64_t>(h), st[h].at);
    }
    submit();
    while (!flight.empty()) run_one();
    while (completed < executed) retire();
    for (int h = 0; h < kHomes; ++h) check(home_mem[h] == logical[h], "settle: every home holds its newest value", static_cast<std::uint64_t>(h), home_mem[h]);
    check(list.empty(), "settle: the list empty at the end", list.size(), 0);
    check(bad_reads == 0, "settle: every read found the copy-backs' order's value", bad_reads, reads);
    check(settles > captured / 2 && cap_reads > 0 && edges > 0, "settle: the model settles, binds captures and puts some in place on the GPU", settles, captured);
    std::printf("gxvk_homes_test: settled homes: %llu reads (%llu of captures), %llu copy-backs captured and %llu settled, %llu on the GPU "
                "(%llu captures put in place there); %llu wrong reads\n",
                static_cast<unsigned long long>(reads), static_cast<unsigned long long>(cap_reads), static_cast<unsigned long long>(captured),
                static_cast<unsigned long long>(settles), static_cast<unsigned long long>(missed), static_cast<unsigned long long>(edges),
                static_cast<unsigned long long>(bad_reads));
}

// The splice's second look at the homes a pool thread's list-mode draw read (gxvk_homes.h splice_holds), against what
// the command processor's own answer at the draw's token would bind. The pool commits draws ahead of the command
// processor: a home bound by handle (the draw names it: live or ended, filled, no copy pending - homes_bind_locked's
// list mode) noted by its handle, and a range read inside a home by address (the index as last published: a live home,
// filled, no copy pending - pool_holding) noted with addr_note. Meanwhile GX makes homes (over free memory, and over a
// live home's memory: that one ends at the drain) and ends them (gone, or a CPU map: copied back to guest memory at the
// drain), the CPU writes memory no home holds, and the command processor drains the events, fills homes, puts copies
// into them (pending: a draw after one binds the copy's source) and in place (a flush), and takes ended homes back
// some steps on (the next generation). At each draw's token the splice asks its notes as they stand there (events
// waiting: not drained); a spliced draw reads what its home holds in place there. The draw in order binds what the
// command processor answers there: by handle, the home while its generation stands (a pending copy's source first),
// else guest memory; by address, after the drain its lookup takes, the live home over the range (its newest bytes) or
// guest memory. A splice reading other bytes than the draw in order is a failure. A fall where they are the same is
// counted, not failed (the rule may be conservative), but most unchanged draws must splice; and the model must meet
// each hazard the by-address notes guard against - a copy pending, an end, a newer home's event not drained - or it
// proves nothing (without those notes the spliced draw read the bytes before the copy).
void splice_model_test() {
    using namespace gxvk_homes;
    constexpr int kSlots = 10, kIdx = 32, kTakeBack = 9, kSteps = 400000;
    std::mt19937_64 r(41);
    struct Entry {
        std::uint32_t word = 0;  // generation << 8 | state
        bool filled = false, indexed = false, end_queued = false;
        std::uint32_t pending = 0;
        int slot = -1, ended_at = -1;
        std::uint64_t inplace = 0, newest = 0;  // the bytes in place on the GPU here, and what a binding after the copies reads
    };
    Entry h[kIdx];
    std::uint64_t guest[kSlots] = {};
    int at[kSlots];  // the index: the home over each slot (-1: none)
    for (int& a : at) a = -1;
    struct Event {
        int kind, index;  // 0 made, 1 gone, 2 a CPU map
    };
    std::vector<Event> events;
    struct Draw {
        int slot, index;
        std::uint32_t note;
        std::uint32_t word;              // the home's word at the commit
        std::uint64_t inplace, newest;  // and its bytes
    };
    std::deque<Draw> draws;
    std::uint64_t value = 1;
    int step = 0;
    const auto state = [&](int i) { return h[i].word & 0xff; };
    const auto gen = [&](int i) { return (h[i].word >> 8) & 0xff; };
    const auto end_locked = [&](int i, bool map) {
        Entry& e = h[i];
        if (e.end_queued) return;
        if (map && e.filled) guest[e.slot] = e.newest;  // (copied back, its pending copies first)
        if (e.indexed && at[e.slot] == i) at[e.slot] = -1;
        e.indexed = false;
        e.end_queued = true;
        e.ended_at = step;
    };
    const auto drain = [&]() {
        for (const Event& ev : events) {
            Entry& e = h[ev.index];
            if (ev.kind == 0) {
                if ((e.word & 0xff) != kHomeLive || e.indexed) continue;
                if (const int o = at[e.slot]; o >= 0) {  // an older home over its memory ends (replaced)
                    if (state(o) == kHomeLive) h[o].word = (h[o].word & ~0xffu) | kHomeEnded;
                    end_locked(o, false);
                }
                at[e.slot] = ev.index;
                e.indexed = true;
            } else {
                end_locked(ev.index, ev.kind == 2);
            }
        }
        events.clear();
    };
    const auto fill = [&](int i) {
        if (!h[i].filled) {
            h[i].inplace = h[i].newest = guest[h[i].slot];
            h[i].filled = true;
        }
    };
    const auto pick = [&](auto want) {  // a random entry meeting `want`, or -1
        const int from = static_cast<int>(r() % kIdx);
        for (int k = 0; k < kIdx; ++k) {
            const int i = (from + k) % kIdx;
            if (want(i)) return i;
        }
        return -1;
    };
    std::uint64_t spliced = 0, fell_same = 0, unchanged = 0, unchanged_spliced = 0, wrong = 0, by_handle_ended = 0;
    std::uint64_t guarded[3] = {};  // by-address falls where the bytes differed: a copy pending, the home ended or remade, events waiting
    for (step = 0; step < kSteps; ++step) {
        const int op = static_cast<int>(r() % 100);
        if (op < 6) {  // GX makes a home over a slot
            const int i = pick([&](int k) { return state(k) == kHomeFree; });
            if (i < 0) continue;
            Entry& e = h[i];
            e.word = (gen(i) << 8) | kHomeLive;
            e.filled = e.indexed = e.end_queued = false;
            e.pending = 0;
            e.slot = static_cast<int>(r() % kSlots);
            e.ended_at = -1;
            e.inplace = e.newest = 0;
            events.push_back({0, i});
        } else if (op < 10) {  // GX ends one: its buffer gone, or a CPU map
            const int i = pick([&](int k) { return state(k) == kHomeLive; });
            if (i < 0) continue;
            const bool map = r() % 3 == 0;
            h[i].word = (h[i].word & ~0xffu) | (map ? kHomeMapped : kHomeEnded);
            events.push_back({map ? 2 : 1, i});
        } else if (op < 16) {  // the command processor drains
            drain();
        } else if (op < 26) {  // a draw in order binds a home: filled at its first use
            const int i = pick([&](int k) { return state(k) == kHomeLive; });
            if (i >= 0) fill(i);
        } else if (op < 38) {  // a copy-back into a home (after a drain, through the index): pending until a flush
            drain();
            const int s = static_cast<int>(r() % kSlots);
            if (at[s] < 0) continue;
            fill(at[s]);
            h[at[s]].pending += 1;
            h[at[s]].newest = value++;
        } else if (op < 46) {  // a flush puts every pending copy in place
            for (Entry& e : h) {
                if (e.pending) e.inplace = e.newest;
                e.pending = 0;
            }
        } else if (op < 50) {  // taken back: the next generation, free
            for (int i = 0; i < kIdx; ++i) {
                Entry& e = h[i];
                if (!e.end_queued || step - e.ended_at < kTakeBack) continue;
                e.word = (((gen(i) + 1) & 0xff) << 8) | kHomeFree;
                e.filled = e.indexed = e.end_queued = false;
                e.pending = 0;
                e.slot = e.ended_at = -1;
            }
        } else if (op < 56) {  // the CPU writes memory no home is over
            const int s = static_cast<int>(r() % kSlots);
            if (at[s] < 0) guest[s] = value++;
        } else if (op < 80) {  // a pool thread commits a draw
            if (draws.size() >= 8) continue;
            if (r() % 2) {  // by address: the index as published (the last drain's)
                const int s = static_cast<int>(r() % kSlots), i = at[s];
                if (i < 0 || state(i) != kHomeLive || !h[i].filled || h[i].pending) continue;  // (none: not ours; else stopped)
                draws.push_back({s, i, addr_note(static_cast<std::uint32_t>(i), gen(i)), h[i].word, h[i].inplace, h[i].newest});
            } else {  // by handle: a home the draw names
                const int i = pick([&](int k) { return (state(k) == kHomeLive || state(k) == kHomeEnded) && h[k].filled && !h[k].pending; });
                if (i < 0) continue;
                draws.push_back({h[i].slot, i, handle_of(static_cast<std::uint32_t>(i), gen(i)), h[i].word, h[i].inplace, h[i].newest});
            }
        } else {  // the command processor reaches the oldest draw's token
            if (draws.empty()) continue;
            const Draw d = draws.front();
            draws.pop_front();
            const Entry& e = h[d.index];
            const bool addr = noted_by_address(d.note);
            const bool waiting = !events.empty();
            const bool same_gen = gen(d.index) == handle_gen(d.note);
            const std::uint32_t st = state(d.index), pend = e.pending;  // (at the token: the draw in order drains below)
            // (Nothing happened to its home since the commit, and no event is waiting: it must splice.)
            const bool was_unchanged = e.word == d.word && e.inplace == d.inplace && e.newest == d.newest && !e.pending && !waiting;
            const bool holds = splice_holds(d.note, e.word, e.filled, e.pending, addr && waiting);
            const std::uint64_t read = e.inplace;  // a spliced draw: the home's bytes in place
            std::uint64_t want = 0;                 // the draw in order
            if (!addr) {
                const bool bound = same_gen && (state(d.index) == kHomeLive || state(d.index) == kHomeEnded);
                want = bound ? (e.pending ? e.newest : e.inplace) : guest[d.slot];
            } else {
                drain();
                const int i = at[d.slot];
                if (i >= 0) fill(i);
                want = i >= 0 ? h[i].newest : guest[d.slot];
            }
            if (was_unchanged) {
                ++unchanged;
                if (holds) ++unchanged_spliced;
            }
            if (holds) {
                ++spliced;
                if (!addr && st == kHomeEnded) ++by_handle_ended;
                if (read != want) {
                    ++wrong;
                    check(false, addr ? "a spliced draw read a home by address the draw in order would not have read"
                                      : "a spliced draw read a home by handle the draw in order would not have read",
                          d.slot, d.note);
                }
            } else if (read == want) {
                ++fell_same;
            } else if (addr) {
                ++guarded[pend ? 0 : !same_gen || st != kHomeLive ? 1 : 2];
            }
        }
    }
    check(guarded[0] > 0 && guarded[1] > 0 && guarded[2] > 0, "the model met each by-address hazard (a copy pending, an end, an event waiting)",
          guarded[0], guarded[1] * 1000000 + guarded[2]);
    check(by_handle_ended > 0, "a home bound by handle after its end spliced", by_handle_ended, 0);
    check(unchanged > 0 && unchanged_spliced == unchanged, "every draw with nothing changed spliced", unchanged_spliced, unchanged);
    // The rule's cases one by one: by handle, live or ended; by address, live only and no event waiting; a generation,
    // a fill, a copy pending each stop both.
    const std::uint32_t hn = handle_of(7, 3), an = addr_note(7, 3);
    check(handle_index(an) == 7 && handle_gen(an) == 3 && noted_by_address(an) && !noted_by_address(hn) && !is_handle(an), "the by-address note's packing", an, hn);
    check(splice_holds(hn, 3u << 8 | kHomeLive, true, 0, false) && splice_holds(hn, 3u << 8 | kHomeEnded, true, 0, false) &&
              splice_holds(hn, 3u << 8 | kHomeLive, true, 0, true),
          "by handle: live or ended, events waiting or not", hn, 0);
    check(!splice_holds(hn, 3u << 8 | kHomeMapped, true, 0, false) && !splice_holds(hn, 4u << 8 | kHomeLive, true, 0, false) &&
              !splice_holds(hn, 3u << 8 | kHomeLive, false, 0, false) && !splice_holds(hn, 3u << 8 | kHomeLive, true, 1, false),
          "by handle: not mapped, another generation, unfilled or a copy pending", hn, 0);
    check(splice_holds(an, 3u << 8 | kHomeLive, true, 0, false), "by address: live, nothing changed", an, 0);
    check(!splice_holds(an, 3u << 8 | kHomeEnded, true, 0, false) && !splice_holds(an, 3u << 8 | kHomeMapped, true, 0, false) &&
              !splice_holds(an, 3u << 8 | kHomeLive, true, 0, true) && !splice_holds(an, 4u << 8 | kHomeLive, true, 0, false) &&
              !splice_holds(an, 3u << 8 | kHomeLive, true, 2, false) && !splice_holds(an, 3u << 8 | kHomeLive, false, 0, false),
          "by address: not ended, mapped, with events waiting, another generation, a copy pending or unfilled", an, 0);
    std::printf("gxvk_homes_test: splices: %llu spliced (%llu of %llu draws with nothing changed), %llu fell with the same bytes; by address "
                "kept from stale bytes: %llu a copy pending, %llu ended or made again, %llu an event waiting; %llu by handle after the "
                "end; %llu wrong reads\n",
                static_cast<unsigned long long>(spliced), static_cast<unsigned long long>(unchanged_spliced),
                static_cast<unsigned long long>(unchanged), static_cast<unsigned long long>(fell_same),
                static_cast<unsigned long long>(guarded[0]), static_cast<unsigned long long>(guarded[1]),
                static_cast<unsigned long long>(guarded[2]), static_cast<unsigned long long>(by_handle_ended),
                static_cast<unsigned long long>(wrong));
}

void concurrent_test() {
    using gxvk_homes::HomeIndex;
    HomeIndex ix;
    const std::uint64_t base = 0x300000000ull;
    // Homes that stay: 64 of 4 KiB, 64 KiB apart.
    constexpr int kStable = 64;
    const auto stable_at = [&](int k) { return base + static_cast<std::uint64_t>(k) * 0x10000; };
    for (int k = 0; k < kStable; ++k) ix.insert(index_of(stable_at(k), 4096), stable_at(k), 4096);
    // Pairs the writer swaps in one batch: A at the slot, 40 KiB (ten pages); B 256 bytes on, 40 KiB less 512. Both hold
    // the probe, a page and a half in.
    constexpr int kPairs = 32;
    const auto pair_at = [&](int k) { return base + 0x1000000 + static_cast<std::uint64_t>(k) * 0x10000; };
    const auto a_of = [&](int k) { return Live{index_of(pair_at(k), 40960), pair_at(k), 40960}; };
    const auto b_of = [&](int k) { return Live{index_of(pair_at(k) + 256, 40448), pair_at(k) + 256, 40448}; };
    std::vector<int> pair_b(kPairs, 0);
    for (int k = 0; k < kPairs; ++k) ix.insert(a_of(k).index, a_of(k).memory, a_of(k).bytes);
    // Homes made and ended at random in 16 MiB; 16 MiB nobody touches.
    const std::uint64_t churn = base + 0x2000000, empty = base + 0x3000000;
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> batches{0};
    std::thread writer([&] {
        std::mt19937_64 r(99);
        std::vector<Live> live;
        while (!stop.load(std::memory_order_relaxed)) {
            {
                const HomeIndex::Batch b(ix);
                for (int n = 0; n < 4; ++n) {
                    const int k = static_cast<int>(r() % kPairs);
                    const Live from = pair_b[k] ? b_of(k) : a_of(k), to = pair_b[k] ? a_of(k) : b_of(k);
                    if (!ix.erase(from.index, from.memory)) check(false, "the writer's erase of a pair's home", from.memory, from.bytes);
                    ix.insert(to.index, to.memory, to.bytes);
                    pair_b[k] ^= 1;
                }
                if (live.size() < 200 || r() % 2) {
                    const std::uint32_t bytes = static_cast<std::uint32_t>(16 * (1 + r() % 1024));
                    const std::uint64_t memory = churn + 16 * (r() % (0x1000000 / 16 - 1024));
                    bool over = false;
                    for (const Live& l : live) over |= l.memory < memory + bytes && memory < l.memory + l.bytes;
                    if (!over) {
                        ix.insert(index_of(memory, bytes), memory, bytes);
                        live.push_back({index_of(memory, bytes), memory, bytes});
                    }
                } else {
                    const std::size_t k = r() % live.size();
                    ix.erase(live[k].index, live[k].memory);
                    live[k] = live.back();
                    live.pop_back();
                }
            }
            batches.fetch_add(1, std::memory_order_relaxed);
            // (The command processor drains its events between draws; three batches in four come right after another.)
            if (r() % 4 == 0) std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    });
    std::atomic<std::uint64_t> asked{0}, unsure{0};
    const auto reader = [&](int seed) {
        std::mt19937_64 r(seed);
        std::uint64_t n = 0, u = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            HomeIndex::Hit h;
            const int what = static_cast<int>(r() % 4);
            if (what == 0) {
                const int k = static_cast<int>(r() % kStable);
                const std::uint64_t va = stable_at(k) + 16 * (r() % 255);
                const int a = ix.read_meets(va, 16, &h);
                if (a == HomeIndex::kReadUnsure) ++u;
                else check(a == HomeIndex::kReadMeets && h.memory == stable_at(k) && h.bytes == 4096 && h.index == index_of(h.memory, h.bytes),
                           "a home that stays, found", va, 16);
            } else if (what == 1) {
                const int k = static_cast<int>(r() % kPairs);
                const std::uint64_t va = pair_at(k) + 6144;
                const int a = ix.read_meets(va, 4, &h);
                if (a == HomeIndex::kReadUnsure) ++u;
                else check(a == HomeIndex::kReadMeets && ((h.memory == a_of(k).memory && h.bytes == a_of(k).bytes) ||
                                                          (h.memory == b_of(k).memory && h.bytes == b_of(k).bytes)) &&
                               h.index == index_of(h.memory, h.bytes),
                           "one of a swapped pair, never neither", va, 4);
            } else if (what == 2) {
                const std::uint64_t va = empty + 16 * (r() % (0x1000000 / 16 - 4096));
                const int a = ix.read_meets(va, 16 * (1 + r() % 1024), &h);
                if (a == HomeIndex::kReadUnsure) ++u;
                else check(a == HomeIndex::kReadNone, "nothing where nothing ever was", va, 16);
            } else {
                const std::uint64_t va = churn + 16 * (r() % (0x1000000 / 16 - 4096)), bytes = 16 * (1 + r() % 1024);
                const int a = ix.read_meets(va, bytes, &h);
                if (a == HomeIndex::kReadUnsure) ++u;
                else if (a == HomeIndex::kReadMeets)
                    check(h.index == index_of(h.memory, h.bytes) && h.memory < va + bytes && va < h.memory + h.bytes,
                          "a hit is a home the writer put there, meeting the range", va, bytes);
            }
            ++n;
        }
        asked.fetch_add(n);
        unsure.fetch_add(u);
    };
    std::vector<std::thread> readers;
    for (int t = 0; t < 3; ++t) readers.emplace_back(reader, 1000 + t);
    std::this_thread::sleep_for(std::chrono::milliseconds(1500));
    stop.store(true);
    writer.join();
    for (std::thread& t : readers) t.join();
    // Done: the lists every reader has left freed, and each pair's home the one the writer left.
    ix.reclaim();
    check(ix.retired() == 0, "every retired list freed once the readers are done", ix.retired(), 0);
    for (int k = 0; k < kPairs; ++k) {
        HomeIndex::Hit h;
        const Live want = pair_b[k] ? b_of(k) : a_of(k);
        check(ix.read_meets(pair_at(k) + 6144, 4, &h) == HomeIndex::kReadMeets && h.memory == want.memory && h.bytes == want.bytes,
              "the pair's home the writer left", pair_at(k), 0);
    }
    // (Unsure: a batch under way through every try - a reader that is always unsure checks nothing.)
    check(asked.load() > 1000 && unsure.load() * 2 < asked.load(), "readers mostly sure beside the writer", unsure.load(), asked.load());
    std::printf("gxvk_homes_test: concurrent: %llu batches, %llu reads, %llu unsure\n", static_cast<unsigned long long>(batches.load()),
                static_cast<unsigned long long>(asked.load()), static_cast<unsigned long long>(unsure.load()));
}

}  // namespace

int main() {
    using gxvk_homes::HomeIndex;
    // The handle: tag, generation and index survive the packing; stage 1b's tag is not ours.
    for (std::uint32_t gen = 0; gen < 256; gen += 37) {
        for (std::uint32_t index : {0u, 1u, 4095u, 4096u, gxvk_homes::kIndexMask}) {
            const std::uint32_t h = gxvk_homes::handle_of(index, gen);
            check(gxvk_homes::is_handle(h) && gxvk_homes::handle_index(h) == index && gxvk_homes::handle_gen(h) == gen, "handle packing", index, gen);
        }
    }
    check(!gxvk_homes::is_handle(0xa0000123u) && !gxvk_homes::is_handle(0), "another tag is no handle", 0, 0);
    // The default (BBHOST_GXVK_HOMES unset): on only with a card with room and a frame rate above 60 - Display-Limited at
    // 144 Hz or uncapped (960) on, 60 and 30 off - each reason its own bit; where the run commit is on by the platform's
    // default, at any frame rate.
    {
        using namespace gxvk_homes;
        check(default_off(false, false, false, 61, false, false) == 0 && default_off(false, false, false, 960, false, false) == 0 &&
                  default_off(false, false, false, 144, false, false) == 0,
              "on with room, above 60", 0, 0);
        check(default_off(false, false, false, 60, false, false) == kDefaultOffRate && default_off(false, false, false, 30, false, false) == kDefaultOffRate,
              "off at 60 and below", 0, 60);
        // Where the run commit is on by the platform's default (Windows) the frame rate keeps nothing off - the homes take
        // its place at 60 and 30 as uncapped - and the other reasons still do.
        check(default_off(false, false, false, 60, false, true) == 0 && default_off(false, false, false, 30, false, true) == 0 &&
                  default_off(false, false, false, 960, false, true) == 0,
              "Windows' default off at 60 and below", 16, 60);
        check(default_off(true, false, false, 60, false, true) == kDefaultOffIntegrated && default_off(false, false, true, 30, false, true) == kDefaultOffSmall,
              "Windows' default at 60 on with an integrated GPU or small video memory refused", 8, 60);
        // The threads keep nothing off (since 2026-11-09): the pool takes the threads the process's CPUs give it - one
        // from 8, none under 8 (the homes alone) - host/gxvk_lists.h pool_threads_for.
        check(default_off(true, false, false, 960, false, false) == kDefaultOffIntegrated && default_off(false, true, false, 960, false, false) == kDefaultOffTight &&
                  default_off(false, false, true, 960, false, false) == kDefaultOffSmall,
              "off on an integrated GPU, with tight or small video memory", 0, 0);
        check(default_off(false, false, true, 60, false, false) == (kDefaultOffSmall | kDefaultOffRate), "every reason said", 8, 60);
        check(default_off(false, false, false, 960, true, false) == kDefaultOffRunCommit, "off with the run commit turned on by its setting", 80, 960);
        // Small video memory: refused under 5,000 MiB free at the start (a 6 GB card has more) unless a budget is given;
        // a card with room never.
        check(small_refused(true, 4000, false) && small_refused(true, 4999, false) && small_refused(true, 0, false) &&
                  small_refused(true, 2950, false),
              "small video memory under 5,000 MiB free refused (a 4 GB card's 2,950)", 4999, 0);
        check(!small_refused(true, 5000, false) && !small_refused(true, 5300, false) && !small_refused(true, 6143, false) &&
                  !small_refused(true, 7249, false),
              "small video memory from 5,000 MiB free taken (a 6 GB card), with the pool's budget", 5000, 0);
        check(!small_refused(true, 4000, true) && !small_refused(true, 0, true), "a budget given takes small video memory at any size", 4000, 1);
        check(!small_refused(false, 4000, false) && !small_refused(false, 0, false), "a card with room is never refused", 4000, 0);
        check(default_off(false, false, small_refused(true, 7000, false), 960, false, false) == 0 &&
                  default_off(false, false, small_refused(true, 4000, false), 960, false, false) == kDefaultOffSmall,
              "on with 7,000 MiB free, off with 4,000", 7000, 4000);
        // The homes end bound by the default where nothing keeps them off, and by BBHOST_GXVK_HOMES=1 wherever the device
        // takes them: the rule's frame rate and run-commit reasons do not stop 1; the device's (an integrated GPU,
        // tight memory, small video memory refused) do. 0, compare and twins bind none.
        check(homes_bound(Mode::kAuto, 0, false, false, false), "the default binds where the rule holds", 0, 0);
        for (unsigned bit : {kDefaultOffIntegrated, kDefaultOffTight, kDefaultOffSmall, kDefaultOffRate, kDefaultOffRunCommit})
            check(!homes_bound(Mode::kAuto, bit, false, false, false), "the default binds none where a reason keeps it off", bit, 0);
        check(homes_bound(Mode::kHandle, kDefaultOffRate, false, false, false) &&
                  homes_bound(Mode::kHandle, kDefaultOffRate | kDefaultOffRunCommit, false, false, false) &&
                  homes_bound(Mode::kHandle, kDefaultOffRunCommit, false, false, false),
              "BBHOST_GXVK_HOMES=1 binds at 60 fps and with the run commit set", 8, 60);
        check(!homes_bound(Mode::kHandle, kDefaultOffIntegrated, true, false, false) &&
                  !homes_bound(Mode::kHandle, kDefaultOffTight, false, true, false) &&
                  !homes_bound(Mode::kHandle, kDefaultOffSmall, false, false, true),
              "BBHOST_GXVK_HOMES=1 binds none on an integrated GPU, with tight memory or small video memory refused", 0, 1);
        check(!homes_bound(Mode::kOff, 0, false, false, false) && !homes_bound(Mode::kCompare, 0, false, false, false) &&
                  !homes_bound(Mode::kTwins, 0, false, false, false),
              "BBHOST_GXVK_HOMES=0, compare and twins bind none", 0, 2);
        // Windows' run commit (on by its default alone) gives way wherever the homes are bound - the default's rule or
        // BBHOST_GXVK_HOMES=1 at 60 fps alike - and is kept where they are not, or where BBHOST_RUN_COMMIT is set.
        check(run_commit_gives_way(homes_bound(Mode::kAuto, 0, false, false, false), true) &&
                  run_commit_gives_way(homes_bound(Mode::kHandle, 0, false, false, false), true),
              "the run commit gives way where the rule holds", 0, 1);
        check(run_commit_gives_way(homes_bound(Mode::kHandle, default_off(false, false, false, 60, false, false), false, false, false), true) &&
                  run_commit_gives_way(homes_bound(Mode::kHandle, default_off(false, false, false, 960, false, false), false, false, false), true),
              "the run commit gives way to BBHOST_GXVK_HOMES=1 at 60 fps", 8, 60);
        check(!run_commit_gives_way(true, false) && !run_commit_gives_way(false, false),
              "nothing to give way without the platform's default (Linux, or BBHOST_RUN_COMMIT set)", 0, 0);
        check(!run_commit_gives_way(homes_bound(Mode::kAuto, default_off(true, false, false, 960, false, true), true, false, false), true),
              "Windows' default keeps the run commit on an integrated GPU", 8, 60);
        check(run_commit_gives_way(homes_bound(Mode::kAuto, default_off(false, false, false, 60, false, true), false, false, false), true) &&
                  run_commit_gives_way(homes_bound(Mode::kAuto, default_off(false, false, false, 30, false, true), false, false, false), true),
              "Windows' default gives the run commit way at 60 and 30 fps", 16, 60);
        check(!run_commit_gives_way(homes_bound(Mode::kHandle, kDefaultOffIntegrated, true, false, false), true),
              "BBHOST_GXVK_HOMES=1 on an integrated GPU keeps the run commit", 0, 3);
        check(!run_commit_gives_way(homes_bound(Mode::kOff, 0, false, false, false), true) &&
                  !run_commit_gives_way(homes_bound(Mode::kCompare, 0, false, false, false), true) &&
                  !run_commit_gives_way(homes_bound(Mode::kTwins, 0, false, false, false), true),
              "BBHOST_GXVK_HOMES=0, compare and twins keep the run commit", 0, 2);
        // Where Windows' default keeps the run commit (the homes not bound), its duty decides when it forks
        // (host/list_resolve.h duty_wanted: on by the platform's default alone, still forking, BBHOST_RUN_COMMIT_REST not 0);
        // where it gave way, with BBHOST_RUN_COMMIT set (or Linux's default) and with BBHOST_RUN_COMMIT_REST=0 there is none.
        {
            const bool kept_igpu = !run_commit_gives_way(homes_bound(Mode::kAuto, default_off(true, false, false, 60, false, true), true, false, false), true);
            const bool kept_small = !run_commit_gives_way(homes_bound(Mode::kAuto, default_off(false, false, true, 60, false, true), false, false, true), true);
            check(list_resolve::duty_wanted(true, kept_igpu, 1) && list_resolve::duty_wanted(true, kept_small, 1) &&
                      list_resolve::duty_wanted(true, kept_small, 2),
                  "the duty decides Windows' run commit on an integrated GPU and with small video memory refused", 8, 60);
            const bool kept_room = !run_commit_gives_way(homes_bound(Mode::kAuto, default_off(false, false, false, 60, false, true), false, false, false), true);
            check(!list_resolve::duty_wanted(true, kept_room, 1), "no duty where the run commit gave way to the homes", 16, 60);
            check(!list_resolve::duty_wanted(false, true, 1) && !list_resolve::duty_wanted(false, true, 2),
                  "no duty with BBHOST_RUN_COMMIT set or Linux's default", 0, 0);
            check(!list_resolve::duty_wanted(true, true, 0), "BBHOST_RUN_COMMIT_REST=0: no duty", 0, 1);
        }
    }
    // The setups the rule keeps off, and where their homes lie (BBHOST_GXVK_HOMES_RATE, _APU, _SMALL, _MEMORY): with every
    // switch 0 the new functions answer as the rule above does, device by device; each switch at 1 lets its setup in
    // (on by default, bound), at 2 makes its homes in compare mode there; the memory follows the device's class.
    {
        using namespace gxvk_homes;
        const auto dev = [](bool integrated, bool room, bool tight, bool small, unsigned long long free_mib) {
            DeviceInfo d;
            d.integrated = integrated;
            d.integrated_room = room;
            d.tight = tight;
            d.small_vram = small;
            d.free_mib = free_mib;
            return d;
        };
        const DeviceInfo roomy = dev(false, false, false, false, 11000), six = dev(false, false, false, true, 5152),
                         four = dev(false, false, false, true, 2950), tight4 = dev(false, false, true, false, 3500),
                         tight_four = dev(false, false, true, true, 2950),
                         deck = dev(true, false, true, false, 1024), apu_room = dev(true, true, false, false, 10833),
                         apu_small = dev(true, false, false, false, 512);
        const DeviceInfo all[] = {roomy, six, four, tight4, tight_four, deck, apu_room, apu_small};
        // Every switch 0: default_off_at is default_off, homes_allowed is homes_bound's device test, at every rate, with the
        // run commit set or on by the platform's default or neither, a budget given or not.
        for (const DeviceInfo& d : all) {
            for (int fps : {30, 60, 61, 120, 960}) {
                for (int rc = 0; rc < 4; ++rc) {
                    for (bool budget : {false, true}) {
                        const bool set = rc & 1, by_default = rc & 2;
                        const bool sref = small_refused(d.small_vram, d.free_mib, budget);
                        check(default_off_at(d, budget, fps, set, by_default, false, false, false, false) ==
                                  default_off(d.integrated, d.tight, sref, fps, set, by_default),
                              "every switch 0: default_off_at is default_off", d.free_mib, static_cast<std::uint64_t>(fps));
                        const DefaultIs def = default_at(d, budget, fps, set, by_default, RuleSwitches{});
                        check(def.is != Default::kCompare, "every switch 0: never compare by default", d.free_mib, static_cast<std::uint64_t>(fps));
                        check((def.is == Default::kBound) == homes_bound(Mode::kAuto, default_off(d.integrated, d.tight, sref, fps, set, by_default),
                                                                         d.integrated, d.tight, sref),
                              "every switch 0: the default binds where it bound", d.free_mib, static_cast<std::uint64_t>(fps));
                        check(homes_allowed(d, budget, RuleSwitches{}, false) == homes_bound(Mode::kHandle, 0, d.integrated, d.tight, sref),
                              "every switch 0: =1 takes the devices it took", d.free_mib, budget);
                    }
                }
            }
        }
        // Where the homes lie.
        check(memory_for(roomy, false) == Memory::kDevice && memory_for(six, false) == Memory::kDevice && memory_for(apu_room, false) == Memory::kDevice,
              "device-local with room, from 5,000 MiB free, on an integrated GPU with 8 GiB or more", 0, 0);
        check(memory_for(four, false) == Memory::kHost && memory_for(tight4, false) == Memory::kHost && memory_for(deck, false) == Memory::kHost &&
                  memory_for(apu_small, false) == Memory::kHost,
              "host memory under 5,000 MiB free, with tight memory, on a smaller integrated GPU", 2950, 0);
        check(memory_for(four, true) == Memory::kDevice, "under 5,000 MiB free with a budget given: device-local, as before", 2950, 1);
        check(memory_for(dev(true, true, true, false, 9000), false) == Memory::kHost, "an integrated GPU with room but tight memory: host memory", 9000, 0);
        check(memory_for(roomy, false, Memory::kHost) == Memory::kHost && memory_for(deck, false, Memory::kDevice) == Memory::kDevice,
              "BBHOST_GXVK_HOMES_MEMORY wins", 0, 0);
        // Each switch lets its setup in: the rate (a discrete card under Linux at 60 and 30), an integrated GPU (at any rate:
        // its CPU time is its GPU's power), small and tight discrete cards.
        RuleSwitches rate1, rate2, apu1, apu2, small1, small2;
        rate1.rate = 1;
        rate2.rate = 2;
        apu1.apu = 1;
        apu2.apu = 2;
        small1.small = small1.tight = 1;  // the variable set says for both of its setups (rule_switches)
        small2.small = small2.tight = 2;
        for (int fps : {30, 60}) {
            check(default_at(roomy, false, fps, false, false, RuleSwitches{}).is == Default::kOff &&
                      default_at(roomy, false, fps, false, false, RuleSwitches{}).off == kDefaultOffRate,
                  "Linux at 60 and 30: off, the rate's reason", 0, static_cast<std::uint64_t>(fps));
            check(default_at(roomy, false, fps, false, false, rate1).is == Default::kBound, "BBHOST_GXVK_HOMES_RATE=1: bound at 60 and 30", 1,
                  static_cast<std::uint64_t>(fps));
            check(default_at(roomy, false, fps, false, false, rate2).is == Default::kCompare, "BBHOST_GXVK_HOMES_RATE=2: compared at 60 and 30", 2,
                  static_cast<std::uint64_t>(fps));
            check(default_at(roomy, false, fps, false, false, apu1).is == Default::kOff && default_at(roomy, false, fps, false, false, small1).is == Default::kOff,
                  "the others' switches leave a discrete card's rate alone", 3, static_cast<std::uint64_t>(fps));
            // The switches unset (kRuleSwitchesUnset: the rate's 1 since v0.2.36, _SMALL's 1 since v0.2.40): a card with room, or
            // 5,000 MiB free, bound under Linux at 60 and 30; an integrated GPU off by its own reasons, the rate's not among them.
            check(default_at(roomy, false, fps, false, false, kRuleSwitchesUnset).is == Default::kBound &&
                      default_at(six, false, fps, false, false, kRuleSwitchesUnset).is == Default::kBound,
                  "unset: a card with room or 5,000 MiB free bound under Linux at 60 and 30", 5152, static_cast<std::uint64_t>(fps));
            check(default_at(deck, false, fps, false, false, kRuleSwitchesUnset).off == (kDefaultOffIntegrated | kDefaultOffTight) &&
                      default_at(apu_room, false, fps, false, false, kRuleSwitchesUnset).off == kDefaultOffIntegrated &&
                      default_at(apu_small, false, fps, false, false, kRuleSwitchesUnset).off == kDefaultOffIntegrated,
                  "unset: integrated GPUs off, not for the rate", 1024, static_cast<std::uint64_t>(fps));
            // A 4 GB card (small video memory alone): bound by default since v0.2.40 - in host memory (below) - under Linux at
            // 60 and 30 and under Windows, where the run commit gives way to them.
            const auto gives_way = [fps](const DeviceInfo& d, const RuleSwitches& s) {
                return run_commit_gives_way(bound_at(Mode::kAuto, default_at(d, false, fps, false, true, s), homes_allowed(d, false, s, false)), true);
            };
            check(default_at(four, false, fps, false, false, kRuleSwitchesUnset).is == Default::kBound && homes_allowed(four, false, kRuleSwitchesUnset, false),
                  "unset: a 4 GB card bound under Linux at 60 and 30", 2950, static_cast<std::uint64_t>(fps));
            check(default_at(four, false, fps, false, true, kRuleSwitchesUnset).is == Default::kBound && gives_way(four, kRuleSwitchesUnset),
                  "unset: a 4 GB card under Windows bound, the run commit gives way", 2950, static_cast<std::uint64_t>(fps));
            // A discrete card with tight memory - a 4 GB one too - keeps the old path until it is measured: off by the tight
            // reason alone (the small one let in), =1 not taken, and under Windows the run commit kept.
            check(default_at(tight4, false, fps, false, false, kRuleSwitchesUnset).off == kDefaultOffTight &&
                      default_at(tight_four, false, fps, false, false, kRuleSwitchesUnset).off == kDefaultOffTight &&
                      !homes_allowed(tight4, false, kRuleSwitchesUnset, false) && !homes_allowed(tight_four, false, kRuleSwitchesUnset, false),
                  "unset: tight memory off by its reason under Linux at 60 and 30", 3500, static_cast<std::uint64_t>(fps));
            check(default_at(tight4, false, fps, false, true, kRuleSwitchesUnset).off == kDefaultOffTight && !gives_way(tight4, kRuleSwitchesUnset) &&
                      default_at(tight_four, false, fps, false, true, kRuleSwitchesUnset).off == kDefaultOffTight && !gives_way(tight_four, kRuleSwitchesUnset),
                  "unset: tight memory under Windows off, the run commit kept", 3500, static_cast<std::uint64_t>(fps));
            // BBHOST_GXVK_HOMES_SMALL=1 set lets tight memory in too, in host memory (the rate's unset 1 beside it); =0 takes a
            // 4 GB card back to the rule before - off by their reasons, the run commit kept - and leaves the rest alone.
            const RuleSwitches small1_set = rule_switches(nullptr, nullptr, "1"), small0 = rule_switches(nullptr, nullptr, "0");
            check(default_at(tight4, false, fps, false, false, small1_set).is == Default::kBound &&
                      default_at(tight_four, false, fps, false, false, small1_set).is == Default::kBound &&
                      default_at(four, false, fps, false, false, small1_set).is == Default::kBound && gives_way(tight4, small1_set) &&
                      gives_way(tight_four, small1_set) && homes_allowed(tight4, false, small1_set, false),
                  "BBHOST_GXVK_HOMES_SMALL=1: tight memory bound too, the run commit giving way under Windows", 3500,
                  static_cast<std::uint64_t>(fps));
            check(default_at(four, false, fps, false, false, small0).off == kDefaultOffSmall &&
                      default_at(tight4, false, fps, false, false, small0).off == kDefaultOffTight &&
                      default_at(tight_four, false, fps, false, false, small0).off == (kDefaultOffTight | kDefaultOffSmall) &&
                      !homes_allowed(four, false, small0, false) && !homes_allowed(tight4, false, small0, false) && !gives_way(four, small0),
                  "BBHOST_GXVK_HOMES_SMALL=0: a 4 GB card and tight memory off by their reasons, the run commit kept", 2950,
                  static_cast<std::uint64_t>(fps));
            check(default_at(six, false, fps, false, false, small0).is == Default::kBound && default_at(roomy, false, fps, false, false, small0).is == Default::kBound,
                  "BBHOST_GXVK_HOMES_SMALL=0 leaves a card with room or 5,000 MiB free alone", 5152, static_cast<std::uint64_t>(fps));
            check(default_at(roomy, false, fps, false, true, kRuleSwitchesUnset).is == Default::kBound &&
                      default_at(roomy, false, fps, true, false, kRuleSwitchesUnset).off == kDefaultOffRunCommit,
                  "unset: Windows' run commit gives way as before, BBHOST_RUN_COMMIT set keeps them off", 0, static_cast<std::uint64_t>(fps));
            // The Steam Deck: off for three reasons at its 30 and 60; let in by _APU alone, at any rate.
            check(default_at(deck, false, fps, false, false, RuleSwitches{}).off == (kDefaultOffIntegrated | kDefaultOffTight | kDefaultOffRate),
                  "the Deck: an integrated GPU, tight memory, the rate", 1024, static_cast<std::uint64_t>(fps));
            check(default_at(deck, false, fps, false, false, apu1).is == Default::kBound && default_at(deck, false, fps, false, false, apu2).is == Default::kCompare,
                  "the Deck with BBHOST_GXVK_HOMES_APU=1 bound, =2 compared, at 60 and 30", 1024, static_cast<std::uint64_t>(fps));
            check(default_at(deck, false, fps, false, false, rate1).is == Default::kOff && default_at(deck, false, fps, false, false, small1).is == Default::kOff,
                  "the Deck stays off by the other switches", 1024, static_cast<std::uint64_t>(fps));
            // Windows' integrated GPUs (the run commit on by the platform's default): let in, and the run commit gives way.
            check(default_at(apu_room, false, fps, false, true, apu1).is == Default::kBound &&
                      run_commit_gives_way(bound_at(Mode::kAuto, default_at(apu_room, false, fps, false, true, apu1), true), true),
                  "a roomy APU under Windows with _APU=1: bound, the run commit gives way", 10833, static_cast<std::uint64_t>(fps));
            check(!run_commit_gives_way(bound_at(Mode::kAuto, default_at(apu_room, false, fps, false, true, apu2), true), true),
                  "compared (=2), the run commit stays", 10833, static_cast<std::uint64_t>(fps));
        }
        // Small and tight discrete cards: _SMALL lets them in (host memory), at any rate under Windows and above 60 under Linux.
        check(default_at(four, false, 960, false, false, RuleSwitches{}).off == kDefaultOffSmall && default_at(tight4, false, 960, false, false, RuleSwitches{}).off == kDefaultOffTight,
              "4 GB and tight cards off by their reasons", 2950, 960);
        check(default_at(four, false, 960, false, false, small1).is == Default::kBound && default_at(tight4, false, 960, false, false, small1).is == Default::kBound &&
                  default_at(four, false, 60, false, true, small1).is == Default::kBound,
              "BBHOST_GXVK_HOMES_SMALL=1: bound (above 60 under Linux, at 60 under Windows)", 2950, 1);
        check(default_at(four, false, 60, false, false, small1).off == kDefaultOffRate && default_at(four, false, 60, false, false, [] {
                                                                                          RuleSwitches s;
                                                                                          s.small = 1;
                                                                                          s.rate = 1;
                                                                                          return s;
                                                                                      }()).is == Default::kBound,
              "a small card under Linux at 60 needs the rate's switch too", 2950, 60);
        check(default_at(four, false, 960, false, false, small2).is == Default::kCompare && default_at(tight4, false, 960, false, false, small2).is == Default::kCompare,
              "BBHOST_GXVK_HOMES_SMALL=2: compared", 2950, 2);
        check(default_at(six, false, 960, false, false, small2).is == Default::kBound && default_at(roomy, false, 960, false, false, small2).is == Default::kBound,
              "a switch at 2 changes nothing where its 0 binds already", 5152, 2);
        // The switches as read (rule_switch_value): unset or empty, kRuleSwitchesUnset's value - the rate's 1 and _SMALL's 1,
        // _APU's 0; 0 the rule before them, 1, 2 or "compare"; anything else 0.
        check(rule_switch_value(nullptr, kRuleSwitchesUnset.rate) == 1 && rule_switch_value("", kRuleSwitchesUnset.rate) == 1 &&
                  rule_switch_value(nullptr, kRuleSwitchesUnset.apu) == 0 && rule_switch_value(nullptr, kRuleSwitchesUnset.small) == 1 &&
                  rule_switch_value("", kRuleSwitchesUnset.small) == 1,
              "unset: BBHOST_GXVK_HOMES_RATE 1, _SMALL 1, _APU 0", 0, 0);
        check(rule_switch_value("0", kRuleSwitchesUnset.small) == 0 && rule_switch_value("2", kRuleSwitchesUnset.small) == 2,
              "BBHOST_GXVK_HOMES_SMALL=0 is the switch back, =2 compares", 0, 0);
        // The variables as read (rule_switches): unset (or empty), kRuleSwitchesUnset - _SMALL 1 for small video memory, 0
        // for tight memory; set, _SMALL's value for both of its setups.
        {
            const auto is = [](const RuleSwitches& s, int rate, int apu, int small, int tight) {
                return s.rate == rate && s.apu == apu && s.small == small && s.tight == tight;
            };
            check(is(kRuleSwitchesUnset, 1, 0, 1, 0) && is(rule_switches(nullptr, nullptr, nullptr), 1, 0, 1, 0) &&
                      is(rule_switches("", "", ""), 1, 0, 1, 0),
                  "unset: RATE 1, APU 0, SMALL 1 with small video memory and 0 with tight memory", 0, 0);
            check(is(rule_switches(nullptr, nullptr, "1"), 1, 0, 1, 1) && is(rule_switches(nullptr, nullptr, "0"), 1, 0, 0, 0) &&
                      is(rule_switches(nullptr, nullptr, "compare"), 1, 0, 2, 2) && is(rule_switches("0", "1", nullptr), 0, 1, 1, 0),
                  "set: _SMALL's value for both its setups; each variable its own", 0, 1);
        }
        check(rule_switch_value("0", 1) == 0 && rule_switch_value("1", 0) == 1 && rule_switch_value("2", 0) == 2 &&
                  rule_switch_value("compare", 1) == 2 && rule_switch_value("off", 1) == 0,
              "set: 0, 1, 2 or compare; anything else 0", 0, 1);
        // The run commit turned on by its setting keeps them off whatever the switches say.
        {
            RuleSwitches every;
            every.rate = every.apu = every.small = every.tight = 1;
            for (const DeviceInfo& d : all)
                check(default_at(d, false, 960, true, false, every).off == kDefaultOffRunCommit, "BBHOST_RUN_COMMIT set keeps them off", d.free_mib, 1);
        }
        // =1 binds wherever the device takes them; the switches let =1 in where they let the default in.
        check(!homes_allowed(deck, false, RuleSwitches{}, false) && homes_allowed(deck, false, apu1, false) && homes_allowed(deck, false, apu2, false),
              "=1 on the Deck: with _APU", 1024, 1);
        check(!homes_allowed(four, false, RuleSwitches{}, false) && homes_allowed(four, false, small1, false) && homes_allowed(four, true, RuleSwitches{}, false) &&
                  !homes_allowed(tight4, false, RuleSwitches{}, false) && homes_allowed(tight4, false, small1, false) &&
                  homes_allowed(tight_four, false, small1, false) && !homes_allowed(tight_four, true, RuleSwitches{}, false),
              "=1 on a 4 GB or tight card: with _SMALL (or a budget, device-local, where memory is not tight)", 2950, 1);
        check(homes_allowed(deck, false, RuleSwitches{}, true) && homes_allowed(four, false, RuleSwitches{}, true), "a forced memory takes any device", 0, 1);
        check(bound_at(Mode::kHandle, DefaultIs{}, true) && !bound_at(Mode::kHandle, DefaultIs{}, false) && !bound_at(Mode::kCompare, {Default::kBound, 0}, true) &&
                  !bound_at(Mode::kOff, {Default::kBound, 0}, true) && bound_at(Mode::kAuto, {Default::kBound, 0}, false) &&
                  !bound_at(Mode::kAuto, {Default::kCompare, 0}, true),
              "bound_at: the default's answer, =1 where allowed, nothing else", 0, 0);
        // Where the device keeps GX's buffers on today's path (a smaller integrated GPU, tight memory), the segments and
        // their part machinery stay off with the homes on.
        check(device_keeps_buffers(deck) && device_keeps_buffers(apu_small) && device_keeps_buffers(tight4) && !device_keeps_buffers(apu_room) &&
                  !device_keeps_buffers(roomy) && !device_keeps_buffers(four) && !device_keeps_buffers(six),
              "the devices that keep GX's buffers on today's path", 0, 0);
        // The copy-backs' flush: unset, homes in host memory are settled by the CPU on an integrated GPU and deferred
        // past a pass's start on a discrete one, and device-local memory flushes at a pass's start (as before); the
        // switch's pass, defer and auto win on any of them.
        check(flush_for(nullptr, Memory::kHost, true) == Flush::kCpu && flush_for("", Memory::kHost, true) == Flush::kCpu &&
                  flush_for(nullptr, Memory::kHost, false) == Flush::kDefer && flush_for("", Memory::kHost, false) == Flush::kDefer &&
                  flush_for(nullptr, Memory::kDevice, true) == Flush::kPass && flush_for(nullptr, Memory::kDevice, false) == Flush::kPass &&
                  flush_for("", Memory::kDevice, false) == Flush::kPass,
              "the flush by the memory and the GPU, unset", 0, 0);
        check(flush_for("pass", Memory::kHost, true) == Flush::kPass && flush_for("defer", Memory::kHost, true) == Flush::kDefer &&
                  flush_for("defer", Memory::kDevice, false) == Flush::kDefer && flush_for("auto", Memory::kDevice, false) == Flush::kAuto &&
                  flush_for("auto", Memory::kHost, true) == Flush::kAuto,
              "BBHOST_GXVK_HOMES_FLUSH wins", 0, 1);
        check(flush_for("cpu", Memory::kHost, false) == Flush::kCpu && flush_for("cpu", Memory::kHost, true) == Flush::kCpu &&
                  flush_for("cpu", Memory::kDevice, true) == Flush::kDefer && flush_for("cpu", Memory::kDevice, false) == Flush::kDefer,
              "BBHOST_GXVK_HOMES_FLUSH=cpu settles homes in host memory alone (device-local ones defer)", 0, 2);
        // The switches unset on each device and platform (unset_for, since v0.2.40): _APU 1 on a smaller integrated GPU
        // under Linux (the Deck, one under 8 GiB of video memory, one with room but tight memory: host memory); 0 under
        // Windows, on one with room and on every discrete card; the rate's, _SMALL's and tight memory's as
        // kRuleSwitchesUnset everywhere - and the variables read over them (rule_switches with the device's values).
        {
            const DeviceInfo roomy_tight = dev(true, true, true, false, 9000);
            check(unset_for(deck, false).apu == 1 && unset_for(apu_small, false).apu == 1 && unset_for(roomy_tight, false).apu == 1,
                  "unset: _APU 1 on a smaller integrated GPU under Linux", 1024, 1);
            check(rule_switches(nullptr, nullptr, nullptr, unset_for(deck, false)).apu == 1 &&
                      rule_switches(nullptr, "0", nullptr, unset_for(deck, false)).apu == 0 &&
                      rule_switches(nullptr, nullptr, nullptr, unset_for(deck, true)).apu == 0 &&
                      rule_switches(nullptr, "1", nullptr, unset_for(deck, true)).apu == 1,
                  "the variables read over the device's values: _APU unset 1 on the Deck under Linux, =0 the rule before", 1024, 1);
            {
                const RuleSwitches deck_read = rule_switches(nullptr, nullptr, nullptr, unset_for(deck, false));
                const RuleSwitches deck_small = rule_switches(nullptr, nullptr, "1", unset_for(deck, false));
                check(deck_read.rate == kRuleSwitchesUnset.rate && deck_read.small == kRuleSwitchesUnset.small &&
                          deck_read.tight == kRuleSwitchesUnset.tight && deck_small.small == 1 && deck_small.tight == 1 && deck_small.apu == 1,
                      "the variables read over the device's values: the rate's and _SMALL's as kRuleSwitchesUnset's, _SMALL=1 for both setups",
                      1024, 1);
            }
            check(unset_for(deck, true).apu == 0 && unset_for(apu_small, true).apu == 0 && unset_for(roomy_tight, true).apu == 0,
                  "unset: _APU 0 on a smaller integrated GPU under Windows", 1024, 0);
            for (bool win : {false, true}) {
                check(unset_for(apu_room, win).apu == 0 && unset_for(roomy, win).apu == 0 && unset_for(six, win).apu == 0 &&
                          unset_for(four, win).apu == 0 && unset_for(tight4, win).apu == 0,
                      "unset: _APU 0 on an integrated GPU with room and on every discrete card", 10833, win);
                for (const DeviceInfo& d : all)
                    check(unset_for(d, win).rate == kRuleSwitchesUnset.rate && unset_for(d, win).small == kRuleSwitchesUnset.small &&
                              unset_for(d, win).tight == kRuleSwitchesUnset.tight,
                          "unset: the rate's, _SMALL's and tight memory's values whatever the device and platform", d.free_mib, win);
            }
            for (int fps : {30, 60, 90}) {
                // Linux: the run commit off by the platform's default (on by BBHOST_TEST_RUN_COMMIT_DEFAULT=on too).
                for (bool by_default : {false, true})
                    check(default_at(deck, false, fps, false, by_default, unset_for(deck, false)).is == Default::kBound &&
                              default_at(apu_small, false, fps, false, by_default, unset_for(apu_small, false)).is == Default::kBound,
                          "unset: a smaller integrated GPU's homes bound at any rate under Linux", 1024, static_cast<std::uint64_t>(fps));
                // Windows: the run commit on by its default - or BBHOST_RUN_COMMIT=0, which is not on by default either - the
                // homes off for being an integrated GPU, as before, and the run commit keeps its place; =1 still turns them on.
                for (bool by_default : {true, false})
                    check(default_at(deck, false, fps, false, by_default, unset_for(deck, true)).off == (kDefaultOffIntegrated | kDefaultOffTight) &&
                              default_at(apu_small, false, fps, false, by_default, unset_for(apu_small, true)).off == kDefaultOffIntegrated,
                          "unset: a smaller integrated GPU's homes off under Windows, for being one", 1024, static_cast<std::uint64_t>(fps));
                check(!run_commit_gives_way(bound_at(Mode::kAuto, default_at(deck, false, fps, false, true, unset_for(deck, true)), true), true),
                      "unset: under Windows the run commit keeps its place on a smaller integrated GPU", 1024, static_cast<std::uint64_t>(fps));
                {
                    RuleSwitches one = unset_for(deck, true);
                    one.apu = rule_switch_value("1", unset_for(deck, true).apu);
                    check(one.apu == 1 && default_at(deck, false, fps, false, true, one).is == Default::kBound &&
                              run_commit_gives_way(bound_at(Mode::kAuto, default_at(deck, false, fps, false, true, one), true), true),
                          "BBHOST_GXVK_HOMES_APU=1 on a smaller integrated GPU under Windows: bound, the run commit gives way", 1024,
                          static_cast<std::uint64_t>(fps));
                }
                for (bool win : {false, true}) {
                    for (bool by_default : {false, true}) {
                        check(default_at(apu_room, false, fps, false, by_default, unset_for(apu_room, win)).off == kDefaultOffIntegrated,
                              "unset: an integrated GPU with room off, for being one", 10833, static_cast<std::uint64_t>(fps));
                        check(default_at(roomy, false, fps, false, by_default, unset_for(roomy, win)).is ==
                                      default_at(roomy, false, fps, false, by_default, kRuleSwitchesUnset).is &&
                                  default_at(four, false, fps, false, by_default, unset_for(four, win)).off ==
                                      default_at(four, false, fps, false, by_default, kRuleSwitchesUnset).off,
                              "unset: the discrete cards' answers as before", 2950, static_cast<std::uint64_t>(fps));
                    }
                }
                // BBHOST_RUN_COMMIT set keeps them off on the Deck too; _APU=0 there is the rule before.
                check(default_at(deck, false, fps, true, false, unset_for(deck, false)).off == kDefaultOffRunCommit, "the run commit set keeps them off",
                      1024, static_cast<std::uint64_t>(fps));
                RuleSwitches zero = unset_for(deck, false);
                zero.apu = rule_switch_value("0", unset_for(deck, false).apu);
                check(zero.apu == 0 && default_at(deck, false, fps, false, false, zero).off == (kDefaultOffIntegrated | kDefaultOffTight),
                      "BBHOST_GXVK_HOMES_APU=0 on the Deck: the rule before", 1024, static_cast<std::uint64_t>(fps));
            }
            check(rule_switch_value(nullptr, unset_for(deck, false).apu) == 1 && rule_switch_value("", unset_for(deck, false).apu) == 1 &&
                      rule_switch_value("2", unset_for(deck, false).apu) == 2 && rule_switch_value(nullptr, unset_for(apu_room, false).apu) == 0,
                  "the Deck's switch as read: unset 1, compare 2; a roomy APU's unset 0", 1024, 2);
            check(rule_switch_value(nullptr, unset_for(deck, true).apu) == 0 && rule_switch_value("1", unset_for(deck, true).apu) == 1,
                  "a smaller integrated GPU's switch under Windows as read: unset 0, 1 on", 1024, 1);
        }
        // The constant buffers' line: 96 MiB on a smaller integrated GPU in host memory, 128 elsewhere, a budget given wins.
        check(constant_line_mib(deck, Memory::kHost, false, 0) == 96 && constant_line_mib(apu_small, Memory::kHost, false, 0) == 96 &&
                  constant_line_mib(four, Memory::kHost, false, 0) == 128 && constant_line_mib(roomy, Memory::kDevice, false, 0) == 128 &&
                  constant_line_mib(apu_room, Memory::kDevice, false, 0) == 128 && constant_line_mib(deck, Memory::kHost, true, 64) == 64,
              "the constant line", 96, 128);
    }

    std::mt19937_64 rng(4321);
    HomeIndex ix;
    std::vector<Live> live;
    std::uint32_t next_index = 0;
    // Two "heaps" of 256 pages each, far apart: buffers of 16 B .. 64 KiB at 16-byte steps, never overlapping a live one.
    const std::uint64_t heaps[2] = {0x200000000ull, 0x7f0000000ull};
    const auto overlaps = [&](std::uint64_t m, std::uint64_t n) {
        for (const Live& l : live) {
            if (l.memory < m + n && m < l.memory + l.bytes) return true;
        }
        return false;
    };
    std::uint64_t queries = 0, maybes = 0;
    for (int step = 0; step < 60000; ++step) {
        const int op = static_cast<int>(rng() % 10);
        if (op < 4 || live.empty()) {
            const std::uint64_t base = heaps[rng() % 2];
            const std::uint32_t bytes = rng() % 8 ? static_cast<std::uint32_t>(16 * (1 + rng() % 64)) : static_cast<std::uint32_t>(16 * (1 + rng() % 4096));
            const std::uint64_t memory = base + 16 * (rng() % (256 * 4096 / 16));
            if (overlaps(memory, bytes)) continue;
            ix.insert(next_index, memory, bytes);
            live.push_back({next_index++, memory, bytes});
        } else if (op == 4 && rng() % 4 == 0) {
            // A new home at a live one's memory (no larger: nothing else is met) replaces it.
            const std::size_t k = rng() % live.size();
            const std::uint32_t bytes = 16 * (1 + static_cast<std::uint32_t>(rng() % (live[k].bytes / 16)));
            ix.insert(next_index, live[k].memory, bytes);
            live[k] = {next_index++, live[k].memory, bytes};
        } else if (op < 6) {
            const std::size_t k = rng() % live.size();
            check(ix.erase(live[k].index, live[k].memory), "erase of a live home", live[k].memory, live[k].bytes);
            check(!ix.erase(live[k].index, live[k].memory), "a second erase does nothing", live[k].memory, live[k].bytes);
            live[k] = live.back();
            live.pop_back();
        } else {
            // A query: near a live home (its start, inside it, across its edge, just past it) or anywhere in a heap.
            std::uint64_t va, bytes;
            if (!live.empty() && rng() % 4) {
                const Live& l = live[rng() % live.size()];
                const int where = static_cast<int>(rng() % 5);
                va = where == 0 ? l.memory : where == 1 ? l.memory + 4 * (rng() % (l.bytes / 4)) : where == 2 ? l.memory + l.bytes - 4 : where == 3 ? l.memory + l.bytes : l.memory - 16;
                bytes = 4 * (1 + rng() % 64);
            } else {
                va = heaps[rng() % 2] + 4 * (rng() % (256 * 4096 / 4));
                bytes = rng() % 16 ? 4 * (1 + rng() % 256) : 4096 * (1 + rng() % 200);  // some long ranges: the map's
            }
            bool m = false, h = false, s = false;
            const Live* first = nullptr;
            model(live, va, bytes, &m, &h, &s, &first);
            HomeIndex::Hit hit;
            const bool im = ix.meets(va, bytes, &hit);
            // The pool's view: the same home, or unsure only for a range of 64 pages or more.
            {
                HomeIndex::Hit rh;
                const int r = ix.read_meets(va, bytes, &rh);
                const bool long_range = ((va + bytes - 1) >> 12) - (va >> 12) >= HomeIndex::kReadMostPages;
                if (r == HomeIndex::kReadUnsure) {
                    check(long_range, "the published lists unsure of a short range", va, bytes);
                } else {
                    check(!long_range && (r == HomeIndex::kReadMeets) == m, "the published lists' meets", va, bytes);
                    if (r == HomeIndex::kReadMeets && im)
                        check(rh.index == hit.index && rh.memory == hit.memory && rh.bytes == hit.bytes, "the published lists' home", va, bytes);
                }
            }
            ++queries;
            if (ix.may_meet(va, bytes)) ++maybes;
            check(im == m, "meets", va, bytes);
            check(!m || ix.may_meet(va, bytes), "the filter said no where a home is", va, bytes);
            check(ix.holding(va, bytes, nullptr) == h, "holding", va, bytes);
            check(ix.straddles(va, bytes) == s, "straddles", va, bytes);
            // The hit is a live home that meets the range (the one at or below va, else the lowest above it).
            if (im) {
                bool found = false;
                for (const Live& l : live) found |= l.index == hit.index && l.memory == hit.memory && l.bytes == hit.bytes;
                check(found && hit.memory < va + bytes && va < hit.memory + hit.bytes, "the hit is a live home meeting the range", va, bytes);
                if (h) check(va >= hit.memory && va + bytes <= hit.memory + hit.bytes, "holding names the home that holds it", va, bytes);
            }
        }
        check(ix.size() == live.size(), "size", 0, live.size());
        if (step % 10000 == 0) check(ix.bits_consistent(), "the pages' bits match the lists", step, live.size());
    }
    // Every home erased: nothing meets anything, and the filter is back to "no".
    for (const Live& l : live) check(ix.erase(l.index, l.memory), "final erase", l.memory, l.bytes);
    for (int q = 0; q < 2000; ++q) {
        const std::uint64_t va = heaps[q % 2] + 16 * (rng() % (256 * 4096 / 16));
        check(!ix.meets(va, 64, nullptr) && !ix.may_meet(va, 64) && ix.read_meets(va, 64, nullptr) == HomeIndex::kReadNone, "empty index", va, 64);
    }
    ix.reclaim();
    check(ix.retired() == 0, "no reader: every retired list freed", ix.retired(), 0);
    // A reader inside its section: what the writer retires meanwhile stays until it leaves (and only that long).
    {
        HomeIndex::Hold* hold = new HomeIndex::Hold(ix);
        ix.insert(next_index, heaps[0], 64);
        check(ix.erase(next_index, heaps[0]), "erase beside a held reader", heaps[0], 64);
        ix.reclaim();
        check(ix.retired() > 0, "a list retired while a reader is inside kept", ix.retired(), 0);
        delete hold;
        ix.reclaim();
        check(ix.retired() == 0, "freed once the reader left", ix.retired(), 0);
    }
    check(ix.bits_consistent(), "the pages' bits match the lists after the random test", 0, 0);
    concurrent_test();
    region_stamp_test();
    page_bits_test();
    range_memo_test();
    clear_records_test();
    settle_model_test();
    splice_model_test();
    std::printf("gxvk_homes_test: %llu queries, the filter said maybe to %llu; %d failures\n", static_cast<unsigned long long>(queries),
                static_cast<unsigned long long>(maybes), g_failures.load());
    return g_failures.load() ? 1 : 0;
}
