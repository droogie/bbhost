// GX resource memory held past its release (host/held_memory.h), without the game: the coarse table of GPU writes by
// region, checked against a model that knows every write's exact range, and the list of held memory - given back
// once, only once the GPU has run what writes it, its bytes and its longest hold counted.
//
// Then twenty-four deliberate mistakes, each of which must be caught.
#define HELD_MEMORY_MUTANTS
#include "host/held_memory.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

int g_held_memory_mutant = 0;

namespace {

int g_failed = 0;
bool g_quiet = false;
void check(bool ok, const char* what, long long at = -1) {
    if (ok) return;
    ++g_failed;
    if (!g_quiet && g_failed <= 24) std::printf("FAIL: %s (%lld)\n", what, at);
}

using u64 = std::uint64_t;
using held_memory::Held;
using held_memory::HeldList;
using held_memory::RegionSerials;
constexpr u64 kRegion = u64{1} << RegionSerials::kRegionShift;

// The table: what a release asks of it.
void check_regions() {
    auto t = std::make_unique<RegionSerials>();
    check(t->need(0x1f8650000, 0x3400) == 0, "an empty table answers none");
    // The first recording counts: its write is still to run until one submission has.
    t->note(0x1f8650000, 0x3400, 0);
    check(t->need(0x1f8650000, 0x3400) == 1, "a write in recording 0 needs one submission run");
    // The newest write in a region is what counts, whatever order they were noted in.
    t->note(0x1f8650000 + 0x100, 0x40, 10);
    t->note(0x1f8650000 + 0x200, 0x40, 5);
    check(t->need(0x1f8650000, 0x3400) == 11, "the newest write in the region counts", static_cast<long long>(t->need(0x1f8650000, 0x3400)));
    // Anywhere in the region counts: another 4 KiB page of it, untouched itself.
    check(t->need(0x1f8650000 + 0x80000, 0x1000) == 11, "a write elsewhere in the 2 MiB region counts");
    // A range over three regions: the newest of the three, wherever it lies.
    auto u = std::make_unique<RegionSerials>();
    const u64 base = 0x200000000ull;
    u->note(base + 0x1000, 0x100, 4);                 // region 0: needs 5
    u->note(base + kRegion + 0x2000, 0x100, 19);      // region 1: needs 20
    u->note(base + 2 * kRegion + 0x3000, 0x100, 6);   // region 2: needs 7
    check(u->need(base, 3 * kRegion) == 20, "a range over three regions needs its newest region's", static_cast<long long>(u->need(base, 3 * kRegion)));
    check(u->need(base + kRegion - 0x10, 0x20) == 20, "a range across a region's end needs the later region's");
    check(u->need(base + 2 * kRegion + 0x10, 0x10) == 7, "a range in one region needs that region's");
    // A write over a range noted into every region it spans.
    auto w = std::make_unique<RegionSerials>();
    w->note(base, 3 * kRegion, 2);
    check(w->need(base + 2 * kRegion + 0x5000, 0x10) == 3, "a write over three regions counts in the last of them");
    // Too large to note or tell: asked under the lock.
    check(w->need(0, RegionSerials::kMostRegions * kRegion + kRegion) == ~0ull, "a range past the table's reach is answered ~0");
    // Never less than the exact answer: a model with every write's range, against random writes and ranges.
    auto r = std::make_unique<RegionSerials>();
    struct Write {
        u64 va, bytes, serial;
    };
    std::vector<Write> model;
    std::mt19937_64 rng(7);
    const u64 span = 64 * kRegion;
    int under = 0;
    for (int i = 0; i < 3000; ++i) {
        const u64 va = base + rng() % span, bytes = 1 + rng() % (3 * kRegion / 2), serial = 100 + i / 7;
        r->note(va, bytes, serial);
        model.push_back({va, bytes, serial});
        const u64 qa = base + rng() % span, qb = 1 + rng() % (kRegion / 4);
        u64 exact = 0;
        for (const Write& m : model) {
            if (m.va < qa + qb && qa < m.va + m.bytes && m.serial + 1 > exact) exact = m.serial + 1;
        }
        if (r->need(qa, qb) < exact) ++under;
    }
    check(under == 0, "the table never answers less than the writes' exact newest", under);
}

// The list: what the release and the hooks after it do.
void check_list() {
    HeldList l;
    check(l.hold({0x10, 0x1f8650000, 5, 1000, 0x3400}), "a release's memory is held");
    check(l.hold({0x10, 0x1f8700000, 9, 2000, 0x1000}), "a second release's memory is held");
    check(l.bytes() == 0x4400 && l.size() == 2 && l.most() == 0x4400, "the bytes held are counted");
    // A release seen twice (the deleting destructor, then the in-place one): held once, given back once.
    check(!l.hold({0x10, 0x1f8650000, 6, 1500, 0x3400}), "the same memory is not held twice");
    check(l.twice() == 1 && l.size() == 2 && l.bytes() == 0x4400, "a second hold of the same memory changes nothing");
    std::vector<Held> out;
    l.take_ready(4, ~0ull, &out);
    check(out.empty(), "nothing goes back before its submissions have run", static_cast<long long>(out.size()));
    l.take_ready(5, ~0ull, &out);
    check(out.size() == 1 && out[0].memory == 0x1f8650000, "the memory goes back once its submissions have run");
    for (const Held& h : out) l.given_back(h, 6000);
    check(l.bytes() == 0x1000 && l.size() == 1, "what went back is no longer counted", static_cast<long long>(l.bytes()));
    check(l.most() == 0x4400, "the most held stays the most");
    check(l.longest_ns() == 5000 && l.total_ns() == 5000, "how long it was held is counted", static_cast<long long>(l.longest_ns()));
    out.clear();
    l.take_ready(8, ~0ull, &out);
    check(out.empty(), "memory already given back is not given back again", static_cast<long long>(out.size()));
    l.take_ready(9, ~0ull, &out);
    check(out.size() == 1 && out[0].memory == 0x1f8700000, "the second goes back at its own submission");
    for (const Held& h : out) l.given_back(h, 9000);
    check(l.size() == 0 && l.bytes() == 0 && l.freed() == 2 && l.count() == 2, "all given back, each once");
    check(l.longest_ns() == 7000 && l.total_ns() == 12000, "the longest hold and the total");
    out.clear();
    l.take_ready(100, ~0ull, &out);
    check(out.empty(), "an empty list gives nothing back");
    // Held again after it went back (the heap gave it to a resource, released in turn): a new hold.
    check(l.hold({0x10, 0x1f8650000, 30, 11000, 0x3400}), "memory given back may be held again by a later release");
    // Held on at the give-back (a write recorded into it since its release): back on the list, given back at its
    // new need, counted once.
    HeldList k;
    k.hold({0x10, 0x1f8900000, 4, 100, 0x2000});
    std::vector<Held> got;
    k.take_ready(4, ~0ull, &got);
    check(got.size() == 1 && k.bytes() == 0, "ready at its need");
    Held again = got[0];
    again.need = 12;
    k.keep(again);
    check(k.size() == 1 && k.bytes() == 0x2000 && k.count() == 1 && k.kept() == 1 && k.freed() == 0, "held on: back on the list, its bytes counted, held once");
    got.clear();
    k.take_ready(11, ~0ull, &got);
    check(got.empty(), "held on until its new need");
    k.take_ready(12, ~0ull, &got);
    for (const Held& h : got) k.given_back(h, 400);
    check(got.size() == 1 && k.bytes() == 0 && k.freed() == 1 && k.longest_ns() == 300, "given back at its new need, once, held from its release");
    // The longest hold is the longest, not the last.
    HeldList t;
    t.hold({0x10, 0x100000, 1, 0, 16});
    t.hold({0x10, 0x200000, 1, 0, 16});
    std::vector<Held> two;
    t.take_ready(1, ~0ull, &two);
    check(two.size() == 2, "both ready");
    if (two.size() == 2) {
        t.given_back(two[0], 900);
        t.given_back(two[1], 100);
    }
    check(t.longest_ns() == 900 && t.total_ns() == 1000, "the longest hold kept, the total summed", static_cast<long long>(t.longest_ns()));
    // The walked floor over queues: an idle queue leaves it, a queue with job 7 not yet walked holds it at 6.
    check(held_memory::fold_walked(20, 0) == 20, "an idle queue leaves the floor at the total");
    check(held_memory::fold_walked(20, 7) == 6, "a queue still on job 7: walked through 6");
    check(held_memory::fold_walked(held_memory::fold_walked(20, 12), 9) == 8, "the oldest unwalked job over two queues");
    check(held_memory::fold_walked(5, 9) == 5, "a queue's newer unwalked job does not raise the floor");
    // Held at the release: a write still to run, or any buffer the GPU can write.
    check(held_memory::hold_at_release(7, 5, false), "a write still to run holds it");
    check(held_memory::hold_at_release(0, 5, true), "a GPU-writable buffer is held, nothing recorded or not");
    check(!held_memory::hold_at_release(5, 5, false), "a texture or an immutable buffer with nothing to run: not held");
    // Asked once walked past: a buffer the GPU can write waits for everything recorded by then.
    Held drain{0x10, 0x1f8e00000, 0, 0, 0x100};
    drain.drain = true;
    check(held_memory::ask_need(drain, 3, 40) == 40, "a GPU-writable buffer waits for everything recorded");
    check(held_memory::ask_need(drain, 50, 40) == 50, "and for a recorded write past that");
    Held tex{0x10, 0x1f8f00000, 0, 0, 0x100};
    check(held_memory::ask_need(tex, 3, 40) == 3, "a texture waits for the writes the tables know of");
    // Not before the command processor has walked every job the game had submitted before the release.
    HeldList w;
    Held hw{0x10, 0x1f8a00000, 3, 0, 0x100};
    hw.walk_need = 50;
    w.hold(hw);
    std::vector<Held> wout;
    w.take_ready(10, 49, &wout);
    check(wout.empty(), "nothing goes back before the command processor has walked past the release");
    w.take_ready(10, 50, &wout);
    check(wout.size() == 1, "it goes back once walked past and run");
    // Asked about once more: a write recorded over it since holds it on, once - a neighbour's after that does not.
    Held a{0x10, 0x1f8b00000, 3, 0, 0x100};
    check(!held_memory::give_back(&a, 9, 5) && a.need == 9 && a.asked_again, "a write recorded since the release holds it on");
    check(held_memory::give_back(&a, 20, 9), "asked again once only: then it goes back");
    Held b{0x10, 0x1f8c00000, 3, 0, 0x100};
    check(held_memory::give_back(&b, 4, 5), "a write recorded since that has run already does not hold it on");
    Held d{0x10, 0x1f8d00000, 3, 0, 0x100};
    check(held_memory::give_back(&d, 0, 5) && !d.asked_again, "nothing recorded over it: it goes back");
    // The catch-up threshold: over it, not at it.
    HeldList c;
    c.hold({0x10, 0x1000, 3, 0, 100});
    check(!c.over(100), "at the limit is not over it");
    c.hold({0x10, 0x2000, 3, 0, 1});
    check(c.over(100), "past the limit is over it");
}

// The catch-up before a give-back: over the limit, and only when it can give something back - never for memory the
// command processor has not walked past, whose walk a GPU catch-up does not move.
void check_catch_up() {
    Held run{0x10, 0x1f9000000, 3, 0, 0x100};  // needs 3 submissions run, walked past at 40
    run.walk_need = 40;
    check(!held_memory::catch_up_gives_back(run, 2, 39), "not walked past: a catch-up cannot give it back");
    check(held_memory::catch_up_gives_back(run, 2, 40), "walked through the last job before its release, its writes still to run: it can");
    check(held_memory::catch_up_gives_back(run, 3, 40), "walked past and run, not asked about yet: its ask waits for the GPU");
    run.asked_again = true;
    check(!held_memory::catch_up_gives_back(run, 3, 41), "walked past, run and asked about: it goes back without one");
    check(held_memory::catch_up_gives_back(run, 2, 41), "asked about, its new need still to run: it can");

    HeldList c;
    Held behind{0x10, 0x1f9100000, 9, 0, 0x100};  // the command processor still before its release
    behind.walk_need = 60;
    c.hold(behind);
    check(!c.catch_up_first(0x100, 2, 59), "at the limit: no catch-up");
    check(!c.catch_up_first(0xff, 2, 59), "over the limit with nothing walked past: no catch-up (it would give nothing back)");
    Held ready{0x10, 0x1f9200000, 1, 0, 0x100};  // walked past, run and asked about
    ready.walk_need = 20;
    ready.asked_again = true;
    c.hold(ready);
    check(!c.catch_up_first(0xff, 2, 59), "walked past and ready already: it goes back without a catch-up");
    Held waits{0x10, 0x1f9300000, 7, 0, 0x100};  // walked past, its writes still to run
    waits.walk_need = 50;
    c.hold(waits);
    check(c.catch_up_first(0xff, 2, 59), "over the limit with memory walked past waiting for the GPU: a catch-up");
    check(!c.catch_up_first(0x300, 2, 59), "the same under the limit: none");
    // Caught up: what was walked past goes back; what the walk has not passed stays and asks for no second catch-up.
    std::vector<Held> out;
    c.take_ready(7, 59, &out);
    for (const Held& h : out) c.given_back(h, 1);
    check(out.size() == 2 && c.size() == 1, "after the catch-up the memory walked past went back");
    Held more{0x10, 0x1f9400000, 9, 0, 0x100};
    more.walk_need = 70;
    c.hold(more);
    check(!c.catch_up_first(0xff, 7, 59), "no second catch-up while the walk has not passed a release");
    check(c.catch_up_first(0xff, 7, 60), "the walk past a release: a catch-up again");

    // A creation that failed for room: the walk past every release waited for, then the catch-up gives it all back.
    check(c.walk_of_all() == 70, "the walk past the last release held", static_cast<long long>(c.walk_of_all()));
    check(!c.catch_up_first(0, 7, 59), "before it: nothing a catch-up gives back");
    check(c.catch_up_first(0, 7, c.walk_of_all()), "after it: a catch-up, however little is held");
    out.clear();
    c.take_ready(9, c.walk_of_all(), &out);
    check(out.size() == 2 && c.size() == 0, "and all of it goes back");
    check(HeldList{}.walk_of_all() == 0, "nothing held: no walk to wait for");
}

// The heap router's code at `at`, as the eboot has it four times: its hint read through `tls_var`, its call to
// `lookup` (the panic's operands left as zeros: not compared).
void make_router(std::uint8_t* code, std::uint64_t at, std::uint64_t tls_var, std::uint64_t lookup) {
    static const std::uint8_t kBody[held_memory::kRouterBytes] = {
        0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x49, 0x89, 0xf6, 0x4d, 0x85, 0xf6, 0x74, 0x60, 0x64, 0x48, 0x8b, 0x04, 0x25,
        0x00, 0x00, 0x00, 0x00, 0x48, 0x03, 0x05, 0x00, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x58, 0x10, 0x48, 0xc7, 0x40, 0x10, 0x00,
        0x00, 0x00, 0x00, 0x48, 0x85, 0xdb, 0x75, 0x2c, 0x4c, 0x89, 0xf7, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x48, 0x89, 0xc3, 0x48,
        0x85, 0xdb, 0x75, 0x1c, 0x48, 0x8d, 0x3d, 0x00, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x15, 0x00, 0x00, 0x00, 0x00, 0x31, 0xdb,
        0xbe, 0x64, 0x00, 0x00, 0x00, 0x31, 0xc0, 0xe8, 0x00, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x03, 0x48, 0x8b, 0x40, 0x70, 0x48,
        0x89, 0xdf, 0x4c, 0x89, 0xf6, 0x5b, 0x41, 0x5e, 0x5d, 0xff, 0xe0, 0x5b, 0x41, 0x5e, 0x5d, 0xc3};
    std::memcpy(code, kBody, sizeof(kBody));
    const std::int32_t hint = static_cast<std::int32_t>(static_cast<std::int64_t>(tls_var - (at + 0x1f)));
    const std::int32_t call = static_cast<std::int32_t>(static_cast<std::int64_t>(lookup - (at + 0x38)));
    std::memcpy(code + 0x1b, &hint, 4);
    std::memcpy(code + 0x34, &call, 4);
}

void check_router() {
    constexpr std::uint64_t kTls = 0x57e44a8, kLookup = 0x247b720;
    constexpr std::int64_t kGs = 0x1480 + 8 * 60;  // the loader's GS slot on Linux (core/tls_rewrite.h)
    std::uint8_t code[held_memory::kRouterBytes];
    const auto router = [&](std::uint64_t at, std::int64_t gs) { return held_memory::is_heap_router(code, at, kTls, kLookup, gs); };
    // GX's default allocator's and the constant buffers' frees: the same code at two places.
    for (const std::uint64_t at : {0x23bebb0ull, 0x25b34f0ull}) {
        make_router(code, at, kTls, kLookup);
        check(router(at, -1) && router(at, kGs), "the router's code is recognized", static_cast<long long>(at));
        check(!router(at + 0x40, kGs), "its bytes elsewhere reach elsewhere: not a router");
    }
    // As loaded: its thread block read through GS (65 48 8b 04 25 disp32).
    make_router(code, 0x25b34f0, kTls, kLookup);
    code[0x0f] = 0x65;
    std::memcpy(code + 0x14, &kGs, 4);
    check(router(0x25b34f0, kGs), "the router as the loader leaves it (its TLS read moved to GS) is recognized");
    check(!router(0x25b34f0, -1), "a GS read where none was moved: not a router");
    check(!router(0x25b34f0, kGs + 8), "a GS read through another slot: not a router");
    make_router(code, 0x25b34f0, kTls, kLookup);
    code[0x14] = 0x08;  // mov rax, fs:[8]
    check(!router(0x25b34f0, kGs), "another word of the thread block: not a router");
    make_router(code, 0x25b34f0, kTls, kLookup + 0x10);
    check(!router(0x25b34f0, kGs), "a call to another function: not a router");
    make_router(code, 0x25b34f0, kTls + 8, kLookup);
    check(!router(0x25b34f0, kGs), "a hint read through another variable: not a router");
    make_router(code, 0x25b34f0, kTls, kLookup);
    code[0x62] = 0x78;  // mov rax, [rax+0x78]: another slot of the heap's
    check(!router(0x25b34f0, kGs), "a jump to another slot: not a router");
    make_router(code, 0x25b34f0, kTls, kLookup);
    code[0x2b] = 0x90;  // the hint not cleared
    check(!router(0x25b34f0, kGs), "the hint not cleared: not a router");
    make_router(code, 0x25b34f0, kTls, kLookup);
    code[0x44] ^= 0xff;  // the panic's operands are not compared
    check(router(0x25b34f0, kGs), "the panic's operands differ: still the router");
}

int check_all() {
    const int before = g_failed;
    check_regions();
    check_list();
    check_catch_up();
    check_router();
    return g_failed - before;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (check_all()) {
        std::printf("held_memory_test: %d failures\n", g_failed);
        return 1;
    }
    static const char* const kMistake[] = {"",
                                           "a write in recording 0 noted as none",
                                           "a region keeps the last write noted, not the newest",
                                           "a range answered by its last region, not its newest",
                                           "a range answered by its first region only",
                                           "the table by 4 KiB page, not by 2 MiB region",
                                           "the same memory held twice (given back twice)",
                                           "memory given back one submission early",
                                           "the bytes given back still counted",
                                           "memory given back left on the list (given back again)",
                                           "the catch-up taken late",
                                           "held on at the give-back, its bytes not counted",
                                           "the last hold taken for the longest",
                                           "asked again at every give-back (held for good by a neighbour)",
                                           "given back before the command processor walked past the release",
                                           "a GPU-writable buffer with nothing recorded given back",
                                           "a GPU-writable buffer asked about the write tables only",
                                           "the job a queue is on counted as walked",
                                           "a queue's newer unwalked job raising the floor",
                                           "a free calling another function taken for the router",
                                           "a free jumping to another slot taken for the router",
                                           "a free reading another thread-block word taken for the router",
                                           "a catch-up at every give-back over the limit, walked past or not",
                                           "memory walked through the last job before its release taken for not walked past",
                                           "memory walked past and run but not asked about taken for ready",
                                           "a creation without room waiting for the walk past the first release only"};
    int missed = 0;
    for (int m = 1; m <= 25; ++m) {
        g_held_memory_mutant = m;
        g_quiet = true;
        const int bad = check_all();
        g_quiet = false;
        g_held_memory_mutant = 0;
        g_failed -= bad;
        if (bad) {
            std::printf("  mistake %d (%s) caught: %d checks failed\n", m, kMistake[m], bad);
        } else {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistake[m]);
            ++missed;
        }
    }
    if (missed) {
        std::printf("held_memory_test: %d mistakes not caught\n", missed);
        return 1;
    }
    std::printf("held_memory_test: ok\n");
    return 0;
}
