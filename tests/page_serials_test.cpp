// GPU writes by guest page (host/page_serials.h), without the game: the table one thread writes and any thread asks.
//
//   the model     random writes with the submissions running behind them, every answer against a std::map that forgets
//                 nothing, with the region filter and without it; asked too where a rebuild has just emptied the table it
//                 fills, and where a page's slot is half written
//   the held one  a reader stopped with its table in hand while the writer rebuilds twice - into the other table, then
//                 into the very one the reader holds, stopped again where that is empty: it must ask again; and one
//                 stopped at the empty slot it found while the writer fills that for another page
//   the threads   readers asking beside a writer that rebuilds all the time: a write that stays to land is always found,
//                 one just noted as soon as it is told of, a page never written never
//
// Then five deliberate mistakes, each of which must be caught (g_page_serials_mutant). Built with -fsanitize=thread, the
// threads' part must run without a report.
#define PAGE_SERIALS_TEST
#include "host/page_serials.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <random>
#include <thread>
#include <vector>

int g_page_serials_mutant = 0;
void (*g_page_serials_at)(int) = nullptr;

namespace {

using u64 = std::uint64_t;
using page_serials::PageSerials;
constexpr unsigned kRegionShift = 5;  // as 64 KiB pages under a filter of 2 MiB regions

int g_failed = 0;
bool g_quiet = false;
void check(bool ok, const char* what, u64 at = 0) {
    if (ok) return;
    ++g_failed;
    if (!g_quiet && g_failed <= 24) std::printf("FAIL: %s (%llu)\n", what, static_cast<unsigned long long>(at));
}

// The model: every page's newest write, for good.
struct Model {
    std::map<u64, u64> newest;
    void note(u64 page, u64 serial) {
        u64& s = newest.emplace(page, serial).first->second;
        s = std::max(s, serial);
    }
    bool pending(u64 page, u64 completed) const {
        const auto it = newest.find(page);
        return it != newest.end() && it->second >= completed;
    }
};

const PageSerials* g_table = nullptr;
const Model* g_model = nullptr;
u64 g_completed_now = 0, g_note_page = 0, g_note_serial = 0;
std::vector<u64> g_ask;
unsigned g_asked_inside = 0;

// `t` answers for `page` as the model does.
void same(const PageSerials& t, const Model& m, u64 page, u64 completed, const char* what) {
    check(t.pending(page, completed) == m.pending(page, completed), what, page);
    // latest(): the newest write's recording, or none once a rebuild has let landed ones up to it go.
    const auto it = m.newest.find(page);
    const u64 want = it == m.newest.end() ? 0 : it->second, got = t.latest(page);
    check(got == want || (got == 0 && want <= t.dropped()), "the newest recording of a page's writes", page);
}

// Asked from inside the writer's call, as a reader's question that comes there.
void at_model(int where) {
    static bool inside = false;
    if (inside || where == page_serials::kAtRead || where == page_serials::kAtFound) return;
    inside = true;
    if (where == page_serials::kAtRefill) {
        for (const u64 p : g_ask) check(g_table->pending(p, g_completed_now) == g_model->pending(p, g_completed_now), "asked while a rebuild fills its table", p);
        ++g_asked_inside;
    } else {
        const u64 got = g_table->latest(g_note_page);
        check(got == 0 || got == g_note_serial, "asked while a page's slot is written", g_note_page);
    }
    inside = false;
}

void check_model(bool filter, u64 seed) {
    std::mt19937_64 rng(seed);
    auto t = std::make_unique<PageSerials>(kRegionShift, filter);
    Model m;
    g_table = t.get();
    g_model = &m;
    g_page_serials_at = at_model;
    check(!t->pending(77, 0) && t->latest(77) == 0, "an empty table knows no write");
    u64 serial = 0, completed = 0;
    for (int step = 0; step < 60000; ++step) {
        // Some two hundred writes still to land; at the end thousands, so the table grows.
        if (rng() % 30 == 0) ++serial;
        const u64 behind = step > 50000 ? 120 : 6;
        if (serial > behind) completed = std::max(completed, serial - behind);
        const u64 page = (rng() % 40) * 4096 + rng() % 400;
        g_note_page = page;
        g_note_serial = serial;
        g_completed_now = completed;
        if (g_ask.size() < 64) g_ask.push_back(page);
        else g_ask[rng() % 64] = page;
        t->note(page, serial, completed);
        m.note(page, serial);
        same(*t, m, page, completed, "a write just noted");
        same(*t, m, (rng() % 44) * 4096 + rng() % 440, completed, "any page");
        same(*t, m, g_ask[rng() % g_ask.size()], completed, "a page noted lately");
    }
    for (const auto& [page, s] : m.newest) same(*t, m, page, completed, "every page at the end");
    check(t->rebuilds() > 50, "the table was rebuilt many times", t->rebuilds());
    g_page_serials_at = nullptr;
    g_ask.clear();
}

// Until `v` reads `want` (false: not in ten seconds).
bool wait_for(const std::atomic<int>& v, int want) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (v.load(std::memory_order_acquire) < want) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::yield();
    }
    return true;
}

std::atomic<int> g_stage{0};  // 1: the reader has its table; 2: that table is emptied; 3: the reader has looked in it
thread_local bool t_the_reader = false;
int g_refills = 0;
void at_held(int where) {
    if (t_the_reader && where == page_serials::kAtRead) {
        if (g_stage.load(std::memory_order_acquire) == 0) {
            g_stage.store(1, std::memory_order_release);
            wait_for(g_stage, 2);
        } else {
            g_stage.store(3, std::memory_order_release);  // it asks again
        }
    } else if (!t_the_reader && where == page_serials::kAtRefill && g_stage.load(std::memory_order_acquire) >= 1 && ++g_refills == 2) {
        g_stage.store(2, std::memory_order_release);
        wait_for(g_stage, 3);
    }
}

void check_held_reader() {
    auto t = std::make_unique<PageSerials>(kRegionShift);
    constexpr u64 kPage = 4242, kFar = u64{1} << 40;
    // Both tables made before the reader comes: a rebuild from here on takes the one before the last.
    u64 filler = 0;
    const auto until_rebuilt = [&](u64 n) {
        for (const u64 to = t->rebuilds() + n; t->rebuilds() < to;) t->note(kPage + 1 + filler++ % 5000, 1, 2);  // (landed: never kept)
    };
    t->note(kPage, kFar, 0);
    until_rebuilt(2);
    g_stage.store(0);
    g_refills = 0;
    g_page_serials_at = at_held;
    bool answer = false;
    std::thread reader([&] {
        t_the_reader = true;
        answer = t->pending(kPage, 2);
        g_stage.store(3, std::memory_order_release);
    });
    check(wait_for(g_stage, 1), "the reader takes its table");
    until_rebuilt(2);
    reader.join();
    g_page_serials_at = nullptr;
    check(g_refills == 2, "the reader's table was filled again under it", static_cast<u64>(g_refills));
    check(answer, "a write still to land, asked of a table emptied since");
}

PageSerials* g_filled = nullptr;
u64 g_fill_page = 0;
void at_found(int where) {
    if (where != page_serials::kAtFound || !g_filled) return;
    PageSerials* const t = g_filled;
    g_filled = nullptr;
    t->note(g_fill_page, u64{1} << 40, 2);
}
void check_filled_slot() {
    // Two pages of one slot in an empty table (the slot of a table of 2^10: PageSerials::find).
    const auto slot = [](u64 page) { return ((page + 1) * 0x9e3779b97f4a7c15ull) >> 54; };
    u64 other = 9001;
    while (slot(other) != slot(9000)) ++other;
    PageSerials t(kRegionShift, false);
    g_filled = &t;
    g_fill_page = other;
    g_page_serials_at = at_found;
    check(!t.pending(9000, 2), "a page never written, its empty slot filled for another as it is asked");
    g_page_serials_at = nullptr;
    check(!g_filled && t.pending(other, 2) && !t.pending(9000, 2), "the write noted meanwhile");
}

void check_threads() {
    auto t = std::make_unique<PageSerials>(kRegionShift);
    constexpr u64 kFar = u64{1} << 40;
    constexpr int kReaders = 4;
    const auto page_of = [](u64 region, u64 i) { return region * 4096 + i; };
    // One write to land long after the end in each of 32 regions the rest are in; and one landed at once.
    for (u64 r = 0; r < 32; ++r) t->note(page_of(r, 0), kFar + r, 0);
    t->note(page_of(0, 1), 0, 0);
    std::atomic<u64> completed{1}, told[64] = {}, lost{0}, late{0}, made_up{0}, asked{0};
    std::atomic<bool> done{false};
    std::vector<std::thread> readers;
    for (int k = 0; k < kReaders; ++k) {
        readers.emplace_back([&, k] {
            std::mt19937_64 rng(1000 + static_cast<u64>(k));
            u64 n = 0;
            while (!done.load(std::memory_order_acquire)) {
                const u64 r = rng() % 32, landed = completed.load(std::memory_order_acquire);
                if (!t->pending(page_of(r, 0), landed) || t->latest(page_of(r, 0)) != kFar + r) lost.fetch_add(1);
                if (t->pending(page_of(r, 2 + rng() % 64), landed) || t->pending(page_of(0, 1), landed)) made_up.fetch_add(1);
                // A write the writer has told of (its page and recording in one word), if it has not landed by now.
                const u64 w = told[rng() % 64].load(std::memory_order_acquire), serial = w & 0xffffffff;
                if (w && !t->pending(w >> 32, landed) && serial >= completed.load(std::memory_order_acquire)) late.fetch_add(1);
                ++n;
            }
            asked.fetch_add(n);
        });
    }
    std::mt19937_64 rng(7);
    u64 serial = 1;
    for (int i = 0; i < 300000; ++i) {
        if (i % 40 == 0) {
            ++serial;
            if (serial > 16) completed.store(serial - 16, std::memory_order_release);
        }
        const u64 page = page_of(rng() % 32, 100 + rng() % 3000);
        t->note(page, serial, completed.load(std::memory_order_relaxed));
        told[i & 63].store(page << 32 | serial, std::memory_order_release);
    }
    done.store(true, std::memory_order_release);
    for (std::thread& r : readers) r.join();
    if (!g_quiet)
        std::printf("page_serials_test: %llu rebuilds beside %d readers, %llu rounds asked: %llu lost, %llu told of and not found, %llu made up\n",
                    static_cast<unsigned long long>(t->rebuilds()), kReaders, static_cast<unsigned long long>(asked.load()),
                    static_cast<unsigned long long>(lost.load()), static_cast<unsigned long long>(late.load()),
                    static_cast<unsigned long long>(made_up.load()));
    check(t->rebuilds() > 100, "the writer rebuilt all the time", t->rebuilds());
    check(asked.load() > 0, "the readers asked");
    check(lost.load() == 0, "a write still to land, lost", lost.load());
    check(late.load() == 0, "a write told of, not found", late.load());
    check(made_up.load() == 0, "a page with no write to land read as pending", made_up.load());
}

}  // namespace

int main() {
    check_model(true, 1);
    check_model(false, 2);
    check(g_asked_inside > 40, "rebuilds asked in", g_asked_inside);
    check_held_reader();
    check_filled_slot();
    check_threads();
    const int failed = g_failed;
    g_quiet = true;
    int missed = 0;
    for (int mutant = 1; mutant <= 5; ++mutant) {
        g_page_serials_mutant = mutant;
        g_failed = 0;
        check_model(true, 3);
        check_model(false, 4);
        if (mutant == 1) check_held_reader();
        check_filled_slot();
        std::printf("mutant %d: %s\n", mutant, g_failed ? "caught" : "NOT CAUGHT");
        missed += !g_failed;
    }
    std::printf("page_serials_test: %s\n", failed || missed ? "FAILED" : "ok");
    return failed || missed ? 1 : 0;
}
