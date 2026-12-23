// The imports of ranges across a window's border (host/import_straddle.h):
// the least one that holds the range, one a border, a larger one taking over
// from a smaller; wide ranges in spans of their own; the idle ones let go; and
// the same bytes known as one place in whichever import they are named.
#include "host/import_straddle.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <set>
#include <vector>

namespace {

using namespace import_straddle;

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

constexpr std::uint64_t MiB = 1ull << 20;
constexpr std::uint64_t kChunk = 1ull << 30, kReach = kChunk + 64 * MiB;
constexpr std::uint32_t kBorders = 65;

struct Imp {
    std::uint64_t lo = 0, size = 0;
    int id = 0;
    bool covers(std::uint64_t in, std::uint64_t bytes) const { return in >= lo && in + bytes <= lo + size; }
};
using Imports = Table<Imp, kBorders>;

void test_crosses() {
    CHECK(!crosses(0, 1));
    CHECK(!crosses(0, 16 * MiB));
    CHECK(crosses(0, 16 * MiB + 1));
    CHECK(crosses(16 * MiB - 1, 2));
    CHECK(!crosses(16 * MiB - 1, 1));
    CHECK(!crosses(16 * MiB - 1, 0));
    CHECK(!crosses(16 * MiB, 16 * MiB));
    CHECK(crosses(5 * MiB, 40 * MiB));
}

void test_span() {
    // A few bytes to each side: 2 MiB each way.
    Span s = span_for(16 * MiB - 4096, 8192, 0, kReach);
    CHECK(s.border == 1 && s.half == 2 * MiB && s.lo == 14 * MiB && s.hi == 18 * MiB);
    // The larger side decides.
    s = span_for(16 * MiB - 2 * MiB, 2 * MiB + 1, 0, kReach);
    CHECK(s.half == 2 * MiB);
    s = span_for(16 * MiB - 2 * MiB - 1, 2 * MiB + 2, 0, kReach);
    CHECK(s.half == 4 * MiB && s.lo == 12 * MiB && s.hi == 20 * MiB);
    s = span_for(48 * MiB - 1, 8 * MiB + 1, 0, kReach);
    CHECK(s.border == 3 && s.half == 8 * MiB && s.lo == 40 * MiB && s.hi == 56 * MiB);
    // Further than 8 MiB to a side, or across two borders: its own span in steps of 2 MiB.
    s = span_for(16 * MiB - 1, 8 * MiB + 2, 0, kReach);
    CHECK(s.half == 0 && s.lo == 14 * MiB && s.hi == 26 * MiB);
    s = span_for(15 * MiB, 18 * MiB, 0, kReach);
    CHECK(s.half == 0 && s.lo == 14 * MiB && s.hi == 34 * MiB);
    // Inside what may be imported.
    s = span_for(16 * MiB - 100, 200, 16 * MiB - 64 * 1024, 16 * MiB + 128 * 1024);
    CHECK(s.half == 2 * MiB && s.lo == 16 * MiB - 64 * 1024 && s.hi == 16 * MiB + 128 * 1024);
    // Across the chunk's end, into the next chunk.
    s = span_for(kChunk - 1000, 2000, 0, kReach);
    CHECK(s.border == 64 && s.half == 2 * MiB && s.lo == kChunk - 2 * MiB && s.hi == kChunk + 2 * MiB);
    // Not around that border at all.
    CHECK(half_for(16 * MiB, 100, 1) == 0);
    CHECK(half_for(15 * MiB, MiB, 1) == 0);
}

struct Run {
    Imports t;
    std::vector<int> gone;
    int next = 1;
    std::uint64_t made_bytes = 0;
    int made = 0;
    Imports::Entry* ask(std::uint64_t in, std::uint64_t bytes, bool ahead = false) {
        const auto covers = [&](const Imp& i) { return i.covers(in, bytes); };
        if (auto* e = t.find(in, covers)) return e;
        const Span s = span_for(in, bytes, 0, kReach);
        auto i = std::make_unique<Imp>(Imp{s.lo, s.hi - s.lo, next++});
        made_bytes += i->size;
        ++made;
        Imports::Entry* e = nullptr;
        if (auto old = t.put(s, std::move(i), ahead, &e)) gone.push_back(old->id);
        return e;
    }
};

void test_table() {
    Run r;
    auto* a = r.ask(16 * MiB - 100, 200, true);
    CHECK(a && a->ahead && a->half == 2 * MiB && a->import->id == 1);
    // The next range across the same border: the same import.
    CHECK(r.ask(16 * MiB - 2 * MiB, 4 * MiB) == a);
    CHECK(r.made == 1);
    // One it does not hold: a larger one takes over, and the first is the caller's to free.
    a->used_ms = 77;
    auto* b = r.ask(16 * MiB - 3 * MiB, 4 * MiB);
    CHECK(b->import->id == 2 && b->half == 4 * MiB && b->used_ms == 77);
    CHECK(r.gone == std::vector<int>{1});
    CHECK(r.ask(16 * MiB - 100, 200) == b);
    // Another border: its own.
    auto* c = r.ask(32 * MiB - 100, 200);
    CHECK(c != b && r.t.at[1] && r.t.at[2] && !r.t.at[3]);
    CHECK(r.ask(16 * MiB - 100, 200) == b);
    // A wide one stays beside them, and serves what lies in it where the border has none that does.
    auto* w = r.ask(15 * MiB, 40 * MiB);
    CHECK(w->half == 0 && r.t.wide.size() == 1 && r.gone.size() == 1);
    CHECK(r.ask(20 * MiB, 30 * MiB) == w);
    CHECK(r.ask(48 * MiB - 1000, 2000) == w);  // border 3 has no import of its own: the wide one holds it
    CHECK(r.made == 4);
    int n = 0;
    std::uint64_t bytes = 0;
    r.t.each([&](const Imports::Entry& e) {
        ++n;
        bytes += e.import->size;
    });
    CHECK(n == 3 && bytes == 8 * MiB + 4 * MiB + (56 - 14) * MiB);
    // The chunk's end.
    auto* z = r.ask(kChunk - 10, 20);
    CHECK(z == r.t.at[64].get() && z->import->lo == kChunk - 2 * MiB);
}

void test_idle() {
    std::atomic<std::uint64_t> used{0};
    CHECK(!idle_since(used, 5000, 1000));  // not stamped yet: as just used
    CHECK(used == 5000);
    CHECK(!idle_since(used, 5999, 1000));
    CHECK(idle_since(used, 6000, 1000));
    used = 7000;
    CHECK(!idle_since(used, 6500, 0));  // a clock read before the use's
    Run r;
    r.ask(16 * MiB - 100, 200)->used_ms = 1000;
    r.ask(32 * MiB - 100, 200)->used_ms = 9000;
    r.ask(60 * MiB, 40 * MiB)->used_ms = 1000;
    r.ask(160 * MiB, 40 * MiB)->used_ms = 9000;
    r.ask(260 * MiB, 40 * MiB)->used_ms = 1000;
    std::vector<int> taken;
    r.t.let_go([](Imports::Entry& e) { return idle_since(e.used_ms, 10000, 5000); }, [&](Imports::Entry& e) { taken.push_back(e.import->id); });
    CHECK((taken == std::vector<int>{1, 3, 5}));
    CHECK(!r.t.at[1] && r.t.at[2] && r.t.wide.size() == 1 && r.t.wide[0]->import->id == 4);
}

// Random ranges, as a level's buffers lie: every one is served whole, no more
// than one import stays a border, and what is imported stays under what the
// borders and the wide ranges can ask for - where one import over all windows
// touched, taking in every one it meets, imports many times that.
void test_random() {
    std::mt19937_64 rng(1);
    Run r;
    struct Merged {
        std::uint64_t lo, hi;
    };
    std::vector<Merged> merged;
    std::uint64_t merged_bytes = 0;
    std::uint64_t wide_bytes = 0;
    for (int k = 0; k < 20000; ++k) {
        const std::uint64_t bytes = rng() % 100 ? 1 + rng() % (3 * MiB) : 1 + rng() % (24 * MiB);
        const std::uint64_t in = rng() % (kChunk - bytes) & ~255ull;
        if (!crosses(in, bytes)) continue;
        const int before = r.made;
        auto* e = r.ask(in, bytes);
        CHECK(e && e->import->covers(in, bytes));
        if (r.made != before && !e->half) wide_bytes += e->import->size;
        // The imports it used to get.
        bool held = false;
        for (const Merged& m : merged) held |= in >= m.lo && in + bytes <= m.hi;
        if (held) continue;
        std::uint64_t lo = in & ~(kWindow - 1), hi = ((in + bytes - 1) | (kWindow - 1)) + 1;
        for (bool grew = true; grew;) {
            grew = false;
            for (const Merged& m : merged) {
                if (m.hi <= lo || m.lo >= hi) continue;
                if (m.lo < lo) lo = m.lo, grew = true;
                if (m.hi > hi) hi = m.hi, grew = true;
            }
        }
        merged.erase(std::remove_if(merged.begin(), merged.end(), [&](const Merged& m) { return m.lo >= lo && m.hi <= hi; }), merged.end());
        merged.push_back({lo, hi});
        merged_bytes += hi - lo;
    }
    std::uint64_t live = 0;
    std::set<std::uint64_t> los;
    for (const auto& e : r.t.at) {
        if (!e) continue;
        live += e->import->size;
        CHECK(los.insert(e->import->lo).second);
    }
    CHECK(live <= 63 * 16 * MiB);
    CHECK(r.made_bytes - wide_bytes <= 63 * (4 + 8 + 16) * MiB);
    CHECK(merged_bytes > 4 * (r.made_bytes - wide_bytes));
    std::printf("random: straddling imports %d, %llu MiB (%llu MiB of them wide); merged as before %llu MiB\n", r.made,
                static_cast<unsigned long long>(r.made_bytes / MiB), static_cast<unsigned long long>(wide_bytes / MiB),
                static_cast<unsigned long long>(merged_bytes / MiB));
}

void test_places() {
    Places<int> p;
    std::uint64_t phys = 0;
    CHECK(!p.place(1, 5, phys));
    p.add(1, 16 * MiB);  // a window's
    p.add(2, 14 * MiB);  // the one across its start
    std::uint64_t a = 0, b = 0;
    CHECK(p.place(1, 100, a) && p.place(2, 2 * MiB + 100, b) && a == b && a == 16 * MiB + 100);
    p.drop(1);
    CHECK(!p.place(1, 100, phys) && p.place(2, 0, phys) && phys == 14 * MiB && p.size() == 1);
    p.add(2, 0);  // a handle the driver gave again
    CHECK(p.place(2, 7, phys) && phys == 7);
}

}  // namespace

int main() {
    test_crosses();
    test_span();
    test_table();
    test_idle();
    test_random();
    test_places();
    if (!g_fail) std::printf("import_straddle_test: ok\n");
    return g_fail ? 1 : 0;
}
