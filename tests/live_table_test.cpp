// The table GX's objects are looked up in at every draw (engine/live_table.h):
// single cases, small tables against a plain map over many random rounds, a
// session of four hundred areas in a table of the game's size, look-ups put to
// sleep at each of their steps while the table is swept under them, or going
// on while the very table they are in is half filled again, threads that look
// up while one writes, and the numbers that tell what is alive.
#include <cstdint>

namespace {
// What a sleeping look-up lets happen, at which of its steps.
thread_local int t_sleep_at = -1;
thread_local void (*t_meanwhile)() = nullptr;
void pause_here() {
    if (t_sleep_at < 0 || t_sleep_at-- > 0) return;
    if (t_meanwhile) t_meanwhile();
}
}  // namespace
#define LIVE_TABLE_PAUSE() pause_here()
#include "engine/live_table.h"

#include <atomic>
#include <cstdio>
#include <random>
#include <semaphore>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            if (g_fail < 40) std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

using Objects = LiveTable<3>;
using Ids = LiveTable<1>;
std::uint64_t mix(std::uint64_t v) {
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
constexpr auto kAll = [](const auto&) { return true; };

void by_hand() {
    static Objects t(8);
    Objects::Value v{};
    CHECK(!t.find(5, &v) && t.slots() == 0 && t.used() == 0);
    CHECK(!t.put(0, {1, 2, 3}, kAll, false) && t.used() == 0 && !t.find(0, &v));  // no object at 0
    CHECK(!t.put(5, {1, 2, 3}, kAll, false) && t.used() == 1 && t.slots() == 8);
    CHECK(t.find(5, &v) && v == (Objects::Value{1, 2, 3}));
    CHECK(!t.find(6, &v) && !t.find(5ull << 32, &v) && !t.find(0, &v));
    CHECK(t.put(5, {4, 5, 6}, kAll, false) && t.used() == 1);  // the same again: replaced
    CHECK(t.find(5, &v) && v == (Objects::Value{4, 5, 6}));
    // Half of eight, then it grows: with five alive, to thirty-two (more than a quarter of sixteen).
    for (std::uint64_t k = 1; k <= 4; ++k) t.put(k * 0x60, {k, 0, 0}, kAll, false);
    CHECK(t.sweeps() == 1 && t.used() == 5 && t.dropped() == 0);
    CHECK(t.slots() == 32);
    for (std::uint64_t k = 1; k <= 4; ++k) CHECK(t.find(k * 0x60, &v) && v[0] == k);
    CHECK(t.find(5, &v) && v[2] == 6);
    // All dead but one: back to the least.
    const auto one = [](const Objects::Value& e) { return e[0] == 3; };
    std::uint64_t k = 100;
    while (t.sweeps() == 1) t.put(k++ * 0x60, {9, 0, 0}, one, false);
    CHECK(t.slots() == 8 && t.used() == 2 && t.dropped() == 15);  // sixteen used: one stayed, and the one just put
    CHECK(t.find(3 * 0x60, &v) && !t.find(5, &v) && !t.find(1 * 0x60, &v));
    CHECK(t.bytes() == (8 + 32) * 32);  // (the eight of the start again)
    // While nobody minds, from three eighths on: of 64, the twenty-fifth.
    static Objects early(64);
    for (std::uint64_t n = 1; n <= 24; ++n) CHECK(!early.put(n * 0x60, {n, 0, 0}, kAll, true) && early.sweeps() == 0);
    CHECK(!early.put(25 * 0x60, {25, 0, 0}, kAll, false) && early.sweeps() == 0);
    CHECK(early.put(24 * 0x60, {24, 1, 0}, kAll, true) && early.sweeps() == 0);  // (one put again needs no room)
    CHECK(!early.put(26 * 0x60, {26, 0, 0}, kAll, true) && early.sweeps() == 1 && early.slots() == 128 && early.used() == 26);
    // The first put of all may be the one that finds nothing alive.
    static Ids i(64);
    CHECK(!i.put(7, {70}, [](const Ids::Value&) { return false; }, false) && i.slots() == 64 && i.sweeps() == 0);
    Ids::Value g{};
    CHECK(i.find(7, &g) && g[0] == 70);
}

// Random rounds on small tables against a plain map.
void model() {
    std::mt19937_64 rng(11);
    std::uint64_t puts = 0, again = 0, kills = 0, sweeps = 0, grown = 0, shrunk = 0, looked = 0;
    for (int round = 0; round < 3000; ++round) {
        Objects* const t = new Objects(8u << rng() % 4);  // (never freed: the table's own way)
        LiveBits* const bits = new LiveBits;
        struct Was {
            Objects::Value v;
            bool sure;  // alive since it was put: must be found
        };
        std::unordered_map<std::uint64_t, Was> want;
        std::vector<std::uint64_t> gens;
        std::uint64_t next_gen = 1 + rng() % 200000, most_live = 0;
        const auto alive = [&](const Objects::Value& v) { return !v[2] || bits->get(v[2]); };
        const std::uint32_t ways = 1 + rng() % 40;  // few addresses: many put again
        const std::uint32_t steps = 20 + rng() % 200, kill = rng() % 4, no_gen = rng() % 3 ? 0 : 7;
        for (std::uint32_t s = 0; s < steps; ++s) {
            const std::uint32_t what = rng() % 8;
            if (what < 2 || gens.empty()) {
                gens.push_back(next_gen);
                bits->set(next_gen, true);
                next_gen += 1 + (rng() % 9 == 0 ? rng() % 70000 : 0);
            } else if (what == 2 && kill) {
                const std::size_t at = rng() % gens.size();
                bits->set(gens[at], false);
                for (auto& [k, w] : want)
                    if (w.v[2] == gens[at]) w.sure = false;
                gens.erase(gens.begin() + static_cast<std::ptrdiff_t>(at));
                ++kills;
            } else if (what == 3 && kill == 3 && rng() % 8 == 0) {  // an area goes: nearly all at once
                while (gens.size() > 1) {
                    bits->set(gens.back(), false);
                    for (auto& [k, w] : want)
                        if (w.v[2] == gens.back()) w.sure = false;
                    gens.pop_back();
                    ++kills;
                }
            }
            if (gens.empty()) continue;
            const std::uint64_t key = 0x200000000ull + 0x60 * (rng() % (ways * 16));
            const Objects::Value v{rng(), rng(), no_gen && rng() % no_gen == 0 ? 0 : gens[rng() % gens.size()]};
            const bool there = want.count(key) != 0 && want[key].sure;
            const std::uint32_t slots = t->slots(), swept = t->sweeps();
            const bool idle = rng() % 3 == 0;
            const bool was = t->put(key, v, alive, idle);
            ++puts;
            again += was;
            if (there) CHECK(was);
            if (!want.count(key)) CHECK(!was);
            want[key] = {v, true};
            CHECK(t->used() * 2 <= t->slots());
            if (idle && !was) CHECK(t->used() * 8 <= t->slots() * 3);
            if (t->sweeps() != swept) {
                ++sweeps;
                grown += t->slots() > slots;
                shrunk += t->slots() < slots;
                std::uint64_t live = 0;
                for (const auto& [k, w] : want) live += w.sure;
                CHECK(t->used() <= live);  // what is alive, the new one among it, and no more
                CHECK((live - 1) * 4 < t->slots());
            }
            std::uint64_t live = 0;
            for (const auto& [k, w] : want) live += w.sure;
            most_live = std::max(most_live, live);
            CHECK(t->slots() <= std::max<std::uint64_t>(64, 8 * most_live));
            CHECK(t->bytes() <= 4 * 32 * std::max<std::uint64_t>(64, 8 * most_live));
            // All that must be found is, what may be found is as it was, and nothing else.
            if (s % 8 == 0 || s + 1 == steps) {
                for (const auto& [k, w] : want) {
                    Objects::Value got{};
                    const bool found = t->find(k, &got);
                    if (w.sure) CHECK(found);
                    if (found) CHECK(got == w.v);
                    ++looked;
                }
                for (int n = 0; n < 8; ++n) {
                    const std::uint64_t k = 0x200000000ull + 0x60 * (rng() % (ways * 16)) + 0x10 * (rng() % 6);
                    Objects::Value got{};
                    if (!want.count(k)) CHECK(!t->find(k, &got));
                }
            }
        }
    }
    CHECK(puts > 200000 && again > 20000 && kills > 10000 && sweeps > 5000 && grown > 1000 && shrunk > 200);
    std::printf("model: %llu puts (%llu again), %llu ends, %llu sweeps (%llu larger, %llu smaller), %llu look-ups\n",
                static_cast<unsigned long long>(puts), static_cast<unsigned long long>(again), static_cast<unsigned long long>(kills),
                static_cast<unsigned long long>(sweeps), static_cast<unsigned long long>(grown), static_cast<unsigned long long>(shrunk),
                static_cast<unsigned long long>(looked));
}

// A session as the game makes one: each area's textures' views come with it and
// go two areas later, its shaders stay in the table for good (nothing tells of
// their end), some things live from the start. The game's own numbers: 16,000
// shaders at the start, 2,900 views and 65 shaders a loading screen.
void session() {
    static Objects t(1u << 18);
    static Ids ids(1u << 17);
    static LiveBits bits;
    std::mt19937_64 rng(5);
    const auto alive = [&](const Objects::Value& v) { return !v[2] || bits.get(v[2]); };
    const auto alive_id = [&](const Ids::Value& v) { return bits.get(v[0]); };
    struct Made {
        std::uint64_t object;
        Objects::Value v;
    };
    std::vector<std::vector<Made>> areas;
    std::uint64_t at = 0x200000000ull, id = 1, gen = 1, made = 0;
    const auto area = [&](std::uint32_t views, std::uint32_t shaders, bool loading) {
        areas.emplace_back();
        for (std::uint32_t n = 0; n < views + shaders; ++n) {
            at += n % 7 ? 0x60 : 0x130;
            const std::uint64_t g = n < views ? gen++ : 0;
            if (g) bits.set(g, true);
            const Objects::Value v{id | (n % 5 ? 0ull : 0x3c0021cull << 32), mix(at), g};
            t.put(at, v, alive, loading);
            if (g) ids.put(id, {g}, alive_id, loading);
            areas.back().push_back({at, v});
            ++id;
            ++made;
        }
    };
    const auto look = [&](std::size_t a) {
        for (const Made& m : areas[a]) {
            Objects::Value v{};
            CHECK(t.find(m.object, &v) && v == m.v);
            Ids::Value g{};
            if (m.v[2]) CHECK(ids.find(m.v[0] & 0xffffffff, &g) && g[0] == m.v[2]);
        }
    };
    area(8000, 16000, true);  // what stays from the start
    for (int a = 0; a < 400; ++a) {
        // Every third comes in play, streamed in: the table was made ready for it in a loading screen.
        const std::uint32_t before = t.sweeps() + ids.sweeps();
        area(2900, 65, a % 3 != 0);
        if (a % 3 == 0) CHECK(t.sweeps() + ids.sweeps() == before);
        if (areas.size() > 3) {
            for (const Made& m : areas[areas.size() - 3])
                if (m.v[2]) bits.set(m.v[2], false);
        }
        look(areas.size() - 1);
        if (a % 29 == 0) {
            look(0);
            if (areas.size() > 2) look(areas.size() - 2);
        }
        CHECK(t.used() * 2 <= t.slots() && ids.used() * 2 <= ids.slots());
    }
    look(0);
    // Every shader of the four hundred areas is still there.
    for (const auto& a : areas)
        for (const Made& m : a) {
            Objects::Value v{};
            if (!m.v[2]) CHECK(t.find(m.object, &v) && v == m.v);
        }
    CHECK(made == 24000 + 400 * 2965);
    CHECK(t.slots() <= 1u << 18 && ids.slots() == 1u << 17);
    CHECK(t.sweeps() > 10 && ids.sweeps() > 10);
    std::printf("session: %llu objects over 400 areas; the table %u of %u, swept %u times, %llu let go; the ids' %u of %u, %u times\n",
                static_cast<unsigned long long>(made), t.used(), t.slots(), t.sweeps(), static_cast<unsigned long long>(t.dropped()), ids.used(),
                ids.slots(), ids.sweeps());
}

// A look-up put to sleep at each of its steps, and the table swept one to five
// times in between: into spare tables, larger and smaller ones.
Objects* g_t = nullptr;
std::uint64_t g_junk = 0;
int g_sweeps = 0;
bool g_big = false;
std::uint64_t g_target = 0;
Objects::Value g_new{};
bool pinned(std::uint64_t key) { return key % 0x60 == 0x20; }
Objects::Value pinned_value(std::uint64_t key) { return {mix(key), mix(key + 1), 1}; }
void churn() {
    const int sleeping = t_sleep_at;
    t_sleep_at = -1;  // (this thread's own look-ups inside stay awake)
    // What is alive: the pinned ones (word 2 is 1), and while the table is to grow the junk too.
    const auto alive = [](const Objects::Value& v) { return v[2] == 1 || (g_big && v[2] == 2 && v[0] + 60 > g_junk); };
    const std::uint32_t until = g_t->sweeps() + static_cast<std::uint32_t>(g_sweeps);
    bool put = false;
    while (g_t->sweeps() < until) {
        ++g_junk;
        g_t->put(0x900000000ull + g_junk * 0x60, {g_junk, 0, g_big ? 2ull : 0ull}, alive, false);
        if (g_target && !put && g_t->sweeps() + 1 >= until) {  // the key asked for, let go in a sweep, comes back as another
            g_t->put(g_target, g_new, alive, false);
            put = true;
        }
    }
    t_sleep_at = sleeping;
}
void asleep() {
    std::uint64_t slept = 0, cases = 0;
    for (const std::uint32_t least : {8u, 16u, 64u}) {
        for (int big = 0; big < 2; ++big) {
            for (int sweeps = 1; sweeps <= 5; ++sweeps) {
                Objects* const t = new Objects(least);
                g_t = t;
                g_big = big != 0;
                g_sweeps = sweeps;
                g_target = 0;
                t_meanwhile = churn;
                const std::uint32_t pins = least / 8;
                std::vector<std::uint64_t> keys;
                for (std::uint32_t n = 0; n < pins; ++n) keys.push_back(0x300000020ull + 0x60 * (mix(n + least) % 4000));
                for (const std::uint64_t k : keys) t->put(k, pinned_value(k), kAll, false);
                for (int step = 0; step < 8; ++step) {
                    for (const std::uint64_t k : keys) {
                        CHECK(pinned(k));
                        t_sleep_at = step;
                        Objects::Value v{};
                        CHECK(t->find(k, &v) && v == pinned_value(k));  // it was there all the time
                        slept += t_sleep_at < 0;
                        t_sleep_at = step;
                        CHECK(!t->find(k + 0x10, &v));  // it never was
                        slept += t_sleep_at < 0;
                        t_sleep_at = -1;
                        cases += 2;
                    }
                    // One that dies and comes back as another: the old or the new, never parts of both, never a third.
                    const std::uint64_t k = 0x500000000ull + 0x60 * static_cast<std::uint64_t>(step);
                    const Objects::Value before{mix(k), mix(k + 1), 3};
                    t->put(k, before, kAll, false);
                    g_target = k;
                    g_new = {mix(k + 2), mix(k + 3), 1};
                    t_sleep_at = step;
                    Objects::Value v{};
                    const bool found = t->find(k, &v);
                    if (found && sweeps > 1) CHECK(v == before || v == g_new);
                    t_sleep_at = -1;
                    g_target = 0;
                    t->put(k, {0, 0, 0}, kAll, false);
                }
            }
        }
    }
    t_meanwhile = nullptr;
    CHECK(slept > 500 && cases > 1500);  // (a look-up has three steps and one more for each slot it passes)
    std::printf("asleep: %llu look-ups, %llu of them slept\n", static_cast<unsigned long long>(cases), static_cast<unsigned long long>(slept));
}

// A look-up put to sleep in a table goes on, and ends, while a sweep that
// fills this very table again is halted: at each step of both.
std::binary_semaphore g_asleep{0}, g_go_on{0}, g_ended{0};
bool g_halted = false;
void half_filled() {
    std::uint64_t cases = 0, halted = 0;
    for (int sweeps = 1; sweeps <= 5; ++sweeps) {
        for (int step = 0; step < 4; ++step) {
            for (int halt = 0; halt < 10; ++halt) {
                Objects* const t = new Objects(16);
                const std::uint64_t pins[2] = {0x300000020ull + 0x60 * static_cast<std::uint64_t>(halt), 0x300009020ull + 0x60 * static_cast<std::uint64_t>(step * 7)};
                for (const std::uint64_t p : pins) t->put(p, pinned_value(p), kAll, false);
                for (std::uint64_t n = 1; n <= 4; ++n) t->put(0x800000000ull + n * 0x60, {n, 0, 0}, kAll, false);
                bool found = false, right = false, none = true;
                std::thread reader([&] {
                    t_sleep_at = step;
                    t_meanwhile = [] {
                        g_asleep.release();
                        g_go_on.acquire();
                    };
                    Objects::Value v{};
                    found = t->find(pins[halt & 1], &v);
                    right = v == pinned_value(pins[halt & 1]);
                    if (t_sleep_at >= 0) t_meanwhile();  // (it was through before that step)
                    t_sleep_at = -1;
                    none = !t->find(pins[0] + 0x10, &v);
                    g_ended.release();
                });
                g_asleep.acquire();
                g_halted = false;
                t_meanwhile = [] {
                    g_halted = true;
                    g_go_on.release();
                    g_ended.acquire();
                };
                const auto alive = [](const Objects::Value& v) { return v[2] == 1; };
                for (std::uint64_t n = 1; t->sweeps() < static_cast<std::uint32_t>(sweeps); ++n) {
                    if (t->sweeps() + 1 == static_cast<std::uint32_t>(sweeps) && !g_halted) t_sleep_at = halt;
                    t->put(0x900000000ull + n * 0x60, {n, 0, 0}, alive, false);
                }
                t_sleep_at = -1;
                if (!g_halted) t_meanwhile();
                else ++halted;
                reader.join();
                CHECK(found && right && none);
                ++cases;
            }
        }
    }
    t_meanwhile = nullptr;
    CHECK(halted > cases / 2);
    std::printf("half filled: %llu look-ups went on beside a sweep, %llu of them while it was halted\n", static_cast<unsigned long long>(cases),
                static_cast<unsigned long long>(halted));
}

// Readers beside a writer that sweeps a small table as fast as it can.
void threads() {
    static Objects t(64);
    static LiveBits bits;
    constexpr int kReaders = 6, kPins = 12;
    constexpr std::uint64_t kLooks = 400000;
    std::vector<std::uint64_t> pins;
    for (int n = 0; n < kPins; ++n) pins.push_back(0x300000020ull + 0x60 * (mix(static_cast<std::uint64_t>(n) + 900) % 4000));
    const auto value = [](std::uint64_t key, std::uint64_t gen) { return Objects::Value{mix(key ^ gen), mix(key ^ gen ^ 77), gen}; };
    const auto alive = [&](const Objects::Value& v) { return v[2] < 1000 || bits.get(v[2]); };
    for (const std::uint64_t p : pins) t.put(p, value(p, 1), alive, false);
    std::atomic<std::uint64_t> looks[kReaders] = {};
    std::atomic<std::uint64_t> newest{0};  // the last key the writer put
    std::atomic<bool> stop{false};
    std::atomic<int> missing{0}, mixed{0}, strange{0};
    std::atomic<std::uint64_t> found_new{0};
    std::vector<std::thread> readers;
    for (int r = 0; r < kReaders; ++r) {
        readers.emplace_back([&, r] {
            std::mt19937_64 rng(static_cast<std::uint64_t>(r) + 40);
            for (std::uint64_t n = 1; !stop.load(std::memory_order_relaxed); ++n) {
                const std::uint64_t p = pins[rng() % kPins];
                Objects::Value v{};
                if (!t.find(p, &v)) missing.fetch_add(1);
                else if (v != value(p, 1)) mixed.fetch_add(1);
                // One the writer has put, is putting, or let go by now: whole, or not found.
                const std::uint64_t k = newest.load(std::memory_order_acquire) + 0x60 * (rng() % 4);
                if (k > 0x60 && t.find(k, &v)) {
                    if (v != value(k, v[2]) || v[2] < 1000) mixed.fetch_add(1);
                    found_new.fetch_add(1, std::memory_order_relaxed);
                }
                if (t.find(p + 0x10, &v)) strange.fetch_add(1);
                looks[r].store(n, std::memory_order_relaxed);
            }
        });
    }
    std::uint64_t gen = 1000, key = 0x600000000ull;
    std::vector<std::uint64_t> live;
    std::mt19937_64 rng(9);
    const auto enough = [&] {
        for (const auto& l : looks)
            if (l.load(std::memory_order_relaxed) < kLooks) return false;
        return true;
    };
    while (t.sweeps() < 60000 || !enough()) {
        bits.set(gen, true);
        live.push_back(gen);
        t.put(key, value(key, gen), alive, gen % 2);
        newest.store(key, std::memory_order_release);
        // (now and then many alive, so that it grows and shrinks)
        const std::size_t most = t.sweeps() / 64 % 4 == 3 ? 60 : 6;
        while (live.size() > most) {
            bits.set(live.front(), false);
            live.erase(live.begin());
        }
        ++gen;
        key += 0x60;
    }
    stop.store(true);
    for (auto& r : readers) r.join();
    CHECK(missing.load() == 0);
    CHECK(mixed.load() == 0);
    CHECK(strange.load() == 0);
    CHECK(found_new.load() > 1000);
    CHECK(t.bytes() <= 2 * 32 * (64 + 128 + 256 + 512));  // sixty thousand sweeps through a handful of tables
    std::printf("threads: %u sweeps beside %d readers; %d missing, %d mixed, %d strange; %llu found as they were put\n", t.sweeps(), kReaders,
                missing.load(), mixed.load(), strange.load(), static_cast<unsigned long long>(found_new.load()));
}

void live_bits() {
    static LiveBits b;
    CHECK(!b.get(0) && !b.get(1) && !b.get(LiveBits::kBits * 7));  // none known
    std::mt19937_64 rng(3);
    std::set<std::uint64_t> want;
    const std::uint64_t edges[] = {0, 63, 64, LiveBits::kBits - 1, LiveBits::kBits, LiveBits::kBits + 1, LiveBits::kBits * LiveBits::kChunks - 1};
    for (const std::uint64_t e : edges) {
        b.set(e, true);
        CHECK(b.get(e) && !b.get(e + 2 < LiveBits::kBits * LiveBits::kChunks ? e + 2 : e - 2));
        b.set(e, false);
        CHECK(!b.get(e));
    }
    for (int n = 0; n < 200000; ++n) {
        const std::uint64_t at = rng() % 5 ? rng() % 300 : (rng() % 6) * LiveBits::kBits + rng() % 200;
        const bool on = rng() % 2;
        b.set(at, on);
        if (on) want.insert(at);
        else want.erase(at);
        const std::uint64_t ask = rng() % 5 ? rng() % 300 : (rng() % 6) * LiveBits::kBits + rng() % 200;
        CHECK(b.get(ask) == (want.count(ask) != 0));
    }
    // Past the last: never told dead.
    const std::uint64_t past = LiveBits::kBits * LiveBits::kChunks;
    CHECK(b.get(past) && b.get(~0ull));
    b.set(past, false);
    CHECK(b.get(past));
    b.set(5, true);
    b.set(past + 5, false);
    b.set(6, false);
    b.set(past + 6, true);
    CHECK(b.get(5) && !b.get(6));
}

// An end counts some frames later, whatever comes next: another end, a birth, nothing.
void lifetimes() {
    Lifetimes* const l = new Lifetimes(64);
    CHECK(!l->alive(1));
    l->born(1, 100);
    l->born(2, 100);
    l->born(3, 101);
    CHECK(l->alive(1) && l->alive(2) && l->alive(3) && !l->alive(4));
    l->ended(2, 200);
    CHECK(l->alive(2));
    l->born(4, 263);
    CHECK(l->alive(2) && l->alive(4));  // 63 frames
    l->born(5, 264);
    CHECK(!l->alive(2) && l->alive(1) && l->alive(3));
    l->ended(1, 300);
    l->ended(3, 310);
    CHECK(l->alive(1) && l->alive(3));
    l->ended(5, 365);  // the first is due, the second not yet
    CHECK(!l->alive(1) && l->alive(3) && l->alive(5));
    l->born(6, 5000);
    CHECK(!l->alive(3) && !l->alive(5) && l->alive(4) && l->alive(6));
    // Random births and ends against a list of what is due.
    Lifetimes* const r = new Lifetimes(64);
    std::mt19937_64 rng(21);
    struct One {
        std::uint64_t n, until;  // until: ~0 while it lives
    };
    std::vector<One> all;
    std::uint64_t now = 1, seen = 0;
    for (int s = 0; s < 60000; ++s) {
        now += rng() % 5 == 0 ? rng() % 9 : 0;
        if (rng() % 2 || all.empty()) {
            all.push_back({all.size() + 1, ~0ull});
            r->born(all.back().n, now);
        } else {
            One& o = all[rng() % 3 ? all.size() - 1 - rng() % std::min<std::size_t>(all.size(), 200) : rng() % all.size()];
            if (o.until != ~0ull) continue;
            o.until = now + 64;
            r->ended(o.n, now);
        }
        for (int q = 0; q < 6; ++q) {  // (each step of this loop has told of a birth or an end: all that is due is marked)
            const One& o = all[all.size() - 1 - rng() % std::min<std::size_t>(all.size(), 300)];
            CHECK(r->alive(o.n) == (o.until > now));
            seen += o.until != ~0ull;
        }
    }
    CHECK(seen > 50000);
}
}  // namespace

int main() {
    by_hand();
    live_bits();
    lifetimes();
    model();
    session();
    asleep();
    half_filled();
    threads();
    if (g_fail) std::printf("%d checks failed\n", g_fail);
    else std::printf("live_table_test ok\n");
    return g_fail ? 1 : 0;
}
