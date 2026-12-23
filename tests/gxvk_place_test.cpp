// Where a kept GX buffer's bytes lie, given to its entry and taken from it
// (host/gxvk_table.h place, let_go, let_go_idle) beside the pool's draws
// that read it (host/cache_rw.h) and the threads that retire it: played with
// the real entries and the real lock against a command processor that
// copies, places, drops idle copies and takes retired ones back, pool
// threads that commit draws some flips ahead of their splice, and a game
// that ends its buffers at any moment. No draw may name a range that is not
// filled, nor one another buffer was given before the draw was spliced.
#include "host/cache_rw.h"
#include "host/gxvk_table.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

std::atomic<int> g_fail{0};
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c) && g_fail.fetch_add(1) < 8) {                            \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
        }                                                                 \
    } while (0)

using namespace gxvk;

void test_steps() {
    BufferEntry e;
    e.word = (3u << 8) | kEntryMade;
    CHECK(!place(e, 4, {1, 2, 3}) && !e.vk_buffer && e.block == kNoBlock);  // another generation
    CHECK(place(e, 3, {1, 2, 3}) && entry_state(e.word) == kEntryPlaced && e.vk_buffer == 1 && e.vk_offset == 2 && e.block == 3);
    CHECK(!place(e, 3, {5, 6, 7}) && e.vk_buffer == 1);  // placed already
    e.last_flip = 100;
    Place was;
    CHECK(!let_go_idle(e, 3, 99, was) && e.vk_buffer == 1);  // bound since
    CHECK(let_go_idle(e, 3, 100, was) && was.vk_buffer == 1 && was.vk_offset == 2 && was.block == 3);
    CHECK(entry_state(e.word) == kEntryMade && !e.vk_buffer && !e.vk_offset && e.block == kNoBlock);
    e.word = (3u << 8) | kEntryRetired;
    CHECK(!place(e, 3, {1, 2, 3}) && !e.vk_buffer);  // retired meanwhile: it shows no place
    CHECK(!let_go_idle(e, 3, 100, was));
    e.vk_buffer = 9, e.vk_offset = 8, e.block = kInPlaceBlock;
    was = let_go(e);
    CHECK(was.vk_buffer == 9 && was.vk_offset == 8 && was.block == kInPlaceBlock && !e.vk_buffer && e.block == kNoBlock);
}

constexpr std::size_t kEntries = 8, kRanges = 64;
constexpr std::uint64_t kCommitAge = 4, kEndFlips = 8, kIdle = 6;
constexpr std::uint64_t kDrawnAfter = 2;  // the flips after a buffer's end in which draws recorded before it still come

// A range of the pool: which filling of it this is, odd while it is being filled.
struct Range {
    std::atomic<std::uint64_t> filling{0};
};
struct Commit {
    std::uint64_t range = 0, filling = 0, flip = 0;
};

struct World {
    BufferEntry entries[kEntries];
    std::atomic<std::uint64_t> ended_at[kEntries] = {};
    Range ranges[kRanges];
    std::atomic<std::uint64_t> flip{1000};
    std::atomic<bool> stop{false};
    std::mutex mu;
    std::deque<Commit> commits;  // under mu
    std::atomic<std::uint64_t> bound{0}, bound_ended{0};

    // A pool thread's draw of entry `k`: the place it finds (gxvk_vk.cpp gxvk_resolve_locked), committed.
    void draw(std::size_t k) {
        Commit c;
        {
            const cache_rw::Read cr;
            BufferEntry& e = entries[k];
            const std::uint32_t st = entry_state(e.word.load(std::memory_order_acquire));
            const bool ended = st == kEntryRetired && retired_by_end(e.retired_why.load(std::memory_order_relaxed)) && e.vk_buffer;
            if (st != kEntryPlaced && !ended) return;
            const std::uint64_t now = flip.load();
            if (ended && now > ended_at[k].load() + kDrawnAfter) return;
            if (e.last_flip.load(std::memory_order_relaxed) != now) e.last_flip.store(static_cast<std::uint32_t>(now), std::memory_order_relaxed);
            CHECK(e.vk_buffer == 77 && e.block == 0 && e.vk_offset < kRanges);
            if (e.vk_buffer != 77 || e.vk_offset >= kRanges) return;
            c = {e.vk_offset, ranges[e.vk_offset].filling.load(), now};
            CHECK((c.filling & 1) == 0);  // filled
            bound.fetch_add(1, std::memory_order_relaxed);
            if (ended) bound_ended.fetch_add(1, std::memory_order_relaxed);
        }
        const std::lock_guard<std::mutex> lk(mu);
        commits.push_back(c);
    }
    // The game ends a buffer: retired whatever the command processor does with it just then.
    void end(std::size_t k) {
        BufferEntry& e = entries[k];
        std::uint32_t w = e.word.load(std::memory_order_acquire);
        for (;;) {
            const std::uint32_t st = entry_state(w);
            if (st != kEntryMade && st != kEntryPlaced) return;
            e.retired_why.store(kRetireGone, std::memory_order_relaxed);
            ended_at[k].store(flip.load());
            if (e.word.compare_exchange_weak(w, (entry_gen(w) << 8) | kEntryRetired, std::memory_order_acq_rel)) return;
        }
    }
};

std::uint64_t g_placed = 0, g_filling = 0, g_idled = 0, g_spliced = 0, g_after_end = 0;

void play(std::uint32_t seed) {
    World w;
    std::mt19937 rng(seed);
    const auto roll = [&](std::uint32_t n) { return rng() % n; };
    for (auto& e : w.entries) e.word = kEntryMade;
    std::vector<std::thread> threads;
    for (int t = 0; t < 3; ++t) {
        threads.emplace_back([&w, seed, t] {
            std::mt19937 r(seed * 31 + static_cast<std::uint32_t>(t));
            while (!w.stop.load(std::memory_order_relaxed)) w.draw(r() % kEntries);
        });
    }
    threads.emplace_back([&w, seed] {
        std::mt19937 r(seed * 37 + 5);
        while (!w.stop.load(std::memory_order_relaxed)) {
            w.end(r() % kEntries);
            for (std::uint32_t k = r() % 3000; k; --k) std::atomic_signal_fence(std::memory_order_seq_cst);
        }
    });

    // The command processor's.
    std::deque<std::uint64_t> free_ranges;
    for (std::uint64_t k = 0; k < kRanges; ++k) free_ranges.push_back(k);
    struct Ending {
        std::size_t entry = kEntries;
        std::uint64_t flip = 0;
    };
    std::vector<Ending> ending;
    std::uint64_t placed = 0, retired_filling = 0, idled = 0, spliced = 0, taken_back = 0;
    // (a range given back is free at once: the recording that filled it has run)
    const auto give_back = [&](const Place& p) {
        if (p.block >= 0) free_ranges.push_front(p.vk_offset);
    };
    // Until each of the cases it is there for has happened often enough, or for a second: how often is the threads' doing.
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    for (std::uint32_t step = 0; g_fail.load() < 8; ++step) {
        if ((step & 1023) == 0 && ((placed > 1000 && retired_filling > 200 && idled > 50 && w.bound_ended.load() > 500 && spliced > 2000) ||
                                   std::chrono::steady_clock::now() > until)) {
            break;
        }
        const std::size_t k = roll(kEntries);
        BufferEntry& e = w.entries[k];
        const std::uint32_t word = e.word.load(std::memory_order_acquire), gen = entry_gen(word);
        if (entry_state(word) == kEntryMade && !free_ranges.empty()) {
            const std::uint64_t r = free_ranges.front();
            free_ranges.pop_front();
            const Place at{77, r, 0};
            w.ranges[r].filling.fetch_add(1);  // being filled: whoever names the filling before it is too late
            for (std::uint32_t n = roll(60); n; --n) std::atomic_signal_fence(std::memory_order_seq_cst);
            w.ranges[r].filling.fetch_add(1);
            e.last_flip.store(static_cast<std::uint32_t>(w.flip.load()), std::memory_order_relaxed);
            if (place(e, gen, at)) {
                ++placed;
            } else {
                give_back(at);
                ++retired_filling;
            }
        } else if (entry_state(word) == kEntryPlaced && roll(4) == 0) {
            const std::uint32_t last = e.last_flip.load(std::memory_order_relaxed);
            for (std::uint32_t n = roll(40); n; --n) std::atomic_signal_fence(std::memory_order_seq_cst);
            Place was;
            if (w.flip.load() - last >= kIdle && let_go_idle(e, gen, last, was)) give_back(was), ++idled;
        } else if (entry_state(word) == kEntryRetired) {
            bool waits = false;
            for (const Ending& n : ending) waits |= n.entry == k;
            if (!waits) {
                if (e.vk_buffer) {
                    ending.push_back({k, w.flip.load() + kEndFlips});
                } else {
                    const cache_rw::Write cw(cache_rw::kBuffers);
                    e.word.store((((gen + 1) & 0xff) << 8) | kEntryMade, std::memory_order_release);  // another buffer's
                }
            }
        }
        for (std::size_t n = 0; n < ending.size();) {
            if (ending[n].flip > w.flip.load()) {
                ++n;
                continue;
            }
            BufferEntry& x = w.entries[ending[n].entry];
            const cache_rw::Write cw(cache_rw::kBuffers);
            give_back(let_go(x));
            x.word.store((((entry_gen(x.word.load()) + 1) & 0xff) << 8) | kEntryMade, std::memory_order_release);
            ending.erase(ending.begin() + static_cast<std::ptrdiff_t>(n));
            ++taken_back;
        }
        if (roll(6) == 0) {  // the splices up to here: a commit too old is drawn in order instead
            std::deque<Commit> now;
            {
                const std::lock_guard<std::mutex> lk(w.mu);
                now.swap(w.commits);
            }
            for (const Commit& c : now) {
                if (c.flip + kCommitAge < w.flip.load()) continue;
                CHECK(w.ranges[c.range].filling.load() == c.filling);  // still the bytes it was committed with
                ++spliced;
            }
        }
        // (the flip moves with every commit up to it in the queue: a commit waits kCommitAge flips at most)
        if (roll(3) == 0) w.flip.fetch_add(1);
    }
    w.stop = true;
    for (auto& t : threads) t.join();
    g_placed += placed, g_filling += retired_filling, g_idled += idled, g_spliced += spliced, g_after_end += w.bound_ended.load();
    static bool said = false;
    if (!said) {
        said = true;
        std::printf("  a round: %llu placed, %llu retired while filled, %llu idle ones dropped, %llu taken back; %llu draws bound one, %llu of them ended; %llu spliced\n",
                    static_cast<unsigned long long>(placed), static_cast<unsigned long long>(retired_filling), static_cast<unsigned long long>(idled),
                    static_cast<unsigned long long>(taken_back), static_cast<unsigned long long>(w.bound.load()),
                    static_cast<unsigned long long>(w.bound_ended.load()), static_cast<unsigned long long>(spliced));
    }
}

}  // namespace

int main() {
    test_steps();
    cache_rw::g_readers = true;
    for (std::uint32_t s = 1; s <= 8 && !g_fail; ++s) play(s);
    if (!g_fail) CHECK(g_placed > 100 && g_filling > 10 && g_idled > 5 && g_spliced > 100 && g_after_end > 20);
    if (g_fail) {
        std::printf("gxvk_place_test: %d failure(s)\n", g_fail.load());
        return 1;
    }
    std::printf("gxvk_place_test: ok\n");
    return 0;
}
