// Where the frame's threads run (core/host_clock.h, host_thread_place): the
// decision alone, a function of the CPU's cores, so tests/thread_plan_test.cpp
// drives it without a machine of each kind.
//
// Left to the scheduler, Windows moves the two or three threads that are busy
// all of a frame - the command processor, the game's main loop, the recorder -
// from core to core, and puts other threads of ours on their cores' second
// hardware threads: a logical processor at 100% for a second, then idle, then
// another (Task Manager's graphs), and a frame whose command processor shared
// its core with a GX worker takes a third longer than the one before it. So on
// a CPU with cores to spare each of those threads gets a core of its own - both
// of its hardware threads, the second left idle - and every other thread of the
// process is kept off those cores:
//
//   12 cores or more   the command processor, the recorder, the main loop, the
//                      game's render thread, and a core for each run-commit
//                      worker (three at most);
//   8 to 11            the command processor and the main loop;
//   fewer              nothing: there a core kept for one thread is a core the
//                      rest wait for (a Steam Deck's four, a six-core desktop).
//
// With two last-level caches of four cores or more each (two CCDs: a Ryzen 9,
// a Ryzen AI Max) the threads that feed the GPU take theirs from the cache
// logical processor 0 is in and the game's from the other, and the threads
// without a core of their own prefer their side's free cores. Only the
// fastest cores count (a hybrid CPU's P-cores); its other cores stay in the
// shared pool. The first core - logical processor 0's, where the system's
// interrupts and deferred calls land - is never one a thread is given, and
// neither is a core the process may use only part of (an affinity set on it:
// Process Lasso's "all but CPU 0" left the first core's second hardware thread
// alone, and the command processor, given that as a core of its own, shared
// the system's core - 113 fps where it had made 178).
//
// The run workers' cores are given last, so a plan made again without them
// (`run_workers` false: no run is ever forked here - the run commit off, or
// refused for the configuration, as with GX's upload heap bound in place, the
// default) is the same plan with those cores back in the pools.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace thread_plan {

struct Core {
    std::uint32_t cache = 0;      // its last-level cache
    std::uint32_t speed = 0;      // its efficiency class: the highest are the fast cores
    bool first = false;           // holds logical processor 0 (whether or not the process may use it)
    bool partial = false;         // some of its logical processors are not the process's to use
    std::vector<std::uint32_t> cpus;  // its logical processors (CPU set ids)
};

constexpr int kRunWorkers = 3;
constexpr int kDedicatedMin = 8;  // fast cores under which nothing is placed
constexpr int kFullMin = 12;      // fast cores from which the recorder, the render thread and the run workers get theirs too

using Set = std::vector<std::uint32_t>;  // logical processors; empty: no placement

struct Plan {
    bool on = false;
    bool two_caches = false;
    int fast_cores = 0;
    Set cp, record, main, render, run[kRunWorkers];
    Set feed_pool;   // the GPU-feeding threads without a core of their own (submit, present, labels, the draw pool)
    Set game_pool;   // the game's other threads
    Set shared;      // every thread not placed: all but the cores given away
};

namespace detail {
inline void add(Set& to, const Core& c) { to.insert(to.end(), c.cpus.begin(), c.cpus.end()); }
}  // namespace detail

inline Plan make(const std::vector<Core>& cores, bool run_workers = true) {
    Plan p;
    if (cores.empty()) return p;
    std::uint32_t top = 0;
    for (const Core& c : cores) top = std::max(top, c.speed);
    std::vector<int> fast;  // indices into cores
    for (int i = 0; i < static_cast<int>(cores.size()); ++i) {
        if (cores[static_cast<std::size_t>(i)].speed == top) fast.push_back(i);
    }
    p.fast_cores = static_cast<int>(fast.size());
    if (p.fast_cores < kDedicatedMin) return p;

    // The fast cores by cache: the feed side is the cache of the first core (or of the first fast core), the game's the
    // largest other cache with four cores or more.
    std::uint32_t feed_cache = cores[static_cast<std::size_t>(fast[0])].cache;
    for (int i : fast) {
        if (cores[static_cast<std::size_t>(i)].first) feed_cache = cores[static_cast<std::size_t>(i)].cache;
    }
    const auto count_in = [&](std::uint32_t cache) {
        int n = 0;
        for (int i : fast) n += cores[static_cast<std::size_t>(i)].cache == cache;
        return n;
    };
    std::uint32_t game_cache = feed_cache;
    int game_n = 0;
    for (int i : fast) {
        const std::uint32_t c = cores[static_cast<std::size_t>(i)].cache;
        if (c == feed_cache) continue;
        const int n = count_in(c);
        if (n >= 4 && n > game_n) {
            game_cache = c;
            game_n = n;
        }
    }
    p.two_caches = game_cache != feed_cache && count_in(feed_cache) >= 4;
    if (!p.two_caches) game_cache = feed_cache;

    std::vector<bool> given(cores.size(), false);
    // The next whole fast core of `cache` not yet given and not the first; from the end of the cache when `from_end` (the
    // game's threads on one cache with the feeders: away from them).
    const auto take = [&](std::uint32_t cache, bool from_end) -> const Core* {
        for (std::size_t k = 0; k < fast.size(); ++k) {
            const int i = fast[from_end ? fast.size() - 1 - k : k];
            const Core& c = cores[static_cast<std::size_t>(i)];
            if (c.cache != cache || c.first || c.partial || given[static_cast<std::size_t>(i)]) continue;
            given[static_cast<std::size_t>(i)] = true;
            return &c;
        }
        return nullptr;
    };
    const auto give = [&](Set& to, std::uint32_t cache, bool from_end) {
        if (const Core* c = take(cache, from_end)) detail::add(to, *c);
    };
    const bool game_from_end = !p.two_caches;
    give(p.cp, feed_cache, false);
    give(p.main, game_cache, game_from_end);
    if (p.fast_cores >= kFullMin) {
        give(p.record, feed_cache, false);
        give(p.render, game_cache, game_from_end);
        if (run_workers)
            for (Set& r : p.run) give(r, feed_cache, false);
    }
    if (p.cp.empty() || p.main.empty()) return Plan{};

    for (std::size_t i = 0; i < cores.size(); ++i) {
        if (given[i]) continue;
        const Core& c = cores[i];
        detail::add(p.shared, c);
        if (!p.two_caches) continue;
        if (c.cache == feed_cache) detail::add(p.feed_pool, c);
        if (c.cache == game_cache) detail::add(p.game_pool, c);
    }
    // A side's pool of under two cores is no pool: those threads share everything not given away.
    const auto cores_in = [&](std::uint32_t cache) {
        int n = 0;
        for (std::size_t i = 0; i < cores.size(); ++i) n += !given[i] && cores[i].cache == cache;
        return n;
    };
    if (!p.two_caches || cores_in(feed_cache) < 2) p.feed_pool.clear();
    if (!p.two_caches || cores_in(game_cache) < 2) p.game_pool.clear();
    p.on = true;
    return p;
}

}  // namespace thread_plan
