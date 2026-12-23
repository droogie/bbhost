#pragma once

// A statistic many threads bump on a hot path. One shared atomic bounced its
// cache line between the GX workers on every draw (their contended fetch_adds
// were ~2% of the workers' time); a Tally gives each thread a slot on its own
// line, and a reader sums the slots. Adds wrap, so a gauge may add -1.
//
// A thread's slot is its own, so it adds with a load and a store. A locked add
// waits until every store before it has left the store buffer, and beside a
// draw's copies those are cache misses. The last slot is for the threads past
// the others, which share it with locked adds.
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace tally_detail {
constexpr std::size_t kSlots = 64;
inline std::size_t slot() {
    static std::atomic<std::size_t> next{0};
    thread_local const std::size_t s = [] {
        const std::size_t n = next.fetch_add(1, std::memory_order_relaxed);
        return n < kSlots - 1 ? n : kSlots - 1;
    }();
    return s;
}
}  // namespace tally_detail

template <std::size_t N = 1>
class Tally {
public:
    void add(std::uint64_t n = 1, std::size_t i = 0) {
        const std::size_t s = tally_detail::slot();
        std::atomic<std::uint64_t>& v = slots_[s].v[i];
        if (s != tally_detail::kSlots - 1) [[likely]]
            v.store(v.load(std::memory_order_relaxed) + n, std::memory_order_relaxed);
        else
            v.fetch_add(n, std::memory_order_relaxed);
    }
    std::uint64_t load(std::size_t i = 0) const {
        std::uint64_t sum = 0;
        for (const Slot& s : slots_) sum += s.v[i].load(std::memory_order_relaxed);
        return sum;
    }

private:
    struct alignas(64) Slot {
        std::atomic<std::uint64_t> v[N] = {};
    };
    Slot slots_[tally_detail::kSlots];
};

// A statistic only one thread adds to (the command processor's, mostly), or
// several under one lock: no locked add either.
inline void count_own(std::atomic<std::uint64_t>& c, std::uint64_t n = 1) {
    c.store(c.load(std::memory_order_relaxed) + n, std::memory_order_relaxed);
}
