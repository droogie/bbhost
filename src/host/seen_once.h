// Things said once: a set of keys any thread may ask and add to, without a lock (tests/seen_once_test.cpp).
//
// A draw the pool records is made beside the submitting thread's, so what a draw notes for the log - this binding said,
// that one not again - is asked by several threads at once. The sets were plain ones, the submitting thread's alone from
// a time before the pool: two threads adding to one can lose it, or walk into memory it has just let go.
//
// `first(key)` is true for exactly one asker of a key and false for every other, whichever threads they are. About kMost
// keys are taken (threads adding at once may pass it by one each), every later one is "not the first": a log line left
// out, never one twice. An asker of a key already there reads one word as a rule.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

template <std::size_t kSlots, std::size_t kMost>
class SeenOnce {
    static_assert(kSlots && (kSlots & (kSlots - 1)) == 0, "a power of two");
    static_assert(kMost * 2 <= kSlots, "at most half full: a key is found, or its place, within a few steps");

public:
    bool first(std::uint64_t key) {
        if (!key) key = ~std::uint64_t{0};  // (0: an empty place)
        const std::size_t at = static_cast<std::size_t>((key * 0x9e3779b97f4a7c15ull) >> 32);
        for (std::size_t k = 0; k < kSlots; ++k) {
            std::atomic<std::uint64_t>& place = places_[(at + k) & (kSlots - 1)];
            std::uint64_t now = place.load(std::memory_order_relaxed);
            if (now == key) return false;
            if (now) continue;
            if (n_.load(std::memory_order_relaxed) >= kMost) return false;
            if (place.compare_exchange_strong(now, key, std::memory_order_relaxed)) {
                n_.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            if (now == key) return false;  // (another thread took the place just now: for this key, or for one before it)
        }
        return false;
    }
    std::size_t size() const { return n_.load(std::memory_order_relaxed); }

private:
    std::atomic<std::uint64_t> places_[kSlots] = {};
    std::atomic<std::size_t> n_{0};
};
