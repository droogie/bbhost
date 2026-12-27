// A list that grows while other threads read it (tests/stable_list_test.cpp).
//
// The plugins' hooks are looked up by the game's threads, each time a hooked function runs, and a plugin may add one at
// any moment - one switched on in the menu does. In a vector the first addition past its room moves every entry, under a
// reader that has just taken its address. Here an entry stays where it was put for as long as the process runs: chunks
// of kChunk entries, kChunks of them at most, never moved and never freed.
//
// An entry is whole before size() counts it, so a reader that asks for one the count holds reads what was put there. The
// additions (and pop) are one thread's at a time: the caller's lock.
#pragma once

#include <atomic>
#include <cstddef>

template <typename T, std::size_t kChunk, std::size_t kChunks>
class StableList {
public:
    // The entry at `i`, or null where there is none. Any thread, no lock.
    const T* at(std::size_t i) const {
        if (i >= n_.load(std::memory_order_acquire)) return nullptr;
        return chunks_[i / kChunk].load(std::memory_order_acquire) + i % kChunk;
    }
    std::size_t size() const { return n_.load(std::memory_order_acquire); }
    // The same entry to change, while nobody else reads it.
    T* own(std::size_t i) { return const_cast<T*>(at(i)); }

    // `v` after the last entry. False when the list is full.
    bool push(const T& v) {
        const std::size_t i = n_.load(std::memory_order_relaxed);
        if (i / kChunk >= kChunks) return false;
        std::atomic<T*>& place = chunks_[i / kChunk];
        T* chunk = place.load(std::memory_order_relaxed);
        if (!chunk) {
            chunk = new T[kChunk]{};  // (kept until the process ends: a reader may hold an entry's address)
            place.store(chunk, std::memory_order_release);
        }
        chunk[i % kChunk] = v;
        n_.store(i + 1, std::memory_order_release);
        return true;
    }

    // The last entry taken back: one no reader has been told of.
    void pop() {
        if (const std::size_t n = n_.load(std::memory_order_relaxed)) n_.store(n - 1, std::memory_order_release);
    }

private:
    std::atomic<T*> chunks_[kChunks] = {};
    std::atomic<std::size_t> n_{0};
};
