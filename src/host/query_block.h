// The game's occlusion query block, as the depth blocks (DBs) of its GPU write
// it: eight {begin, end} pairs of 64-bit words, one pair a DB. A dump makes
// each DB store its running count of the samples that passed, bit 63 set, into
// its begin word (a dump at the block) or its end word (at the block + 8); the
// sum of end - begin over the DBs is how many samples passed in between. The
// game clears the block and reads it as not ready until all sixteen words are
// valid (GX's GetData, 0x256a2f0).
//
// The renderer keeps one running total T for them all (occlusion.cpp) and
// splits it over the DBs here.
#pragma once

#include <cstdint>

namespace query_block {

inline constexpr std::uint32_t kPipes = 8;  // DBs on a base PS4 (16 on a Neo, which this is not)
inline constexpr std::uint64_t kValid = 1ull << 63;
inline constexpr std::uint64_t kBytes = 16 * kPipes;                // the block
inline constexpr std::uint64_t kDumpBytes = 16 * (kPipes - 1) + 8;  // what one dump writes, from its address

// DB k's word for a running total of `total` samples: the eight add up to it.
inline std::uint64_t word(std::uint64_t total, std::uint32_t k) { return (total / kPipes + (k < total % kPipes ? 1 : 0)) | kValid; }

// A dump of `total` at `w`. With `clear_ends` (a query's begin) the block's end
// words go to 0 first, so an older query's end never pairs with this begin.
// Each word is stored whole, in this order, for a reader on another thread.
inline void store(std::uint64_t* w, std::uint64_t total, bool clear_ends) {
    if (clear_ends) {
        for (std::uint32_t k = 0; k < kPipes; ++k) __atomic_store_n(&w[2 * k + 1], std::uint64_t{0}, __ATOMIC_RELEASE);
    }
    for (std::uint32_t k = 0; k < kPipes; ++k) __atomic_store_n(&w[2 * k], word(total, k), __ATOMIC_RELEASE);
}

// The samples between a block's begin and end; false while a word is not valid.
inline bool samples(const std::uint64_t* block, std::uint64_t* out) {
    std::uint64_t sum = 0;
    for (std::uint32_t k = 0; k < kPipes; ++k) {
        const std::uint64_t b = __atomic_load_n(&block[2 * k], __ATOMIC_ACQUIRE), e = __atomic_load_n(&block[2 * k + 1], __ATOMIC_ACQUIRE);
        if (!(b & kValid) || !(e & kValid)) return false;
        sum += (e & ~kValid) - (b & ~kValid);
    }
    *out = sum;
    return true;
}

}  // namespace query_block
