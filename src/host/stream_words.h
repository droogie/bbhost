#pragma once
// A recorder block's words (host/recorder.cpp Block): the op records appended
// to it, grown and never shrunk. As a std::vector each growth doubled it,
// zeroing the new half, an allocation and a release of the one before each
// time, and the ring's 2,048 blocks grew through the first place's minutes of
// play: on a Steam Deck at 30 fps with the constant buffers' homes settled,
// 0.18 ms of the command processor a flip at Old Yharnam, nearly all of it at
// one place in the C library (a call into the kernel under the allocation),
// none at the places after it. A block now takes a whole block's words and
// room for the op that ends it (`whole`) at its first op - the ring's first
// pass, at the title - and grows after that only for an op longer than its
// room, to twice its size at least. Nothing new is zeroed: only the words
// appended are read, and a block opened again reads none it had before; the
// pages a block never fills are never touched. The records' bytes are the
// same either way (tests/stream_words_test.cpp).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#ifdef STREAM_WORDS_MUTANTS
extern int g_stream_words_mutant;
#define STREAM_WORDS_MUTANT(n) (g_stream_words_mutant == (n))
#else
#define STREAM_WORDS_MUTANT(n) false
#endif

namespace stream_words {

struct Words {
    std::unique_ptr<std::uint64_t[]> w;
    std::size_t cap = 0;
    std::uint64_t growths = 0;  // reallocations made
    std::uint64_t& operator[](std::size_t i) { return w[i]; }
    const std::uint64_t& operator[](std::size_t i) const { return w[i]; }
    std::size_t size() const { return cap; }
    // Room for `need` words, the first `used` kept: at least `whole` - a block's words and room for the op that ends it -
    // and `need` with some room (`slack`); past a first allocation, twice the size at least.
    void reserve(std::size_t used, std::size_t need, std::size_t whole, std::size_t slack) {
        if (need <= cap) return;
        std::size_t n = need + slack;
        if (!STREAM_WORDS_MUTANT(1)) n = std::max(n, whole);
        if (cap) n = std::max(n, cap * 2);
        std::unique_ptr<std::uint64_t[]> nw(new std::uint64_t[n]);  // (not zeroed: only words appended are read)
        if (used && !STREAM_WORDS_MUTANT(2)) std::memcpy(nw.get(), w.get(), (STREAM_WORDS_MUTANT(3) ? used - 1 : used) * sizeof(std::uint64_t));
        w = std::move(nw);
        cap = STREAM_WORDS_MUTANT(4) ? need : n;
        ++growths;
    }
};

}  // namespace stream_words
