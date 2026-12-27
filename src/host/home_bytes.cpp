// What a constant buffer's home holds, for the CPU to read (home_bytes.h).
#include "host/home_bytes.h"

#include <algorithm>
#include <cstring>
#include <vector>

namespace home_bytes {

namespace {

using Word = std::atomic<std::uint32_t>;

constexpr std::uint32_t kStep = 64;  // dwords: the words' memory comes in steps of so many
std::vector<Word*> g_free[kMost / 4 / kStep];  // the writer's

struct Tally {
    std::atomic<std::uint64_t> changes{0}, taken{0}, taken_bytes{0}, reads{0}, unknown{0}, kept_bytes{0};
};
Tally g_n;
void count(std::atomic<std::uint64_t>& n, std::uint64_t by = 1) { n.fetch_add(by, std::memory_order_relaxed); }

// The words' memory for `dwords`, another home's old one where there is one.
Word* take(std::uint32_t dwords, std::uint32_t& room) {
    const std::uint32_t c = (dwords - 1) / kStep;
    room = (c + 1) * kStep;
    if (!g_free[c].empty()) {
        Word* const w = g_free[c].back();
        g_free[c].pop_back();
        return w;
    }
    count(g_n.kept_bytes, std::uint64_t{room} * 4);
    return new Word[room]();
}
void give(Word* w, std::uint32_t room) {
    if (w) g_free[room / kStep - 1].push_back(w);
}

// The number odd: from here to the next even one a reader's words are not one change's. (The words are written with release
// and read with acquire: who has read one written now sees the number moved.)
std::uint32_t open(Kept& k) {
    const std::uint32_t n = k.number.load(std::memory_order_relaxed);
    k.number.store(n + 1, std::memory_order_relaxed);
    return n;
}
void close(Kept& k, std::uint32_t n) { k.number.store(n + 2, std::memory_order_release); }

}  // namespace

void start(Kept& k) {
    const std::uint32_t n = open(k);
    k.dwords.store(0, std::memory_order_release);
    give(k.words.load(std::memory_order_relaxed), k.room);
    k.words.store(nullptr, std::memory_order_release);
    k.room = 0;
    k.changes = 0;
    k.flip = 0;
    k.wanted.store(false, std::memory_order_relaxed);
    k.lost.store(false, std::memory_order_release);
    close(k, n);
}

void change(Kept& k, std::uint32_t size, std::uint32_t at, const void* from, std::uint32_t bytes, std::uint64_t flip) {
    count(g_n.changes);
    const bool first = k.changes < kFirst, pause = flip - k.flip >= kPause;
    ++k.changes;
    k.flip = flip;
    const std::uint32_t n = open(k);
    const std::uint32_t whole = size / 4, d = at / 4, dwords = bytes / 4;
    const bool all = !at && dwords >= whole;
    bool take_it = from && size <= kMost && !((at | bytes) & 3) && d + dwords <= whole &&
                   (first || pause || k.wanted.load(std::memory_order_relaxed)) && !k.lost.load(std::memory_order_relaxed);
    if (take_it && !all && k.dwords.load(std::memory_order_relaxed) != whole) take_it = false;  // (a part of what is not known)
    if (take_it) {
        Word* w = k.words.load(std::memory_order_relaxed);
        if (k.room < whole) {
            give(w, k.room);
            w = take(whole, k.room);
            k.words.store(w, std::memory_order_release);
        }
        const auto* b = static_cast<const unsigned char*>(from);
        for (std::uint32_t i = 0; i < dwords; ++i) {
            std::uint32_t v;
            std::memcpy(&v, b + std::size_t{i} * 4, 4);
            w[d + i].store(v, std::memory_order_release);
        }
        count(g_n.taken);
        count(g_n.taken_bytes, bytes);
    }
    k.dwords.store(take_it ? whole : 0, std::memory_order_release);
    close(k, n);
}

void lose(Kept& k) { k.lost.store(true, std::memory_order_release); }

std::uint32_t read(Kept& k, std::uint32_t at, std::uint32_t dwords, std::uint32_t* to, std::uint32_t* number) {
    if (!k.wanted.load(std::memory_order_relaxed)) k.wanted.store(true, std::memory_order_relaxed);
    const std::uint32_t n = k.number.load(std::memory_order_acquire);
    const std::uint32_t have = k.dwords.load(std::memory_order_acquire);
    const Word* const w = k.words.load(std::memory_order_acquire);
    std::uint32_t got = (n & 1) || !w || at >= have || k.lost.load(std::memory_order_acquire) ? 0 : std::min(dwords, have - at);
    for (std::uint32_t i = 0; i < got; ++i) to[i] = w[at + i].load(std::memory_order_acquire);
    if (k.number.load(std::memory_order_relaxed) != n) got = 0;  // (another change since: `have` and `w` may be of two)
    count(got ? g_n.reads : g_n.unknown);
    *number = n;
    return got;
}

bool holds(const Kept& k, std::uint32_t number) {
    return k.number.load(std::memory_order_acquire) == number && !k.lost.load(std::memory_order_acquire);
}

Counts counts() {
    const auto of = [](const std::atomic<std::uint64_t>& a) { return a.load(std::memory_order_relaxed); };
    Counts c;
    c.changes = of(g_n.changes);
    c.taken = of(g_n.taken);
    c.taken_bytes = of(g_n.taken_bytes);
    c.reads = of(g_n.reads);
    c.unknown = of(g_n.unknown);
    c.kept_bytes = of(g_n.kept_bytes);
    return c;
}

}  // namespace home_bytes
