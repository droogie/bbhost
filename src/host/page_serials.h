// GPU writes by guest page (host/buffer_shadow.cpp): page number -> the newest
// recording a GPU write to it went into, for the question "is a GPU write to
// this memory still to land?".
//
// One writer - the renderer, under its lock - and readers on any thread: a
// draw pool's thread (host/gxvk_lists.h) asks it of its draw's indices
// (draw_last_vertex) while the command processor notes the next write. A
// reader waits for nothing and never meets the table half made: a slot's key
// is stored after its serial, and a rebuild fills another table and publishes
// it whole, with nothing a reader may still hold given back. (Before, it
// emptied and allocated the one table in place, and a reader in those
// microseconds read freed memory, or none: found by ThreadSanitizer,
// 2026-12-23, there since the pool copies vertex data.) A reader that meets a
// rebuild asks again; a write noted beside it is seen or not, as if it had
// asked just before.
//
// Flat: open addressing, one probe as a rule. It is asked at every constant
// buffer a draw binds (~3,400 a frame), and the std::map of lines and the node
// map of pages it replaced cost the command processor 0.6 ms a frame. Rebuilt
// with only the writes still to land when it is half full. In front of the
// table, a filter of the 2 MiB regions its writes lie in: a bit of 4,096 (a
// hash of the region, 512 bytes that stay in the L1 cache) set as a write is
// noted, and at a rebuild the kept ones' alone - so a clear bit says no write
// in the table lies there and the table is not probed. Constant buffers lie
// where GPU writes do not (GX's upload heap) and are asked about at every
// binding - ~10,400 a frame at the Nightmare of Mensis on a Steam Deck, where
// the probes were among the command processor's cache misses.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

#ifdef PAGE_SERIALS_TEST
// The test's: a deliberate fault (tests/page_serials_test.cpp), and a call at each of the places below.
extern int g_page_serials_mutant;
extern void (*g_page_serials_at)(int);
#define PAGE_SERIALS_MUTANT(n) (g_page_serials_mutant == (n))
#define PAGE_SERIALS_AT(where)                              \
    do {                                                    \
        if (g_page_serials_at) g_page_serials_at(where);    \
    } while (0)
#else
#define PAGE_SERIALS_MUTANT(n) false
#define PAGE_SERIALS_AT(where) ((void)0)
#endif

namespace page_serials {

enum At : int {
    kAtRead,    // a reader has taken its table and not looked in it yet
    kAtFound,   // a reader has found its page's slot, or an empty one in its place
    kAtRefill,  // a rebuild has emptied the table it fills
    kAtNote,    // a page's slot is half written
};

class PageSerials {
public:
    // `region_shift`: the filter's regions, in pages (a power of two of them); `filter` off: every question probes.
    explicit PageSerials(unsigned region_shift, bool filter = true) : region_shift_(region_shift), filter_on_(filter) {
        now_.store(new Table(kFirstBits), std::memory_order_relaxed);
    }
    PageSerials(const PageSerials&) = delete;
    PageSerials& operator=(const PageSerials&) = delete;

    // The writer's. A GPU write to `page` recorded into recording `serial`; `completed` submissions have run (a write of
    // an earlier one has landed).
    void note(std::uint64_t page, std::uint64_t serial, std::uint64_t completed) {
        Table* t = now_.load(std::memory_order_relaxed);
        if ((used_ + 1) * 2 > t->mask + 1) t = rebuild(completed);
        Slot& s = t->slots[find(*t, page + 1)];
        if (!s.key.load(std::memory_order_relaxed)) {
            // (its serial first: a reader that finds the key finds the write)
            if (PAGE_SERIALS_MUTANT(4)) s.key.store(page + 1, std::memory_order_release);  // (4: the key first)
            PAGE_SERIALS_AT(kAtNote);
            s.serial.store(serial, std::memory_order_release);
            s.key.store(page + 1, std::memory_order_release);
            ++used_;
        } else if (serial > s.serial.load(std::memory_order_relaxed)) {
            s.serial.store(serial, std::memory_order_release);
        }
        mark(page);
    }

    // Any thread's. Whether a write to `page` recorded in recording `completed` or later is known: one still to land.
    bool pending(std::uint64_t page, std::uint64_t completed) const {
        if (filter_on_ && !maybe(page)) return false;
        const std::uint64_t s = latest_plus_one(page);
        return s > completed;
    }
    // The newest recording a GPU write to the page was made in (0: none known).
    std::uint64_t latest(std::uint64_t page) const {
        const std::uint64_t s = latest_plus_one(page);
        return s ? s - 1 : 0;
    }

    // The writer's: the newest serial a rebuild let go of (landed writes leave the table) - latest() cannot answer for a
    // recording at or before it - and the rebuilds made.
    std::uint64_t dropped() const { return dropped_; }
    std::uint64_t rebuilds() const { return rebuilds_; }

private:
    static constexpr unsigned kFirstBits = 10;
    struct Slot {
        std::atomic<std::uint64_t> key{0}, serial{0};  // the page + 1 (0: an empty slot)
    };
    struct Table {  // (never deleted, at exit neither: a reader may be in it)
        explicit Table(unsigned b) : bits(b), mask((std::size_t{1} << b) - 1), slots(new Slot[std::size_t{1} << b]) {}
        const unsigned bits;
        const std::size_t mask;
        Slot* const slots;
    };

    // The page's newest recording + 1, 0 when it has none. Asked again when a rebuild came between: the table read may
    // be the next one filled.
    std::uint64_t latest_plus_one(std::uint64_t page) const {
        for (;;) {
            const std::uint64_t epoch = epoch_.load(std::memory_order_acquire);
            const Table& t = *now_.load(std::memory_order_acquire);
            PAGE_SERIALS_AT(kAtRead);
            const Slot& s = t.slots[find(t, page + 1)];
            PAGE_SERIALS_AT(kAtFound);
            // (its own key: an empty slot found may have been filled for another page since)
            const std::uint64_t k = s.key.load(std::memory_order_acquire);
            const std::uint64_t r = k == page + 1 || (k && PAGE_SERIALS_MUTANT(5)) ? s.serial.load(std::memory_order_acquire) + 1 : 0;
            if (epoch_.load(std::memory_order_acquire) == epoch || PAGE_SERIALS_MUTANT(1)) return r;  // (1: never asks again)
        }
    }

    // The slot of `key`, or the empty one it would take. (At most half the slots of a table are ever filled, the one
    // being refilled too: a probe ends.)
    static std::size_t find(const Table& t, std::uint64_t key) {
        std::size_t i = static_cast<std::size_t>((key * 0x9e3779b97f4a7c15ull) >> (64 - t.bits));
        for (;;) {
            const std::uint64_t k = t.slots[i].key.load(std::memory_order_acquire);
            if (!k || k == key) return i;
            i = (i + 1) & t.mask;
        }
    }

    // The writes still to land put in the spare table, and that one made the readers'. The table left stays as it is
    // until the rebuild after - a reader still in it by then sees that the epoch has moved, as every store into it is
    // released after that - and is never freed: one grown past keeps its memory (16 KiB, and twice as much at each
    // step: a few in a run at most).
    Table* rebuild(std::uint64_t completed) {
        Table* const old = now_.load(std::memory_order_relaxed);
        std::size_t keep = 0;
        for (std::size_t i = 0; i <= old->mask; ++i) {
            keep += old->slots[i].key.load(std::memory_order_relaxed) && old->slots[i].serial.load(std::memory_order_relaxed) >= completed;
        }
        unsigned bits = old->bits;
        while ((keep + 1) * 4 > (std::size_t{1} << bits)) ++bits;
        Table* const next = spare_ && spare_->bits == bits ? spare_ : new Table(bits);
        if (PAGE_SERIALS_MUTANT(2)) now_.store(next, std::memory_order_release);  // (2: the readers' before it is filled)
        for (std::size_t i = 0; i <= next->mask; ++i) next->slots[i].key.store(0, std::memory_order_release);
        PAGE_SERIALS_AT(kAtRefill);
        std::uint64_t words[kFilterWords] = {};
        used_ = 0;
        for (std::size_t i = 0; i <= old->mask; ++i) {
            const std::uint64_t key = old->slots[i].key.load(std::memory_order_relaxed), serial = old->slots[i].serial.load(std::memory_order_relaxed);
            if (!key) continue;
            if (serial < completed) {
                dropped_ = std::max(dropped_, serial);
                continue;
            }
            Slot& s = next->slots[find(*next, key)];
            s.serial.store(serial, std::memory_order_release);
            s.key.store(key, std::memory_order_release);
            ++used_;
            const unsigned b = filter_bit(key - 1);
            words[b >> 6] |= std::uint64_t{1} << (b & 63);
        }
        now_.store(next, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_acq_rel);
        // (Word by word: each held the kept writes' bits before and holds them after - no reader is told "none" of one.)
        for (std::size_t i = 0; i < kFilterWords; ++i) filter_[i].store(PAGE_SERIALS_MUTANT(3) ? 0 : words[i], std::memory_order_release);
        spare_ = old;
        ++rebuilds_;
        return next;
    }

    static constexpr std::size_t kFilterWords = 64;
    unsigned filter_bit(std::uint64_t page) const {
        return static_cast<unsigned>(((page >> region_shift_) * 0x9e3779b97f4a7c15ull) >> 52);
    }
    void mark(std::uint64_t page) {
        const unsigned b = filter_bit(page);
        std::atomic<std::uint64_t>& w = filter_[b >> 6];
        const std::uint64_t bit = std::uint64_t{1} << (b & 63), had = w.load(std::memory_order_relaxed);
        if (!(had & bit)) w.store(had | bit, std::memory_order_release);  // (one writer: no locked add)
    }
    bool maybe(std::uint64_t page) const {
        const unsigned b = filter_bit(page);
        return (filter_[b >> 6].load(std::memory_order_acquire) >> (b & 63)) & 1;
    }

    alignas(64) std::atomic<std::uint64_t> filter_[kFilterWords] = {};
    const unsigned region_shift_;
    const bool filter_on_;
    std::atomic<Table*> now_{nullptr};
    std::atomic<std::uint64_t> epoch_{0};  // the rebuilds published
    // The writer's own, off the readers' cache lines.
    alignas(64) Table* spare_ = nullptr;  // the table before now_'s
    std::size_t used_ = 0;                // now_'s slots filled
    std::uint64_t dropped_ = 0, rebuilds_ = 0;
};

}  // namespace page_serials
