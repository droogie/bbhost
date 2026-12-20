// Stage 4b.3c (host/gxvk_homes.h): the command processor's index of the live
// homes by their buffers' memory, with a page filter in front of it - the part
// of the homes that needs no GPU (tests/gxvk_homes_test.cpp).
//
// Every lookup by address of a range a home may hold - a dispatch's constant
// buffer, a copy's source or destination, a device address, the CPU copies
// refused over a home's stale guest bytes - asks it, and nearly all meet no
// home: the filter keeps a count per 4 KiB page (2^20 counters, by a hash of
// the page) of the indexed homes touching it, so a miss reads a counter a page
// and never the map. A collision only sends a lookup to the map; a count that
// saturates stays saturated (the map answers that page from then on).
//
// The map and the filter change in place, so only the thread that changes them
// reads them: the command processor, under the renderer's lock (and a thread
// holding that lock, or a run part's draw while the command processor holds it
// at the fork). The pool's threads (stage 4b.1b's list-mode draws,
// host/gxvk_lists.h) look homes up beside it without that lock, and read
// another view the index keeps for them (read_meets): the homes touching each
// 4 KiB page as an immutable list, published by an atomic pointer. An insert
// or an erase publishes a new list for each page it touches and retires the
// one it replaces, which is freed once no reader can hold it: each reader's
// slot holds the epoch it entered at (0 outside), and a list retired at an
// epoch is freed when no slot holds that epoch or an older one. The writer
// brackets a run of changes (Batch: the events the command processor drains
// at once) with a sequence count, odd while it runs, so a reader's answer is
// the index as one run left it - never the middle of one - or "unsure" (a run
// under way through all its spins, runs between its looks through all its
// tries, a range of 64 pages or more, no slot left), which the pool's draw
// takes as a reason to be drawn in order. Until
// 2026-11-13 the pool's threads read the map and the filter themselves while
// the command processor and the texture-ahead thread inserted into them: under
// ThreadSanitizer, through a fast-loading stress, a pool thread's lookup read
// the filter's bounds as an insert wrote them, and a std::map read while
// another thread rebalances or frees its nodes can follow a freed node.
//
// The writer answers its own lookups (meets, may_meet) from the same lists,
// with a bit per page beside them - set while the page's list holds a home,
// exact - and a summary bit per word of 64 pages: a range no home touches
// costs a load per 64 pages (one per 16 MiB past an empty word), and a range
// a home touches costs the lists of its pages that hold one, never the map's
// walk. With the homes bound, a vertex record a draw takes by address asks
// about five times a draw whether its range meets a home, and nearly always
// none does: GX's heaps hold its ~70,000 constant buffers beside its vertex
// buffers, so the hashed page filter's walk (up to 63 pages of a 2 MiB table)
// or the 1 MiB regions' count (region_empty) left a Steam Deck's command
// processor about 1 ms a flip over today's path. The map answers what the
// lists do not reach (a range or a home past kTopVa).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <vector>

namespace gxvk_homes {

class HomeIndex {
public:
    struct Hit {
        std::uint32_t index = 0;
        std::uint64_t memory = 0;
        std::uint32_t bytes = 0;
    };

    HomeIndex() = default;
    HomeIndex(const HomeIndex&) = delete;
    HomeIndex& operator=(const HomeIndex&) = delete;
    ~HomeIndex() {
        for (std::atomic<Leaf*>& t : top_) {
            Leaf* const leaf = t.load(std::memory_order_relaxed);
            if (!leaf) continue;
            for (std::atomic<const List*>& p : leaf->page) std::free(const_cast<List*>(p.load(std::memory_order_relaxed)));
            delete leaf;
        }
        for (const Retired& r : retired_) std::free(const_cast<List*>(r.list));
    }

    // ---- The writer's (the command processor's, under the renderer's lock) ----

    // A run of inserts and erases a reader sees whole or not at all (nested:
    // the outermost one counts). Its end frees the retired lists no reader can
    // hold any more.
    class Batch {
    public:
        explicit Batch(HomeIndex& ix) : ix_(ix) {
            if (ix_.depth_++ == 0) {
                ix_.seq_.store(ix_.seq_.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);  // odd: under way
                std::atomic_thread_fence(std::memory_order_release);
            }
        }
        ~Batch() {
            if (--ix_.depth_ == 0) {
                ix_.seq_.store(ix_.seq_.load(std::memory_order_relaxed) + 1, std::memory_order_release);
                ix_.reclaim();
            }
        }
        Batch(const Batch&) = delete;
        Batch& operator=(const Batch&) = delete;

    private:
        HomeIndex& ix_;
    };

    // Home `index` holds [memory, memory + bytes): whatever the index held at
    // that memory before is the caller's to have ended first.
    void insert(std::uint32_t index, std::uint64_t memory, std::uint32_t bytes) {
        const Batch batch(*this);
        if (!filter_) filter_.reset(new std::uint16_t[kSlots]());
        auto [it, fresh] = map_.emplace(memory, Value{index, bytes});
        if (!fresh) {
            count(it->first, it->second.bytes, -1);
            pages_remove(it->second.index, it->first, it->second.bytes);
            unpublished_ -= !published(it->first, it->second.bytes);
            it->second = Value{index, bytes};
        }
        count(memory, bytes, 1);
        pages_add(index, memory, bytes);
        unpublished_ += !published(memory, bytes);
        lo_ = std::min(lo_, memory);
        hi_ = std::max(hi_, memory + bytes);
        ++version_;
    }
    // Home `index` out of the index, if it is there at `memory`.
    bool erase(std::uint32_t index, std::uint64_t memory) {
        const auto it = map_.find(memory);
        if (it == map_.end() || it->second.index != index) return false;
        const Batch batch(*this);
        count(memory, it->second.bytes, -1);
        pages_remove(index, memory, it->second.bytes);
        unpublished_ -= !published(memory, it->second.bytes);
        map_.erase(it);
        ++version_;
        return true;
    }
    // Whether the pages' bits and lists answer for [va, va + bytes) (bytes > 0) exactly: every home lies in their reach,
    // and so does the range (kTopVa). Else the filter and the map do.
    bool exact(std::uint64_t va, std::uint64_t bytes) const { return !unpublished_ && va + bytes > va && va + bytes <= kTopVa; }
    // Whether [va, va + bytes) may meet a home: false only where none does (where exact(), true only where a home touches
    // one of its pages).
    bool may_meet(std::uint64_t va, std::uint64_t bytes) const {
        if (!filter_ || !bytes || va >= hi_ || va + bytes <= lo_) return false;
        if (exact(va, bytes)) return next_page(va >> kPageBits, (va + bytes - 1) >> kPageBits) != kNoPage;
        const std::uint64_t first = va >> 12, last = (va + bytes - 1) >> 12;
        if (last - first >= 64) return true;  // a long range: the map answers it
        for (std::uint64_t p = first; p <= last; ++p) {
            if (filter_[slot(p)]) return true;
        }
        return false;
    }
    // The home meeting [va, va + bytes): the one at or below va whose range
    // reaches past va, else the first starting inside the range.
    bool meets(std::uint64_t va, std::uint64_t bytes, Hit* out) const {
        if (!filter_ || !bytes || va >= hi_ || va + bytes <= lo_) return false;
        if (exact(va, bytes)) return own_meets(va, bytes, out);
        if (!may_meet(va, bytes)) return false;
        auto it = map_.upper_bound(va);
        if (it != map_.begin()) {
            const auto p = std::prev(it);
            if (va < p->first + p->second.bytes) {
                if (out) *out = Hit{p->second.index, p->first, p->second.bytes};
                return true;
            }
        }
        if (it != map_.end() && it->first < va + bytes) {
            if (out) *out = Hit{it->second.index, it->first, it->second.bytes};
            return true;
        }
        return false;
    }
    // [va, va + bytes) inside one home.
    bool holding(std::uint64_t va, std::uint64_t bytes, Hit* out) const {
        Hit h;
        if (!meets(va, bytes, &h) || va < h.memory || va + bytes > h.memory + h.bytes) return false;
        if (out) *out = h;
        return true;
    }
    // [va, va + bytes) meets a home but is not inside one.
    bool straddles(std::uint64_t va, std::uint64_t bytes) const {
        Hit h;
        return meets(va, bytes, &h) && (va < h.memory || va + bytes > h.memory + h.bytes);
    }
    // The homes meeting [va, va + bytes), in address order, into out[0, most): how many - every home meeting [va, *upto),
    // *upto the start of the first one past `most` (va + bytes where none is left) - or -1 for a range the pages do not
    // answer (exact() false: the map's). The writer's own read, as meets(): a home on several pages' lists is taken
    // once (at its first: the lists are in address order and homes do not overlap). `most` at least 1.
    int collect(std::uint64_t va, std::uint64_t bytes, Hit* out, int most, std::uint64_t* upto) const {
        *upto = va + bytes;
        if (!filter_ || !bytes || va >= hi_ || va + bytes <= lo_) return 0;
        if (!exact(va, bytes)) return -1;
        const std::uint64_t first = va >> kPageBits, last = (va + bytes - 1) >> kPageBits;
        int n = 0;
        for (std::uint64_t p = next_page(first, last); p != kNoPage; p = p < last ? next_page(p + 1, last) : kNoPage) {
            const List* const l = own_list(p);
            for (std::uint32_t k = 0; l && k < l->n; ++k) {
                const Entry& e = l->e[k];
                if (e.memory + e.bytes <= va) continue;
                if (e.memory >= va + bytes) return n;  // (past the range: so is every later one)
                if (n && e.memory < out[n - 1].memory + out[n - 1].bytes) continue;  // taken from an earlier page
                if (n == most) {
                    *upto = e.memory;
                    return n;
                }
                out[n++] = Hit{e.index, e.memory, e.bytes};
            }
        }
        return n;
    }
    std::size_t size() const { return map_.size(); }
    // An answer for [va, va + bytes) kept beside this stamp is good while the stamp stands: the sum of the stamps of the
    // 1 MiB regions the range spans (hashed into kRegions; each only grows, so the sum stands only while none of them
    // moved), which only a home put into or taken out of one of those regions moves - unlike version(), which every
    // home made or ended anywhere moves (~8 a flip). Ranges over kRegionMaxSpan regions take version(), flagged in the
    // top bit so the two kinds never compare equal.
    static constexpr std::uint32_t kRegionShift = 20, kRegionBits = 12, kRegions = 1u << kRegionBits, kRegionMaxSpan = 16;
    // No home in any 1 MiB region [va, va + bytes) spans: true only where none is (a region's count - hashed, so a
    // count shared with another region only says "maybe"). A vertex range far from the constant buffers' memory ends
    // here: one or two loads of a 16 KiB table, where the page filter walks up to 63 hashed pages of a 2 MiB one.
    bool region_empty(std::uint64_t va, std::uint64_t bytes) const {
        const std::uint64_t first = va >> kRegionShift, last = (va + std::max<std::uint64_t>(bytes, 1) - 1) >> kRegionShift;
        if (last - first >= kRegionMaxSpan) return false;
        for (std::uint64_t r = first; r <= last; ++r)
            if (region_occ_[region_slot(r)]) return false;
        return true;
    }
    std::uint64_t region_stamp(std::uint64_t va, std::uint64_t bytes) const {
        const std::uint64_t first = va >> kRegionShift, last = (va + std::max<std::uint64_t>(bytes, 1) - 1) >> kRegionShift;
        if (last - first >= kRegionMaxSpan) return version_ | (1ull << 63);
        std::uint64_t sum = 0;
        for (std::uint64_t r = first; r <= last; ++r) sum += region_[region_slot(r)];
        return sum & ~(1ull << 63);
    }
    // Moves at every insert and erase: an answer kept beside it is good while it stands.
    std::uint64_t version() const { return version_; }
    // The retired lists no reader can hold any more, freed (a batch's end does it; the writer may call it any time
    // outside a batch).
    void reclaim() {
        if (retired_.empty() || depth_) return;
        // Readers entering from here on read the lists that replaced these.
        epoch_.fetch_add(1, std::memory_order_seq_cst);
        std::uint64_t oldest = ~0ull;
        for (const Slot& s : slots_) {
            const std::uint64_t at = s.at.load(std::memory_order_seq_cst);
            if (at && at < oldest) oldest = at;
        }
        std::size_t keep = 0;
        for (const Retired& r : retired_) {
            if (r.epoch < oldest) std::free(const_cast<List*>(r.list));
            else retired_[keep++] = r;
        }
        retired_.resize(keep);
    }
    // Lists retired and not freed yet (tests).
    std::size_t retired() const { return retired_.size(); }
    // Every page's bit set exactly while its list holds a home, every summary bit exactly while its word has a bit, and
    // the homes past the lists' reach counted (tests: a bit left set answers right, but slower).
    bool bits_consistent() const {
        std::size_t far = 0;
        for (const auto& [memory, v] : map_) far += !published(memory, v.bytes);
        if (far != unpublished_) return false;
        for (const std::atomic<Leaf*>& t : top_) {
            const Leaf* const leaf = t.load(std::memory_order_relaxed);
            if (!leaf) continue;
            for (std::uint32_t w = 0; w < kLeafWords; ++w) {
                std::uint64_t want = 0;
                for (std::uint32_t b = 0; b < 64; ++b)
                    if (leaf->page[w * 64 + b].load(std::memory_order_relaxed)) want |= 1ull << b;
                if (leaf->bits[w] != want || ((leaf->sum[w >> 6] >> (w & 63)) & 1) != (want != 0)) return false;
            }
        }
        return true;
    }

    // ---- A reader beside the writer (a pool thread, without the writer's lock) ----

    enum Read : int { kReadNone, kReadMeets, kReadUnsure };
    // As meets(), from the published lists: the index as a run of changes left
    // it, or kReadUnsure (a run under way through kReadSpins pauses - some
    // tens of microseconds of the pool thread's time, where drawing it in order
    // costs the command processor's - runs between its looks kReadTries
    // times, a range of kReadMostPages pages or more or past the pages' reach,
    // no reader's slot left).
    Read read_meets(std::uint64_t va, std::uint64_t bytes, Hit* out) const {
        if (!bytes) return kReadNone;
        if (va + bytes < va || va + bytes > kTopVa) return kReadUnsure;
        const std::uint64_t first = va >> kPageBits, last = (va + bytes - 1) >> kPageBits;
        if (last - first >= kReadMostPages) return kReadUnsure;
        const int s = reader_slot();
        if (s < 0) return kReadUnsure;
        for (int tries = 0, spins = 0; tries < kReadTries;) {
            const std::uint64_t s0 = seq_.load(std::memory_order_acquire);
            if (s0 & 1) {
                if (++spins > kReadSpins) break;
#if defined(__x86_64__)
                __builtin_ia32_pause();
#endif
                continue;
            }
            enter(s);
            Hit h;
            const bool hit = pages_meet(va, bytes, first, last, h);
            leave(s);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq_.load(std::memory_order_relaxed) != s0) {  // a run of changes came between: again
                ++tries;
                continue;
            }
            if (hit && out) *out = h;
            return hit ? kReadMeets : kReadNone;
        }
        return kReadUnsure;
    }

    // A reader's section held open (tests: what the writer retires meanwhile stays until it leaves).
    class Hold {
    public:
        explicit Hold(const HomeIndex& ix) : ix_(ix), s_(ix.reader_slot()) {
            if (s_ >= 0) ix_.enter(s_);
        }
        ~Hold() {
            if (s_ >= 0) ix_.leave(s_);
        }
        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;

    private:
        const HomeIndex& ix_;
        int s_;
    };

    static constexpr int kReaders = 16;                // reader threads (the pool has at most four)
    static constexpr int kReadTries = 8, kReadSpins = 4096;
    static constexpr std::uint64_t kReadMostPages = 64;

private:
    static constexpr std::uint32_t kBits = 20, kSlots = 1u << kBits;
    struct Value {
        std::uint32_t index, bytes;
    };
    static std::uint32_t slot(std::uint64_t page) { return static_cast<std::uint32_t>((page * 0x9e3779b97f4a7c15ull) >> (64 - kBits)); }
    static std::uint32_t region_slot(std::uint64_t region) { return static_cast<std::uint32_t>((region * 0x9e3779b97f4a7c15ull) >> (64 - kRegionBits)); }
    std::uint64_t region_[kRegions] = {};
    std::uint32_t region_occ_[kRegions] = {};
    void count(std::uint64_t memory, std::uint32_t bytes, int d) {
        // Every region the home spans moves its stamp (region_stamp): an answer kept for a range stands while no home
        // was put into or taken out of the regions it spans.
        for (std::uint64_t r = memory >> kRegionShift; r <= (memory + std::max<std::uint32_t>(bytes, 1) - 1) >> kRegionShift; ++r) {
            ++region_[region_slot(r)];
            std::uint32_t& o = region_occ_[region_slot(r)];
            o = d > 0 ? o + 1 : (o ? o - 1 : 0);
        }
        for (std::uint64_t p = memory >> 12; p <= (memory + std::max<std::uint32_t>(bytes, 1) - 1) >> 12; ++p) {
            std::uint16_t& c = filter_[slot(p)];
            if (c == 0xffff) continue;  // saturated: stays so
            c = static_cast<std::uint16_t>(d > 0 ? c + 1 : (c ? c - 1 : 0));
        }
    }

    // The published lists: a page's homes by memory, immutable once published.
    struct Entry {
        std::uint64_t memory;
        std::uint32_t bytes, index;
    };
    struct List {
        std::uint32_t n;
        Entry e[1];  // n of them
    };
    // Pages by address: a top of 1 GiB leaves over a 40-bit space (the guest's; nothing past it is published, and a
    // reader is unsure there).
    static constexpr unsigned kPageBits = 12, kLeafBits = 18, kTopBits = 10;
    static constexpr std::uint64_t kTopVa = 1ull << (kPageBits + kLeafBits + kTopBits);
    static constexpr std::uint32_t kLeafPages = 1u << kLeafBits, kLeafWords = kLeafPages / 64, kLeafSums = kLeafWords / 64;
    static constexpr std::uint64_t kNoPage = ~0ull;
    struct Leaf {
        std::atomic<const List*> page[kLeafPages] = {};
        // The writer's own view (never the pool's threads': they read the lists): a page's bit set while its list holds a
        // home, a word's summary bit while the word has one (bit_set keeps both exact).
        std::uint64_t bits[kLeafWords] = {};
        std::uint64_t sum[kLeafSums] = {};
    };
    // A home the lists hold (pages_add's reach): one past kTopVa is the map's alone (unpublished_ counts them).
    static bool published(std::uint64_t memory, std::uint32_t bytes) {
        const std::uint64_t end = memory + std::max<std::uint32_t>(bytes, 1);
        return end >= memory && end <= kTopVa;
    }
    struct Retired {
        const List* list;
        std::uint64_t epoch;  // retired at
    };
    struct alignas(64) Slot {
        std::atomic<std::uint64_t> at{0};  // the epoch its reader entered at, 0 outside
    };

    static List* make_list(std::uint32_t n) {
        List* l = static_cast<List*>(std::malloc(sizeof(List) + (n - 1) * sizeof(Entry)));
        if (!l) std::abort();
        l->n = n;
        return l;
    }
    // The writer's: a page's leaf, made if need be.
    Leaf& leaf_for(std::uint64_t page) {
        std::atomic<Leaf*>& t = top_[page >> kLeafBits];
        Leaf* leaf = t.load(std::memory_order_relaxed);
        if (!leaf) {
            leaf = new Leaf();
            t.store(leaf, std::memory_order_release);
        }
        return *leaf;
    }
    // A page's bit set or cleared, and its word's summary bit with it when the word went empty or stopped being so.
    static void bit_set(Leaf& leaf, std::uint64_t page, bool on) {
        const std::uint32_t i = static_cast<std::uint32_t>(page & (kLeafPages - 1)), w = i >> 6;
        const std::uint64_t had = leaf.bits[w];
        leaf.bits[w] = on ? had | (1ull << (i & 63)) : had & ~(1ull << (i & 63));
        if ((had != 0) != (leaf.bits[w] != 0)) leaf.sum[w >> 6] ^= 1ull << (w & 63);
    }
    void retire(const List* l) { retired_.push_back({l, epoch_.load(std::memory_order_relaxed)}); }
    void pages_add(std::uint32_t index, std::uint64_t memory, std::uint32_t bytes) {
        const std::uint64_t end = memory + std::max<std::uint32_t>(bytes, 1);
        if (end < memory || end > kTopVa) return;
        for (std::uint64_t p = memory >> kPageBits; p <= (end - 1) >> kPageBits; ++p) {
            Leaf& leaf = leaf_for(p);
            std::atomic<const List*>& at = leaf.page[p & (kLeafPages - 1)];
            const List* const old = at.load(std::memory_order_relaxed);
            const std::uint32_t n = old ? old->n : 0;
            List* const l = make_list(n + 1);
            std::uint32_t k = 0, j = 0;
            while (k < n && old->e[k].memory < memory) l->e[j++] = old->e[k++];
            l->e[j++] = Entry{memory, bytes, index};
            while (k < n) l->e[j++] = old->e[k++];
            at.store(l, std::memory_order_seq_cst);
            if (old) retire(old);
            else bit_set(leaf, p, true);
        }
    }
    void pages_remove(std::uint32_t index, std::uint64_t memory, std::uint32_t bytes) {
        const std::uint64_t end = memory + std::max<std::uint32_t>(bytes, 1);
        if (end < memory || end > kTopVa) return;
        for (std::uint64_t p = memory >> kPageBits; p <= (end - 1) >> kPageBits; ++p) {
            Leaf& leaf = leaf_for(p);
            std::atomic<const List*>& at = leaf.page[p & (kLeafPages - 1)];
            const List* const old = at.load(std::memory_order_relaxed);
            if (!old) continue;
            std::uint32_t k = 0;
            while (k < old->n && !(old->e[k].memory == memory && old->e[k].index == index)) ++k;
            if (k == old->n) continue;
            List* l = nullptr;
            if (old->n > 1) {
                l = make_list(old->n - 1);
                for (std::uint32_t i = 0, j = 0; i < old->n; ++i) {
                    if (i != k) l->e[j++] = old->e[i];
                }
            }
            at.store(l, std::memory_order_seq_cst);
            if (!l) bit_set(leaf, p, false);
            retire(old);
        }
    }
    // The writer's own reads of the lists and bits (a run part's draw too, while the command processor holds the lock at
    // its fork: nothing changes them meanwhile). The first page in [p, last] a home touches, or kNoPage: a word of 64
    // pages' bits at a time, past an empty word the summary's bit per word (a load per 64 words, 16 MiB), past an empty
    // leaf the next (1 GiB).
    std::uint64_t next_page(std::uint64_t p, std::uint64_t last) const {
        while (p <= last) {
            const std::uint64_t base = p & ~std::uint64_t{kLeafPages - 1}, end = std::min<std::uint64_t>(last, base + kLeafPages - 1);
            if (const Leaf* const leaf = top_[p >> kLeafBits].load(std::memory_order_relaxed)) {
                const std::uint32_t lw = static_cast<std::uint32_t>(end - base) >> 6;
                std::uint32_t w = static_cast<std::uint32_t>(p - base) >> 6;
                std::uint64_t bits = leaf->bits[w] & (~0ull << (p & 63));
                while (!bits && w < lw) {
                    std::uint32_t s = (w + 1) >> 6;
                    std::uint64_t m = leaf->sum[s] & (~0ull << ((w + 1) & 63));
                    while (!m && s < (lw >> 6)) m = leaf->sum[++s];
                    if (!m) break;
                    w = (s << 6) + static_cast<std::uint32_t>(__builtin_ctzll(m));
                    if (w > lw) break;
                    bits = leaf->bits[w];
                }
                if (bits && w <= lw) {
                    const std::uint64_t q = base + (std::uint64_t{w} << 6) + static_cast<std::uint64_t>(__builtin_ctzll(bits));
                    return q <= end ? q : kNoPage;  // (past end inside the leaf: past the range's last page)
                }
            }
            p = base + kLeafPages;
        }
        return kNoPage;
    }
    const List* own_list(std::uint64_t page) const {
        const Leaf* const leaf = top_[page >> kLeafBits].load(std::memory_order_relaxed);
        return leaf ? leaf->page[page & (kLeafPages - 1)].load(std::memory_order_relaxed) : nullptr;
    }
    // meets() from the lists the bits point at (where exact()): the home holding va is the last on va's page starting at
    // or below it; else the first home starting inside the range is the first past va on the first page with one (pages
    // in order: one starting on an earlier page of the range is on that page's list too) - pages_meet's walk over the
    // pages a home touches alone.
    bool own_meets(std::uint64_t va, std::uint64_t bytes, Hit* out) const {
        const std::uint64_t first = va >> kPageBits, last = (va + bytes - 1) >> kPageBits;
        std::uint64_t p = next_page(first, last);
        if (p == kNoPage) return false;
        if (p == first) {
            const List* const l = own_list(first);
            const Entry* below = nullptr;
            for (std::uint32_t k = 0; l && k < l->n && l->e[k].memory <= va; ++k) below = &l->e[k];
            if (below && va < below->memory + below->bytes) {
                if (out) *out = Hit{below->index, below->memory, below->bytes};
                return true;
            }
        }
        for (; p != kNoPage; p = p < last ? next_page(p + 1, last) : kNoPage) {
            const List* const l = own_list(p);
            for (std::uint32_t k = 0; l && k < l->n; ++k) {
                if (l->e[k].memory <= va) continue;
                if (l->e[k].memory >= va + bytes) return false;
                if (out) *out = Hit{l->e[k].index, l->e[k].memory, l->e[k].bytes};
                return true;
            }
        }
        return false;
    }
    // A reader's: a page's list (null: no home touches it).
    const List* page_list(std::uint64_t page) const {
        const Leaf* const leaf = top_[page >> kLeafBits].load(std::memory_order_acquire);
        return leaf ? leaf->page[page & ((1u << kLeafBits) - 1)].load(std::memory_order_seq_cst) : nullptr;
    }
    // meets() over the lists. The home holding va touches va's page: the last there starting at or below va (homes
    // do not overlap). Else the first starting inside the range: page by page, a page's first home starting past va
    // starts in that page (one starting in an earlier page of the range is on that page's list too).
    bool pages_meet(std::uint64_t va, std::uint64_t bytes, std::uint64_t first, std::uint64_t last, Hit& out) const {
        if (const List* l = page_list(first)) {
            const Entry* below = nullptr;
            for (std::uint32_t k = 0; k < l->n && l->e[k].memory <= va; ++k) below = &l->e[k];
            if (below && va < below->memory + below->bytes) {
                out = Hit{below->index, below->memory, below->bytes};
                return true;
            }
        }
        for (std::uint64_t p = first; p <= last; ++p) {
            const List* l = page_list(p);
            if (!l) continue;
            for (std::uint32_t k = 0; k < l->n; ++k) {
                if (l->e[k].memory <= va) continue;
                if (l->e[k].memory >= va + bytes) return false;
                out = Hit{l->e[k].index, l->e[k].memory, l->e[k].bytes};
                return true;
            }
        }
        return false;
    }
    // A reader's section: the epoch it enters at, announced before it reads a list (the writer frees nothing retired
    // at that epoch or after while it stays), and its leaving.
    void enter(int s) const { slots_[s].at.store(epoch_.load(std::memory_order_seq_cst), std::memory_order_seq_cst); }
    void leave(int s) const { slots_[s].at.store(0, std::memory_order_release); }
    // This thread's reader slot (-1: none left).
    int reader_slot() const {
        thread_local const HomeIndex* t_owner = nullptr;
        thread_local int t_slot = -1;
        if (t_owner != this) {
            t_owner = this;
            const int s = next_slot_.fetch_add(1, std::memory_order_relaxed);
            t_slot = s < kReaders ? s : -1;
        }
        return t_slot;
    }

    std::map<std::uint64_t, Value> map_;
    std::unique_ptr<std::uint16_t[]> filter_;
    std::uint64_t lo_ = ~0ull, hi_ = 0;  // every indexed home lies inside
    std::size_t unpublished_ = 0;        // homes past the lists' reach (kTopVa): the map answers while any is live
    std::uint64_t version_ = 0;
    // The published side.
    std::atomic<Leaf*> top_[1u << kTopBits] = {};
    std::atomic<std::uint64_t> seq_{0};    // odd while a run of changes is under way
    std::atomic<std::uint64_t> epoch_{1};  // moves at each reclaim
    int depth_ = 0;                        // the writer's batches open
    std::vector<Retired> retired_;
    mutable Slot slots_[kReaders];
    mutable std::atomic<int> next_slot_{0};
};

// The homes meeting a range, kept by the thread that asked (gpu: thread_local), as HomeIndex::collect found them: every
// range inside it is answered from them - its first home, as HomeIndex::meets answers - while the index stands (its
// version) and no event waits to change it (`events`: the events the index had taken in when it answered - the
// caller's count, compared with the count made since); a range more homes meet than it keeps is kept up to the first
// it has no room for. A vertex record a draw takes by address asks about the same
// range four or five times a draw - the mirrors' and the snapshots' twin tests about its whole extent, then the twins'
// straddle test and locate's holding and straddle tests about the part the draw reads. Nearly always no home meets it;
// until 2026-11-16 only that answer was kept, and a record whose extent runs on into a constant buffer's home - a V#
// with more records than its buffer holds - asked the index again at each test.
struct RangeMemo {
    static constexpr int kMost = 8;
    std::uint64_t lo = 1, hi = 0, version = ~0ull, events = ~0ull;
    int n = 0;
    HomeIndex::Hit hit[kMost];  // every home meeting [lo, hi), in address order
    bool known(std::uint64_t va, std::uint64_t bytes, std::uint64_t index_version, std::uint64_t events_now) const {
        return va >= lo && va <= hi && bytes <= hi - va && version == index_version && events == events_now;
    }
    // The first home meeting [va, va + bytes) - the one holding va, else the first starting inside the range - for a
    // range known() puts inside this one.
    bool meets(std::uint64_t va, std::uint64_t bytes, HomeIndex::Hit* out) const {
        for (int k = 0; k < n; ++k) {
            if (hit[k].memory + hit[k].bytes <= va) continue;
            if (hit[k].memory >= va + bytes) return false;
            if (out) *out = hit[k];
            return true;
        }
        return false;
    }
    // Whether [va, va + bytes) - a range known() puts inside this one - runs across a home's edge: 0 no (no home meets
    // it, or one holds it whole), 1 across homes whose bytes are their memory's (`differs` false for each: nothing
    // copied into them since their fill), 2 across one whose bytes differ - a read of the memory there would miss them.
    template <class Differs>
    int across(std::uint64_t va, std::uint64_t bytes, Differs differs) const {
        int r = 0;
        for (int k = 0; k < n; ++k) {
            const HomeIndex::Hit& h = hit[k];
            if (h.memory + h.bytes <= va) continue;
            if (h.memory >= va + bytes) break;
            if (va >= h.memory && va + bytes <= h.memory + h.bytes) return 0;  // (inside it: the home itself is read)
            if (differs(h)) return 2;
            r = 1;
        }
        return r;
    }
    // Whether no home meets [lo, hi): the range inside this one (known) and none of its homes meeting it - a vertex
    // record's whole extent, whose elements' ranges then meet none either.
    bool none_over(std::uint64_t lo, std::uint64_t hi, std::uint64_t index_version, std::uint64_t events_now) const {
        return hi > lo && known(lo, hi - lo, index_version, events_now) && !meets(lo, hi - lo, nullptr);
    }
    // `count` homes in `h`: every home meeting [va, va + bytes) (collect's answer, to its `upto`); a count collect could
    // not give keeps nothing.
    void note(std::uint64_t va, std::uint64_t bytes, std::uint64_t index_version, std::uint64_t events_in, const HomeIndex::Hit* h, int count) {
        if (va + bytes < va || count < 0 || count > kMost) return;
        for (int k = 0; k < count; ++k) hit[k] = h[k];
        set(va, bytes, index_version, events_in, count);
    }
    // As note(), with collect's answer already in hit[0, count) (collected straight into it: no copy, no array to clear).
    void set(std::uint64_t va, std::uint64_t bytes, std::uint64_t index_version, std::uint64_t events_in, int count) {
        if (va + bytes < va || count < 0 || count > kMost) {
            clear();
            return;
        }
        lo = va;
        hi = va + bytes;
        version = index_version;
        events = events_in;
        n = count;
    }
    void clear() {
        lo = 1;
        hi = 0;
        n = 0;
    }
};

// A draw's vertex records whose whole extent meets no home (render.cpp plan_vertex_input): the draw's other elements
// whose ranges lie inside such an extent - an interleaved stream's later elements, each with a V# of its own a few bytes
// on (the same count of records) - are answered here, with no lookup, while the homes' stamp (gpu homes_stamp_locked:
// the index's version plus the homes' events made, both only growing) is the one the extent was found clear at - no home
// put into the index or taken out, no event waiting. On a Steam Deck at 30 fps (Normal detail) nearly every record
// meets no home, and the lookups of the later elements, each a memo's answer, were much of the homes' 0.4 ms of the
// command processor a flip at Old Yharnam.
struct ClearRecords {
    static constexpr int kMost = 8;
    struct Entry {
        std::uint64_t lo, hi, stamp;
    };
    Entry e[kMost];
    int n = 0;
    // Whether [va, va + bytes) lies inside a range noted clear at `stamp`.
    bool clear(std::uint64_t va, std::uint64_t bytes, std::uint64_t stamp) const {
        if (va + bytes < va) return false;
        for (int k = 0; k < n; ++k)
            if (e[k].stamp == stamp && va >= e[k].lo && va + bytes <= e[k].hi) return true;
        return false;
    }
    // [lo, hi) meets no home at `stamp` (a full list keeps what it has).
    void note(std::uint64_t lo, std::uint64_t hi, std::uint64_t stamp) {
        if (n < kMost && hi > lo) e[n++] = Entry{lo, hi, stamp};
    }
};

}  // namespace gxvk_homes
