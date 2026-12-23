#pragma once
// The import that serves a range of direct memory across the border of two
// import windows (window imports, gpu.cpp dmem_import; BBHOST_IMPORT_STRADDLE).
// Kept apart from Vulkan so a test can drive it.
//
// A binding names one buffer, so all of its bytes must lie in one import. A
// range inside a 16 MiB window lies in that window's. A range across a border
// used to get an import of every window it touched, widened to the whole of
// every import over them, which it replaced: the windows under it were pinned,
// mapped and freed again, and the next such range over one of them did all of
// that once more. On a Steam Deck's first arrival at Central Yharnam 38 of
// those imports came to 2 GiB, 29 of them over others, and the submission
// after them took 433 ms of a 512 ms frame: the kernel's driver gives every
// 2 MiB of new device addresses a page table of its own, cleared and written
// by jobs it waits for one after another.
//
// Now such a range takes a straddling import beside the windows' and replaces
// none of them. Most are a few MiB at most (one GX buffer at a time can lie
// across a border), so the import reaches from h below the border to h above
// it, h the least of 2, 4 and 8 MiB that holds the range, and stays for
// whatever lies there next; one that needs a larger h takes over from the
// smaller. A range that no such import holds - one across two borders, or one
// that reaches further than 8 MiB to a side - gets an import of its own span,
// in whole steps of 2 MiB.
//
// The same bytes then lie in two imports, at two device addresses. The GPU's
// work is ordered by barriers over all of memory, which know nothing of
// buffers, so a write through one and a read through the other are ordered as
// two uses of one are; what does compare places by their buffer (a transfer
// batch's copies, gpu.cpp transfer_order_locked) compares them by their place
// in direct memory (Places, below). The page table's entries name the
// windows' imports alone.
#include <atomic>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace import_straddle {

constexpr std::uint32_t kWindowShift = 24;
constexpr std::uint64_t kWindow = 1ull << kWindowShift;
constexpr std::uint64_t kHalfLeast = 2ull << 20, kHalfMost = kWindow / 2;
constexpr std::uint64_t kWideStep = 2ull << 20;

// Whether [in, in + bytes) lies across a window's border.
inline bool crosses(std::uint64_t in, std::uint64_t bytes) { return bytes > 1 && (in >> kWindowShift) != ((in + bytes - 1) >> kWindowShift); }

// What to import for such a range.
struct Span {
    std::uint64_t lo = 0, hi = 0;
    std::uint32_t border = 0;  // the first window that starts inside the range
    std::uint64_t half = 0;    // the import's reach to each side of the border; 0: a span of its own (wide)
};

// The least half that holds [in, in + bytes) around window `border`'s start; 0: none does.
inline std::uint64_t half_for(std::uint64_t in, std::uint64_t bytes, std::uint32_t border) {
    const std::uint64_t at = static_cast<std::uint64_t>(border) << kWindowShift;
    if (in >= at || in + bytes <= at) return 0;
    const std::uint64_t below = at - in, above = in + bytes - at;
    for (std::uint64_t h = kHalfLeast; h <= kHalfMost; h <<= 1) {
        if (below <= h && above <= h) return h;
    }
    return 0;
}

// The import for [in, in + bytes), a range across a border inside
// [floor, reach) - what may be imported.
inline Span span_for(std::uint64_t in, std::uint64_t bytes, std::uint64_t floor, std::uint64_t reach) {
    Span s;
    s.border = static_cast<std::uint32_t>(in >> kWindowShift) + 1;
    const std::uint64_t at = static_cast<std::uint64_t>(s.border) << kWindowShift, end = in + bytes;
    s.half = half_for(in, bytes, s.border);
    if (s.half) {
        s.lo = at - s.half;
        s.hi = at + s.half;
    } else {
        s.lo = in & ~(kWideStep - 1);
        s.hi = (end + kWideStep - 1) & ~(kWideStep - 1);
    }
    if (s.lo < floor) s.lo = floor;
    if (s.hi > reach) s.hi = reach;
    return s;
}

// A chunk's straddling imports: at most one across each border (kBorders - 1:
// the chunk's end, into the next chunk's memory), and the wide ones.
template <class C, std::uint32_t kBorders>
struct Table {
    struct Entry {
        std::unique_ptr<C> import;
        std::uint64_t half = 0;                 // 0: a wide one
        std::atomic<std::uint64_t> used_ms{0};  // its last use (the windows' clock; 0: none since it was made)
        bool ahead = false;                     // made before anything needed it (the import thread)
        std::atomic<bool> bound{false};         // served something
    };
    std::unique_ptr<Entry> at[kBorders];
    std::vector<std::unique_ptr<Entry>> wide;

    // The import that holds [in, in + bytes), a range across a border.
    // covers(import): whether it does.
    template <class Covers>
    Entry* find(std::uint64_t in, Covers covers) const {
        const std::uint64_t b = (in >> kWindowShift) + 1;
        if (b < kBorders) {
            if (Entry* e = at[b].get(); e && covers(*e->import)) return e;
        }
        for (const auto& e : wide) {
            if (covers(*e->import)) return e.get();
        }
        return nullptr;
    }

    // `import`, made for `span`, put in place. Returns the one it took over
    // from (the same border's, smaller): the caller's to let go once the work
    // recorded with it has run.
    std::unique_ptr<C> put(const Span& span, std::unique_ptr<C> import, bool ahead, Entry** out = nullptr) {
        auto e = std::make_unique<Entry>();
        e->import = std::move(import);
        e->half = span.half;
        e->ahead = ahead;
        if (out) *out = e.get();
        std::unique_ptr<C> old;
        if (span.half && span.border < kBorders) {
            if (at[span.border]) {
                e->used_ms.store(at[span.border]->used_ms.load(std::memory_order_relaxed), std::memory_order_relaxed);
                old = std::move(at[span.border]->import);
            }
            at[span.border] = std::move(e);
        } else {
            wide.push_back(std::move(e));
        }
        return old;
    }

    template <class Fn>
    void each(Fn fn) const {
        for (const auto& e : at) {
            if (e) fn(*e);
        }
        for (const auto& e : wide) fn(*e);
    }

    // Lets go of every import `idle` answers true for: take(entry) gets each,
    // its import still in it.
    template <class Idle, class Take>
    void let_go(Idle idle, Take take) {
        for (auto& e : at) {
            if (e && idle(*e)) {
                take(*e);
                e.reset();
            }
        }
        for (std::size_t k = 0; k < wide.size();) {
            if (idle(*wide[k])) {
                take(*wide[k]);
                wide.erase(wide.begin() + static_cast<std::ptrdiff_t>(k));
            } else {
                ++k;
            }
        }
    }
};

// Whether an import used last at `used` is idle at `now`; one without a use
// yet is stamped `now`, as a window's (host/import_retire.h idle).
inline bool idle_since(std::atomic<std::uint64_t>& used, std::uint64_t now, std::uint64_t after_ms) {
    const std::uint64_t u = used.load(std::memory_order_relaxed);
    if (!u) {
        used.store(now, std::memory_order_relaxed);
        return false;
    }
    return now >= u && now - u >= after_ms;
}

// Where an import's bytes lie in direct memory, by its buffer: two places in
// two imports are the same bytes where this says the same. A buffer it does
// not know (upload staging, a device-local buffer) is its own place.
template <class Buffer>
class Places {
public:
    void add(Buffer b, std::uint64_t phys) { base_[b] = phys; }
    void drop(Buffer b) { base_.erase(b); }
    bool place(Buffer b, std::uint64_t offset, std::uint64_t& phys) const {
        const auto it = base_.find(b);
        if (it == base_.end()) return false;
        phys = it->second + offset;
        return true;
    }
    std::size_t size() const { return base_.size(); }

private:
    std::unordered_map<Buffer, std::uint64_t> base_;
};

}  // namespace import_straddle
