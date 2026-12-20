// GX resource memory held past its release while a GPU write into it is still to run (engine/gx_resources.cpp), and
// the coarse table of GPU writes by region that answers most releases without the renderer's lock
// (host/buffer_shadow.cpp). Pure: tests/held_memory_test.cpp drives both with their mistakes.
//
// The game lets a GX resource go on the console's schedule and GX hands its memory back to the heap at once; on the
// console the GPU has long run the writes recorded into that memory by then. Here the GPU can be further behind, and
// a write that lands after the memory went to a new resource writes over the new one - at the Grand Cathedral the
// textures made over a character's dynamic vertex buffers took the buffers' last update, the pillars' reflectance
// map among them. So the release's memory is held - a texture's while a write recorded over it is still to run, a
// buffer the GPU can write at every release - and given back to its heap once the command processor has walked every
// job submitted before the release and the GPU has run what was recorded over it (a buffer: everything recorded).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef HELD_MEMORY_MUTANTS
extern int g_held_memory_mutant;
#define HELD_MEMORY_MUTANT(n) (g_held_memory_mutant == (n))
#else
#define HELD_MEMORY_MUTANT(n) false
#endif

namespace held_memory {

// By 2 MiB region of guest memory (a hash of the region: regions that share a slot share their answer), the newest
// recording a GPU write into the region went into, plus one (0: none). One writer (the renderer, under its lock);
// any thread reads. Conservative: never less than the newest such recording over a range, often more (a write
// anywhere in the range's regions, or in a region that shares their slots, counts).
class RegionSerials {
public:
    static constexpr unsigned kRegionShift = 21;
    static constexpr std::size_t kSlots = 4096;
    // Past this many regions a range is not noted or told here (an 8 GiB write is not one anything makes, and a
    // release that large is asked under the lock): need() answers ~0.
    static constexpr std::uint64_t kMostRegions = 4096;

    // A GPU write over [va, va+bytes) recorded into recording `serial` (counted from 0).
    void note(std::uint64_t va, std::uint64_t bytes, std::uint64_t serial) {
        if (!bytes || regions(va, bytes) > kMostRegions) return;
        const std::uint64_t value = HELD_MEMORY_MUTANT(1) ? serial : serial + 1;  // (1: recording 0 reads as none)
        const std::uint64_t first = va >> shift(), last = (va + bytes - 1) >> shift();
        for (std::uint64_t r = first; r <= last; ++r) {
            std::atomic<std::uint64_t>& s = slots_[slot(r)];
            if (HELD_MEMORY_MUTANT(2) || s.load(std::memory_order_relaxed) < value) s.store(value, std::memory_order_release);  // (2: not a max)
        }
    }
    // The submissions that must have run for every GPU write noted over [va, va+bytes) to have run (0: none noted).
    std::uint64_t need(std::uint64_t va, std::uint64_t bytes) const {
        if (!bytes) return 0;
        if (regions(va, bytes) > kMostRegions) return ~0ull;
        std::uint64_t n = 0;
        const std::uint64_t first = va >> shift(), last = (va + bytes - 1) >> shift();
        for (std::uint64_t r = first; r <= last; ++r) {
            const std::uint64_t v = slots_[slot(r)].load(std::memory_order_acquire);
            if (HELD_MEMORY_MUTANT(3)) n = v;  // (3: the last region's, not the newest)
            else if (v > n) n = v;
            if (HELD_MEMORY_MUTANT(4)) break;  // (4: the first region only)
        }
        return n;
    }

private:
    static unsigned shift() { return HELD_MEMORY_MUTANT(5) ? 12 : kRegionShift; }  // (5: 4 KiB, not the region)
    static std::uint64_t regions(std::uint64_t va, std::uint64_t bytes) { return ((va + bytes - 1) >> kRegionShift) - (va >> kRegionShift) + 1; }
    static std::size_t slot(std::uint64_t region) { return static_cast<std::size_t>((region * 0x9e3779b97f4a7c15ull) >> 52); }
    std::atomic<std::uint64_t> slots_[kSlots] = {};
};

// A release's memory held: its heap (GX's allocator: free is its vtable's slot 0x70), the memory and its bytes, the
// GPU's submissions that must have run before it goes back (`need`), the game's submissions made before the release
// (`walk_need`: the command processor must have walked them all before the memory is asked about again), whether it
// has been asked about again, and when it was held (any clock, ns).
struct Held {
    std::uint64_t heap = 0, memory = 0, need = 0, since_ns = 0;
    std::uint32_t bytes = 0;
    std::uint64_t walk_need = 0;
    bool asked_again = false;
    // A buffer the GPU can write: asked again for everything recorded by then (ask_need), whatever the write tables
    // know of its memory.
    bool drain = false;
    // The heap the memory belongs to, as the game's own lookup named it at the release: it is given back only to
    // that heap, still registered over it.
    std::uint64_t owner = 0;
};

// As a release is entered: whether its memory is held - when a GPU write recorded into it is still to run (`need`
// submissions must have run, `done` have), and always for a buffer the GPU can write (not immutable): a job the game
// submitted before the release may still write it, recorded or not yet walked by the command processor - at the
// Grand Cathedral the update that landed on the textures made over a character's dynamic vertex buffers had not run
// when the write tables last named those buffers' pages.
inline bool hold_at_release(std::uint64_t need, std::uint64_t done, bool gpu_writable_buffer) {
    if (need > done) return true;
    return !HELD_MEMORY_MUTANT(15) && gpu_writable_buffer;  // (15: a GPU-writable buffer with nothing recorded given back)
}

// What held memory is asked about once the command processor has walked every job submitted before its release: the
// submissions that must have run for a write recorded over it to have (`tracked`, the write tables'), or - a buffer
// the GPU can write - for everything recorded by then to have run (`recorded`, host_gpu_work_needs).
inline std::uint64_t ask_need(const Held& h, std::uint64_t tracked, std::uint64_t recorded) {
    if (h.drain && !HELD_MEMORY_MUTANT(16)) return recorded > tracked ? recorded : tracked;  // (16: the tables only)
    return tracked;
}

// One queue folded into the command processor's walked floor (hle_gnm_walked_floor): every job numbered up to `floor`
// walked so far, and `oldest` the queue's oldest job not yet walked (0: none) - the floor stops just below it.
inline std::uint64_t fold_walked(std::uint64_t floor, std::uint64_t oldest) {
    if (HELD_MEMORY_MUTANT(17)) return oldest && oldest < floor ? oldest : floor;  // (17: the unwalked job counted as walked)
    if (HELD_MEMORY_MUTANT(18)) return oldest ? oldest - 1 : floor;                 // (18: a queue's newer job raises the floor)
    return oldest && oldest - 1 < floor ? oldest - 1 : floor;
}

// As held memory comes out ready: whether it goes back to its heap (true), or is held on (false, `h` updated). It is
// asked about once more, once the command processor has walked every job the game had submitted before the release:
// a GPU write such a job makes into it was not recorded yet at the release - the command processor behind - and is
// now (`asked_need`, ask_need's answer; 0 none). Only once: what is recorded over it after that is a neighbour's in
// the same page of the write tables, or a later job's, not its own.
inline bool give_back(Held* h, std::uint64_t asked_need, std::uint64_t done) {
    if ((HELD_MEMORY_MUTANT(13) || !h->asked_again) && asked_need > done) {  // (13: asked again for good)
        h->need = asked_need;
        h->asked_again = true;
        return false;
    }
    return true;
}

// The memory held, in the order held. Not locked: the caller's lock.
class HeldList {
public:
    // Held - false (and not held again) when that memory is held already: a release seen twice.
    bool hold(const Held& h) {
        if (!HELD_MEMORY_MUTANT(6)) {  // (6: held twice, freed twice)
            for (const Held& x : held_) {
                if (x.memory == h.memory) {
                    ++twice_;
                    return false;
                }
            }
        }
        held_.push_back(h);
        bytes_ += h.bytes;
        ++count_;
        if (bytes_ > most_) most_ = bytes_;
        return true;
    }
    // The memory whose writes have run (`done` GPU submissions have) and whose release the command processor has
    // walked past (`walked` of the game's submissions) taken out, into `out`: each then either goes back to its heap
    // (given_back) or is held on (keep), as give_back says.
    void take_ready(std::uint64_t done, std::uint64_t walked, std::vector<Held>* out) {
        for (std::size_t i = 0; i < held_.size();) {
            const Held& h = held_[i];
            const bool ready = (HELD_MEMORY_MUTANT(7) ? done + 1 >= h.need : done >= h.need) &&  // (7: one submission early)
                               (HELD_MEMORY_MUTANT(14) || walked >= h.walk_need);                 // (14: before the walk)
            if (!ready) {
                ++i;
                continue;
            }
            out->push_back(h);
            if (!HELD_MEMORY_MUTANT(8)) bytes_ -= h.bytes;  // (8: its bytes still counted)
            if (!HELD_MEMORY_MUTANT(9)) held_.erase(held_.begin() + static_cast<std::ptrdiff_t>(i));  // (9: taken again later)
            else ++i;
        }
    }
    // Taken out and given back to its heap at `now_ns`: how long it was held, counted.
    void given_back(const Held& h, std::uint64_t now_ns) {
        const std::uint64_t ns = now_ns > h.since_ns ? now_ns - h.since_ns : 0;
        total_ns_ += ns;
        if (HELD_MEMORY_MUTANT(12) || ns > longest_ns_) longest_ns_ = ns;  // (12: the last hold, not the longest)
        ++freed_;
    }
    // Taken out but held on (give_back: a write recorded into it since its release, still to run): back on the list
    // with its new need, counted as held once.
    void keep(const Held& h) {
        held_.push_back(h);
        if (!HELD_MEMORY_MUTANT(11)) bytes_ += h.bytes;  // (11: held on, its bytes not counted)
        if (bytes_ > most_) most_ = bytes_;
        ++kept_;
    }
    // Whether so much is held that the GPU is to be caught up with before anything more is given back.
    bool over(std::uint64_t limit) const { return HELD_MEMORY_MUTANT(10) ? bytes_ >= limit + (limit >> 1) : bytes_ > limit; }  // (10: late)

    std::size_t size() const { return held_.size(); }
    std::uint64_t bytes() const { return bytes_; }
    std::uint64_t most() const { return most_; }
    std::uint64_t count() const { return count_; }
    std::uint64_t freed() const { return freed_; }
    std::uint64_t twice() const { return twice_; }
    std::uint64_t kept() const { return kept_; }
    std::uint64_t longest_ns() const { return longest_ns_; }
    std::uint64_t total_ns() const { return total_ns_; }

private:
    std::vector<Held> held_;
    std::uint64_t bytes_ = 0, most_ = 0, count_ = 0, freed_ = 0, twice_ = 0, kept_ = 0, longest_ns_ = 0, total_ns_ = 0;
};

}  // namespace held_memory
