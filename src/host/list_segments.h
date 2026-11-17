// The draw pool's segments (render.cpp, stage 4b.1b): the constant-buffer
// copies' arena (ListCbArena, list_cb_take) and the pool's region of the
// params buffer (ListParamsArena, list_params_take) are each cut into
// segments a pool thread takes whole and fills from its start. A segment is
// taken again once no commit made in it can still be spliced - its last
// more than max_age + 2 flips old, or none ever - and every recording one was
// spliced into has completed; each take moves the segment's lap, so the
// splice, and the thread that had the segment, can tell it was taken again.
//
// A rest at a frame cap, or a GPU-bound stretch, leaves every pool thread's
// segment unused long enough to look old, and a thread back from one may
// find its segment taken by another, which fills it from its start. It must
// take a new one then: going on at its old place wrote its blocks or copies
// under the other thread's spliced draws.
// - The params region looks at its segment's lap under the takes' lock at
//   every take (params_take). It never looked.
// - The constant-buffer copies take no lock within a flip, so a thread's
//   first copy of a flip claims its segment for the flip under the lock: the
//   lap looked at and the flip stored in one step (cb_take). Looked at
//   outside the lock and the flip stored after it, a take in between found
//   the segment old and took it as well.
//
// The arena (render.cpp's, or a test's) has `mu` (the takes' lock), `next`
// (where a take looks first, under mu), `takes`, and per segment `last_flip`
// (atomic, or a plain word kept under mu), `max_serial` (the newest
// recording a commit of it was spliced into) and `lap` (its takes so far).
// Pure: tests/list_segments_test.cpp drives two threads' cursors through a
// rest, a take between the look and the claim, and the mistakes.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>

#ifdef LIST_SEGMENTS_MUTANTS
extern int g_list_segments_mutant;
#define LIST_SEGMENTS_MUTANT(n) (g_list_segments_mutant == (n))
#else
#define LIST_SEGMENTS_MUTANT(n) false
#endif

namespace list_segments {

constexpr std::uint32_t kNone = ~0u;

// A pool thread's place in its segment: the segment (kNone: none yet), the
// lap it took it at, where its next piece goes in it, and the flip it last
// claimed it for.
template <class Offset>
struct Cursor {
    std::uint32_t seg = kNone;
    std::uint64_t lap = 0;
    Offset next = 0;
    std::uint64_t flip = 0;
};

// A segment's last flip, atomic or kept under the lock.
inline std::uint64_t get(const std::atomic<std::uint64_t>& v) { return v.load(std::memory_order_relaxed); }
inline std::uint64_t get(std::uint64_t v) { return v; }
inline void put(std::atomic<std::uint64_t>& v, std::uint64_t x) { v.store(x, std::memory_order_relaxed); }
inline void put(std::uint64_t& v, std::uint64_t x) { v = x; }

// Under the takes' lock: a new segment for cursor `c` at `flip` - the first
// from the arena's `next` on, other than the cursor's own, that no splice can
// still want (`completed`: the recordings completed so far) - taken: its lap
// moved, its last flip `flip`, the cursor at its start. False when every
// segment is still wanted.
template <class Arena, class Cur>
bool take_locked(Arena& a, std::uint32_t nsegs, Cur& c, std::uint64_t flip, std::uint64_t completed, std::uint64_t max_age) {
    std::uint32_t found = kNone;
    for (std::uint32_t k = 0; k < nsegs; ++k) {
        const std::uint32_t s = (a.next + k) % nsegs;
        if (s == c.seg) continue;
        const std::uint64_t last = get(a.last_flip[s]);
        const bool old = !last || last + max_age + 2 < flip;
        if (old && a.max_serial[s].load(std::memory_order_acquire) < completed + (last ? 0 : 1)) {
            found = s;
            break;
        }
    }
    if (found == kNone) return false;
    a.next = (found + 1) % nsegs;
    put(a.last_flip[found], flip);
    a.max_serial[found].store(0, std::memory_order_relaxed);
    c.seg = found;
    c.lap = a.lap[found].fetch_add(1, std::memory_order_acq_rel) + 1;
    c.next = 0;
    c.flip = flip;
    a.takes.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// The params region: room for `n` blocks for cursor `c` at `flip`, a segment
// `seg_blocks` blocks long - its own segment, or a new one when it has none,
// too little room left, or its segment was taken by another meanwhile; the
// segment's last flip `flip` either way. `completed()` is read under the
// lock. The blocks are c.next on in segment c.seg; false when no segment is
// free.
template <class Arena, class Cur, class Completed>
bool params_take(Arena& a, std::uint32_t nsegs, std::uint32_t seg_blocks, Cur& c, std::uint32_t n, std::uint64_t flip,
                 std::uint64_t max_age, Completed&& completed) {
    std::lock_guard<std::mutex> lk(a.mu);
    const bool taken_since = c.seg != kNone && a.lap[c.seg].load(std::memory_order_relaxed) != c.lap;
    if (c.seg == kNone || c.next + n > seg_blocks || (taken_since && !LIST_SEGMENTS_MUTANT(1))) {
        if (!take_locked(a, nsegs, c, flip, completed(), max_age)) return false;
    }
    put(a.last_flip[c.seg], flip);
    c.flip = flip;
    return true;
}

// What cb_take gives when no segment is free.
constexpr std::uint64_t kNoRoom = ~0ull;

// The constant-buffer copies: room for `bytes` at `off` (the cursor's next,
// aligned) for cursor `c` at `flip`, a segment `seg_bytes` long - its own
// segment, or a new one when it has none, too little room left, or its
// segment was taken by another meanwhile. The offset in the segment (0 in a
// new one; c.next is past the copy), or kNoRoom when no segment is free.
// `between()` runs between the look at the lap outside the lock and the claim
// under it - a test's other thread; nothing in render.cpp.
template <class Arena, class Cur, class Completed, class Between>
std::uint64_t cb_take(Arena& a, std::uint32_t nsegs, std::uint64_t seg_bytes, Cur& c, std::uint64_t off, std::uint64_t bytes,
                      std::uint64_t flip, std::uint64_t max_age, Completed&& completed, Between&& between) {
    bool fresh = c.seg == kNone || off + bytes > seg_bytes || a.lap[c.seg].load(std::memory_order_acquire) != c.lap;
    between();
    if (!fresh && c.flip != flip) {
        if (LIST_SEGMENTS_MUTANT(2)) {  // (claimed without the lock, on the look before it)
            c.flip = flip;
            put(a.last_flip[c.seg], flip);
        } else {
            // This thread's first copy of a flip. After a rest its segment
            // looks old to the others: a take that claimed it first has moved
            // its lap (seen here: a new one), one after finds it recent.
            std::lock_guard<std::mutex> lk(a.mu);
            if (a.lap[c.seg].load(std::memory_order_relaxed) == c.lap) {
                c.flip = flip;
                put(a.last_flip[c.seg], flip);
            } else {
                fresh = true;
            }
        }
    }
    if (fresh) {
        std::lock_guard<std::mutex> lk(a.mu);
        if (!take_locked(a, nsegs, c, flip, completed(), max_age)) return kNoRoom;
        off = 0;
    }
    c.next = off + bytes;
    return off;
}

}  // namespace list_segments
