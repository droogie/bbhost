// The draw pool's segments (render.cpp, stage 4b.1b): the constant-buffer
// copies' arena (ListCbArena, list_cb_take) and the pool's region of the
// params buffer (ListParamsArena, list_params_take) are each cut into
// segments a pool thread takes whole and fills from its start, for draws it
// commits ahead of the command processor: which recording will read a piece
// is known only at the draw's splice.
//
// One rule for both, the GX tables' arena's (host/gx_tables_ring.h):
// - A segment a thread fills is its own until it takes the next one, however
//   long it is away - a rest at a frame cap lasts minutes, and a thread the
//   system set aside in the middle of a copy comes back to it. Nobody else
//   takes it.
// - One its owner left is taken again once no commit made in it can still be
//   spliced - its last use more than max_age + 2 flips old, or none ever -
//   and every recording one was spliced into has completed.
// - Each take moves the segment's lap, and a commit notes the lap it wrote
//   at. The splice stamps the segment with its recording, then looks at the
//   lap; a take claims the lap, then reads the stamps. So one of the two sees
//   the other: a splice whose segment was taken falls (its draw is drawn in
//   order), a take whose segment was just spliced leaves it.
// - A piece bound again by a later commit of its thread (keep) goes the same
//   way: the segment's last use stamped, then the lap looked at.
//
// Until v0.2.42 both kept no owner. A segment left unused for a rest looked
// old and was taken by another thread; its first owner found out by the lap,
// looked at when it took its next piece - but a thread set aside after that
// look, in the middle of its copy, for longer than the age, wrote on in a
// segment that was another's by then. And the splices looked at the laps
// before they stamped, the takes read the stamps before they moved the laps:
// a splice and a take at the same moment could miss each other.
//
// Pure: tests/list_segments_test.cpp, with the mistakes.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>

// The test's: mistakes to be caught, and another thread's step played between two of these.
#ifdef LIST_SEGMENTS_TEST
extern int g_list_segments_mutant;
void list_segments_step(int at);
#define LIST_SEGMENTS_MUTANT(n) (g_list_segments_mutant == (n))
#define LIST_SEGMENTS_STEP(n) list_segments_step(n)
#else
#define LIST_SEGMENTS_MUTANT(n) false
#define LIST_SEGMENTS_STEP(n) ((void)0)
#endif

namespace list_segments {

constexpr std::uint32_t kNone = ~0u;
constexpr std::uint64_t kNoRoom = ~0ull;

// A pool thread's own place: the segment it owns (kNone: none yet), the lap
// it took it at, where its next piece goes in it, and the flip it last
// stamped as the segment's.
struct Cursor {
    std::uint32_t seg = kNone;
    std::uint64_t lap = 0, next = 0, flip = 0;
};

// The segments' state, kMost of them at most (an arena may use fewer: `nsegs`).
template <std::uint32_t kMost>
struct Arena {
    std::mutex mu;            // the takes
    bool owned[kMost] = {};   // under mu: a thread fills it
    std::uint32_t next = 0;   // under mu: where a take looks first
    std::atomic<std::uint64_t> last_flip[kMost] = {};   // its last use's flip: a piece placed in it, or bound again (0: never)
    std::atomic<std::uint64_t> max_serial[kMost] = {};  // the newest recording a commit of it was spliced into
    std::atomic<std::uint64_t> lap[kMost] = {};         // moved by each take (and each look at it that found it busy)
    std::atomic<std::uint64_t> takes{0}, full{0};

    // Room for `size` at `off` - the cursor's `next`, aligned as its caller
    // wants - in a segment `seg_size` long, for a commit at flip `flip`: in
    // the thread's own segment, or from the start of a new one when it has
    // none or too little room left (`completed`: the recordings completed so
    // far). The offset in segment c.seg, at lap c.lap; kNoRoom when every
    // segment is still wanted (the draw is then drawn in order; the thread
    // keeps the segment it has).
    std::uint64_t take(Cursor& c, std::uint32_t nsegs, std::uint64_t seg_size, std::uint64_t off, std::uint64_t size, std::uint64_t flip,
                       std::uint64_t max_age, std::uint64_t completed) {
        if (size > seg_size) return kNoRoom;
        flip += !flip;  // (a last use of 0 says never)
        if (c.seg == kNone || off + size > seg_size) {
            std::lock_guard<std::mutex> lk(mu);
            if (!take_locked(c, nsegs, flip, max_age, completed)) {
                full.fetch_add(1, std::memory_order_relaxed);
                return kNoRoom;
            }
            off = 0;
        } else if (c.flip != flip) {
            c.flip = flip;
            last_flip[c.seg].store(flip, std::memory_order_relaxed);  // (read by a take once this thread has left it)
        }
        c.next = off + size;
        return off;
    }

    // A piece an earlier commit of this thread placed in segment `seg` at
    // lap `l`, bound again by one at `flip` - the segment may no longer be
    // the thread's. True when it is still that lap: the segment is then left
    // alone as if the piece had been placed at `flip`.
    bool keep(std::uint32_t seg, std::uint64_t l, std::uint64_t flip) {
        flip += !flip;
        bool same = LIST_SEGMENTS_MUTANT(4) && lap[seg].load(std::memory_order_seq_cst) == l;  // (looked at before the stamp)
        LIST_SEGMENTS_STEP(kKeepBegun);
        if (last_flip[seg].load(std::memory_order_acquire) != flip) last_flip[seg].store(flip, std::memory_order_seq_cst);
        LIST_SEGMENTS_STEP(kKeepStamped);
        if (!LIST_SEGMENTS_MUTANT(4)) same = lap[seg].load(std::memory_order_seq_cst) == l;
        return same;
    }

    // Whether segment `seg` is still at lap `l` (a splice's first look).
    bool lap_is(std::uint32_t seg, std::uint64_t l) const { return lap[seg].load(std::memory_order_acquire) == l; }

    // A commit with a piece in segment `seg` at lap `l`, spliced into
    // recording `open` (the one being made): the segment stamped with it,
    // then true when it is still that lap. False: taken again since.
    bool splice(std::uint32_t seg, std::uint64_t l, std::uint64_t open) {
        bool same = LIST_SEGMENTS_MUTANT(3) && lap[seg].load(std::memory_order_seq_cst) == l;  // (looked at before the stamp)
        LIST_SEGMENTS_STEP(kSpliceBegun);
        std::uint64_t cur = max_serial[seg].load(std::memory_order_seq_cst);
        while (cur < open && !max_serial[seg].compare_exchange_weak(cur, open, std::memory_order_seq_cst)) {}
        LIST_SEGMENTS_STEP(kSpliceStamped);
        if (!LIST_SEGMENTS_MUTANT(3)) same = lap[seg].load(std::memory_order_seq_cst) == l;
        return same;
    }

    // Where the test's other thread steps in.
    enum Step : int { kTakeBegun, kTakeClaimed, kSpliceBegun, kSpliceStamped, kKeepBegun, kKeepStamped };

private:
    // Under mu: a new segment for `c`, its old one left (it ages from its last use).
    bool take_locked(Cursor& c, std::uint32_t nsegs, std::uint64_t flip, std::uint64_t max_age, std::uint64_t completed) {
        const auto recent = [&](std::uint64_t last) { return last && last + max_age + 2 >= flip && !LIST_SEGMENTS_MUTANT(5); };
        for (std::uint32_t k = 0; k < nsegs; ++k) {
            const std::uint32_t s = (next + k) % nsegs;
            if (LIST_SEGMENTS_MUTANT(1) ? s == c.seg : owned[s]) continue;  // (mutant 1: an owner's segment is taken once it looks old)
            if (recent(last_flip[s].load(std::memory_order_relaxed))) continue;
            std::uint64_t last = 0, serial = 0;
            const auto stamps = [&] {
                last = last_flip[s].load(std::memory_order_seq_cst);
                serial = max_serial[s].load(std::memory_order_seq_cst);
            };
            if (LIST_SEGMENTS_MUTANT(2)) stamps();  // (read before the claim)
            LIST_SEGMENTS_STEP(kTakeBegun);
            // The lap claimed before the stamps are read: above.
            const std::uint64_t l = lap[s].fetch_add(1, std::memory_order_seq_cst) + 1;
            LIST_SEGMENTS_STEP(kTakeClaimed);
            if (!LIST_SEGMENTS_MUTANT(2)) stamps();
            // (A segment never used has no recording to wait for; one used and never spliced has 0, the first.)
            if (recent(last) || (serial >= completed + (last ? 0 : 1) && !LIST_SEGMENTS_MUTANT(6))) continue;
            if (c.seg != kNone) owned[c.seg] = false;
            owned[s] = true;
            next = (s + 1) % nsegs;
            last_flip[s].store(flip, std::memory_order_release);
            max_serial[s].store(0, std::memory_order_relaxed);
            c = Cursor{s, l, 0, flip};
            takes.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
};

}  // namespace list_segments
