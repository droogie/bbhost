// The draw pool's segment takes (host/list_segments.h), without the game: two
// arenas shaped as render.cpp's - the constant-buffer copies' (a segment's
// last flip atomic) and the params region's (kept under the lock) - and pool
// threads' cursors taking pieces of them flip by flip.
//
// After every take that gives room, the room is in the cursor's segment at
// that segment's lap: no piece is ever handed out in a segment another
// thread has taken since. A segment is taken again only once it is old (its
// last use more than max_age + 2 flips back, or never used) and every
// recording a commit of it was spliced into has completed; a thread's pieces
// follow each other in its segment until it is full; a full arena gives no
// room.
//
// The two faults the takes had, each caught:
// 1. the params region not looking at its segment's lap: a thread back from
//    a rest went on at its old place in a segment another had taken;
// 2. the constant-buffer copies looking at the lap outside the lock and
//    claiming the segment for the flip after it: a take in between (played
//    here by cb_take's `between`) took the segment as well.
#define LIST_SEGMENTS_MUTANTS
#include "host/list_segments.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>

int g_list_segments_mutant = 0;

namespace {

int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    if (!g_list_segments_mutant) std::printf("FAIL: %s\n", what);
}

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using list_segments::kNone;
using list_segments::kNoRoom;

constexpr u64 kMaxAge = 4;  // render.cpp's kListMaxAge
constexpr u32 kSegs = 4;

// The constant-buffer copies' arena (ListCbArena): its last flips atomic, stored without the lock by a thread's
// copies within a flip.
struct CbArena {
    std::mutex mu;
    std::atomic<u64> last_flip[kSegs] = {};
    std::atomic<u64> max_serial[kSegs] = {};
    std::atomic<u64> lap[kSegs] = {};
    u32 next = 0;
    std::atomic<u64> takes{0};
};
// The params region (ListParamsArena): its last flips kept under the lock.
struct ParamsArena {
    std::mutex mu;
    u64 last_flip[kSegs] = {};
    std::atomic<u64> max_serial[kSegs] = {};
    std::atomic<u64> lap[kSegs] = {};
    u32 next = 0;
    std::atomic<u64> takes{0};
};

u64 g_completed = 0;  // the recordings completed (g_completed_submits_seen)
u64 completed() { return g_completed; }

// list_params_take: `n` blocks of a segment of `seg_blocks`, the first's index in the region, or kNoRoom.
using PCursor = list_segments::Cursor<u32>;
constexpr u32 kSegBlocks = 64;
u64 params(ParamsArena& a, PCursor& c, u32 n, u64 flip) {
    if (!list_segments::params_take(a, kSegs, kSegBlocks, c, n, flip, kMaxAge, completed)) return kNoRoom;
    const u64 first = static_cast<u64>(c.seg) * kSegBlocks + c.next;
    c.next += n;
    return first;
}
// list_cb_take: `bytes` of a segment of kSegBytes, 256-aligned after the last, or kNoRoom; `between` as cb_take's.
using CCursor = list_segments::Cursor<u64>;
constexpr u64 kSegBytes = 4096;
u64 cb(CbArena& a, CCursor& c, u64 bytes, u64 flip, const std::function<void()>& between = [] {}) {
    const u64 off = list_segments::cb_take(a, kSegs, kSegBytes, c, (c.next + 255) & ~u64{255}, bytes, flip, kMaxAge, completed, between);
    return off == kNoRoom ? kNoRoom : c.seg * kSegBytes + off;
}

// The room just given is the cursor's, at its segment's lap now.
template <class Arena, class Cur>
bool owns(const Arena& a, const Cur& c) {
    return c.seg != kNone && a.lap[c.seg].load() == c.lap;
}

void params_cases() {
    {
        // Pieces follow each other in a segment; a second thread takes another; a full segment, a new one.
        g_completed = 0;
        ParamsArena a;
        PCursor t, u;
        check(params(a, t, 10, 1) == 0, "the first take: segment 0 from its start");
        check(params(a, t, 10, 1) == 10, "the next piece follows the first");
        check(params(a, u, 5, 1) == kSegBlocks, "another thread: a segment of its own (1)");
        check(params(a, t, kSegBlocks - 20, 1) == 20, "the rest of segment 0 fits");
        check(params(a, t, 1, 1) == 2 * kSegBlocks, "segment 0 full: a new one (2)");
        check(owns(a, t) && owns(a, u), "both at their segments' laps");
        PCursor v, w;
        check(params(a, v, 1, 1) == 3 * kSegBlocks, "the last segment");
        check(params(a, w, 1, 1) == kNoRoom, "every segment recent: no room");
        check(params(a, w, 1, 1 + kMaxAge + 2) == kNoRoom, "max_age + 2 flips on: still recent");
        // Old, but a recording a commit of it was spliced into has not completed.
        a.max_serial[0].store(5);
        g_completed = 5;
        check(params(a, w, 1, 1 + kMaxAge + 3) != 0 && w.seg != 0, "an old segment whose recordings run is not taken");
        g_completed = 6;
        PCursor x;
        a.next = 0;
        check(params(a, x, 1, 1 + kMaxAge + 3) == 0 && x.lap == 2, "... and taken once they have completed, its lap moved");
    }
    {
        // A rest: four threads in four segments at flip 1; two of them work on to flip 19, two rest. A fifth thread
        // at flip 20 takes the first resting one's segment (old by then); that thread, back at flip 21, takes a new
        // one - the other resting one's - never its old place in the fifth's.
        g_completed = 100;
        ParamsArena a;
        PCursor rester, busy1, busy2, rester2, late;
        params(a, rester, 10, 1);
        params(a, busy1, 10, 1);
        params(a, busy2, 10, 1);
        params(a, rester2, 10, 1);
        check(rester.seg == 0 && busy1.seg == 1 && busy2.seg == 2 && rester2.seg == 3, "four segments, one a thread");
        params(a, busy1, 1, 19);
        params(a, busy2, 1, 19);
        const u64 got = params(a, late, 4, 20);
        check(got == 0 && late.seg == 0 && owns(a, late), "after the rest a new thread takes the old segment 0 from its start");
        const u64 back = params(a, rester, 4, 21);
        check(back != kNoRoom && owns(a, rester), "the thread back from its rest takes room at its segment's lap");
        check(rester.seg != late.seg, "... in a segment other than the one taken from it");
        check(back < late.seg * kSegBlocks || back >= (late.seg + 1) * kSegBlocks, "... no block of it in the other's segment");
        check(rester.seg == 3 && back == 3 * kSegBlocks, "... the other old one, from its start");
    }
}

void cb_cases() {
    {
        // Copies follow each other 256-aligned; a flip later the segment is kept and claimed for the flip.
        g_completed = 0;
        CbArena a;
        CCursor t, u;
        check(cb(a, t, 100, 1) == 0, "the first copy: segment 0 from its start");
        check(cb(a, t, 100, 1) == 256, "the next copy, 256-aligned after it");
        check(cb(a, u, 10, 1) == kSegBytes, "another thread: a segment of its own");
        check(cb(a, t, 100, 2) == 512 && a.last_flip[0].load() == 2, "a flip later: the same segment, claimed for the flip");
        check(cb(a, t, kSegBytes, 2) == 2 * kSegBytes, "no room left: a new segment");
        check(owns(a, t) && owns(a, u), "both at their segments' laps");
    }
    {
        // A rest: the copier's segment, old after it, taken by another thread; the copier back takes a new one.
        g_completed = 100;
        CbArena a;
        CCursor rester, busy1, busy2, rester2, late;
        cb(a, rester, 100, 1);
        cb(a, busy1, 100, 1);
        cb(a, busy2, 100, 1);
        cb(a, rester2, 100, 1);
        cb(a, busy1, 100, 19);
        cb(a, busy2, 100, 19);
        check(cb(a, late, 100, 20) == 0 && late.seg == 0, "after the rest a new thread takes the old segment 0 from its start");
        const u64 back = cb(a, rester, 100, 21);
        check(back != kNoRoom && owns(a, rester) && rester.seg != late.seg, "the copier back from its rest copies into a new segment");
    }
    {
        // The take between the look and the claim: the copier back from its rest looks at its segment's lap (not
        // moved yet), then another thread's take finds the segment old and takes it, then the copier claims it for
        // the flip. The claim must see the take: a new segment, never its old place in the other's.
        g_completed = 100;
        CbArena a;
        CCursor rester, busy1, busy2, rester2, late;
        cb(a, rester, 100, 1);
        cb(a, busy1, 100, 1);
        cb(a, busy2, 100, 1);
        cb(a, rester2, 100, 1);
        cb(a, busy1, 100, 19);
        cb(a, busy2, 100, 19);
        u64 late_at = kNoRoom;
        bool once = false;
        const u64 back = cb(a, rester, 100, 21, [&] {
            if (once) return;
            once = true;
            late_at = cb(a, late, 100, 21);  // the other thread, between the look and the claim
        });
        check(late_at == 0 && late.seg == 0 && owns(a, late), "the other thread took segment 0 between the look and the claim");
        check(back != kNoRoom && owns(a, rester), "the copier's room is at its segment's lap");
        check(rester.seg != late.seg, "... in a segment other than the one taken between");
        check(back < late.seg * kSegBytes || back >= (late.seg + 1) * kSegBytes, "... no byte of it in the other's segment");
        // And with no take between, a claim keeps the segment.
        CCursor keep;
        cb(a, keep, 100, 30);
        const u32 had = keep.seg;
        check(cb(a, keep, 100, 31, [] {}) == had * kSegBytes + 256 && keep.seg == had, "no take between: the segment kept");
    }
}

void cases() {
    params_cases();
    cb_cases();
}

}  // namespace

int main() {
    cases();
    int failed = g_failed;
    static const char* const kMistakes[2] = {
        "the params region not looking at its segment's lap (a segment taken during a rest written on)",
        "the constant-buffer copies' segment claimed for the flip outside the lock, after the look at its lap",
    };
    for (int m = 1; m <= 2; ++m) {
        g_failed = 0;
        g_list_segments_mutant = m;
        cases();
        g_list_segments_mutant = 0;
        if (g_failed == 0) {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistakes[m - 1]);
            ++failed;
        } else {
            std::printf("mistake %d (%s) caught: %d checks failed\n", m, kMistakes[m - 1], g_failed);
        }
    }
    std::printf(failed ? "list_segments_test: %d failed\n" : "list_segments_test: ok\n", failed);
    return failed ? 1 : 0;
}
