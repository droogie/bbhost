// The staged rings' bookkeeping (host/staged_rings.h), without a GPU: a ring
// as the constant-buffer copies' and the vertex copies' are (a bump cursor,
// 256-byte pieces, laps, a segment entered in a new lap waiting for the
// recording that last read it) and the draw pool's arena (segments one owner
// fills ahead of the recordings its commits are spliced into, in any order,
// taken again once every recording one was spliced into has completed),
// driven through recordings against a model of the GPU: a submission's copies
// run when it starts - possibly while earlier submissions still read, as no
// barrier comes before them - and its draws read the ring's video memory when
// it completes.
//
// Checked: every byte a draw reads holds what the CPU wrote for it; a copy
// writes no byte of a piece twice in one lap (a reader may still be on it);
// a submission's copies never overlap one another; a recording's bump pieces
// go across as one copy a lap; the placement by device and switch, and once
// the device is made by whether the copies got their transfer queue.
//
// The mistakes, each caught: a join across a gap that can hold another
// piece; spans apart by padding not joined; overlapping spans not made one;
// spans kept past their submission; a segment's mark kept into a new
// lap; a mark read as 0; a mark not moved; a span past a mark joined to the
// one below it across a gap; the rings staged on a card without a transfer
// queue; such a card's rings put in host memory, not v0.2.40's placement; the
// rings staged with no switch given (staging is off by default).
#define STAGED_RINGS_MUTANTS
#include "host/staged_rings.h"

#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <vector>

int g_staged_rings_mutant = 0;

namespace {

int g_failed = 0;
int g_said = 0;
// Under a mistake, a case stops once it is plainly caught (its later rounds would only cost time).
bool caught_enough() { return g_staged_rings_mutant && g_failed > 200; }
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    if (!g_staged_rings_mutant && g_said++ < 20) std::printf("FAIL: %s\n", what);
}

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using staged_rings::Marks;
using staged_rings::Placement;
using staged_rings::Span;
using staged_rings::Spans;

std::vector<Span> taken(Spans& s) {
    std::vector<Span> out;
    s.take([&](const Span& x) { out.push_back(x); });
    return out;
}

void span_cases() {
    {
        // A bump allocator's pieces, 256-aligned after each other: one span.
        Spans s;
        s.add(0, 100);
        s.add(256, 300);
        s.add(768, 10);
        const auto v = taken(s);
        check(v.size() == 1 && v[0].at == 0 && v[0].end() == 778, "pieces apart by padding go across as one copy");
        check(s.empty() || g_staged_rings_mutant, "the spans are empty after their submission");
    }
    {
        // A gap of a whole aligned piece or more: two copies.
        Spans s;
        s.add(0, 100);
        s.add(512, 8);
        const auto v = taken(s);
        check(v.size() == 2 && v[0].end() == 100 && v[1].at == 512, "a gap that can hold another piece keeps two spans");
    }
    {
        // Out of order (draw contexts' chunks folded at the submission), with an overlap: sorted, made one.
        Spans s, ctx;
        s.add(4096, 200);
        ctx.add(1024, 100);
        ctx.add(1024, 300);  // the same range noted again, longer
        ctx.add(8192, 64);
        s.append(ctx);
        check(ctx.empty(), "a context's spans are emptied into the ring's");
        s.add(1200, 3000);  // overlaps the first two
        const auto v = taken(s);
        bool apart = true;
        for (std::size_t i = 1; i < v.size(); ++i) apart = apart && v[i].at > v[i - 1].end();
        check(apart, "the copies of one submission never overlap, in order");
        check(v.size() == 2 && v[0].at == 1024 && v[0].end() == 4296 && v[1].at == 8192, "overlapping and padded spans made one");
    }
    {
        // A span past a pool segment's mark: never joined to the span below it across a gap, only when touching.
        Spans s;
        s.add(0, 1900);
        s.add(2000, 50, true);
        auto v = taken(s);
        check(v.size() == 2 && v[1].at == 2000 && v[1].exact, "an exact span keeps its start");
        s.add(0, 2000);
        s.add(2000, 50, true);
        v = taken(s);
        check(v.size() == 1 && v[0].at == 0 && v[0].end() == 2050, "an exact span touching the one below joins it");
        // And its own end may join a span above across padding.
        s.add(2000, 50, true);
        s.add(2100, 50);
        v = taken(s);
        check(v.size() == 1 && v[0].at == 2000 && v[0].exact, "the span above joins an exact span across padding");
    }
    {
        // Marks: a lap's segment goes across up to each spliced commit's end, once.
        Marks<4> m;
        Span a = m.advance(1, 7, 300);
        check(a.at == 0 && a.bytes == 300 && !a.exact, "a segment's first commit: from its start");
        a = m.advance(1, 7, 200);
        check(a.bytes == 0, "an earlier commit spliced after a later one: nothing more");
        a = m.advance(1, 7, 900);
        check(a.at == 300 && a.bytes == 600 && a.exact, "the next: from the mark, exact");
        a = m.advance(1, 8, 100);
        check(a.at == 0 && a.bytes == 100, "a new lap: from the segment's start");
        check(m.advance(9, 1, 10).bytes == 0, "no such segment: nothing");
    }
}

void placement_cases() {
    using staged_rings::decide;
    check(decide(false, nullptr, nullptr) == Placement::kVramByBudget, "a discrete GPU: v0.2.40's placement by default");
    check(decide(false, "", "") == Placement::kVramByBudget, "empty switches: unset");
    check(decide(false, "1", nullptr) == Placement::kStaged, "BBHOST_RINGS_STAGED=1: staged");
    check(decide(true, nullptr, nullptr) == Placement::kDirect, "an integrated GPU: its direct placement");
    check(decide(true, "1", nullptr) == Placement::kDirect, "an integrated GPU stays direct with BBHOST_RINGS_STAGED=1");
    check(decide(false, "0", nullptr) == Placement::kVramByBudget, "BBHOST_RINGS_STAGED=0: v0.2.40's");
    check(decide(false, "compare", nullptr) == Placement::kStagedCompare, "=compare");
    check(decide(false, "queue", nullptr) == Placement::kStaged && staged_rings::on_queue("queue"), "=queue: staged, on its queue");
    check(decide(false, "queue-compare", nullptr) == Placement::kStagedCompare && staged_rings::on_queue("queue-compare"), "=queue-compare");
    check(staged_rings::on_queue(nullptr) && staged_rings::on_queue("") && staged_rings::on_queue("1") && staged_rings::on_queue("compare"),
          "staged, the copies' own queue unless the graphics queue is asked for");
    check(decide(false, "graphics", nullptr) == Placement::kStaged && !staged_rings::on_queue("graphics"), "=graphics: the graphics queue's");
    check(decide(false, "graphics-compare", nullptr) == Placement::kStagedCompare && !staged_rings::on_queue("graphics-compare"),
          "=graphics-compare");
    check(decide(false, nullptr, "0") == Placement::kHost, "BBHOST_RINGS_IN_VRAM=0: host memory");
    check(decide(false, "1", "1") == Placement::kVramForced, "BBHOST_RINGS_IN_VRAM=1 over the new switch");
    check(decide(true, nullptr, "1") == Placement::kVramForced, "BBHOST_RINGS_IN_VRAM=1 on an integrated GPU, as before");
    check(staged_rings::staged(Placement::kStagedCompare) && !staged_rings::staged(Placement::kDirect), "staged()");
    check(staged_rings::offered_to_bar(Placement::kVramByBudget) && !staged_rings::offered_to_bar(Placement::kStaged) &&
              !staged_rings::offered_to_bar(Placement::kHost),
          "offered_to_bar()");

    // Once the device is made: staged only with the copies' own queue, unless the graphics queue's was asked for.
    using staged_rings::settle;
    const auto final_of = [](bool integrated, const char* staged_env, const char* in_vram_env, bool own_queue) {
        return settle(decide(integrated, staged_env, in_vram_env), staged_env, own_queue);
    };
    check(final_of(false, nullptr, nullptr, true) == Placement::kVramByBudget, "by default v0.2.40's placement, a transfer queue or not");
    check(final_of(false, "1", nullptr, true) == Placement::kStaged, "=1 on a card with a transfer queue: staged");
    check(final_of(false, "1", nullptr, false) == Placement::kVramByBudget, "=1 on a card without one: v0.2.40's placement");
    check(staged_rings::offered_to_bar(final_of(false, "1", nullptr, false)), "without one: offered to video memory the CPU writes");
    check(final_of(false, "compare", nullptr, true) == Placement::kStagedCompare, "=compare with the queue");
    check(final_of(false, "compare", nullptr, false) == Placement::kVramByBudget, "=compare without it: placed as before");
    check(final_of(false, "queue", nullptr, false) == Placement::kVramByBudget, "=queue without it: placed as before");
    check(final_of(false, "queue-compare", nullptr, false) == Placement::kVramByBudget, "=queue-compare without it: placed as before");
    check(final_of(false, "graphics", nullptr, false) == Placement::kStaged, "=graphics: staged without the queue");
    check(final_of(false, "graphics-compare", nullptr, false) == Placement::kStagedCompare, "=graphics-compare: staged and compared");
    check(final_of(false, "graphics", nullptr, true) == Placement::kStaged, "=graphics on a card with the queue: staged");
    check(final_of(false, "0", nullptr, true) == Placement::kVramByBudget && final_of(false, "0", nullptr, false) == Placement::kVramByBudget,
          "=0: v0.2.40's either way");
    check(final_of(true, nullptr, nullptr, false) == Placement::kDirect && final_of(true, nullptr, nullptr, true) == Placement::kDirect,
          "an integrated GPU: direct either way");
    check(final_of(true, "graphics", nullptr, false) == Placement::kDirect, "an integrated GPU: =graphics changes nothing");
    check(final_of(false, nullptr, "0", false) == Placement::kHost && final_of(false, "graphics", "0", true) == Placement::kHost,
          "BBHOST_RINGS_IN_VRAM=0: host memory either way");
    check(final_of(false, nullptr, "1", false) == Placement::kVramForced, "BBHOST_RINGS_IN_VRAM=1: forced either way");
}

// ---- The GPU model -----------------------------------------------------------
// Submissions start and complete in order; one may start (its copies run)
// before the one before it completes (its draws read at completion).
struct Gpu {
    std::vector<std::uint8_t> stage, dev;
    // Per byte: the piece written there in its lap (0: padding), and whether that lap's bytes went across.
    std::vector<u64> piece_of;
    std::vector<std::uint8_t> copied;
    struct Read {
        u64 at, bytes, piece;
        std::vector<std::uint8_t> want;
    };
    struct Sub {
        std::vector<Span> copies;
        std::vector<Read> reads;
    };
    std::deque<Sub> subs;  // submitted, not completed; [0, started) started
    std::size_t started = 0;
    u64 next = 0;       // the next submission's serial
    u64 completed = 0;  // submissions completed (serials below it)
    std::mt19937_64 rng;
    explicit Gpu(u64 bytes, u64 seed) : stage(bytes), dev(bytes, 0xee), piece_of(bytes), copied(bytes), rng(seed) {}

    void start_one() {
        Sub& s = subs[started++];
        for (std::size_t i = 0; i < s.copies.size(); ++i) {
            const Span& c = s.copies[i];
            if (i) check(c.at > s.copies[i - 1].end(), "a submission's copies are apart (and in order)");
            check(c.end() <= dev.size(), "a copy inside the ring");
            bool twice = false;
            for (u64 b = c.at; b < c.end() && b < dev.size(); ++b) {
                if (piece_of[b]) {
                    twice = twice || copied[b];
                    copied[b] = 1;
                }
                dev[b] = stage[b];
            }
            check(!twice, "no byte of a piece is copied twice in its lap (a draw may still read it)");
        }
    }
    void complete_one() {
        Sub& s = subs.front();
        for (const Read& r : s.reads) {
            bool same = true;
            for (u64 k = 0; k < r.bytes; ++k) same = same && dev[r.at + k] == r.want[k];
            check(same, "a draw reads the bytes the CPU wrote for it");
        }
        subs.pop_front();
        --started;
        ++completed;
    }
    // One step of the GPU's own pace: start the next, or complete the oldest started.
    void step() {
        const bool can_start = started < subs.size(), can_complete = started > 0;
        if (!can_start && !can_complete) return;
        if (can_start && (!can_complete || (rng() & 1))) start_one();
        else complete_one();
    }
    void until_completed(u64 serial) {  // serial completed
        while (completed <= serial && !subs.empty()) {
            if (started == 0) start_one();
            else complete_one();
        }
    }
    void submit(Sub s) {
        subs.push_back(std::move(s));
        ++next;
    }
    // A ring's range entered in a new lap: what lay there before is gone (its readers have completed).
    void clear_lap(u64 at, u64 bytes) {
        for (u64 b = at; b < at + bytes && b < dev.size(); ++b) {
            piece_of[b] = 0;
            copied[b] = 0;
        }
    }
    // A piece written by the CPU now: new bytes, its lap's bytes not yet across.
    void write(u64 at, u64 bytes, u64 piece, Read& r) {
        r.at = at;
        r.bytes = bytes;
        r.piece = piece;
        r.want.resize(bytes);
        for (u64 k = 0; k < bytes; ++k) {
            stage[at + k] = static_cast<std::uint8_t>(rng());
            r.want[k] = stage[at + k];
            piece_of[at + k] = piece;
            copied[at + k] = 0;
        }
    }
};

// The constant-buffer copies' ring (or the vertex copies'): a bump cursor in
// 256-byte pieces, segments stamped with the recording that last took from
// them, a segment entered in a new lap waiting for that recording.
void bump_ring_case(u64 seed) {
    constexpr u64 kRing = 64 << 10, kSeg = 4 << 10;
    constexpr u64 kSlotsAhead = 6;  // a recording's slot retires this many submissions on
    Gpu gpu(kRing, seed);
    Spans spans;
    u64 cursor = 0, lap = 1, pieces = 0;
    u64 seg_lap[kRing / kSeg] = {}, seg_serial[kRing / kSeg] = {};
    for (u64 rec = 0; rec < 2000 && !caught_enough(); ++rec) {
        if (rec >= kSlotsAhead) gpu.until_completed(rec - kSlotsAhead);  // its slot's last submission retired
        Gpu::Sub sub;
        const int takes = 1 + static_cast<int>(gpu.rng() % 6);
        u64 laps_entered = 1;
        for (int t = 0; t < takes; ++t) {
            const u64 n = 1 + gpu.rng() % 1500;
            if (cursor + n + 256 > kRing) {
                cursor = 0;
                ++lap;
                ++laps_entered;
            }
            const u64 a = (cursor + 255) & ~u64{255};
            for (u64 s = a / kSeg; s <= (a + n - 1) / kSeg; ++s) {
                if (seg_lap[s] != lap) {
                    if (seg_lap[s]) gpu.until_completed(seg_serial[s]);
                    seg_lap[s] = lap;
                    gpu.clear_lap(s * kSeg, kSeg);
                }
                seg_serial[s] = rec;
            }
            cursor = a + n;
            Gpu::Read r;
            gpu.write(a, n, ++pieces, r);
            sub.reads.push_back(std::move(r));
            spans.add(a, n);
        }
        // Now and then a draw reads a piece of its own recording again (a shared copy): nothing more to note.
        if (gpu.rng() % 4 == 0) sub.reads.push_back(sub.reads.front());
        spans.take([&](const Span& c) { sub.copies.push_back(c); });
        check(sub.copies.size() <= laps_entered, "a recording's bump pieces go across as one copy a lap");
        gpu.submit(std::move(sub));
        for (int k = static_cast<int>(gpu.rng() % 3); k > 0; --k) gpu.step();
    }
    gpu.until_completed(gpu.next - 1);
}

// The pool's arena: segments one owner fills from its start, its commits
// spliced later into the open recording in any order (or never, too old),
// each noting how far into each segment it reads - its own pieces, and now
// and then a piece an earlier commit of its owner made in an older segment.
// A segment is taken again once none of its commits can still be spliced and
// every recording one was spliced into has completed.
void arena_case(u64 seed) {
    constexpr u32 kSegs = 12;
    constexpr u64 kSegBytes = 2048, kArena = kSegs * kSegBytes;
    constexpr u64 kBase = 4096;  // the arena's place in the ring (the ring's own part below it)
    Gpu gpu(kBase + kArena, seed);
    Spans spans;
    Marks<kSegs> marks;
    u64 seg_lap[kSegs] = {}, max_serial[kSegs] = {}, live[kSegs] = {}, pieces = 0;
    bool owned[kSegs] = {};
    struct Owner {
        int seg = -1;
        u64 lap = 0, next = 0;
        u64 last_seg = 0, last_lap = 0, last_at = 0, last_bytes = 0;  // its last copy (to share)
        bool has_last = false;
    } owners[2];
    struct Commit {
        int owner;
        u64 born;
        std::vector<Gpu::Read> reads;
        u32 seg[4];
        u64 lap[4], end[4];
        int n = 0;
        // (A segment it notes is held from being taken again from then on: live, as a young commit's is.)
        void note(u32 s, u64 l, u64 e, u64* live) {
            for (int k = 0; k < n; ++k) {
                if (seg[k] == s && lap[k] == l) {
                    end[k] = std::max(end[k], e);
                    return;
                }
            }
            seg[n] = s;
            lap[n] = l;
            end[n++] = e;
            ++live[s];
        }
    };
    std::vector<Commit> ready;
    const auto take_segment = [&](Owner& o) -> bool {
        for (u32 k = 0; k < kSegs; ++k) {
            const u32 s = static_cast<u32>((gpu.rng() + k) % kSegs);
            // Not owned, no commit of it still to splice, and every recording one was spliced into completed.
            if (owned[s] || live[s] || (seg_lap[s] && max_serial[s] >= gpu.completed)) continue;
            if (o.seg >= 0) owned[o.seg] = false;
            owned[s] = true;
            o.seg = static_cast<int>(s);
            o.lap = ++seg_lap[s];
            o.next = 0;
            max_serial[s] = 0;
            gpu.clear_lap(kBase + s * kSegBytes, kSegBytes);
            return true;
        }
        return false;
    };
    for (u64 rec = 0; rec < 3000 && !caught_enough(); ++rec) {
        if (rec >= 6) gpu.until_completed(rec - 6);
        Gpu::Sub sub;
        // The owners commit a few draws each.
        for (Owner& o : owners) {
            for (int d = static_cast<int>(gpu.rng() % 3); d > 0; --d) {
                Commit c;
                c.owner = static_cast<int>(&o - owners);
                c.born = rec;
                const int copies = 1 + static_cast<int>(gpu.rng() % 3);
                bool ok = true;
                for (int k = 0; k < copies && ok; ++k) {
                    if (o.has_last && gpu.rng() % 5 == 0 && seg_lap[o.last_seg] == o.last_lap) {
                        // A copy its owner made for an earlier commit, bound again (list_cb_keep).
                        Gpu::Read r;
                        r.at = kBase + o.last_seg * kSegBytes + o.last_at;
                        r.bytes = o.last_bytes;
                        r.piece = gpu.piece_of[r.at];
                        r.want.assign(gpu.stage.begin() + static_cast<long>(r.at), gpu.stage.begin() + static_cast<long>(r.at + r.bytes));
                        c.reads.push_back(std::move(r));
                        c.note(static_cast<u32>(o.last_seg), o.last_lap, o.last_at + o.last_bytes, live);
                        continue;
                    }
                    const u64 n = 1 + gpu.rng() % 700;
                    u64 off = (o.next + 255) & ~u64{255};
                    if (o.seg < 0 || off + n > kSegBytes || seg_lap[o.seg] != o.lap) {
                        if (!take_segment(o)) {
                            ok = false;
                            break;
                        }
                        off = 0;
                    }
                    o.next = off + n;
                    Gpu::Read r;
                    gpu.write(kBase + static_cast<u64>(o.seg) * kSegBytes + off, n, ++pieces, r);
                    c.reads.push_back(std::move(r));
                    c.note(static_cast<u32>(o.seg), o.lap, off + n, live);
                    o.last_seg = static_cast<u64>(o.seg);
                    o.last_lap = o.lap;
                    o.last_at = off;
                    o.last_bytes = n;
                    o.has_last = true;
                }
                if (!ok) {
                    for (int k = 0; k < c.n; ++k) --live[c.seg[k]];
                    continue;
                }
                ready.push_back(std::move(c));
            }
        }
        // The command processor splices some of the ready commits, in any order; ones too old fall.
        for (std::size_t i = 0; i < ready.size();) {
            Commit& c = ready[i];
            const bool old = rec > c.born + 8;
            if (!old && gpu.rng() % 3 != 0) {
                ++i;
                continue;
            }
            bool fell = old;
            for (int k = 0; k < c.n && !fell; ++k) fell = seg_lap[c.seg[k]] != c.lap[k];
            if (!fell) {
                for (int k = 0; k < c.n; ++k) {
                    const Span s = marks.advance(c.seg[k], c.lap[k], c.end[k]);
                    spans.add(kBase + c.seg[k] * kSegBytes + s.at, s.bytes, s.exact);
                    max_serial[c.seg[k]] = std::max(max_serial[c.seg[k]], rec);
                }
                for (Gpu::Read& r : c.reads) sub.reads.push_back(std::move(r));
            }
            for (int k = 0; k < c.n; ++k) --live[c.seg[k]];
            ready[i] = std::move(ready.back());
            ready.pop_back();
        }
        spans.take([&](const Span& c) { sub.copies.push_back(c); });
        gpu.submit(std::move(sub));
        for (int k = static_cast<int>(gpu.rng() % 3); k > 0; --k) gpu.step();
    }
    gpu.until_completed(gpu.next - 1);
}

// A span past a segment's mark, below which the segment's head went across
// earlier, right above a nearly full segment: the two must stay apart.
void exact_case() {
    constexpr u64 kSegBytes = 2048;
    Gpu gpu(2 * kSegBytes, 3);
    Marks<2> marks;
    Spans spans;
    // Recording 0: segment 1's first commit, [0, 100) of it.
    Gpu::Read r0;
    gpu.write(kSegBytes, 100, 1, r0);
    Gpu::Sub s0;
    Span a = marks.advance(1, 1, 100);
    spans.add(kSegBytes + a.at, a.bytes, a.exact);
    spans.take([&](const Span& c) { s0.copies.push_back(c); });
    s0.reads.push_back(r0);
    gpu.submit(s0);
    gpu.start_one();  // its copy ran; its draws still read
    // Recording 1: segment 0 nearly full [0, 1990), and segment 1's next commit [256, 300).
    Gpu::Read r1, r2;
    gpu.write(0, 1990, 2, r1);
    gpu.write(kSegBytes + 256, 44, 3, r2);
    Gpu::Sub s1;
    a = marks.advance(0, 1, 1990);
    spans.add(a.at, a.bytes, a.exact);
    a = marks.advance(1, 1, 300);
    spans.add(kSegBytes + a.at, a.bytes, a.exact);
    spans.take([&](const Span& c) { s1.copies.push_back(c); });
    s1.reads.push_back(r1);
    s1.reads.push_back(r2);
    gpu.submit(s1);
    gpu.start_one();
    gpu.until_completed(1);
}

void cases() {
    span_cases();
    placement_cases();
    for (u64 seed = 1; seed <= 6; ++seed) bump_ring_case(seed);
    for (u64 seed = 11; seed <= 16; ++seed) arena_case(seed);
    exact_case();
}

}  // namespace

int main() {
    cases();
    int failed = g_failed;
    static const char* const kMistakes[11] = {
        "spans joined across a gap that can hold another recording's piece",
        "spans apart by padding only not joined at the submission",
        "overlapping spans not made one at the submission",
        "a submission's spans kept for the next",
        "a pool segment's mark kept into its new lap",
        "a pool segment's mark read as 0",
        "a pool segment's mark not moved",
        "a span past a mark joined to the span below it across a gap",
        "the rings staged on a card without a transfer queue",
        "a card without a transfer queue given host memory, not v0.2.40's placement",
        "the rings staged with no switch given",
    };
    for (int m = 1; m <= 11; ++m) {
        g_failed = 0;
        g_staged_rings_mutant = m;
        cases();
        g_staged_rings_mutant = 0;
        if (g_failed == 0) {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistakes[m - 1]);
            ++failed;
        } else {
            std::printf("mistake %d (%s) caught: %d checks failed\n", m, kMistakes[m - 1], g_failed);
        }
    }
    std::printf(failed ? "staged_rings_test: %d failed\n" : "staged_rings_test: ok\n", failed);
    return failed ? 1 : 0;
}
