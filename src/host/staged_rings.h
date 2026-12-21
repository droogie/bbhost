// The rings the CPU writes and the shaders read every draw - the params
// blocks, the constant-buffer copies (with the draw pool's arena), the
// rewritten vertex data and the middleware's geometry - staged on a discrete
// GPU when BBHOST_RINGS_STAGED asks (gpu.cpp staged_rings_submit_locked; by
// default they keep v0.2.40's placement, see below): each ring is device-local memory
// nobody maps, the CPU writes a host-memory copy of it at the same offsets,
// and the ranges each submission's recording wrote are copied across before
// its draws, on a transfer queue of their own (the card's copy engine, beside
// the graphics queue's work: the submission waits for them on a timeline).
// No shader reads memory the CPU maps, video memory or host memory. A card
// without such a queue keeps v0.2.40's placement (settle below);
// BBHOST_RINGS_STAGED=graphics stages the rings all the same, their copies
// ahead of each submission's work on the graphics queue with one barrier
// between them and every read.
//
// Why it was made: with the rings in video memory the CPU writes (the BAR),
// an RTX 3070 Ti Laptop GPU under Windows lost the device in 5 of 1,484
// loading screens, each in a draw reading these rings; in host memory 0 in
// 1,870, at 3.2-3.3% of its frame rate where the GPU sets the pace, since
// every constant read then crosses the bus. Staged, a byte crosses once, as a
// copy, and the shaders read video memory. Staged, the same laptop lost the
// device in December at its second loading screen, in the same draw: the
// CPU's writes into video memory were not the cause. So staging is a switch,
// off by default, until that loss is understood.
//
// No barrier comes before the copies: a range is written again only in a
// later lap of its ring, after the recordings that read it in the lap before
// have completed (the rings' own waits: a segment's lap, a slot's retirement,
// a pool segment taken again only once every recording a commit of it was
// spliced into has run), and within a lap a ring hands each range out once.
// So a copy never meets a reader still running.
//
// What a recording wrote: the ranges each ring hands out while it is open
// (Spans: a bump allocator's next piece joined to the last), and for the
// pool's arena, whose threads fill a segment ahead of the recording a commit
// lands in, what of the segment's lap has gone across (Marks: moved to each
// spliced commit's end in the segment - every byte below it was written by
// the segment's one owner before that commit, so it is final).
//
// Pure: tests/staged_rings_test.cpp drives a ring through laps and
// recordings, with the mistakes a staging could make.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#ifdef STAGED_RINGS_MUTANTS
extern int g_staged_rings_mutant;
#define STAGED_RINGS_MUTANT(n) (g_staged_rings_mutant == (n))
#else
#define STAGED_RINGS_MUTANT(n) false
#endif

namespace staged_rings {

// Pieces of every ring start on 256 bytes (params blocks on 512): a gap
// shorter than that between two of one recording's pieces is padding no
// other recording was handed in this lap, so the two go across as one copy.
// A gap of 256 or more may hold another recording's piece.
constexpr std::uint64_t kJoinGap = 255;

// A range of a ring. `exact`: the bytes just below it went across in an
// earlier submission and may still be read - it is never joined to a span
// below it across a gap (a pool segment's mark past its start).
struct Span {
    std::uint64_t at = 0, bytes = 0;
    bool exact = false;
    std::uint64_t end() const { return at + bytes; }
};

// Whether `hi` (at or above `lo`'s start) and `lo` go across as one copy:
// overlapping, touching, or apart by padding only.
inline bool joins(const Span& lo, const Span& hi) {
    const std::uint64_t gap = STAGED_RINGS_MUTANT(1) ? 4096 : hi.exact && !STAGED_RINGS_MUTANT(8) ? 0 : kJoinGap;
    return hi.at <= lo.end() + gap;
}

// The ranges of one ring the open recording wrote, to copy at its submission.
class Spans {
public:
    // [at, at + bytes) handed out (or written) for the open recording.
    void add(std::uint64_t at, std::uint64_t bytes, bool exact = false) {
        if (!bytes) return;
        const Span n{at, bytes, exact};
        if (!s_.empty()) {
            Span& l = s_.back();
            const bool after = n.at >= l.at;
            if (after ? joins(l, n) : joins(n, l)) {
                const std::uint64_t lo = std::min(l.at, n.at), hi = std::max(l.end(), n.end());
                l.exact = after ? l.exact : n.exact;  // (the lower one's start is the span's)
                l.at = lo;
                l.bytes = hi - lo;
                return;
            }
        }
        s_.push_back(n);
    }
    // The spans in order, overlapping or touching ones made one (two copies
    // into the same bytes in one command are not allowed, and their order
    // would not be set), then emptied for the next recording.
    template <class F>
    void take(F&& each) {
        if (s_.empty()) return;
        std::sort(s_.begin(), s_.end(), [](const Span& a, const Span& b) { return a.at < b.at; });
        Span cur = s_[0];
        for (std::size_t i = 1; i < s_.size(); ++i) {
            const Span& n = s_[i];
            const bool overlap = n.at < cur.end();
            if (!STAGED_RINGS_MUTANT(3) && (overlap || (!STAGED_RINGS_MUTANT(2) && joins(cur, n)))) {
                cur.bytes = std::max(cur.end(), n.end()) - cur.at;
            } else {
                each(cur);
                cur = n;
            }
        }
        each(cur);
        if (!STAGED_RINGS_MUTANT(4)) s_.clear();
    }
    // Another's spans (a draw context's) added to these, and emptied.
    void append(Spans& other) {
        for (const Span& s : other.s_) add(s.at, s.bytes, s.exact);
        other.s_.clear();
    }
    bool empty() const { return s_.empty(); }
    std::size_t count() const { return s_.size(); }
    void clear() { s_.clear(); }

private:
    std::vector<Span> s_;
};

// The pool arena's segments: for each, the lap last staged and how far into
// the segment that lap has gone across. A spliced commit's (segment, lap,
// end) gives what of the segment is still to go: [mark, end) - none when an
// earlier splice took it past `end` already (a later commit of the same owner
// spliced first, or one sharing its copies) - and moves the mark; a new lap
// starts the segment again from its start. The span is in the segment's own
// offsets, exact when the mark was past the segment's start.
template <std::uint32_t N>
class Marks {
public:
    Span advance(std::uint32_t seg, std::uint64_t lap, std::uint64_t end) {
        if (seg >= N) return {};
        if (lap_[seg] != lap && !STAGED_RINGS_MUTANT(5)) {
            lap_[seg] = lap;
            mark_[seg] = 0;
        }
        const std::uint64_t from = STAGED_RINGS_MUTANT(6) ? 0 : mark_[seg];
        if (end <= from) return {};
        if (!STAGED_RINGS_MUTANT(7)) mark_[seg] = end;
        return {from, end - from, from != 0};
    }
    std::uint64_t mark(std::uint32_t seg) const { return seg < N ? mark_[seg] : 0; }

private:
    std::uint64_t lap_[N] = {};
    std::uint64_t mark_[N] = {};
};

// Where the rings go, from the device's kind and the switches (null or empty:
// unset). By default, or with BBHOST_RINGS_STAGED=0, v0.2.40's placement
// (video memory the CPU writes, each ring while its heap's budget has room).
// BBHOST_RINGS_STAGED=1 (any other value) stages them on a discrete GPU,
// which settle below turns back into v0.2.40's placement where the card has
// no transfer queue for the copies; =compare stages and reads one copied span
// in 64 back to check it (=graphics-compare on the graphics queue, on_queue
// below); BBHOST_RINGS_IN_VRAM, the
// older switch, keeps the placements it named: =0 host memory everywhere, =1
// video memory the CPU writes whatever the budget says. An integrated GPU
// keeps its direct placement: its video memory is the same RAM, which a copy
// would read and write again for nothing, and no integrated GPU lost the
// device this way.
enum class Placement {
    kStaged,         // staged (BBHOST_RINGS_STAGED=1 on a discrete GPU with a transfer queue)
    kStagedCompare,  // staged, and one copied span in 64 read back and compared (BBHOST_RINGS_STAGED=compare)
    kVramByBudget,   // v0.2.40's: video memory the CPU writes while the budget has room (a discrete GPU's default)
    kVramForced,     // video memory the CPU writes, the budget not asked (BBHOST_RINGS_IN_VRAM=1)
    kHost,           // host memory, read across the bus (BBHOST_RINGS_IN_VRAM=0)
    kDirect,         // an integrated GPU's placement (unchanged)
};
inline bool given(const char* s) { return s && *s; }
inline bool says(const char* s, const char* word) {
    if (!given(s)) return false;
    for (const char* p = s; *p; ++p) {
        const char* a = p;
        const char* b = word;
        while (*a && *b && *a == *b) ++a, ++b;
        if (!*b) return true;
    }
    return false;
}
inline Placement decide(bool integrated, const char* staged_env, const char* in_vram_env) {
    if (given(in_vram_env)) return in_vram_env[0] == '1' ? Placement::kVramForced : Placement::kHost;
    if (integrated) return Placement::kDirect;
    if (!STAGED_RINGS_MUTANT(11) && (!given(staged_env) || staged_env[0] == '0')) return Placement::kVramByBudget;
    if (says(staged_env, "compare") || (given(staged_env) && staged_env[0] == '2')) return Placement::kStagedCompare;
    return Placement::kStaged;
}
// Whether staged rings' copies go on a transfer-only queue of their own (where the device has one and timeline semaphores),
// beside the graphics queue's work: by default; BBHOST_RINGS_STAGED=graphics (or graphics-compare) puts them on the graphics
// queue, in a command buffer ahead of the submission's with one barrier after them - which cost an RTX 4070 2.4-4.3%
// of its frame rate at 2560x1600 and an RTX 3070 Ti Laptop GPU ~3.5% at 1080p where the GPU sets the pace, for copies
// of ~4 us: their place between the submissions, not their bytes.
inline bool on_queue(const char* staged_env) { return !says(staged_env, "graphics"); }
inline bool staged(Placement p) { return p == Placement::kStaged || p == Placement::kStagedCompare; }
// Where the rings go once the device is made (gpu.cpp staged_rings_queue_made), from decide's answer and whether the
// copies got their transfer queue (`own_queue`). Without one the rings keep v0.2.40's placement - video memory the CPU
// writes while the budget has room - rather than staged copies on the graphics queue, which cost a few percent where the
// GPU sets the pace: the device losses with the rings in video memory the CPU writes were only ever seen on NVIDIA cards
// under Windows, which have the queue (a card without one: for instance an AMD card under Linux whose driver offers
// none). BBHOST_RINGS_STAGED=graphics (or graphics-compare) stages them on the graphics queue all the same, to measure
// and test that path.
inline Placement settle(Placement wanted, const char* staged_env, bool own_queue) {
    if (!staged(wanted) || !on_queue(staged_env) || STAGED_RINGS_MUTANT(9)) return wanted;
    if (own_queue) return wanted;
    return STAGED_RINGS_MUTANT(10) ? Placement::kHost : Placement::kVramByBudget;
}
// The old placements' question (gpu.cpp rings_in_vram): whether a ring is offered to video memory the CPU writes.
inline bool offered_to_bar(Placement p) { return p == Placement::kVramByBudget || p == Placement::kVramForced; }

}  // namespace staged_rings
