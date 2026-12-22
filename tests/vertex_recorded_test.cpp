// Vertex data as recorded (host/vertex_recorded.h), without a GPU: the switch's
// answer by device, the copy-back decision, the ledger of reads left in place
// and the compare's model of the copy-backs, each against a plain model.
//
// The stream check drives one dynamic buffer through recordings: copy-backs
// (GX's map resolve: new bytes into the buffer's own memory), draws that copy
// what they read as they record or, when a copy is refused, read the buffer in
// place when the GPU runs them, submissions, and the GPU running them in order
// later. Every draw must see what the stream order gives it - the bytes of the
// last copy-back before it - whether the copy-back was made by the command
// processor at once (the early write) or by the GPU as it ran.
//
// The mistakes, each caught: the switch on by default on an integrated GPU or
// tight memory; a copy-back made early for a destination no live buffer holds,
// one not dynamic, one bound as more than vertex and index data, one its source
// overlaps, one a GPU write over it is still to land on, one a draw reads in
// place still to run, one in a buffer the CPU reached in an earlier window; the
// ledger forgetting a read of the submission that runs next, or missing a range
// that meets a read's first byte only; the model dropping the part of a range
// below a cut; a stale texture surface (its resource destroyed, its memory
// reused) counted as covering a copy-back's destination, a live surface met
// after a stale one missed, a surface known by no resource counted as stale.
#define VERTEX_RECORDED_MUTANTS
#include "host/vertex_recorded.h"

#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <vector>

int g_vertex_recorded_mutant = 0;

namespace {

int g_failed = 0;
int g_said = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    if (!g_vertex_recorded_mutant && g_said++ < 20) std::printf("FAIL: %s\n", what);
}

using u64 = std::uint64_t;
using u8 = std::uint8_t;
using vtx_recorded::CopyBack;
using vtx_recorded::Mode;

void decide_cases() {
    check(vtx_recorded::decide("0") == Mode::kOff, "BBHOST_VERTEX_RECORDED=0 is off");
    check(vtx_recorded::decide("1") == Mode::kOn, "=1 is on");
    check(vtx_recorded::decide("compare") == Mode::kCompare, "=compare");
    check(vtx_recorded::decide(nullptr) == Mode::kOn, "unset: on, on every device");
    check(vtx_recorded::decide("") == Mode::kOn, "empty: as unset");
}

CopyBack good() {
    CopyBack c;
    c.on = true;
    c.buffer = true;
    c.usage = vtx_recorded::kUsageDynamic;
    c.bind = vtx_recorded::kBindVertex | vtx_recorded::kBindIndex;
    return c;
}

void copyback_cases() {
    using namespace vtx_recorded;
    check(copyback_decide(good()) == kCbApply, "a dynamic vertex and index buffer's copy-back is made at once");
    CopyBack c = good();
    c.bind = kBindVertex;
    check(copyback_decide(c) == kCbApply, "a dynamic vertex buffer's too");
    c.on = false;
    check(copyback_decide(c) == kCbOff, "switched off: the old path");
    c = good();
    c.buffer = false;
    check(copyback_decide(c) == kCbNoBuffer, "no live buffer holds it: the old path");
    c = good();
    c.usage = 0;
    check(copyback_decide(c) == kCbNotDynamic, "a default buffer: the old path");
    c.usage = 1;
    check(copyback_decide(c) == kCbNotDynamic, "an immutable one: the old path");
    c = good();
    c.bind = kBindVertex | 0x4;
    check(copyback_decide(c) == kCbOtherBinds, "also a constant buffer: the old path");
    c.bind = kBindIndex | 0x8;
    check(copyback_decide(c) == kCbOtherBinds, "also a shader's resource: the old path");
    c.bind = 0;
    check(copyback_decide(c) == kCbOtherBinds, "no vertex or index bind: the old path");
    c = good();
    c.overlap = true;
    check(copyback_decide(c) == kCbOverlap, "its source overlaps it: the old path");
    c = good();
    c.unmapped = true;
    check(copyback_decide(c) == kCbUnmapped, "not mapped: the old path");
    c = good();
    c.gpu_write = true;
    check(copyback_decide(c) == kCbGpuWrite, "a GPU write over it still to land: the old path");
    c = good();
    c.gpu_read = true;
    check(copyback_decide(c) == kCbGpuRead, "a draw reading it in place still to run: the old path");
    c = good();
    c.covered = true;
    check(copyback_decide(c) == kCbCovered, "a texture over it: the old path");
    c = good();
    c.touched = true;
    check(copyback_decide(c) == kCbTouched, "the CPU reached the buffer in an earlier window: the old path");
    c = good();
    c.version = true;
    check(copyback_decide(c) == kCbVersion, "an earlier copy-back's copy version over it, not yet put in place: the old path");
}

// A dynamic buffer's range copied as recorded or filled at a pool splice: its memory is the stream's at this draw
// unless a GPU write or a copy version is still to land on it.
void dynamic_cases() {
    using namespace vtx_recorded;
    DynRange r;
    check(dynamic_copy_decide(r) == kDynOk && dynamic_fill_decide(r) == kDynOk, "a quiet range is copied and filled");
    r.mapped = false;
    check(dynamic_copy_decide(r) == kDynUnmapped && dynamic_fill_decide(r) == kDynUnmapped, "not mapped: neither");
    r = DynRange{};
    r.gpu_write = true;
    check(dynamic_copy_decide(r) == kDynGpuWrite && dynamic_fill_decide(r) == kDynGpuWrite, "a GPU write still to land: neither");
    r = DynRange{};
    r.version = true;
    check(dynamic_copy_decide(r) == kDynVersion, "a copy version still to be put in place: not copied (the old path binds the version)");
    check(dynamic_fill_decide(r) == kDynVersion, "a copy version still to be put in place: not filled (the draw goes in order)");
    r = DynRange{};
    r.twin = true;
    check(dynamic_copy_decide(r) == kDynTwin, "a twin over it: not copied");
    check(dynamic_fill_decide(r) == kDynOk, "a twin over it: filled (the arena holds the copy)");
}

void ledger_cases() {
    vtx_recorded::ReadLedger l;
    l.note(100, 200, 5);
    check(l.pending(150, 160, 5), "a read of submission 5 is pending until 5 has run");
    check(l.pending(199, 300, 5), "a range meeting its last byte");
    check(!l.pending(200, 300, 5), "a range just past it");
    check(!l.pending(0, 100, 5), "a range just before it");
    check(l.pending(0, 101, 5), "a range meeting its first byte");
    check(!l.pending(150, 160, 6), "not once submission 5 has run");
    l.note(200, 210, 5);
    check(l.size() == 1, "touching reads of one submission are one");
    l.note(300, 400, 7);
    l.retire(6);
    check(l.size() == 1 && l.pending(350, 360, 6), "retire keeps the reads still to run");
    l.retire(8);
    check(l.size() == 0, "and drops the rest");
}

// The model against a byte array: random applies and forgets, and the overlay.
void shadow_store_case(u64 seed) {
    std::mt19937_64 rng(seed);
    constexpr u64 kBase = 0x10000, kBytes = 4096;
    std::vector<int> ref(kBytes, -1);  // -1: no model byte (guest memory's)
    vtx_recorded::ShadowStore s;
    for (int step = 0; step < 400; ++step) {
        const u64 lo = rng() % kBytes, len = 1 + rng() % 600, hi = std::min(kBytes, lo + len);
        if (rng() % 3) {
            std::vector<u8> src(hi - lo);
            for (u8& b : src) b = static_cast<u8>(rng());
            s.apply(kBase + lo, src.data(), hi - lo);
            for (u64 k = lo; k < hi; ++k) ref[k] = src[k - lo];
        } else {
            s.forget(kBase + lo, kBase + hi);
            for (u64 k = lo; k < hi; ++k) ref[k] = -1;
        }
        const u64 qlo = rng() % kBytes, qhi = std::min(kBytes, qlo + 1 + rng() % 800);
        std::vector<u8> out(qhi - qlo, 0xee);
        const bool any = s.overlay(kBase + qlo, qhi - qlo, out.data());
        bool want_any = false, same = true;
        for (u64 k = qlo; k < qhi; ++k) {
            const int want = ref[k] < 0 ? 0xee : ref[k];
            want_any |= ref[k] >= 0;
            same &= out[k - qlo] == want;
        }
        check(same, "the model's bytes over a range are the newest copy-back's, guest memory's elsewhere");
        check(any == want_any, "the overlay says whether it laid any");
    }
}

// The stream: one dynamic buffer, copy-backs and draws recorded into submissions the GPU runs later, in order.
struct Op {
    enum Kind { kGpuCopy, kReadInPlace, kReadCopy } kind;
    u64 lo = 0, hi = 0;
    std::vector<u8> bytes;  // a GPU copy's source, a copy as recorded's bytes
    std::vector<u8> want;   // a read's: what the stream order gives it
};
struct Submission {
    u64 serial = 0;
    std::vector<Op> ops;
};

void stream_case(u64 seed) {
    std::mt19937_64 rng(seed);
    constexpr u64 kBytes = 2048;
    std::vector<u8> mem(kBytes, 0);     // the buffer's own memory, as the CPU and the GPU see it
    std::vector<u8> stream(kBytes, 0);  // its bytes in stream order: what a draw recorded now must read
    std::deque<Submission> queued;      // submitted, not yet run
    Submission open;
    u64 next_serial = 0, completed = 0;  // submissions so far that have run
    vtx_recorded::ReadLedger reads;
    // GPU copies recorded and not yet run, by submission: the "GPU write still to land" question.
    struct Pending {
        u64 lo, hi, serial;
    };
    std::vector<Pending> writes;
    open.serial = next_serial++;
    const auto gpu_write_pending = [&](u64 lo, u64 hi) {
        for (const Pending& p : writes) {
            if (p.serial >= completed && lo < p.hi && p.lo < hi) return true;
        }
        return false;
    };
    const auto run_one = [&]() {
        Submission& s = queued.front();
        for (Op& op : s.ops) {
            if (op.kind == Op::kGpuCopy) {
                for (u64 k = op.lo; k < op.hi; ++k) mem[k] = op.bytes[k - op.lo];
            } else {
                const std::vector<u8> got = op.kind == Op::kReadCopy ? op.bytes : std::vector<u8>(mem.begin() + op.lo, mem.begin() + op.hi);
                check(got == op.want, "a draw reads the bytes of the last copy-back before it in the stream");
            }
        }
        completed = s.serial + 1;
        queued.pop_front();
        reads.retire(completed);
    };
    for (int step = 0; step < 3000; ++step) {
        const int what = static_cast<int>(rng() % 10);
        if (what < 3) {  // a copy-back of new bytes into a part of the buffer
            const u64 lo = (rng() % (kBytes / 64)) * 64, hi = std::min(kBytes, lo + 64 * (1 + rng() % 8));
            std::vector<u8> src(hi - lo);
            for (u8& b : src) b = static_cast<u8>(rng());
            CopyBack c = good();
            c.gpu_write = gpu_write_pending(lo, hi);
            c.gpu_read = reads.pending(lo, hi, completed);
            if (vtx_recorded::copyback_decide(c) == vtx_recorded::kCbApply) {
                for (u64 k = lo; k < hi; ++k) mem[k] = src[k - lo];  // the command processor's write, now
            } else {
                Op op{Op::kGpuCopy, lo, hi, src, {}};
                open.ops.push_back(op);
                writes.push_back({lo, hi, open.serial});
            }
            for (u64 k = lo; k < hi; ++k) stream[k] = src[k - lo];
        } else if (what < 8) {  // a draw reading a range: copied as it records, or (refused) read in place
            const u64 lo = rng() % kBytes, hi = std::min(kBytes, lo + 1 + rng() % 256);
            Op op;
            op.lo = lo;
            op.hi = hi;
            op.want.assign(stream.begin() + lo, stream.begin() + hi);
            if (rng() % 5 && !gpu_write_pending(lo, hi)) {
                op.kind = Op::kReadCopy;
                op.bytes.assign(mem.begin() + lo, mem.begin() + hi);
            } else {
                op.kind = Op::kReadInPlace;
                reads.note(lo, hi, open.serial);
            }
            open.ops.push_back(op);
        } else if (what == 8) {  // the recording submitted
            queued.push_back(std::move(open));
            open = Submission{};
            open.serial = next_serial++;
        } else if (!queued.empty()) {  // the GPU runs the oldest
            run_one();
        }
        if (g_vertex_recorded_mutant && g_failed > 50) return;
    }
    queued.push_back(std::move(open));
    while (!queued.empty()) run_one();
}

// The copy-back's 'covered' test over the surfaces met (live_surfaces_may_cover_locked's decision): a stale surface
// does not cover the range, a live one does, one of each does in either order, a surface with no resource or no
// generation to ask does, and the stale ones are counted where nothing covers.
bool cover(const std::vector<vtx_recorded::SurfaceOver>& over, int* stale) {
    std::size_t i = 0;
    return vtx_recorded::surfaces_cover(
        [&](vtx_recorded::SurfaceOver& s) {
            if (i == over.size()) return false;
            s = over[i++];
            return true;
        },
        stale);
}
void cover_cases() {
    vtx_recorded::SurfaceOver stale_one, live_one, unknown, no_gen;
    stale_one.by_identity = live_one.by_identity = no_gen.by_identity = true;
    stale_one.gen = live_one.gen = unknown.gen = 7;  // another resource is alive at stale_one's memory now
    live_one.resource_live = true;
    int stale = 0;
    check(!cover({}, &stale) && stale == 0, "no surface over the range: not covered");
    stale = 0;
    check(!cover({stale_one}, &stale) && stale == 1, "a stale surface alone: not covered, and counted");
    stale = 0;
    check(cover({live_one}, &stale) && stale == 0, "a live surface: covered");
    stale = 0;
    check(cover({stale_one, live_one}, &stale), "a stale surface, then a live one: covered");
    stale = 0;
    check(cover({live_one, stale_one}, &stale), "a live surface, then a stale one: covered");
    stale = 0;
    check(!cover({stale_one, stale_one}, &stale) && stale == 2, "two stale surfaces: not covered, both counted");
    check(cover({unknown}, nullptr), "a surface known by no resource: covered (nothing to ask)");
    check(cover({no_gen}, nullptr), "a surface with no generation to ask: covered");
    check(cover({stale_one, unknown}, nullptr), "a stale surface, then one known by no resource: covered");
}

void cases() {
    decide_cases();
    cover_cases();
    copyback_cases();
    dynamic_cases();
    ledger_cases();
    for (u64 seed = 1; seed <= 4; ++seed) shadow_store_case(seed);
    for (u64 seed = 21; seed <= 28; ++seed) stream_case(seed);
}

}  // namespace

int main() {
    cases();
    int failed = g_failed;
    static const char* const kMistakes[17] = {
        "the switch off by default",
        "a copy-back made early with no live buffer holding its destination",
        "a copy-back made early into a buffer that is not dynamic",
        "a copy-back made early into a buffer bound as more than vertex and index data",
        "a copy-back made early from a source overlapping its destination",
        "a copy-back made early under a GPU write still to land",
        "a copy-back made early under a draw that reads the buffer in place, still to run",
        "a copy-back made early into a buffer the CPU reached in an earlier window",
        "the ledger forgetting a read of the submission that runs next",
        "the ledger missing a range that meets a read's first byte only",
        "the model dropping the part of a range below a cut",
        "a copy-back made early under an earlier one's copy version still to be put in place",
        "a dynamic buffer's range copied under a copy version still to be put in place",
        "a dynamic buffer's range filled at a splice under a copy version still to be put in place",
        "a stale texture surface counted as covering a copy-back's destination",
        "a live surface over a copy-back's destination missed after a stale one",
        "a surface known by no resource counted as stale",
    };
    for (int m = 1; m <= 17; ++m) {
        g_failed = 0;
        g_vertex_recorded_mutant = m;
        cases();
        g_vertex_recorded_mutant = 0;
        if (g_failed == 0) {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistakes[m - 1]);
            ++failed;
        } else {
            std::printf("mistake %d (%s) caught: %d checks failed\n", m, kMistakes[m - 1], g_failed);
        }
    }
    std::printf(failed ? "vertex_recorded_test: %d failed\n" : "vertex_recorded_test: ok\n", failed);
    return failed ? 1 : 0;
}
