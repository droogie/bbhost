// The draw pool's segments (host/list_segments.h), without the game.
//
//  - Pieces follow each other in a thread's segment; one too large for its rest goes to a new segment; a full arena gives
//    no room, and the thread keeps what it has.
//  - A segment its owner left is taken again only once it is old (its last use more than max_age + 2 flips back) and the
//    recordings its commits were spliced into have completed, and its lap has moved then.
//  - A thread's segment is its own however long it is away: a thread set aside in the middle of a copy comes back to it.
//  - A splice and a take at the same moment, and a piece bound again and a take: never both, whichever step of the one the
//    other falls between.
//  - Threads: pool threads fill pieces - some set aside for many flips in the middle - and bind old ones again, a
//    submitting thread splices them whatever their age and closes recordings, a "GPU" reads every spliced piece before its
//    recording counts as completed. Each piece still holds what its commit wrote (and under the thread sanitizer no plain
//    write of a piece meets a read of it).
//
// The mistakes, each caught by the cases above the threads:
//  1. a segment taken from its owner once it looks old (as until v0.2.42);
//  2. a take that reads the stamps before it claims the lap;
//  3. a splice that looks at the lap before it stamps (as until v0.2.42);
//  4. a piece bound again after a look at the lap before the stamp (as until v0.2.42);
//  5. a segment's age not asked;
//  6. a segment's recordings not asked.
int g_list_segments_mutant = 0;
#define LIST_SEGMENTS_TEST
#include "host/list_segments.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {
std::function<void(int)> g_step;        // the other thread's part, played at a step of the one under test
std::atomic<bool> g_step_yields{false};  // the threads' test: the steps give the processor away now and then
}  // namespace
void list_segments_step(int at) {
    if (g_step_yields.load(std::memory_order_relaxed)) {
        static thread_local std::uint32_t n = 0;
        if (++n % 5 == 0) std::this_thread::yield();
        return;
    }
    if (g_step) {
        const std::function<void(int)> step = g_step;
        g_step = nullptr;  // (its own steps play nothing)
        step(at);
        g_step = step;
    }
}

namespace {

int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    if (!g_list_segments_mutant) std::printf("FAIL: %s\n", what);
}

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using list_segments::Cursor;
using list_segments::kNone;
using list_segments::kNoRoom;

constexpr u64 kMaxAge = 4;  // render.cpp's kListMaxAge
constexpr u32 kSegs = 4;
constexpr u64 kSegBlocks = 64;
using Arena = list_segments::Arena<kSegs>;

u64 g_completed = 0;  // the recordings completed (render.cpp's g_completed_submits_seen)

// `n` blocks for `c` at `flip`: the first's index in the arena, or kNoRoom.
u64 take(Arena& a, Cursor& c, u64 n, u64 flip, u32 nsegs = kSegs) {
    const u64 off = a.take(c, nsegs, kSegBlocks, c.next, n, flip, kMaxAge, g_completed);
    return off == kNoRoom ? kNoRoom : c.seg * kSegBlocks + off;
}

void pieces() {
    g_completed = 0;
    Arena a;
    Cursor t, u;
    check(take(a, t, 10, 1) == 0 && t.seg == 0 && t.lap == 1, "the first take: segment 0 from its start");
    check(take(a, t, 10, 1) == 10, "the next piece follows the first");
    check(take(a, u, 5, 1) == kSegBlocks && u.seg == 1, "another thread: a segment of its own");
    check(take(a, t, kSegBlocks - 20, 2) == 20, "the rest of segment 0 fits");
    check(take(a, t, 1, 2) == 2 * kSegBlocks && t.seg == 2, "segment 0 full: a new one");
    check(a.lap_is(2, t.lap) && a.lap_is(1, u.lap) && a.lap_is(0, 1), "each at its segment's lap");
    check(take(a, u, kSegBlocks + 1, 2) == kNoRoom, "a piece longer than a segment: none");
    check(a.takes.load() == 3 && a.full.load() == 0, "three takes");
    // Fewer segments used than the arena has.
    Arena b;
    Cursor v, w, x;
    check(take(b, v, 1, 1, 2) != kNoRoom && take(b, w, 1, 1, 2) != kNoRoom && v.seg != w.seg, "two segments of four, one each");
    check(take(b, x, 1, 1000, 2) == kNoRoom && x.seg == kNone && b.full.load() == 1, "... and no room for a third");
    // An aligned offset of the caller's.
    Arena d;
    Cursor y;
    check(d.take(y, kSegs, kSegBlocks, (y.next + 7) & ~u64{7}, 3, 1, kMaxAge, 0) == 0, "aligned: the first at 0");
    check(d.take(y, kSegs, kSegBlocks, (y.next + 7) & ~u64{7}, 3, 1, kMaxAge, 0) == 8, "... the next at 8");
}

void left_segments() {
    // Segment 0 used last at flip 1 and left; the other three owned.
    const auto setup = [](Arena& a, Cursor (&t)[3]) {
        g_completed = 0;
        take(a, t[0], kSegBlocks, 1);
        take(a, t[1], 1, 1);
        take(a, t[2], 1, 1);
        take(a, t[0], 1, 1);  // (its first one full: left)
    };
    {
        Arena a;
        Cursor t[3], u;
        setup(a, t);
        g_completed = 1;
        check(t[0].seg == 3 && take(a, u, 1, 1) == kNoRoom, "a segment left this flip is recent");
        check(take(a, u, 1, 1 + kMaxAge + 2) == kNoRoom, "max_age + 2 flips on: still recent");
        check(take(a, u, 1, 1 + kMaxAge + 3) == 0 && u.seg == 0 && u.lap == 2, "older: taken from its start, its lap moved");
        check(!a.lap_is(0, 1) && !a.splice(0, 1, 7), "a commit of its old lap is not spliced");
    }
    {
        // Before the first flip: a use all the same.
        Arena a;
        Cursor t[3], u;
        g_completed = 0;
        take(a, t[0], kSegBlocks, 0);
        take(a, t[1], 1, 0);
        take(a, t[2], 1, 0);
        take(a, t[0], 1, 0);
        check(t[0].seg == 3 && take(a, u, 1, 0) == kNoRoom, "a segment left at flip 0 is recent");
        check(a.splice(0, 1, 0), "spliced into recording 0");
        check(take(a, u, 1, 100) == kNoRoom, "... which has not completed: not taken");
        g_completed = 1;
        check(take(a, u, 1, 100) == 0, "... completed: taken");
    }
    {
        Arena a;
        Cursor t[3], u;
        setup(a, t);
        g_completed = 5;
        check(a.splice(0, 1, 5), "spliced into recording 5");
        check(take(a, u, 1, 100) == kNoRoom, "... which has not completed: not taken");
        g_completed = 6;
        check(take(a, u, 1, 100) == 0, "... completed: taken");
        check(a.max_serial[0].load() == 0, "... with no recording of its own yet");
    }
    {
        // A piece bound again keeps its segment recent.
        Arena a;
        Cursor t[3], u;
        setup(a, t);
        g_completed = 1;
        check(a.keep(0, 1, 6), "a piece of a segment left, bound again at flip 6");
        check(take(a, u, 1, 6 + kMaxAge + 2) == kNoRoom, "... keeps it recent from then");
        check(take(a, u, 1, 6 + kMaxAge + 3) == 0, "... and no longer");
        check(!a.keep(0, 1, 14), "taken: the piece is not bound again");
    }
}

void owners() {
    // Four threads, one of them set aside in the middle of a copy: however many flips pass and however many segments the
    // others go through, nobody is given its segment.
    g_completed = 1;
    Arena a;
    Cursor away, t, u;
    check(take(a, away, 10, 1) == 0, "a piece, and its thread is set aside");
    bool given = false;
    for (u64 flip = 2; flip < 2000; ++flip) {
        g_completed = flip;
        for (Cursor* c : {&t, &u}) {
            if (take(a, *c, kSegBlocks / 2 + 1, flip) != kNoRoom) given |= c->seg == away.seg;
        }
    }
    check(!given, "its segment is nobody else's");
    check(a.lap_is(away.seg, away.lap), "... and at its lap still");
    check(take(a, away, 10, 2000) == 10, "back: it goes on where it was");
    // Leaving it for a new one gives it up.
    g_completed = 5000;
    check(take(a, away, kSegBlocks, 2100) != kNoRoom && away.seg != 0, "a piece too large for the rest: a new segment");
    Cursor v;
    check(take(a, v, 1, 2000 + kMaxAge + 2) == kNoRoom, "the one left is recent, by its last piece");
    check(take(a, v, kSegBlocks, 2000 + kMaxAge + 3) == 0, "... then old");
}

// A segment left at flip 1, old by flip 20, and at the same moment a take of it and one more use of a commit in it.
void at_once() {
    constexpr u64 kFlip = 20, kOpen = 5;
    for (const bool splice : {true, false}) {
        for (int step = 0; step < 6; ++step) {
            Arena a;
            Cursor t, others[2], u;
            g_completed = kOpen;
            take(a, t, kSegBlocks, 1);
            take(a, others[0], 1, 1);
            take(a, others[1], 1, 1);
            take(a, t, 1, 1);  // (segment 0 left: the only one a take can be given)
            const auto use = [&] { return splice ? a.splice(0, 1, kOpen) : a.keep(0, 1, kFlip); };
            bool used = false, taken = false, played = false;
            const bool in_take = step == Arena::kTakeBegun || step == Arena::kTakeClaimed;
            g_step = [&](int at) {
                if (at != step || played) return;
                played = true;
                if (in_take) used = use();
                else taken = take(a, u, 1, kFlip) == 0;
            };
            if (in_take) taken = take(a, u, 1, kFlip) == 0;
            else used = use();
            g_step = nullptr;
            check(!(used && taken), splice ? "a splice and a take at once: never both" : "a piece bound again and a take at once: never both");
            const bool its_step = in_take || (splice ? step == Arena::kSpliceBegun || step == Arena::kSpliceStamped
                                                     : step == Arena::kKeepBegun || step == Arena::kKeepStamped);
            check(played == its_step, "the other thread's part was played");
            // (Before the lap is claimed the use wins, after it the take; the two that overlap may both give up.)
            if (step == Arena::kTakeBegun) check(used && !taken, "a use before the claim: the take leaves it");
            if (step == Arena::kSpliceBegun && splice) check(!used && taken, "a take before the stamp: the splice falls");
        }
    }
}

struct Threads {
    static constexpr u32 kPool = 4, kSegments = 10;
    static constexpr u64 kWords = 512;
    struct Piece {
        u32 seg = 0;
        u64 lap = 0, off = 0, n = 0, what = 0, flip = 0;
    };
    struct Line {  // the commits of one pool thread, in order
        std::mutex mu;
        std::deque<Piece> q;
    };
    list_segments::Arena<kSegments> a;
    std::vector<u64> memory = std::vector<u64>(kSegments * kWords);  // plain: the segments' bytes
    Line lines[kPool];
    std::atomic<u64> flip{1}, completed{0};
    std::atomic<bool> stop{false};
    std::atomic<u64> commits{0}, kept{0}, spliced{0}, fell{0}, away{0}, read{0}, wrong{0};
    std::mutex gpu_mu;
    std::deque<std::vector<Piece>> gpu;  // recordings closed, to run in order

    void pool(u32 id) {
        u64 x = 88172645463325252ull + id * 7919, seq = 0;
        const auto rnd = [&x] {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            return x;
        };
        Cursor c;
        std::vector<Piece> old(32);
        while (!stop.load(std::memory_order_relaxed)) {
            Piece p;
            const u64 now = flip.load(std::memory_order_acquire);
            Piece& o = old[rnd() % old.size()];
            // (One of the last flips as a rule; now and then one however old.)
            if (o.n && (o.flip + 3 >= now ? rnd() % 4 == 0 : rnd() % 64 == 0) && a.keep(o.seg, o.lap, now)) {
                p = o;
                kept.fetch_add(1, std::memory_order_relaxed);
            } else {
                p.n = 1 + rnd() % 60;
                p.off = a.take(c, kSegments, kWords, c.next, p.n, now, kMaxAge, completed.load(std::memory_order_acquire));
                if (p.off == kNoRoom) {
                    std::this_thread::yield();
                    continue;
                }
                p.seg = c.seg;
                p.lap = c.lap;
                p.what = (static_cast<u64>(id + 1) << 48) | ++seq;
                p.flip = now;
                u64* const at = memory.data() + p.seg * kWords + p.off;
                const u64 half = rnd() % 200 == 0 ? p.n / 2 : p.n;
                for (u64 i = 0; i < half; ++i) at[i] = p.what;
                if (half != p.n) {  // set aside in the middle of the copy, for longer than any age
                    away.fetch_add(1, std::memory_order_relaxed);
                    while (flip.load(std::memory_order_relaxed) < now + 3 * kMaxAge && !stop.load(std::memory_order_relaxed)) std::this_thread::yield();
                    for (u64 i = half; i < p.n; ++i) at[i] = p.what;
                }
                o = p;
            }
            // (A line as long as an age and more, then a short one: commits spliced at once, at the edge of their age, and long after.)
            const std::size_t most = 4 + (commits.fetch_add(1, std::memory_order_relaxed) >> 9) % 32;
            for (;;) {
                {
                    std::lock_guard<std::mutex> lk(lines[id].mu);
                    if (lines[id].q.size() < most) {
                        lines[id].q.push_back(p);
                        break;
                    }
                }
                if (stop.load(std::memory_order_relaxed)) return;
                std::this_thread::yield();
            }
        }
    }
    // The submitting thread: every commit as it comes, however old - its segment's lap alone decides.
    void submit() {
        u64 open = 0;
        std::vector<Piece> rec;
        u32 at = 0, idle = 0;
        u64 n = 0;
        const auto close = [&] {
            std::unique_lock<std::mutex> lk(gpu_mu);
            gpu.push_back(std::move(rec));
            const bool behind = gpu.size() > 3;
            lk.unlock();
            rec.clear();
            ++open;
            if (behind) std::this_thread::yield();
        };
        while (!stop.load(std::memory_order_relaxed)) {
            Piece p;
            Line& l = lines[at++ % kPool];
            bool none = false;
            {
                std::lock_guard<std::mutex> lk(l.mu);
                if (!(none = l.q.empty())) {
                    p = l.q.front();
                    l.q.pop_front();
                }
            }
            if (none) {
                // (Frames end without a commit too, and their recordings with them. Were it the commits alone that moved the
                // flips, four pool threads set aside at once, or without room, would wait for one for ever.)
                if (++idle % kPool == 0) std::this_thread::yield();
                if (idle == 64 * kPool) {
                    idle = 0;
                    if (!rec.empty()) close();
                    flip.fetch_add(1, std::memory_order_acq_rel);
                }
                continue;
            }
            idle = 0;
            if (a.splice(p.seg, p.lap, open)) {
                rec.push_back(p);
                spliced.fetch_add(1, std::memory_order_relaxed);
            } else {
                fell.fetch_add(1, std::memory_order_relaxed);
            }
            if (++n % 8 == 0) close();
            if (n % 10 == 0) flip.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    void run_gpu() {
        u64 number = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            std::vector<Piece> rec;
            {
                std::lock_guard<std::mutex> lk(gpu_mu);
                if (!gpu.empty()) {
                    rec = std::move(gpu.front());
                    gpu.pop_front();
                } else {
                    number = ~u64{0};
                }
            }
            if (number == ~u64{0}) {
                number = completed.load(std::memory_order_relaxed);
                std::this_thread::yield();
                continue;
            }
            for (const Piece& p : rec) {
                const u64* const w = memory.data() + p.seg * kWords + p.off;
                bool ok = true;
                for (u64 i = 0; i < p.n; ++i) ok &= w[i] == p.what;
                read.fetch_add(1, std::memory_order_relaxed);
                if (!ok) wrong.fetch_add(1, std::memory_order_relaxed);
            }
            completed.store(++number, std::memory_order_release);
        }
    }
    // What makes "0 wrong" worth something: every case it is there for has happened.
    bool did_enough() const { return read > 1000 && a.takes > 100 && away > 5 && kept > 100 && fell > 10; }
    // For as long as that takes - `ms` at least, a minute at most (then it fails below): how much they do in a second is the machine's doing.
    void run(int ms) {
        g_step_yields = true;
        std::vector<std::thread> all;
        for (u32 i = 0; i < kPool; ++i) all.emplace_back([this, i] { pool(i); });
        all.emplace_back([this] { submit(); });
        all.emplace_back([this] { run_gpu(); });
        const auto start = std::chrono::steady_clock::now();
        const auto ran_for = [&] { return std::chrono::steady_clock::now() - start; };
        while (ran_for() < std::chrono::milliseconds(ms) || (!did_enough() && ran_for() < std::chrono::seconds(60))) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        stop = true;
        for (std::thread& t : all) t.join();
        g_step_yields = false;
        std::printf("threads: %llu commits (%llu of a piece bound again, %llu set aside in the middle), %llu spliced, %llu fell, %llu read, %llu wrong; "
                    "%llu segments taken, %llu times none; %llu flips\n",
                    static_cast<unsigned long long>(commits), static_cast<unsigned long long>(kept), static_cast<unsigned long long>(away),
                    static_cast<unsigned long long>(spliced), static_cast<unsigned long long>(fell), static_cast<unsigned long long>(read),
                    static_cast<unsigned long long>(wrong), static_cast<unsigned long long>(a.takes), static_cast<unsigned long long>(a.full),
                    static_cast<unsigned long long>(flip));
        check(wrong == 0, "every spliced piece holds what its commit wrote until its recording has run");
        check(did_enough(), "the threads did their work");
    }
};

void cases() {
    pieces();
    left_segments();
    owners();
    at_once();
}

}  // namespace

int main() {
    cases();
    std::make_unique<Threads>()->run(1200);
    int bad = g_failed;
    for (int m = 1; m <= 6; ++m) {
        g_failed = 0;
        g_list_segments_mutant = m;
        cases();
        if (!g_failed) {
            std::printf("FAIL: mistake %d was not caught\n", m);
            ++bad;
        } else {
            std::printf("mistake %d caught (%d checks)\n", m, g_failed);
        }
    }
    g_list_segments_mutant = 0;
    std::printf("%s\n", bad ? "list_segments_test: FAILED" : "list_segments_test: all passed");
    return bad ? 1 : 0;
}
