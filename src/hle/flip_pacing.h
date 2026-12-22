#pragma once
// The flip keeper (hle/video.cpp; BBHOST_FLIP_KEEPER=0 turns it off): it puts
// the game back on the vblank tick when it has come back from a stall off it.
//
// Bloodborne submits a flip only once the one two back has completed, and
// video.cpp completes a flip on a tick, no sooner than two flip periods after
// the command processor queued it, so the game's wait meets a tick every
// frame and its frames go out one a refresh. That holds while the game's frame
// is ready before the tick its wait meets. After a stall - a load, a cut in a
// cutscene - the game can come back with its frames ready after the tick
// instead: the flip it waits for has then always just completed when it asks,
// its wait never blocks, and its frames follow its own timing until the next
// stall happens to put it back. Both states keep themselves. In test tours at
// 60 about one arrival in 40 came back this way (Fishing Hamlet, Rom's lake,
// Cathedral Ward and others), with 13-20 ms frames for its whole stay; in one
// shot of Cainhurst's first-arrival cutscene three recorded runs of four did,
// with frames of 16.0 and 17.3 ms in turn, and the fourth stayed on the tick.
//
// Holding every flip a tick longer does not help: a frame held to the tick is
// queued a period later, so the hold grows a period a frame and the game falls
// to 40. Holding a flip from the game's previous call instead of from its
// queuing changes nothing: that tick is the one the flip completes on already.
//
// So a kick, once: when the game, once on the tick, has asked for the flip
// status 0.3 ms or more after the tick without its wait blocking, three frames
// in a row while its frames are ready at 60, one flip waits one tick more. The
// game's next wait blocks until that tick, and from there the hold as it is
// keeps it on the tick - the state the tours' games returned to after their
// next stall, and stayed in. It costs one frame of two periods less those few
// ms, and the frames after it wait for the tick after they are ready, as they
// do whenever the game is on the tick (about 7 ms more than off it before they
// are queued to be shown, in the cutscene's replays). At most one kick in 300
// ticks.
//
// Under a cap below the clock's rate the game's flip period is several ticks.
// At 30 on a 60 Hz clock the cap's least gap between two completions (1/30 s
// less 1/120 for the clock's jitter, 25 ms) is more than a tick, so a flip
// completes every other tick and the game's wait meets that one. It comes
// back from a stall off it as at 60: at the Steam Deck kit's 30, Central
// Yharnam ran its whole stay off it in 7 visits of 12 and the Nightmare of
// Mensis in 6 of 8 - the game paced by its own limiter, its frame's
// submissions in the 3 ms before its call, so the command processor records
// the flip 8-12 ms after it and the game's thread waits at the submissions'
// bound; frame times p99 38-42 ms against 33.4-34.6 on the tick. The same rule
// holds in flip periods (BBHOST_FLIP_KEEPER=2): an ask is timed from the last
// completion, and an unheld one anywhere in the period after the first 0.3 ms
// is late. The kick holds the next completion until 2 ms past the ask that
// will wait for it - the next one when the flip before is still in flight,
// the one after when none is (the command processor queued it within its
// call's tick, so it completed before the game asked again): one to four
// ticks. The game's wait then blocks once, for at most a tick and those 2 ms,
// and the hold as it is keeps it on the tick. A frame catching up after a
// stall does not count toward its pace there.
//
// keeper_ticks says where it runs: flips paced to the vblank at flip rate 0;
// at BBHOST_FLIP_KEEPER=1 only at 60 on a 60 Hz flip clock; at =2 at any cap
// that is the clock's rate or a half or a third of it, where the cap's least
// gap leaves exactly that many ticks between completions (40 on a 40 Hz
// display, 30 on 60 Hz or 90 Hz; not 60 on 120 Hz, where it is one tick). The
// at-once paths (loading screens, above 60, uncapped) are not held this way.
// Pure; replayed against recorded flip timelines in tests/flip_pacing_test.cpp.
#include <cmath>
#include <cstdint>

#ifdef FLIP_PACING_MUTANTS
extern int g_flip_pacing_mutant;
#define FLIP_PACING_MUTANT(n) (g_flip_pacing_mutant == (n))
#else
#define FLIP_PACING_MUTANT(n) false
#endif

namespace flip_pacing {

// The cap's least gap between two completions, as vblank_tick applies it:
// whole microseconds, 1/cap less 1/120 s for the clock's jitter.
inline std::int64_t cap_gap_ns(int fps_cap) {
    return fps_cap > 0 ? static_cast<std::int64_t>(1000000 / fps_cap - 1000000 / 120) * 1000 : 0;
}

// The most ticks of the flip clock one flip period may take for the keeper.
constexpr int kMaxTicks = 3;

// How many ticks of the flip clock one of the game's flip periods takes while
// the keeper runs; 0 when it does not. `all` is BBHOST_FLIP_KEEPER=2.
inline int keeper_ticks(int flip_rate, int fps_cap, std::int64_t tick_ns, bool all) {
    if (flip_rate != 0 || fps_cap <= 0 || tick_ns <= 0) return 0;
    if (fps_cap == 60 && tick_ns >= 16000000 && tick_ns <= 17400000) return 1;  // 60 on a 60 Hz clock
    if (!all) return 0;
    const double rate = 1e9 / static_cast<double>(tick_ns);
    for (int n = 1; n <= kMaxTicks; ++n) {
        const double want = rate / n;
        if (std::fabs(static_cast<double>(fps_cap) - want) > 0.04 * want) continue;
        // Completions exactly n ticks apart: the cap's gap is over n - 1 ticks and at most n.
        const std::int64_t gap = cap_gap_ns(fps_cap);
        if (!FLIP_PACING_MUTANT(7) && !(gap > (n - 1) * tick_ns && gap <= n * tick_ns)) return 0;
        return n;
    }
    return 0;
}

// Whether the keeper runs at BBHOST_FLIP_KEEPER=1: 60 on a 60 Hz flip clock.
inline bool keeper_paced(int flip_rate, int fps_cap, std::int64_t tick_ns) { return keeper_ticks(flip_rate, fps_cap, tick_ns, false) == 1; }

// The time a completion at `now_ns` counts from for the cap's least gap to the
// next one (vblank_tick); `last_ns` is the last one's, 0 for none. On the
// cap's grid (`grid`, BBHOST_FLIP_CAP_GRID) that is its due time - the last
// one's plus 1/cap - while it is under a period late: where the clock's rate
// is no multiple of the cap (60 on 144 Hz) a tick that came early or late is
// made up at the next one, and the completions keep the cap's rate. Where the
// cap is the clock's rate or a half or a third of it (`whole_ticks`, what
// keeper_ticks says with every cap taken: 30 on 59.94 Hz, on 89.89 Hz) it is
// the tick itself: the least gap already leaves exactly that many ticks
// between completions, and a grid at 1/cap - a little off that many ticks of
// a clock a little off its nominal rate - drifts across them, a completion a
// tick early and then one a tick late every half minute, and is no time the
// keeper can measure the game's asks from.
inline std::int64_t cap_stamp_ns(std::int64_t last_ns, std::int64_t now_ns, int fps_cap, int whole_ticks, bool grid) {
    if (!grid || last_ns == 0 || fps_cap <= 0) return now_ns;
    if (!FLIP_PACING_MUTANT(9) && whole_ticks > 0) return now_ns;
    const std::int64_t period = static_cast<std::int64_t>(1000000 / fps_cap) * 1000;
    const std::int64_t due = last_ns + period;
    return now_ns - due < period ? due : now_ns;
}

struct KeeperTuning {
    std::int64_t period_ns = 16666667;  // the flip clock's tick (60 Hz)
    std::int64_t late_ns = 300000;      // an ask this long after the tick or more, up to half a period, missed it
    int need = 3;                       // such asks in a row before a kick
    std::uint64_t held_first = 10;      // a kick only once the game has been held this many times (it was on the tick)
    std::int64_t slack_ns = 300000;     // its frames ready at 60: its last 8 asks' intervals average at most a period and this
    std::uint64_t cooldown = 300;       // ticks from one kick to the next
    std::int64_t spare_ns = 2000000;    // a kick at several ticks a period: the completion this far past the ask that waits for it
};

class TickKeeper {
public:
    explicit TickKeeper(KeeperTuning t = {}) : t_(t), tick_ns_(t.period_ns) {}

    // The flip clock's tick and the ticks one flip period takes (keeper_ticks).
    // One tick a period on a clock within a few percent of 60 Hz keeps the
    // tuning's own tick, as before; a change starts the keeper's count over.
    void set_pace(int ticks, std::int64_t tick_ns) {
        if (ticks < 1) ticks = 1;
        if (ticks == 1 && tick_ns >= 16000000 && tick_ns <= 17400000) tick_ns = t_.period_ns;
        if (ticks == ticks_ && tick_ns == tick_ns_) return;
        ticks_ = ticks;
        tick_ns_ = tick_ns;
        ask_ns_ = 0;
        intervals_n_ = next_interval_ = 0;
        late_run_ = 0;
        kick_ticks_ = 0;
    }
    int ticks() const { return ticks_; }

    // The game's first look at the flip status since its last flip call, at
    // `ns`; `phase_ns` after the last tick (one tick a period) or after the
    // last flip completed (more); `held` when its wait will block (two or more
    // of its flips in flight); `tick` the vblank count; `in_flight` its flips
    // called and not completed (several ticks a period: 0 or 1 when unheld).
    void note_ask(std::int64_t ns, std::int64_t phase_ns, bool held, std::uint64_t tick, int in_flight = 1) {
        ++asks_;
        if (ask_ns_ && ns > ask_ns_) {  // how often its frames are ready: the asks' intervals
            intervals_[next_interval_] = ns - ask_ns_;
            next_interval_ = (next_interval_ + 1) % kKept;
            if (intervals_n_ < kKept) ++intervals_n_;
        }
        ask_ns_ = ns;
        if (held && !FLIP_PACING_MUTANT(1)) {
            ++held_asks_;
            late_run_ = 0;
            return;
        }
        // One tick a period: an ask in the tick's first half missed it. More:
        // an ask anywhere in the period after the completion it came after.
        const std::int64_t window = ticks_ == 1 || FLIP_PACING_MUTANT(5) ? period_ns() / 2 : period_ns();
        if (phase_ns < t_.late_ns || phase_ns >= window) {
            late_run_ = 0;
            return;
        }
        ++late_asks_;
        if (++late_run_ < (FLIP_PACING_MUTANT(2) ? 1 : t_.need)) return;
        if (!FLIP_PACING_MUTANT(3) && !kept_pace()) return;  // slower than its pace: a kick would only cost a frame
        if (held_asks_ < t_.held_first) return;              // never on the tick yet (the game starting)
        if (!FLIP_PACING_MUTANT(4) && kicks_ && tick < last_kick_tick_ + t_.cooldown) return;
        kick_ticks_ = kick_size(phase_ns, in_flight);
        late_run_ = 0;
    }

    // At a tick whose front flip may complete: true while a kick is armed,
    // and that flip waits this tick (a kick of several ticks, at as many).
    bool take_kick(std::uint64_t tick) {
        if (kick_ticks_ <= 0) return false;
        if (!kick_started_) {
            ++kicks_;
            last_kick_tick_ = tick;
        }
        kick_started_ = --kick_ticks_ > 0;
        return true;
    }

    std::uint64_t asks() const { return asks_; }
    std::uint64_t held_asks() const { return held_asks_; }
    std::uint64_t late_asks() const { return late_asks_; }
    std::uint64_t kicks() const { return kicks_; }
    // The ticks the last kick held its flip.
    int last_kick_ticks() const { return last_kick_ticks_; }

private:
    static constexpr int kKept = 8;
    std::int64_t period_ns() const { return static_cast<std::int64_t>(ticks_) * tick_ns_; }
    // Its frames ready at its pace: the last kKept asks' intervals average at
    // most a period and the slack. At several ticks a period one under three
    // quarters of a period counts as a period: the frame catching up after a
    // stall is no sign of the pace (a game at 28 passed on it).
    bool kept_pace() const {
        if (intervals_n_ < kKept) return false;
        std::int64_t sum = 0;
        for (int i = 0; i < kKept; ++i) {
            const std::int64_t v = intervals_[i];
            sum += ticks_ > 1 && v < period_ns() * 3 / 4 ? period_ns() : v;
        }
        return sum <= static_cast<std::int64_t>(kKept) * (period_ns() + t_.slack_ns);
    }
    // One tick a period: one tick. More: the next completion, a period after
    // the last (period - phase after this ask), moved past the ask that waits
    // for it by the spare - the next ask, a period on, when a flip is in
    // flight now (it is that flip); the one after, two periods on, when none
    // is (it is the flip the game calls next). So the kick's ticks pass the
    // phase, the spare and, with none in flight, a period.
    int kick_size(std::int64_t phase_ns, int in_flight) {
        int k = 1;
        if (ticks_ > 1 && !FLIP_PACING_MUTANT(6)) {
            const std::int64_t wait = (in_flight > 0 || FLIP_PACING_MUTANT(8) ? 0 : period_ns()) + phase_ns + t_.spare_ns;
            const std::int64_t want = 1 + wait / tick_ns_;
            k = static_cast<int>(want < 2 * ticks_ ? want : 2 * ticks_);
        }
        last_kick_ticks_ = k;
        return k;
    }

    KeeperTuning t_;
    int ticks_ = 1;
    std::int64_t tick_ns_;
    std::int64_t ask_ns_ = 0;
    std::int64_t intervals_[kKept] = {};
    int intervals_n_ = 0, next_interval_ = 0;
    int late_run_ = 0;
    int kick_ticks_ = 0;
    bool kick_started_ = false;
    int last_kick_ticks_ = 0;
    std::uint64_t asks_ = 0, held_asks_ = 0, late_asks_ = 0, kicks_ = 0, last_kick_tick_ = 0;
};

}  // namespace flip_pacing
