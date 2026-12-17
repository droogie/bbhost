// The steady pace (engine/steady_pace.h): a cap the frames do not reach is
// replaced by a held pace just under what the pipeline manages. Its rules one
// by one, then the pace against a model of the pipeline - a stage that takes a
// fixed time a frame, a queue in front of it that holds the game back once it
// is full, and the limiter's wait as the game's slack - at steady load, at a
// heavier and a lighter scene, with hitches, and for every input a frame can
// bring: the limiter's target stays a finite length no longer than the game's
// own 1/30 s, so the pace cannot hold a frame for ever.
#include "engine/steady_pace.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {
int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);      \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

using steady_pace::Pace;
using steady_pace::Step;
using steady_pace::Tuning;
constexpr float kCap = 1.0f / 960.0f;
constexpr std::uint32_t kW = steady_pace::kWindow;

std::uint64_t ns(double s) { return static_cast<std::uint64_t>(s * 1e9 + 0.5); }

// One window of even frames: `interval` apart, the limiter waiting `wait` in each, the lag `lag`. The last step.
// A window of frames; `blocked`: the share of it the backlog held the game back (6%: neither room to spare nor
// crowded).
Step window(Pace& p, std::uint64_t& now, double interval, double wait, double lag, float cap = kCap, bool pacing = true,
            double blocked = 0.06) {
    Step s;
    for (std::uint32_t i = 0; i < kW; ++i) {
        now += ns(interval);
        s = steady_pace::note(p, now, ns(wait), ns(interval * blocked), ns(lag), cap, pacing);
    }
    return s;
}

// A pace begun: the first note only starts the clock.
std::uint64_t begin(Pace& p) {
    std::uint64_t now = 1000000000ull;
    steady_pace::note(p, now, 0, 0, 0, kCap, true);
    return now;
}

void target() {
    CHECK(steady_pace::target_s(kCap, 0.0f) == kCap);
    CHECK(steady_pace::target_s(kCap, 0.006f) == 0.006f);
    CHECK(steady_pace::target_s(0.0f, 0.006f) == 0.0f);    // no cap (a loading screen, the game's own 30): no pace
    CHECK(steady_pace::target_s(0.0125f, 0.006f) == 0.0125f);  // never faster than the cap
}

// A cap the frames reach is left alone; one they do not is replaced a window later.
void holds_an_unreached_cap() {
    {
        Pace p;
        std::uint64_t now = begin(p);
        for (int w = 0; w < 50; ++w) CHECK(window(p, now, 1.0 / 120.0, 0.002, 0.004, 1.0f / 120.0f).kind == Step::None);
        CHECK(!p.holding());
    }
    {
        Pace p;
        std::uint64_t now = begin(p);
        const Step s = window(p, now, 0.006, 0.0, 0.012);
        CHECK(s.kind == Step::Hold);
        CHECK(std::fabs(p.held_s - 0.006f * 1.02f) < 1e-6f);
        CHECK(steady_pace::target_s(kCap, p.held_s) == p.held_s);
    }
}

// Held and calm: it settles, then probes a percent at a time, and not past what the frames made unheld.
void probes_up_to_the_ceiling() {
    const Tuning t;
    Pace p;
    std::uint64_t now = begin(p);
    window(p, now, 0.006, 0.0, 0.012);
    int probes = 0;
    for (int w = 0; w < t.settle + t.calm + 12 * t.calm_again; ++w) {
        const Step s = window(p, now, p.held_s, 0.003, 0.008);
        CHECK(s.kind == Step::None || s.kind == Step::Probe);
        probes += s.kind == Step::Probe;
        if (w < t.settle + t.calm - 1) CHECK(s.kind == Step::None);
    }
    CHECK(probes >= 1);
    CHECK(p.held_s >= 0.006f * static_cast<float>(t.under_ceiling) - 1e-7f);
    CHECK(p.held_s < 0.006f * 1.02f - 1e-6f);
    // The ceiling gone (its windows passed), the probes go on.
    const float at_ceiling = p.held_s;
    for (int w = 0; w < t.ceiling + 40; ++w) window(p, now, p.held_s, 0.003, 0.008);
    CHECK(p.held_s < at_ceiling * 0.9f);
}

// Room to spare - the backlog next to never holding the game back: tries of 2% from the second window on, up to a
// ceiling that one window of slow frames set, and past it once there is room to spare at it.
void room_to_spare() {
    const Tuning t;
    Pace p;
    std::uint64_t now = begin(p);
    window(p, now, 0.0070, 0.0, 0.012);  // a heavy moment: held at 7.14 ms, the ceiling 7 ms
    CHECK(p.holding());
    for (int w = 0; w < t.settle; ++w) CHECK(window(p, now, p.held_s, 0.003, 0.008, kCap, true, 0.0).kind == Step::None);
    int windows = 0;
    while (p.held_s > 0.0061f && windows < 40) {
        window(p, now, p.held_s, 0.003, 0.008, kCap, true, 0.0);
        ++windows;
    }
    CHECK(windows <= 14);  // 7.14 -> 6.1 ms: 16% in under fifteen windows (the 1% steps took forty)
    // The same from a ceiling a slowing set, away from the last: one moment's, so it gives way; one found twice
    // does not.
    Pace q;
    now = begin(q);
    window(q, now, 0.0060, 0.0, 0.012);
    for (int w = 0; w < t.settle + t.ceiling + 30; ++w) window(q, now, q.held_s, 0.003, 0.008);
    CHECK(q.held_s < 0.0060f * 0.97f);
    const float before = q.held_s;
    CHECK(window(q, now, q.held_s, 0.003, 0.008 + 0.5 * q.held_s).kind == Step::Slow);  // the ceiling: `before`
    for (int w = 0; w < t.cool; ++w) window(q, now, q.held_s, 0.003, 0.008, kCap, true, 0.0);
    for (int w = 0; w < 8 && q.held_s > before * 0.985f; ++w) window(q, now, q.held_s, 0.003, 0.008, kCap, true, 0.0);
    CHECK(q.held_s <= before * 0.985f);  // through it
    // ... but slowed at it again, room to spare under it no longer takes the tries to it.
    Pace r;
    now = begin(r);
    window(r, now, 0.0060, 0.0, 0.012);
    for (int w = 0; w < t.settle + t.ceiling + 30; ++w) window(r, now, r.held_s, 0.003, 0.008);
    for (int again = 0; again < 2; ++again) {
        const float at = r.held_s;
        CHECK(window(r, now, r.held_s, 0.003, 0.008 + 0.5 * r.held_s).kind == Step::Slow);
        for (int w = 0; w < t.cool; ++w) window(r, now, r.held_s, 0.003, 0.008, kCap, true, 0.0);
        if (again) {
            for (int w = 0; w < 10; ++w) {
                window(r, now, r.held_s, 0.003, 0.008, kCap, true, 0.0);
                CHECK(r.held_s >= at * static_cast<float>(t.under_ceiling) - 1e-7f);
            }
            // ... until there has been room to spare for long enough: a lighter scene, the ceiling stale.
            for (int w = 0; w < t.free_stale + 6 && r.held_s > at * 0.97f; ++w) window(r, now, r.held_s, 0.003, 0.008, kCap, true, 0.0);
            CHECK(r.held_s <= at * 0.97f);
        } else {
            for (int w = 0; w < 10 && r.held_s > at * 1.0005f; ++w) window(r, now, r.held_s, 0.003, 0.008, kCap, true, 0.0);
            CHECK(r.held_s <= at * 1.0005f);  // back at it
        }
    }
}

// The backlog holding the game back a quarter of the time or more: no try starts there, however calm the lag
// and the wait.
void crowded_windows_start_no_try() {
    const Tuning t;
    Pace p;
    std::uint64_t now = begin(p);
    window(p, now, 0.006, 0.0, 0.012);
    for (int w = 0; w < t.settle; ++w) window(p, now, p.held_s, 0.003, 0.008);
    const float held = p.held_s;
    for (int w = 0; w < 3 * t.calm; ++w) CHECK(window(p, now, p.held_s, 0.003, 0.008, kCap, true, 0.4).kind == Step::None);
    CHECK(p.held_s == held);
}

// The lag up by more than its allowance: a step slower, the next windows not judged, and no probe past that pace.
void slows_under_pressure() {
    const Tuning t;
    Pace p;
    std::uint64_t now = begin(p);
    window(p, now, 0.006, 0.0, 0.012);
    for (int w = 0; w < t.settle + 2; ++w) window(p, now, p.held_s, 0.003, 0.008);
    const float before = p.held_s;
    Step s = window(p, now, p.held_s, 0.003, 0.008 + 0.2 * before);  // under the allowance
    CHECK(s.kind == Step::None || s.kind == Step::Probe);
    CHECK(!s.lag_high);
    const float fast = p.held_s;
    s = window(p, now, p.held_s, 0.003, 0.0115);
    CHECK(s.kind == Step::Slow && s.lag_high && !s.late);
    CHECK(std::fabs(p.held_s - fast * static_cast<float>(t.slow)) < 1e-6f);
    for (int w = 0; w < t.cool; ++w) CHECK(window(p, now, p.held_s, 0.003, 0.0115).kind == Step::None);  // draining
    for (int w = 0; w < t.ceiling - t.cool - 2; ++w) {
        window(p, now, p.held_s, 0.003, 0.008);
        CHECK(p.held_s >= fast * static_cast<float>(t.under_ceiling) - 1e-7f);
    }
    // The limiter no longer waiting is too fast whatever the lag says.
    s = window(p, now, p.held_s, 0.00001, 0.008);
    CHECK(s.kind == Step::Slow && s.late);
    // Half the slack gone, too.
    for (int w = 0; w < t.cool; ++w) window(p, now, p.held_s, 0.003, 0.008);
    s = window(p, now, p.held_s, 0.0012, 0.008);
    CHECK(s.kind == Step::Slow && s.wait_low);
}

// The frames no longer keeping the pace: one window of it is a moment's and changes nothing, the next is a heavier
// scene - set again from what they make.
void follows_a_heavier_scene() {
    Pace p;
    std::uint64_t now = begin(p);
    window(p, now, 0.006, 0.0, 0.012);
    for (int w = 0; w < 8; ++w) window(p, now, p.held_s, 0.003, 0.008);
    const float held = p.held_s;
    CHECK(window(p, now, 0.009, 0.0, 0.018).kind == Step::None);
    CHECK(p.held_s == held);
    CHECK(window(p, now, p.held_s, 0.003, 0.008).kind == Step::None);  // kept again: forgotten
    CHECK(window(p, now, 0.009, 0.0, 0.018).kind == Step::None);
    const Step s = window(p, now, 0.009, 0.0, 0.018);
    CHECK(s.kind == Step::Missed);
    CHECK(std::fabs(p.held_s - 0.009f * 1.02f) < 1e-6f);
}

// A lag that stays up however the pace slows is the scene's: taken, and the pace stops slowing.
void takes_a_lag_that_stays() {
    const Tuning t;
    Pace p;
    std::uint64_t now = begin(p);
    window(p, now, 0.006, 0.0, 0.012);
    for (int w = 0; w < t.settle + 2; ++w) window(p, now, p.held_s, 0.003, 0.008);
    int slows = 0;
    bool taken = false;
    for (int w = 0; w < 40 && !taken; ++w) {
        const Step s = window(p, now, p.held_s, 0.003, 0.0125);
        slows += s.kind == Step::Slow;
        taken = s.kind == Step::Taken;
    }
    CHECK(taken);
    CHECK(slows == t.accept);
    const float held = p.held_s;
    for (int w = 0; w < 4; ++w) CHECK(window(p, now, p.held_s, 0.003, 0.0125).kind == Step::None);
    CHECK(p.held_s == held);
}

// Let go: where it does not apply, and once it comes within 1% of the cap.
void lets_go() {
    Pace p;
    std::uint64_t now = begin(p);
    window(p, now, 0.006, 0.0, 0.012);
    CHECK(p.holding());
    now += ns(0.006);
    const Step s = steady_pace::note(p, now, 0, 0, 0, kCap, false);
    CHECK(s.kind == Step::LetGo && s.before > 0.0f && !p.holding());
    now += ns(0.006);
    CHECK(steady_pace::note(p, now, 0, 0, 0, 0.0f, true).kind == Step::None);  // no cap

    Pace q;
    const float cap = 1.0f / 165.0f;
    std::uint64_t at = begin(q);
    window(q, at, cap * 1.04, 0.0, 0.012, cap);
    CHECK(q.holding());
    bool reached = false;
    for (int w = 0; w < 400 && !reached; ++w) reached = window(q, at, q.held_s, 0.003, 0.008, cap).kind == Step::Reached;
    CHECK(reached && !q.holding());
}

// A stall (a load, a hitch of 200 ms or more) is no frame of a window.
void stalls_hold_nothing() {
    Pace p;
    std::uint64_t now = begin(p);
    for (int i = 0; i < 400; ++i) {
        now += ns(0.25);
        CHECK(steady_pace::note(p, now, 0, 0, 0, kCap, true).kind == Step::None);
    }
    CHECK(!p.holding());
}

// The pipeline: a stage that takes `c` seconds a frame behind a queue worth `full` seconds; the game's own thread
// takes `m`. Faster than `c`, the queue grows; full, the game is held back for the difference, out of the limiter's
// wait; with no wait left, the frames come `c` apart.
struct Pipeline {
    double c = 0.006, m = 0.003, base = 0.008, full = 0.004;
    double q = 0.0, debt = 0.0;
    std::uint64_t now = 1000000000ull, rng = 0x9e3779b97f4a7c15ull;
    std::uint64_t frames = 0, late = 0;
    double unit() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return static_cast<double>(rng >> 11) * (1.0 / 9007199254740992.0);
    }
    Step frame(Pace& p, double hitch = 0.0) {
        const double target = steady_pace::target_s(kCap, p.held_s);
        double interval, wait;
        if (target >= c) {
            const double spare = target - c;
            const double from_debt = std::min(debt, spare);
            debt -= from_debt;
            q = std::max(0.0, q - (spare - from_debt));
        } else {
            const double grow = c - target, room = std::min(grow, full - q);
            q += room;
            debt += grow - room;
        }
        q = std::min(full, q + hitch);
        const double slack = target - m;
        if (debt < slack) {
            wait = slack - debt;
            interval = target;
        } else {
            debt = std::max(slack, 0.0);
            wait = 0.0;
            interval = std::max(c, m);
        }
        ++frames;
        late += wait <= 0.0 && p.holding();
        now += ns(interval);
        const double lag = base + q + (unit() - 0.5) * 0.0004;
        // The backlog's holds: all of a frame's debt, and in bursts from 3% under what the pipeline does (as
        // measured: 0-3% of the time at 4% under, 14-22% at 2% under, 45-80% at it).
        const double near = (target - c) / c;
        const double bursts = near >= 0.03 ? 0.01 : near <= 0.0 ? 0.6 : 0.01 + 0.59 * (1.0 - near / 0.03);
        const double blocked = m < c ? std::min(interval, std::min(debt, std::max(slack, 0.0)) + bursts * interval * 0.5) : 0.0;
        return steady_pace::note(p, now, ns(wait), ns(blocked), ns(lag), kCap, true);
    }
};

// At a steady load the pace comes to within a few percent of what the pipeline does and stays, with next to no
// frame starting late; a heavier scene is followed within a second or two, a lighter one within several.
void finds_the_pipeline() {
    Pipeline pl;
    Pace p;
    for (int i = 0; i < 4000; ++i) pl.frame(p);
    CHECK(p.holding());
    pl.frames = pl.late = 0;
    double sum = 0.0;
    int fast = 0;
    for (int i = 0; i < 40000; ++i) {
        pl.frame(p);
        sum += p.held_s;
        fast += p.held_s < pl.c * 0.995;
        CHECK(p.held_s > pl.c * 0.975 && p.held_s < pl.c * 1.05);
    }
    CHECK(sum / 40000.0 < pl.c * 1.025);   // under 2.5% slower than the pipeline, on average
    CHECK(fast * 10 < 40000);              // faster than it (a probe that did not hold) under a tenth of the time
    CHECK(pl.late * 100 < pl.frames);      // under 1% of frames started late

    pl.c = 0.0075;  // heavier
    pl.base = 0.010;
    for (int i = 0; i < 400; ++i) pl.frame(p);
    CHECK(p.held_s >= pl.c * 0.99);
    for (int i = 0; i < 4000; ++i) pl.frame(p);
    CHECK(p.held_s > pl.c * 0.985 && p.held_s < pl.c * 1.05);

    pl.c = 0.005;  // lighter
    pl.base = 0.0065;
    for (int i = 0; i < 6000; ++i) pl.frame(p);
    CHECK(p.held_s > pl.c * 0.985 && p.held_s < pl.c * 1.05);

    // The game's own thread the limit (its work nearly the whole frame): the pace leaves it a little wait.
    Pipeline mb;
    mb.c = 0.004;
    mb.m = 0.006;
    Pace pm;
    for (int i = 0; i < 20000; ++i) mb.frame(pm);
    CHECK(pm.holding());
    CHECK(pm.held_s > 0.006f && pm.held_s < 0.006f * 1.08f);
}

// Hitches - the pipeline a few milliseconds behind now and then - slow the pace a step, not for good.
void hitches_pass() {
    Pipeline pl;
    Pace p;
    for (int i = 0; i < 4000; ++i) pl.frame(p);
    double sum = 0.0;
    for (int i = 0; i < 60000; ++i) {
        pl.frame(p, i % 700 == 0 ? 0.004 : 0.0);
        sum += p.held_s;
    }
    CHECK(sum / 60000.0 < pl.c * 1.04);
}

// Whatever the frames bring, the target is finite and no longer than 1/30 s.
void fuzz() {
    Pipeline src;
    for (int run = 0; run < 200; ++run) {
        Pace p;
        std::uint64_t now = 1 + static_cast<std::uint64_t>(src.unit() * 1e12);
        const float caps[] = {kCap, 1.0f / 165.0f, 1.0f / 90.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(), -1.0f, 1.0f};
        for (int i = 0; i < 6000; ++i) {
            const double r = src.unit();
            const double interval = r < 0.02 ? src.unit() * 2.0 : r < 0.04 ? 0.0 : 0.001 + src.unit() * 0.03;
            now += ns(interval);
            if (src.unit() < 0.001) now -= std::min<std::uint64_t>(now, ns(src.unit()));  // a clock that goes back
            const float cap = caps[static_cast<int>(src.unit() * 6.999)];
            steady_pace::note(p, now, ns(src.unit() * 0.02), ns(src.unit() * 0.02), src.unit() < 0.2 ? 0 : ns(src.unit() * 0.05), cap,
                              src.unit() > 0.01);
            CHECK(std::isfinite(p.held_s) && p.held_s >= 0.0f && p.held_s <= steady_pace::kThirtieth);
            const float tg = steady_pace::target_s(kCap, p.held_s);
            CHECK(std::isfinite(tg) && tg >= kCap && tg <= steady_pace::kThirtieth);
        }
    }
}
}  // namespace

int main() {
    target();
    holds_an_unreached_cap();
    probes_up_to_the_ceiling();
    room_to_spare();
    crowded_windows_start_no_try();
    slows_under_pressure();
    follows_a_heavier_scene();
    takes_a_lag_that_stays();
    lets_go();
    stalls_hold_nothing();
    finds_the_pipeline();
    hitches_pass();
    fuzz();
    if (!g_fail) std::printf("steady_pace_test: ok\n");
    return g_fail ? 1 : 0;
}
