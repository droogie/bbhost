#pragma once

// The steady pace (engine/frame_rate.cpp), as pure functions the frame-rate
// code and tests/steady_pace_test.cpp share.
//
// A cap the machine does not reach - 960, Display-Limited at 180 Hz with ~170
// frames made - leaves nothing waiting in the limiter: the command processor
// or the GPU is full, the game's frames queue behind it, and each one starts
// when the queue lets it. The queue's releases are not even (the game is let
// go a submission at a time, behind the command processor's bursts), so the
// game's steps are not, and neither are the pictures: measured on a Ryzen AI
// Max+ 395 at Central Yharnam (1080p, V-Sync off, a 960 cap, 2026-12-17) the
// game's steps changed by 1.2 ms from one to the next on average and the
// presents by 0.58 ms with nothing held; held, the steps were even and the
// presents changed by 0.10 ms.
//
// So a cap that is not reached is replaced by a held pace a little under what
// the frames manage, and the limiter - not the queue - starts each frame, on
// its grid. The limiter's wait is then the game's slack: a frame the pipeline
// holds back for a while still starts on time, as long as the wait is longer.
// What the pace may be is found from the pipeline itself, in windows of
// kWindow frames:
//   - not holding, a window whose median frame is `unreached` over the cap
//     sets the pace to that median times `headroom` (and whenever the frames
//     no longer keep a held pace - a heavier scene - it is set again so);
//   - holding, the pace is too fast when the limiter no longer waits
//     (`wait_least` of the frame: frames start late), and under pressure when
//     the pipeline's lag - a flip's call to its frame done on the GPU - has
//     risen `lag_rise` of an interval over what it is with nothing queued (at
//     Central Yharnam 8.5 ms at a 6.3 ms pace, and 12.3 ms with the queues
//     full), or the wait has fallen to `wait_fell` of what it is then (the
//     game is being held back for half its slack): the pace slows by `slow`,
//     and the `cool` windows after it, while the queue drains, are not
//     judged. A lag or a wait that stays so through `accept` slowings is not a
//     queue but the scene's, and becomes what the next are compared with;
//   - with no pressure for `calm` windows it tries 1% faster, and again after
//     `calm_again` - but not past the pace last found too fast (the ceiling),
//     which stands for `ceiling` windows - twice as long each time a try past
//     it fails at about the same pace, to `ceiling_most` - or until the lag
//     falls well under what it was then (a lighter scene). Steps that doubled
//     to 8% ran 146 -> 156 -> 170 fps past the ~160 the machine made, with
//     the game held back a second and a half each time;
//   - a window in which the backlog held the game back next to never
//     (`free_blocked`) has room to spare - several percent of it: in a
//     GPU-heavy part of Central Yharnam the share was 0-3% at 4% under what
//     the pipeline did, 14-22% at 2% under and 45-80% at it. Such a window
//     counts for `free_calm` calm ones and its try is `free_step`, and a
//     ceiling that only one slowing or one window of slow frames set does not
//     stand against it: the try goes up to that pace, and with room to spare
//     there the ceiling is gone. Without this a scene whose frames took 10%
//     longer for a second left the pace 10% slow for the ten seconds its 1%
//     steps took (104 fps over a run the pipeline did ~113 in);
//   - a window in which the backlog held it back `crowded` of the time is not
//     a calm one: no try starts from it (tries from windows 80% held back ran
//     past the pipeline, and the frames that then missed the pace set it 6-10%
//     slower);
//   - a pace within 1% of the cap is let go: the cap paces again.
// A frame longer than kStallNs (a load, a hitch) is not one to pace by.
//
// The command processor's backlog holds the game back in bursts 1-4% of the
// time with room to spare, so its share is no reason to slow by itself (taken
// as one at 2% it walked the pace from 152 to 143 fps with no lag at all):
// that is in the wait, which it shortens. It only says how fast to try.
//
// Of the rests that take a waiting limiter for room in the frame, the run
// commit's and the draw pool's (host/gxvk_rest.h) are told of no wait while
// this pace holds the frame: the wait is the pace's own, the pipeline is as
// full as it goes, and resting them with the recorder took the frames from
// ~172 a second to ~150 with the pace swinging after them. Nor, under the duty's
// rule 1 (since v0.2.40), is the held rate a cap (gxvk_rest::Window::paced): it
// follows the frames, and as a cap a rest begun at a real one - a menu that met
// it - went on through the world, the pace following the resting frames down. The recorder's own
// (host/recorder_rest.h) is told the wait: by turns in one run it spun 75-78%
// of its core without the rest and 0-1% with it (replaying 17-21% for 13%),
// for 1-5% of the frames and the same pacing - a core at 90% doing nothing,
// which is what a player sees in Task Manager. BBHOST_STEADY_RECORDER_REST=0:
// no wait for it either.
//
// Not while frames are generated (engine/fg_pace.h holds those), on a loading
// screen, or at a rate whose flips wait for a vblank (60 and under).

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace steady_pace {

constexpr float kThirtieth = 0.0333333351f;  // the game's own frame: the longest a held pace may be
constexpr std::uint32_t kWindow = 32;
constexpr std::uint64_t kStallNs = 200000000ull;

struct Tuning {
    double headroom = 1.02;        // the held interval over the one the frames managed
    double unreached = 1.03;       // the frames' interval over the cap's that says the cap is not reached
    double missed = 1.015;         // the frames' interval over the held one that says they no longer keep it
    int missed_windows = 2;        // ... for this many windows in a row (one is a moment's: a third of a second)
    double slow = 1.02;            // a step slower, under pressure
    double wait_least = 0.02;      // the limiter's wait, as a share of the frame, under which frames start late
    double wait_fell = 0.5;        // the wait under this share of its base: half the slack is gone
    double lag_rise = 0.35;        // the lag's rise over its base, in held intervals, that is pressure
    double lag_fell = 0.75;        // the lag under this share of what it was at the ceiling: a lighter scene, the ceiling goes
    double under_ceiling = 1.01;   // a probe stops this far short of the ceiling
    int accept = 3;                // slowings in a row with the lag or the wait still so before it is taken as the scene's
    int settle = 4;                // windows after the pace is set from the frames, for the queues to drain
    int cool = 2;                  // windows after a slowing that are not judged
    int calm = 6;                  // windows without pressure before the first probe
    int calm_again = 3;            // ... and between probes that went well (a pace 1% too fast shows in two or three)
    int ceiling = 48;              // windows a ceiling stands, at first
    int ceiling_most = 96;         // ... and at most: doubled each time a probe past it fails at about the same pace
    double ceiling_same = 0.025;   // how near the last one a ceiling is the same pace
    double base_drift = 0.02;      // how far a calm window moves a base towards less room, of the difference
    double probe = 0.99;           // a try: this much of the held interval
    double free_blocked = 0.03;    // the backlog held the game back under this share of a window: room to spare
    double free_step = 0.98;       // a try from such a window
    int free_calm = 3;             // calm windows such a window counts for
    double crowded = 0.25;         // ... and over this share: no try from this window
    int free_stale = 12;           // windows in a row with room to spare under a ceiling found twice: it is stale
};

struct Pace {
    float held_s = 0.0f;       // the held frame interval, 0 when not holding
    float lag_base_s = 0.0f;   // the pipeline's lag with nothing queued, 0 when not known
    float wait_base_s = 0.0f;  // the limiter's wait then, 0 when not known
    float ceil_s = 0.0f;       // the interval last found too fast
    float ceil_lag_s = 0.0f;   // the lag's base when it was
    int ceil_left = 0;         // windows the ceiling still stands, 0: none
    int ceil_life = 0;         // the windows it was given
    int settle = 0, calm = 0, probes = 0, soft = 0, cool = 0;
    int miss = 0;        // windows in a row whose frames did not keep the pace
    int free_run = 0;    // calm windows in a row with room to spare
    int ceil_fails = 0;  // slowings at about the ceiling's pace since it was set from the frames or elsewhere
    std::uint32_t n = 0;       // this window's frames
    std::uint32_t windows = 0;
    float intervals[kWindow] = {}, waits[kWindow] = {}, lags[kWindow] = {};
    std::uint32_t lag_n = 0;   // this window's frames with a lag
    double blocked_s = 0.0, span_s = 0.0;
    std::uint64_t last_ns = 0;
    bool holding() const { return held_s > 0.0f; }
};

// What one frame's note did, for the log.
struct Step {
    enum Kind : std::uint8_t {
        None,
        LetGo,    // pacing stopped (no cap, a loading screen, frames generated): `before` let go
        Reached,  // the pace came within 1% of the cap: `before` let go, the cap paces
        Hold,     // a cap not reached: the pace set from the frames
        Missed,   // the frames no longer kept the pace: set again from them
        Slow,     // too fast, or pressure: a step slower
        Taken,    // the lag or the wait stayed so: taken as the scene's
        Probe,    // calm: a step faster
    };
    Kind kind = None;
    float before = 0.0f;
    double interval_s = 0.0, wait_s = 0.0, lag_s = 0.0, blocked = 0.0;  // the window's medians, the backlog's share
    bool late = false, lag_high = false, wait_low = false;
    bool window = false;  // a window ended with this frame (its medians are set)
    double lag_max_s = 0.0, interval_max_s = 0.0, wait_min_s = 0.0;
};

namespace detail {
inline double median(float* v, std::uint32_t n) {
    if (!n) return 0.0;
    std::nth_element(v, v + n / 2, v + n);
    return v[n / 2];
}
inline void set_from(Pace& p, double interval, const Tuning& t) {
    p.held_s = static_cast<float>(interval * t.headroom);
    // What the frames made with nothing held is the most the pipeline does.
    p.ceil_s = static_cast<float>(interval);
    p.ceil_lag_s = 0.0f;
    p.ceil_left = p.ceil_life = t.ceiling;
    p.lag_base_s = p.wait_base_s = 0.0f;
    p.settle = t.settle;
    p.calm = p.probes = p.soft = p.cool = 0;
    p.ceil_fails = p.miss = p.free_run = 0;
}
}  // namespace detail

// The frame just paced, at `now_ns` with the limiter's wait `wait_ns` in it,
// `blocked_ns` of it held back by the command processor's backlog (any
// thread's) and `lag_ns` the pipeline's lag over the flips
// completed in it (0: none completed), under the cap's interval `cap`.
// `pacing`: the steady pace applies now.
inline Step note(Pace& p, std::uint64_t now_ns, std::uint64_t wait_ns, std::uint64_t blocked_ns, std::uint64_t lag_ns, float cap,
                 bool pacing, const Tuning& t = {}) {
    Step s;
    const std::uint64_t was = p.last_ns;
    p.last_ns = now_ns;
    if (!pacing || !(cap > 0.0f)) {
        if (p.held_s > 0.0f) {
            s.kind = Step::LetGo;
            s.before = p.held_s;
        }
        p.held_s = p.lag_base_s = p.wait_base_s = 0.0f;
        p.ceil_left = 0;
        p.n = p.lag_n = 0;
        p.blocked_s = p.span_s = 0.0;
        return s;
    }
    if (!was || now_ns < was || now_ns - was > kStallNs) return s;
    const double frame = static_cast<double>(now_ns - was) * 1e-9;
    p.intervals[p.n] = static_cast<float>(frame);
    p.waits[p.n] = static_cast<float>(static_cast<double>(wait_ns) * 1e-9);
    if (lag_ns) p.lags[p.lag_n++] = static_cast<float>(static_cast<double>(lag_ns) * 1e-9);
    p.blocked_s += static_cast<double>(blocked_ns) * 1e-9;
    p.span_s += frame;
    if (++p.n < kWindow) return s;

    s.window = true;
    s.lag_max_s = p.lag_n ? *std::max_element(p.lags, p.lags + p.lag_n) : 0.0;
    s.interval_max_s = *std::max_element(p.intervals, p.intervals + kWindow);
    s.wait_min_s = *std::min_element(p.waits, p.waits + kWindow);
    const double interval = detail::median(p.intervals, kWindow), wait = detail::median(p.waits, kWindow);
    const double lag = p.lag_n >= kWindow / 2 ? detail::median(p.lags, p.lag_n) : 0.0;
    const double blocked = p.span_s > 0.0 ? p.blocked_s / p.span_s : 0.0;
    p.n = p.lag_n = 0;
    p.blocked_s = p.span_s = 0.0;
    ++p.windows;
    s.before = p.held_s;
    s.interval_s = interval;
    s.wait_s = wait;
    s.lag_s = lag;
    s.blocked = blocked;

    if (p.ceil_left > 0) --p.ceil_left;
    if (p.held_s <= 0.0f) {
        if (interval > static_cast<double>(cap) * t.unreached) {
            detail::set_from(p, interval, t);
            s.kind = Step::Hold;
        }
    } else if (interval > static_cast<double>(p.held_s) * t.missed) {
        // One such window is left as it is (a moment's load: set from it, the pace was 6-10% slow for the seconds
        // its way back took); the next says the scene's frames take that long.
        if (++p.miss >= t.missed_windows) {
            detail::set_from(p, interval, t);
            s.kind = Step::Missed;
        }
    } else if ((p.miss = 0, p.settle > 0)) {
        // The queues the unheld frames filled drain: the lag falls, and the wait rises, to what they are with
        // nothing queued.
        --p.settle;
        if (lag > 0.0) p.lag_base_s = static_cast<float>(p.lag_base_s > 0.0f ? std::min<double>(p.lag_base_s, lag) : lag);
        p.wait_base_s = static_cast<float>(std::max<double>(p.wait_base_s, wait));
        if (!p.settle) p.ceil_lag_s = p.lag_base_s;
    } else if (p.cool > 0) {
        --p.cool;  // after a slowing: its queue is still draining
    } else {
        const double held = p.held_s;
        s.late = wait < interval * t.wait_least;
        s.lag_high = lag > 0.0 && p.lag_base_s > 0.0f && lag > static_cast<double>(p.lag_base_s) + t.lag_rise * held;
        s.wait_low = p.wait_base_s > 0.0f && wait < static_cast<double>(p.wait_base_s) * t.wait_fell;
        if (!s.late && (s.lag_high || s.wait_low) && p.soft >= t.accept) {
            if (lag > 0.0) p.lag_base_s = static_cast<float>(lag);
            p.wait_base_s = static_cast<float>(wait);
            p.soft = 0;
            p.ceil_left = 0;  // those slowings were not for a pace too fast
            s.kind = Step::Taken;
        } else if (s.late || s.lag_high || s.wait_low) {
            // The same pace found too fast again after its ceiling had gone: the pipeline has not changed, and
            // the next try can wait twice as long.
            const bool same = p.ceil_s > 0.0f && p.ceil_left == 0 && p.ceil_life > 0 &&
                              std::fabs(held - static_cast<double>(p.ceil_s)) <= static_cast<double>(p.ceil_s) * t.ceiling_same;
            const bool near = p.ceil_s > 0.0f && std::fabs(held - static_cast<double>(p.ceil_s)) <= static_cast<double>(p.ceil_s) * t.ceiling_same;
            p.ceil_fails = near ? p.ceil_fails + 1 : 0;
            p.ceil_life = same ? std::min(p.ceil_life * 2, t.ceiling_most) : std::max(std::min(p.ceil_life, t.ceiling_most), t.ceiling);
            if (!same && p.ceil_left == 0) p.ceil_life = t.ceiling;
            p.ceil_s = p.held_s;
            p.ceil_lag_s = p.lag_base_s;
            p.ceil_left = p.ceil_life;
            p.held_s = static_cast<float>(held * t.slow);
            p.soft = s.late ? 0 : p.soft + 1;
            p.calm = p.probes = p.free_run = 0;
            p.cool = t.cool;
            s.kind = Step::Slow;
        } else {
            p.soft = 0;
            // Towards more room at once, towards less slowly: a scene whose frames take longer has more lag
            // and less wait with nothing queued, but a pace a fraction of a percent too fast raises the lag
            // a little every window too, and a base that followed it at a tenth of the difference a window
            // never saw it rise (the pace then ran until the queues were full).
            if (lag > 0.0) {
                const double base = p.lag_base_s;
                p.lag_base_s = static_cast<float>(base > 0.0 ? std::min(lag, base + (lag - base) * t.base_drift) : lag);
            }
            {
                const double base = p.wait_base_s;
                p.wait_base_s = static_cast<float>(base > 0.0 ? std::max(wait, base + (wait - base) * t.base_drift) : wait);
            }
            if (p.ceil_left > 0 && p.ceil_lag_s > 0.0f && lag > 0.0 && lag < static_cast<double>(p.ceil_lag_s) * t.lag_fell) p.ceil_left = 0;
            // Room to spare, and a ceiling one moment set: the tries go up to it, and with room to spare at it,
            // it is gone.
            const bool free = blocked < t.free_blocked;
            // A ceiling found twice stands for its windows - but not against room to spare window after window
            // under it: the pipeline does more now (a lighter scene; a pace sat 25% under what it did for the 17 s
            // such a ceiling had left, the command processor 72% busy).
            p.free_run = free ? p.free_run + 1 : 0;
            if (p.ceil_left > 0 && p.ceil_fails > 0 && p.free_run >= t.free_stale) p.ceil_fails = 0;
            const bool reach = free && p.ceil_fails == 0;
            if (reach && p.ceil_left > 0 && held <= static_cast<double>(p.ceil_s) * 1.001) p.ceil_left = 0;
            if (blocked > t.crowded) p.calm = 0;
            else p.calm += free ? t.free_calm : 1;
            if (p.calm >= (p.probes ? t.calm_again : t.calm)) {
                p.calm = 0;
                double next = held * (free ? t.free_step : t.probe);
                if (p.ceil_left > 0) next = std::max(next, static_cast<double>(p.ceil_s) * (reach ? 1.0 : t.under_ceiling));
                if (next < held * 0.9995) {
                    p.held_s = static_cast<float>(next);
                    ++p.probes;
                    s.kind = Step::Probe;
                }
            }
        }
    }
    if (!(p.held_s >= 0.0f)) p.held_s = 0.0f;  // NaN
    p.held_s = std::min(p.held_s, kThirtieth);
    if (p.held_s > 0.0f && p.held_s <= cap * 1.01f) {
        p.held_s = p.lag_base_s = p.wait_base_s = 0.0f;  // the cap is reached again: the cap paces
        p.ceil_left = 0;
        s.kind = Step::Reached;
    }
    return s;
}

// The limiter's target: the cap's interval, or a held pace longer than it.
inline float target_s(float cap, float held_s) { return cap > 0.0f && held_s > cap ? held_s : cap; }

}  // namespace steady_pace
