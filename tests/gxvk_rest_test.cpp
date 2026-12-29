// The draw pool's duty (host/gxvk_rest.h), without the game: windows of the
// main loop's frame fed to the rule, and when a rest begins and ends checked.
// At a cap: two windows in a row with the limiter waiting 15% or more begin a
// rest; the command processor busy 85% with the wait under 15% (the medians of
// three windows at the cap) ends it, and so does a wait under 8%
// with the game held back by the command processor 20% or more (the median of
// six windows) - not a wait under 8% alone; a rest that ended within 30 s
// makes the next wait (5 s, doubling to 160 s; a long rest, or one a loading
// screen came into, sets it back). A frame under 85% of its cap is held by no
// cap, however the limiter waits: such a window counts toward no rest at it,
// and the median of the three windows' frame rates under 85% of the cap ends a
// rest at it - unless the GPU is busy 90% over the last three windows (their
// mean). With no cap holding the frame the frame
// rate decides, both ways at the place: a probe 10 s after the pool began to
// work (rest three windows of the switch's and eight counted, then work as long)
// rests it when the rest's frame rate is under 0.5% slower than the median of
// the work on either side - or under 8% slower with the game held back under 10%
// while it rested - and keeps it working otherwise; 8% slower after three
// counted windows decides at once, and 20% slower in two windows in a row even
// before. A rest an experiment decided asks
// anew (work, then rest again) after the interval, twice as far each time (20
// s to 240 s), and at once with the game held back 20% and the frame 5%
// slower than it found it resting. GPU-bound (90%, two windows): a rest until
// the GPU's median of six windows is under 80% - and with no cap holding the
// frame, one that ran 8% slower than the GPU-bound windows that began it ends
// judged: the pool works, and no GPU-bound rest and no probe come for 40 s, then
// 160, then 240. A loading screen drops an
// experiment, ends any rest but one at a cap, and starts the place's
// experiments again 10 s after it - 40 s, where the last one's answer was that
// clear.
#include "host/gxvk_rest.h"

#include <cstdint>
#include <cstdio>
#include <initializer_list>

namespace {

int g_failures = 0;
void check(bool ok, const char* what, int at) {
    if (ok) return;
    if (++g_failures <= 24) std::printf("FAIL: %s (window %d)\n", what, at);
}

constexpr std::uint64_t kSec = 1'000'000'000ull, kWin = kSec / 2;

gxvk_rest::Window win(double slack, float cap = 60.0f, double cp = 0.6, double held = 0.0, double gpu = 0.5, bool loading = false) {
    gxvk_rest::Window w;
    w.slack = slack;
    w.cp = cp;
    w.held = held;
    w.gpu = gpu;
    w.cap_fps = cap;
    w.loading = loading;
    w.fps = cap > 0 && slack > 0 ? cap : 100.0;
    return w;
}
gxvk_rest::Window loading_window() { return win(0.0, 0.0f, 0.1, 0.0, 0.2, true); }
// Uncapped (the limiter waits for nothing) at `fps`, the game held back `held` of the window.
gxvk_rest::Window openf(double held, double fps, double gpu = 0.5) {
    gxvk_rest::Window w = win(0.0, 960.0f, 0.6, held, gpu);
    w.fps = fps;
    return w;
}
// A frame time from the windows' floats against the case's (to 0.01 ms).
bool near(double a, double b) { return a > b - 0.01 && a < b + 0.01; }
// The window's frames (half a second at its frame rate, or 120 frames, as frame_paced closes them): two of them
// `spike_ms` long, the rest at the frame rate's - a phase of eight such windows has its 99th-percentile frame at spike_ms
// (16 of ~480-960 frames), and its late ones as FlipWindow counts them (longer than kLate times the window's mean).
gxvk_rest::Window framed(gxvk_rest::Window w, double spike_ms) {
    const int half = static_cast<int>(w.fps / 2 + 0.5);
    w.frames = half < 120 ? half : 120;
    const float base = static_cast<float>(1000.0 / w.fps);
    double sum = 0;
    for (int k = 0; k < w.frames; ++k) sum += k < 2 ? static_cast<float>(spike_ms) : base;
    w.late = 0;
    for (int k = 0; k < gxvk_rest::kTopFrames; ++k) {
        w.top_ms[k] = k < w.frames ? (k < 2 ? static_cast<float>(spike_ms) : base) : 0.0f;
        if (k < w.frames && w.top_ms[k] > gxvk_rest::kLate * sum / w.frames) ++w.late;
    }
    return w;
}

// A place, uncapped: its frame rate working and resting, the game held back in each, and the switch's windows (the
// first two after the pool's state changed) at `switch_fps`.
struct Place {
    double work = 100, rest = 100;
    double held_work = 0, held_rest = 0;
    double switch_fps = 0;  // 0: as the state's own
};
struct Sim {
    gxvk_rest::State s;
    std::uint64_t t = 100 * kSec;
    Sim() { s.gpu_rests = true; }  // (the GPU-bound rests' blocks; the default without them is tested on its own)
    bool was = false;
    int since = 0, changes = 0, rested = 0, windows = 0;
    // One window at place p in the state the pool is in (the switch's kSkip windows at p.switch_fps).
    gxvk_rest::Step one(const Place& p, double drift = 0.0) {
        const bool r = s.resting;
        if (r != was) {
            was = r;
            since = 0;
        }
        double fps = (r ? p.rest : p.work) * (1.0 + drift);
        if (since++ < gxvk_rest::kSkip && p.switch_fps > 0) fps = p.switch_fps;
        const gxvk_rest::Step k = gxvk_rest::step(s, openf(r ? p.held_rest : p.held_work, fps), t += kWin);
        if (k != gxvk_rest::kStay) ++changes;
        if (s.resting) ++rested;
        ++windows;
        return k;
    }
    void run(const Place& p, int n) {
        for (int k = 0; k < n; ++k) one(p);
    }
};
// A place uncapped whose frame is the GPU's while the pool works: its frame rate, the GPU's busy share and the game held
// back in each state (rule 1's GPU trial).
struct GpuPlace {
    double work = 128, rest = 109;
    double gpu_work = 0.98, gpu_rest = 0.84;
    double held_work = 0.24, held_rest = 0.70;
};
struct GSim {
    gxvk_rest::State s;
    std::uint64_t t = 100 * kSec;
    GSim() { s.gpu_rests = true; }  // (rule 1's GPU trial: BBHOST_GXVK_REST_GPU=1; the default without it is tested on its own)
    int changes = 0, rested = 0, windows = 0;
    // One window at place p in the state the pool is in, the frame `drift` off the place's (a place growing heavier
    // or lighter).
    gxvk_rest::Step one(const GpuPlace& p, double drift = 0.0) {
        const bool r = s.resting;
        const double fps = (r ? p.rest : p.work) * (1.0 + drift);
        const gxvk_rest::Step k = gxvk_rest::step(s, openf(r ? p.held_rest : p.held_work, fps, r ? p.gpu_rest : p.gpu_work), t += kWin);
        if (k != gxvk_rest::kStay) ++changes;
        if (s.resting) ++rested;
        ++windows;
        return k;
    }
    void run(const GpuPlace& p, int n) {
        for (int k = 0; k < n; ++k) one(p);
    }
    // A loading screen's windows: the place starts over.
    void arrive(int n = 4) {
        for (int k = 0; k < n; ++k) gxvk_rest::step(s, loading_window(), t += kWin);
    }
    // Rule 1: the place's first 10 s after its loading screen (kGpuFirstNs) at p, working - no trial begins in them; the
    // next window may begin one.
    void settle(const GpuPlace& p) {
        for (int k = 0; t + kWin < s.gpu_allowed_at && k < 400; ++k) check(one(p) == gxvk_rest::kStay && !s.resting, "a trial in the place's first 10 s", k);
    }
};

// Steps `w` until a rest begins, at most `most` windows (a rule that never rests fails, not hangs).
bool until_rest(gxvk_rest::State& s, const gxvk_rest::Window& w, std::uint64_t& t, int most = 2000) {
    for (int k = 0; k < most; ++k)
        if (gxvk_rest::step(s, w, t += kWin) == gxvk_rest::kRest) return true;
    check(false, "no rest in time", most);
    return false;
}

}  // namespace

int main() {
    using gxvk_rest::kRest;
    using gxvk_rest::kStay;
    using gxvk_rest::kWake;
    using gxvk_rest::State;
    using gxvk_rest::step;
    std::uint64_t t = 100 * kSec;
    constexpr int kPhaseWindows = gxvk_rest::kSkip + gxvk_rest::kPhase;  // an experiment's phase: the switch's and the counted
    static_assert(gxvk_rest::kSkip == 3 && gxvk_rest::kPhase == 8 && gxvk_rest::kEarly == 3, "the phases' windows the cases count on");
    // Without experiments (the run commit's duty, host/list_resolve.h): uncapped and not GPU-bound it works for good - no
    // probe ever; a cap holding the frame and a GPU-bound frame still rest it, and the CP's saturation still ends a cap's rest.
    {
        State s;
        s.experiments = false;
        for (int k = 0; k < 2000; ++k) check(step(s, openf(0.0, 120.0), t += kWin) == kStay && !s.resting, "a probe without experiments", k);
        State c;
        c.experiments = false;
        check(step(c, win(0.3), t += kWin) == kStay && step(c, win(0.3), t += kWin) == kRest && c.why == gxvk_rest::kWhyCap,
              "no rest at a cap without experiments", 0);
        for (int k = 0; k < 2; ++k) step(c, win(0.3, 60.0f, 0.97), t += kWin);
        check(step(c, win(0.3, 60.0f, 0.97), t += kWin) == kWake, "a saturated CP does not end the cap's rest without experiments", 1);
        for (int k = 0; k < 2000; ++k) check(step(c, openf(0.0, 120.0), t += kWin) != kRest, "a probe after the cap's rest without experiments", k);
        State g;
        g.experiments = false;
        g.rule = 0;  // (v0.2.38's rule: two windows; rule 1's trial without experiments is below)
        check(step(g, openf(0.0, 50.0, 0.95), t += kWin) == kStay && step(g, openf(0.0, 50.0, 0.95), t += kWin) == kRest &&
                  g.why == gxvk_rest::kWhyGpu,
              "no GPU-bound rest without experiments", 2);
    }
    // A cap holding the frame: the second window in a row begins the rest, not the first.
    {
        State s;
        check(step(s, win(0.3), t += kWin) == kStay, "a rest after one window", 0);
        check(step(s, win(0.3), t += kWin) == kRest && s.resting && s.why == gxvk_rest::kWhyCap, "no rest after two", 1);
        // Resting on while the limiter waits 8% or more and the command processor keeps up - the game held back or not:
        // the cap still holds the frame.
        check(step(s, win(0.10), t += kWin) == kStay && s.resting, "woken at a 10% wait", 2);
        for (int k = 0; k < 6; ++k) check(step(s, win(0.10, 60.0f, 0.6, 0.5), t += kWin) == kStay && s.resting, "woken held back at a 10% wait", k);
        check(step(s, win(0.12, 60.0f, 0.84), t += kWin) == kStay && s.resting, "woken at 84% busy", 3);
        // The command processor busy 85% ends it where the frame meets its cap narrowly (a wait under 15%), over the
        // medians of the last three windows at the cap - not with the wait at 15% or more: the cap holds the frame with
        // room there (Old Yharnam at a 90 cap on two Xeon Gold 6230: 90-98% busy at rest, the frame waiting 15-21%, the
        // game held back 0-2%).
        for (int k = 0; k < 6; ++k) check(step(s, win(0.3, 60.0f, 0.91), t += kWin) == kStay && s.resting, "woken at 91% busy, a 30% wait", k);
        check(step(s, win(0.149, 60.0f, 0.86), t += kWin) == kStay && s.resting, "woken by one window at a 14.9% wait", 4);
        check(step(s, win(0.149, 60.0f, 0.86), t += kWin) == kWake && !s.resting && s.event == gxvk_rest::kEvCapWake,
              "not woken at 86% busy, a 14.9% wait", 4);
        // A frame hovering at the 8% line is one at the cap: two busy windows, one just off the cap (a 5% wait) and one busy
        // one end it (12%/5% alternating at 95% busy rested on for good with the count started again at each
        // window off the cap); a window with no cap at all (no limiter) starts the count again.
        State r;
        step(r, win(0.3), t += kWin);
        check(step(r, win(0.3), t += kWin) == kRest, "no rest after two", 5);
        for (int k = 0; k < 2; ++k) check(step(r, win(0.12, 60.0f, 0.9), t += kWin) == kStay, "woken before three busy windows", k);
        check(step(r, win(0.05, 60.0f, 0.6), t += kWin) == kStay && step(r, win(0.12, 60.0f, 0.9), t += kWin) == kWake && !r.resting,
              "not woken hovering at the 8% line", 6);
        State a;
        for (int k = 0; k < 12 && !a.resting; ++k) step(a, win(0.3), t += kWin);
        check(a.resting, "no rest", 6);
        const double hover[] = {0.12, 0.05};
        int woke_at = -1;
        for (int k = 0; k < 20 && woke_at < 0; ++k)
            if (step(a, win(hover[k % 2], 60.0f, 0.95), t += kWin) == kWake) woke_at = k;
        check(woke_at >= 0 && woke_at <= 5, "12%/5% alternating at 95% busy not woken within six windows", woke_at);
        State z;
        step(z, win(0.3), t += kWin);
        step(z, win(0.3), t += kWin);
        for (int k = 0; k < 2; ++k) step(z, win(0.12, 60.0f, 0.9), t += kWin);
        check(step(z, win(0.0, 0.0f, 0.6), t += kWin) == kStay && step(z, win(0.12, 60.0f, 0.9), t += kWin) == kStay && z.resting,
              "woken by busy windows across a window with no cap", 6);
        // ... and a loading screen between them starts the three again.
        State l;
        step(l, win(0.3), t += kWin);
        check(step(l, win(0.3), t += kWin) == kRest, "no rest after two", 8);
        for (int k = 0; k < 2; ++k) step(l, win(0.12, 60.0f, 0.9), t += kWin);
        step(l, loading_window(), t += kWin);
        check(step(l, win(0.12, 60.0f, 0.9), t += kWin) == kStay && l.resting, "woken by busy windows across a loading screen", 9);
        // Old Yharnam's waits at a 90 cap (15-21% a window, one of 14%) rest on with the command processor 85-91% busy;
        // 92% or more over the medians ends the rest however long the limiter waits - a saturated command processor drops
        // frames resting (Old Yharnam at 90, 92-97% busy at rest: 4-15 frames of 30 s over 16.7 ms against 2 working).
        State o;
        step(o, win(0.19, 90.0f, 0.70), t += kWin);
        check(step(o, win(0.21, 90.0f, 0.69), t += kWin) == kRest, "no rest at Old Yharnam's 90 cap", 7);
        const double waits[] = {0.20, 0.17, 0.15, 0.19, 0.14, 0.21, 0.18, 0.16, 0.19, 0.20};
        for (int k = 0; k < 40; ++k)
            check(step(o, win(waits[k % 10], 90.0f, 0.85 + 0.015 * (k % 5)), t += kWin) == kStay && o.resting, "woken at Old Yharnam's 90 cap, 85-91% busy", k);
        check(step(o, win(0.20, 90.0f, 0.94), t += kWin) == kStay && step(o, win(0.17, 90.0f, 0.96), t += kWin) == kWake && !o.resting &&
                  o.event == gxvk_rest::kEvCapWake,
              "not woken by a saturated command processor (the medians 92% or more)", 8);
    }
    // At a 15% wait two windows rest the pool as at any cap (no trial there).
    {
        State s;
        step(s, win(0.15), t += kWin);
        check(step(s, win(0.15), t += kWin) == kRest && s.why == gxvk_rest::kWhyCap, "no rest at 15%", 60);
        // A wait under 8% alone does not end it: the frame misses its cap, but not for the command processor.
        for (int k = 0; k < 8; ++k) check(step(s, win(0.05, 60.0f, 0.6, 0.0), t += kWin) == kStay && s.resting, "woken at a 5% wait alone", k);
        // With the game held back 25% the fourth such window ends it: the median of the last six reaches 25%.
        for (int k = 0; k < 3; ++k) check(step(s, win(0.05, 60.0f, 0.6, 0.25), t += kWin) == kStay, "woken before four held windows", k);
        check(step(s, win(0.05, 60.0f, 0.6, 0.25), t += kWin) == kWake, "not woken by the game held back at a missed cap", 4);
        // A loading screen (no cap) does not end a rest at a cap.
        State u;
        step(u, win(0.3), t += kWin);
        step(u, win(0.3), t += kWin);
        for (int k = 0; k < 10; ++k) check(u.resting && step(u, loading_window(), t += kWin) == kStay && u.resting, "a cap's rest woken by a loading screen", k);
    }
    // Near the cap (the limiter waiting 8% to 15%): two windows begin a trial rest (no experiment there either). Past the
    // switch's three windows, with the counted three keeping a rest at the cap (their medians) the rest goes on as a cap's;
    // with the frame missing its cap without the pool (a wait under 8%), or the command processor 85% busy at a wait under
    // 15%, the pool works again and the next trial waits the backoff, doubled as after a short rest at a cap. (Until
    // 2026-11-10 a working pool never rested there.)
    {
        State s;
        check(step(s, win(0.149), t += kWin) == kStay && !s.resting && s.phase == gxvk_rest::kNoPhase, "a trial or a probe after one window", 0);
        check(step(s, win(0.149), t += kWin) == kRest && s.resting && s.why == gxvk_rest::kWhyNear && s.event == gxvk_rest::kEvNearTrial,
              "no trial after two near the cap", 1);
        // The switch's windows are not counted (3% there), then three at 10%: the cap holds without the pool.
        for (int k = 0; k < gxvk_rest::kSkip; ++k) check(step(s, win(0.03), t += kWin) == kStay && s.why == gxvk_rest::kWhyNear, "a trial ended in the switch's windows", k);
        for (int k = 0; k < gxvk_rest::kTrialWindows - 1; ++k) check(step(s, win(0.10), t += kWin) == kStay && s.why == gxvk_rest::kWhyNear, "a trial ended early", k);
        check(step(s, win(0.10), t += kWin) == kStay && s.resting && s.why == gxvk_rest::kWhyCap && s.event == gxvk_rest::kEvNearRests,
              "the trial did not rest on at a 10% wait", 2);
        // Resting on as at any cap: a wait under 8% alone does not end it; the command processor 85% busy at a narrow cap
        // does (the third such window: the medians of three).
        for (int k = 0; k < 8; ++k) check(step(s, win(0.05, 60.0f, 0.6, 0.0), t += kWin) == kStay && s.resting, "woken at a 5% wait alone", k);
        for (int k = 0; k < gxvk_rest::kCapWindows - 1; ++k) check(step(s, win(0.10, 60.0f, 0.9), t += kWin) == kStay, "woken before three busy windows", k);
        check(step(s, win(0.10, 60.0f, 0.9), t += kWin) == kWake && !s.resting, "not woken at 90% busy", 3);
        // One counted window under 8% among three does not end the trial (the median); a trial whose frame misses the cap
        // without the pool (a 3% wait) works again, and the next trial waits the doubled backoff.
        State h;
        step(h, win(0.11), t += kWin);
        check(step(h, win(0.11), t += kWin) == kRest, "no trial at 11%", 4);
        for (int k = 0; k < gxvk_rest::kSkip; ++k) step(h, win(0.11), t += kWin);
        step(h, win(0.05), t += kWin);
        step(h, win(0.11), t += kWin);
        check(h.resting && h.why == gxvk_rest::kWhyNear, "a trial ended early", 5);
        check(step(h, win(0.11), t += kWin) == kStay && h.why == gxvk_rest::kWhyCap, "one window under 8% ended the trial", 6);
        State m;
        step(m, win(0.12), t += kWin);
        check(step(m, win(0.12), t += kWin) == kRest && m.why == gxvk_rest::kWhyNear, "no trial at 12%", 7);
        // (Two counted windows off the cap agree: decided at the second.)
        for (int k = 0; k < gxvk_rest::kSkip + 1; ++k) check(step(m, win(0.03), t += kWin) == kStay, "a trial ended early", k);
        check(step(m, win(0.03), t += kWin) == kWake && !m.resting && m.event == gxvk_rest::kEvNearWorks &&
                  m.backoff_ns == 2 * gxvk_rest::kBackoffFirstNs && m.allowed_at == t + m.backoff_ns,
              "a trial that missed the cap did not wake the pool with the backoff doubled", 8);
        while (t + kWin < m.allowed_at) check(step(m, win(0.12), t += kWin) == kStay && !m.resting, "a trial inside the backoff", 9);
        check(until_rest(m, win(0.12), t) && m.why == gxvk_rest::kWhyNear && t >= m.allowed_at, "no trial after the backoff", 10);
        // Two counted windows that agree decide the trial (they fix the medians of three): both off the cap fail at the
        // second, both with room (15% or more) hold at the second.
        State e;
        step(e, win(0.12), t += kWin);
        check(step(e, win(0.12), t += kWin) == kRest && e.why == gxvk_rest::kWhyNear, "no trial at 12%", 16);
        for (int k = 0; k < gxvk_rest::kSkip; ++k) step(e, win(0.12), t += kWin);
        check(step(e, win(0.03), t += kWin) == kStay && e.why == gxvk_rest::kWhyNear, "a trial decided at its first counted window", 17);
        check(step(e, win(0.04), t += kWin) == kWake && e.event == gxvk_rest::kEvNearWorks, "two counted windows off the cap did not end the trial", 18);
        State g2;
        step(g2, win(0.12), t += kWin);
        step(g2, win(0.12), t += kWin);
        for (int k = 0; k < gxvk_rest::kSkip; ++k) step(g2, win(0.12), t += kWin);
        step(g2, win(0.16), t += kWin);
        check(step(g2, win(0.20), t += kWin) == kStay && g2.why == gxvk_rest::kWhyCap && g2.event == gxvk_rest::kEvNearRests,
              "two counted windows with room did not rest on", 19);
        // ... and two that disagree wait for the third: 3% then 12%, then 12% rests on (the medians 12%).
        State d3;
        step(d3, win(0.12), t += kWin);
        step(d3, win(0.12), t += kWin);
        for (int k = 0; k < gxvk_rest::kSkip; ++k) step(d3, win(0.12), t += kWin);
        step(d3, win(0.03), t += kWin);
        check(step(d3, win(0.12), t += kWin) == kStay && d3.why == gxvk_rest::kWhyNear, "a trial decided by two windows that disagree", 20);
        check(step(d3, win(0.12), t += kWin) == kStay && d3.why == gxvk_rest::kWhyCap, "the third window did not decide", 21);
        // One window with room and one off the cap disagree too: the third decides (5%: it works again).
        State d4;
        step(d4, win(0.12), t += kWin);
        step(d4, win(0.12), t += kWin);
        for (int k = 0; k < gxvk_rest::kSkip; ++k) step(d4, win(0.12), t += kWin);
        step(d4, win(0.20), t += kWin);
        check(step(d4, win(0.05), t += kWin) == kStay && d4.why == gxvk_rest::kWhyNear, "a trial decided by one window with room", 22);
        check(step(d4, win(0.05), t += kWin) == kWake && !d4.resting, "the third window off the cap did not decide", 23);
        // Busy at a narrow cap twice in three (the medians: 90% busy, a 12% wait) works again, a roomy window between.
        State b3;
        step(b3, win(0.12), t += kWin);
        step(b3, win(0.12), t += kWin);
        for (int k = 0; k < gxvk_rest::kSkip; ++k) step(b3, win(0.12), t += kWin);
        step(b3, win(0.10, 60.0f, 0.9), t += kWin);
        step(b3, win(0.20, 60.0f, 0.6), t += kWin);
        check(step(b3, win(0.12, 60.0f, 0.9), t += kWin) == kWake && !b3.resting, "a trial busy at a narrow cap in two of three rested on", 24);
        // A trial whose windows would wake a rest at the cap - the command processor 90% busy at a 10% wait - works again.
        State c;
        step(c, win(0.11), t += kWin);
        check(step(c, win(0.11), t += kWin) == kRest && c.why == gxvk_rest::kWhyNear, "no trial at 11%", 11);
        // (Two counted windows busy at a narrow cap agree: decided at the second.)
        for (int k = 0; k < gxvk_rest::kSkip + 1; ++k) step(c, win(0.10, 60.0f, 0.9), t += kWin);
        check(c.resting && c.why == gxvk_rest::kWhyNear, "a trial ended early", 12);
        check(step(c, win(0.10, 60.0f, 0.9), t += kWin) == kWake && !c.resting, "a trial at 90% busy and a 10% wait rested on", 13);
        // Under an 8% wait (the frame misses its cap) no trial.
        State u;
        for (int k = 0; k < 19; ++k) check(step(u, win(0.07), t += kWin) == kStay && !u.resting, "a trial at a 7% wait", k);
        // A loading screen in a trial: the rest goes on as a cap's, and nothing near the cap is carried over.
        State l;
        step(l, win(0.10), t += kWin);
        step(l, win(0.10), t += kWin);
        check(l.why == gxvk_rest::kWhyNear, "no trial", 14);
        check(step(l, loading_window(), t += kWin) == kStay && l.resting && l.why == gxvk_rest::kWhyCap && l.near == 0,
              "a trial across a loading screen", 15);
        // Working, a loading screen between two windows near the cap starts their count again.
        State w;
        step(w, win(0.10), t += kWin);
        step(w, loading_window(), t += kWin);
        check(step(w, win(0.10), t += kWin) == kStay && !w.resting, "a trial across a loading screen's windows", 16);
        // A trial whose two counted windows leave the frame room (a 20% wait) with the command processor saturated (95%)
        // works again at once: a saturated command processor ends a cap's rest however long the limiter waits.
        State g;
        step(g, win(0.12), t += kWin);
        check(step(g, win(0.12), t += kWin) == kRest && g.why == gxvk_rest::kWhyNear, "no trial at 12%", 17);
        for (int k = 0; k < gxvk_rest::kSkip; ++k) step(g, win(0.12), t += kWin);
        check(step(g, win(0.20, 60.0f, 0.95), t += kWin) == kStay && g.why == gxvk_rest::kWhyNear, "a trial decided on one window", 18);
        check(step(g, win(0.20, 60.0f, 0.95), t += kWin) == kWake && !g.resting && g.event == gxvk_rest::kEvNearWorks,
              "a trial with the command processor saturated rested on", 19);
        // Two counted windows with room that disagree on saturation (95%, then 80%) decide nothing; the third does (95%:
        // the medians saturated).
        State m2;
        step(m2, win(0.12), t += kWin);
        check(step(m2, win(0.12), t += kWin) == kRest && m2.why == gxvk_rest::kWhyNear, "no trial at 12%", 20);
        for (int k = 0; k < gxvk_rest::kSkip; ++k) step(m2, win(0.12), t += kWin);
        check(step(m2, win(0.20, 60.0f, 0.95), t += kWin) == kStay && step(m2, win(0.20, 60.0f, 0.80), t += kWin) == kStay &&
                  m2.why == gxvk_rest::kWhyNear,
              "a trial decided by two windows that disagree on saturation", 21);
        check(step(m2, win(0.20, 60.0f, 0.95), t += kWin) == kWake && !m2.resting && m2.event == gxvk_rest::kEvNearWorks,
              "a trial whose medians are saturated rested on", 22);
    }
    // A window without the wait between two with it starts the count again.
    {
        State s;
        step(s, win(0.3), t += kWin);
        check(step(s, win(0.01), t += kWin) == kStay && step(s, win(0.3), t += kWin) == kStay, "a rest across a window without the wait", 0);
        check(step(s, win(0.3), t += kWin) == kRest, "no rest after two again", 1);
    }
    // A short rest at the cap makes the next wait: 10 s after the first (5 doubled), then 20, 40, 80, 160, 160. (Each
    // rest ends at the third window in a row with the command processor 90% busy at a 12% wait: the medians of three.)
    {
        State s;
        const auto busy = [&](State& st) {
            for (int k = 0; k < gxvk_rest::kCapWindows - 1; ++k)
                check(step(st, win(0.12, 60.0f, 0.9), t += kWin) == kStay && st.resting, "woken before three busy windows", k);
        };
        std::uint64_t want = gxvk_rest::kBackoffFirstNs;
        for (int round = 0; round < 7; ++round) {
            step(s, win(0.3), t += kWin);
            while (step(s, win(0.3), t += kWin) != kRest) {
                check(t < s.allowed_at + kSec, "no rest once allowed", round);
                if (t > s.allowed_at + kSec) break;
            }
            check(t >= s.allowed_at, "a rest before its wait", round);
            busy(s);
            t += 2 * kSec;  // a 2 s rest
            check(step(s, win(0.12, 60.0f, 0.9), t) == kWake, "not woken", round);
            want = want * 2 < gxvk_rest::kBackoffMostNs ? want * 2 : gxvk_rest::kBackoffMostNs;
            check(s.backoff_ns == want && s.allowed_at == t + want, "the wait after a short rest", round);
            // Two windows with the wait inside it: no rest yet.
            check(step(s, win(0.3), t += kWin) == kStay && step(s, win(0.3), t += kWin) == kStay, "a rest inside the wait", round);
        }
        check(s.backoff_ns == gxvk_rest::kBackoffMostNs, "the wait past 160 s", 7);
        // A long rest sets the wait back to 5 s.
        while (step(s, win(0.3), t += kWin) != kRest) {
            if (t > s.allowed_at + kSec) break;
        }
        t += 40 * kSec;
        busy(s);
        check(step(s, win(0.12, 60.0f, 0.9), t += kWin) == kWake && s.backoff_ns == gxvk_rest::kBackoffFirstNs && s.allowed_at == t + gxvk_rest::kBackoffFirstNs,
              "the wait after a long rest", 8);
        // A short rest a loading screen came into (a lamp's travel; the next place's first seconds miss the cap) sets the
        // wait back to 5 s too, after any number of short ones.
        for (int round = 0; round < 3; ++round) {
            while (step(s, win(0.3), t += kWin) != kRest) {
                if (t > s.allowed_at + kSec) break;
            }
            busy(s);
            t += 2 * kSec;
            step(s, win(0.12, 60.0f, 0.9), t);
        }
        check(s.backoff_ns > gxvk_rest::kBackoffFirstNs, "short rests did not make the wait longer", 9);
        while (step(s, win(0.3), t += kWin) != kRest) {
            if (t > s.allowed_at + kSec) break;
        }
        for (int k = 0; k < 6; ++k) step(s, loading_window(), t += kWin);
        t += 5 * kSec;
        // (The next place's first seconds: 20-26 fps at the cap's limiter, the command processor busy 86-89%.)
        busy(s);
        check(step(s, win(0.10, 60.0f, 0.9), t += kWin) == kWake && s.backoff_ns == gxvk_rest::kBackoffFirstNs && s.allowed_at == t + gxvk_rest::kBackoffFirstNs,
              "the wait after a short rest across a loading screen", 10);
        // ... and the next short rest, with no loading screen in it, doubles it again.
        while (step(s, win(0.3), t += kWin) != kRest) {
            if (t > s.allowed_at + kSec) break;
        }
        busy(s);
        t += 2 * kSec;
        check(step(s, win(0.12, 60.0f, 0.9), t) == kWake && s.backoff_ns == 2 * gxvk_rest::kBackoffFirstNs, "a loading screen kept past its rest", 11);
    }
    // Uncapped where the pool's work costs the frame (two Xeon Gold 6230 at Central Yharnam and the sewer pit: 3% faster
    // resting), the game held back 15% resting: the first probe 10 s after the start rests three windows of the switch's
    // and eight counted, works as long again, and rests the pool; it asks anew 20 s later (work, then rest, each as long)
    // and rests on, then 40, 80, 160, 240 and 240 s later.
    {
        Sim m;
        const Place p{100.0, 103.0, 0.0, 0.15};
        int k = 0;
        for (; k < 20; ++k) check(m.one(p) == kStay && !m.s.resting, "a probe before 10 s", k);
        check(m.one(p) == kRest && m.s.phase == gxvk_rest::kProbeRest && m.s.event == gxvk_rest::kEvProbe && m.s.before == 100.0, "no probe at 10 s", k);
        for (int w = 0; w < kPhaseWindows - 1; ++w) check(m.one(p) == kStay && m.s.resting, "a probe's rest ended early", w);
        check(m.one(p) == kWake && m.s.phase == gxvk_rest::kProbeWork && m.s.event == gxvk_rest::kEvProbeBack && m.s.middle == 103.0,
              "the probe's rest not measured over its windows", k);
        for (int w = 0; w < kPhaseWindows - 1; ++w) check(m.one(p) == kStay && !m.s.resting, "the probe's work ended early", w);
        check(m.one(p) == kRest && m.s.why == gxvk_rest::kWhyJudged && m.s.event == gxvk_rest::kEvRests && m.s.rest_ref == 103.0,
              "the probe did not rest the pool 3% faster resting", k);
        std::uint64_t want = 2 * gxvk_rest::kProbeFirstNs;
        for (int round = 0; round < 6; ++round) {
            check(m.s.next_at == m.t + want, "the next time it asks anew", round);
            const std::uint64_t at = m.s.next_at;
            while (m.t + kWin < at) check(m.one(p) == kStay && m.s.resting, "woken before its ask", round);
            check(m.one(p) == kWake && m.s.phase == gxvk_rest::kAskWork && m.s.event == gxvk_rest::kEvAsk && m.s.before == 103.0, "not asked anew", round);
            for (int w = 0; w < kPhaseWindows - 1; ++w) check(m.one(p) == kStay && !m.s.resting, "the ask's work ended early", w);
            check(m.one(p) == kRest && m.s.phase == gxvk_rest::kAskRest && m.s.middle == 100.0, "the ask's work not measured", round);
            for (int w = 0; w < kPhaseWindows - 1; ++w) check(m.one(p) == kStay && m.s.resting, "the ask's rest ended early", w);
            check(m.one(p) == kStay && m.s.resting && m.s.why == gxvk_rest::kWhyJudged && m.s.event == gxvk_rest::kEvRests,
                  "the ask did not rest on", round);
            want = want * 2 < gxvk_rest::kProbeMostNs ? want * 2 : gxvk_rest::kProbeMostNs;
        }
    }
    // Uncapped where the pool gains a little (under Windows on an RTX 3070 Ti Laptop GPU at Central Yharnam and the sewer
    // pit: 113 fps resting against 116 working, the game held back 84% either way): the probe keeps it working, and the
    // next twice as far (20, 40, 80, 160, 240 s) - each a rest of 5.5 s, so in 20 minutes the pool rests 3.7% of the time
    // (eight probes: the frame 0.1% slower for them).
    {
        Sim m;
        const Place p{116.0, 113.0, 0.84, 0.84};
        m.run(p, 20);
        check(m.one(p) == kRest && m.s.phase == gxvk_rest::kProbeRest, "no probe at 10 s", 0);
        for (int w = 0; w < kPhaseWindows; ++w) m.one(p);
        check(!m.s.resting && m.s.phase == gxvk_rest::kProbeWork, "the probe's rest not followed by work", 1);
        for (int w = 0; w < kPhaseWindows; ++w) m.one(p);
        check(!m.s.resting && m.s.phase == gxvk_rest::kNoPhase && m.s.event == gxvk_rest::kEvWorks && m.s.next_at == m.t + 2 * gxvk_rest::kProbeFirstNs,
              "the probe 2.6% slower resting did not keep it working", 2);
        Sim n;
        n.run(p, 2400);
        check(n.rested <= 8 * kPhaseWindows, "resting more than eight probes' rests in 20 minutes where the pool gains 2.6%", n.rested);
        check(!n.s.resting, "resting at the end", 3);
    }
    // The line (the game held back 30% resting): resting 0.4% slower costs nothing (it rests), 0.6% slower does not (it
    // works), and as fast rests.
    {
        for (const double rest : {99.6, 99.4, 100.0}) {
            Sim m;
            const Place p{100.0, rest, 0.3, 0.3};
            m.run(p, 21 + 2 * kPhaseWindows);
            const bool want_rest = rest >= 99.5;
            check(m.s.resting == want_rest && m.s.phase == gxvk_rest::kNoPhase, want_rest ? "worked 0.4% slower or as fast resting" : "rested 0.6% slower",
                  static_cast<int>(rest * 10));
        }
    }
    // Where the pool shortens the frame clearly (Old Yharnam: the probes ran 7-23% slower resting): three counted windows
    // 8% slower decide at once - the probe rests 3 s, not 5.5 - and the next probe is 40 s away, not 20.
    {
        Sim m;
        const Place p{117.0, 98.0, 0.0, 0.5};
        m.run(p, 20);
        check(m.one(p) == kRest, "no probe at 10 s", 0);
        for (int w = 0; w < gxvk_rest::kSkip + gxvk_rest::kEarly - 1; ++w) check(m.one(p) == kStay && m.s.resting, "decided before three windows", w);
        check(m.one(p) == kWake && m.s.event == gxvk_rest::kEvWorks && m.s.phase == gxvk_rest::kNoPhase && m.s.after == 0 &&
                  m.s.next_at == m.t + 4 * gxvk_rest::kProbeFirstNs,
              "not decided at once 16% slower, or the next probe not 40 s on", 1);
        // 7% slower is not clear at once: the probe runs its full phases and keeps it working (the game held back 30%).
        Sim n;
        const Place q{100.0, 93.0, 0.0, 0.3};
        n.run(q, 21 + gxvk_rest::kSkip + gxvk_rest::kEarly);
        check(n.s.resting && n.s.phase == gxvk_rest::kProbeRest, "decided at once 7% slower", 2);
        n.run(q, 2 * kPhaseWindows);
        check(!n.s.resting && n.s.phase == gxvk_rest::kNoPhase && n.s.event != gxvk_rest::kEvRests, "rested 7% slower", 3);
    }
    // The switch's windows count for nothing: the first three of a rest at 85% of the frame (the command processor's
    // caches cold for the lookups the pool made; the sewer pit's first seconds of a rest ran slower), and the place resting
    // as fast as working: the probe rests it.
    {
        Sim m;
        Place p{110.0, 110.0, 0.0, 0.02};
        p.switch_fps = 93.5;
        m.run(p, 21 + 2 * kPhaseWindows);
        check(m.s.resting && m.s.why == gxvk_rest::kWhyJudged, "the switch's windows counted", 0);
    }
    // Where resting costs so much that nobody could take it for a switch's settling (Old Yharnam at 2560x1440 on an RTX
    // 4070: 95 frames a second resting, 167 working), two windows in a row decide, the switch's own - the probe rests 1 s,
    // not 3. One alone is a hitch, and so are two with a window between them; 19% slower waits for the counted ones.
    {
        Sim m;
        const Place p{166.6, 95.1, 0.0, 0.5};
        m.run(p, 20);
        check(m.one(p) == kRest, "no probe at 10 s", 1);
        check(m.one(p) == kStay && m.s.resting, "decided by one window", 1);
        check(m.one(p) == kWake && m.s.event == gxvk_rest::kEvWorks && m.s.phase == gxvk_rest::kNoPhase && m.s.middle == 95.1 && m.s.after == 0 &&
                  m.s.next_at == m.t + 4 * gxvk_rest::kProbeFirstNs && m.s.gpu_allowed_at == m.s.next_at,
              "43% slower not decided after two windows, or the next probe not 40 s on", 2);
        const double rows[][5] = {{50, 100, 50, 100, 50}, {100, 50, 100, 50, 100}, {81, 81, 81, 100, 100}};
        for (const auto& row : rows) {
            State s;
            for (int k = 0; k < 21; ++k) step(s, openf(0.0, 100.0), t += kWin);
            check(s.phase == gxvk_rest::kProbeRest, "no probe", 1);
            for (const double fps : row) check(step(s, openf(0.0, fps), t += kWin) == kStay && s.resting, "decided by windows that are not in a row, or 19%", static_cast<int>(fps));
        }
        for (int from = 0; from < 7; ++from) {  // two in a row, wherever in the phase, and what came before it is no part of it
            State s;
            for (int k = 0; k < 20; ++k) step(s, openf(0.0, 100.0), t += kWin);
            check(step(s, openf(0.0, 100.0), t += kWin) == kRest, "no probe", 2);
            for (int k = 0; k < from; ++k) check(step(s, openf(0.0, 100.0), t += kWin) == kStay && s.resting, "decided too soon", k);
            check(step(s, openf(0.0, 80.0), t += kWin) == kStay && s.resting, "decided by one window of 20%", from);
            check(step(s, openf(0.0, 80.0), t += kWin) == kWake && s.event == gxvk_rest::kEvWorks, "two windows of 20% decide nothing", from);
        }
        {
            // Windows no flip came in say nothing about the rest, and the rate told is the counted windows' median.
            State s;
            for (int k = 0; k < 21; ++k) step(s, openf(0.0, 100.0), t += kWin);
            for (int k = 0; k < 3; ++k) check(step(s, openf(0.0, 0.0), t += kWin) == kStay && s.resting, "decided by windows without flips", k);
            check(step(s, openf(0.0, 90.0), t += kWin) == kStay && step(s, openf(0.0, 91.0), t += kWin) == kStay && step(s, openf(0.0, 89.0), t += kWin) == kWake &&
                      s.middle == 90.0,
                  "not the counted windows' median", static_cast<int>(s.middle));
        }
        {
            // One slow window near a rest's end and one at the next rest's beginning are not two in a row.
            State s;
            for (int k = 0; k < 21; ++k) step(s, openf(0.0, 100.0), t += kWin);
            for (int k = 0; k < kPhaseWindows; ++k) step(s, openf(0.3, k == kPhaseWindows - 2 ? 80.0 : 95.0), t += kWin);
            check(!s.resting && s.phase == gxvk_rest::kProbeWork, "the probe not over", 0);
            int k = 0;
            while (!s.resting && ++k < 200) step(s, openf(0.0, 100.0), t += kWin);
            check(s.phase == gxvk_rest::kProbeRest && step(s, openf(0.3, 80.0), t += kWin) == kStay, "windows of two rests counted as in a row", k);
        }
    }
    // The place behind a loading screen: its first probe 40 s on where the last answer was a clear one, 10 s after any other.
    {
        const auto first_probe = [&](State& s, double fps) {  // (how many windows after the loading screen)
            for (int k = 0; k < 6; ++k) step(s, loading_window(), t += kWin);
            for (int k = 0; k < 200; ++k) {
                step(s, openf(0.0, fps), t += kWin);
                if (s.phase == gxvk_rest::kProbeRest) return k;
            }
            return -1;
        };
        State s;
        s.gpu_rests = true;
        check(first_probe(s, 100.0) == 20, "the first place's probe not at 10 s", 0);
        for (int k = 0; k < 2; ++k) step(s, openf(0.0, 60.0), t += kWin);
        check(!s.resting && s.clear, "no clear answer", 0);
        check(first_probe(s, 100.0) == 80, "the next place's probe not at 40 s", 1);
        for (int k = 0; k < 2 * kPhaseWindows; ++k) step(s, openf(0.0, 100.0), t += kWin);
        check(s.resting && s.why == gxvk_rest::kWhyJudged && !s.clear, "no rest where resting costs nothing", 1);
        check(first_probe(s, 100.0) == 20, "the probe behind a place that rested not at 10 s", 2);
        for (int k = 0; k < 2 * kPhaseWindows; ++k) step(s, openf(s.resting ? 0.3 : 0.0, s.resting ? 95.0 : 100.0), t += kWin);
        check(!s.resting && !s.clear, "5% slower is a clear answer", 2);
    }
    // One hitch in a phase (a window at half the frame rate) is one window of eight: the medians do not move.
    {
        State s;
        for (int k = 0; k < 20; ++k) step(s, openf(0.0, 100.0), t += kWin);
        check(step(s, openf(0.0, 100.0), t += kWin) == kRest, "no probe", 0);
        for (int w = 0; w < kPhaseWindows; ++w) step(s, openf(0.0, w == 4 ? 50.0 : 101.0), t += kWin);
        for (int w = 0; w < kPhaseWindows; ++w) step(s, openf(0.0, w == 5 ? 50.0 : 100.0), t += kWin);
        check(s.resting && s.why == gxvk_rest::kWhyJudged && s.middle == 101.0 && s.after == 100.0, "a hitch moved a phase", 1);
    }
    // a b a: a place growing lighter 1% a phase (the frame faster from window to window) with the pool's work worth
    // nothing - the probe's rest is faster than the work before it and slower than the work after it: it rests, as the
    // average of the two says (with the work before it alone it would judge the rest 1% faster: the same); growing
    // heavier 1% a phase, the rest looks 1% slower than the work before it, and the work after it cancels that: it rests.
    {
        for (const double slope : {0.01, -0.01}) {
            State s;
            double fps = 100.0;
            const double per_window = slope / kPhaseWindows;
            for (int k = 0; k < 21; ++k) step(s, openf(0.0, fps *= 1.0 + per_window), t += kWin);
            check(s.phase == gxvk_rest::kProbeRest, "no probe", 0);
            for (int k = 0; k < 2 * kPhaseWindows; ++k) step(s, openf(0.0, fps *= 1.0 + per_window), t += kWin);
            check(s.resting && s.why == gxvk_rest::kWhyJudged, slope > 0 ? "worked as a place grew lighter" : "worked as a place grew heavier",
                  static_cast<int>(slope * 100));
        }
    }
    // The same where resting holds the game back 30%, so the frame rate decides by the 0.5% line: growing lighter 1% a
    // phase the probe's rest is 1% slower than the work after it (that alone would keep the pool working), growing
    // heavier 1% slower than the work before it (that alone too) - the average of the two sides says it costs nothing.
    {
        for (const double slope : {0.01, -0.01}) {
            State s;
            double fps = 100.0;
            const double per_window = slope / kPhaseWindows;
            for (int k = 0; k < 21; ++k) step(s, openf(0.3, fps *= 1.0 + per_window), t += kWin);
            check(s.phase == gxvk_rest::kProbeRest, "no probe (held 30%)", 0);
            for (int k = 0; k < 2 * kPhaseWindows; ++k) step(s, openf(0.3, fps *= 1.0 + per_window), t += kWin);
            check(s.resting && s.why == gxvk_rest::kWhyJudged,
                  slope > 0 ? "worked as a place grew lighter (held 30%)" : "worked as a place grew heavier (held 30%)",
                  static_cast<int>(slope * 100));
        }
    }
    // An ask where resting holds the game back 30% and the place grows lighter 1% a phase through it, the pool's work
    // worth nothing: its work is 1% faster than the rest before it and 1% slower than the rest after it - it rests on (the
    // rest before it alone would say the pool gains 1%).
    {
        Sim m;
        Place p{100.0, 100.0, 0.3, 0.3};
        m.run(p, 21 + 2 * kPhaseWindows);
        check(m.s.resting && m.s.why == gxvk_rest::kWhyJudged, "no rest decided (held 30%)", 0);
        const std::uint64_t at = m.s.next_at;
        const double per_window = 0.01 / kPhaseWindows;
        double d = 0.0;
        while (m.t + kWin < at) m.one(p, d += per_window);
        check(m.one(p, d += per_window) == kWake && m.s.phase == gxvk_rest::kAskWork, "no ask (held 30%)", 1);
        for (int k = 0; k < 2 * kPhaseWindows; ++k) m.one(p, d += per_window);
        check(m.s.resting && m.s.why == gxvk_rest::kWhyJudged && m.s.event == gxvk_rest::kEvRests, "an ask worked as the place grew lighter",
              2);
    }
    // Resting holds the game back 2% but the frame 15% slower once the rest has settled - its first three counted windows
    // only 5% slower, too little to decide at once: the phase's median decides, and the pool works (a quiet rest is free
    // only within 8%).
    {
        State s;
        for (int k = 0; k < 20; ++k) step(s, openf(0.02, 100.0), t += kWin);
        check(step(s, openf(0.02, 100.0), t += kWin) == kRest && s.phase == gxvk_rest::kProbeRest, "no probe (quiet, deepening)", 0);
        for (int w = 0; w < kPhaseWindows; ++w) step(s, openf(0.02, w < gxvk_rest::kSkip + gxvk_rest::kEarly ? 95.0 : 85.0), t += kWin);
        check(!s.resting && s.phase == gxvk_rest::kProbeWork, "the probe's rest did not run its phase", 1);
        for (int w = 0; w < kPhaseWindows; ++w) step(s, openf(0.02, 100.0), t += kWin);
        check(!s.resting && s.phase == gxvk_rest::kNoPhase && s.event == gxvk_rest::kEvWorks, "rested 15% slower (quiet)", 2);
    }
    // An ask where the pool now shortens the frame (the place changed while it rested: 6% faster working): the ask's work
    // 6% faster after its full phase, its rest again as slow - it works. 9% faster: decided at once, after three windows.
    {
        Sim m;
        Place p{100.0, 100.0, 0.3, 0.3};
        m.run(p, 21 + 2 * kPhaseWindows);
        check(m.s.resting && m.s.why == gxvk_rest::kWhyJudged, "no rest decided", 0);
        p.work = 106.0;
        const std::uint64_t at = m.s.next_at;
        while (m.t + kWin < at) m.one(p);
        check(m.one(p) == kWake && m.s.phase == gxvk_rest::kAskWork, "no ask", 1);
        m.run(p, 2 * kPhaseWindows);
        check(!m.s.resting && m.s.phase == gxvk_rest::kNoPhase && m.s.event == gxvk_rest::kEvWorks, "the ask did not keep it working 6% faster", 2);
        Sim n;
        Place q{100.0, 100.0, 0.3, 0.3};
        n.run(q, 21 + 2 * kPhaseWindows);
        q.work = 109.0;
        const std::uint64_t at2 = n.s.next_at;
        while (n.t + kWin < at2) n.one(q);
        n.one(q);
        n.run(q, gxvk_rest::kSkip + gxvk_rest::kEarly - 1);
        check(n.s.phase == gxvk_rest::kAskWork, "decided before three windows", 3);
        n.one(q);
        check(!n.s.resting && n.s.phase == gxvk_rest::kNoPhase && n.s.event == gxvk_rest::kEvWorks && n.s.after == 0, "not decided at once 9% faster", 4);
    }
    // Where resting holds the game back under 10% (on two Xeon Gold 6230 at Central Yharnam: 0.3-0.7%; the Nightmare of
    // Mensis 6-10%), the pool cannot shorten the frame: a probe 1.9% slower resting (the frame rate's own noise there, 4 s
    // each way) rests it, so does one 7% slower; 9% slower decides at once that it works. A rest held back 8% asks
    // nothing when its asks come due - in 10 minutes the pool's state never changes - and one held back 12% asks.
    {
        Sim m;
        const Place p{101.6, 99.7, 0.0, 0.005};
        m.run(p, 21 + 2 * kPhaseWindows);
        check(m.s.resting && m.s.why == gxvk_rest::kWhyJudged && m.s.event == gxvk_rest::kEvRests && m.s.rest_held < 0.01,
              "worked 1.9% slower resting with the game held back 0.5%", 0);
        Sim n;
        n.run(Place{100.0, 93.0, 0.0, 0.02}, 21 + 2 * kPhaseWindows);
        check(n.s.resting && n.s.why == gxvk_rest::kWhyJudged, "worked 7% slower resting with the game held back 2%", 1);
        Sim o;
        o.run(Place{100.0, 91.0, 0.0, 0.02}, 21 + gxvk_rest::kSkip + gxvk_rest::kEarly);
        check(!o.s.resting && o.s.event == gxvk_rest::kEvWorks && o.s.after == 0, "not decided at once 9% slower, held back 2%", 2);
        Sim q;
        const Place quiet{100.0, 101.0, 0.0, 0.08};
        q.run(quiet, 21 + 2 * kPhaseWindows);
        check(q.s.resting && q.s.why == gxvk_rest::kWhyJudged, "no rest decided", 3);
        const int changes = q.changes;
        int skipped = 0;
        for (int k = 0; k < 1200; ++k) {
            q.one(quiet);
            if (q.s.event == gxvk_rest::kEvQuiet) ++skipped;
        }
        check(q.changes == changes && q.s.resting && skipped >= 4, "asked while resting held the game back 8%", skipped);
        Sim u;
        const Place six{100.0, 101.0, 0.0, 0.12};
        u.run(six, 21 + 2 * kPhaseWindows);
        const std::uint64_t at = u.s.next_at;
        while (u.t + kWin < at) u.one(six);
        check(u.one(six) == kWake && u.s.phase == gxvk_rest::kAskWork, "not asked held back 12%", 4);
    }
    // A decided rest at a place grown heavier: the game held back 20% or more (the median of six windows) with the frame
    // 5% slower than the rest was found asks at once; held back 85% at the frame it found (the laptop's places) asks
    // nothing, nor 8% slower with the game held back 5%.
    {
        Sim m;
        Place p{110.0, 110.0, 0.0, 0.0};
        m.run(p, 21 + 2 * kPhaseWindows);
        check(m.s.resting && m.s.rest_ref == 110.0, "no rest decided", 0);
        p.held_rest = 0.85;
        for (int k = 0; k < 20; ++k) check(m.one(p) == kStay && m.s.resting, "asked held back at the frame it found", k);
        p.held_rest = 0.05;
        p.rest = 101.0;
        for (int k = 0; k < 6; ++k) check(m.one(p) == kStay && m.s.resting, "asked 8% slower held back 5%", k);
        p.held_rest = 0.30;
        for (int k = 0; k < 3; ++k) check(m.one(p) == kStay, "asked before the median", k);
        check(m.one(p) == kWake && m.s.phase == gxvk_rest::kAskWork && m.s.held_ask, "not asked held back 30% and 8% slower", 1);
    }
    // A loading screen: an experiment under way is dropped; a rest an experiment began or decided ends with it (the next
    // place is one no experiment judged); the next probe 10 s after it, the interval back at its first.
    {
        Sim m;
        const Place p{100.0, 103.0};
        m.run(p, 21 + 2 * kPhaseWindows);
        m.run(p, 200);  // (asks: 20 s and 40 s on)
        check(m.s.resting && m.s.interval_ns > 2 * gxvk_rest::kProbeFirstNs, "no doubled interval", 0);
        check(step(m.s, loading_window(), m.t += kWin) == kWake && !m.s.resting && m.s.event == gxvk_rest::kEvLoadWake, "a decided rest kept across a loading screen", 1);
        for (int k = 0; k < 10; ++k) check(step(m.s, loading_window(), m.t += kWin) == kStay && !m.s.resting, "a loading screen rested it", k);
        check(m.s.interval_ns == gxvk_rest::kProbeFirstNs && m.s.next_at == 0 && m.s.phase == gxvk_rest::kNoPhase, "the experiments not started again", 2);
        const std::uint64_t from = m.t;
        until_rest(m.s, openf(0.0, 100.0), m.t);
        check(m.t >= from + gxvk_rest::kProbeFirstNs && m.t <= from + gxvk_rest::kProbeFirstNs + kSec && m.s.phase == gxvk_rest::kProbeRest,
              "the probe not 10 s after the loading screen", 3);
        // A probe's rest under way: dropped, the pool works.
        check(step(m.s, loading_window(), m.t += kWin) == kWake && !m.s.resting && m.s.phase == gxvk_rest::kNoPhase, "a probe across a loading screen", 4);
        // A probe's work under way: dropped, the pool works on.
        until_rest(m.s, openf(0.0, 100.0), m.t);
        for (int w = 0; w < kPhaseWindows; ++w) step(m.s, openf(0.0, 100.0), m.t += kWin);
        check(!m.s.resting && m.s.phase == gxvk_rest::kProbeWork, "no probe's work", 5);
        check(step(m.s, loading_window(), m.t += kWin) == kStay && !m.s.resting && m.s.phase == gxvk_rest::kNoPhase, "a probe's work across a loading screen", 6);
    }
    // The title's menus meet an uncapped game's 960 cap: a rest at the cap, which goes on across the loading screen into
    // the world; at 100 fps there (under 85% of the cap) the sixth window ends it, the game held back or not, and the
    // place's probe comes 10 s later. A rest at a 60 cap with the frame at 55 (92% of it) stays the held-back share's.
    {
        State s;
        check(step(s, win(0.3, 960.0f), t += kWin) == kStay && step(s, win(0.3, 960.0f), t += kWin) == kRest && s.why == gxvk_rest::kWhyCap,
              "no rest at the title's cap", 0);
        for (int k = 0; k < 6; ++k) check(step(s, loading_window(), t += kWin) == kStay && s.resting, "a cap's rest ended by a loading screen", k);
        for (int k = 0; k < 5; ++k) check(step(s, openf(0.0, 100.0), t += kWin) == kStay && s.resting, "woken before six windows far from the cap", k);
        check(step(s, openf(0.0, 100.0), t += kWin) == kWake && !s.resting && s.event == gxvk_rest::kEvCapWake &&
                  s.next_at == t + gxvk_rest::kProbeFirstNs,
              "a rest at a cap the frame is far from not ended", 1);
        State u;
        step(u, win(0.3), t += kWin);
        check(step(u, win(0.3), t += kWin) == kRest, "no rest at 60", 2);
        for (int k = 0; k < 60; ++k) {
            gxvk_rest::Window w = win(0.02, 60.0f, 0.6, 0.05);
            w.fps = 55.0;
            check(step(u, w, t += kWin) == kStay && u.resting, "woken at 92% of the cap, not held back", k);
        }
        gxvk_rest::Window far = win(0.0, 60.0f, 0.6, 0.0);
        far.fps = 50.0;  // 83%: the median of the six windows under 85% from the fourth such window
        for (int k = 0; k < 3; ++k) check(step(u, far, t += kWin) == kStay, "woken before the median under 85%", k);
        check(step(u, far, t += kWin) == kWake, "not woken at 83% of the cap", 3);
    }
    // At a cap: no experiment. A probe's rest that meets the cap is the cap's rest from there on.
    {
        State s;
        for (int k = 0; k < 20; ++k) step(s, openf(0.0, 100.0), t += kWin);
        check(step(s, openf(0.0, 100.0), t += kWin) == kRest && s.phase == gxvk_rest::kProbeRest, "no probe", 0);
        check(step(s, win(0.10, 120.0f), t += kWin) == kStay && s.resting && s.why == gxvk_rest::kWhyCap && s.phase == gxvk_rest::kNoPhase,
              "a probe's rest at the cap not the cap's", 1);
        for (int k = 0; k < 100; ++k) check(step(s, win(0.10, 120.0f), t += kWin) == kStay && s.resting, "woken at the cap", k);
        // The frame slower than the cap from there (110 fps at 120: 92% of it), the game held back 0%: it rests on (the
        // cap's rule: the held-back share wakes it), and nothing asks.
        for (int k = 0; k < 100; ++k) {
            gxvk_rest::Window w = win(0.0, 120.0f, 0.6, 0.0);
            w.fps = 110.0;
            check(step(s, w, t += kWin) == kStay && s.resting, "woken off the cap, not held back", k);
        }
    }
    // GPU-bound: two windows in a row rest the pool, whatever the game is held back or the frame rate; no experiment
    // while it lasts, nor while the GPU's median of six windows is 80% or more (the Steam Deck at Old Yharnam: 88-97%
    // from one window to the next); under it the pool works, and the place's probe comes later. (Uncapped, v0.2.38's
    // rule: rule 1's trial is below; at a cap, a decided rest turned GPU-bound and 89% the same in both.)
    for (const int rule : {0, 1}) {
        State s;
        s.rule = 0;
        check(step(s, openf(0.6, 90.0, 0.95), t += kWin) == kStay, "a rest after one GPU-bound window", 0);
        check(step(s, openf(0.6, 90.0, 0.95), t += kWin) == kRest && s.why == gxvk_rest::kWhyGpu && s.event == gxvk_rest::kEvGpuRest, "no rest GPU-bound", 1);
        for (int k = 0; k < 200; ++k) check(step(s, openf(0.6, 90.0, 0.95), t += kWin) == kStay && s.resting, "woken GPU-bound", k);
        for (int k = 0; k < 40; ++k) check(step(s, openf(0.0, 90.0, k % 2 ? 0.97 : 0.88), t += kWin) == kStay && s.resting, "woken at 88-97% busy", k);
        for (int k = 0; k < 2; ++k) check(step(s, openf(0.0, 90.0, 0.6), t += kWin) == kStay, "woken before the median", k);
        check(step(s, openf(0.0, 90.0, 0.6), t += kWin) == kWake && s.event == gxvk_rest::kEvCapWake && s.next_at == t + s.interval_ns,
              "not woken once the GPU had room", 6);
        // At a cap (the Steam Deck at 60): the command processor busy 90% does not end a rest the GPU began while the GPU
        // is busy 80% or more; with the GPU under it, it does.
        State c;
        c.rule = rule;
        check(step(c, win(0.10, 60.0f, 0.9, 0.0, 0.95), t += kWin) == kStay && step(c, win(0.10, 60.0f, 0.9, 0.0, 0.95), t += kWin) == kRest &&
                  c.why == gxvk_rest::kWhyGpu && c.phase == gxvk_rest::kNoPhase && c.gpu_ref == 0.0,
              "no rest GPU-bound at the cap", 8);
        for (int k = 0; k < 40; ++k)
            check(step(c, win(0.10, 60.0f, 0.9, 0.0, k % 2 ? 0.97 : 0.88), t += kWin) == kStay && c.resting, "woken at the cap at 88-97% busy", k);
        check(step(c, win(0.10, 60.0f, 0.9, 0.0, 0.7), t += kWin) == kWake, "not woken at the cap once the GPU had room", 9);
        // A rest an experiment decided, then GPU-bound: the GPU's rest from there (no ask while it lasts).
        Sim g;
        g.s.rule = rule;
        const Place p{105.0, 105.0};
        g.run(p, 21 + 2 * kPhaseWindows);
        check(g.s.resting && g.s.why == gxvk_rest::kWhyJudged, "no rest decided", 10);
        for (int k = 0; k < 400; ++k)
            check(step(g.s, openf(0.0, 105.0, 0.95), g.t += kWin) == kStay && g.s.resting && g.s.phase == gxvk_rest::kNoPhase, "asked anew GPU-bound", k);
        check(g.s.why == gxvk_rest::kWhyGpu, "a decided rest GPU-bound not the GPU's", 11);
        // 89% is not GPU-bound.
        State u;
        u.rule = rule;
        for (int k = 0; k < 10; ++k) check(step(u, openf(0.0, 100.0, 0.89), t += kWin) == kStay && !u.resting, "GPU-bound at 89%", k);
        // A GPU-bound rest ends at a loading screen.
        check(step(s, openf(0.6, 90.0, 0.95), t += kWin) == kStay && step(s, openf(0.6, 90.0, 0.95), t += kWin) == kRest, "no rest GPU-bound again", 12);
        check(step(s, loading_window(), t += kWin) == kWake && !s.resting, "a GPU-bound rest kept across a loading screen", 13);
    }
    // A GPU-bound rest judged by the frame, no cap holding it (v0.2.38's rule, BBHOST_GXVK_REST_RULE=0: judged once the
    // GPU has room). The Hunter's Dream on an RTX 4070: 206 fps working, the GPU 93% busy; resting, the command
    // processor the wall at ~170 fps, the GPU 75%, the game held back 70%. The rest ends after six windows judged - 8%
    // slower: the pool works, and neither a GPU-bound rest nor a probe comes for 40 s (the first interval four times
    // over), then 160 s, then 240; a rest that ran as fast (an APU's frame, the GPU's either way) wakes as before and may
    // rest again at once; at a cap nothing waits; a loading screen starts the place over.
    {
        using gxvk_rest::kEvGpuCost;
        using gxvk_rest::kProbeFirstNs;
        using gxvk_rest::kWhyGpu;
        State s;
        s.rule = 0;
        check(step(s, openf(0.0, 206.0, 0.93), t += kWin) == kStay && step(s, openf(0.0, 206.0, 0.93), t += kWin) == kRest &&
                  s.why == kWhyGpu && s.gpu_ref == 206.0,
              "no GPU-bound rest at the Dream", 0);
        for (int k = 0; k < 5; ++k) check(step(s, openf(0.70, 170.0, 0.75), t += kWin) == kStay && s.resting, "woken before six windows", k);
        check(step(s, openf(0.70, 170.0, 0.75), t += kWin) == kWake && !s.resting && s.event == kEvGpuCost, "a GPU-bound rest 17% slower not judged", 1);
        check(s.interval_ns == 4 * kProbeFirstNs && s.next_at == t + s.interval_ns && s.gpu_allowed_at == s.next_at && s.phase == gxvk_rest::kNoPhase,
              "the judged rest's waits", 2);
        const auto works_until = [&](std::uint64_t until, const char* what) {
            for (int k = 0; t + kWin < until && k < 4000; ++k) check(step(s, openf(0.0, 206.0, 0.93), t += kWin) == kStay && !s.resting, what, k);
        };
        works_until(s.gpu_allowed_at, "a rest within the first 40 s");
        check(step(s, openf(0.0, 206.0, 0.93), t += kWin) == kRest && s.why == kWhyGpu, "no GPU-bound rest once its time came", 3);
        for (int k = 0; k < 6; ++k) step(s, openf(0.70, 170.0, 0.75), t += kWin);
        check(!s.resting && s.event == kEvGpuCost && s.interval_ns == 16 * kProbeFirstNs && s.gpu_allowed_at == s.next_at,
              "the second judged rest's waits (160 s)", 4);
        works_until(s.gpu_allowed_at, "a rest within 160 s");
        check(step(s, openf(0.0, 206.0, 0.93), t += kWin) == kRest, "no GPU-bound rest after 160 s", 5);
        for (int k = 0; k < 6; ++k) step(s, openf(0.70, 170.0, 0.75), t += kWin);
        check(!s.resting && s.event == kEvGpuCost && s.interval_ns == gxvk_rest::kProbeMostNs, "the third judged rest's waits (240 s)", 6);
        // At a cap (the limiter waiting 10%, the GPU 95%) a GPU-bound rest begins at once, whatever the wait set uncapped.
        check(s.gpu_allowed_at > t + kWin, "no wait to test the cap against", 7);
        check(step(s, win(0.10, 60.0f, 0.9, 0.0, 0.95), t += kWin) == kStay && step(s, win(0.10, 60.0f, 0.9, 0.0, 0.95), t += kWin) == kRest &&
                  s.why == kWhyGpu && s.gpu_ref == 0.0,
              "a GPU-bound rest at a cap held back by the uncapped wait", 8);
        // A loading screen ends it and starts the place over: GPU-bound again uncapped, it rests at once.
        check(step(s, loading_window(), t += kWin) == kWake && s.gpu_allowed_at == 0, "the wait kept across a loading screen", 9);
        check(step(s, openf(0.0, 206.0, 0.93), t += kWin) == kStay && step(s, openf(0.0, 206.0, 0.93), t += kWin) == kRest,
              "no GPU-bound rest after the loading screen", 10);
        // A rest that ran as fast as it began (7.9% slower, 100 fps against 108.6 is not 8%): as before - the GPU's wake, the
        // interval as it was, and a rest again at once.
        State a;
        a.rule = 0;
        check(step(a, openf(0.0, 108.6, 0.95), t += kWin) == kStay && step(a, openf(0.0, 108.6, 0.95), t += kWin) == kRest, "no rest (APU)", 11);
        for (int k = 0; k < 6; ++k) step(a, openf(0.0, 100.0, 0.7), t += kWin);
        check(!a.resting && a.event == gxvk_rest::kEvCapWake && a.interval_ns == kProbeFirstNs && a.gpu_allowed_at == 0, "an APU's rest judged", 12);
        check(step(a, openf(0.0, 108.6, 0.95), t += kWin) == kStay && step(a, openf(0.0, 108.6, 0.95), t += kWin) == kRest, "no rest again (APU)", 13);
        // A probe's rest that became the GPU's has nothing to be judged by: it wakes as before.
        for (const int rule : {0, 1}) {  // (the same in both)
            Sim pr;
            pr.s.rule = rule;
            const Place busy{105.0, 104.0};
            for (int k = 0; k < 200 && !pr.s.resting; ++k) pr.one(busy);
            check(pr.s.resting && pr.s.why == gxvk_rest::kWhyProbe, "no probe at the place", 14);
            for (int k = 0; k < 4; ++k) step(pr.s, openf(0.0, 104.0, 0.95), pr.t += kWin);
            check(pr.s.resting && pr.s.why == kWhyGpu && pr.s.gpu_ref == 0.0 && pr.s.phase == gxvk_rest::kNoPhase, "a probe's rest not the GPU's", 15);
            for (int k = 0; k < 6; ++k) step(pr.s, openf(0.0, 80.0, 0.6), pr.t += kWin);
            check(!pr.s.resting && pr.s.event == gxvk_rest::kEvCapWake, "a probe's rest turned GPU-bound judged", 16);
        }
    }
    // Rule 1: a GPU-bound rest with no cap holding the frame is a trial judged by the frame. Old Yharnam at 2560x1600 on an
    // RTX 4070: 128 fps working with the GPU 98% busy; resting, the command processor in order the wall - 109 fps with
    // the GPU 84% (never under 80%: v0.2.38's rule rested there to the next loading screen), the game held back 70%. No
    // trial in the place's first 10 s (the first probe's time); then the trial begins at once, rests the switch's three
    // windows and three counted - 15% slower, a clear answer at once: the pool works, and neither a trial nor a probe comes
    // for 40 s, then 160, then 240. In 20 minutes there the pool rests under 3% of the time; v0.2.38's rule all but the
    // first second.
    {
        using gxvk_rest::kEvGpuCost;
        using gxvk_rest::kEvGpuRest;
        using gxvk_rest::kGpuRest;
        using gxvk_rest::kProbeFirstNs;
        using gxvk_rest::kWhyGpu;
        const GpuPlace oy{128.0, 109.0, 0.98, 0.84, 0.24, 0.70};
        GSim g;
        g.arrive();
        check(g.s.gpu_allowed_at == g.t + gxvk_rest::kGpuFirstNs, "no wait for the place's first 10 s", 0);
        g.settle(oy);
        check(g.windows == 2 * static_cast<int>(gxvk_rest::kGpuFirstNs / kSec) - 1, "the place's first 10 s not 10 s", g.windows);
        check(g.one(oy) == kRest && g.s.why == kWhyGpu && g.s.phase == kGpuRest && g.s.event == kEvGpuRest && g.s.before == 128.0 &&
                  g.s.gpu_ref == 128.0,
              "no trial at Old Yharnam", 0);
        for (int k = 0; k < gxvk_rest::kSkip + gxvk_rest::kEarly - 1; ++k) check(g.one(oy) == kStay && g.s.resting, "decided before three counted windows", k);
        check(g.one(oy) == kWake && !g.s.resting && g.s.event == kEvGpuCost && g.s.gpu_cost_rest == 109.0 && g.s.gpu_cost_work == 128.0,
              "a trial 15% slower resting not decided at once", 1);
        check(g.s.interval_ns == 4 * kProbeFirstNs && g.s.next_at == g.t + g.s.interval_ns && g.s.gpu_allowed_at == g.s.next_at &&
                  g.s.phase == gxvk_rest::kNoPhase,
              "the trial's waits (40 s)", 2);
        const std::uint64_t at = g.s.gpu_allowed_at;
        for (int k = 0; g.t + kWin < at && k < 4000; ++k) check(g.one(oy) == kStay && !g.s.resting, "a rest within 40 s of the trial", k);
        check(g.one(oy) == kRest && g.s.phase == kGpuRest, "no trial once its time came (a probe, or nothing)", 3);
        g.run(oy, gxvk_rest::kSkip + gxvk_rest::kEarly);
        check(!g.s.resting && g.s.event == kEvGpuCost && g.s.interval_ns == 16 * kProbeFirstNs && g.s.gpu_allowed_at == g.s.next_at,
              "the second trial's waits (160 s)", 4);
        for (const int rule : {1, 0}) {
            GSim n;
            n.s.rule = rule;
            n.arrive();
            n.run(oy, 2400);
            if (rule) check(n.rested * 100 < 3 * n.windows, "resting 3% of 20 minutes at Old Yharnam", n.rested);
            else check(n.rested > n.windows - 10, "v0.2.38's rule not resting at Old Yharnam for good (the case's premise)", n.rested);
        }
    }
    // The same at once where resting costs 8% or more: the Hunter's Dream at 1080p (206 fps working, the GPU 93%; 184
    // resting, 82%), the Nightmare of Mensis at 2560x1600 (120 and 98%; 104 and 88%), Cainhurst's courtyard (170 and
    // 97%; 108 and 62%) - the switch's first windows resting faster or slower count for nothing.
    {
        const GpuPlace places[] = {{206.0, 184.0, 0.93, 0.82, 0.10, 0.70}, {120.0, 104.0, 0.98, 0.88, 0.70, 0.80}, {170.0, 108.0, 0.97, 0.62, 0.30, 0.80}};
        for (const GpuPlace& p : places) {
            GSim g;
            g.arrive();
            g.settle(p);
            g.one(p);
            check(g.s.resting && g.s.phase == gxvk_rest::kGpuRest, "no trial", static_cast<int>(p.work));
            for (int k = 0; k < gxvk_rest::kSkip; ++k) {  // the switch's: as fast as working, one of them half
                const double fps = k == 1 ? p.rest * 0.5 : p.work;
                check(gxvk_rest::step(g.s, openf(p.held_rest, fps, p.gpu_rest), g.t += kWin) == kStay && g.s.resting, "the switch's windows counted",
                      static_cast<int>(p.work));
            }
            g.run(p, p.rest <= p.work * (1.0 - gxvk_rest::kPlain) ? 2 : gxvk_rest::kEarly);
            check(!g.s.resting && g.s.event == gxvk_rest::kEvGpuCost && g.s.gpu_cost_rest == p.rest, "a trial 8% slower or more not decided at once",
                  static_cast<int>(p.work));
        }
    }
    // The frame the GPU's either way (the laptop under Windows at Old Yharnam: 118-120 fps working and resting, the GPU
    // 96-98% busy resting; an APU): the trial's rest runs as fast, the pool works again as long to compare, and the rest
    // goes on as the GPU's - three switches, then none in 20 minutes while the GPU stays the limit. 1.5% slower resting
    // (within 2%) the same; 3% slower, the pool works, and the next trial waits for the next experiment (20 s, 40, ...).
    {
        using gxvk_rest::kWhyGpu;
        for (const double rest : {120.0, 118.2, 116.4}) {
            const GpuPlace lap{120.0, rest, 0.97, 0.97 * rest / 120.0, 0.30, 0.60};
            const int at = static_cast<int>(rest * 10);
            GSim g;
            g.arrive();
            g.settle(lap);
            g.run(lap, 1);
            check(g.s.resting && g.s.phase == gxvk_rest::kGpuRest, "no trial (the laptop)", at);
            for (int k = 0; k < kPhaseWindows - 1; ++k) check(g.one(lap) == kStay && g.s.resting, "the trial's rest ended early (the laptop)", k);
            check(g.one(lap) == kWake && !g.s.resting && g.s.phase == gxvk_rest::kGpuWork && g.s.event == gxvk_rest::kEvGpuBack && g.s.middle == rest,
                  "the trial's rest not measured over its phase (the laptop)", at);
            for (int k = 0; k < kPhaseWindows - 1; ++k) check(g.one(lap) == kStay && !g.s.resting, "the trial's work ended early (the laptop)", k);
            const bool kept = rest >= 120.0 * (1.0 - gxvk_rest::kGpuSame);
            const gxvk_rest::Step v = g.one(lap);
            if (kept) {
                check(v == kRest && g.s.resting && g.s.why == kWhyGpu && g.s.phase == gxvk_rest::kNoPhase && g.s.event == gxvk_rest::kEvGpuKept &&
                          g.s.gpu_ref == 120.0 && g.s.gpu_found == rest,
                      "the trial did not keep the rest within 2% (the laptop)", at);
                const int changes = g.changes;
                g.run(lap, 2400);
                check(g.s.resting && g.changes == changes, "a kept rest woken or asked while the GPU stays the limit", g.changes - changes);
            } else {
                check(v == kStay && !g.s.resting && g.s.event == gxvk_rest::kEvGpuWorks && g.s.gpu_cost_rest == rest && g.s.gpu_cost_work == 120.0 &&
                          g.s.gpu_allowed_at == g.s.next_at && g.s.next_at == g.t + 2 * gxvk_rest::kProbeFirstNs,
                      "the trial 3% slower resting did not keep the pool working", at);
                const std::uint64_t until = g.s.gpu_allowed_at;
                for (int k = 0; g.t + kWin < until && k < 4000; ++k) check(g.one(lap) == kStay && !g.s.resting, "a trial within the next 20 s", k);
                check(g.one(lap) == kRest && g.s.phase == gxvk_rest::kGpuRest, "no trial at the next experiment's time", at);
            }
        }
    }
    // The frame both the GPU's and the command processor's (Central Yharnam at 2560x1600: 140 fps working, the GPU 98%;
    // 134 resting, the GPU 94%, the command processor 99%, the game held back 75%): 4.3% slower resting is no clear answer
    // at once; the trial's work decides it - the pool works. And a b a: a place growing 6% heavier a phase, the pool's
    // work worth nothing, rests on (the work before the rest alone would say resting costs 4.7%).
    {
        GSim g;
        const GpuPlace cy{140.0, 134.0, 0.98, 0.94, 0.40, 0.75};
        g.arrive();
        g.settle(cy);
        g.run(cy, 1 + kPhaseWindows);
        check(!g.s.resting && g.s.phase == gxvk_rest::kGpuWork, "the trial decided before its work (Central Yharnam)", 0);
        g.run(cy, kPhaseWindows);
        check(!g.s.resting && g.s.event == gxvk_rest::kEvGpuWorks && g.s.phase == gxvk_rest::kNoPhase, "the trial rested 4.3% slower", 1);
        GSim h;
        const GpuPlace same{120.0, 120.0, 0.97, 0.97, 0.30, 0.60};
        h.arrive();
        h.settle(same);
        double d = 0.0;
        const double per_window = -0.06 / kPhaseWindows;
        for (int k = 0; k < 1 + 2 * kPhaseWindows; ++k) h.one(same, d += per_window);
        check(h.s.resting && h.s.event == gxvk_rest::kEvGpuKept, "a trial worked as the place grew heavier", 2);
    }
    // A place whose working frame is still rising in its first seconds (as Central Yharnam's at 2560x1600 on an RTX 4070
    // did: working 135.9, 140.4, 142.1, 142.9 fps in the 5 s bins after its arrival, resting a flat 138.5, the GPU 97-98%
    // either way): here working rises from 136 to 143 over 12 s and resting holds 138.8, 2.9% under the place's frame. A
    // trial in the first seconds compares the arrival and keeps the rest; none comes in the first 10 s after the loading
    // screen, so the trial reads the place's own frame - the pool works.
    {
        const auto ramp = [](std::uint64_t since) {  // working: 136 at the arrival, 143 from 12 s on
            const double f = since >= 12 * kSec ? 1.0 : static_cast<double>(since) / static_cast<double>(12 * kSec);
            return 136.0 + 7.0 * f;
        };
        for (const int rule : {1, 0}) {
            GSim g;
            g.s.rule = rule;
            g.arrive();
            const std::uint64_t t0 = g.t;
            int trials = 0, kept = 0, works = 0, rested = 0, windows = 0;
            for (int k = 0; k < 240; ++k) {  // two minutes there
                const bool r = g.s.resting;
                const double fps = r ? 138.8 : ramp(g.t + kWin - t0);
                step(g.s, openf(r ? 0.72 : 0.62, fps, r ? 0.97 : 0.98), g.t += kWin);
                trials += g.s.event == gxvk_rest::kEvGpuRest && g.s.phase == gxvk_rest::kGpuRest;
                kept += g.s.event == gxvk_rest::kEvGpuKept;
                works += g.s.event == gxvk_rest::kEvGpuWorks;
                rested += g.s.resting;
                ++windows;
            }
            if (rule) {
                check(trials >= 1 && kept == 0 && works >= 1, "a trial on the arrival's rising frame kept the rest (Central Yharnam)", trials * 100 + kept * 10 + works);
                check(rested * 5 < windows, "Central Yharnam resting a fifth of two minutes or more", rested);
            } else {
                check(g.s.resting, "v0.2.38's rule not resting at Central Yharnam at 2560x1600 (the case's premise)", rested);
            }
        }
    }
    // A cap holding the frame in the trial's rest (the limiter waiting 20% at 120): the cap's rule from there, as for any
    // rest the GPU began at a cap - nothing judged. A loading screen in the trial's rest ends the rest; in its work, the
    // trial is dropped and the pool works on. Without experiments (the run commit's duty) the trial is the same.
    {
        GSim g;
        const GpuPlace oy{128.0, 109.0, 0.98, 0.84, 0.24, 0.70};
        g.arrive();
        g.settle(oy);
        g.run(oy, 1);
        check(g.s.resting && g.s.phase == gxvk_rest::kGpuRest, "no trial", 0);
        for (int k = 0; k < 40; ++k) {
            check(step(g.s, win(0.20, 120.0f, 0.7, 0.0, 0.85), g.t += kWin) == kStay && g.s.resting && g.s.phase == gxvk_rest::kNoPhase &&
                      g.s.gpu_ref == 0.0 && g.s.event == gxvk_rest::kEvNone,
                  "a trial judged at a cap", k);
        }
        GSim l;
        l.arrive();
        l.settle(oy);
        l.run(oy, 1 + 1);
        check(l.s.resting && l.s.phase == gxvk_rest::kGpuRest, "no trial", 1);
        check(step(l.s, loading_window(), l.t += kWin) == kWake && !l.s.resting && l.s.event == gxvk_rest::kEvLoadWake && l.s.phase == gxvk_rest::kNoPhase,
              "a trial's rest across a loading screen", 2);
        GSim w;
        const GpuPlace same{120.0, 120.0, 0.97, 0.97, 0.30, 0.60};
        w.arrive();
        w.settle(same);
        w.run(same, 1 + kPhaseWindows + 2);
        check(!w.s.resting && w.s.phase == gxvk_rest::kGpuWork, "no trial's work", 3);
        check(step(w.s, loading_window(), w.t += kWin) == kStay && !w.s.resting && w.s.phase == gxvk_rest::kNoPhase, "a trial's work across a loading screen", 4);
        for (const bool laptop : {false, true}) {
            GSim r;
            r.s.experiments = false;
            const GpuPlace p = laptop ? GpuPlace{120.0, 120.0, 0.97, 0.97, 0.3, 0.6} : GpuPlace{128.0, 109.0, 0.98, 0.84, 0.24, 0.70};
            r.arrive();
            r.settle(p);
            r.run(p, 1);
            check(r.s.resting && r.s.phase == gxvk_rest::kGpuRest, "no trial without experiments", 5);
            if (!laptop) {
                r.run(p, gxvk_rest::kSkip + gxvk_rest::kEarly);
                check(!r.s.resting && r.s.event == gxvk_rest::kEvGpuCost, "no trial's clear answer without experiments (Old Yharnam)", 6);
            } else {
                r.run(p, 2 * kPhaseWindows);
                check(r.s.resting && r.s.event == gxvk_rest::kEvGpuKept, "no trial's rest kept without experiments (the laptop)", 7);
            }
            const int changes = r.changes;
            r.run(p, 60);  // (30 s: inside the clear answer's 40)
            check(r.s.resting == laptop && r.changes == changes, "a trial's answer not held without experiments", 8);
        }
    }
    // The place's first 10 s after a loading screen begin no trial (kGpuFirstNs, as the first probe: working there runs
    // under the place's later rate); past them three GPU-bound windows in a row do, one under 90% among them starting the
    // count again. A switch's first windows are not a reference either.
    {
        // (The count with no loading screen before it - the first window of a run - where no probe is due yet: at a
        // loading screen's 10 s the place's first probe comes due with the trial, and a window under 90% lets it begin.)
        GSim g;
        const GpuPlace oy{128.0, 109.0, 0.98, 0.84, 0.24, 0.70};
        g.run(oy, gxvk_rest::kSkip + 2);
        check(!g.s.resting, "a trial within the place's first windows", 0);
        check(step(g.s, openf(0.24, 128.0, 0.85), g.t += kWin) == kStay && !g.s.resting, "a rest at 85%", 1);
        g.run(oy, gxvk_rest::kGpuRef - 1);
        check(!g.s.resting, "a trial across a window under 90%", 2);
        check(g.one(oy) == kRest && g.s.phase == gxvk_rest::kGpuRest && g.s.before == 128.0, "no trial after three again", 3);
        // The arrival's first windows slower (100 fps, GPU-bound): not the reference - the trial's is the place's own.
        GSim a;
        a.arrive();
        for (int k = 0; k < gxvk_rest::kSkip + gxvk_rest::kGpuRef; ++k) step(a.s, openf(0.24, 100.0, 0.98), a.t += kWin);
        check(!a.s.resting, "a trial on the arrival's first windows", 4);
        a.settle(oy);
        a.one(oy);
        check(a.s.resting && a.s.phase == gxvk_rest::kGpuRest && a.s.before == 128.0, "the arrival's first windows a trial's reference", 4);
        // Under rule 0 the place's first three are skipped alone, as before.
        GSim z;
        z.s.rule = 0;
        z.arrive();
        check(z.s.gpu_allowed_at == 0, "rule 0 waits after a loading screen", 5);
        // The next place, the pool working across the loading screen (no switch): its first windows are not a reference
        // either.
        GSim b;
        const GpuPlace light{200.0, 200.0, 0.60, 0.60, 0.0, 0.0};
        b.arrive();
        b.run(light, 40);
        check(!b.s.resting, "a rest at a light place", 5);
        b.arrive();
        b.settle(oy);
        check(!b.s.resting, "a trial within the next place's first windows", 6);
        check(b.one(oy) == kRest && b.s.phase == gxvk_rest::kGpuRest, "no trial at the next place", 7);
    }
    // A probe that decided at once that resting costs the frame (the Hunter's Dream's first seconds under 90% busy: a
    // probe at 10 s, 18% slower resting) holds a GPU trial off until the next experiment, 40 s on, as a trial's own clear
    // answer does - v0.2.38's rule rests GPU-bound as soon as the frame is the GPU's.
    for (const int rule : {1, 0}) {
        GSim g;
        g.s.rule = rule;
        const GpuPlace early{212.0, 174.0, 0.88, 0.75, 0.10, 0.70};
        const GpuPlace dream{212.0, 174.0, 0.95, 0.80, 0.10, 0.70};
        g.arrive();
        for (int k = 0; k < 40 && !g.s.resting; ++k) g.one(early);
        check(g.s.resting && g.s.phase == gxvk_rest::kProbeRest, "no probe at the Dream", rule);
        g.run(early, gxvk_rest::kSkip + gxvk_rest::kEarly);
        check(!g.s.resting && g.s.event == gxvk_rest::kEvWorks && g.s.next_at == g.t + 4 * gxvk_rest::kProbeFirstNs, "the probe not decided at once", rule);
        const std::uint64_t until = g.s.next_at;
        int rests = 0;
        for (int k = 0; g.t + kWin < until && k < 4000; ++k) rests += g.one(dream) == kRest;
        if (rule) check(rests == 0 && g.s.gpu_allowed_at == until, "a GPU trial before the next experiment after a probe's clear answer", rests);
        else check(rests >= 1, "v0.2.38's rule did not rest GPU-bound after the probe (the case's premise)", rests);
    }
    // A kept rest with the GPU under 90% resting (91% working, 2% slower resting: 89%) is asked anew when the next
    // experiment comes due - the pool works, a trial again, kept again, the asks twice as far each time (20, 40, 80, 160,
    // 240 s); one a noisy trial kept where resting costs 5% (its windows 1% and 3% off) is set right at its first ask.
    {
        GSim g;
        const GpuPlace near{150.0, 147.0, 0.91, 0.91 * 147.0 / 150.0, 0.30, 0.50};
        g.arrive();
        g.settle(near);
        g.run(near, 1 + 2 * kPhaseWindows);
        check(g.s.resting && g.s.event == gxvk_rest::kEvGpuKept && g.s.next_at == g.t + 2 * gxvk_rest::kProbeFirstNs, "no rest kept at 89% busy", 0);
        int asks = 0, kept = 0, works = 0;
        for (int k = 0; k < 1200; ++k) {
            g.one(near);
            asks += g.s.event == gxvk_rest::kEvGpuAsk;
            kept += g.s.event == gxvk_rest::kEvGpuKept;
            works += g.s.event == gxvk_rest::kEvGpuWorks;
        }
        check(asks >= 4 && asks <= 6 && kept >= asks - 1 && kept <= asks && works == 0 && g.rested * 10 > 9 * g.windows,
              "a kept rest under 90% not asked anew (10 minutes)", asks * 100 + kept * 10 + works);
        // An ask whose place is no longer the GPU's working (85% busy): no trial, and no probe before the next
        // experiment's time either.
        GSim q;
        q.arrive();
        q.settle(near);
        q.run(near, 1 + 2 * kPhaseWindows);
        const std::uint64_t ask_at = q.s.next_at;
        while (q.t + kWin < ask_at) q.one(near);
        check(q.one(near) == kWake && q.s.event == gxvk_rest::kEvGpuAsk && q.s.next_at == q.t + q.s.interval_ns, "no ask, or its next one not set", 6);
        const GpuPlace lighter{150.0, 147.0, 0.85, 0.83, 0.30, 0.50};
        const std::uint64_t next = q.s.next_at;
        for (int k = 0; q.t + kWin < next && k < 4000; ++k) check(q.one(lighter) == kStay && !q.s.resting, "a probe or trial right after an ask", k);
        GSim n;
        const GpuPlace costs{150.0, 142.5, 0.91, 0.91 * 0.95, 0.30, 0.50};
        n.arrive();
        n.settle(costs);
        n.run(costs, 1);
        check(n.s.resting && n.s.phase == gxvk_rest::kGpuRest, "no trial", 1);
        for (int k = 0; k < kPhaseWindows; ++k) step(n.s, openf(0.5, 150.0 * 0.975, 0.91 * 0.975), n.t += kWin);  // (the noisy trial's rest)
        for (int k = 0; k < kPhaseWindows; ++k) step(n.s, openf(0.3, 150.0 * 0.97, 0.91), n.t += kWin);         // ... and work
        check(n.s.resting && n.s.event == gxvk_rest::kEvGpuKept, "the noisy trial did not keep the rest", 2);
        const std::uint64_t due = n.s.next_at;
        while (n.t + kWin < due) check(n.one(costs) == kStay && n.s.resting, "a noisy kept rest woken before its ask", 3);
        check(n.one(costs) == kWake && n.s.event == gxvk_rest::kEvGpuAsk, "a noisy kept rest not asked", 4);
        n.run(costs, gxvk_rest::kSkip + gxvk_rest::kGpuRef + 2 * kPhaseWindows);
        check(!n.s.resting && n.s.event == gxvk_rest::kEvGpuWorks, "the ask's trial did not keep the pool working (5% slower resting)", 5);
    }
    // The GPU's load unknown (w.gpu -1: the busy meter off - tooling off, the players' default since v0.2.38, with neither the
    // performance overlay nor the GPU busy graph on): no window is GPU-bound, no GPU-bound rest and no trial begin, and
    // rule 1 decides window for window as v0.2.38's rule - the cap's rule and the experiments alone. Old Yharnam at
    // 2560x1600 (resting 15% slower: the probe's clear answer, working), the laptop's frame (as fast either way), Central
    // Yharnam at 2560x1600 (4% slower), the sewer pit (resting 3% faster), each with a frame 2% off now and then; then caps.
    {
        struct P {
            double work, rest, held_work, held_rest;
        };
        const P places[] = {{128.0, 109.0, 0.24, 0.70}, {120.0, 120.0, 0.30, 0.60}, {140.0, 134.0, 0.40, 0.75}, {100.0, 103.0, 0.0, 0.15}};
        int at = 0;
        for (const P& p : places) {
            State a, b;
            a.rule = 0;
            b.rule = 1;
            std::uint64_t tt = 100 * kSec;
            int diffs = 0, changes = 0;
            const auto both = [&](const gxvk_rest::Window& w) {
                tt += kWin;
                const gxvk_rest::Step sa = step(a, w, tt), sb = step(b, w, tt);
                if (sa != sb || a.resting != b.resting || a.event != b.event || a.phase != b.phase || a.why != b.why) ++diffs;
                if (sa != kStay) ++changes;
            };
            for (int k = 0; k < 4; ++k) both(loading_window());
            for (int k = 0; k < 2400; ++k) {
                const bool r = a.resting;
                both(openf(r ? p.held_rest : p.held_work, (r ? p.rest : p.work) * (k % 3 == 0 ? 1.02 : 1.0), -1.0));
            }
            // A cap holding the frame (120, the limiter 30%), the frame under it with the game held back (a wake), a loading
            // screen, a cap nearly met (60, the limiter 10%: a trial near it), the command processor saturated at the cap.
            for (int k = 0; k < 200; ++k) both(win(0.30, 120.0f, 0.6, 0.0, -1.0));
            for (int k = 0; k < 40; ++k) both(win(0.02, 120.0f, 0.6, 0.30, -1.0));
            for (int k = 0; k < 4; ++k) both(loading_window());
            for (int k = 0; k < 200; ++k) both(win(0.10, 60.0f, 0.6, 0.0, -1.0));
            for (int k = 0; k < 200; ++k) both(win(0.20, 60.0f, k % 2 ? 0.95 : 0.80, 0.0, -1.0));
            check(diffs == 0 && changes > 0, "rule 1 parted from v0.2.38's rule with the GPU's load unknown", at * 10000 + diffs);
            check(b.gpu_work_n == 0 && b.gpu_found == 0.0, "a GPU trial's state with the GPU's load unknown", at);
            ++at;
        }
    }
    // The GPU busy meter's reasons (host/gpu_busy.cpp): BBHOST_GPU_BUSY=0 turns it off whatever else asks; =1 turns it
    // on; then tooling, a duty that decides by the GPU's load (whatever Tooling says, since v0.2.40), the overlay or the
    // graph; nothing asking leaves it off (no duty: the pool off, resting always or cycling, the run commit not deciding).
    {
        using gxvk_rest::meter_runs;
        using gxvk_rest::meter_why;
        check(meter_why(0, true, true, true) == gxvk_rest::kMeterEnvOff && !meter_runs(meter_why(0, true, true, true)), "BBHOST_GPU_BUSY=0 not off", 0);
        check(meter_why(1, false, false, false) == gxvk_rest::kMeterEnv && meter_runs(meter_why(1, false, false, false)), "BBHOST_GPU_BUSY=1 not on", 1);
        check(meter_why(-1, true, true, false) == gxvk_rest::kMeterTooling, "tooling not the reason", 2);
        check(meter_why(-1, false, true, false) == gxvk_rest::kMeterDuty && meter_runs(gxvk_rest::kMeterDuty), "the duty does not start the meter", 3);
        check(meter_why(-1, false, false, true) == gxvk_rest::kMeterOverlay && meter_runs(gxvk_rest::kMeterOverlay), "the overlay does not", 4);
        check(meter_why(-1, false, false, false) == gxvk_rest::kMeterOff && !meter_runs(gxvk_rest::kMeterOff), "the meter on with nothing asking", 5);
        static_assert(gxvk_rest::meter_why(-1, false, true, false) == gxvk_rest::kMeterDuty, "a players' duty starts the meter");
    }
    // The steady pace (engine/steady_pace.h) under rule 1: a frame it holds is held by no cap. A rest begun at the title's
    // 960 cap (the limiter waiting 50%) goes on across the loading screen into the world, where the pace holds the frame -
    // its own rate a little under the frames' (115 for 117 working, 98 for 100 resting: the command processor the wall),
    // no wait passed. v0.2.38's rule rests on for good there (never far under the pace's rate, the game held back 10%);
    // rule 1 ends the rest after six windows and the place's experiments judge it: the probe, resting 15% slower, works
    // at once - in a minute the pool rests only those windows and two probes' (10 s on, then 40 s after).
    for (const int rule : {0, 1}) {
        State s;
        s.rule = rule;
        std::uint64_t tt = 100 * kSec;
        step(s, win(0.5, 960.0f), tt += kWin);
        check(step(s, win(0.5, 960.0f), tt += kWin) == kRest && s.why == gxvk_rest::kWhyCap, "no rest at the title's cap", rule);
        for (int k = 0; k < 6; ++k) step(s, loading_window(), tt += kWin);
        check(s.resting && s.why == gxvk_rest::kWhyCap, "the cap's rest not carried across the loading screen", rule);
        const auto paced = [](bool resting, double slack = 0.0) {
            gxvk_rest::Window w = openf(resting ? 0.10 : 0.05, resting ? 98.0 : 115.0, -1.0);
            w.cap_fps = resting ? 98.0f : 115.0f;  // the pace's own rate
            w.slack = slack;
            w.paced = true;
            return w;
        };
        int rested = 0, wakes = 0, probes = 0;
        for (int k = 0; k < 120; ++k) {
            step(s, paced(s.resting), tt += kWin);
            rested += s.resting;
            wakes += s.event == gxvk_rest::kEvCapWake;
            probes += s.event == gxvk_rest::kEvProbe;
        }
        if (rule) check(rested <= 6 + 2 * (gxvk_rest::kSkip + gxvk_rest::kEarly + 1) && wakes == 1 && probes >= 1 && probes <= 2,
                        "a cap's rest from the title held through a paced world (rule 1)", rested * 100 + wakes * 10 + probes);
        else check(rested == 120, "v0.2.38's rule did not rest through the paced world (the case's premise)", rested);
        // ... and a paced frame begins no rest at a cap, even with a wait passed (the pace's own is never a cap's), nor a
        // trial near one; v0.2.38's rule rests at it.
        State c;
        c.rule = rule;
        for (int k = 0; k < 40; ++k) step(c, paced(false, 0.30), tt += kWin);
        if (rule) check(!(c.resting && (c.why == gxvk_rest::kWhyCap || c.why == gxvk_rest::kWhyNear)), "a rest at the steady pace's rate as a cap's", 1);
        else check(c.resting && c.why == gxvk_rest::kWhyCap, "v0.2.38's rule did not rest at the pace's rate (the premise)", 0);
    }
    // A paced frame the GPU's either way (the laptop under the steady pace, the meter on): rule 1's GPU trial as uncapped -
    // the rest kept within 2%.
    {
        GSim g;
        g.arrive();
        const auto lap = [](bool resting) {
            gxvk_rest::Window w = openf(resting ? 0.6 : 0.3, 118.0, 0.97);
            w.cap_fps = 116.0f;
            w.paced = true;
            return w;
        };
        int kept = 0;
        for (int k = 0; k < 200; ++k) {
            step(g.s, lap(g.s.resting), g.t += kWin);
            kept += g.s.event == gxvk_rest::kEvGpuKept;
        }
        check(kept == 1 && g.s.resting && g.s.why == gxvk_rest::kWhyGpu, "a paced GPU-bound frame's trial did not keep the rest", kept);
    }
    // A trial's rest whose first counted windows are 5% slower and the rest of its phase 15% (the backlog filling): no
    // answer at once, the phase's median decides - a clear one: the pool works, the next trial 40 s on, no work phase.
    {
        GSim g;
        const GpuPlace oy{128.0, 109.0, 0.98, 0.84, 0.24, 0.70};
        g.arrive();
        g.settle(oy);
        g.run(oy, 1);
        check(g.s.resting && g.s.phase == gxvk_rest::kGpuRest, "no trial", 0);
        g.run(oy, gxvk_rest::kSkip);
        for (int k = 0; k < gxvk_rest::kPhase; ++k) {
            const gxvk_rest::Step v = step(g.s, openf(0.7, k < gxvk_rest::kEarly ? 128.0 * 0.95 : 128.0 * 0.85, 0.84), g.t += kWin);
            if (k + 1 < gxvk_rest::kPhase) check(v == kStay && g.s.resting, "the trial decided before its phase's end", k);
            else check(v == kWake && g.s.event == gxvk_rest::kEvGpuCost && g.s.phase == gxvk_rest::kNoPhase && g.s.interval_ns == 4 * gxvk_rest::kProbeFirstNs,
                       "a trial 15% slower over its phase not a clear answer", k);
        }
    }
    // A rest a trial kept (the frame the GPU's either way, 120 fps) at a place grown heavier for the command processor -
    // the frame 8% slower than the trial found it, the GPU 85%, the game held back 50%: after the six windows' medians the
    // pool works, and a trial comes again once the frame is the GPU's. The same frame with the game held back 10%: it
    // rests on (no cap, the GPU over 80%: as any GPU-bound rest) until its ask comes due, 20 s after the trial - then the
    // trial's clear answer: the pool works.
    {
        for (const double held : {0.50, 0.10}) {
            GSim g;
            const GpuPlace lap{120.0, 120.0, 0.97, 0.97, 0.30, 0.60};
            g.arrive();
            g.settle(lap);
            g.run(lap, 1 + 2 * kPhaseWindows);
            check(g.s.resting && g.s.event == gxvk_rest::kEvGpuKept, "no rest kept", 0);
            const GpuPlace heavy{120.0, 110.0, 0.97, 0.85, 0.30, held};
            for (int k = 0; k < 5; ++k) check(g.one(heavy) == kStay && g.s.resting, "woken before six windows", k);
            if (held > 0.2) {
                check(g.one(heavy) == kWake && !g.s.resting && g.s.event == gxvk_rest::kEvGpuHeavier && g.s.phase == gxvk_rest::kNoPhase,
                      "a kept rest not woken at a heavier place", 1);
                g.run(lap, gxvk_rest::kSkip + gxvk_rest::kGpuRef - 1);
                check(g.one(lap) == kRest && g.s.phase == gxvk_rest::kGpuRest, "no trial after a heavier place", 2);
            } else {
                const std::uint64_t due = g.s.next_at;
                for (int k = 0; g.t + kWin < due && k < 100; ++k) check(g.one(heavy) == kStay && g.s.resting, "a kept rest woken, the game held back 10%", k);
                check(g.one(heavy) == kWake && g.s.event == gxvk_rest::kEvGpuAsk, "a kept rest at a heavier place not asked when due", 3);
                g.run(heavy, gxvk_rest::kSkip + gxvk_rest::kGpuRef + gxvk_rest::kSkip + gxvk_rest::kEarly);
                check(!g.s.resting && g.s.event == gxvk_rest::kEvGpuCost, "the ask's trial at the heavier place not a clear answer", 4);
            }
        }
    }
    // Uncapped the game held back alone wakes nothing and rests nothing: the frame rate decides (the sewer pit: the command
    // processor 92% busy with the homes alone, the game held back 1.4%; the laptop: 84% either way).
    {
        Sim m;
        const Place p{100.0, 103.0, 0.0, 0.95};
        m.run(p, 21 + 2 * kPhaseWindows);
        check(m.s.resting && m.s.why == gxvk_rest::kWhyJudged, "held back 95% resting and 3% faster: not rested", 0);
        for (int k = 0; k < 30; ++k) check(m.one(p) == kStay && m.s.resting, "woken held back at the frame it found", k);
    }
    // No flapping: where resting and working are within 0.5% of each other (a coin toss at each experiment), and where
    // the frame moves 4% from window to window (a 1-in-3 pattern), after the first two minutes at most one change of the
    // pool's state a minute; and the rests and works an experiment brings are two changes - 20 minutes.
    {
        for (const double gain : {0.004, 0.006, 0.0}) {
            Sim m;
            int changes_late = 0;
            for (int k = 0; k < 2400; ++k) {
                const double wobble = (k % 3 == 0) ? 1.04 : 1.0;
                Place p{100.0 * (1.0 + gain) * wobble, 100.0 * wobble};
                if (m.one(p) != kStay && k >= 240) ++changes_late;
            }
            // Each experiment after the first two minutes is at most two switches out and, at most, one back - with the
            // interval at 240 s, five experiments in 18 minutes.
            check(changes_late <= 3 * 6, "more than one experiment's changes a four minutes after the first two", changes_late);
        }
    }
    // A frame well under its cap is held by no cap, however the limiter waits (uneven frames: the fast ones still meet
    // it). Cainhurst's roof at a 120 cap: the place's event takes the frame to 80-97 fps with the limiter waiting 15-24%
    // and the command processor 88-94% busy - the median of the cap windows' frame rates under 85% of the cap wakes a
    // rest at the cap within those windows. At the cap with room (120 fps, the limiter 30%), or narrowly with uneven
    // frames (117-119 fps, the limiter 15-16%, busy 84-88%), it rests on; a window under 85% of its cap counts toward no
    // rest at it; and with the GPU the limit (busy 90% over the last windows, steady or 88-97% from one to the next) a
    // frame under the cap wakes nothing - the Steam Deck at 60.
    {
        auto at = [](float cap, double slack, double fps, double cp, double gpu) {
            gxvk_rest::Window w = win(slack, cap, cp, 0.0, gpu);
            w.fps = fps;
            return w;
        };
        // The roof's dip, from a steady rest at the cap.
        State s;
        check(step(s, at(120.0f, 0.30, 120.0, 0.60, 0.55), t += kWin) == kStay &&
                  step(s, at(120.0f, 0.30, 120.0, 0.60, 0.55), t += kWin) == kRest && s.why == gxvk_rest::kWhyCap,
              "no rest at the 120 cap", 0);
        for (int k = 0; k < 200; ++k)
            check(step(s, at(120.0f, k % 2 ? 0.28 : 0.32, k % 3 ? 120.0 : 119.6, 0.60, 0.55), t += kWin) == kStay && s.resting,
                  "woken resting at the cap with room", k);
        const double dip_fps[] = {87.5, 86.8, 85.5, 82.8, 83.1, 86.6};
        const double dip_slack[] = {0.17, 0.19, 0.18, 0.15, 0.24, 0.17};
        const double dip_cp[] = {0.90, 0.94, 0.91, 0.88, 0.91, 0.89};
        int woke = -1;
        for (int k = 0; k < 6 && woke < 0; ++k)
            if (step(s, at(120.0f, dip_slack[k], dip_fps[k], dip_cp[k], 0.43), t += kWin) == kWake) woke = k;
        check(woke >= 1 && woke < gxvk_rest::kCapWindows && !s.resting && s.event == gxvk_rest::kEvCapWake,
              "the roof's dip at the 120 cap not woken within the cap windows (or by one window)", woke);
        // A frame fallen far from its cap with the command processor idle is the place's own hitch, no flapping: after
        // such a wake the next rest at the cap may begin 5 s on, and the backoff starts over - though short rests woken
        // by a busy command processor had doubled it to 20 s (Cathedral Ward at 120: an arrival's second at 50-100 fps,
        // the command processor 63-64% busy over the cap windows, and a 40-s backoff kept the pool working). One the
        // command processor holds (busy 88-94%, the roof's) is the rest's own cost: it doubles the backoff as any short
        // rest, to 40 s.
        const double hitch_cp[] = {0.31, 0.64, 0.45, 0.52, 0.38, 0.60};
        for (const bool idle : {true, false}) {
            State b;
            auto busy_wake = [&](int most) {
                for (int k = 0; k < most; ++k)
                    if (step(b, at(120.0f, 0.30, 120.0, 0.97, 0.5), t += kWin) == kWake) return true;
                return false;
            };
            auto rest_within = [&](int most) {
                for (int k = 0; k < most; ++k)
                    if (step(b, at(120.0f, 0.30, 120.0, 0.6, 0.5), t += kWin) == kRest) return k;
                return -1;
            };
            check(rest_within(4) >= 0, "no rest at the cap (backoff)", 0);
            check(busy_wake(6), "no wake from a saturated command processor", 1);   // a short rest: the backoff 10 s
            check(rest_within(30) >= 0, "no rest after the first backoff", 2);
            check(busy_wake(6), "no second wake", 3);                                // the backoff 20 s
            check(rest_within(50) >= 19, "the backoff not doubled by the short rests", 4);
            for (int k = 0; k < 4; ++k) step(b, at(120.0f, 0.30, 120.0, 0.6, 0.5), t += kWin);
            int far_woke = -1;
            for (int k = 0; k < 6 && far_woke < 0; ++k)
                if (step(b, at(120.0f, dip_slack[k], dip_fps[k], idle ? hitch_cp[k] : dip_cp[k], 0.43), t += kWin) == kWake) far_woke = k;
            if (idle) {
                check(far_woke >= 0 && b.backoff_ns == gxvk_rest::kBackoffFirstNs, "a far wake with the command processor idle doubled the backoff",
                      far_woke);
                const int again = rest_within(40);
                check(again >= 9 && again <= 12, "the next rest at the cap not 5 s after a far wake (command processor idle)", again);
            } else {
                check(far_woke >= 0 && b.backoff_ns == 8 * gxvk_rest::kBackoffFirstNs, "a far wake with the command processor busy not doubling the backoff",
                      far_woke);
                const int again = rest_within(120);
                check(again >= 79 && again <= 82, "the next rest at the cap not 40 s after a far wake (command processor busy)", again);
            }
        }
        // At the roof the rest is what takes the frame down: each rest at the cap brings the dip back within a second.
        // Woken by it each time, the command processor busy, the rests back off - five minutes there see a handful of
        // them (5, 10, 20, 40, 80 s apart), not one every 6.5 s.
        {
            State r;
            int rests = 0, in_rest = 0;
            for (int k = 0; k < 600; ++k) {
                const bool resting = r.resting;
                in_rest = resting ? in_rest + 1 : 0;
                const gxvk_rest::Window w = !resting      ? at(120.0f, 0.30, 120.0, 0.60, 0.5)
                                            : in_rest < 2 ? at(120.0f, 0.25, 120.0, 0.84, 0.5)
                                                          : at(120.0f, dip_slack[k % 6], dip_fps[k % 6], dip_cp[k % 6], 0.43);
                step(r, w, t += kWin);
                if (r.event == gxvk_rest::kEvCapRest) ++rests;
            }
            check(rests >= 3 && rests <= 7, "the roof's rests at the cap not backed off (5 minutes)", rests);
        }
        // ... and a rest at the cap does not begin inside the dip: windows under 85% of the cap count for nothing (the
        // place's experiments decide there - a probe's rest may come, never the cap's).
        State d;
        for (int k = 0; k < 40; ++k) {
            step(d, at(120.0f, dip_slack[k % 6], dip_fps[k % 6], dip_cp[k % 6], 0.43), t += kWin);
            check(!(d.resting && d.why == gxvk_rest::kWhyCap) && d.event != gxvk_rest::kEvCapRest, "a rest at the cap begun inside the dip", k);
        }
        // One window at the cap between windows under it does not make two in a row.
        State e;
        for (int k = 0; k < 40; ++k) {
            step(e, k % 2 ? at(120.0f, 0.30, 120.0, 0.6, 0.5) : at(120.0f, 0.20, 90.0, 0.6, 0.5), t += kWin);
            check(e.event != gxvk_rest::kEvCapRest && !(e.resting && e.why == gxvk_rest::kWhyCap), "a rest at the cap from one window at it in two", k);
        }
        // Narrowly at the cap with uneven frames: rests on.
        State n;
        check(step(n, at(120.0f, 0.30, 120.0, 0.60, 0.55), t += kWin) == kStay &&
                  step(n, at(120.0f, 0.30, 120.0, 0.60, 0.55), t += kWin) == kRest,
              "no rest at the 120 cap (narrow)", 1);
        for (int k = 0; k < 200; ++k)
            check(step(n, at(120.0f, k % 2 ? 0.16 : 0.15, k % 3 ? 118.0 : (k % 2 ? 117.0 : 119.0), k % 2 ? 0.84 : 0.88, 0.6), t += kWin) ==
                          kStay &&
                      n.resting,
                  "woken narrowly at the cap with uneven frames", k);
        // GPU-bound at 60 (the Steam Deck): a dip to 48 fps with the limiter waiting on its fast frames wakes nothing,
        // the GPU 95% throughout, or 88-97% from one window to the next.
        for (const bool jitter : {false, true}) {
            State g;
            check(step(g, at(60.0f, 0.30, 60.0, 0.6, 0.75), t += kWin) == kStay && step(g, at(60.0f, 0.30, 60.0, 0.6, 0.75), t += kWin) == kRest &&
                      g.why == gxvk_rest::kWhyCap,
                  "no rest at the 60 cap (GPU)", 2);
            for (int k = 0; k < 200; ++k) {
                const double gpu = jitter ? (k % 2 ? 0.97 : 0.88) : 0.95;
                check(step(g, at(60.0f, k % 2 ? 0.18 : 0.15, 48.0, 0.90, gpu), t += kWin) != kWake && g.resting,
                      jitter ? "woken GPU-bound (88-97%) under the 60 cap" : "woken GPU-bound (95%) under the 60 cap", k);
            }
        }
    }
    // Rule 1's default (no GPU-bound rests: BBHOST_GXVK_REST_GPU unset): where the GPU is the limit and no cap holds the
    // frame, the pool works - no trial, no probe while GPU-bound (the laptop at Old Yharnam: 117 fps either way, the GPU
    // 97% busy). An experiment's rest the GPU takes over (a probe begun with the GPU at 85%) wakes; at a cap the cap's rule
    // rests as ever; rule 0 rests GPU-bound as v0.2.38 did.
    {
        State d;  // (gpu_rests false: the default)
        std::uint64_t tt = 100 * kSec;
        int rested = 0;
        for (int k = 0; k < 240; ++k) {
            step(d, openf(d.resting ? 0.6 : 0.2, 117.0, 0.97), tt += kWin);
            rested += d.resting;
        }
        check(rested == 0 && d.phase == gxvk_rest::kNoPhase, "a rest GPU-bound with no cap (the default)", rested);
        // ... the GPU at 85% until a probe rests (resting free), then GPU-bound: the probe's rest wakes, the pool works on.
        State p;
        tt = 100 * kSec;
        for (int k = 0; k < 200 && !p.resting; ++k) step(p, openf(0.3, 117.0, 0.85), tt += kWin);
        check(p.resting && p.phase == gxvk_rest::kProbeRest, "no probe with the GPU at 85%", 1);
        step(p, openf(0.3, 117.0, 0.97), tt += kWin);
        check(step(p, openf(0.3, 117.0, 0.97), tt += kWin) == kWake && !p.resting && p.event == gxvk_rest::kEvGpuNoRest &&
                  p.next_at == tt + p.interval_ns,
              "a probe's rest the GPU took over not woken (the default)", 2);
        rested = 0;
        for (int k = 0; k < 240; ++k) {
            step(p, openf(p.resting ? 0.6 : 0.2, 117.0, 0.97), tt += kWin);
            rested += p.resting;
        }
        check(rested == 0, "a rest after the GPU took the probe's over", rested);
        // ... a cap holding the GPU-bound frame (the limiter waiting 30% at 60): the cap's rule rests the pool.
        State c;
        tt = 100 * kSec;
        for (int k = 0; k < 6 && !c.resting; ++k) step(c, win(0.30, 60.0f, 0.5, 0.0, 0.95), tt += kWin);
        check(c.resting, "no rest at the cap GPU-bound (the default)", 3);
        // ... rule 0: GPU-bound, a rest at once.
        State z;
        z.rule = 0;
        tt = 100 * kSec;
        step(z, openf(0.2, 117.0, 0.97), tt += kWin);
        check(step(z, openf(0.2, 117.0, 0.97), tt += kWin) == kRest && z.why == gxvk_rest::kWhyGpu, "rule 0 not resting GPU-bound", 4);
    }
    // A rest the title's menus began at an uncapped game's 960 cap (the limiter waiting 60%), carried across the loading
    // screen into a GPU-bound place (the laptop's Old Yharnam: 117 fps, the GPU 97% busy, the limiter waiting for
    // nothing): rule 1 without GPU-bound rests wakes it at the place's second window, with the cap's backoff (from its
    // start: a loading screen came into the rest), and the pool works on - v0.2.40 kept it for good. With the limiter still
    // waiting (a frame far under its 60 cap, uneven) and at a 60 cap holding a GPU-bound frame (the limiter waiting 30%) a
    // rest at the cap goes on, the cap's rule's; rule 0 rests on in the GPU-bound place as v0.2.38 did.
    for (const int rule : {1, 0}) {
        State d;
        d.rule = rule;
        std::uint64_t tt = 100 * kSec;
        for (int k = 0; k < 4 && !d.resting; ++k) step(d, win(0.60, 960.0f, 0.12, 0.0, 0.22), tt += kWin);
        check(d.resting && d.why == gxvk_rest::kWhyCap, "no rest at the title's 960 cap", rule);
        for (int k = 0; k < 6; ++k) step(d, loading_window(), tt += kWin);
        check(d.resting && d.why == gxvk_rest::kWhyCap, "the title's cap rest ended by the loading screen (the premise)", rule);
        int k = 0;
        for (; k < 40 && d.resting; ++k) step(d, openf(0.6, 117.0, 0.97), tt += kWin);
        if (rule) {
            check(!d.resting && k == 2 && d.event == gxvk_rest::kEvGpuNoRest && d.backoff_ns == gxvk_rest::kBackoffFirstNs &&
                      d.allowed_at == tt + gxvk_rest::kBackoffFirstNs,
                  "a title's cap rest carried into a GPU-bound place not woken", k);
            int rested = 0;
            for (int j = 0; j < 240; ++j) {
                step(d, openf(d.resting ? 0.6 : 0.2, 117.0, 0.97), tt += kWin);
                rested += d.resting;
            }
            check(rested == 0, "a rest in the GPU-bound place after the cap's", rested);
        } else {
            check(d.resting, "rule 0 woke the cap's rest in a GPU-bound place (the premise: v0.2.38's)", k);
        }
    }
    {
        State u;  // the limiter still waiting 10% at a 60 cap, the frame at 40 fps (under 85% of it), GPU-bound: the cap's
                  // rule keeps it (its GPU guard: the pool's work buys no frame, and on an APU its CPU time is the GPU's power)
        std::uint64_t tt = 100 * kSec;
        for (int k = 0; k < 4 && !u.resting; ++k) step(u, win(0.30, 60.0f, 0.5, 0.0, 0.6), tt += kWin);
        check(u.resting && u.why == gxvk_rest::kWhyCap, "no rest at the 60 cap", 0);
        gxvk_rest::Window far = win(0.10, 60.0f, 0.5, 0.0, 0.95);
        far.fps = 40.0;
        for (int k = 0; k < 40; ++k) check(step(u, far, tt += kWin) == kStay && u.resting, "a rest at a cap with the limiter waiting woken GPU-bound", k);
        State h;  // a 60 cap holding a GPU-bound frame: the cap's rest goes on
        tt = 100 * kSec;
        for (int j = 0; j < 4 && !h.resting; ++j) step(h, win(0.30, 60.0f, 0.5, 0.0, 0.95), tt += kWin);
        for (int j = 0; j < 100; ++j) check(step(h, win(0.30, 60.0f, 0.5, 0.0, 0.95), tt += kWin) == kStay && h.resting, "a rest at a 60 cap holding a GPU-bound frame woken", j);
    }
    // The game's flips over a window (FlipWindow): the intervals between them, counted and their longest kept; a window
    // closed takes them and starts the next from the last flip; a window with no flip has none (not measured).
    {
        gxvk_rest::FlipWindow f;
        std::uint64_t ft = 100 * kSec;
        const std::uint64_t ms = 1'000'000ull;
        f.flip(ft);  // the first flip: no interval yet
        check(f.frames == 0, "an interval before a second flip", 0);
        const double gaps[] = {8.3, 8.4, 30.0, 8.2, 8.3};
        for (const double g : gaps) f.flip(ft += static_cast<std::uint64_t>(g * ms));
        gxvk_rest::Window w;
        f.take(w);
        check(w.frames == 5 && near(w.top_ms[0], 30.0) && near(w.top_ms[1], 8.4) && near(w.top_ms[2], 8.3) && near(w.top_ms[3], 8.3) &&
                  near(w.top_ms[4], 8.2) && w.top_ms[5] == 0.0f,
              "a window's flips not counted and sorted", 1);
        check(w.late == 1, "a window's late flip (30 ms against a 12.6-ms mean) not counted", w.late);
        check(f.frames == 0 && f.top_ms[0] == 0.0f && f.last_ns == ft, "the flips kept past their window", 2);
        f.flip(ft += 12 * ms);  // the next window's first interval runs from the last flip
        gxvk_rest::Window w2;
        f.take(w2);
        check(w2.frames == 1 && near(w2.top_ms[0], 12.0), "the next window's first interval", 3);
        gxvk_rest::Window w3;
        f.take(w3);
        check(w3.frames == 0 && w3.top_ms[0] == 0.0f, "a window with no flip measured", 4);
        for (int k = 0; k < 200; ++k) f.flip(ft += static_cast<std::uint64_t>((k == 77 ? 40.0 : 8.0 + 0.001 * k) * ms));
        gxvk_rest::Window w4;
        f.take(w4);
        check(w4.frames == 200 && near(w4.top_ms[0], 40.0) && w4.top_ms[1] > w4.top_ms[15] && w4.top_ms[15] > 8.18, "more flips than kept: not the longest", 5);
        check(w4.late == 1, "of 200 flips the late one not counted alone", w4.late);
        // Late against the window's own mean interval, at the factor given: 60 flips at 8.33 ms, two at 11.0 (1.3 times
        // the mean: 10.9) - late at kLate, not at 1.35; more late than kept: kTopFrames of them.
        gxvk_rest::FlipWindow g;
        std::uint64_t gt = 100 * kSec;
        g.flip(gt);
        for (int k = 0; k < 60; ++k) g.flip(gt += static_cast<std::uint64_t>((k == 10 || k == 40 ? 11.0 : 8.333) * ms));
        gxvk_rest::Window g1 = {}, g2 = {};
        gxvk_rest::FlipWindow h = g;
        g.take(g1);
        h.take(g2, 1.35);
        check(g1.late == 2 && g2.late == 0, "late flips against the window's mean at the factor", g1.late * 10 + g2.late);
        for (int k = 0; k < 40; ++k) g.flip(gt += static_cast<std::uint64_t>((k % 2 ? 4.0 : 16.0) * ms));
        gxvk_rest::Window g3;
        g.take(g3);
        check(g3.frames == 40 && g3.late == gxvk_rest::kTopFrames, "more late flips than kept not counted as kTopFrames", g3.late);
        f.flip(ft - 5 * ms);  // a time before the last (no interval)
        gxvk_rest::Window w5;
        f.take(w5);
        check(w5.frames == 0, "an interval from a flip before the last", 6);
    }
    // Frame-time evenness (kEven). The longest frames of windows merged (Tops): the 99th percentile is the
    // ceil(frames / 100)-th longest of them all.
    {
        gxvk_rest::Tops t;
        check(t.p99() < 0, "a 99th percentile with no frames", 0);
        float a[gxvk_rest::kTopFrames] = {9.0f, 8.0f, 7.0f, 1.0f}, b[gxvk_rest::kTopFrames] = {8.5f, 6.0f, 2.0f};
        t.add(a, 4, 1);
        t.add(b, 3, 2);
        check(t.frames == 7 && t.late == 3 && t.ms[0] == 9.0f && t.ms[1] == 8.5f && t.ms[2] == 8.0f && t.ms[3] == 7.0f && t.ms[4] == 6.0f &&
                  t.ms[5] == 2.0f && t.ms[6] == 1.0f && t.ms[7] == 0.0f,
              "the merge of two windows' longest frames", 1);
        check(t.p99() == 9.0, "7 frames' 99th percentile not the longest", 2);
        gxvk_rest::Tops u;
        for (int k = 0; k < 5; ++k) {
            float w[gxvk_rest::kTopFrames] = {};
            for (int j = 0; j < gxvk_rest::kTopFrames; ++j) w[j] = static_cast<float>(100 * (k + 1) - j);  // window k: 100(k+1) down
            u.add(w, 100, 0);
        }
        check(u.frames == 500 && u.p99() == 496.0, "500 frames' 99th percentile not the 5th longest", 3);
        gxvk_rest::Tops v;
        for (int k = 0; k < 18; ++k) {
            float w[gxvk_rest::kTopFrames] = {10.0f};
            v.add(w, 100, 0);
        }
        check(v.p99() < 0, "a 99th percentile past the frames kept", 4);
        // The chance of k or more of `all` late frames in a phase holding `share` of the frames (the binomial tail).
        check(gxvk_rest::detail::late_chance(0, 0, 0.5) == 1.0 && gxvk_rest::detail::late_chance(5, 6, 0.5) == 0.0 &&
                  near(gxvk_rest::detail::late_chance(16, 16, 0.5) * 65536.0, 1.0) &&
                  near(gxvk_rest::detail::late_chance(10, 5, 0.5), 0.623) && near(gxvk_rest::detail::late_chance(7, 7, 2.0 / 3.0), 0.059) &&
                  near(gxvk_rest::detail::late_chance(384, 192, 0.5), 0.52),
              "the late frames' chance", 5);
        // even(): late frames past working's share by kEvenShare and past kEvenChance - uneven; either short of it, even;
        // no frames on either side, evenness off, or rule 0: even.
        struct E {
            int rl, rn, wl, wn;
            bool uneven;
            const char* what;
            int rule = 1;
            double even = gxvk_rest::kEvenChance;
        };
        const E es[] = {{16, 480, 0, 480, true, "16 late of 480 against none (Central Yharnam's 120 cap) even"},
                        {5, 480, 0, 480, true, "5 late of 480 against none (chance 0.031) even"},
                        {4, 480, 0, 480, false, "4 late of 480 against none (chance 0.063) uneven"},
                        {7, 480, 3, 480, false, "7 late against 3 (chance 0.17) uneven"},
                        {8, 1600, 0, 1600, false, "8 late of 1600 against none (0.50%: not past kEvenShare) uneven"},
                        {9, 1600, 0, 1600, true, "9 late of 1600 against none (0.56%, chance 0.002) even"},
                        {6, 960, 0, 480, false, "6 late of 960 against none of 480 (chance 0.088: the rest two thirds of the frames) uneven"},
                        {2, 240, 1, 245, false, "a laptop's 60 cap: 2 late of 240 against 1 uneven"},
                        {16, 480, 0, 0, false, "no working frames measured: uneven"},
                        {16, 480, 0, 480, false, "rule 0 judged evenness", 0},
                        {16, 480, 0, 480, false, "evenness judged with it off", 1, -1.0}};
        int at = 0;
        for (const E& e : es) {
            State s;
            s.rule = e.rule;
            s.even = e.even;
            gxvk_rest::Tops r, k;
            const float none[gxvk_rest::kTopFrames] = {};
            r.add(none, e.rn, e.rl);
            k.add(none, e.wn, e.wl);
            check(gxvk_rest::detail::even(s, r, k) == !e.uneven && s.uneven == e.uneven && s.rest_late == e.rl && s.rest_frames == e.rn &&
                      s.work_late == e.wl && s.work_frames == e.wn,
                  e.what, at);
            ++at;
        }
    }
    // A GPU-bound trial whose rest holds the frame rate but not its evenness (the laptop at Old Yharnam: 117 fps either
    // way, the 99th percentile 13.2 ms resting against 11.0 working: two frames a window late, longer than kLate times the
    // window's mean, against none) - the pool works; as even (11.1 against 11.0: none late) - the rest is kept; evenness
    // off (BBHOST_GXVK_REST_EVEN=0), or rule 0, the frame rate alone.
    {
        struct Case {
            double rest_p99, work_p99;
            double even;
            int rule;
            bool kept;
            const char* what;
            double fps = 117.0;
        };
        const Case cases[] = {{13.2, 11.0, gxvk_rest::kEvenChance, 1, false, "an uneven rest kept (the laptop at Old Yharnam)"},
                              {11.1, 11.0, gxvk_rest::kEvenChance, 1, true, "an even rest not kept"},
                              {11.4, 11.0, gxvk_rest::kEvenChance, 1, false, "a rest whose long frames pass kLate times the mean kept"},
                              {13.2, 11.0, -1.0, 1, true, "evenness judged with it off"},
                              {2.6, 2.3, gxvk_rest::kEvenChance, 1, true, "a fast frame's long frames 25% over its interval late (kLate)", 480.0}};
        int at = 0;
        for (const Case& c : cases) {
            GSim g;
            g.s.even = c.even;
            g.s.rule = c.rule;
            const double fps = c.fps;
            const auto one = [&](double spike) {
                const bool r = g.s.resting;
                return step(g.s, framed(openf(r ? 0.6 : 0.2, fps, 0.97), spike), g.t += kWin);
            };
            for (int k = 0; k < 40 && !g.s.resting; ++k) one(c.work_p99);  // the trial's start
            check(g.s.resting && g.s.phase == gxvk_rest::kGpuRest, "no trial (evenness)", at);
            for (int k = 0; k < kPhaseWindows && g.s.resting; ++k) one(c.rest_p99);
            check(!g.s.resting && g.s.phase == gxvk_rest::kGpuWork, "the trial's rest not over (evenness)", at);
            for (int k = 0; k < kPhaseWindows - 1; ++k) one(c.work_p99);
            const gxvk_rest::Step v = one(c.work_p99);
            if (c.kept) check(v == kRest && g.s.event == gxvk_rest::kEvGpuKept, c.what, at);
            else check(v == kStay && !g.s.resting && g.s.event == gxvk_rest::kEvGpuWorks && g.s.uneven && near(g.s.rest_p99, c.rest_p99) &&
                           near(g.s.work_p99, c.work_p99) && g.s.gpu_allowed_at == g.s.next_at,
                       c.what, at);
            ++at;
        }
        // Rule 0 (v0.2.38's) judges no evenness: an uneven GPU-bound rest goes on.
        GSim z;
        z.s.rule = 0;
        for (int k = 0; k < 4; ++k) step(z.s, framed(openf(0.2, 117.0, 0.97), 11.0), z.t += kWin);
        check(z.s.resting, "rule 0 not resting GPU-bound", 0);
        for (int k = 0; k < 40; ++k) step(z.s, framed(openf(0.6, 117.0, 0.97), 13.2), z.t += kWin);
        check(z.s.resting && !z.s.uneven, "rule 0 judged evenness", 1);
    }
    // A probe whose rest costs the frame nothing but its evenness (the frame rate within 0.5%, the 99th percentile 40%
    // longer: two frames a window late) keeps the pool working; an ask whose work comes more evenly than the rest around it
    // the same.
    {
        Sim m;
        const double fps = 100.0;
        const auto one = [&](double rest_spike, double work_spike) {
            const bool r = m.s.resting;
            return step(m.s, framed(openf(r ? 0.3 : 0.3, fps), r ? rest_spike : work_spike), m.t += kWin);
        };
        for (int k = 0; k < 200 && !m.s.resting; ++k) one(14.0, 10.0);
        check(m.s.resting && m.s.phase == gxvk_rest::kProbeRest, "no probe (evenness)", 0);
        for (int k = 0; k < 2 * (gxvk_rest::kSkip + kPhaseWindows) + 2 && m.s.phase != gxvk_rest::kNoPhase; ++k) one(14.0, 10.0);
        check(!m.s.resting && m.s.event == gxvk_rest::kEvWorks && m.s.uneven && near(m.s.rest_p99, 14.0) && near(m.s.work_p99, 10.0) &&
                  m.s.rest_late == 2 * gxvk_rest::kPhase && m.s.work_late == 0,
              "an uneven probe's rest decided", 1);
        Sim z;  // rule 0: the frame rate alone - the probe rests the pool
        z.s.rule = 0;
        for (int k = 0; k < 200 && !z.s.resting; ++k) step(z.s, framed(openf(0.3, fps), 10.0), z.t += kWin);
        for (int k = 0; k < 2 * (gxvk_rest::kSkip + kPhaseWindows) + 2 && z.s.phase != gxvk_rest::kNoPhase; ++k) {
            const bool r = z.s.resting;
            step(z.s, framed(openf(0.3, fps), r ? 14.0 : 10.0), z.t += kWin);
        }
        check(z.s.resting && z.s.why == gxvk_rest::kWhyJudged && !z.s.uneven, "rule 0's probe judged evenness", 4);
        Sim e;  // the same frames as even: the probe rests the pool
        for (int k = 0; k < 200 && !e.s.resting; ++k) step(e.s, framed(openf(0.3, fps), 10.0), e.t += kWin);
        for (int k = 0; k < 2 * (gxvk_rest::kSkip + kPhaseWindows) + 2 && e.s.phase != gxvk_rest::kNoPhase; ++k)
            step(e.s, framed(openf(0.3, fps), 10.0), e.t += kWin);
        check(e.s.resting && e.s.why == gxvk_rest::kWhyJudged && !e.s.uneven, "an even probe's rest not decided", 2);
        // ... its ask: the work 40% more even than the rest around it - the pool works.
        const std::uint64_t ask_at = e.s.next_at;
        while (e.t + kWin < ask_at) step(e.s, framed(openf(0.3, fps), 10.0), e.t += kWin);
        for (int k = 0; k < 4 * (gxvk_rest::kSkip + kPhaseWindows) && (e.s.resting || e.s.phase != gxvk_rest::kNoPhase); ++k) {
            const bool r = e.s.resting;
            step(e.s, framed(openf(0.3, fps), r ? 14.0 : 10.0), e.t += kWin);
            if (e.s.event == gxvk_rest::kEvWorks || e.s.event == gxvk_rest::kEvRests) break;
        }
        check(!e.s.resting && e.s.event == gxvk_rest::kEvWorks && e.s.uneven, "an uneven ask's rest decided", 3);
    }
    // A rest at a cap whose frames come less evenly than working's at the cap before it (Central Yharnam at a 120 cap:
    // 119.9 fps either way, the 99th percentile 11.4 ms resting against 9.2 - two frames a window late against none): after
    // the switch's windows and kPhase, the pool works, and the next rest at the cap waits the backoff doubled; at a 60 cap
    // as even (16.8 against 16.8) the rest goes on, judged even once - at its second check. With frames measured, no rest
    // at the cap before kPhase working windows at it.
    {
        const auto capped = [](float cap, double spike) {
            gxvk_rest::Window w = win(0.30, cap, 0.6, 0.0, 0.55);
            w.fps = cap;
            return framed(w, spike);
        };
        State a;
        std::uint64_t tt = 100 * kSec;
        for (int k = 0; k < kPhaseWindows && !a.resting; ++k) step(a, capped(120.0f, 9.2), tt += kWin);
        check(a.resting && a.why == gxvk_rest::kWhyCap && a.cap_even_on && a.cap_ref.p99() > 9.1 && a.cap_ref.p99() < 9.3,
              "no rest at the 120 cap, or no reference", 0);
        int k = 0;
        for (; k < kPhaseWindows - 1; ++k) check(step(a, capped(120.0f, 11.4), tt += kWin) == kStay && a.resting, "woken before its phase", k);
        const std::uint64_t backoff = a.backoff_ns;
        check(step(a, capped(120.0f, 11.4), tt += kWin) == kWake && !a.resting && a.event == gxvk_rest::kEvCapUneven && a.uneven &&
                  a.backoff_ns == 2 * backoff && a.allowed_at == tt + a.backoff_ns,
              "an uneven rest at the 120 cap not woken", 1);
        // ... not before the backoff, then again (judged anew).
        for (int j = 0; tt + kWin < a.allowed_at && j < 400; ++j) check(step(a, capped(120.0f, 9.2), tt += kWin) == kStay && !a.resting, "a rest within the backoff", j);
        check(step(a, capped(120.0f, 9.2), tt += kWin) == kRest && a.cap_even_on, "no rest at the cap after the backoff", 2);
        State b;
        tt = 100 * kSec;
        for (int j = 0; j < kPhaseWindows && !b.resting; ++j) step(b, capped(60.0f, 16.8), tt += kWin);
        int evens = 0;
        for (int j = 0; j < 100; ++j) {
            check(step(b, capped(60.0f, 16.8), tt += kWin) == kStay && b.resting, "an even rest at the 60 cap woken", j);
            evens += b.event == gxvk_rest::kEvCapEven;
        }
        check(!b.cap_even_on && !b.uneven && evens == 1, "the 60 cap's rest not judged even once", evens);
        State u;  // working at the cap as unevenly as the rest after it (its last kPhase windows): the rest goes on
        tt = 100 * kSec;
        u.allowed_at = tt + 6 * kSec;
        for (int j = 0; j < 4; ++j) step(u, capped(120.0f, 9.2), tt += kWin);
        for (int j = 0; j < 40 && !u.resting; ++j) step(u, capped(120.0f, 11.4), tt += kWin);
        check(u.resting && u.cap_even_on && u.cap_ref.late == 2 * gxvk_rest::kPhase, "no rest at the cap on its last uneven windows", u.cap_ref.late);
        int ue = 0;
        for (int j = 0; j < kPhaseWindows + gxvk_rest::kPhase + 2; ++j) {
            check(step(u, capped(120.0f, 11.4), tt += kWin) == kStay && u.resting, "a rest at the cap as uneven as working woken", j);
            ue += u.event == gxvk_rest::kEvCapEven;
        }
        check(ue == 1 && !u.uneven, "a rest at the cap as uneven as working not judged even", ue);
        State c;  // the frames measured: no rest at the cap before kPhase working windows at it
        tt = 100 * kSec;
        for (int j = 0; j < gxvk_rest::kPhase - 1; ++j) check(step(c, capped(120.0f, 9.2), tt += kWin) == kStay && !c.resting, "a rest at the cap with no reference", j);
        check(step(c, capped(120.0f, 9.2), tt += kWin) == kRest && c.cap_even_on, "no rest at the cap with its reference", 4);
        State l;  // a loading screen: the next place's windows at its cap are its own reference
        tt = 100 * kSec;
        for (int j = 0; j < 3; ++j) step(l, capped(120.0f, 9.2), tt += kWin);
        check(!l.resting && l.cap_work_n == 3, "three working windows at the cap not kept", 6);
        for (int j = 0; j < 4; ++j) step(l, loading_window(), tt += kWin);
        check(l.cap_work_n == 0, "the reference kept across a loading screen", 7);
        for (int j = 0; j < gxvk_rest::kPhase - 1; ++j) check(step(l, capped(120.0f, 9.2), tt += kWin) == kStay && !l.resting, "a rest at the next place's cap on the last place's reference", j);
        // A rest at a cap carried across a loading screen (the title's menus at the 120 cap, then the world at it): at the
        // next place's first window with flips the pool works (kEvCapCarried, the cap's backoff from its start), and the
        // next rest at the cap there is judged against that place's own working windows (uneven here: woken). A window
        // with no flips waits for the next; with evenness off, or under rule 0, the rest goes on as before. A carried rest
        // woken another way before any flips leaves the next rest at the cap its own: judged at its check, not woken.
        for (const int mode : {0, 1, 2, 3, 4}) {  // 0 judged anew, 1 no flips at first, 2 evenness off, 3 rule 0, 4 woken first
            State m;
            if (mode == 2) m.even = -1;
            if (mode == 3) m.rule = 0;
            std::uint64_t mt = 100 * kSec;
            for (int j = 0; j < kPhaseWindows && !m.resting; ++j) step(m, capped(120.0f, 8.4), mt += kWin);  // the title, even
            check(m.resting && m.why == gxvk_rest::kWhyCap, "no rest at the title's 120 cap", mode);
            for (int j = 0; j < kPhaseWindows + 2; ++j) step(m, capped(120.0f, 8.4), mt += kWin);
            for (int j = 0; j < 6; ++j) step(m, loading_window(), mt += kWin);
            check(m.resting, "the cap's rest ended by the loading screen", mode);
            if (mode == 1) {
                const gxvk_rest::Step v0 = step(m, win(0.30, 120.0f, 0.6, 0.0, 0.55), mt += kWin);
                check(v0 == kStay && m.resting && m.cap_carried, "a carried rest at the cap decided without flips", mode);
            }
            if (mode == 4) {
                for (int j = 0; j < 8 && m.resting; ++j) step(m, win(0.0, 120.0f, 0.6, 0.0, 0.55), mt += kWin);  // the cap lets go
                check(!m.resting, "a carried rest at the cap not woken by the cap letting go", mode);
                int k = 0, carried = 0, evens = 0;
                for (; k < 60 && !m.resting; ++k) step(m, capped(120.0f, 8.4), mt += kWin);
                check(m.resting && m.cap_even_on, "no rest at the cap after the carried one woke, or not to be judged", k);
                for (int j = 0; j < kPhaseWindows + gxvk_rest::kPhase + 2 && m.resting; ++j) {
                    step(m, capped(120.0f, 8.4), mt += kWin);
                    carried += m.event == gxvk_rest::kEvCapCarried;
                    evens += m.event == gxvk_rest::kEvCapEven;
                }
                check(m.resting && carried == 0 && evens == 1, "the next rest at the cap woken as carried, or not judged", carried);
                continue;
            }
            const gxvk_rest::Step v = step(m, capped(120.0f, 11.4), mt += kWin);
            if (mode <= 1) {
                check(v == kWake && m.event == gxvk_rest::kEvCapCarried && m.backoff_ns == gxvk_rest::kBackoffFirstNs &&
                          m.allowed_at == mt + gxvk_rest::kBackoffFirstNs,
                      "a carried rest at the cap not woken at the next place", mode);
                int k = 0;
                for (; k < 40 && !m.resting; ++k) step(m, capped(120.0f, 9.2), mt += kWin);
                check(m.resting && m.cap_even_on, "no rest at the next place's cap, or not to be judged", k);
                int woke = 0;
                for (int j = 0; j < kPhaseWindows + 1 && m.resting; ++j) woke += step(m, capped(120.0f, 11.4), mt += kWin) == kWake;
                check(woke == 1 && m.event == gxvk_rest::kEvCapUneven, "the next place's uneven rest at the cap kept", mode);
            } else {
                check(v == kStay && m.resting && !m.cap_carried, "a carried rest at the cap woken (evenness off or rule 0)", mode);
            }
        }
        State f;  // not measured (frames 0): at the second window as before
        tt = 100 * kSec;
        step(f, win(0.30, 120.0f, 0.6, 0.0, 0.55), tt += kWin);
        check(step(f, win(0.30, 120.0f, 0.6, 0.0, 0.55), tt += kWin) == kRest && !f.cap_even_on, "the frames unmeasured: a rest at the cap later", 5);
        State d;  // off: not judged (its rest waits a backoff here, past kPhase windows at the cap)
        d.even = -1;
        tt = 100 * kSec;
        d.allowed_at = tt + 5 * kSec;
        for (int j = 0; j < kPhaseWindows && !d.resting; ++j) step(d, capped(120.0f, 9.2), tt += kWin);
        check(d.resting && !d.cap_even_on, "the cap's evenness to be judged with it off", 8);
        for (int j = 0; j < 40; ++j) check(step(d, capped(120.0f, 11.4), tt += kWin) == kStay && d.resting, "evenness judged at the cap with it off", j);
        State r0;  // rule 0
        r0.rule = 0;
        tt = 100 * kSec;
        for (int j = 0; j < kPhaseWindows && !r0.resting; ++j) step(r0, capped(120.0f, 9.2), tt += kWin);
        for (int j = 0; j < 40; ++j) check(step(r0, capped(120.0f, 11.4), tt += kWin) == kStay && r0.resting, "rule 0 judged evenness at the cap", j);
    }
    if (g_failures) {
        std::printf("gxvk_rest_test: %d failures\n", g_failures);
        return 1;
    }
    std::printf("gxvk_rest_test: ok\n");
    return 0;
}
