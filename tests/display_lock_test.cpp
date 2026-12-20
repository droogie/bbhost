// The display lock (host/display_lock.h with host/present_target.h's slots)
// against a model of a Steam Deck OLED in Game Mode, as measured on its
// screen (12-19):
//   - the screen refreshes at 90.002 Hz; gamescope composes a refresh 2 ms
//     before it (its latch): a frame presented later waits for the next one;
//     one presented with a time is held until the first refresh at or after
//     that time; one new frame a refresh, in order (FIFO);
//   - the flip clock ticks at the display mode's 89.888 Hz (Xwayland's
//     generated mode for a 90 Hz panel) - or, under the lock, at the period
//     fitted on the times the compositor showed the frames, read every 60
//     ticks as hle/video.cpp's clock reads host_window_refresh_hz() - each
//     tick up to 0.3 ms late;
//   - the frame cap completes a flip on the first tick at least the cap's
//     least gap (1/cap - 1/120 s) after the last; today the stamp is the
//     cap grid's due time (v0.2.38's BBHOST_FLIP_CAP_GRID), under the lock
//     the tick's own;
//   - the game waits for its flips: each completion lets a frame go, which
//     is presented D later (20 ms +- 1.5 ms, the frame's own work);
//   - the compositor's shown times come back to the presenting thread a
//     frame or two later, as the past presentation timings do.
// Checked, over 10 minutes a case:
//   - the model reproduces the Deck's beat today: at 30 and at 45, frames a
//     refresh early and late in turn, in bands every few seconds;
//   - with the lock: every frame shown its 3 (2) refreshes after the one
//     before - no off-slot frame after the first second - also with the
//     frames' work growing 6 ms or shrinking 10 ms over two minutes, and
//     with the compositor's cycle 20 ppm off the screen's; the frames' lead
//     to their slots held near the steer's 5 ms (no more wait than needed);
//   - with the presenting thread held up 31 ms every 5 s (the frame behind
//     it right after): one uneven interval each, no band, and the frames'
//     lead back near the target within a couple of seconds (their mean lead
//     within 10 ms of a run without);
//   - the flip clock's ticks never move by more than 0.2 ms at once;
//   - the period fit within 3 ppm of the screen's; where the lock runs
//     (frame_refreshes) and which cycles it takes (cycle_backed).
// Then each mistake display_lock.h can be made to make (DISPLAY_LOCK_MUTANT)
// must fail a check.
#define DISPLAY_LOCK_MUTANTS
#define PRESENT_TARGET_MUTANTS
#include "host/display_lock.h"
#include "host/present_target.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <string>
#include <vector>

int g_display_lock_mutant = 0;
int g_present_target_mutant = 0;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        if (!g_display_lock_mutant) std::printf("FAIL: %s\n", what.c_str());
    }
}

struct Result {
    double off_min = 0;     // shown intervals not the main one, a minute (after the first second)
    double bands_min = 0;   // runs of 3+ such within 1.5 s, a minute
    double ticks_max_jump_us = 0;  // the largest move of a tick against the clock's period
    double late = 0;
    double low_ms = 0;             // the steer's last low quantile of the frames' lead (their margin at the latest)
    double lead_mean_ms = 0;       // the frames' mean lead to their slots after the first 30 s (their wait: latency)
    double margin_ms = 0;          // the late frames' margin at the end
};

struct Case {
    int cap = 30;
    bool lock = false;
    double screen_hz = 90.002;
    double mode_hz = 89.888;
    std::int64_t cycle_ns = 11110617;  // gamescope's refresh cycle (90.004 Hz: 20 ppm off the screen's)
    double work_ms = 20.0, jitter_ms = 1.5, ramp_ms = 0.0;  // the frame's work, its spread, and how much it grows over 2 min
    double secs = 600;
    // The presenting thread held up (its acquire waiting on the compositor, as the Deck showed every few seconds):
    // every `hitch_every_s` a frame's present `hitch_ms` late, the next one right behind it - the game's own flips
    // on time throughout.
    double hitch_every_s = 0.0, hitch_ms = 31.0;
    // The GPU work a frame still has after its present (its copy behind the game's own work, a GPU-bound place): the
    // frame is ready for the compositor this long after the present, uniform in [tail_lo, tail_hi] ms.
    double tail_lo_ms = 0.0, tail_hi_ms = 0.0;
};

Result run(const Case& c) {
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double vp = 1e9 / c.screen_hz;            // the screen's refresh
    const double phase0 = 3.3e6;                    // its first vblank
    const std::int64_t latch = present_target::kCompositorLatchNs;
    display_lock::PeriodFit fit;
    fit.reset(c.cycle_ns);
    display_lock::LeadSteer steer;
    present_target::Chooser chooser;
    std::int64_t pending = 0;
    double period = c.lock ? static_cast<double>(c.cycle_ns) : 1e9 / c.mode_hz;
    const int cap_gap_ns = (1000000 / c.cap - 1000000 / 120) * 1000;
    const std::int64_t cap_period = static_cast<std::int64_t>(1000000 / c.cap) * 1000;
    double next = 1e6;
    std::int64_t stamp = 0;
    std::uint64_t vlast = 0;  // the last refresh a frame was shown at (index)
    std::deque<std::pair<std::int64_t, std::int64_t>> to_report;  // (shown, id) not yet back
    struct Pending {
        std::uint32_t id;
        std::int64_t slot;
        bool full_lead;  // presented with the steer's target lead or more (window.cpp's Sent::full_lead)
    };
    std::deque<Pending> sent;
    std::vector<std::int64_t> shown;
    std::uint32_t id = 0;
    double max_jump = 0;
    Result r;
    std::uint64_t ticks = 0;
    double last_tick = 0;
    double next_hitch = c.hitch_every_s > 0 ? c.hitch_every_s * 1e9 : 0.0, last_present = 0.0;
    double lead_sum = 0;
    std::uint64_t lead_n = 0;
    const int n_want = static_cast<int>(std::lround(c.screen_hz / c.cap));
    while (next < c.secs * 1e9) {
        // The flip clock: its period re-read every 60 ticks, the steer's part each tick.
        if (c.lock && ticks % 60 == 0) {
            const std::int64_t p = fit.period();
            if (p > 0) period = static_cast<double>(p);
        }
        double step = period;
        if (c.lock) {
            const std::int64_t take = display_lock::LeadSteer::taken(pending);
            pending -= take;
            step += static_cast<double>(take);
        }
        next += step;
        ++ticks;
        if (ticks > 1) max_jump = std::max(max_jump, std::fabs((next - last_tick) - period) / 1e3);
        last_tick = next;
        const double now = next + u(rng) * 0.3e6;  // the tick's wake-up lateness
        const auto now_ns = static_cast<std::int64_t>(now);
        // The cap.
        if (stamp && now_ns - stamp < cap_gap_ns) continue;
        const std::int64_t due = stamp + cap_period;
        stamp = (!c.lock && stamp && now_ns - due < cap_period) ? due : now_ns;
        // The frame this completion lets go, presented after its work.
        const double ramp = c.ramp_ms * std::min(1.0, now / 120e9);
        double present = now + (c.work_ms + ramp + (u(rng) * 2 - 1) * c.jitter_ms) * 1e6;
        if (c.hitch_every_s > 0 && present >= next_hitch) {
            present += c.hitch_ms * 1e6;
            next_hitch += c.hitch_every_s * 1e9;
        }
        present = std::max(present, last_present + 1.5e6);  // one presenting thread: a present right behind a held-up one
        last_present = present;
        const auto present_ns = static_cast<std::int64_t>(present);
        // The shown times that are back by now (the compositor showed them before this present).
        while (!to_report.empty() && to_report.front().first + static_cast<std::int64_t>(vp) < present_ns) {
            const auto [t, pid] = to_report.front();
            to_report.pop_front();
            fit.add(t);
            chooser.grid(t, fit.period());
            while (!sent.empty() && sent.front().id < pid) sent.pop_front();
            if (!sent.empty() && sent.front().id == pid) {
                if (chooser.shown(pid, sent.front().slot, t) != present_target::Shown::kOnSlot) {
                    r.late += 1;
                    if (c.lock) steer.late(sent.front().full_lead ? 1 : 0);
                }
                sent.pop_front();
            }
        }
        ++id;
        std::int64_t desired = 0;
        if (c.lock && fit.cycle() > 0) {
            const int n = display_lock::frame_refreshes(fit.period(), c.cap);
            if (n && chooser.has_grid()) {
                const std::int64_t slot = chooser.choose(id, present_ns, n);
                desired = chooser.desired(slot);
                sent.push_back({id, slot, slot - present_ns >= steer.target() - 1000000});
                if (chooser.late_present()) {
                    steer.quick();
                } else if (steer.add(slot - present_ns)) {
                    pending = steer.ask();
                }
                if (present > 30e9) lead_sum += static_cast<double>(slot - present_ns), ++lead_n;
            }
        }
        // The compositor: the first refresh it can make (the frame ready its GPU tail after the present), held to the
        // asked time, one new frame a refresh.
        const double ready = present + (c.tail_lo_ms + u(rng) * (c.tail_hi_ms - c.tail_lo_ms)) * 1e6;
        const double earliest = std::max(ready + static_cast<double>(latch), static_cast<double>(desired));
        auto k = static_cast<std::uint64_t>(std::ceil((earliest - phase0) / vp));
        if (k <= vlast) k = vlast + 1;
        vlast = k;
        const auto shown_ns = static_cast<std::int64_t>(phase0 + static_cast<double>(k) * vp);
        shown.push_back(shown_ns);
        to_report.push_back({shown_ns, id});
    }
    // The intervals after the first second.
    std::vector<std::pair<double, int>> off;
    double span = 0;
    for (std::size_t i = 1; i < shown.size(); ++i) {
        if (shown[i] < 1e9) continue;
        const int iv = static_cast<int>(std::lround(static_cast<double>(shown[i] - shown[i - 1]) / vp));
        if (iv != n_want) off.push_back({static_cast<double>(shown[i]) / 1e9, iv});
        span = static_cast<double>(shown[i]) / 1e9 - 1.0;
    }
    int bands = 0;
    for (std::size_t i = 0; i < off.size();) {
        std::size_t j = i;
        while (j + 1 < off.size() && off[j + 1].first - off[j].first <= 1.5) ++j;
        if (j - i + 1 >= 3) ++bands;
        i = j + 1;
    }
    r.off_min = span > 0 ? static_cast<double>(off.size()) / span * 60 : 0;
    r.bands_min = span > 0 ? bands / span * 60 : 0;
    r.ticks_max_jump_us = max_jump;
    r.low_ms = static_cast<double>(steer.low()) / 1e6;
    r.lead_mean_ms = lead_n ? lead_sum / static_cast<double>(lead_n) / 1e6 : 0;
    r.margin_ms = static_cast<double>(steer.margin()) / 1e6;
    return r;
}

void checks() {
    // Today's path reproduces the beat (the model is right before it judges the lock).
    for (int cap : {30, 45}) {
        Case c;
        c.cap = cap;
        const Result r = run(c);
        if (!g_display_lock_mutant) std::printf("today  cap %d: off-slot %.1f/min, bands %.1f/min\n", cap, r.off_min, r.bands_min);
        check(r.off_min > 5 && r.bands_min > 1, "today's path beats at " + std::to_string(cap));
    }
    // The lock: no off-slot frame, no band; ticks never jump.
    for (int cap : {30, 45}) {
        for (double ramp : {0.0, 6.0, -10.0}) {
            Case c;
            c.cap = cap;
            c.lock = true;
            c.ramp_ms = ramp;
            const Result r = run(c);
            if (!g_display_lock_mutant)
                std::printf("lock   cap %d ramp %+.0f ms: off-slot %.2f/min, bands %.2f/min, late %.0f, tick jump %.1f us, lead (low) %.2f ms\n", cap,
                            ramp, r.off_min, r.bands_min, r.late, r.ticks_max_jump_us, r.low_ms);
            check(r.off_min < 0.5, "the lock keeps every frame on its slot at " + std::to_string(cap) + (ramp > 0 ? " (work growing)" : ""));
            check(r.bands_min == 0, "no band under the lock at " + std::to_string(cap));
            check(r.ticks_max_jump_us <= display_lock::LeadSteer::kSlewNs / 1e3 + 0.5, "the ticks move at most kSlewNs at once");
            // The steer holds the frames' margin at its target: no more latency than it needs.
            check(std::fabs(r.low_ms - 5.0) <= 1.5, "the frames' lead held near 5 ms (" + std::to_string(r.low_ms) + ") at " + std::to_string(cap));
        }
    }
    // The presenting thread held up a frame every 5 s (each such frame one uneven interval): the frames behind it, on
    // time, wait no whole frame more for long - their mean lead stays within 10 ms of an unhindered run's (the first
    // version's 64-frame windows at 20 us a tick: 35 ms at 30 and at 45, the Deck's 13-21 ms more from the pad to the screen).
    for (int cap : {30, 45}) {
        Case c;
        c.cap = cap;
        c.lock = true;
        const Result calm = run(c);
        c.hitch_every_s = 5.0;
        const Result r = run(c);
        if (!g_display_lock_mutant)
            std::printf("lock   cap %d, a present held up 31 ms every 5 s: off-slot %.2f/min, bands %.2f/min, lead mean %.2f ms (%.2f without)\n",
                        cap, r.off_min, r.bands_min, r.lead_mean_ms, calm.lead_mean_ms);
        check(r.off_min <= 12.5 && r.bands_min == 0, "one uneven interval a held-up present at " + std::to_string(cap));
        check(r.lead_mean_ms <= calm.lead_mean_ms + 10.0,
              "the frames' lead back soon after a held-up present at " + std::to_string(cap) + " (" + std::to_string(r.lead_mean_ms) + " ms)");
        check(r.ticks_max_jump_us <= display_lock::LeadSteer::kSlewNs / 1e3 + 0.5, "the ticks move at most kSlewNs at once (held-up presents)");
        // Frames late behind a held-up present had no full lead: they add no margin (counted, the Deck's first load put
        // the margin at its cap).
        check(r.margin_ms <= 2.0, "no margin from held-up presents at " + std::to_string(cap) + " (" + std::to_string(r.margin_ms) + " ms)");
    }
    // A GPU-bound place: each frame ready 6-14 ms after its present (the Deck's Nightmare of Mensis at 30, every
    // place at 45: late at 10-14 ms of lead). The late frames' margin grows until they are rare, and no band; and
    // where the tail is short (0-3 ms) the margin goes back to nothing - no lead the frames do not need.
    for (int cap : {30, 45}) {
        Case c;
        c.cap = cap;
        c.lock = true;
        c.tail_lo_ms = 6.0;
        c.tail_hi_ms = 14.0;
        const Result r = run(c);
        Case l = c;
        l.tail_lo_ms = 0.0;
        l.tail_hi_ms = 3.0;
        const Result rl = run(l);
        if (!g_display_lock_mutant)
            std::printf("lock   cap %d, GPU tail 6-14 ms: off-slot %.2f/min, bands %.2f/min, late %.0f, margin %.2f ms, lead mean %.2f ms; "
                        "tail 0-3 ms: off-slot %.2f/min, margin %.2f ms, lead mean %.2f ms\n",
                        cap, r.off_min, r.bands_min, r.late, r.margin_ms, r.lead_mean_ms, rl.off_min, rl.margin_ms, rl.lead_mean_ms);
        // Each late frame is two uneven intervals (a long one and the next frame back on its slot); the margin settles
        // where one comes about every eight windows (kLateStepNs up a late frame, kMarginBackNs back a window without):
        // at most twice that, and its first seconds' late frames can make a band.
        const double windows_min = 60.0 * cap / display_lock::LeadSteer::kEvery;
        const double settled = 2.0 * windows_min * display_lock::LeadSteer::kMarginBackNs / display_lock::LeadSteer::kLateStepNs;
        check(r.off_min <= 2.0 * settled && r.bands_min <= 2.0, "late frames rare where the GPU work outlasts the present at " +
                                                                  std::to_string(cap) + " (" + std::to_string(r.off_min) + "/min)");
        check(rl.off_min <= 6.0 && rl.margin_ms <= 4.0 && rl.lead_mean_ms <= 9.0,
              "little margin where the tail is short at " + std::to_string(cap) + " (" + std::to_string(rl.margin_ms) + " ms)");
    }
    // The period fit: within 3 ppm of the screen's from its shown times (vblank times, 20 us of jitter).
    {
        display_lock::PeriodFit f;
        f.reset(11110617);
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<double> u(-0.02e6, 0.02e6);
        const double vp = 1e9 / 90.002;
        for (int i = 0; i < 1200; ++i) f.add(static_cast<std::int64_t>(1e9 + i * 3 * vp + u(rng)));
        const double ppm = (static_cast<double>(f.period()) - vp) / vp * 1e6;
        check(f.valid() && std::fabs(ppm) < 3.0, "the period fit within 3 ppm (" + std::to_string(ppm) + ")");
        display_lock::PeriodFit g;
        g.reset(11110617);
        check(g.period() == 11110617 && !g.valid(), "the compositor's cycle until the fit holds");
    }
    // Where the lock runs and which cycles it takes.
    check(display_lock::frame_refreshes(11110617, 30) == 3, "30 on 90 Hz: 3 refreshes");
    check(display_lock::frame_refreshes(11110617, 45) == 2, "45 on 90 Hz: 2 refreshes");
    check(display_lock::frame_refreshes(11110617, 60) == 0, "60 on 90 Hz: no slots (1.5 refreshes)");
    check(display_lock::frame_refreshes(11110617, 40) == 0, "40 on 90 Hz: no slots");
    check(display_lock::frame_refreshes(16666667, 30) == 2, "30 on 60 Hz: 2 refreshes");
    check(display_lock::frame_refreshes(16666667, 60) == 0, "60 on 60 Hz: no slots");
    check(display_lock::frame_refreshes(11110617, 0) == 0, "uncapped: no slots");
    check(display_lock::cycle_backed(11110617, 89.888), "gamescope's 90 Hz cycle against Xwayland's 89.888 Hz mode");
    check(!display_lock::cycle_backed(16666666, 89.888), "the layer's own 16.67 ms is not the display's");
    check(!display_lock::cycle_backed(33333333, 89.888), "a Steam frame limit's cycle is not the display's");
}

}  // namespace

int main() {
    checks();
    const int real = g_failures;
    std::printf("%s: %d failure(s)\n", real ? "FAILED" : "ok", real);
    int caught = 0;
    for (int m = 1; m <= 7; ++m) {
        g_display_lock_mutant = m;
        g_failures = 0;
        checks();
        std::printf("mutant %d: %s (%d failing checks)\n", m, g_failures ? "caught" : "NOT CAUGHT", g_failures);
        caught += g_failures ? 1 : 0;
    }
    g_display_lock_mutant = 0;
    std::printf("%d of 7 mutants caught\n", caught);
    return real || caught != 7 ? 1 : 0;
}
