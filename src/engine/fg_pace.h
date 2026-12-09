#pragma once

// Frame generation's pace (engine/frame_rate.cpp), as pure functions the
// frame-rate code and tests/fg_pace_test.cpp share.
//
// AMD's swapchain shows a generated frame half way between two real ones
// (host/framegen.h). While it generates, the real frames are held to half the
// display's refresh rate at most, whatever the cap - Display-Limited, the
// refresh rate itself, among them - so real and generated frames together
// never pass the display: 72 real and 144 shown at 144 Hz, 30 and 60 at 60 Hz
// (cap_s). Not on a loading screen, whose frames run uncapped and where
// nothing is generated, and not where no display says a rate of kLeastHz or
// more (a headless run, RDP's 32 Hz): there the cap paces alone.
//
// A cap the frames do not reach is replaced by a held pace 3% under what they
// manage (Pace), so the limiter - not the GPU's queue - starts each frame:
// checked every 32 frames; with the limiter no longer waiting (the scene got
// heavier, or the pace was tried too fast) it is set again from what the
// frames took, every 8th check it tries 2% faster, and a pace the limiter
// waits on for a tenth of each frame or more comes down 7% a window, to
// what the frames take at most. A held pace is never slower than the game's own 1/30 s and
// goes as soon as the cap is reached again, frames stop being generated or a
// loading screen comes up. A change of the upscaler's settings lets it go and
// skips the next 64 frames (the rebuild's hitch is not a pace to hold), and a
// frame that took longer than kStallNs (a load, a hitch) is not one to pace by.
// A window is judged by its median frame and median wait, not their means: a
// few long frames in it (a streaming hitch of 45 ms among 31 of 16.7) pushed
// the mean past the cap and held a 54 pace the limiter then waited 8 ms a
// frame on, let go a window later - 60 and 54 in turn (Kyo, 2026-12-09).

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace fg_pace {

// The game's own frame: the longest a held pace may be.
constexpr float kThirtieth = 0.0333333351f;
// The slowest display the half-refresh limit believes: below it the cap paces alone.
constexpr float kLeastHz = 48.0f;
// Frames a window of the held pace counts, and those skipped after a change
// of the upscaler's settings.
constexpr std::uint32_t kWindow = 32, kSkipAfterChange = 64;
// How far a held pace comes down a window when the limiter waits on it.
constexpr double kStepDown = 0.93;
// A frame longer than this is a stall, not one to pace by.
constexpr std::uint64_t kStallNs = 200000000ull;

// The real frames' interval the cap asks for: `rate_s`, the rate's (1/fps; 0
// at the game's own 30, which has no target of ours), and while frames are
// generated outside a loading screen at least two refreshes of a display of
// `hz` - which 0, NaN or anything under kLeastHz leaves to the rate.
//
// With V-Sync on (`vsync`) the shown rate must also divide the refresh rate:
// FIFO holds every picture a whole number of refreshes, and 120 shown at
// 180 Hz alternates one refresh and two (5.6 and 11.1 ms, half and half -
// what CapFrameX draws as a saw). The real frames then take the shortest
// interval of 2k refreshes the cap allows: 60 at 180 Hz is 45 real and 90
// shown, 60 at 120 Hz stays 60 and 120, 60 at 144 Hz 36 and 72.
inline float cap_s(float rate_s, bool generating, bool loading, float hz, bool vsync = false) {
    if (!(rate_s > 0.0f)) return 0.0f;  // also NaN
    if (!generating || loading || !(hz >= kLeastHz)) return rate_s;
    if (vsync) {
        const float two = 2.0f / hz;
        // 1% of slack: a 60 cap at a display that says 119.98 Hz is still two refreshes.
        const float k = std::max(1.0f, std::ceil(rate_s / two * 0.99f));
        return k * two;
    }
    return std::max(rate_s, 2.0f / hz);
}

// The limiter's target: the cap's interval, or a held pace longer than it.
inline float target_s(float cap, float held_s) { return cap > 0.0f && held_s > 0.0f ? std::max(cap, held_s) : cap; }

// The held pace's state, the frame-rate code's one (g_fg_pace).
struct Pace {
    float held_s = 0.0f;  // the held real frame interval, 0 when not holding
    float floor_s = 0.0f;  // the interval the frames last took with the limiter not holding them: a step down stops there
    std::uint32_t n = 0;  // this window's frames
    std::uint32_t windows = 0;
    std::uint32_t skip = 0;  // frames still to let pass after a change
    float intervals[kWindow] = {}, waits[kWindow] = {}, works[kWindow] = {};  // this window's frames (works: less the wait), for its medians
    std::uint64_t last_ns = 0;
    std::uint64_t settings_key = 0;  // the upscaler's settings the pace was learned under
};

// What one frame's note did, for the log.
struct Step {
    enum Kind : std::uint8_t {
        None,
        LetGo,          // pacing stopped (no generation, a loading screen, no cap): `before` let go
        LetGoSettings,  // the upscaler's settings changed: `before` let go
        Window,         // a window ended: `before` -> held_s, from interval_s and wait_s
    };
    Kind kind = None;
    bool window_start = false;      // this frame began a window (from window_from_ns)
    std::uint64_t window_from_ns = 0;
    float before = 0.0f;
    double interval_s = 0.0, wait_s = 0.0;  // the window's medians
};

// The frame just paced, at `now_ns` with the limiter's wait `wait_ns` in it,
// under `cap` (cap_s). `pacing`: the pace is on, frames are generated, no
// loading screen is up and there is a cap. `settings_key`: the upscaler's
// settings now. `headroom`: the held interval over the one the frames manage.
inline Step note(Pace& p, std::uint64_t now_ns, std::uint64_t wait_ns, float cap, bool pacing, std::uint64_t settings_key,
                 double headroom) {
    Step s;
    const std::uint64_t was = p.last_ns;
    p.last_ns = now_ns;
    if (!pacing || !(cap > 0.0f)) {
        if (p.held_s > 0.0f) {
            s.kind = Step::LetGo;
            s.before = p.held_s;
        }
        p.held_s = 0.0f;
        p.floor_s = 0.0f;
        p.n = 0;
        return s;
    }
    if (!was || now_ns < was || now_ns - was > kStallNs) return s;
    if (settings_key != p.settings_key) {
        if (p.settings_key && p.held_s > 0.0f) {
            s.kind = Step::LetGoSettings;
            s.before = p.held_s;
        }
        p.settings_key = settings_key;
        p.held_s = 0.0f;
        p.floor_s = 0.0f;
        p.n = 0;
        p.skip = kSkipAfterChange;
    }
    if (p.skip) {
        --p.skip;
        return s;
    }
    if (p.n == 0) {
        s.window_start = true;
        s.window_from_ns = was;
    }
    p.intervals[p.n] = static_cast<float>(static_cast<double>(now_ns - was) * 1e-9);
    p.waits[p.n] = static_cast<float>(static_cast<double>(wait_ns) * 1e-9);
    p.works[p.n] = std::max(0.0f, p.intervals[p.n] - p.waits[p.n]);
    if (++p.n < kWindow) return s;
    std::nth_element(p.intervals, p.intervals + kWindow / 2, p.intervals + kWindow);
    std::nth_element(p.waits, p.waits + kWindow / 2, p.waits + kWindow);
    std::nth_element(p.works, p.works + kWindow / 2, p.works + kWindow);
    const double interval = p.intervals[kWindow / 2], wait = p.waits[kWindow / 2], work = p.works[kWindow / 2];
    p.n = 0;
    ++p.windows;
    s.kind = Step::Window;
    s.before = p.held_s;
    s.interval_s = interval;
    s.wait_s = wait;
    if (p.held_s <= 0.0f) {
        // Not holding: only a cap the frames do not reach is replaced.
        if (interval > cap * 1.05) {
            p.held_s = static_cast<float>(interval * headroom);
            p.floor_s = static_cast<float>(interval);
        }
    } else if (wait < interval * 0.02) {
        p.held_s = static_cast<float>(interval * headroom);  // the limiter no longer holds them: as fast as they go, the pace follows
        p.floor_s = static_cast<float>(interval);
    } else if (wait > interval * 0.10) {
        // The limiter waits a tenth of each frame or more: the main thread
        // has room, but the GPU may not (its wait is not in `work`) - the
        // pace comes down 7% a window, not at once to what the main thread
        // takes: at a 90 cap the GPU managed 75-80, and the jump to the cap
        // swung the pace 74, 90, 79, 90 (Kyo's machine, 2026-12-09).
        // Not under the interval the frames took when last unheld (floor_s),
        // which only the probe below lowers.
        p.held_s = static_cast<float>(std::max({work * headroom, static_cast<double>(p.held_s) * kStepDown, static_cast<double>(cap),
                                                static_cast<double>(p.floor_s) * headroom}));
        if (p.windows % 8 == 0) {
            p.held_s *= 0.98f;
            p.floor_s *= 0.98f;
        }
    } else if (p.windows % 8 == 0) {
        p.held_s *= 0.98f;  // a little faster now and then: the scene may have got lighter
        p.floor_s *= 0.98f;
    }
    if (!(p.held_s >= 0.0f)) p.held_s = 0.0f;  // NaN
    p.held_s = std::min(p.held_s, kThirtieth);
    if (p.held_s > 0.0f && p.held_s <= cap * 1.01f) p.held_s = p.floor_s = 0.0f;  // the cap is reached again: the cap paces
    return s;
}

}  // namespace fg_pace
