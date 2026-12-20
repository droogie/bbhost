#pragma once
// The display lock (host/window.cpp; BBHOST_DISPLAY_LOCK=0 turns it off): the
// flip clock on the screen's own refreshes where the compositor reports them.
//
// Why. Under gamescope (a Steam Deck in Game Mode) the display mode SDL reads
// is Xwayland's generated one - 89.89 Hz for a 90 Hz panel - so the flip
// clock ran 1,240 ppm slow, and the presents sat on a grid of their own (the
// PresentPacer's, at the limiter's interval). Each walked through the
// compositor's latch every 6-10 s: for 4-70 frames at a time, sometimes for
// hundreds, a frame missed its refresh and the next made one early - frames
// shown 4, 2, 4, 2 refreshes at 30 (3, 1, 3, 1 at 45). Measured on the Deck's
// screen (Game Mode, 12-19): 16-390 such frames a minute at 30 in every build
// from v0.2.35 to v0.2.38, with the frame cap's grid on or off.
//
// How. Where the compositor gives a refresh cycle and the times it showed our
// presents (VK_GOOGLE_display_timing: gamescope's WSI layer):
//   - the flip clock runs at the screen's rate: the refreshes' own period,
//     fitted on the times the compositor showed our frames (PeriodFit), the
//     compositor's cycle until the fit holds;
//   - where the frame cap is that rate over 2, 3 or 4 (30 or 45 on 90 Hz, 30
//     on 60 Hz; frame_refreshes), each frame is presented as it comes with the
//     time of its slot - n refreshes after the last frame's, on the
//     compositor's grid (host/present_target.h) - and the compositor holds it
//     there: every frame n refreshes after the one before, whatever its own
//     timing within the slot;
//   - the flip clock's phase follows the frames' lead to their slots
//     (LeadSteer): where the game waits for its flips, moving the ticks moves
//     its frames, so they come a small margin before their slots - no later
//     (a late frame is an uneven interval) and no earlier than needed (the
//     wait is latency);
//   - the presents' own pacer (the PresentPacer) stands aside, and so does
//     the frame cap's grid (whole ticks apart already).
// Elsewhere - no VK_GOOGLE_display_timing (other compositors, Windows), a
// refresh cycle the display mode does not back (gamescope's placeholder, a
// frame limit set in Steam), a cap that is no whole number of refreshes
// (60 on 90 Hz), uncapped, frame generation - nothing changes.
//
// Pure: host/window.cpp feeds it on the presenting thread; the flip clock
// (hle/video.cpp) takes the steer's ticks. tests/display_lock_test.cpp runs it
// against a model of the game, the flip clock and the compositor.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <vector>

#ifdef DISPLAY_LOCK_MUTANTS
extern int g_display_lock_mutant;
#define DISPLAY_LOCK_MUTANT(n) (g_display_lock_mutant == (n))
#else
#define DISPLAY_LOCK_MUTANT(n) false
#endif

namespace display_lock {

// Whether the compositor's refresh cycle `cycle_ns` is the display's: within
// 1% of the display mode's rate `mode_hz` (0: the mode says nothing - the
// cycle is taken). gamescope's layer answers 16.67 ms before the compositor
// has said anything, and a frame limit set in Steam gives the limit's cycle.
inline bool cycle_backed(std::int64_t cycle_ns, double mode_hz) {
    if (cycle_ns <= 0) return false;
    if (mode_hz <= 0.0) return true;
    const double mode_ns = 1e9 / mode_hz;
    return std::fabs(static_cast<double>(cycle_ns) - mode_ns) <= 0.01 * mode_ns;
}

// The refreshes one frame takes where the lock holds frames to slots: the
// frame cap `cap` is the rate of `period_ns` over 2, 3 or 4 (within 4%); 0
// elsewhere (no cap, one refresh a frame, or no whole number).
inline int frame_refreshes(std::int64_t period_ns, int cap) {
    if (period_ns <= 0 || cap <= 0) return 0;
    const double rate = 1e9 / static_cast<double>(period_ns);
    for (int n = 2; n <= 4; ++n) {
        const double want = rate / n;
        if (std::fabs(static_cast<double>(cap) - want) <= 0.04 * want) return DISPLAY_LOCK_MUTANT(1) ? 1 : n;
    }
    return 0;
}

// The screen's refresh period from the times the compositor showed frames at:
// over the last `kWindow` intervals between shown frames, each counted as the
// whole number of refreshes nearest it at the compositor's cycle, the period
// is their total time over their total refreshes. An interval more than 1 ms
// off a whole number of refreshes (a time read late, a pause) is left out.
class PeriodFit {
public:
    static constexpr int kWindow = 600;
    static constexpr int kLeast = 90;

    void reset(std::int64_t cycle_ns) {
        cycle_ = cycle_ns;
        last_ = 0;
        iv_.clear();
        sum_ns_ = 0;
        sum_k_ = 0;
    }
    std::int64_t cycle() const { return cycle_; }

    // The compositor showed a frame at `shown_ns` (rising; 0 or one not after
    // the last: ignored).
    void add(std::int64_t shown_ns) {
        if (cycle_ <= 0 || shown_ns <= 0) return;
        if (last_ && shown_ns > last_) {
            const std::int64_t dt = shown_ns - last_;
            const std::int64_t k = (dt + cycle_ / 2) / cycle_;
            if (k >= 1 && k <= 8 && std::llabs(dt - k * cycle_) <= 1000000) {
                iv_.push_back({dt, k});
                sum_ns_ += dt;
                sum_k_ += k;
                if (static_cast<int>(iv_.size()) > kWindow) {
                    sum_ns_ -= iv_.front().first;
                    sum_k_ -= iv_.front().second;
                    iv_.pop_front();
                }
            }
        }
        if (shown_ns > last_) last_ = shown_ns;
    }
    bool valid() const { return static_cast<int>(iv_.size()) >= kLeast && sum_k_ > 0; }
    // The fitted period, the compositor's cycle until there is one (and when
    // the fit strays more than 0.5% from it: something else is going on).
    std::int64_t period() const {
        if (!valid() || DISPLAY_LOCK_MUTANT(2)) return cycle_;
        const std::int64_t p = sum_ns_ / sum_k_;
        return std::llabs(p - cycle_) * 200 > cycle_ ? cycle_ : p;
    }

private:
    std::int64_t cycle_ = 0, last_ = 0;
    std::deque<std::pair<std::int64_t, std::int64_t>> iv_;
    std::int64_t sum_ns_ = 0, sum_k_ = 0;
};

// The flip clock's phase from the frames' lead to their slots: each frame's
// lead is the time from its present to its slot; over each `kEvery` frames
// the steer takes their low quantile (the 4th least of 64: what the frames
// that come latest leave) and asks the flip clock for half its distance from
// `target_ns` - later ticks where the frames come earlier than they need
// (their wait is latency), earlier ones where the margin wears thin. The
// clock takes it at most `kSlewNs` a tick (taken), so the game never sees a
// tick move by more than that - 0.2 ms, inside the ticks' own wake-up spread.
// Each window's ask replaces what is left of the last one: the window
// measured what the ticks moved so far, and adding the asks up overshot - the
// frames' lead swung 4 to 15 ms in the model.
//
// A frame presented too late for its slot (the presenting thread held up a
// frame - on the Deck its acquire waited ~32 ms for the compositor every few
// seconds - while the game's flips stayed on time) goes to the first refresh
// it can make and the slots go on from there, so the frames behind it, on
// time, each wait a whole frame more: their lead jumped 5 -> 38 ms at 30, and
// the 64-frame windows at 20 us a tick took 20-28 s to work it off - 13-21 ms
// more from the pad to the screen than v0.2.38 on the Deck's screen. So after
// such a frame the steer measures the next `kQuick` frames alone (quick())
// and asks for all of their least lead's distance from the target: on time
// behind a held-up present, they say a frame, and the clock moves it in under
// two seconds; come late themselves (the game's frames now come later), they
// say nothing, and nothing moves.
class LeadSteer {
public:
    static constexpr int kEvery = 64;
    static constexpr std::int64_t kSlewNs = 200000;
    static constexpr std::int64_t kMostNs = 8000000;        // the most one window asks for
    static constexpr int kQuick = 8;                        // the frames measured after one presented too late
    static constexpr std::int64_t kQuickMostNs = 50000000;  // the most that asks for (a frame at 20 fps)
    // The margin the compositor's late frames add to the target: a frame it
    // showed after its slot, presented with the target's lead or more, had a
    // lead shorter than its own GPU work after the present (the Nightmare of
    // Mensis at 30, every place at 45 on the Deck: late at 10-14 ms of lead),
    // so each adds kLateStepNs, up to kMarginMostNs; a window of kEvery frames
    // with none late gives back kMarginBackNs, and it starts again when a
    // loading screen goes. (Counting every late frame, the first load's 27 put
    // the margin at its cap and play gave back 1 ms in 10 s.)
    static constexpr std::int64_t kLateStepNs = 2000000;
    static constexpr std::int64_t kMarginBackNs = 250000;
    static constexpr std::int64_t kMarginMostNs = 20000000;

    explicit LeadSteer(std::int64_t target_ns = 5000000) : target_(target_ns) {}
    // The lead the steer holds the frames' low quantile at: the target and the late frames' margin.
    std::int64_t target() const { return target_ + margin_; }
    std::int64_t margin() const { return margin_; }
    void clear_margin() {
        margin_ = 0;
        late_seen_ = false;
    }
    // `n` frames the compositor showed after their slots.
    void late(int n) {
        if (n <= 0 || DISPLAY_LOCK_MUTANT(7)) return;
        margin_ = std::min(margin_ + n * kLateStepNs, kMarginMostNs);
        late_seen_ = true;
    }

    // A frame presented `lead_ns` before its slot. True once a window is
    // full: ask() is then what the flip clock should still move by (ns, later
    // positive), in place of what was left of the last ask.
    bool add(std::int64_t lead_ns) {
        win_.push_back(lead_ns);
        if (quick_) {
            if (static_cast<int>(win_.size()) < kQuick) return false;
            low_ = *std::min_element(win_.begin(), win_.end());
            win_.clear();
            quick_ = false;
            ask_ = DISPLAY_LOCK_MUTANT(3) ? 0 : std::clamp(low_ - target(), -kQuickMostNs, kQuickMostNs);
            if (DISPLAY_LOCK_MUTANT(4)) ask_ = -ask_;
            return true;
        }
        if (static_cast<int>(win_.size()) < kEvery) return false;
        std::vector<std::int64_t> v(win_.begin(), win_.end());
        win_.clear();
        std::nth_element(v.begin(), v.begin() + 3, v.end());
        low_ = v[3];
        if (!late_seen_) margin_ = std::max<std::int64_t>(0, margin_ - kMarginBackNs);
        late_seen_ = false;
        ask_ = DISPLAY_LOCK_MUTANT(3) ? 0 : std::clamp((low_ - target()) / 2, -kMostNs, kMostNs);
        if (DISPLAY_LOCK_MUTANT(4)) ask_ = -ask_;
        return true;
    }
    std::int64_t ask() const { return ask_; }
    std::int64_t low() const { return low_; }
    void reset() {
        win_.clear();
        low_ = 0;
        ask_ = 0;
        quick_ = false;
        margin_ = 0;
        late_seen_ = false;
    }
    // A frame was presented too late for its slot (not added): the next
    // kQuick frames make a window of their own.
    void quick() {
        if (DISPLAY_LOCK_MUTANT(6)) return;
        win_.clear();
        quick_ = true;
    }

    // What one tick takes of `pending` (later positive): at most kSlewNs.
    static std::int64_t taken(std::int64_t pending) {
        if (DISPLAY_LOCK_MUTANT(5)) return pending;
        return std::clamp(pending, -kSlewNs, kSlewNs);
    }

private:
    std::int64_t target_;
    std::vector<std::int64_t> win_;
    std::int64_t low_ = 0, ask_ = 0;
    bool quick_ = false;
    std::int64_t margin_ = 0;  // the late frames' margin over target_
    bool late_seen_ = false;   // a late frame since the last window
};

}  // namespace display_lock
