#pragma once
// The frame's slot on the compositor's own refreshes (host/window.cpp, "The
// frame's slot"; BBHOST_PRESENT_TARGET=0 turns it off).
//
// Why. Where the cadence holds frames to slots (hle/present_cadence.h,
// BBHOST_FLIP_CADENCE=1), each frame waited on our side until its slot's tick
// and was presented then - its copy queued on the GPU behind whatever the
// command processor had queued since: with frames queued ahead (the frame
// bound, BBHOST_CP_FRAME_BACKLOG=2) and one GPU queue (a Steam Deck), behind
// the next frame's work, which held the copy past its refresh. And the ticks
// are the flip clock's, not the screen's refreshes: a slot sat at whatever
// phase of the refresh the clock had.
//
// How. Where the compositor takes a time for a present (VK_GOOGLE_display_
// timing's desiredPresentTime; gamescope holds a finished frame while that
// time is past the refresh it is composing for), a frame is presented as soon
// as the command processor hands it over - its copy right behind its own
// work - with the time of its slot, and the compositor shows it there:
//   - the slots are refreshes of the compositor's grid: a refresh it showed
//     a frame at (the past presentation times' actualPresentTime) and its
//     refresh cycle;
//   - a frame's slot is n refreshes after the last frame's (n = the refresh
//     rate over the frame cap: 3 at 30 on 90 Hz), the slot moved onto the
//     grid as it stands now, or - when that is too soon for a frame presented
//     now (`lead`) - the first refresh it can make (the frame came late; the
//     slots go on from there). The first frame, and the first after they
//     stopped or n changed, anchors them at the first refresh it can make;
//   - the time asked for is half a period before the slot: the compositor
//     shows the frame at the first refresh at or after it, so an error of up
//     to half a period in our grid still lands on the slot;
//   - a frame the compositor showed after its slot (its GPU work ended too
//     late) is late: the slots stay where they are - one late frame is one
//     uneven interval, not a cadence moved for good - unless `late_run`
//     frames in a row were late (lateness piling up: the frames now take
//     longer). Then the slots move by as much as the last one was late, and
//     the frames already presented on the old slots do not count again.
//
// Pure: host/window.cpp feeds it on the presenting thread; tests/
// present_target_test.cpp runs it against a model of the compositor.
#include <algorithm>
#include <cstdint>

#ifdef PRESENT_TARGET_MUTANTS
extern int g_present_target_mutant;
#define PRESENT_TARGET_MUTANT(n) (g_present_target_mutant == (n))
#else
#define PRESENT_TARGET_MUTANT(n) false
#endif

namespace present_target {

// gamescope composes each refresh at its vblank wakeup, before the refresh: a frame must be done by then to be shown
// at it. Its present margin at the vblank pass is that lead - 2.00 ms p50 on a Steam Deck OLED in Game Mode (11-17).
constexpr std::int64_t kCompositorLatchNs = 2000000;

struct Tuning {
    std::int64_t lead_ns = 3000000;  // a frame presented now makes no refresh sooner than this after it (its copy, the compositor's latch)
    int late_run = 3;                // late this many frames in a row: the slots move
};

enum class Shown {
    kOnSlot,  // at its slot (or before: shown no later than half a period after it)
    kLate,    // after its slot; the slots stay
    kMoved,   // after its slot, the `late_run`th in a row: the slots moved by its lateness
};

class Chooser {
public:
    explicit Chooser(const Tuning& t = Tuning{}) : t_(t) {}

    // The compositor's refreshes: one at `vblank_ns`, one every `period_ns`.
    void grid(std::int64_t vblank_ns, std::int64_t period_ns) {
        a_ = vblank_ns;
        p_ = period_ns;
    }
    bool has_grid() const { return p_ > 0; }
    std::int64_t period() const { return p_; }

    // The first refresh at or after `t`.
    std::int64_t refresh_at_or_after(std::int64_t t) const {
        if (PRESENT_TARGET_MUTANT(2)) return t;
        const std::int64_t d = t - a_;
        std::int64_t k = d / p_;
        if (k * p_ < d) ++k;  // the ceiling, for either sign
        return a_ + k * p_;
    }
    // The refresh nearest `t`.
    std::int64_t refresh_nearest(std::int64_t t) const { return refresh_at_or_after(t - p_ / 2); }

    // The slots start again: the next frame anchors them.
    void restart() {
        anchored_ = false;
        late_ = 0;
    }
    bool anchored() const { return anchored_; }

    // Frame `id` (rising) presented at `now_ns`, shown every `n` refreshes:
    // its slot, a refresh of the grid.
    std::int64_t choose(std::uint64_t id, std::int64_t now_ns, int n) {
        const std::int64_t earliest = refresh_at_or_after(now_ns + t_.lead_ns);
        std::int64_t slot = earliest;
        late_present_ = false;
        if (!anchored_ || n != n_) {
            anchored_ = true;
            n_ = n;
            late_ = 0;
            counts_from_ = id;
        } else {
            const std::int64_t next = refresh_nearest(last_ + static_cast<std::int64_t>(n) * p_);
            slot = PRESENT_TARGET_MUTANT(1) ? next : std::max(next, earliest);
            late_present_ = slot > next;
        }
        last_ = slot;
        last_id_ = id;
        return slot;
    }

    // The time the compositor is asked to show the frame of `slot` at.
    std::int64_t desired(std::int64_t slot) const { return PRESENT_TARGET_MUTANT(6) ? slot : slot - p_ / 2; }

    // The compositor showed frame `id` (its slot `slot_ns`) at `actual_ns`.
    Shown shown(std::uint64_t id, std::int64_t slot_ns, std::int64_t actual_ns) {
        const bool late = actual_ns > slot_ns + p_ / 2;
        // Frames presented on slots that moved since do not count.
        const bool counts = id >= counts_from_ || PRESENT_TARGET_MUTANT(5);
        if (!late) {
            if (counts) late_ = 0;
            return Shown::kOnSlot;
        }
        if (!counts) return Shown::kLate;
        ++late_;
        if (PRESENT_TARGET_MUTANT(4) || (late_ < t_.late_run && !PRESENT_TARGET_MUTANT(3))) return Shown::kLate;
        // Lateness piles up: the slots move by its lateness, in whole refreshes.
        const std::int64_t by = refresh_nearest(actual_ns) - refresh_nearest(slot_ns);
        last_ += by;
        counts_from_ = last_id_ + 1;
        late_ = 0;
        ++moves_;
        return Shown::kMoved;
    }

    std::uint64_t moves() const { return moves_; }
    // The last frame chosen was presented too late for its slot: it went to
    // the first refresh it could make, and the slots go on from there.
    bool late_present() const { return late_present_; }

private:
    Tuning t_;
    std::int64_t a_ = 0, p_ = 0;
    bool anchored_ = false;
    int n_ = 0;
    std::int64_t last_ = 0;          // the last frame's slot
    std::uint64_t last_id_ = 0;
    std::uint64_t counts_from_ = 0;  // the first frame chosen on the slots as they are
    int late_ = 0;                   // late frames in a row
    std::uint64_t moves_ = 0;
    bool late_present_ = false;
};

}  // namespace present_target
