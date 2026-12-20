// The frame's slot on the compositor's refreshes (host/present_target.h)
// against a model of the compositor: refreshes every P (90.0021 Hz), a frame
// presented with a time is held while that time is past the refresh being
// composed and shown at the first refresh at or after it once its GPU work
// has ended 1.5 ms before that refresh; of two frames ready for one refresh
// the newer is shown. The chooser's grid is the last refresh a frame was
// shown at, with the compositor's refresh cycle (11.1111 ms: 23 ppm off the
// screen's); each frame's display time reaches it at the next present after
// it (as the presenting thread asks for them). The game hands a frame over
// every 3 x 11.1111 ms (30 on the flip clock), its GPU work ending some time
// after. The first frame anchors the slots at the first refresh a frame
// handed over then can make (3 ms on); its GPU work takes longer, so the first
// three frames are late and the slots move once - from then on, checked:
//   - steady frames, ready 10 ms after they are handed over: every frame on
//     its slot, three refreshes apart;
//   - the grid 0.4 ms off the screen's phase: every frame on its slot (the
//     time asked for is half a period before the slot);
//   - one frame's GPU work 25 ms longer: that frame late, the slots kept (one
//     4-refresh and one 2-refresh interval, no move);
//   - the GPU work a refresh longer for good from frame 300: the slots move
//     once, after three late frames, and every frame after that is on its slot
//     - also with the display times coming back 75 ms late (frames presented
//     on the old slots meanwhile are late too, and do not move them again);
//   - a frame handed over after its slot could be made: shown at the first
//     refresh it can make, not late, and the slots go on from there;
//   - two frames handed over 1 ms apart (bunched): both shown, three
//     refreshes apart.
// Then each mistake the header can be made to make (PRESENT_TARGET_MUTANT)
// must fail a check: the slot not kept at the first refresh a frame can make,
// slots off the grid, the slots moved at the first late frame, never moved,
// frames presented on the old slots counted again, the time asked for at the
// slot itself.
#define PRESENT_TARGET_MUTANTS
#include "host/present_target.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

int g_present_target_mutant = 0;

namespace {

int g_failed = 0;

void check(bool ok, const std::string& run, const char* what) {
    if (ok) return;
    ++g_failed;
    if (!g_present_target_mutant) std::printf("FAIL: %s: %s\n", run.c_str(), what);
}

struct Scenario {
    double real_period = 1e9 / 90.0021;  // the screen's refresh
    double real_phase = 0.0;             // a refresh at this time
    std::int64_t cycle_ns = 11111111;    // the compositor's refresh cycle (the chooser's period)
    double grid_offset = 0.0;            // the chooser's grid this far from the screen's (its first refresh)
    int n = 3;
    int frames = 900;
    double gpu_ns = 10e6;             // the frame's GPU work ends this long after it is handed over
    int long_frame = -1;              // this frame's GPU work 25 ms longer
    int longer_from = -1;             // from this frame on, the GPU work a refresh longer
    int late_frame = -1;              // this frame handed over 30 ms late (and the next ones as before)
    int bunched = -1;                 // this frame handed over 1 ms after the one before
    double feedback_ns = 0.0;         // a frame's display time reaches the chooser this long after it
};

struct Outcome {
    std::vector<double> shown;  // per frame: when it was shown (-1: never)
    std::vector<int> late;      // per frame: the chooser called it late (1) or moved the slots (2)
    std::uint64_t moves = 0;
    std::uint64_t moves_at_start = 0;  // by frame kStart
};
constexpr int kStart = 10;  // the slots settled: the first frames' lateness moved them once

Outcome run(const Scenario& s) {
    present_target::Chooser c;
    const double latch = 1.5e6;
    const auto real_at_or_after = [&](double t) {
        const double k = std::ceil((t - s.real_phase) / s.real_period - 1e-12);
        return s.real_phase + k * s.real_period;
    };
    // The chooser's grid starts at a refresh the compositor showed a frame at, possibly off by grid_offset.
    c.grid(static_cast<std::int64_t>(s.real_phase + 10 * s.real_period + s.grid_offset), s.cycle_ns);
    Outcome o;
    o.shown.assign(s.frames, -1.0);
    o.late.assign(s.frames, 0);
    struct Pending {
        int i;
        std::int64_t slot;
        double shown;
    };
    std::deque<Pending> fed;  // frames shown, their times not yet given back
    std::vector<std::int64_t> slots(s.frames, 0);
    std::vector<double> ready(s.frames, 0.0), desired(s.frames, 0.0), handed(s.frames, 0.0);
    const double frame = static_cast<double>(s.cycle_ns) * s.n;
    double t0 = s.real_phase + 20 * s.real_period + 2.3e6;
    double last_shown = -1e18;
    int last_shown_i = -1;
    for (int i = 0; i < s.frames; ++i) {
        double at = t0 + i * frame + std::sin(i * 0.7) * 0.8e6;  // a little jitter
        if (s.late_frame >= 0 && i == s.late_frame) at += 30e6;
        if (s.bunched >= 0 && i == s.bunched) at = handed[i - 1] + 1e6;
        handed[i] = at;
        double g = s.gpu_ns;
        if (i == s.long_frame) g += 25e6;
        if (s.longer_from >= 0 && i >= s.longer_from) g += s.real_period;
        ready[i] = at + g;
        // The display times of frames shown by now go back to the chooser (the grid from the last one).
        while (!fed.empty() && fed.front().shown + s.feedback_ns <= at) {
            const Pending f = fed.front();
            fed.pop_front();
            const present_target::Shown how = c.shown(static_cast<std::uint64_t>(f.i) + 1, f.slot, static_cast<std::int64_t>(f.shown));
            o.late[f.i] = how == present_target::Shown::kOnSlot ? 0 : how == present_target::Shown::kLate ? 1 : 2;
            c.grid(static_cast<std::int64_t>(f.shown + s.grid_offset), s.cycle_ns);
        }
        if (i == kStart) o.moves_at_start = c.moves();
        slots[i] = c.choose(static_cast<std::uint64_t>(i) + 1, static_cast<std::int64_t>(at), s.n);
        desired[i] = static_cast<double>(c.desired(slots[i]));
        // The compositor: the first refresh at or after the time asked for, with the GPU work ended 1.5 ms before it.
        double v = real_at_or_after(std::max(desired[i], ready[i] + latch));
        if (v <= last_shown) {
            // A refresh the frame before is shown at: the newer one takes its place there.
            if (v == last_shown && last_shown_i >= 0) {
                o.shown[last_shown_i] = -1.0;
                for (auto it = fed.begin(); it != fed.end(); ++it) {
                    if (it->i == last_shown_i) {
                        fed.erase(it);
                        break;
                    }
                }
            }
            v = std::max(v, last_shown);
        }
        o.shown[i] = v;
        last_shown = v;
        last_shown_i = i;
        fed.push_back({i, slots[i], v});
    }
    o.moves = c.moves();
    return o;
}

// The intervals between frames shown, in refreshes, from frame `from` on.
std::vector<int> intervals(const Outcome& o, double period, int from) {
    std::vector<int> v;
    double prev = -1.0;
    for (int i = from; i < static_cast<int>(o.shown.size()); ++i) {
        if (o.shown[i] < 0.0) continue;
        if (prev >= 0.0) v.push_back(static_cast<int>(std::lround((o.shown[i] - prev) / period)));
        prev = o.shown[i];
    }
    return v;
}

int count(const std::vector<int>& v, int x) {
    int n = 0;
    for (int e : v) n += e == x;
    return n;
}

int lates(const Outcome& o, int from, int to) {
    int n = 0;
    for (int i = from; i < to && i < static_cast<int>(o.late.size()); ++i) n += o.late[i] != 0;
    return n;
}

void say(const std::string& name, const Outcome& o, const Scenario& s) {
    if (g_present_target_mutant) return;
    const std::vector<int> iv = intervals(o, s.real_period, kStart);
    std::printf("  %-62s 2:%d 3:%d 4:%d other:%d, late %d, moves %llu (from frame %d; at the start: late %d, moves %llu)\n", name.c_str(),
                count(iv, 2), count(iv, 3), count(iv, 4), static_cast<int>(iv.size()) - count(iv, 2) - count(iv, 3) - count(iv, 4),
                lates(o, kStart, s.frames), static_cast<unsigned long long>(o.moves - o.moves_at_start), kStart, lates(o, 0, kStart),
                static_cast<unsigned long long>(o.moves_at_start));
}

void all_cases() {
    {
        Scenario s;
        const Outcome o = run(s);
        say("steady, ready 10 ms after the hand-over", o, s);
        const std::vector<int> iv = intervals(o, s.real_period, kStart);
        check(count(iv, 3) == static_cast<int>(iv.size()), "steady", "an interval other than three refreshes");
        check(lates(o, kStart, s.frames) == 0 && o.moves == o.moves_at_start, "steady", "a frame late or the slots moved");
    }
    {
        Scenario s;
        s.grid_offset = 0.4e6;
        const Outcome o = run(s);
        say("the grid 0.4 ms after the screen's refreshes", o, s);
        const std::vector<int> iv = intervals(o, s.real_period, kStart);
        check(count(iv, 3) == static_cast<int>(iv.size()), "grid +0.4 ms", "an interval other than three refreshes");
        check(lates(o, kStart, s.frames) == 0, "grid +0.4 ms", "a frame late");
        Scenario e = s;
        e.grid_offset = -0.4e6;
        const Outcome oe = run(e);
        say("the grid 0.4 ms before the screen's refreshes", oe, e);
        check(lates(oe, kStart, e.frames) == 0, "grid -0.4 ms", "a frame late");
    }
    {
        Scenario s;
        s.long_frame = 400;
        const Outcome o = run(s);
        say("frame 400's GPU work 25 ms longer", o, s);
        const std::vector<int> iv = intervals(o, s.real_period, kStart);
        check(lates(o, kStart, s.frames) == 1 && o.late[400] == 1, "one long frame", "not exactly that frame late");
        check(o.moves == o.moves_at_start, "one long frame", "the slots moved for one late frame");
        check(count(iv, 3) == static_cast<int>(iv.size()) - 2, "one long frame", "more than its two uneven intervals");
    }
    {
        Scenario s;
        s.longer_from = 300;
        const Outcome o = run(s);
        say("the GPU work a refresh longer for good from frame 300", o, s);
        check(o.moves == o.moves_at_start + 1, "longer for good", "the slots did not move exactly once");
        check(lates(o, 300, 310) >= 3 && lates(o, 300, 310) <= 5, "longer for good", "not 3-5 late frames before the slots moved");
        check(lates(o, 310, s.frames) == 0, "longer for good", "frames late after the slots moved");
        const std::vector<int> iv = intervals(o, s.real_period, 310);
        check(count(iv, 3) == static_cast<int>(iv.size()), "longer for good", "an interval other than three refreshes after the move");
        // The display times a frame later: the frames already presented on the old slots are late too, and do not move them again.
        Scenario d = s;
        d.feedback_ns = 75e6;
        const Outcome od = run(d);
        say("the same, the display times back 75 ms after", od, d);
        check(od.moves == od.moves_at_start + 1, "longer for good, times back late", "the slots did not move exactly once");
        check(lates(od, 310, d.frames) == 0, "longer for good, times back late", "frames late after the slots moved");
    }
    {
        Scenario s;
        s.late_frame = 500;
        const Outcome o = run(s);
        say("frame 500 handed over 30 ms late", o, s);
        check(lates(o, kStart, s.frames) == 0, "handed over late", "a frame late (its slot not the first refresh it can make)");
        check(o.moves == o.moves_at_start, "handed over late", "the slots moved");
        const std::vector<int> iv = intervals(o, s.real_period, 501);
        check(count(iv, 3) == static_cast<int>(iv.size()), "handed over late", "the slots did not go on from that frame");
    }
    {
        Scenario s;
        s.bunched = 600;
        const Outcome o = run(s);
        say("frame 600 handed over 1 ms after frame 599", o, s);
        check(o.shown[599] >= 0.0 && o.shown[600] >= 0.0, "bunched", "a bunched frame not shown");
        check(o.shown[599] >= 0.0 && o.shown[600] >= 0.0 && std::lround((o.shown[600] - o.shown[599]) / s.real_period) == 3, "bunched",
              "the bunched frames not three refreshes apart");
        check(lates(o, kStart, s.frames) == 0, "bunched", "a frame late");
    }
}

}  // namespace

int main() {
    all_cases();
    int failed = g_failed;
    static const char* const kMistakes[6] = {"the slot not kept at the first refresh a frame can make", "slots off the grid",
                                             "the slots moved at the first late frame", "the slots never moved",
                                             "frames presented on the old slots counted again", "the time asked for at the slot itself"};
    for (int m = 1; m <= 6; ++m) {
        g_failed = 0;
        g_present_target_mutant = m;
        all_cases();
        g_present_target_mutant = 0;
        if (g_failed == 0) {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistakes[m - 1]);
            ++failed;
        } else {
            std::printf("mistake %d (%s) caught: %d checks failed\n", m, kMistakes[m - 1], g_failed);
        }
    }
    std::printf(failed ? "present_target_test: %d failed\n" : "present_target_test: ok\n", failed);
    return failed ? 1 : 0;
}
