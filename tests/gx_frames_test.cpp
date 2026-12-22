// The number of the frame a GX call belongs to (hle/gx_frames.h), by a model
// of the game's threads and GX's two counters: the main loop records a frame
// while the render thread plays the one before, each play ends in the flip,
// the submissions wait in a bounded queue and the command processor walks
// them. Whatever order the threads run in, a draw's number is the command
// processor's own at the draw's place - with the play held for room, which is
// where the flips so far are one short (checked too: the model has the case),
// without the render thread, and across the change from one to the other
// (and, by hand, back: a path of GX's the game never takes).
#include "hle/gx_frames.h"

#include <cstdio>
#include <deque>
#include <random>
#include <vector>

namespace {

int g_failures = 0;
#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("%s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                \
        }                                                                \
    } while (0)

struct Counts {
    int draws = 0, wrong = 0;      // of the main loop's draws, those whose number is not the command processor's there
    int own = 0, own_wrong = 0;    // the render thread's own
    int by_flips = 0;              // the main loop's that the flips so far would have numbered wrong
};

// `queued_from`: the frame from which the device has its two threads (0: from the start; past the last: never).
// `cp_weight`, `main_weight`: how often each thread's step is picked, of 10 (the render thread takes the rest).
Counts run(unsigned seed, int queued_from, int cp_weight, int main_weight) {
    constexpr int kFrames = 300, kDraws = 6, kJobs = 3, kRoom = 10;
    std::mt19937 rng(seed);
    gx_frames::Numbers numbers;
    const char main_thread = 0, render_thread = 0;
    // GX's device.
    bool queued = false;
    std::uint64_t recorded = 0, played = 0;
    // A submission: its draws' numbers, and at its end the flip's callback.
    struct Draw {
        std::uint32_t number, by_flips;
        bool own;
    };
    struct Job {
        std::vector<Draw> draws;
        bool flip = false;
        std::uint32_t next = 0;
    };
    std::deque<Job> jobs;
    std::uint32_t flips = 0;
    Counts n;
    // The command processor: the frame it is in, by GX's numbers and by the flips it has recorded.
    std::uint32_t cp = 0, cp_flips = 0;
    bool any = false;
    const auto walk = [&] {
        if (jobs.empty()) return;
        const Job j = std::move(jobs.front());
        jobs.pop_front();
        for (const Draw& d : j.draws) {
            if (!any) continue;  // (before the first flip the command processor has no number yet)
            if (d.own) {
                ++n.own;
                n.own_wrong += d.number != cp;
            } else {
                ++n.draws;
                n.wrong += d.number != cp;
                n.by_flips += d.by_flips != cp_flips;
            }
        }
        if (j.flip) {
            cp = j.next;
            ++cp_flips;
            any = true;
        }
    };
    // The render thread's play of a frame handed over: its number set, its submissions (the frame's lists, one with a draw
    // of its own), its number counted on, the flip. One submission a step, none while there is no room.
    struct Play {
        bool on = false;
        std::uint64_t number = 0;
        std::vector<Draw> draws;
        int step = 0;
    } play;
    const auto play_step = [&](const void* self) {
        if (!play.on || jobs.size() >= static_cast<std::size_t>(kRoom)) return;
        Job j;
        if (play.step < kJobs) {
            const std::size_t per = play.draws.size() / kJobs;
            for (std::size_t d = play.step * per; d < (play.step + 1) * per; ++d) j.draws.push_back(play.draws[d]);
            if (play.step == 1) j.draws.push_back({numbers.at_call(self, recorded), 0, true});
            ++play.step;
        } else {
            if (queued) {
                played = play.number;  // sub_2594410
                ++played;              // sub_2599a40
            } else {
                ++played;
            }
            j.flip = true;
            j.next = numbers.flipped(self, queued, recorded, played);
            ++flips;
            if (!queued) played = recorded;
            play.on = false;
        }
        jobs.push_back(std::move(j));
    };
    std::vector<Draw> frame;
    int drawn = -1;  // -1: the frame's begin next
    for (int f = 0; f < kFrames;) {
        const int pick = static_cast<int>(rng() % 10);
        if (pick < cp_weight) {
            walk();
        } else if (pick < cp_weight + main_weight) {
            if (drawn < 0) {
                queued = f >= queued_from;
                ++recorded;
                frame.clear();
                drawn = 0;
            } else if (drawn < kDraws) {
                frame.push_back({numbers.at_call(&main_thread, recorded), flips, false});
                ++drawn;
            } else if (!play.on) {  // the frame's end waits for the play before
                play = {true, recorded, frame, 0};
                if (!queued) {
                    while (play.on) {
                        play_step(&main_thread);
                        walk();
                    }
                }
                drawn = -1;
                ++f;
            }
        } else if (queued) {
            play_step(&render_thread);
        }
    }
    while (play.on || !jobs.empty()) {
        play_step(queued ? &render_thread : &main_thread);
        walk();
    }
    return n;
}

}  // namespace

int main() {
    int held = 0;
    for (unsigned seed = 1; seed <= 40; ++seed) {
        for (const int queued_from : {0, 5, 1000}) {
            for (const auto& [cp_weight, main_weight] : {std::pair{4, 3}, std::pair{1, 5}, std::pair{1, 1}, std::pair{7, 2}}) {
                const Counts n = run(seed, queued_from, cp_weight, main_weight);
                CHECK(n.draws > 1500);
                CHECK(n.wrong == 0);
                CHECK(n.own > 250);
                // The render thread's first draws after a change to it, before its first flip, may be numbered as the main
                // loop's: a frame's, no more.
                CHECK(n.own_wrong <= 1);
                if (queued_from == 0 && cp_weight == 1) held += n.by_flips;
                if (queued_from == 1000) CHECK(n.by_flips == 0);  // one thread: the flips so far say it
            }
        }
    }
    CHECK(held > 1000);  // the model has the case at all
    // From the queued mode back to the direct one: the render thread's mark goes with the queued mode.
    gx_frames::Numbers back;
    const char thread = 0;
    back.flipped(&thread, true, 10, 9);
    back.flipped(&thread, false, 11, 9);  // the frame after: 12
    CHECK(back.at_call(&thread, 13) == 13);
    if (g_failures) {
        std::printf("gx_frames_test: %d failures\n", g_failures);
        return 1;
    }
    std::printf("gx_frames_test: ok (%d draws the flips so far number wrong)\n", held);
    return 0;
}
