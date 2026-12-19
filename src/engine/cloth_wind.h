#pragma once

// The cloth's wind above 30 fps: its gusts held for a thirtieth of a second.
//
// Three functions give the hunter's coat, the enemies' rags and the hair their
// wind - sub_14522f0 and sub_1452af0, called from the cloth's wind action
// (sub_1451fa0), and sub_1453b90, the point winds' - and each starts the same
// way: it seeds a random generator from the wind's clock,
//
//     seed = (int)(fmodf(t, 1000.0f) * 1000.0f)      (0x1452356, 0x1452b77, 0x1453db9)
//
// the clock's milliseconds, and draws the gust's strength and direction from
// it. A new clock value is a new seed, and a new seed is a new, unrelated
// gust. The clock moves at the game's pace in steps of 1/60 s (measured at
// Central Yharnam: 1.000 a game second, values 1/60 apart), two steps a frame
// at 30, so at 30 - the game as it was made - a gust lasts a frame, 33 ms,
// thirty of them a second. Above 30 it is sixty a second: a gust a frame at
// 60, and above 60 a gust on whichever frame the clock's step falls in, one
// frame long or two at 115 fps (measured there: 60 and 61 seeds a second from
// 113 to 118 frames). The cloth is pushed by twice the gusts it was authored
// against, each half as long and of uneven length, and it shivers where at 30
// it sways (Kyo, 2026-12-19: "the cloth jitter and move constantly while
// playing uncapped").
//
// Here the time the seed is made from is held: each of the three calls of
// fmodf goes through a hook that gives it the clock as it stood when the
// current thirtieth of a second of game time began, so a gust lasts 1/30 s of
// game time at every frame rate - the force the cloth was authored against -
// and the solver integrates it in as many steps as there are frames (measured
// at 110 fps: 31 seeds a second at each site, from 60). The clock itself is
// untouched (the sway of grass and trees reads it too), and so is everything
// at 30, where a frame is a tick.
//
// sub_1453b90's time is not the clock but the winds' average of the clock
// times a rate of theirs (sub_1451fa0, 0x1452148: some 300 a game second at
// Central Yharnam), so how far it moves in a tick is worked out from what it
// is of the clock (reach_of).
//
// The rule is pure and shared with tests/cloth_wind_test.cpp.
//
// BBHOST_CLOTH_WIND=0: the game's own, a new gust each 1/60 s.
// BBHOST_CLOTH_WIND_TRACE=1: a line a game second with each site's calls, how
// many were held, the seeds made and the times seen.

#include <cmath>
#include <cstdint>

#ifdef CLOTH_WIND_MUTANTS
extern int g_cloth_wind_mutant;
#define CLOTH_WIND_MUTANT(n) (g_cloth_wind_mutant == (n))
#else
#define CLOTH_WIND_MUTANT(n) false
#endif

namespace cloth_wind {

constexpr double kTicksASecond = 30.0;  // the rate the gusts were authored at: one a frame at 30
// The furthest a wind clock moves in a tick: the clocks of sub_14522f0 and
// sub_1452af0 run at the game's pace, so a thirtieth of a second, with room.
constexpr float kReach = 0.04f;

// Whether a frame of `step` game seconds is one to hold in: one as long as
// the game's own, or longer, is a tick by itself and is passed through.
inline bool held_frame(float step) { return step > 0.0f && step < 1.0f / 31.0f; }

// The tick a game time of `seconds` is in.
inline std::uint64_t tick_of(double seconds) { return static_cast<std::uint64_t>(std::floor(std::fmax(seconds, 0.0) * kTicksASecond)); }

// A wind clock held by tick. The clocks are few (one a wind, and the winds of
// a place share theirs), so a small table of the clocks seen this tick does:
// a call's clock `t` is held as the first value seen this tick that it
// follows from - one within `reach` seconds below it, the furthest a clock
// can have moved since the tick began. A clock that follows from none starts
// a hold of its own.
struct Holds {
    static constexpr int kMost = 16;
    std::uint64_t tick = ~0ull;
    int n = 0;
    float held[kMost] = {};

    // The time to seed from for a call at `t` in `tick`. `reach`: how far a
    // clock moves in a tick at most (its step a frame, times the frames a
    // tick can hold, with room).
    float hold(std::uint64_t now, float t, float reach) {
        if (now != tick && !CLOTH_WIND_MUTANT(1)) {  // mutant 1: the first gust for good
            tick = now;
            n = 0;
        }
        for (int k = 0; k < n; ++k) {
            if (t >= held[k] && t - held[k] <= reach) return CLOTH_WIND_MUTANT(2) ? t : held[k];  // mutant 2: nothing held
        }
        if (n < kMost) held[n++] = t;
        return t;
    }
};

// The seed the game makes of a clock (0x145235b: fmodf's result times 1000, truncated).
inline std::int32_t seed_of(float t) { return static_cast<std::int32_t>(std::fmod(t, 1000.0f) * 1000.0f); }

// How far a call's value moves in a tick: `reach` for a clock, and for a value
// that is a clock times a rate (`scaled`: the point winds' seed time) `reach`
// times what the value is of the clock - at least `reach`, and 0 (no hold)
// while no clock has been seen to compare it with.
inline float reach_of(float reach, bool scaled, float t, float clock) {
    if (!scaled || CLOTH_WIND_MUTANT(3)) return reach;  // mutant 3: the point winds' time taken for a clock
    if (!(clock > 1.0f) || !(t > 0.0f)) return 0.0f;
    const float rate = t / clock;
    return rate > 1.0f ? reach * rate : reach;
}

}  // namespace cloth_wind

struct ElfImage;

// The three hooks, at any frame rate (they pass the clock through at 30).
// False, and nothing changed, when a site's bytes are not the game's.
bool cloth_wind_install(ElfImage* image);
// Once a frame on the main thread, before the frame runs, with its step in
// game seconds (engine/frame_rate.cpp's each_frame).
void cloth_wind_frame(float step);
