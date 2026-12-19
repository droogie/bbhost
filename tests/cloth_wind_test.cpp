// The cloth's gusts above 30 fps (engine/cloth_wind.h): the seeds a game
// second and how long each lasts at 45, 60, 90, 120, 144, 240 and uncapped's
// uneven frames, against the game's thirty a second at 30 - for the wind's
// clock (1/60 s steps at the game's pace, as measured) and for the point
// winds' time (the clock times a rate); 30 itself passed through; clocks apart
// kept apart; and each mutant caught.
#define CLOTH_WIND_MUTANTS
int g_cloth_wind_mutant = 0;
#include "engine/cloth_wind.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

int g_fail = 0;
bool g_quiet = false;
void check(bool ok, const char* what) {
    if (!ok) {
        ++g_fail;
        if (!g_quiet) std::printf("FAIL: %s\n", what);
    }
}

std::uint32_t g_rng = 0x1452356u;
double uniform(double lo, double hi) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return lo + (hi - lo) * ((g_rng >> 8) / double(1u << 24));
}

constexpr float kRate = 300.0f;  // the point winds' time over the clock's at Central Yharnam
constexpr int kCallsAFrame = 15; // a cloth object a call, as measured (1,200 to 1,800 calls a second at 110 fps)

// One site's seeds over a run.
struct Site {
    cloth_wind::Holds holds;
    std::int32_t last = -1;
    int seeds = 0;
    double changed_at = -1.0, shortest = 1e9, longest = 0.0;
    bool behind = true;  // every held time one the clock had, no further back than a tick's reach
    void call(std::uint64_t tick, bool hold, float t, float reach, double game_s) {
        const float from = hold && reach > 0.0f ? holds.hold(tick, t, reach) : t;
        if (from > t || t - from > reach) behind = false;
        const std::int32_t seed = cloth_wind::seed_of(from);
        if (seed == last) return;
        last = seed;
        ++seeds;
        if (changed_at >= 0.0) {
            const double len = game_s - changed_at;
            if (len < shortest) shortest = len;
            if (len > longest) longest = len;
        }
        changed_at = game_s;
    }
};

struct Run {
    double game_s = 0.0, longest_frame = 0.0;
    Site clock, scaled;
};

// `seconds` of frames: the wind's clock a float moving in 1/60 s steps at the
// game's pace from 91 s, read some fifteen times a frame at each site.
template <class Dt>
Run run(Dt dt_of, double seconds) {
    Run r;
    for (int i = 0; r.game_s < seconds; ++i) {
        const float step = static_cast<float>(dt_of(i));
        if (step > r.longest_frame) r.longest_frame = step;
        const std::uint64_t tick = cloth_wind::tick_of(r.game_s);
        const bool hold = cloth_wind::held_frame(step);
        const float clock = static_cast<float>(91.0 + std::floor(r.game_s * 60.0) / 60.0);
        const float point = clock * kRate;
        for (int c = 0; c < kCallsAFrame; ++c) {
            r.clock.call(tick, hold, clock, cloth_wind::reach_of(cloth_wind::kReach, false, clock, clock), r.game_s);
            r.scaled.call(tick, hold, point, cloth_wind::reach_of(cloth_wind::kReach, true, point, clock), r.game_s);
        }
        r.game_s += step;
    }
    return r;
}

void a_site(const Run& r, const Site& s, const char* name, const char* rate) {
    const double a_second = s.seeds / r.game_s;
    if (!g_quiet)
        std::printf("  %s at %s: %.2f seeds a game second, a gust %.1f to %.1f ms\n", name, rate, a_second, s.shortest * 1e3, s.longest * 1e3);
    check(a_second > 29.5 && a_second < 30.6, "thirty gusts a game second, as at 30");
    check(s.shortest > 1.0 / 30 - r.longest_frame - 1e-6 && s.longest < 1.0 / 30 + r.longest_frame + 1e-6, "a gust a thirtieth of a second long, within a frame");
    check(s.behind, "the time held is one the clock had this tick");
}

void rates() {
    // the game at 30: the clock two steps a frame, a seed a frame, nothing held
    const Run ref = run([](int) { return 1.0 / 30; }, 20.0);
    if (!g_quiet) std::printf("  the game at 30: %.2f seeds a game second\n", ref.clock.seeds / ref.game_s);
    check(std::fabs(ref.clock.seeds / ref.game_s - 30.0) < 0.1 && std::fabs(ref.scaled.seeds / ref.game_s - 30.0) < 0.1, "30 a second at 30");
    check(ref.clock.holds.n == 0 && ref.scaled.holds.n == 0, "nothing held at 30");
    check(!cloth_wind::held_frame(1.0f / 30) && !cloth_wind::held_frame(0.05f) && !cloth_wind::held_frame(0.0f), "a frame of 1/30 s or longer passed through");
    check(cloth_wind::held_frame(1.0f / 45) && cloth_wind::held_frame(1.0f / 1000), "a shorter frame held");

    const double fps[] = {45, 60, 90, 120, 144, 240};
    for (double f : fps) {
        const Run r = run([f](int) { return 1.0 / f; }, 20.0);
        char rate[32];
        std::snprintf(rate, sizeof rate, "%g fps", f);
        a_site(r, r.clock, "the clock", rate);
        a_site(r, r.scaled, "the point winds' time", rate);
    }
    const Run u = run([](int) { return uniform(1.0 / 600, 1.0 / 100); }, 20.0);
    a_site(u, u.clock, "the clock", "100 to 600 fps, uneven");
    a_site(u, u.scaled, "the point winds' time", "100 to 600 fps, uneven");
}

void table() {
    // two clocks five seconds apart in one tick: each its own hold
    cloth_wind::Holds h;
    check(h.hold(7, 100.0f, 0.04f) == 100.0f && h.hold(7, 105.0f, 0.04f) == 105.0f, "a clock's first value in a tick is its own");
    check(h.hold(7, 100.0167f, 0.04f) == 100.0f && h.hold(7, 105.0333f, 0.04f) == 105.0f, "each clock held as its own first value");
    check(h.hold(7, 100.05f, 0.04f) == 100.05f, "a value further on than a tick's reach is not that clock");
    check(h.hold(8, 100.0333f, 0.04f) == 100.0333f && h.n == 1, "a new tick, a new hold");
    // more clocks than the table holds: the rest pass through, and the first still hold
    cloth_wind::Holds many;
    for (int k = 0; k < cloth_wind::Holds::kMost; ++k) many.hold(1, 10.0f * static_cast<float>(k + 1), 0.04f);
    check(many.hold(1, 500.0f, 0.04f) == 500.0f && many.hold(1, 500.01f, 0.04f) == 500.01f, "a clock past the table's end passed through");
    check(many.hold(1, 10.01f, 0.04f) == 10.0f, "the table's clocks still held");
    // the point winds' time before a clock has been seen: no reach, so no hold
    check(cloth_wind::reach_of(0.04f, true, 27000.0f, 0.0f) == 0.0f, "no reach for the point winds' time until a clock is seen");
    check(std::fabs(cloth_wind::reach_of(0.04f, true, 27300.0f, 91.0f) - 12.0f) < 1e-3f, "the point winds' reach: the clock's times the rate");
    check(cloth_wind::reach_of(0.04f, true, 45.0f, 91.0f) == 0.04f, "never less than the clock's");
    // the game's seed: fmodf(t, 1000) x 1000, truncated
    check(cloth_wind::seed_of(1234.5f) == 234500 && cloth_wind::seed_of(0.25f) == 250, "the seed the game makes of a time");
    check(cloth_wind::tick_of(0.0) == 0 && cloth_wind::tick_of(1.0 / 30 + 1e-9) == 1 && cloth_wind::tick_of(-1.0) == 0, "the tick of a game time");
}

int run_all() {
    g_fail = 0;
    g_rng = 0x1452356u;
    rates();
    table();
    return g_fail;
}

}  // namespace

int main() {
    std::printf("cloth_wind_test: thirty gusts a game second above 30\n");
    const int fails = run_all();
    static const char* const kMutants[] = {"", "the first gust for good", "nothing held: a gust each 1/60 s", "the point winds' time taken for a clock"};
    int caught = 0;
    g_quiet = true;
    for (int m = 1; m <= 3; ++m) {
        g_cloth_wind_mutant = m;
        const int f = run_all();
        caught += f > 0;
        std::printf("  mutant %d (%s): %s\n", m, kMutants[m], f ? "caught" : "NOT CAUGHT");
    }
    g_cloth_wind_mutant = 0;
    std::printf("cloth_wind_test: %s (%d failures; %d of 3 mutants caught)\n", fails == 0 && caught == 3 ? "pass" : "FAIL", fails, caught);
    return fails == 0 && caught == 3 ? 0 : 1;
}
