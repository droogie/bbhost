// The sun's far cascades' cadence (engine/shadow_cadence.h): how often each
// is drawn a second at 30, 60, 90, 120, 144, 240 and uneven uncapped frames
// at a 60 a second rate (every frame up to 60, never older than 1.5 periods,
// never both due at once), redrawn when the camera turns or moves, both drawn
// when forced; and each mutant caught.
#define SHADOW_CADENCE_MUTANTS
int g_shadow_cadence_mutant = 0;
#include "engine/shadow_cadence.h"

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

std::uint32_t g_rng = 0x269cb70u;
double uniform(double lo, double hi) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return lo + (hi - lo) * ((g_rng >> 8) / double(1u << 24));
}

struct Run {
    double seconds = 0, oldest = 0, longest_frame = 0;
    int frames = 0, drawn[2] = {}, both_due = 0, both = 0;
};

// `seconds` of frames with a still camera (or one turning `turn` degrees a second).
template <class Dt>
Run run(Dt dt_of, double seconds, double period, double turn_deg_s = 0.0) {
    using namespace shadow_cadence;
    Far far[2];
    Run r;
    double t = 0.0, dt = 1.0 / 60, last_drawn[2] = {-1, -1};
    while (t < seconds) {
        const double a = turn_deg_s * t * 3.14159265 / 180.0;
        const float row0[3] = {static_cast<float>(std::cos(a)), 0.0f, static_cast<float>(std::sin(a))};
        const float row2[3] = {static_cast<float>(-std::sin(a)), 0.0f, static_cast<float>(std::cos(a))};
        const float pos[3] = {1.0f, 2.0f, 3.0f};
        int why[2];
        decide(far, t, dt, period, r.frames == 0, row0, row2, pos, why);
        int due = 0;
        for (int i = 0; i < 2; ++i) {
            if (why[i] == kDue) ++due;
            if (why[i]) {
                ++r.drawn[i];
                last_drawn[i] = t;
            }
            if (last_drawn[i] >= 0 && t - last_drawn[i] > r.oldest) r.oldest = t - last_drawn[i];
        }
        r.both_due += due == 2;
        r.both += why[0] && why[1];
        ++r.frames;
        dt = dt_of(r.frames);
        if (dt > r.longest_frame) r.longest_frame = dt;
        t += dt;
    }
    r.seconds = t;
    return r;
}

void rates() {
    const double period = 1.0 / 60;
    const double fps[] = {30, 60, 90, 120, 144, 240};
    for (double f : fps) {
        const Run r = run([f](int) { return 1.0 / f; }, 20.0, period);
        const double a = r.drawn[0] / r.seconds, b = r.drawn[1] / r.seconds;
        if (!g_quiet)
            std::printf("  %g fps: cascade 2 %.1f a second, cascade 3 %.1f, the oldest %.1f ms, both in one frame %d of %d\n", f, a, b,
                        r.oldest * 1e3, r.both, r.frames);
        if (f <= 60) check(r.drawn[0] == r.frames && r.drawn[1] == r.frames, "every frame at the rate or below, as the game");
        else check(a < f * 0.75 && b < f * 0.75, "fewer than every frame above the rate");
        const double least = std::fmin(f, 1.0 / (1.5 * period)) - 0.5;
        check(a >= least && b >= least, "at least 40 a second (1.5 periods), or every frame");
        check(r.oldest <= 1.5 * period + 1e-9, "never older than 1.5 periods");
        check(r.both_due == 0, "never both due in one frame");
        if (f >= 120) check(r.both <= 1, "one far cascade a frame above twice the rate");
    }
    const Run u = run([](int) { return uniform(1.0 / 500, 1.0 / 90); }, 20.0, period);
    check(u.oldest <= 1.5 * period + u.longest_frame + 1e-9, "uneven frames: never older than 1.5 periods and a frame");
    check(u.both_due == 0, "uneven frames: never both due in one frame");
    check(u.drawn[0] < u.frames / 2 && u.drawn[1] < u.frames / 2, "uneven frames: fewer than every other frame");
}

void motion() {
    // a camera turning 360 degrees a second at 240 fps: 1.5 degrees a frame, 6 a period - past the 2 degrees in two frames
    const Run still = run([](int) { return 1.0 / 240; }, 10.0, 1.0 / 60);
    const Run turning = run([](int) { return 1.0 / 240; }, 10.0, 1.0 / 60, 360.0);
    if (!g_quiet)
        std::printf("  240 fps, the camera still: %d draws of cascade 2; turning 360 degrees a second: %d\n", still.drawn[0], turning.drawn[0]);
    check(turning.drawn[0] > still.drawn[0] * 1.3, "a turning camera redraws them more");
    using namespace shadow_cadence;
    Far f;
    const float r0[3] = {1, 0, 0}, r2[3] = {0, 0, 1}, p[3] = {0, 0, 0};
    for (int k = 0; k < 3; ++k) {
        f.row0[k] = r0[k];
        f.row2[k] = r2[k];
        f.pos[k] = p[k];
    }
    const float near_[3] = {0.3f, 0.0f, 0.3f}, far_[3] = {0.4f, 0.0f, 0.4f};
    check(!moved(f, r0, r2, near_), "0.42 m is not moved");
    check(moved(f, r0, r2, far_), "0.57 m is moved");
    const float t1[3] = {std::cos(0.0262f), 0, std::sin(0.0262f)}, t3[3] = {std::cos(0.0524f), 0, std::sin(0.0524f)};
    check(!moved(f, t1, r2, p), "1.5 degrees is not moved");
    check(moved(f, t3, r2, p), "3 degrees is moved");
    // forced: both drawn
    Far fs[2];
    int why[2];
    decide(fs, 0.0, 0.01, 1.0 / 60, true, r0, r2, p, why);
    decide(fs, 0.004, 0.004, 1.0 / 60, true, r0, r2, p, why);
    check(why[0] == kForced && why[1] == kForced, "forced: both drawn");
}

int run_all() {
    g_fail = 0;
    g_rng = 0x269cb70u;
    rates();
    motion();
    return g_fail;
}

}  // namespace

int main() {
    std::printf("shadow_cadence_test: the far cascades at 60 a second\n");
    const int fails = run_all();
    static const char* const kMutants[] = {"", "the camera's turns never redraw", "a third the rate", "every frame, as the game",
                                           "both at once"};
    int caught = 0;
    g_quiet = true;
    for (int m = 1; m <= 4; ++m) {
        g_shadow_cadence_mutant = m;
        const int f = run_all();
        caught += f > 0;
        std::printf("  mutant %d (%s): %s\n", m, kMutants[m], f ? "caught" : "NOT CAUGHT");
    }
    g_shadow_cadence_mutant = 0;
    std::printf("shadow_cadence_test: %s (%d failures; %d of 4 mutants caught)\n", fails == 0 && caught == 4 ? "pass" : "FAIL", fails, caught);
    return fails == 0 && caught == 4 ? 0 : 1;
}
