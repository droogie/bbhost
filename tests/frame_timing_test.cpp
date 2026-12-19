// Frame timing's Fixed timestep (engine/frame_timing.h): the step each frame
// moves the game, or 0 for Delta time.
#include "engine/frame_timing.h"

#include <cmath>
#include <cstdio>

namespace {
int g_fail = 0;
#define CHECK(c)                                                     \
    do {                                                             \
        if (!(c)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                \
        }                                                            \
    } while (0)

bool near(float a, float b) { return std::fabs(a - b) < 1e-7f; }

frame_timing::Inputs fixed_at(int rate) {
    frame_timing::Inputs in;
    in.fixed = true;
    in.frame_cap = rate;
    in.game_fps = rate;
    return in;
}
}  // namespace

int main() {
    using frame_timing::fixed_step;
    frame_timing::Inputs off = fixed_at(240);
    off.fixed = false;
    CHECK(fixed_step(off) == 0.0f);                        // Delta time, the default
    CHECK(near(fixed_step(fixed_at(240)), 1.0f / 240.0f));  // one frame of the frame rate
    CHECK(near(fixed_step(fixed_at(60)), 1.0f / 60.0f));
    frame_timing::Inputs dl = fixed_at(144);
    dl.frame_cap = 0;  // Display-Limited: no rate of its own
    CHECK(fixed_step(dl) == 0.0f);
    frame_timing::Inputs none = fixed_at(240);
    none.game_fps = 0;  // not converted yet
    CHECK(fixed_step(none) == 0.0f);
    // Another player in this world - a cooperator or an invader - keeps real time, and the rate's step comes back
    // when they have gone.
    frame_timing::Inputs coop = fixed_at(240);
    coop.others = 1;
    CHECK(fixed_step(coop) == 0.0f);
    coop.others = 3;
    CHECK(fixed_step(coop) == 0.0f);
    coop.others = 0;
    CHECK(near(fixed_step(coop), 1.0f / 240.0f));
    if (g_fail) return 1;
    std::printf("frame_timing_test: ok\n");
    return 0;
}
