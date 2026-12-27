// How many of the nearest characters move every frame (engine/chr_rate.h): the
// setting's number for the game's and back, over what else may stand there.
#include "engine/chr_rate.h"

#include <cstdio>
#include <initializer_list>

namespace {
int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    std::printf("FAILED: %s\n", what);
}
}  // namespace

int main() {
    using chr_rate::every_frame, chr_rate::nearest;

    // The setting alone decides in a world of one player; beside another the
    // game's way stays, for one as for four.
    check(every_frame(true, 0), "on, alone");
    check(!every_frame(false, 0), "off, alone");
    for (const std::uint32_t others : {1u, 2u, 4u, 15u}) check(!every_frame(true, others) && !every_frame(false, others), "beside another player");

    // The game's constructor writes 10; the setting's number is past what the
    // game sorts, and a second look leaves it.
    std::int32_t held = 10;
    held = nearest(held, true);
    check(held > 4096, "on: every character an area can hold is among the nearest");
    check(nearest(held, true) == held, "on, once more: unchanged");
    held = nearest(held, false);
    check(held == 10, "off: the game's ten");
    check(nearest(held, false) == 10, "off, once more: unchanged");

    // A world made anew has the constructor's ten again.
    check(nearest(nearest(10, true), true) == nearest(10, true), "on over a new world as over the first");

    // A number that is neither is somebody's own - the game's debug menu, a
    // plugin - and stays either way.
    for (const std::int32_t theirs : {-1, 0, 1, 9, 11, 20, 40, 99999, 100001}) {
        check(nearest(theirs, true) == theirs, "on: another's number stays");
        check(nearest(theirs, false) == theirs, "off: another's number stays");
    }

    if (!g_failed) std::printf("chr_rate_test: ok\n");
    return g_failed ? 1 : 0;
}
