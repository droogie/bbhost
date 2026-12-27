// The velocity map's and the small depths' rules (engine/unread_maps.h): when
// each is drawn, over every combination of what reads them - and that with
// BBHOST_UNREAD_MAPS=0 and in compare mode nothing is left out that was drawn
// before the switch was there.
#include "engine/unread_maps.h"

#include <cstdio>

using namespace unread_maps;

namespace {
int g_failures = 0;
#define CHECK(x)                                                       \
    do {                                                               \
        if (!(x)) {                                                    \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            ++g_failures;                                              \
        }                                                              \
    } while (0)

void modes() {
    CHECK(kDefault == kLeftOut);
    CHECK(mode_of(nullptr) == kDefault);
    CHECK(mode_of("") == kDefault);
    CHECK(mode_of("0") == kDrawn);
    CHECK(mode_of("1") == kLeftOut);
    CHECK(mode_of("compare") == kCompare);
    CHECK(mode_of("2") == kCompare);
}

void velocity_map() {
    for (int bits = 0; bits < 8; ++bits) {
        const bool motion = bits & 1, performance = bits & 2, blur = bits & 4;
        // As it was: drawn but in Performance mode with nothing taking motion from it.
        const bool before = motion || !performance;
        CHECK(map_drawn(kDrawn, motion, performance, blur) == before);
        CHECK(map_drawn(kCompare, motion, performance, blur) == before);
        const bool now = map_drawn(kLeftOut, motion, performance, blur);
        CHECK(!now || before);                    // never drawn where it was not
        CHECK(!motion || now);                    // an upscaler, frame generation or a plugin keeps it
        CHECK(performance || !blur || now);       // and so does the blur, but in Performance mode, which has none
        CHECK(motion || blur || !now);            // nobody else does
    }
}

void small_depths() {
    CHECK(!small_depths_read(Readers{}));
    for (int bits = 1; bits < 32; ++bits) {
        Readers r;
        r.velocity = bits & 1;
        r.reflections = bits & 2;
        r.old_blurs = bits & 4;
        r.water = bits & 8;
        r.effects = bits & 16;
        CHECK(small_depths_read(r));
    }
}
}  // namespace

int main() {
    modes();
    velocity_map();
    small_depths();
    if (g_failures) return 1;
    std::printf("unread maps: ok\n");
    return 0;
}
