// Bindless descriptors and Upload heap in place (host/draw_path.h): the
// environment switch over the setting, Off by default.
#include "host/draw_path.h"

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
}  // namespace

int main() {
    using draw_path::decide;
    using draw_path::kByEnv;
    using draw_path::kBySetting;
    // No switch: the setting - Off (0) by default, On (1); no file or an unknown index reads as Off.
    CHECK(decide(nullptr, 0).mode == 0 && decide(nullptr, 0).by == kBySetting);
    CHECK(decide(nullptr, 1).mode == 1 && decide(nullptr, 1).by == kBySetting);
    CHECK(decide(nullptr, -1).mode == 0);
    CHECK(decide(nullptr, 2).mode == 0);
    CHECK(decide("", 1).mode == 1 && decide("", 1).by == kBySetting);  // set but empty: unset
    // The switch wins either way.
    CHECK(decide("1", 0).mode == 1 && decide("1", 0).by == kByEnv);
    CHECK(decide("0", 1).mode == 0 && decide("0", 1).by == kByEnv);
    CHECK(decide("2", 1).mode == 0);  // anything but 1: off (the arena's 2 is gone)
    // The heap's compare, only where it is one of the switch's values.
    CHECK(decide("compare", 0, true).mode == 2 && decide("compare", 1, true).by == kByEnv);
    CHECK(decide("compare", 1, false).mode == 0);
    if (g_fail) return 1;
    std::printf("draw_path_test: ok\n");
    return 0;
}
