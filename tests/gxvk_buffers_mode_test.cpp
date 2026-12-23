// BBHOST_GXVK_BUFFERS (host/gxvk.h, buffers_mode_for): unset or empty, GX's
// buffers are bound by handle on a discrete GPU with room in its video memory,
// on one with small video memory (within a budget, host/gxvk_budget.h) and on
// an integrated GPU with 8 GiB of it or more, on a smaller one under Linux
// alone, and keep today's path with tight memory; a value given holds on every device - 0 today's path,
// 1 by handle, 2 compared, "census" (the census alone) today's path, and
// anything else today's path, as before the default changed. And
// BBHOST_GXVK_IN_PLACE (in_place_for): what a handle names is the game's own
// memory on a smaller integrated GPU, a copy elsewhere; 1 and 0 hold anywhere.
#include "host/gxvk.h"

#include <cstdio>
#include <vector>

int main() {
    using gxvk::Buffers;
    using D = gxvk::BuffersDevice;
    const D kAll[] = {D::kRoomy, D::kIntegrated, D::kTight, D::kSmallVram, D::kIntegratedRoomy};
    const char* const kName[] = {"room in its video memory", "an integrated GPU", "tight memory", "small video memory",
                                 "an integrated GPU with room"};
    struct Case {
        const char* env;
        D device;
        bool windows;
        Buffers want;
    };
    std::vector<Case> cases;
    for (const bool win : {false, true}) {
        for (const D d : kAll) {
            const Buffers unset = d == D::kTight || (d == D::kIntegrated && win) ? Buffers::kOff : Buffers::kOn;
            cases.push_back({nullptr, d, win, unset});
            cases.push_back({"", d, win, unset});
            cases.push_back({"0", d, win, Buffers::kOff});
            cases.push_back({"1", d, win, Buffers::kOn});
            cases.push_back({"2", d, win, Buffers::kCompare});
            cases.push_back({"census", d, win, Buffers::kOff});
            cases.push_back({"off", d, win, Buffers::kOff});
        }
    }
    int failed = 0;
    for (const Case& c : cases) {
        const Buffers got = gxvk::buffers_mode_for(c.env, c.device, c.windows);
        if (got != c.want) {
            std::printf("FAIL: BBHOST_GXVK_BUFFERS=%s with %s under %s: mode %d, wanted %d\n", c.env ? c.env : "(unset)",
                        kName[static_cast<int>(c.device)], c.windows ? "Windows" : "Linux", static_cast<int>(got), static_cast<int>(c.want));
            ++failed;
        }
    }
    for (const D d : kAll) {
        const bool unset = d == D::kIntegrated;
        const struct {
            const char* env;
            bool want;
        } places[] = {{nullptr, unset}, {"", unset}, {"0", false}, {"1", true}, {"off", false}};
        for (const auto& c : places) {
            if (gxvk::in_place_for(c.env, d) == c.want) continue;
            std::printf("FAIL: BBHOST_GXVK_IN_PLACE=%s with %s: %d\n", c.env ? c.env : "(unset)", kName[static_cast<int>(d)], !c.want);
            ++failed;
        }
    }
    std::printf(failed ? "gxvk_buffers_mode_test: %d failed\n" : "gxvk_buffers_mode_test: ok (%d cases)\n",
                failed ? failed : static_cast<int>(cases.size()));
    return failed ? 1 : 0;
}
