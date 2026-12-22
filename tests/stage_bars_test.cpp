// Whether the area around the 16:9 stage is shown black (host/stage_bars.h),
// flip by flip: the title and a load whose black layer reaches the edges, the
// world, a boot before any menu, and the scene drawn now and then of #207.
#include "host/stage_bars.h"

#include <cstdint>
#include <cstdio>

namespace {

int g_failed = 0;
void check(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

struct Run {
    StageBars bars;
    std::uint64_t now = 10, scene = 0, layer = 0;
    int black = 0, changes = 0;
    // `n` flips; the scene and the layer drawn on every `s`-th and `l`-th of them (0: never).
    void flips(int n, int s, int l) {
        black = changes = 0;
        for (int i = 0; i < n; ++i) {
            ++now;
            if (s && i % s == 0) scene = now + 1;
            if (l && i % l == 0) layer = now + 1;
            const bool was = bars.black;
            black += bars.update(now, scene, layer);
            changes += was != bars.black;
        }
    }
};

}  // namespace

int main() {
    {
        // The game starting: nothing drawn yet, a grey frame. Then the title, its layer on every
        // flip but one now and then, a load, and the world fading in under the load's last frames.
        Run r;
        r.flips(30, 0, 0);
        CHECK(r.black == 30);
        r.flips(400, 0, 1);
        CHECK(r.black == 0);
        r.flips(400, 0, 3);  // (two flips in three without a menu in them)
        CHECK(r.black == 0);
        r.flips(60, 1, 1);
        CHECK(r.black == 0);
        r.flips(600, 1, 0);  // the world alone: no hold, it was never black
        CHECK(r.black == 0);
        // Back to the title: the last scene, then its layer.
        r.flips(2, 0, 0);
        CHECK(r.black == 0);
        r.flips(300, 0, 1);
        CHECK(r.black == 0);
        // The character creator: its layer, with a scene for the character now and then.
        r.flips(300, 7, 1);
        CHECK(r.black == 0);
    }
    {
        // No layer to the edges (BBHOST_MENU_LAYERS=0): as before. Black after 3 flips without a
        // scene, and through a scene drawn now and then (#207); whole after 10 flips of it in a row.
        Run r;
        r.flips(100, 1, 0);
        CHECK(r.black == 0 || r.bars.black == false);
        r.flips(20, 0, 0);
        CHECK(r.bars.black && r.changes == 1);
        r.flips(200, 8, 0);  // (one drawn counts for 5 flips)
        CHECK(r.black == 200 && r.changes == 0);
        r.flips(9, 1, 0);
        CHECK(r.black == 9);
        r.flips(30, 1, 0);
        CHECK(!r.bars.black && r.changes == 1);
    }
    {
        // A frame that shows its clear for a moment has bars, and none once a layer covers it.
        Run r;
        r.flips(50, 0, 1);
        r.flips(10, 0, 0);
        CHECK(r.bars.black && r.black >= 5);
        r.flips(1, 0, 1);
        CHECK(!r.bars.black);
    }
    if (g_failed) std::printf("%d checks failed\n", g_failed);
    else std::printf("stage_bars_test: all passed\n");
    return g_failed ? 1 : 0;
}
