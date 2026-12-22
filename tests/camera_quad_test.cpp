// The quads an effect fills the view with from the camera (decomp/sfx/camera_quad.h),
// without the game: which quads fill the game's view, and that widened ones
// still do in every wider view the settings allow.
#include "decomp/sfx/camera_quad.h"

#include <cmath>
#include <cstdio>

using namespace sfx_camera_quad;

namespace {

int g_failed = 0;
void check(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

// The two bosses' quads: 15 x 12.5 m, 2 m up and 8 m ahead.
constexpr float kW = 15.0f, kH = 12.5f, kY = 2.0f, kZ = 8.0f;

// Whether a quad covers a view `high` degrees high on a screen `aspect` wide.
bool covers(float y, float z, float w, float h, float high, float aspect) {
    const float t = z * std::tan(high * 0.5f * 3.14159265f / 180.0f);
    return w * 0.5f >= t * aspect && h * 0.5f - y >= t && h * 0.5f + y >= t;
}

}  // namespace

int main() {
    // The game's own view is left alone, and one narrower than it.
    CHECK(!widen(1.0f, 1.0f).any() && widen(1.0f, 1.0f).x == 1.0f && widen(1.0f, 1.0f).y == 1.0f);
    CHECK(!widen(1.0f, 0.75f).any() && !widen(0.8f, 1.0f).any());
    // A wider screen widens only across, a wider field of view both ways.
    CHECK(widen(1.0f, 4.0f / 3.0f).y == 1.0f && std::fabs(widen(1.0f, 4.0f / 3.0f).x - 4.0f / 3.0f) < 1e-5f);
    CHECK(widen(1.25f, 1.0f).x == widen(1.25f, 1.0f).y && std::fabs(widen(1.25f, 1.0f).y - 1.2968f) < 1e-3f);
    CHECK(widen(9.0f, 1.0f).y < 20.0f);  // (BBHOST_FOV can ask for more than a view has)

    // What fills the game's view.
    CHECK(fills_view(0, kY, kZ, kW, kH));
    CHECK(!fills_view(0, kY, kZ, 5.0f, 5.0f) && !fills_view(0, 0, kZ, kW, 2.0f) && !fills_view(0, 0, kZ, 2.0f, kH));
    CHECK(!fills_view(5.0f, 0, kZ, kW, kH));  // off to a side: its edge is seen
    CHECK(!fills_view(0, 0, 0, kW, kH) && !fills_view(0, 0, -kZ, kW, kH));
    CHECK(!fills_view(0, 0, 40.0f, kW, kH));  // too far off to

    // The report (#193): at the game's own view they cover a 16:9 screen, at
    // a wider one they did not; widened they do, at 43 and at the clamp's 48,
    // up to the setting's +100% and 32:9.
    CHECK(covers(kY, kZ, kW, kH, 43.0f, 16.0f / 9.0f) && !covers(kY, kZ, kW, kH, 43.0f * 1.25f, 64.0f / 27.0f));
    for (const float own : {43.0f, 48.0f})
        for (float scale = 1.0f; scale <= 2.001f; scale += 0.01f)
            for (const float aspect : {4.0f / 3.0f, 16.0f / 10.0f, 16.0f / 9.0f, 64.0f / 27.0f, 43.0f / 18.0f, 32.0f / 9.0f}) {
                const Widen w = widen(scale, aspect / (16.0f / 9.0f));
                CHECK(covers(kY * w.y, kZ, kW * w.x, kH * w.y, own * scale, aspect));
            }

    if (g_failed) std::printf("%d checks failed\n", g_failed);
    else std::printf("camera_quad_test: all passed\n");
    return g_failed ? 1 : 0;
}
