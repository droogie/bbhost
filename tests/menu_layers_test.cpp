// The menus' full-screen layers on a screen that is not 16:9 (hle/menu_layers.h),
// without the game: each piece's transform as Scaleform writes it for a shape's
// bounds on the 1920x1080 stage, the bounds read back after the change.
#include "hle/menu_layers.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

using namespace menu_layers;

namespace {

int g_failed = 0;
void check(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

struct Rect {
    float x0, x1, y0, y1;  // stage pixels, y down
};

// One piece's rows: `row` rows of something else, the transform, then the
// texture's rows, `stride` in all.
void put(std::vector<float>& u, const Rect& r, int row, int stride, const Screen& s, float box = kVertexBox) {
    std::vector<float> p(static_cast<std::size_t>(stride) * 4, 0.25f);
    const float w = (r.x1 - r.x0) / kStageW / s.rx, h = (r.y1 - r.y0) / kStageH / s.ry;
    float* x = p.data() + 4 * row;
    float* y = x + 4;
    x[0] = w / box, x[1] = 0, x[2] = 0, x[3] = ((r.x0 + r.x1) / kStageW - 1) / s.rx;
    y[0] = 0, y[1] = -h / box, y[2] = 0, y[3] = (1 - (r.y0 + r.y1) / kStageH) / s.ry;
    u.insert(u.end(), p.begin(), p.end());
}

// Its bounds on the screen, in the stage's pixels from the stage's corner.
Rect get(const std::vector<float>& u, int piece, int row, int stride, const Screen& s, float box = kVertexBox) {
    const float* x = u.data() + 4 * (piece * stride + row);
    const float* y = x + 4;
    const float ex = box * std::fabs(x[0]), ey = box * std::fabs(y[1]);
    return {((x[3] - ex) * s.rx + 1) * kStageW / 2, ((x[3] + ex) * s.rx + 1) * kStageW / 2, (1 - (y[3] + ey) * s.ry) * kStageH / 2,
            (1 - (y[3] - ey) * s.ry) * kStageH / 2};
}

bool is(const Rect& a, const Rect& b, float by = 0.2f) {
    const bool ok = std::fabs(a.x0 - b.x0) < by && std::fabs(a.x1 - b.x1) < by && std::fabs(a.y0 - b.y0) < by && std::fabs(a.y1 - b.y1) < by;
    if (!ok) std::printf("  got x %.2f..%.2f y %.2f..%.2f, not x %.2f..%.2f y %.2f..%.2f\n", a.x0, a.x1, a.y0, a.y1, b.x0, b.x1, b.y0, b.y1);
    return ok;
}

// One piece through the rule: where it ends up.
Rect one(const Rect& r, const Screen& s, Done* done = nullptr, std::uint32_t type = 0x431) {
    const Layout l = layout(type, 0);
    std::vector<float> u;
    put(u, r, l.row, l.row + 4, s);
    const Done d = stretch(u.data(), static_cast<int>(u.size() / 4), l, s);
    if (done) *done = d;
    return get(u, 0, l.row, l.row + 4, s);
}

// The screen's edges in the stage's pixels.
Rect edges(const Screen& s) {
    const float m = kStageW / 2 * (s.rx - 1), n = kStageH / 2 * (s.ry - 1);
    return {-m, kStageW + m, -n, kStageH + n};
}

// On the screen's edges or a few pixels past them, never short of them.
bool reaches(const Rect& a, const Rect& e, float past = 5.0f) {
    const auto side = [&](float out) { return out > -0.01f && out < past; };
    const bool ok = side(e.x0 - a.x0) && side(a.x1 - e.x1) && side(e.y0 - a.y0) && side(a.y1 - e.y1);
    if (!ok) std::printf("  got x %.2f..%.2f y %.2f..%.2f, the edges x %.2f..%.2f y %.2f..%.2f\n", a.x0, a.x1, a.y0, a.y1, e.x0, e.x1, e.y0, e.y1);
    return ok;
}

const Rect kStage{0, 1920, 0, 1080}, kDialogue{-0.7f, 1920, 710.1f, 1080.1f}, kAreaName{0, 1920, 840.7f, 1080.7f}, kNotice{-0.1f, 1920, 130, 176};
const Rect kStart{-88.9f, 2008.9f, -50, 1130}, kBook{50, 1870, 60, 1040}, kHealth{110, 750, 64, 76}, kIcon{120, 190, 100, 200};

}  // namespace

int main() {
    const Screen wide = screen(2560, 1080), wider = screen(3840, 1080), tall = screen(1280, 800), taller = screen(1440, 1080);
    CHECK(wide.other && wider.other && tall.other && taller.other);
    CHECK(std::fabs(wide.rx - 4.0f / 3.0f) < 1e-4f && wide.ry == 1.0f);
    CHECK(std::fabs(taller.ry - 4.0f / 3.0f) < 1e-4f && taller.rx == 1.0f);
    // 16:9, and what the settings call 16:9, is left alone.
    for (const auto& wh : {std::pair{1920, 1080}, {1280, 720}, {1366, 768}, {3840, 2160}, {640, 360}, {0, 0}}) CHECK(!screen(wh.first, wh.second).other);
    {
        Done d;
        CHECK(is(one(kStage, screen(1920, 1080), &d), kStage) && !d.any());
    }

    // The shaders' layouts by their type bits.
    CHECK(layout(0x401, 0).row == 0 && layout(0x401, 0).stride == 0);
    CHECK(layout(0x431, 0).row == 2 && layout(0x31, 0).row == 2 && layout(0x1, 0).row == 0);
    CHECK(layout(0x33, 6).row == 2 && layout(0x33, 6).stride == 6);
    CHECK(layout(0x23, 4).row == 0 && layout(0x23, 4).stride == 4);
    CHECK(layout(0x100031, 0).row == 2);
    for (std::uint32_t letters_masks_filters : {0x80000u, 0x80002u, 0x88000u, 0x90000u, 0x90010u, 0x90012u, 0x200000u, 0x380000u, 0x580001u}) CHECK(layout(letters_masks_filters, 6).row < 0);
    CHECK(layout(0x409, 0).row < 0);  // placed in 3D
    CHECK(layout(0, 0).row < 0 && layout(0x33, 2).row < 0);

    // Layers reach the screen's edges, each way.
    for (const Screen& s : {wide, wider, tall, taller}) {
        Done d;
        CHECK(reaches(one(kStage, s, &d), edges(s)) && d.layers == 1);
        const Rect start = one(kStart, s, &d), e = edges(s);
        CHECK(d.layers == 1 && start.x0 <= e.x0 && start.x1 >= e.x1 && start.y0 <= e.y0 && start.y1 >= e.y1);
        // Opening: a few pixels off the stage, still a layer (or it would jump when it lands).
        const Rect slid = one({0, 1920, -10, 1070}, s, &d);
        CHECK(d.layers == 1 && slid.x0 <= e.x0 + 0.2f && slid.x1 >= e.x1 - 0.2f);
        // What is not as large as the stage stays.
        for (const Rect& r : {kBook, kHealth, kIcon, Rect{38.5f, 1883.8f, 99.6f, 1031.6f}, Rect{0, 900, 0, 1080}, Rect{0, 1920, 0, 1024}}) CHECK(is(one(r, s, &d), r) && !d.any());
    }

    // Bands: to the sides on a wider screen; on a taller one the edge on the
    // stage's bottom goes to the screen's and the other stays.
    {
        Done d;
        CHECK(reaches(one(kDialogue, wide, &d), {-320, 2240, 710.1f, 1080.1f}) && d.bands == 1);
        CHECK(reaches(one(kAreaName, wide), {-320, 2240, 840.7f, 1080.7f}));
        CHECK(reaches(one(kNotice, wide), {-320, 2240, 130, 176}));
        const float n = 540 * (taller.ry - 1);
        CHECK(reaches(one(kDialogue, taller, &d), {0, 1920, 710.1f, 1080 + n}) && d.bands == 1);
        CHECK(reaches(one(kAreaName, taller), {0, 1920, 840.7f, 1080 + n}));
        CHECK(is(one(kNotice, taller), kNotice));
        CHECK(reaches(one({0, 1920, 0, 100}, taller), {0, 1920, -n, 100}));
    }

    // The area name's gradient with HUD layout's Anchored, moved to the right
    // with the name on a wider screen and down on a taller one: still from side
    // to side, and still to the bottom. What only has the same place is left.
    {
        Done d;
        for (Screen s : {wide, wider}) {
            const float m = 960 * (s.rx - 1);
            s.side = m / 960;
            CHECK(reaches(one({m, 1920 + m, 840.7f, 1080.7f}, s, &d), {-m, 1920 + m, 840.7f, 1080.7f}) && d.bands == 1);
            CHECK(reaches(one(kDialogue, s, &d), {-m, 1920 + m, 710.1f, 1080.1f}) && d.bands == 1);
            CHECK(reaches(one(kStage, s, &d), edges(s)) && d.layers == 1);
            const Rect name{1527 + m, 1808 + m, 890, 950}, part{m, 1500 + m, 840, 1080};
            CHECK(is(one(name, s, &d), name) && is(one(part, s, &d), part) && !d.any());
        }
        for (const Screen& s : {tall, taller}) {
            const float n = 540 * (s.ry - 1);
            CHECK(reaches(one({0, 1920, 840.7f + n, 1080.7f + n}, s, &d), {0, 1920, 840.7f + n, 1080 + n}) && d.bands == 1);
        }
    }

    // A batch: each piece on its own, the rest of its rows as they were.
    {
        const Layout l = layout(0x33, 6);
        std::vector<float> u;
        for (const Rect& r : {kIcon, kStage, kBook, kDialogue}) put(u, r, l.row, l.stride, wide);
        const std::vector<float> before = u;
        const Done d = stretch(u.data(), static_cast<int>(u.size() / 4), l, wide);
        CHECK(d.layers == 1 && d.bands == 1 && d.pictures == 0);
        CHECK(is(get(u, 0, l.row, l.stride, wide), kIcon) && reaches(get(u, 1, l.row, l.stride, wide), edges(wide)) && is(get(u, 2, l.row, l.stride, wide), kBook));
        bool same = true;
        for (std::size_t i = 0; i < u.size(); ++i)
            if (const std::size_t row = i / 4 % 6; row != 2 && row != 3) same = same && u[i] == before[i];
        CHECK(same);
    }

    // The title's picture: three tiles. Not stretched on a wider screen,
    // enlarged on a taller one, its tiles still side by side.
    {
        const Rect tiles[3] = {{0, 1920, 0, 1024}, {0, 1024, 1024, 1080}, {1024, 1920, 1024, 1080}};
        const Layout l = layout(0x23, 4);
        std::vector<float> u;
        for (const Rect& r : tiles) put(u, r, l.row, l.stride, wide);
        CHECK(!stretch(u.data(), static_cast<int>(u.size() / 4), l, wide).any());
        for (int i = 0; i < 3; ++i) CHECK(is(get(u, i, l.row, l.stride, wide), tiles[i]));
        u.clear();
        for (const Rect& r : tiles) put(u, r, l.row, l.stride, taller);
        CHECK(stretch(u.data(), static_cast<int>(u.size() / 4), l, taller).pictures == 3);
        const float k = taller.sy;
        CHECK(k > taller.ry && k < taller.ry * 1.01f);
        for (int i = 0; i < 3; ++i) {
            const Rect& r = tiles[i];
            CHECK(is(get(u, i, l.row, l.stride, taller), {960 + (r.x0 - 960) * k, 960 + (r.x1 - 960) * k, 540 + (r.y0 - 540) * k, 540 + (r.y1 - 540) * k}));
        }
    }

    // A quad in units of its own (0 to 1) is no shape, whatever its size.
    for (const float width : {2.0f, 300.0f, 1920.0f}) {
        const Layout l = layout(0x401, 0);
        std::vector<float> u;
        put(u, {960 - width / 2, 960 + width / 2, 500, 600}, 0, 4, wide, 0.5f);
        const std::vector<float> before = u;
        CHECK(!stretch(u.data(), static_cast<int>(u.size() / 4), l, wide).any() && u == before);
    }
    // Nothing to read, or less than a transform.
    {
        float rows[4] = {1, 2, 3, 4};
        CHECK(!stretch(rows, 1, layout(0x401, 0), wide).any() && !stretch(rows, 0, layout(0x401, 0), wide).any());
    }

    if (g_failed) std::printf("%d checks failed\n", g_failed);
    else std::printf("menu_layers_test: all passed\n");
    return g_failed ? 1 : 0;
}
