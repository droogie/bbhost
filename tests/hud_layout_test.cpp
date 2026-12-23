// The HUD's pieces at the edges of a screen that is not 16:9
// (engine/hud_layout.h), without the game: a movie of numbers in place of
// menu/fe.gfx's clips, whose bounds on the 1920x1080 stage are below.
#include "engine/hud_layout.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

using namespace hud_layout;

namespace {

int g_failed = 0;
void check(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

struct Bounds {
    const char* clip;
    float x0, x1, y0, y1;  // stage pixels, y down: all the clip can show
};
const Bounds kBounds[] = {
    {"PlayerHUD/HP", 103, 761, 53, 87},           {"PlayerHUD/SP", 103, 782, 70, 104},         {"PlayerHUD/SpEffect", 293, 913, 97, 154},
    {"PlayerHUD/ActiveItem", 182, 1088, 83, 219}, {"PlayerHUD/TriDrug", 104, 215, 93, 153},    {"PlayerHUD/AmmoItem", 104, 215, 147, 202},
    {"PlayerHUD/TempAmmoItem", 149, 211, 194, 266}, {"PlayerHUD/Gimmick", 104, 127, 200, 222}, {"PlayerHUD/Soul", 1527, 1808, 56, 124},
    {"PlayerHUD/HeroPoint", 1527, 1808, 118, 168}, {"AutoSaveIcon", 1767, 1830, 47, 110},      {"CautionText", 783, 1645, 51, 120},
    {"ConditionGaugeList", 840, 1087, 110, 368},  {"BossTop", 301, 1632, 751, 965},            {"ActionButtonTop", 461, 1446, 860, 955},
    {"GetItemList", 462, 1447, 293, 805},         {"TalkWindowTop", 110, 1810, 955, 1025},     {"MapName", 0, 1920, 831, 1081},
};

const Bounds* bounds_of(const char* clip) {
    for (const Bounds& b : kBounds)
        if (std::strcmp(b.clip, clip) == 0) return &b;
    return nullptr;
}

// The clips' places in their parents, and what was asked of them.
struct Movie {
    double x[kPieceCount], y[kPieceCount];
    bool there[kPieceCount];
    int reads = 0, moves = 0;
    Movie() {
        for (int i = 0; i < kPieceCount; ++i) {
            x[i] = 112.2 + 37.7 * i;  // (not whole pixels, as the movie's are not)
            y[i] = 70.4 + 11.3 * i;
            there[i] = true;
        }
    }
    int put(Places& p, const Margins& m) {
        return place(
            p, m,
            [&](int i, double* px, double* py) {
                ++reads;
                if (!there[i]) return false;
                *px = x[i], *py = y[i];
                return true;
            },
            [&](int i, double nx, double ny) {
                ++moves;
                if (!there[i]) return false;
                x[i] = nx, y[i] = ny;
                return true;
            });
    }
};

bool near(double a, double b) { return std::fabs(a - b) < 1e-3; }

}  // namespace

int main() {
    // The room beside the stage: none at 16:9 and what the settings call 16:9.
    for (const auto& wh : {std::pair{1920, 1080}, {1280, 720}, {1366, 768}, {3840, 2160}, {640, 360}, {0, 0}}) CHECK(!margins(wh.first, wh.second).any());
    CHECK((margins(2560, 1080) == Margins{320, 0}) && (margins(3440, 1440) == Margins{330, 0}) && (margins(3840, 1080) == Margins{960, 0}));
    CHECK(near(margins(1440, 1080).y, 180) && margins(1440, 1080).x == 0);
    CHECK(near(margins(1280, 800).y, 60) && near(margins(1280, 1024).y, 228) && near(margins(1080, 1080).y, 420));

    // The table: every clip once, with an edge to go to, the one it is nearer,
    // and none the game places on the world.
    for (int i = 0; i < kPieceCount; ++i) {
        const Piece& p = kPieces[i];
        const Bounds* b = bounds_of(p.clip);
        CHECK(b != nullptr);
        if (!b) continue;
        CHECK(p.y == (b->y0 < 1080 - b->y1 ? -1 : 1));
        if (p.x && std::strcmp(p.clip, "MapName") != 0) CHECK(p.x == (b->x0 < 1920 - b->x1 ? -1 : 1));
        for (const char* floating : {"EnemyTag", "RemotePCTag", "TargetCursor", "TextEffect"}) CHECK(std::strncmp(p.clip, floating, std::strlen(floating)) != 0);
        for (int k = 0; k < i; ++k) CHECK(std::strcmp(p.clip, kPieces[k].clip) != 0);
    }
    CHECK(sizeof(kBounds) / sizeof(kBounds[0]) == static_cast<std::size_t>(kPieceCount));

    // On every shape a piece is as far from the screen's edge as it is from
    // the stage's at 16:9, and no two that were apart touch.
    for (const auto& wh : {std::pair{1920, 1080}, {2560, 1080}, {3440, 1440}, {3840, 1080}, {7680, 1080}, {1280, 800}, {1440, 1080}, {1280, 1024}, {1080, 1080}}) {
        const Margins m = margins(wh.first, wh.second);
        const auto moved = [&](int i) {
            Bounds b = *bounds_of(kPieces[i].clip);
            const float dx = kPieces[i].x * m.x, dy = kPieces[i].y * m.y;
            return Bounds{b.clip, b.x0 + dx, b.x1 + dx, b.y0 + dy, b.y1 + dy};
        };
        const auto touch = [](const Bounds& a, const Bounds& b) { return a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1; };
        for (int i = 0; i < kPieceCount; ++i) {
            const Bounds was = *bounds_of(kPieces[i].clip), is = moved(i);
            const bool gradient = std::strcmp(was.clip, "MapName") == 0;  // as wide as the stage: hle/menu_layers.h's
            CHECK(is.x0 >= -m.x - 0.01f && (is.x1 <= 1920 + m.x + 0.01f) && is.y0 >= -m.y - 0.01f && is.y1 <= 1081.01f + m.y);
            if (m.x && kPieces[i].x < 0) CHECK(near(is.x0 + m.x, was.x0));
            if (m.x && kPieces[i].x > 0) CHECK(near(1920 + m.x - is.x1, 1920 - was.x1));
            if (m.y && kPieces[i].y < 0) CHECK(near(is.y0 + m.y, was.y0));
            if (m.y && kPieces[i].y > 0) CHECK(near(1080 + m.y - is.y1, 1080 - was.y1));
            for (int k = 0; k < i && !gradient; ++k)
                if (!touch(was, *bounds_of(kPieces[k].clip))) CHECK(!touch(is, moved(k)));
        }
    }

    // A HUD at 16:9, or with Centered, is never asked anything.
    {
        Movie movie;
        Places p;
        CHECK(movie.put(p, Margins{}) == 0 && movie.reads == 0 && movie.moves == 0);
    }
    // Moved, moved again for another size, and put back: always from the
    // clips' own places, which come back to the last bit.
    {
        const Movie own;
        Movie movie;
        Places p;
        int sides = 0;
        for (const Piece& k : kPieces) sides += k.x ? 1 : 0;
        CHECK(movie.put(p, margins(2560, 1080)) == sides && movie.reads == sides);
        CHECK((p.at == Margins{320, 0}));
        for (int i = 0; i < kPieceCount; ++i) CHECK(near(movie.x[i], own.x[i] + 320 * kPieces[i].x) && movie.y[i] == own.y[i]);
        movie.put(p, margins(3840, 1080));
        for (int i = 0; i < kPieceCount; ++i) CHECK(near(movie.x[i], own.x[i] + 960 * kPieces[i].x) && movie.y[i] == own.y[i]);
        movie.put(p, margins(1440, 1080));
        for (int i = 0; i < kPieceCount; ++i) CHECK(movie.x[i] == own.x[i] && near(movie.y[i], own.y[i] + 180 * kPieces[i].y));
        CHECK(movie.reads == kPieceCount);  // each place read once
        movie.put(p, Margins{});
        for (int i = 0; i < kPieceCount; ++i) CHECK(movie.x[i] == own.x[i] && movie.y[i] == own.y[i]);
        CHECK(!p.at.any());
    }
    // A movie without one of the clips: the others move, and it is asked for
    // again at the next change.
    {
        const Movie own;
        Movie movie;
        movie.there[2] = false;
        Places p;
        const int all = movie.put(p, margins(1080, 1080));
        CHECK(all == kPieceCount - 1 && !p.read[2] && movie.x[2] == own.x[2] && movie.y[2] == own.y[2]);
        CHECK(near(movie.y[3], own.y[3] + 420 * kPieces[3].y));
        movie.there[2] = true;
        CHECK(movie.put(p, margins(1440, 1080)) == kPieceCount && near(movie.y[2], own.y[2] + 180 * kPieces[2].y));
    }

    if (g_failed) std::printf("%d checks failed\n", g_failed);
    else std::printf("hud_layout_test: all passed (%d pieces)\n", kPieceCount);
    return g_failed ? 1 : 0;
}
