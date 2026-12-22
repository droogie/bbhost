#pragma once

// The in-game HUD at the screen's edges: the setting HUD layout's Anchored.
//
// The HUD is one Scaleform movie (menu/fe.gfx) on a stage of 1920x1080, which
// Scaleform shows whole and centred on a screen of another shape: the player's
// bars and items, the echoes and the insight stay inside the 16:9 middle, away
// from the sides of a wider screen and from the top and bottom of a taller
// one. Centered (the default) leaves them there. Anchored moves the HUD's
// pieces by the room beside the stage, so that each is as far from the
// screen's edge as it is from the stage's at 16:9: on a wider screen what is
// at the left goes left and what is at the right goes right, on a taller one
// what is at the top goes up and what is at the bottom goes down. All of one
// edge move alike, so none comes nearer to another.
//
// A piece is one of the movie's named clips (kPieces). It is moved as the game
// moves a clip: its x and y in its parent, in stage pixels, set through the
// movie's object interface, under the movie's lock, after the HUD's own update
// (engine/sf_text_layout.cpp's hook on sub_1ff7c20). That happens once when a
// HUD is made (sub_1ff41c0, at each load) and again when the setting or the
// screen's size changes; at any other time a frame costs one comparison. The
// clips' own places are read before the first move and Centered puts them
// back; a HUD that is never moved is never touched.
//
// Not moved: what belongs in the middle (YOU DIED and its like), and what the
// game places on the world itself - the enemies' and players' plates and the
// lock-on mark, which engine/live_resolution.cpp lets reach the whole screen.

#include <cstddef>
#include <cstdint>

struct ElfImage;

// The hook on the HUD's making. After the eboot's SHA-256 check.
void hud_layout_install(ElfImage* image);
// The screen is w x h (live_resolution.cpp's apply_aspect: at the start and
// with each change).
void hud_layout_screen(std::uint32_t w, std::uint32_t h);
// The HUD `item` has just been updated, its movie's lock held.
void hud_layout_updated(std::uint64_t item);
// How far the pieces at the sides stand from their own places now, in stage
// pixels (0 at 16:9, on a taller screen and with Centered): the area name's
// gradient, as wide as the stage, has moved with it (hle/menu_layers.h).
float hud_layout_side_margin();

namespace hud_layout {

struct Piece {
    const char* clip;  // its path from the movie's root
    signed char x, y;  // its edge: -1 left or top, 1 right or bottom, 0 neither
};
inline constexpr Piece kPieces[] = {
    // At the top left: health, stamina, the status icons, the item in use, the
    // vials, the bullets, those made of one's own blood, the mark beside them.
    {"PlayerHUD/HP", -1, -1},
    {"PlayerHUD/SP", -1, -1},
    {"PlayerHUD/SpEffect", -1, -1},
    {"PlayerHUD/ActiveItem", -1, -1},
    {"PlayerHUD/TriDrug", -1, -1},
    {"PlayerHUD/AmmoItem", -1, -1},
    {"PlayerHUD/TempAmmoItem", -1, -1},
    {"PlayerHUD/Gimmick", -1, -1},
    // At the top right: the blood echoes, the insight, the saving mark.
    {"PlayerHUD/Soul", 1, -1},
    {"PlayerHUD/HeroPoint", 1, -1},
    {"AutoSaveIcon", 1, -1},
    // In the middle of the top: a broken weapon's warning, the gauges of
    // poison, frenzy and the rest.
    {"CautionText", 0, -1},
    {"ConditionGaugeList", 0, -1},
    // Along the bottom: the bosses' bars, the button prompt, the items picked
    // up, what someone says, and the area's name at its right.
    {"BossTop", 0, 1},
    {"ActionButtonTop", 0, 1},
    {"GetItemList", 0, 1},
    {"TalkWindowTop", 0, 1},
    {"MapName", 1, 1},
};
inline constexpr int kPieceCount = static_cast<int>(sizeof(kPieces) / sizeof(kPieces[0]));

// The room beside the stage on a screen of w x h, in stage pixels: at each
// side of a wider one, above and below on a taller one. None at 16:9.
struct Margins {
    float x = 0.0f, y = 0.0f;
    bool any() const { return x != 0.0f || y != 0.0f; }
    bool operator==(const Margins& o) const { return x == o.x && y == o.y; }
};
inline Margins margins(std::uint32_t w, std::uint32_t h) {
    Margins m;
    if (!w || !h) return m;
    const double aspect = static_cast<double>(w) / static_cast<double>(h), stage = 1920.0 / 1080.0;
    const double x = 960.0 * (aspect / stage - 1.0), y = 540.0 * (stage / aspect - 1.0);
    if (x > 0.5) m.x = static_cast<float>(x);  // (1366x768 is 16:9 but for a pixel)
    if (y > 0.5) m.y = static_cast<float>(y);
    return m;
}

// What one HUD's pieces are known to be at.
struct Places {
    Margins at;                       // the margins they were last moved by
    bool read[kPieceCount] = {};      // its own place is known
    double x[kPieceCount] = {}, y[kPieceCount] = {};
};

// Moves the pieces to where `m` has them. get(piece, &x, &y) reads a clip's
// place, false when the movie has none of that name; set(piece, x, y) puts it
// there. Returns how many were moved. A piece's own place is read once,
// before anything moves it.
template <class Get, class Set>
int place(Places& p, const Margins& m, Get get, Set set) {
    int moved = 0;
    for (int i = 0; i < kPieceCount; ++i) {
        const double dx = kPieces[i].x * static_cast<double>(m.x), dy = kPieces[i].y * static_cast<double>(m.y);
        if (!p.read[i]) {
            if (dx == 0.0 && dy == 0.0) continue;  // never moved: nothing to put back
            if (!get(i, &p.x[i], &p.y[i])) continue;
            p.read[i] = true;
        }
        if (set(i, p.x[i] + dx, p.y[i] + dy)) ++moved;
    }
    p.at = m;
    return moved;
}

}  // namespace hud_layout
