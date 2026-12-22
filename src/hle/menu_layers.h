#pragma once
// The menus' full-screen layers on a screen that is not 16:9.
//
// Scaleform shows a menu's 1920x1080 stage whole and centred. A layer the game
// made as large as its stage - the dark behind the Start menu, a menu's wall,
// the gradient under a line of dialogue or an area's name, the black behind a
// loading screen - ends where the stage does, and past it the world shows, or
// what the buffer was cleared to: at both sides of a wider screen, above and
// below on a taller one. Here such a layer is brought to the screen's edges,
// in the host's copy of its draw's transform (hle/gx_trace.cpp); text, icons
// and windows keep their size and place.
//
// The transform alone says what is a layer. Scaleform keeps a shape's vertices
// in a box of +-32767 around its bounds, so the transform gives the shape's
// bounds on the stage, whatever is drawn in them. Of the 103 menu files' shapes
// the ones that reach from one side of the stage to the other are:
//   - layers, as large as the stage (a few pixels more or less while a menu
//     opens): stretched to the screen;
//   - bands, as wide as the stage but not as high (the gradients at the
//     bottom, the notice's strip): stretched to the sides, and one that lies
//     on the stage's bottom or top edge reaches the screen's;
//   - pictures: the title's and the loading screen's logo, whose textures are
//     1024 lines high and which come as three tiles that fill the stage. They
//     are not stretched out of shape: on a wider screen they stay (their sides
//     are black, as is the layer under them), on a taller one they are
//     enlarged until they fill it.
// A quad drawn in units of its own (a mask's, a letter's) has a transform that
// would make such a box many screens large: never taken for a layer.

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace menu_layers {

constexpr float kStageW = 1920.0f, kStageH = 1080.0f;
constexpr float kVertexBox = 32767.0f;
constexpr float kReach = 12.0f;      // this near a stage edge is on it, in stage pixels
constexpr float kBandShare = 0.6f;   // a band is at most this much of the stage's height
constexpr float kLargest = 8.0f;     // no shape is this many screens large
constexpr int kMostPieces = 64;      // (Scaleform's batches hold 24)
constexpr float kPast = 2.0f;        // screen pixels a layer goes past the screen's edge: its own is soft

// How far the screen reaches past the stage, over the stage's own size, and
// what a layer as large as the stage is made larger by: that and kPast.
struct Screen {
    float rx = 1.0f, ry = 1.0f;
    float sx = 1.0f, sy = 1.0f;
    bool other = false;  // not 16:9
    // How far to the right HUD layout's Anchored has the area name
    // (engine/hud_layout.h), over half the stage's width: its gradient, a
    // band, is as wide as the stage and has moved with it.
    float side = 0.0f;
};
inline Screen screen(int w, int h) {
    Screen s;
    if (w <= 0 || h <= 0) return s;
    const float k = std::min(static_cast<float>(w) / kStageW, static_cast<float>(h) / kStageH);
    s.rx = static_cast<float>(w) / (kStageW * k);
    s.ry = static_cast<float>(h) / (kStageH * k);
    if (s.rx > 1.0005f) s.sx = s.rx * (1.0f + 2.0f * kPast / static_cast<float>(w));
    if (s.ry > 1.0005f) s.sy = s.ry * (1.0f + 2.0f * kPast / static_cast<float>(h));
    s.other = s.sx > 1.0f || s.sy > 1.0f;
    return s;
}

// Where a vertex shader keeps each piece's transform in its uniform block, in
// rows of four floats: the first of its two rows, and the rows from one piece
// to the next (0: the block holds one piece). By the type bits of Scaleform's
// description of the shader.
struct Layout {
    int row = -1;  // -1: not a shape's, or not known
    int stride = 0;
};
constexpr std::uint32_t kBatch = 0x2, kInstanced = 0x4, k3d = 0x8, kColour = 0x10;
constexpr std::uint32_t kNotShapes = 0x6f8000;  // masks, letters, filters
inline Layout layout(std::uint32_t type, int batch_rows) {
    Layout l;
    if (!type || (type & (kNotShapes | k3d))) return l;
    const int row = (type & kColour) ? 2 : 0;  // after the colour's add and multiply rows
    if (type & (kBatch | kInstanced)) {
        if (batch_rows < row + 2) return l;
        l.stride = batch_rows;
    }
    l.row = row;
    return l;
}

struct Done {
    int layers = 0, bands = 0, pictures = 0;  // pieces changed
    bool any() const { return layers || bands || pictures; }
};

// Brings the layers among a draw's pieces to the screen's edges. `rows`: the
// uniform block, `count` rows of four floats.
inline Done stretch(float* rows, int count, const Layout& l, const Screen& s) {
    Done done;
    if (l.row < 0 || !s.other) return done;
    struct Box {
        float x0, x1, y0, y1;  // on the stage, which reaches from -1 to 1 each way, y up
        float *x, *y;
        bool shape;
    };
    const float near_x = 2.0f * kReach / kStageW, near_y = 2.0f * kReach / kStageH;
    Box box[kMostPieces];
    int n = 0;
    for (int at = 0; n < kMostPieces && at + l.row + 2 <= count; at += l.stride) {
        Box& b = box[n++];
        b.x = rows + 4 * (at + l.row);
        b.y = b.x + 4;
        const float ex = kVertexBox * (std::fabs(b.x[0]) + std::fabs(b.x[1])), ey = kVertexBox * (std::fabs(b.y[0]) + std::fabs(b.y[1]));
        b.shape = ex > 0 && ey > 0 && ex <= kLargest && ey <= kLargest;
        b.x0 = (b.x[3] - ex) * s.rx;
        b.x1 = (b.x[3] + ex) * s.rx;
        b.y0 = (b.y[3] - ey) * s.ry;
        b.y1 = (b.y[3] + ey) * s.ry;
        if (s.side > 0 && b.shape && std::fabs(b.x0 - s.side + 1.0f) <= near_x && std::fabs(b.x1 - s.side - 1.0f) <= near_x) {
            b.x[3] -= s.side / s.rx;  // back over the stage
            b.x0 -= s.side;
            b.x1 -= s.side;
        }
        if (!l.stride) break;
    }
    const auto wide = [&](const Box& b) { return b.x0 <= -1.0f + near_x && b.x1 >= 1.0f - near_x; };
    const auto high = [&](const Box& b) { return b.y0 <= -1.0f + near_y && b.y1 >= 1.0f - near_y; };
    const auto scale = [](float* row, float by) {
        for (int k = 0; k < 4; ++k) row[k] *= by;
    };
    // Tiles that fill the stage between them, none of them alone.
    if (n > 1) {
        float area = 0, x0 = 1, x1 = -1, y0 = 1, y1 = -1;
        bool tiles = true;
        for (int i = 0; i < n && tiles; ++i) {
            const Box& b = box[i];
            tiles = b.shape && !(wide(b) && high(b)) && b.x0 >= -1.0f - near_x && b.x1 <= 1.0f + near_x && b.y0 >= -1.0f - near_y && b.y1 <= 1.0f + near_y;
            area += (b.x1 - b.x0) * (b.y1 - b.y0);
            x0 = std::min(x0, b.x0);
            x1 = std::max(x1, b.x1);
            y0 = std::min(y0, b.y0);
            y1 = std::max(y1, b.y1);
        }
        const Box all{x0, x1, y0, y1, nullptr, nullptr, true};
        if (tiles && wide(all) && high(all) && std::fabs(area - 4.0f) < 0.08f) {
            if (s.sy > 1.0f) {
                for (int i = 0; i < n; ++i) {
                    scale(box[i].x, s.sy);
                    scale(box[i].y, s.sy);
                    ++done.pictures;
                }
            }
            return done;
        }
    }
    for (int i = 0; i < n; ++i) {
        const Box& b = box[i];
        if (!b.shape || !wide(b)) continue;
        if (high(b)) {
            scale(b.x, s.sx);
            scale(b.y, s.sy);
            ++done.layers;
            continue;
        }
        if (b.y1 - b.y0 > 2.0f * kBandShare) continue;
        scale(b.x, s.sx);
        const bool bottom = b.y0 <= -1.0f + near_y, top = b.y1 >= 1.0f - near_y;
        if (s.sy > 1.0f && (bottom || top)) {
            // The edge on the stage's goes to the screen's, the other stays.
            // (One that is there already, moved by HUD layout, all but stays.)
            const float stay = (bottom ? b.y1 : b.y0) / s.ry, edge = (bottom ? b.y0 : b.y1) / s.ry, screen = s.sy / s.ry;
            const float to = bottom ? std::min(edge, -screen) : std::max(edge, screen);
            const float by = (to - stay) / (edge - stay);
            scale(b.y, by);
            b.y[3] += stay * (1.0f - by);
        }
        ++done.bands;
    }
    return done;
}

}  // namespace menu_layers
