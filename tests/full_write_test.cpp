// Whether a draw writes every pixel of a colour target (host/full_write.h):
// each state rule alone, then the geometry - a rectangle list, a strip and a
// list of two triangles, one large triangle - covering the square, short of it
// by a hair, crossed, degenerate, behind the eye and past the depth range.
#include "host/full_write.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>

namespace {

int g_failures = 0;
#define CHECK_EQ(a, b)                                                                                                   \
    do {                                                                                                                 \
        const int a_ = (a), b_ = (b);                                                                                    \
        if (a_ != b_) {                                                                                                  \
            std::fprintf(stderr, "%s:%d: %s is %s (%d), wanted %s (%d)\n", __FILE__, __LINE__, #a, full_write::fail_name(a_), a_, \
                         full_write::fail_name(b_), b_);                                                                 \
            ++g_failures;                                                                                                \
        }                                                                                                                \
    } while (0)

using full_write::Input;

// A full-target draw that passes every state rule: 1920x1080, every channel, the viewport and scissor its size.
Input base() {
    Input in;
    in.width = 1920;
    in.height = 1080;
    in.mask = 0xf;
    in.channels = 0xf;
    in.vp_w = 1920;
    in.vp_h = 1080;
    in.sc_w = 1920;
    in.sc_h = 1080;
    in.known_vs = true;
    return in;
}
void verts(Input& in, int prim, std::initializer_list<std::initializer_list<float>> v) {
    in.prim = prim;
    in.vertices = 0;
    for (const auto& p : v) {
        int k = 0;
        for (float c : p) in.pos[in.vertices][k++] = c;
        if (k == 2) {
            in.pos[in.vertices][2] = 0.5f;
            in.pos[in.vertices][3] = 1.0f;
        }
        ++in.vertices;
    }
}

void state_rules() {
    Input in = base();
    verts(in, full_write::kPrimRectList, {{-1, -1}, {1, -1}, {-1, 1}});
    CHECK_EQ(full_write::check(in), full_write::kNone);
    { Input t = in; t.mask = 0x7; CHECK_EQ(full_write::check(t), full_write::kMask); }
    { Input t = in; t.mask = 0x7; t.channels = 0x7; CHECK_EQ(full_write::check(t), full_write::kNone); }  // an RGB format
    { Input t = in; t.blend = true; CHECK_EQ(full_write::check(t), full_write::kBlend); }
    { Input t = in; t.depth_rejects = true; CHECK_EQ(full_write::check(t), full_write::kDepth); }
    { Input t = in; t.stencil = true; CHECK_EQ(full_write::check(t), full_write::kStencil); }
    { Input t = in; t.bounds = true; CHECK_EQ(full_write::check(t), full_write::kBounds); }
    { Input t = in; t.coverage = true; CHECK_EQ(full_write::check(t), full_write::kCoverage); }
    { Input t = in; t.discard = true; CHECK_EQ(full_write::check(t), full_write::kDiscard); }
    { Input t = in; t.branches = true; CHECK_EQ(full_write::check(t), full_write::kBranches); }
    { Input t = in; t.raster_kill = true; CHECK_EQ(full_write::check(t), full_write::kRasterKill); }
    { Input t = in; t.cull = true; CHECK_EQ(full_write::check(t), full_write::kCull); }
    { Input t = in; t.solid = false; CHECK_EQ(full_write::check(t), full_write::kFill); }
    { Input t = in; t.layers = 6; CHECK_EQ(full_write::check(t), full_write::kLayers); }
    { Input t = in; t.vp_w = 1919; CHECK_EQ(full_write::check(t), full_write::kViewport); }
    { Input t = in; t.vp_x = 1; CHECK_EQ(full_write::check(t), full_write::kViewport); }
    { Input t = in; t.vp_y = 1080; t.vp_h = -1080; CHECK_EQ(full_write::check(t), full_write::kNone); }  // a flipped viewport
    { Input t = in; t.vp_x = -10; t.vp_w = 1940; CHECK_EQ(full_write::check(t), full_write::kNone); }   // larger than the target
    { Input t = in; t.sc_h = 1079; CHECK_EQ(full_write::check(t), full_write::kScissor); }
    { Input t = in; t.sc_y = 1; CHECK_EQ(full_write::check(t), full_write::kScissor); }
    { Input t = in; t.known_vs = false; CHECK_EQ(full_write::check(t), full_write::kShader); }
    { Input t = in; t.simple = false; CHECK_EQ(full_write::check(t), full_write::kPrimitive); }
    // The render area (the smallest attachment), a texture at the target, a pipeline variant not built, bytes not known.
    { Input t = in; t.area_w = 1919; CHECK_EQ(full_write::check(t), full_write::kArea); }
    { Input t = in; t.area_h = 1079; CHECK_EQ(full_write::check(t), full_write::kArea); }
    { Input t = in; t.area_w = 3840; t.area_h = 2160; CHECK_EQ(full_write::check(t), full_write::kNone); }  // larger attachments
    { Input t = in; t.feedback = true; CHECK_EQ(full_write::check(t), full_write::kFeedback); }
    { Input t = in; t.variant_unknown = true; CHECK_EQ(full_write::check(t), full_write::kVariant); }
    { Input t = in; t.bytes_unknown = true; CHECK_EQ(full_write::check(t), full_write::kBytes); }
    // The state alone (full_write::state), for a caller with a rule of its own for the shaders and the geometry (the sun
    // shadow's blur by tiles): the same answers up to them, none from them on.
    CHECK_EQ(full_write::state(in), full_write::kNone);
    { Input t = in; t.known_vs = false; t.simple = false; t.bytes_unknown = true; t.vertices = 0; CHECK_EQ(full_write::state(t), full_write::kNone); }
    { Input t = in; t.mask = 0x7; CHECK_EQ(full_write::state(t), full_write::kMask); }
    { Input t = in; t.blend = true; CHECK_EQ(full_write::state(t), full_write::kBlend); }
    { Input t = in; t.cull = true; CHECK_EQ(full_write::state(t), full_write::kCull); }
    { Input t = in; t.vp_w = 1919; CHECK_EQ(full_write::state(t), full_write::kViewport); }
    { Input t = in; t.sc_h = 1079; CHECK_EQ(full_write::state(t), full_write::kScissor); }
    { Input t = in; t.area_w = 1919; CHECK_EQ(full_write::state(t), full_write::kArea); }
    { Input t = in; t.variant_unknown = true; CHECK_EQ(full_write::state(t), full_write::kVariant); }
    {
        Input t = in;  // bytes not known and the geometry short: the geometry is said first
        t.bytes_unknown = true;
        verts(t, full_write::kPrimRectList, {{-1, -1}, {0.5f, -1}, {-1, 1}});
        CHECK_EQ(full_write::check(t), full_write::kGeometry);
    }
}

void geometry_cases() {
    Input in = base();
    // Rectangle lists.
    verts(in, full_write::kPrimRectList, {{-1, -1}, {1, -1}, {-1, 1}});
    CHECK_EQ(full_write::check(in), full_write::kNone);
    verts(in, full_write::kPrimRectList, {{-1, 1}, {1, 1}, {-1, -1}});  // the other way up
    CHECK_EQ(full_write::check(in), full_write::kNone);
    verts(in, full_write::kPrimRectList, {{-1, -1}, {0.9999f, -1}, {-1, 1}});  // a hair short
    CHECK_EQ(full_write::check(in), full_write::kGeometry);
    verts(in, full_write::kPrimRectList, {{-2, -2}, {2, -2}, {-2, 2}});  // larger
    CHECK_EQ(full_write::check(in), full_write::kNone);
    verts(in, full_write::kPrimRectList, {{-1, -1}, {1, -1}, {1, -1}});  // degenerate
    CHECK_EQ(full_write::check(in), full_write::kGeometry);
    // Strips of two triangles.
    verts(in, full_write::kPrimTriangleStrip, {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}});
    CHECK_EQ(full_write::check(in), full_write::kNone);
    verts(in, full_write::kPrimTriangleStrip, {{-1, -1}, {1, 1}, {1, -1}, {-1, 1}});  // crossed: the shared edge is a side
    CHECK_EQ(full_write::check(in), full_write::kGeometry);
    verts(in, full_write::kPrimTriangleStrip, {{-1, -1}, {1, -1}, {-1, 0.5f}, {1, 0.5f}});  // the top left out
    CHECK_EQ(full_write::check(in), full_write::kGeometry);
    // Lists.
    verts(in, full_write::kPrimTriangleList, {{-1, -1}, {1, -1}, {-1, 1}, {1, -1}, {1, 1}, {-1, 1}});
    CHECK_EQ(full_write::check(in), full_write::kNone);
    verts(in, full_write::kPrimTriangleList, {{-1, -1}, {1, -1}, {-1, 1}, {1, -1}, {1, 1}, {0, 1}});  // a gap at the top
    CHECK_EQ(full_write::check(in), full_write::kGeometry);
    verts(in, full_write::kPrimTriangleList, {{-1, -1}, {3, -1}, {-1, 3}});  // one large triangle
    CHECK_EQ(full_write::check(in), full_write::kNone);
    verts(in, full_write::kPrimTriangleStrip, {{-1, -1}, {-1, 3}, {3, -1}});  // the same as a strip of three (YEBIS's)
    CHECK_EQ(full_write::check(in), full_write::kNone);
    verts(in, full_write::kPrimTriangleStrip, {{-1, -1}, {-1, 2.9f}, {3, -1}});  // its long side short of the far corner
    CHECK_EQ(full_write::check(in), full_write::kGeometry);
    verts(in, full_write::kPrimTriangleStrip, {{-1, -1}, {1, -1}});  // two vertices of a strip
    CHECK_EQ(full_write::check(in), full_write::kPrimitive);
    verts(in, full_write::kPrimTriangleList, {{-1, -1}, {1, -1}, {-1, 1}});  // half the square
    CHECK_EQ(full_write::check(in), full_write::kGeometry);
    verts(in, full_write::kPrimTriangleList, {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}});  // four vertices of a list
    CHECK_EQ(full_write::check(in), full_write::kPrimitive);
    verts(in, full_write::kPrimOther, {{-1, -1}, {1, -1}, {-1, 1}});
    CHECK_EQ(full_write::check(in), full_write::kPrimitive);
    // Clip space: w and the depth range.
    verts(in, full_write::kPrimRectList, {{-2, -2, 0.5f, 2}, {2, -2, 0.5f, 2}, {-2, 2, 0.5f, 2}});  // w = 2
    CHECK_EQ(full_write::check(in), full_write::kNone);
    verts(in, full_write::kPrimRectList, {{-1, -1, 0.5f, 0}, {1, -1, 0.5f, 1}, {-1, 1, 0.5f, 1}});
    CHECK_EQ(full_write::check(in), full_write::kClip);
    verts(in, full_write::kPrimRectList, {{-1, -1, 1.5f, 1}, {1, -1, 0.5f, 1}, {-1, 1, 0.5f, 1}});
    CHECK_EQ(full_write::check(in), full_write::kClip);
    in.depth_clamp = true;
    CHECK_EQ(full_write::check(in), full_write::kNone);
    in.depth_clamp = false;
    verts(in, full_write::kPrimRectList, {{-1, -1, -0.1f, 1}, {1, -1, 0.5f, 1}, {-1, 1, 0.5f, 1}});
    CHECK_EQ(full_write::check(in), full_write::kClip);
}

// B1's texel mapping: the game's quad (a strip over the square, uv (0,0) at the top left) on a flipped viewport and on a
// plain one with v the other way, over sizes; a half-texel offset, the coordinates scaled, v not flipped with the viewport.
void texel_mapping() {
    for (std::uint32_t size : {1u, 2u, 3u, 7u, 64u, 320u, 640u, 1080u, 1920u, 2160u, 3840u, 4096u}) {
        Input in = base();
        in.width = size;
        in.height = size / 2 + 1;
        verts(in, full_write::kPrimTriangleStrip, {{-1, 1}, {1, 1}, {-1, -1}, {1, -1}});
        for (std::uint32_t v = 0; v < 4; ++v) in.pos[v][2] = 1.0f;
        const float flipped[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};    // y = +1 at the top row
        const float plain[4][2] = {{0, 1}, {1, 1}, {0, 0}, {1, 0}};      // y = +1 at the bottom row
        in.vp_x = 0;
        in.vp_w = static_cast<float>(in.width);
        in.vp_y = static_cast<float>(in.height);
        in.vp_h = -static_cast<float>(in.height);
        CHECK_EQ(full_write::texel_exact(in, flipped), 1);
        CHECK_EQ(full_write::texel_exact(in, plain), 0);
        in.vp_y = 0;
        in.vp_h = static_cast<float>(in.height);
        CHECK_EQ(full_write::texel_exact(in, plain), 1);
        CHECK_EQ(full_write::texel_exact(in, flipped), 0);
        float half[4][2], scaled[4][2];
        for (int v = 0; v < 4; ++v) {
            half[v][0] = plain[v][0] + 0.5f / static_cast<float>(in.width);
            half[v][1] = plain[v][1];
            scaled[v][0] = plain[v][0] * 0.5f;
            scaled[v][1] = plain[v][1];
        }
        CHECK_EQ(full_write::texel_exact(in, half), 0);
        CHECK_EQ(full_write::texel_exact(in, scaled), 0);
        CHECK_EQ(full_write::texel_known(in, plain, in.width, in.height), 1);
        CHECK_EQ(full_write::texel_known(in, half, in.width, in.height), 0);
        CHECK_EQ(full_write::texel_known(in, plain, 0, in.height), 0);
        in.pos[1][3] = 2.0f;  // w not 1: not linear in the window
        CHECK_EQ(full_write::texel_exact(in, plain), 0);
    }
    // One triangle over the screen, as the game draws its passes: made from the size in floats, its far corner is a unit in the
    // last place off at 1920 and at 3840 across. What counts is how far off that leaves the picture's own pixels.
    const auto one = [&](std::uint32_t w, std::uint32_t h, float far_x, float far_y, float u0, float u2, int prim = full_write::kPrimTriangleList) {
        Input in = base();
        in.width = w;
        in.height = h;
        in.vp_x = 0;
        in.vp_y = static_cast<float>(h);
        in.vp_w = static_cast<float>(w);
        in.vp_h = -static_cast<float>(h);
        verts(in, prim, {{-1, -1}, {-1, far_y}, {far_x, -1}});
        const float uv[3][2] = {{u0, 1}, {u0, -1}, {u2, 1}};
        return full_write::off_over_target(in, uv);
    };
    for (const std::uint32_t w : {1920u, 3840u}) {
        const std::uint32_t h = w * 9 / 16;
        CHECK_EQ(one(w, h, 3.0f, 3.0f, 0.0f, 2.0f) < 1e-12, 1);
        const double across = one(w, h, 3.00000024f, 3.0f, 0.0f, 2.0f), down = one(w, h, 3.0f, 3.00000024f, 0.0f, 2.0f);
        CHECK_EQ(across > 5.9e-8 && across < 6.1e-8, 1);  // (half of the corner's 1.2e-7)
        CHECK_EQ(down > 5.9e-8 && down < 6.1e-8, 1);
        CHECK_EQ(one(w, h, 3.00000048f, 3.0f, 0.0f, 2.0f) > 1e-7, 1);  // two units
        CHECK_EQ(one(w, h, 3.0f, 3.0f, 1.5e-7f, 2.0f) > 1e-7, 1);      // the picture's own left edge off
        CHECK_EQ(std::isinf(one(w, h, -1.0f, 3.0f, 0.0f, 2.0f)), 1);   // no area
        CHECK_EQ(std::isinf(one(w, h, 3.0f, 3.0f, 0.0f, std::numeric_limits<float>::quiet_NaN())), 1);
    }
    // A rectangle list's fourth corner is off by what the two beside it are together.
    {
        Input in = base();
        in.width = 1920;
        in.height = 1080;
        in.vp_x = in.vp_y = 0;
        in.vp_w = 1920;
        in.vp_h = 1080;
        verts(in, full_write::kPrimRectList, {{-1, -1}, {1, -1}, {-1, 1}});
        const float uv[3][2] = {{0, 0}, {1.0f, 8e-8f}, {0, 1.0000001f}};
        CHECK_EQ(full_write::texel_exact(in, uv, 1.5e-7), 0);
        CHECK_EQ(full_write::texel_exact(in, uv, 2.1e-7), 1);
    }
    // Any triangle over the target: no pixel's centre is further off than told, and one at the edge almost that far.
    std::uint32_t seed = 12;
    const auto lot = [&] {  // -1 to 1
        seed = seed * 1664525u + 1013904223u;
        return static_cast<double>(seed >> 8) / (1 << 23) - 1.0;
    };
    int near = 0;
    for (int round = 0; round < 400; ++round) {
        constexpr int W = 96, H = 54;
        Input in = base();
        in.width = W;
        in.height = H;
        in.vp_x = in.vp_y = 0;
        in.vp_w = W;
        in.vp_h = H;
        const double p[3][2] = {{-1.5 + 0.4 * lot(), -1.5 + 0.4 * lot()}, {-1.5 + 0.4 * lot(), 5 + lot()}, {5 + lot(), -1.5 + 0.4 * lot()}};
        verts(in, full_write::kPrimTriangleList, {{static_cast<float>(p[0][0]), static_cast<float>(p[0][1])}, {static_cast<float>(p[1][0]), static_cast<float>(p[1][1])},
                                                   {static_cast<float>(p[2][0]), static_cast<float>(p[2][1])}});
        float uv[3][2];
        for (int v = 0; v < 3; ++v)
            for (int axis = 0; axis < 2; ++axis) uv[v][axis] = static_cast<float>((in.pos[v][axis] + 1.0) / 2.0 + 0.01 * lot());
        const double told = full_write::off_over_target(in, uv);
        double most = 0;
        // Each pixel's centre from the plane through the three corners' coordinates: by the two edges from the first.
        const double e1[2] = {in.pos[1][0] - static_cast<double>(in.pos[0][0]), in.pos[1][1] - static_cast<double>(in.pos[0][1])};
        const double e2[2] = {in.pos[2][0] - static_cast<double>(in.pos[0][0]), in.pos[2][1] - static_cast<double>(in.pos[0][1])};
        const double det = e1[0] * e2[1] - e1[1] * e2[0];
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const double own[2] = {(x + 0.5) / W, (y + 0.5) / H};
                const double d[2] = {own[0] * 2 - 1 - in.pos[0][0], own[1] * 2 - 1 - in.pos[0][1]};
                const double a = (d[0] * e2[1] - d[1] * e2[0]) / det, b = (e1[0] * d[1] - e1[1] * d[0]) / det;
                for (int axis = 0; axis < 2; ++axis) {
                    const double c = uv[0][axis] + a * (static_cast<double>(uv[1][axis]) - uv[0][axis]) + b * (static_cast<double>(uv[2][axis]) - uv[0][axis]);
                    most = std::max(most, std::fabs(c - own[axis]));
                }
            }
        }
        CHECK_EQ(most <= told * (1 + 1e-9), 1);
        near += most > 0.95 * told;
    }
    CHECK_EQ(near > 380, 1);
    // An image of another size: where it is said to be known, no coordinate a rounding could give finds another texel.
    int known = 0, unknown = 0;
    for (std::uint32_t size : {4u, 720u, 800u, 1080u, 1280u, 1440u, 1920u, 2560u}) {
        for (std::uint32_t texels = 1; texels <= size + size / 2; ++texels) {
            Input in = base();
            in.width = in.height = size;
            in.vp_x = in.vp_y = 0;
            in.vp_w = in.vp_h = static_cast<float>(size);
            verts(in, full_write::kPrimTriangleStrip, {{-1, 1}, {1, 1}, {-1, -1}, {1, -1}});
            const float plain[4][2] = {{0, 1}, {1, 1}, {0, 0}, {1, 0}};
            if (!full_write::texel_known(in, plain, texels, size)) {
                ++unknown;
                continue;
            }
            ++known;
            int moved = 0;
            for (std::uint32_t x = 0; x < size; ++x) {
                const double at = (x + 0.5) * texels / size;
                const int texel = static_cast<int>((static_cast<float>(x) + 0.5f) * (static_cast<float>(texels) / static_cast<float>(size)));
                for (const double off : {-1.0 / 64, -1.0 / 256, 0.0, 1.0 / 256, 1.0 / 64}) moved += static_cast<int>(std::floor(at + off)) != texel;
            }
            CHECK_EQ(moved, 0);
        }
    }
    CHECK_EQ(known > 8 && unknown > known, 1);
    const auto fits = [&](std::uint32_t W, std::uint32_t H, std::uint32_t w, std::uint32_t h) {
        Input in = base();
        in.width = W;
        in.height = H;
        in.vp_x = in.vp_y = 0;
        in.vp_w = static_cast<float>(W);
        in.vp_h = static_cast<float>(H);
        verts(in, full_write::kPrimTriangleStrip, {{-1, 1}, {1, 1}, {-1, -1}, {1, -1}});
        const float plain[4][2] = {{0, 1}, {1, 1}, {0, 0}, {1, 0}};
        return full_write::texel_known(in, plain, w, h) ? 1 : 0;
    };
    CHECK_EQ(fits(1280, 800, 960, 600), 1);
    CHECK_EQ(fits(1920, 1080, 960, 540), 1);
    CHECK_EQ(fits(1920, 1080, 1280, 720), 0);
    CHECK_EQ(fits(1280, 800, 1280, 600), 1);
}

// Another size through a linear filter: where it is said to be steady, no coordinate as far off as an interpolation may end finds
// another step of the filter, or another texel.
void filtered_sizes() {
    const float plain[4][2] = {{0, 1}, {1, 1}, {0, 0}, {1, 0}};
    const auto over = [&](std::uint32_t W, std::uint32_t H) {
        Input in = base();
        in.width = W;
        in.height = H;
        in.vp_x = in.vp_y = 0;
        in.vp_w = static_cast<float>(W);
        in.vp_h = static_cast<float>(H);
        verts(in, full_write::kPrimTriangleStrip, {{-1, 1}, {1, 1}, {-1, -1}, {1, -1}});
        return in;
    };
    int steady = 0, not_steady = 0;
    for (std::uint32_t size : {4u, 720u, 800u, 1080u, 1280u, 1440u, 1920u, 2560u, 3840u, 5120u}) {
        const Input in = over(size, size);
        for (std::uint32_t texels = 1; texels <= size + size / 2; texels += size < 1000 ? 1 : 7) {
            // (each way by itself, the other one's at the picture's own size, which is steady)
            const bool across = full_write::filter_steady(in, plain, texels, size), down = full_write::filter_steady(in, plain, size, texels);
            CHECK_EQ(across, down);
            int moved = 0;
            for (std::uint32_t x = 0; x < size; ++x) {
                const double u = (x + 0.5) / size;
                const auto step = [&](double v) { return std::floor((v * texels - 0.5) * 256 + 0.5); };
                moved += step(u - 4.9e-7) != step(u + 4.9e-7);
            }
            if (across) CHECK_EQ(moved, 0);
            across ? ++steady : ++not_steady;
        }
    }
    CHECK_EQ(steady > 100 && not_steady > steady, 1);
    const auto fits = [&](std::uint32_t W, std::uint32_t H, std::uint32_t w, std::uint32_t h) {
        return full_write::filter_steady(over(W, H), plain, w, h) ? 1 : 0;
    };
    CHECK_EQ(fits(1280, 800, 960, 600), 1);
    CHECK_EQ(fits(1280, 800, 640, 400), 1);
    CHECK_EQ(fits(1280, 800, 1280, 800), 1);
    // The size itself: up to 4K, not above it (an RTX 4070 finds another step there: kApart).
    CHECK_EQ(fits(3840, 2160, 3840, 2160), 1);
    CHECK_EQ(fits(2160, 3840, 2160, 3840), 1);
    CHECK_EQ(fits(4096, 2160, 4096, 2160), 0);
    CHECK_EQ(fits(5120, 2160, 5120, 2160), 0);
    CHECK_EQ(fits(2160, 5120, 2160, 5120), 0);
    CHECK_EQ(fits(3840, 2160, 2880, 1620), 1);
    CHECK_EQ(fits(1920, 1080, 1280, 720), 1);
    CHECK_EQ(fits(3840, 2160, 2560, 1440), 0);  // (two thirds: a sixth of a step from the middle, too near at that size)
    CHECK_EQ(fits(1280, 800, 853, 533), 0);
    CHECK_EQ(fits(1280, 800, 0, 600), 0);
    // Coordinates that are not the pixel's own place to a ten-millionth.
    float off[4][2];
    std::memcpy(off, plain, sizeof(off));
    off[1][0] += 5e-7f;
    CHECK_EQ(full_write::texel_exact(over(1280, 800), off), 1);
    CHECK_EQ(full_write::filter_steady(over(1280, 800), off, 960, 600), 0);
}

}  // namespace

int main() {
    state_rules();
    geometry_cases();
    texel_mapping();
    filtered_sizes();
    if (g_failures) {
        std::fprintf(stderr, "full_write_test: %d failures\n", g_failures);
        return 1;
    }
    std::printf("full_write_test: ok\n");
    return 0;
}
