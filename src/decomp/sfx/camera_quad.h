#pragma once
// The quads an effect fixes in front of the camera to fill the view
// (decomp/sfx/camera_quad.cpp).
#include <algorithm>
#include <cmath>

void decomp_sfx_camera_quad_add();
// How much wider than the game's the view is, from the host's threads: the
// field of view's scale (the setting's), and how far the screen reaches past
// 16:9 at the sides (1 at 16:9 and narrower).
void decomp_sfx_camera_quad_fov(float scale);
void decomp_sfx_camera_quad_shape(float wider);

namespace sfx_camera_quad {

// The game's own view: 43 degrees high (LockCamParam's camFovY; at most 48,
// where it clamps it) on a 16:9 screen, half of it a metre ahead.
constexpr float kHalfHeight = 0.3939f, kHalfWidth = kHalfHeight * 16.0f / 9.0f;

// What a point's place across the view and up it is multiplied by to be at
// the same place on the screen in the wider view. By the clamp's 48 degrees:
// at 43 it is up to 5% more, which a quad larger than the view hides.
struct Widen {
    float x = 1.0f, y = 1.0f;
    bool any() const { return x > 1.0005f || y > 1.0005f; }
};
inline Widen widen(float fov_scale, float wider) {
    constexpr float kHalf = 24.0f * 3.14159265f / 180.0f, kMost = 80.0f * 3.14159265f / 180.0f;
    Widen w;
    if (fov_scale > 1.0f) w.y = std::tan(std::min(kHalf * fov_scale, kMost)) / std::tan(kHalf);
    w.x = w.y * std::max(1.0f, wider);
    return w;
}

// Whether a quad w x h metres, facing the camera from x across, y up and z
// ahead of it, fills the game's own view (within a tenth): one that does was
// made to, one that does not is seen whole and stays as it is.
inline bool fills_view(float x, float y, float z, float w, float h) {
    if (!(z > 0.1f)) return false;
    return w * 0.5f - std::fabs(x) >= 0.9f * z * kHalfWidth && h * 0.5f - std::fabs(y) >= 0.9f * z * kHalfHeight;
}

}  // namespace sfx_camera_quad
