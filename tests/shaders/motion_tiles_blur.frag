#version 460
// A pass of a motion blur of the game's kind, for tests/motion_tiles_gpu_test.cpp
// (tests/motion_tiles_test.cpp has the same in C++): a pixel whose motion stays
// below the least is its own texel of the picture; another the mean of it and of
// texels along the motion, those that lie before it or move with it.
//
// Compiled offline (tools/build_shaders.sh) into motion_tiles_blur_frag.spv.h.
layout(set = 0, binding = 0) uniform sampler2D picture;
layout(set = 0, binding = 1) uniform sampler2D velocity;
layout(push_constant) uniform Constants {  // motion_tiles_test::constants, and the texels read on either side
    vec4 speed;
    vec4 stride;
    vec4 least;   // z
    vec4 with;    // x: how much of its motion another has to have, y: how far behind it may lie
    vec4 inside;  // |x|, |y| <= 1 of a place * xy + zw: in the picture
    uint steps;
};
layout(location = 0) in vec4 at;
layout(location = 0) out vec4 texel;

void main() {
    const vec2 uv = at.xy;
    const vec4 base = textureLod(picture, uv, 0.0);
    const vec2 s = textureLod(velocity, uv, 0.0).xy;
    const vec2 v = fma(speed.xy, s, speed.zw);
    texel = base;
    if (!(least.z <= abs(v.x) + abs(v.y))) return;
    const vec2 o = fma(stride.xy, s, stride.zw);
    const float along = with.x * dot(v, v), front = with.y + base.a;
    vec4 sum = base;
    float count = 1.0;
    for (int k = 1; k <= int(steps); ++k) {
        for (int side = -k; side <= k; side += 2 * k) {
            const vec2 p = uv + float(side) * o;
            if (any(greaterThan(abs(fma(inside.xy, p, inside.zw)), vec2(1.0)))) continue;
            const vec4 t = textureLod(picture, p, 0.0);
            const vec2 there = fma(speed.xy, textureLod(velocity, p, 0.0).xy, speed.zw);
            if (t.a >= front || dot(v, there) > along) {
                sum += t;
                count += 1.0;
            }
        }
    }
    texel = sum / count;
}
