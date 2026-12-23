#version 460
// The second of the two draws of tests/merge_draws_gpu_test.cpp, which writes the
// alpha alone: how far out of focus a pixel is, from its depth through a table. A
// colour it works out under a flag goes nowhere, as in the game's shader. The test
// gives it the copy's colour by host/merge_draws.h.
//
// Compiled offline (tools/build_shaders.sh) into merge_draws_second_frag.spv.h.
layout(set = 0, binding = 16) uniform texture2D colour;
layout(set = 0, binding = 17) uniform texture2D depth;
layout(set = 0, binding = 18) uniform texture2D table;
layout(set = 0, binding = 48) uniform sampler linear_clamp;
layout(set = 0, binding = 49) uniform sampler nearest_border;
layout(set = 0, binding = 50) uniform sampler nearest_repeat;
layout(set = 0, binding = 138) uniform Constants {
    vec4 look;   // the depth's scale and offset, the table's row, the flag
    vec4 focus;  // what the table's value is scaled by, and moved
    vec4 tint;
};
layout(location = 0) in vec4 texcoord;
layout(location = 0) out vec4 result;

// Toward zero to a half's ten bits, as the game's hardware stores it.
float half_of(float x) { return uintBitsToFloat(floatBitsToUint(x) & 0xffffe000u); }

void main() {
    vec3 c = vec3(0.0);
    if (look.w == 1.0) c = tint.rgb * textureLod(sampler2D(colour, linear_clamp), texcoord.xy, 0.0).rgb;
    const float d = textureLod(sampler2D(depth, nearest_border), texcoord.xy, 0.0).r;
    const float t = textureLod(sampler2D(table, nearest_repeat), vec2(fma(look.x, d, look.y), look.z), 0.0).r;
    result = vec4(half_of(c.r), half_of(c.g), half_of(c.b), half_of(fma(focus.x, t, focus.y)));
}
