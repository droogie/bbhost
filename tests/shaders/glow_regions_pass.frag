#version 460
// The glow's three kinds of pass for tests/glow_regions_gpu_test.cpp, by the
// game's constants (host/glow_regions.h): a copy, a blur of 13 texels whose alpha
// is the area's scale of theirs, the addition with its colour scaled; cut to half
// precision as the game's shaders leave their result.
//
// Compiled offline (tools/build_shaders.sh) into glow_regions_pass_frag.spv.h.
layout(constant_id = 0) const int kind = 0;  // glow_regions::Pass::Kind, less the first
layout(location = 0) in vec4 texcoord;
layout(location = 0) out vec4 colour;
layout(set = 1, binding = 0) uniform texture2D source;
layout(set = 1, binding = 1) uniform sampler texels;
layout(set = 1, binding = 2, std140) uniform Glow {
    vec4 taps[13];
    vec4 filtering[2];
    vec4 scale;
};

void main() {
    if (kind == 0) {
        colour = texture(sampler2D(source, texels), texcoord.xy);
        return;
    }
    vec4 sum = vec4(0.0);
    for (int n = 0; n < 13; ++n) sum += taps[n].z * texture(sampler2D(source, texels), filtering[1].xy * taps[n].xy + texcoord.xy);
    sum = kind == 1 ? vec4(sum.xyz, scale.y * sum.w) : vec4(scale.x * sum.xyz, 1.0);
    colour = vec4(unpackHalf2x16(packHalf2x16(sum.xy)), unpackHalf2x16(packHalf2x16(sum.zw)));
}
