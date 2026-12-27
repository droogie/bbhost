#version 460
// A blur of the sun shadow's kind for tests/post_tiles_gpu_test.cpp, by the
// game's constants (host/post_tiles.h): the mean of 13 texels' alphas, weighted
// by distance and by how near their depth is to the centre's, cut to half
// precision; the centre's colour as it is.
//
// Compiled offline (tools/build_shaders.sh) into post_tiles_blur_frag.spv.h.
layout(location = 1) in vec4 texcoord;
layout(location = 0) out vec4 colour;
layout(set = 1, binding = 0) uniform texture2D shadow;
layout(set = 1, binding = 1) uniform sampler texels;
layout(set = 1, binding = 2, std140) uniform Blur {
    vec4 c[13];
};

float from_eye(vec4 t) { return -c[0].y / (c[0].x - (t.z + t.y / 255.0 + t.x / 65025.0)); }

void main() {
    const vec4 centre = texture(sampler2D(shadow, texels), texcoord.xy);
    const float z = from_eye(centre);
    float sum = centre.w, weights = 1.0;
    for (int n = 1; n < 13; ++n) {
        const vec4 t = texture(sampler2D(shadow, texels), texcoord.xy + c[n].xy);
        const float off = (from_eye(t) - z) / z;
        const float w = c[n].z * exp(-100.0 * off * off);
        sum += t.w * w;
        weights += w;
    }
    colour = vec4(centre.xyz, uintBitsToFloat(floatBitsToUint(sum / weights) & 0xffffe000u));
}
