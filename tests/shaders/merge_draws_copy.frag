#version 460
#extension GL_EXT_spirv_intrinsics : require
// The first of the two draws of tests/merge_draws_gpu_test.cpp: the scene's own
// texel, at least 0, in all four channels, as the game's copy makes it.
//
// Compiled offline (tools/build_shaders.sh) into merge_draws_copy_frag.spv.h.
spirv_instruction(set = "GLSL.std.450", id = 80) float number_max(float a, float b);
layout(set = 0, binding = 16) uniform texture2D scene;
layout(set = 0, binding = 50) uniform sampler nearest_repeat;
layout(location = 0) in vec4 texcoord;
layout(location = 0) out vec4 result;

void main() {
    const vec4 t = textureLod(sampler2D(scene, nearest_repeat), texcoord.xy, 0.0);
    result = vec4(number_max(0.0, t.r), number_max(0.0, t.g), number_max(0.0, t.b), number_max(0.0, t.a));
}
