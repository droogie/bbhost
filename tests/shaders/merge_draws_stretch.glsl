// The first of the first two draws of tests/merge_draws_gpu_test.cpp where the
// scene has another size than the picture: brought to it by a linear filter, at
// least 0, in all four channels, and put out as 16-bit floats, which its values
// no longer are by themselves.
#extension GL_EXT_spirv_intrinsics : require
spirv_instruction(set = "GLSL.std.450", id = 80) float number_above(float a, float b);
layout(set = 0, binding = 16) uniform texture2D scene;
layout(set = 0, binding = 48) uniform sampler linear_clamp;
layout(location = 0) in vec4 texcoord;
layout(location = 0) out vec4 result;

void main() {
    const vec4 t = textureLod(sampler2D(scene, linear_clamp), texcoord.xy, 0.0);
    result = vec4(put_out(vec2(number_above(0.0, t.r), number_above(0.0, t.g))), put_out(vec2(number_above(0.0, t.b), number_above(0.0, t.a))));
}
