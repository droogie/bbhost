// How the draws of tests/merge_draws_gpu_test.cpp put their values out to a
// target of 16-bit floats, two at a time, as the renderer's shaders do
// (src/gcn/half.h): with DEVICE_HALVES by the device's own conversion, toward
// zero, small ones kept; else by arithmetic, with the word that says how the
// targets hold them (bit 0: this one is of 16-bit floats).
#ifdef DEVICE_HALVES
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(capabilities = [4464], 4459, 16);  // DenormPreserve
spirv_execution_mode(capabilities = [4468], 4463, 16);  // RoundingModeRTZ
vec2 put_out(vec2 v) { return vec2(f16vec2(v)); }
#else
#extension GL_EXT_spirv_intrinsics : require
layout(constant_id = 112) const uint targets = 0xffu;
spirv_instruction(set = "GLSL.std.450", id = 79) float number_min(float a, float b);
spirv_instruction(set = "GLSL.std.450", id = 80) float number_max(float a, float b);
float cut(float v) { return uintBitsToFloat(floatBitsToUint(v) & 0xffffe000u); }
float put_one(float v) {
    const float inside = number_min(number_max(v, -65504.0), 65504.0);
    const float ranged = mix(v, cut(inside), abs(v) < uintBitsToFloat(0x7f800000u));  // (selected, not branched on)
    return mix(cut(v), ranged, (targets & 1u) != 0u);
}
vec2 put_out(vec2 v) { return vec2(put_one(v.x), put_one(v.y)); }
#endif
