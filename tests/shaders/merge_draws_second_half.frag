#version 460
#extension GL_GOOGLE_include_directive : require
// The alpha drawn over the scene's copy (merge_draws_second.glsl), its halves made by the device.
//
// Compiled offline (tools/build_shaders.sh) into merge_draws_second_half_frag.spv.h.
#define DEVICE_HALVES 1
#include "merge_draws_halves.glsl"
#include "merge_draws_second.glsl"
