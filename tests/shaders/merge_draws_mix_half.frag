#version 460
#extension GL_GOOGLE_include_directive : require
// The mix of a pair drawn for both (merge_draws_mix.glsl), its halves made by the device.
//
// Compiled offline (tools/build_shaders.sh) into merge_draws_mix_half_frag.spv.h.
#define DEVICE_HALVES 1
#include "merge_draws_halves.glsl"
#include "merge_draws_mix.glsl"
