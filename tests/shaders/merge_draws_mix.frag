#version 460
#extension GL_GOOGLE_include_directive : require
// The mix of a pair drawn for both (merge_draws_mix.glsl), its halves made by arithmetic.
//
// Compiled offline (tools/build_shaders.sh) into merge_draws_mix_frag.spv.h.
#include "merge_draws_halves.glsl"
#include "merge_draws_mix.glsl"
