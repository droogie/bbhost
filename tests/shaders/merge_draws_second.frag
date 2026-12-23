#version 460
#extension GL_GOOGLE_include_directive : require
// The alpha drawn over the scene's copy (merge_draws_second.glsl), its halves made by arithmetic.
//
// Compiled offline (tools/build_shaders.sh) into merge_draws_second_frag.spv.h.
#include "merge_draws_halves.glsl"
#include "merge_draws_second.glsl"
