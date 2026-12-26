#version 460
#extension GL_GOOGLE_include_directive : require
// The scene's copy through a filter (merge_draws_stretch.glsl), its halves made by arithmetic.
//
// Compiled offline (tools/build_shaders.sh) into merge_draws_stretch_frag.spv.h.
#include "merge_draws_halves.glsl"
#include "merge_draws_stretch.glsl"
