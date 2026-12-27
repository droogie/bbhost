#version 460
#extension GL_GOOGLE_include_directive : require
// The alpha a pair's second draw writes (merge_draws_focus.glsl), its halves made by arithmetic.
//
// Compiled offline (tools/build_shaders.sh) into merge_draws_focus_frag.spv.h.
#include "merge_draws_halves.glsl"
#include "merge_draws_focus.glsl"
