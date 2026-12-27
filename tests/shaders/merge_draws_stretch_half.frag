#version 460
#extension GL_GOOGLE_include_directive : require
// The scene's copy through a filter (merge_draws_stretch.glsl), its halves made by the device.
//
// Compiled offline (tools/build_shaders.sh) into merge_draws_stretch_half_frag.spv.h.
#define DEVICE_HALVES 1
#include "merge_draws_halves.glsl"
#include "merge_draws_stretch.glsl"
