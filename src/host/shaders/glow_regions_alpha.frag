#version 460
// The alpha the glow's addition gives the picture, in the regions the addition is
// not drawn in (BBHOST_GLOW_REGIONS, host/glow_regions.h): its pipeline writes no
// other channel. Drawn where the picture's alpha is not known to be 1 already.
//
// Compiled offline (tools/build_shaders.sh) into glow_regions_alpha_frag.spv.h.
layout(location = 0) out vec4 colour;

void main() { colour = vec4(1.0); }
