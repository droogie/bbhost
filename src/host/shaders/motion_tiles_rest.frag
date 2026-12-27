#version 460
#extension GL_EXT_samplerless_texture_functions : require
// What the motion blur's first pass left out, put in after all: a pixel of a
// tile it did not draw is the picture's own (host/motion_tiles.h). For a first
// pass whose second is not what was expected; the depth test keeps it off the
// tiles that were drawn.
//
// Compiled offline (tools/build_shaders.sh) into motion_tiles_rest_frag.spv.h.
layout(set = 0, binding = 0) uniform texture2D picture;
layout(location = 0) out vec4 texel;

void main() { texel = texelFetch(picture, ivec2(gl_FragCoord.xy), 0); }
