#version 460
// The whole screen's quad, a strip of four corners, as the game draws the glow's
// passes: tests/glow_regions_gpu_test.cpp draws them with it, and again by the
// regions of src/host/shaders/glow_regions.vert.
//
// Compiled offline (tools/build_shaders.sh) into glow_regions_quad_vert.spv.h.
layout(location = 0) out vec4 texcoord;

void main() {
    const vec2 uv = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    texcoord = vec4(uv, 0.0, 1.0);
    gl_Position = vec4(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, 1.0, 1.0);
}
