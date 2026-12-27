#version 460
// The whole screen's quad, a strip of four corners, as the game draws the sun
// shadow's blur: tests/post_tiles_gpu_test.cpp draws both passes with it, and
// again by the tiles of src/host/shaders/post_tiles.vert.
//
// Compiled offline (tools/build_shaders.sh) into post_tiles_quad_vert.spv.h.
layout(location = 1) out vec4 texcoord;

void main() {
    const vec2 uv = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    texcoord = vec4(uv, 0.0, 1.0);
    gl_Position = vec4(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, 1.0, 1.0);
}
