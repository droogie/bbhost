#version 460
// The whole screen, as the game draws the two passes of tests/merge_draws_gpu_test.cpp:
// the copy as two triangles, the second pass as one triangle twice the size.
//
// Compiled offline (tools/build_shaders.sh) into merge_draws_quad_vert.spv.h.
layout(constant_id = 0) const bool one_triangle = false;
layout(location = 0) out vec4 texcoord;

void main() {
    const vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    const vec2 p = one_triangle ? vec2(corner.y * 4.0 - 1.0, corner.x * 4.0 - 1.0) : vec2(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0);
    texcoord = vec4(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5, 0.0, 1.0);
    gl_Position = vec4(p, 0.1, 1.0);
}
