#version 460
// One triangle over the whole target (motion_tiles_rest.frag); its depth comes from the viewport.
//
// Compiled offline (tools/build_shaders.sh) into motion_tiles_rest_vert.spv.h.
void main() {
    gl_Position = vec4(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0, 0.0, 1.0);
}
