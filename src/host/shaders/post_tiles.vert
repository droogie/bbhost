#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
// The tiles of the sun shadow's blur (BBHOST_POST_TILES, host/post_tiles.h), in
// place of the game's quad over the whole image: six vertices a tile of the
// pass's list, two triangles, with what the game's pixel shader takes from the
// quad's vertex shader - the texture coordinates at location 1. The list's
// address comes where a tessellated draw's control points come from, in the
// draw's parameters (gcn::StageParams::lds_address).
//
// Compiled offline (tools/build_shaders.sh) into post_tiles_vert.spv.h.
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer List {
    uvec2 size;    // the image, in pixels
    uvec2 unused;
    uint tile[];   // x | y << 16
};
layout(set = 0, binding = 0, std140) uniform Params {
    uvec2 l1_table;
    uvec2 lds_address;
} params;

layout(location = 1) out vec4 texcoord;

void main() {
    List list = List(params.lds_address);
    const uint t = list.tile[gl_VertexIndex / 6];
    // The corners of its triangles, x | y << 1: 0 1 2, 2 1 3.
    const uint c = (0xda4u >> (2u * (uint(gl_VertexIndex) % 6u))) & 3u;
    // The image's last column and row cut its tiles. Two tiles that share a
    // corner compute it the same way: no pixel between them is drawn twice or
    // left out.
    const uvec2 p = min((uvec2(t & 0xffffu, t >> 16) + uvec2(c & 1u, c >> 1)) * 8u, list.size);
    const vec2 uv = vec2(p) / vec2(list.size);
    texcoord = vec4(uv, 0.0, 1.0);
    gl_Position = vec4(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, 1.0, 1.0);
}
