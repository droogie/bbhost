#version 460
// The motion blur's tiles as depths (BBHOST_MOTION_TILES, host/motion_tiles.h):
// six vertices a tile, two triangles, at half the tile's level - 0 neither pass
// draws it, 1 the first does, 2 both do. The picture starts at 0: a tile of
// level 0 needs no triangle.
//
// Compiled offline (tools/build_shaders.sh) into motion_tiles_mask_vert.spv.h.
layout(set = 0, binding = 1, std430) readonly buffer Marks {
    uint marked;
    uint moving;
    uint all;
    uint unused;
    uint tile[];
};
layout(push_constant) uniform Mask {
    uvec2 size;   // the picture, in pixels
    uint shift;   // a tile's side is 1 << shift of them
    uint across;  // tiles in a row
    uint number;  // the sort's
};

void main() {
    const uint t = uint(gl_VertexIndex) / 6u;
    const uint mark = tile[t];
    const uint level = mark >= number ? 1u + (mark & 1u) : all >= number ? 1u : 0u;
    if (level == 0u) {
        gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);  // all six the same point
        return;
    }
    // The corners of its triangles, x | y << 1: 0 1 2, 2 1 3. The picture's last column and row cut
    // its tiles.
    const uint c = (0xda4u >> (2u * (uint(gl_VertexIndex) % 6u))) & 3u;
    const uvec2 p = min((uvec2(t % across, t / across) + uvec2(c & 1u, c >> 1)) << shift, size);
    gl_Position = vec4(2.0 * vec2(p) / vec2(size) - 1.0, 0.5 * float(level), 1.0);
}
