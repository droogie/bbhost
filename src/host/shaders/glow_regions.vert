#version 460
#extension GL_ARB_shader_viewport_layer_array : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
// The glow's passes drawn only where something glows (BBHOST_GLOW_REGIONS,
// host/glow_regions.h), in place of the game's quad over the whole image: the
// same quad once for each region of the screen, a strip of its four corners with
// what the game's pixel shader takes from its vertex shader - the texture
// coordinates at location 0 - and the number of the viewport whose scissor is
// that region. All the viewports are the draw's own, so every fragment that a
// scissor lets through is the whole quad's.
//
// Sixteen instances a draw, four draws: a draw's first vertex says which sixteen.
// The quad of a region nothing shines in is a point, which covers no pixel - or,
// with `rest`, that of a region something does (glow_regions_alpha.frag). The
// regions' address comes where a tessellated draw's control points come from, in
// the draw's parameters (gcn::StageParams::lds_address).
//
// Compiled offline (tools/build_shaders.sh) into glow_regions_vert.spv.h.
layout(constant_id = 0) const bool rest = false;  // the other regions: those left out
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Regions {
    uint low, high;  // region x + 8 y is bit x + 8 y (shaders/glow_regions.comp)
};
layout(set = 0, binding = 0, std140) uniform Params {
    uvec2 l1_table;
    uvec2 lds_address;
} params;

layout(location = 0) out vec4 texcoord;

void main() {
    Regions regions = Regions(params.lds_address);
    const uint vertex = uint(gl_VertexIndex), corner = vertex & 3u, draw = vertex >> 2;
    const uint word = draw < 2u ? regions.low : regions.high;
    const bool lit = (word >> (16u * (draw & 1u) + uint(gl_InstanceIndex)) & 1u) != 0u;
    // The game's strip: left and right of the top, then of the bottom.
    const vec2 uv = vec2(float(corner & 1u), float(corner >> 1));
    texcoord = vec4(uv, 0.0, 1.0);
    gl_ViewportIndex = gl_InstanceIndex;
    gl_Position = lit != rest ? vec4(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y, 1.0, 1.0) : vec4(0.0, 0.0, 1.0, 1.0);
}
