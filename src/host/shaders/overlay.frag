#version 450
layout(set = 0, binding = 0) uniform sampler2D atlas;
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_colour;
layout(location = 0) out vec4 out_colour;
void main() {
    // The font atlas is coverage only, read as white with that alpha (its
    // view's swizzle): the colour comes from the vertex. A picture has its own.
    out_colour = v_colour * texture(atlas, v_uv);
}
