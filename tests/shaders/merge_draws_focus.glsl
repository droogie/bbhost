// The second: the alpha alone, a number times the pixel's depth and another, in
// one fused multiply-add. The colour beside it goes nowhere.
layout(set = 0, binding = 16) uniform texture2D depth;
layout(set = 0, binding = 17) uniform texture2D blurred;
layout(set = 0, binding = 48) uniform sampler nearest;
layout(set = 0, binding = 49) uniform sampler linear;
layout(set = 0, binding = 138) uniform Constants {
    vec4 focus;  // the scale and the offset
};
layout(location = 0) in vec4 texcoord;
layout(location = 0) out vec4 result;

void main() {
    const float d = textureLod(sampler2D(depth, nearest), texcoord.xy, 0.0).r;
    const vec3 c = textureLod(sampler2D(blurred, linear), texcoord.xy, 0.0).rgb;
    result = vec4(put_out(c.rg), put_out(vec2(c.b, fma(focus.x, d, focus.y))));
}
