// The first draw of tests/merge_draws_gpu_test.cpp's second pair: the scene and
// its blurred picture mixed, by how far out of focus the blurred one's alpha
// says a pixel is, in all four channels.
layout(set = 0, binding = 16) uniform texture2D scene;
layout(set = 0, binding = 17) uniform texture2D blurred;
layout(set = 0, binding = 48) uniform sampler nearest;
layout(set = 0, binding = 49) uniform sampler linear;
layout(location = 0) in vec4 texcoord;
layout(location = 0) out vec4 result;

void main() {
    const vec4 s = textureLod(sampler2D(scene, nearest), texcoord.xy, 0.0), b = textureLod(sampler2D(blurred, linear), texcoord.xy, 0.0);
    const vec4 m = mix(s, b, clamp(b.a, 0.0, 1.0));
    result = vec4(put_out(m.xy), put_out(m.zw));
}
