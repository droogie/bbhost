#version 450
// Screen space reflections, the composite (host/ssr_pass.cpp): the trace's
// half-size result brought up to the scene and added to it, over the light
// composite's own picture. Each scene pixel takes the trace texels around it
// that lie on its own surface - by view distance and by normal - so a
// reflection does not bleed across an edge. What is added is the difference
// the game's own ambient pass would have made had it been handed this
// reflection in place of the cube map's: its Fresnel term and its occlusion
// on the reflection, less the cube map's share - and no more of that than is
// in the pixel.
layout(set = 0, binding = 0) uniform texture2D trace_tex;     // ssr_trace.comp: radiance, confidence
layout(set = 0, binding = 1) uniform texture2D depth_tex;
layout(set = 0, binding = 2) uniform texture2D normal_tex;
layout(set = 0, binding = 3) uniform texture2D gloss_tex;
layout(set = 0, binding = 4) uniform texture2D spec_tex;      // sqrt of the specular colour
layout(set = 0, binding = 5) uniform texture2D ao_tex;        // the ambient pass's occlusion
layout(set = 0, binding = 6) uniform texture2D env_tex;       // the ambient pass's cube-map specular
layout(set = 0, binding = 7) uniform texture2D radiance_tex;  // the scene as the trace saw it
layout(set = 0, binding = 8) uniform sampler nearest_s;
layout(set = 0, binding = 9) uniform sampler linear_s;
layout(push_constant) uniform Params {
    vec4 proj;        // tan_x, tan_y, a, r2w
    vec4 r0, r1, r2;  // view to world, rows
    vec4 size;        // the scene's w, h; the trace's w, h
    vec4 opt;         // strength, 1: the ambient pass's occlusion and cube map are bound, a test's view, 1: the right half only
} p;
layout(location = 0) out vec4 out_colour;

const float kSky = 60000.0;

float view_z(const float raw) {
    const float d = p.proj.w / (raw - p.proj.z);
    return d > 0.0 && d < kSky ? d : 65000.0;
}
float z_at(const ivec2 at) { return view_z(texelFetch(sampler2D(depth_tex, nearest_s), clamp(at, ivec2(0), ivec2(p.size.xy) - 1), 0).r); }
vec3 normal_at(const ivec2 at) {
    const vec3 n = texelFetch(sampler2D(normal_tex, nearest_s), clamp(at, ivec2(0), ivec2(p.size.xy) - 1), 0).xyz * 2.0 - 1.0;
    return dot(n, n) > 1e-6 ? normalize(n) : vec3(0.0, 1.0, 0.0);
}

void main() {
    const ivec2 xy = ivec2(gl_FragCoord.xy);
    const vec2 uv = gl_FragCoord.xy / p.size.xy;
    if (p.opt.w > 0.5 && uv.x < 0.5) discard;  // (a test: the left half without reflections, beside the right with)
    const float gloss = texelFetch(sampler2D(gloss_tex, nearest_s), xy, 0).x;
    const float z = z_at(xy);
    const vec3 n = normal_at(xy);
    if (p.opt.z > 1.5) {
        // Tests, added to a scene that is mostly dark: 2 the gloss (green) and the trace's confidence (red), 3 the
        // normal, 4 the view distance in bands of 4 m, 5 the trace's colour wherever it found anything.
        const vec4 t = texelFetch(sampler2D(trace_tex, nearest_s), clamp(ivec2(uv * p.size.zw), ivec2(0), ivec2(p.size.zw) - 1), 0);
        if (p.opt.z < 2.5) out_colour = vec4(t.a * 2.0, gloss, 0.0, 0.0);
        else if (p.opt.z < 3.5) out_colour = vec4(n * 0.5 + 0.5, 0.0);
        else if (p.opt.z < 4.5) out_colour = vec4(vec3(z >= kSky ? 0.0 : fract(z * 0.25)), 0.0);
        else out_colour = vec4(t.a > 0.0 ? t.rgb : vec3(0.0), 0.0);
        return;
    }
    if (gloss < 0.30) discard;
    if (z >= kSky) discard;

    // The four trace texels around this pixel, each weighed by how near its own surface is to this one's.
    const vec2 at = uv * p.size.zw - 0.5;
    const ivec2 base = ivec2(floor(at));
    const vec2 f = at - vec2(base);
    const ivec2 last = ivec2(p.size.zw) - 1;
    vec4 sum = vec4(0.0), nearest = vec4(0.0);
    float weights = 0.0, nearest_gap = 1e9;
    for (int k = 0; k < 4; ++k) {
        const ivec2 o = ivec2(k & 1, k >> 1);
        const ivec2 t = clamp(base + o, ivec2(0), last);
        const vec4 s = texelFetch(sampler2D(trace_tex, nearest_s), t, 0);
        const ivec2 its = ivec2((vec2(t) + 0.5) / p.size.zw * p.size.xy);
        const float gap = abs(z_at(its) - z) / z;
        if (gap < nearest_gap) {
            nearest_gap = gap;
            nearest = s;
        }
        if (gap > 0.30) continue;
        const float facing = max(dot(n, normal_at(its)), 0.0);
        const float w = (o.x == 1 ? f.x : 1.0 - f.x) * (o.y == 1 ? f.y : 1.0 - f.y) * exp(-56.0 * gap * gap) * facing * facing * facing * facing;
        sum += s * w;
        weights += w;
    }
    const vec4 ssr = weights > 1e-4 ? sum / weights : nearest;
    if (ssr.a <= 0.002) discard;
    if (p.opt.z > 0.5) {  // (a test: the reflection alone)
        out_colour = vec4(ssr.rgb * ssr.a, 0.0);
        return;
    }

    // The ambient pass's terms: Fresnel from the specular colour and the view angle, sharper the glossier.
    const vec2 ndc = uv * 2.0 - 1.0;
    const vec3 dir = normalize(vec3(ndc.x * p.proj.x, -ndc.y * p.proj.y, 1.0));
    const vec3 to_eye = -vec3(dot(p.r0.xyz, dir), dot(p.r1.xyz, dir), dot(p.r2.xyz, dir));
    const float n_v = clamp(dot(n, to_eye), 0.0, 1.0);
    const vec3 root = texelFetch(sampler2D(spec_tex, nearest_s), xy, 0).rgb;
    const vec3 f0 = root * root;
    const float grazing = (1.0 - n_v) * (1.0 - n_v);
    const vec3 fresnel = f0 + (vec3(1.0) - f0) * (grazing * grazing * (1.0 - n_v)) * gloss * gloss;
    vec3 lit = fresnel * ssr.rgb;
    vec3 cube = vec3(0.0);
    if (p.opt.y > 0.5) {
        const vec4 ao = textureLod(sampler2D(ao_tex, linear_s), uv, 0.0);
        const float open = ao.x * ao.y;
        lit *= open;
        cube = open * textureLod(sampler2D(env_tex, linear_s), uv, 0.0).rgb;
    }
    const vec3 here = textureLod(sampler2D(radiance_tex, linear_s), uv, 0.0).rgb;
    out_colour = vec4(p.opt.x * ssr.a * (lit - min(cube, here)), 0.0);
}
