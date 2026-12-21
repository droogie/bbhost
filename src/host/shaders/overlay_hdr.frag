#version 450
// The host overlay over an HDR swapchain (Native+ HDR, host/nativeplus.h): drawn straight into
// the presenter's pass over the swapchain image, after the picture, as the SDR path draws it -
// not into a layer of its own, a pass without the picture that BBsuite's frame recognition
// (a vulkan-1.dll mod) takes for bbhost's present. Its sRGB colour as an SDR display shows it
// (a 2.2 power), at `white` nits (Game Brightness), encoded HDR10 (BT.2020, PQ) or scRGB
// (linear BT.709, 1.0 = 80 nits); blended over the encoded image.
layout(set = 0, binding = 0) uniform sampler2D atlas;
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_colour;
layout(location = 0) out vec4 out_colour;
layout(push_constant) uniform Push {
    layout(offset = 8) float white;  // nits of the overlay's white
    uint scrgb;                      // 1: scRGB, 0: HDR10
} pc;

const mat3 BT709_TO_BT2020 = mat3(
    0.6274, 0.0691, 0.0164,
    0.3293, 0.9195, 0.0880,
    0.0433, 0.0114, 0.8956);

vec3 PqEncode(vec3 y) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    vec3 ym = pow(clamp(y, 0.0, 1.0), vec3(m1));
    return pow((c1 + c2 * ym) / (1.0 + c3 * ym), vec3(m2));
}

void main() {
    // The font atlas reads as white with its coverage as alpha; a picture has its own colours.
    vec4 colour = v_colour * texture(atlas, v_uv);
    float a = colour.a;
    vec3 linear = pow(clamp(colour.rgb, 0.0, 1.0), vec3(2.2));
    if (pc.scrgb != 0u) {
        out_colour = vec4(linear * pc.white / 80.0, a);
    } else {
        out_colour = vec4(PqEncode(max(BT709_TO_BT2020 * linear, vec3(0.0)) * pc.white / 10000.0), a);
    }
}
