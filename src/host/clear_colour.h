#pragma once

// A clear's colour, from the game's terms into Vulkan's. The game's clear of a
// colour target writes its four numbers into the texels as they are: in the
// order of the bytes, also where blue is the first of them, and unencoded
// where the view is of an sRGB format (0x2ab4ef0 fills through the format's
// linear twin). Vulkan names the channels of the colour it clears an image to,
// and encodes it for an sRGB one.

#include "host/tex_formats.h"

#include <algorithm>
#include <cmath>

namespace clear_colour {

// The linear value whose sRGB encoding is `v`: 0 and 1 stay what they are.
inline float linear_of(float v) {
    v = std::clamp(v, 0.0f, 1.0f);
    return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

// The colour of a clear to `rgba` of a target of the game's `format`, for the
// clear of an image in that format, or of a wider one that holds the target's
// values unencoded (RtImage::guest).
inline VkClearColorValue of(const float rgba[4], VkFormat format) {
    const VkFormat plain = tex_formats::unorm_sibling(format);
    const bool blue_first = plain == VK_FORMAT_B8G8R8A8_UNORM;
    VkClearColorValue v{};
    for (int k = 0; k < 4; ++k) v.float32[k] = rgba[blue_first && k < 3 ? 2 - k : k];
    for (int k = 0; plain != format && k < 3; ++k) v.float32[k] = linear_of(v.float32[k]);
    return v;
}

}  // namespace clear_colour
