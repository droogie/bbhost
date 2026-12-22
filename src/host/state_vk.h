// A draw's blend, depth and stencil state as Vulkan's enums, from GX's
// descriptions (engine/gx_state.h: D3D11's enums, 0-based, GX's blend ops,
// stencil ops and compare functions in Vulkan's order): render.cpp's fixed
// state. tests/gx_state_words_test.cpp holds the descriptions made from
// register words (engine/gx_state_words.h) to its own reading of the words.
#pragma once

#include "engine/gx_state.h"

#include <vulkan/vulkan_core.h>

#include <cstdint>

namespace gpu {

// D3D11's blend factors, 0-based without its gap; 17 and 18 the host's, for
// what register words say and D3D11 cannot (engine/gx_state_words.h).
inline VkBlendFactor gx_blend_factor(std::uint8_t f) {
    static constexpr VkBlendFactor k[19] = {
        VK_BLEND_FACTOR_ZERO,           VK_BLEND_FACTOR_ONE,           VK_BLEND_FACTOR_SRC_COLOR,
        VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
        VK_BLEND_FACTOR_DST_ALPHA,      VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, VK_BLEND_FACTOR_DST_COLOR,
        VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR, VK_BLEND_FACTOR_SRC_ALPHA_SATURATE, VK_BLEND_FACTOR_CONSTANT_COLOR,
        VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR, VK_BLEND_FACTOR_SRC1_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR,
        VK_BLEND_FACTOR_SRC1_ALPHA,     VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA, VK_BLEND_FACTOR_CONSTANT_ALPHA,
        VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA};
    return f < 19 ? k[f] : VK_BLEND_FACTOR_ZERO;
}
inline VkStencilOpState gx_stencil_face(const GxStencilFace& face) {
    VkStencilOpState o{};
    o.failOp = static_cast<VkStencilOp>(face.fail);
    o.passOp = static_cast<VkStencilOp>(face.pass);
    o.depthFailOp = static_cast<VkStencilOp>(face.depth_fail);
    o.compareOp = static_cast<VkCompareOp>(face.func);
    return o;
}
// GX's cull: 0 none, 1 front, 2 back; 3 both, the host's (from register words).
inline VkCullModeFlags gx_cull_mode(std::uint8_t cull) {
    return cull == 1 ? VK_CULL_MODE_FRONT_BIT : cull == 2 ? VK_CULL_MODE_BACK_BIT : cull == 3 ? VK_CULL_MODE_FRONT_AND_BACK : 0u;
}

}  // namespace gpu
