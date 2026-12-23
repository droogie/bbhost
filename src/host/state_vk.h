// A draw's blend, depth and stencil state as Vulkan's enums, from either of
// its two forms: the Gnm register words (the register path: CB_BLENDn_CONTROL,
// DB_DEPTH_CONTROL, DB_STENCIL_CONTROL fields) and GX's descriptions
// (engine/gx_state.h: D3D11's enums, 0-based, GX's blend ops, stencil ops and
// compare functions in Vulkan's order). render.cpp's fixed state reads both;
// tests/gx_state_words_test.cpp holds the descriptions made from register
// words (engine/gx_state_words.h) to the register path's reading through them.
#pragma once

#include "engine/gx_state.h"

#include <vulkan/vulkan_core.h>

#include <cstdint>

namespace gpu {

// ---- the register words
inline VkCompareOp compare_op(std::uint32_t f) {
    static const VkCompareOp ops[8] = {VK_COMPARE_OP_NEVER, VK_COMPARE_OP_LESS, VK_COMPARE_OP_EQUAL, VK_COMPARE_OP_LESS_OR_EQUAL,
                                       VK_COMPARE_OP_GREATER, VK_COMPARE_OP_NOT_EQUAL, VK_COMPARE_OP_GREATER_OR_EQUAL, VK_COMPARE_OP_ALWAYS};
    return ops[f & 7];
}
inline VkStencilOp stencil_op(std::uint32_t o) {
    switch (o & 0xf) {
    case 0: return VK_STENCIL_OP_KEEP;
    case 1: return VK_STENCIL_OP_ZERO;
    case 2: return VK_STENCIL_OP_KEEP;         // ONES: handled as replace with 0xff would need ref; keep
    case 3: return VK_STENCIL_OP_REPLACE;      // REPLACE_TEST
    case 4: return VK_STENCIL_OP_REPLACE;      // REPLACE_OP
    case 5: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case 6: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case 7: return VK_STENCIL_OP_INVERT;
    case 8: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case 9: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    default: return VK_STENCIL_OP_KEEP;
    }
}
inline VkBlendFactor blend_factor(std::uint32_t f) {
    switch (f & 0x1f) {
    case 0: return VK_BLEND_FACTOR_ZERO;
    case 1: return VK_BLEND_FACTOR_ONE;
    case 2: return VK_BLEND_FACTOR_SRC_COLOR;
    case 3: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 4: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 5: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 6: return VK_BLEND_FACTOR_DST_ALPHA;
    case 7: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 8: return VK_BLEND_FACTOR_DST_COLOR;
    case 9: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 10: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 13: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 14: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 15: return VK_BLEND_FACTOR_SRC1_COLOR;
    case 16: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case 17: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case 18: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case 19: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 20: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    default: return VK_BLEND_FACTOR_ONE;
    }
}
inline VkBlendOp blend_op(std::uint32_t f) {
    switch (f & 7) {
    case 0: return VK_BLEND_OP_ADD;
    case 1: return VK_BLEND_OP_SUBTRACT;
    case 2: return VK_BLEND_OP_MIN;
    case 3: return VK_BLEND_OP_MAX;
    case 4: return VK_BLEND_OP_REVERSE_SUBTRACT;
    default: return VK_BLEND_OP_ADD;
    }
}

// ---- GX's descriptions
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
