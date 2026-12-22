#pragma once

// The sRGB and linear twins of the texture formats (host/textures.cpp): a GX
// texture's image is made in the UNORM format and viewed sRGB where a T# asks,
// and a replacement from the mods folder (the file's own format, always the
// UNORM one) is viewed the same way - per bind, as the game's own texture is.

#include <vulkan/vulkan.h>

namespace tex_formats {

// The UNORM format an sRGB one is the twin of (itself for any other).
inline VkFormat unorm_sibling(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_SRGB: return VK_FORMAT_R8_UNORM;
    case VK_FORMAT_R8G8_SRGB: return VK_FORMAT_R8G8_UNORM;
    case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    // The compressed formats too: a GX texture is created UNORM (typeless)
    // and viewed sRGB, and a surface created at the resource's creation
    // must be the one the sRGB view then finds.
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK: return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
    case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case VK_FORMAT_BC2_SRGB_BLOCK: return VK_FORMAT_BC2_UNORM_BLOCK;
    case VK_FORMAT_BC3_SRGB_BLOCK: return VK_FORMAT_BC3_UNORM_BLOCK;
    case VK_FORMAT_BC7_SRGB_BLOCK: return VK_FORMAT_BC7_UNORM_BLOCK;
    default: return f;
    }
}

// The sRGB twin of a replacement's (UNORM) format, itself where there is none.
inline VkFormat srgb_sibling(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_SRGB;
    case VK_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_SRGB;
    case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case VK_FORMAT_BC2_UNORM_BLOCK: return VK_FORMAT_BC2_SRGB_BLOCK;
    case VK_FORMAT_BC3_UNORM_BLOCK: return VK_FORMAT_BC3_SRGB_BLOCK;
    case VK_FORMAT_BC7_UNORM_BLOCK: return VK_FORMAT_BC7_SRGB_BLOCK;
    default: return f;
    }
}

// The format a replacement in `file_fmt` is viewed in for a bind whose T#
// names `tsharp_fmt`: sRGB where that T# is, linear where it is not - so the
// one texture bound both ways (each view keyed by its format) gets both.
inline VkFormat repl_view_format(VkFormat tsharp_fmt, VkFormat file_fmt) {
    return tsharp_fmt != unorm_sibling(tsharp_fmt) ? srgb_sibling(file_fmt) : file_fmt;
}

}  // namespace tex_formats
