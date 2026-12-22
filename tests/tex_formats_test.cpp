// The sRGB and linear twins of the texture formats (host/tex_formats.h), and the format a replacement from the mods
// folder is viewed in: per bind, sRGB where that bind's T# is - one texture the game binds both ways gets both views,
// whichever bind made it (a view taken from the T# that made the surface had the wrong gamma in the other).
#include "host/tex_formats.h"

#include <cstdio>
#include <initializer_list>

namespace {

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

void siblings() {
    using namespace tex_formats;
    CHECK(unorm_sibling(VK_FORMAT_BC7_SRGB_BLOCK) == VK_FORMAT_BC7_UNORM_BLOCK);
    CHECK(unorm_sibling(VK_FORMAT_R8G8B8A8_SRGB) == VK_FORMAT_R8G8B8A8_UNORM);
    CHECK(unorm_sibling(VK_FORMAT_BC1_RGB_SRGB_BLOCK) == VK_FORMAT_BC1_RGB_UNORM_BLOCK);
    CHECK(unorm_sibling(VK_FORMAT_BC5_UNORM_BLOCK) == VK_FORMAT_BC5_UNORM_BLOCK);  // no twin: itself
    CHECK(srgb_sibling(VK_FORMAT_BC3_UNORM_BLOCK) == VK_FORMAT_BC3_SRGB_BLOCK);
    CHECK(srgb_sibling(VK_FORMAT_B8G8R8A8_UNORM) == VK_FORMAT_B8G8R8A8_SRGB);
    CHECK(srgb_sibling(VK_FORMAT_BC6H_UFLOAT_BLOCK) == VK_FORMAT_BC6H_UFLOAT_BLOCK);
    // Every replacement format with an sRGB twin goes there and back.
    for (VkFormat f : {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC2_UNORM_BLOCK,
                       VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK})
        CHECK(srgb_sibling(f) != f && unorm_sibling(srgb_sibling(f)) == f);
}

void views() {
    using tex_formats::repl_view_format;
    // A BC7 file over the game's BC1 texture: sRGB for an sRGB T#, linear for a linear one.
    CHECK(repl_view_format(VK_FORMAT_BC1_RGBA_SRGB_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK) == VK_FORMAT_BC7_SRGB_BLOCK);
    CHECK(repl_view_format(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_BC7_UNORM_BLOCK) == VK_FORMAT_BC7_UNORM_BLOCK);
    // The same surface bound both ways, in either order: each bind its own (the view keyed by its format).
    const VkFormat file = VK_FORMAT_BC3_UNORM_BLOCK;
    const VkFormat binds[2][2] = {{VK_FORMAT_BC3_SRGB_BLOCK, VK_FORMAT_BC3_UNORM_BLOCK}, {VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_BC3_SRGB_BLOCK}};
    for (const auto& order : binds) {
        CHECK(repl_view_format(order[0], file) == (order[0] == VK_FORMAT_BC3_SRGB_BLOCK ? VK_FORMAT_BC3_SRGB_BLOCK : file));
        CHECK(repl_view_format(order[1], file) == (order[1] == VK_FORMAT_BC3_SRGB_BLOCK ? VK_FORMAT_BC3_SRGB_BLOCK : file));
    }
    // An uncompressed file under an sRGB RGBA8 T#, and a file with no sRGB twin (BC5 normals) whatever the T#.
    CHECK(repl_view_format(VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_B8G8R8A8_UNORM) == VK_FORMAT_B8G8R8A8_SRGB);
    CHECK(repl_view_format(VK_FORMAT_BC1_RGBA_SRGB_BLOCK, VK_FORMAT_BC5_UNORM_BLOCK) == VK_FORMAT_BC5_UNORM_BLOCK);
}

}  // namespace

int main() {
    siblings();
    views();
    std::printf(g_fail ? "%d checks failed\n" : "tex_formats_test: ok\n", g_fail);
    return g_fail != 0;
}
