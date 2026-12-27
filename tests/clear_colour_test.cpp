// A clear's colour from the game's terms into Vulkan's (host/clear_colour.h): each number of the game's comes out in the
// byte it is written to, unencoded, whatever the target's format - as Vulkan makes the clear of the colour it is given.
#include "host/clear_colour.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace {

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

// The four bytes a clear of an 8-bit image to `v` leaves in a texel: the sRGB formats' colours encoded (the alpha never),
// each channel in its format's place.
void cleared(const VkClearColorValue& v, bool srgb, bool blue_first, std::uint8_t out[4]) {
    for (int k = 0; k < 4; ++k) {
        double c = v.float32[k];
        if (srgb && k < 3) c = c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
        out[blue_first && k < 3 ? 2 - k : k] = static_cast<std::uint8_t>(std::lround(255.0 * std::fmin(std::fmax(c, 0.0), 1.0)));
    }
}

void bytes() {
    struct Format {
        VkFormat f;
        bool srgb, blue_first;
    };
    for (const Format f : {Format{VK_FORMAT_R8G8B8A8_UNORM, false, false}, Format{VK_FORMAT_R8G8B8A8_SRGB, true, false},
                           Format{VK_FORMAT_B8G8R8A8_UNORM, false, true}, Format{VK_FORMAT_B8G8R8A8_SRGB, true, true}}) {
        for (int n = 0; n < 256; ++n) {
            const int want[4] = {n, 255 - n, (n * 7 + 31) & 255, (n * 13 + 5) & 255};
            float rgba[4];
            for (int k = 0; k < 4; ++k) rgba[k] = static_cast<float>(want[k]) / 255.0f;
            std::uint8_t got[4];
            cleared(clear_colour::of(rgba, f.f), f.srgb, f.blue_first, got);
            CHECK(got[0] == want[0] && got[1] == want[1] && got[2] == want[2] && got[3] == want[3]);
        }
    }
}

void others() {
    // 0 and 1 are the same whichever way they are read, exactly.
    const float ends[4] = {1.0f, 0.0f, 1.0f, 0.0f};
    for (const VkFormat f : {VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM}) {
        const VkClearColorValue v = clear_colour::of(ends, f);
        CHECK(v.float32[0] == 1.0f && v.float32[1] == 0.0f && v.float32[2] == 1.0f && v.float32[3] == 0.0f);
    }
    // A format that is not of 8 bits takes the numbers as they come, past 1 too.
    const float hdr[4] = {7.5f, -2.0f, 0.25f, 65504.0f};
    const VkClearColorValue v = clear_colour::of(hdr, VK_FORMAT_R16G16B16A16_SFLOAT);
    for (int k = 0; k < 4; ++k) CHECK(v.float32[k] == hdr[k]);
    // One of an sRGB format has nothing past 0 and 1.
    const VkClearColorValue c = clear_colour::of(hdr, VK_FORMAT_R8G8B8A8_SRGB);
    CHECK(c.float32[0] == 1.0f && c.float32[1] == 0.0f && c.float32[3] == 65504.0f);
}

}  // namespace

int main() {
    bytes();
    others();
    std::printf("clear_colour_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
