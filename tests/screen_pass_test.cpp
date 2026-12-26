// The game's last pass held to the picture (host/screen_pass.h), without the game or a GPU: the scissor that comes out, read as the
// renderer reads it (render.cpp draw_scissor), is the one that went in cut to the picture and the pixels around it, whether
// the viewport's scissor was on or not, for pictures smaller and larger than the buffer; and its first corner and the other
// bits of the mode are the draw's own.
#include "host/screen_pass.h"

#include <cstdio>

namespace {

int g_failed = 0;
void check(bool ok, const char* what, unsigned w, unsigned h) {
    if (ok) return;
    ++g_failed;
    std::printf("FAIL: %s (picture %ux%u)\n", what, w, h);
}

struct Rect {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    bool operator==(const Rect&) const = default;
};

// What render.cpp draw_scissor makes of a target of tw x th and the viewport's scissor.
Rect drawn(int tw, int th, const std::uint32_t scissor[2], std::uint32_t mode) {
    Rect r{0, 0, tw, th};
    if (!(mode & 2)) return r;
    const auto x = [](std::uint32_t v) { return static_cast<int>(v & 0x7fff); };
    const auto y = [](std::uint32_t v) { return static_cast<int>(v >> 16 & 0x7fff); };
    r.x0 = std::max(r.x0, x(scissor[0])), r.y0 = std::max(r.y0, y(scissor[0]));
    r.x1 = std::max(r.x0, std::min(r.x1, x(scissor[1]))), r.y1 = std::max(r.y0, std::min(r.y1, y(scissor[1])));
    return r;
}

}  // namespace

int main() {
    static_assert(screen_pass::kAround >= 4);  // (FSR 1 reads two texels past the one it stands on, a bilinear filter one)
    constexpr int kSizes[][2] = {{640, 360}, {960, 600}, {1280, 800}, {1920, 1080}, {2560, 1600}, {3440, 1440}, {5104, 2144}, {5120, 2160}, {7680, 4320}, {40000, 40000}};
    constexpr int kBuffers[][2] = {{1920, 1080}, {5120, 2160}};
    // Off, over the whole buffer, over a part of it, a part past the picture, and with the bit set that a second corner has no use for.
    struct In {
        std::uint32_t mode;
        Rect r;
        std::uint32_t bit = 0;
    };
    constexpr In kIns[] = {{0, {}}, {0x11, {}}, {2, {0, 0, 5120, 2160}}, {2, {0, 0, 0x7fff, 0x7fff}}, {3, {100, 60, 900, 500}}, {2, {3000, 1800, 5000, 2100}}, {2, {0, 0, 5120, 2160}, 0x80000000u}};
    const int around = static_cast<int>(screen_pass::kAround);
    for (const auto& b : kBuffers) {
        for (const auto& s : kSizes) {
            const unsigned w = static_cast<unsigned>(s[0]), h = static_cast<unsigned>(s[1]);
            for (const In& in : kIns) {
                const bool was_on = in.mode & 2;
                std::uint32_t scissor[2] = {static_cast<std::uint32_t>(in.r.x0 | in.r.y0 << 16) | 0x80000000u, static_cast<std::uint32_t>(in.r.x1 | in.r.y1 << 16) | in.bit};
                if (!was_on) scissor[0] = 0x12345678u, scissor[1] = 0x00010001u;  // (left over from another draw)
                std::uint32_t mode = in.mode;
                const std::uint32_t first = scissor[0];
                const Rect before = drawn(b[0], b[1], scissor, mode);
                screen_pass::hold(scissor, mode, w, h);
                Rect want = before;
                want.x1 = std::max(want.x0, std::min(want.x1, s[0] + around));
                want.y1 = std::max(want.y0, std::min(want.y1, s[1] + around));
                if (s[0] + around > 0x7fff) want.x1 = before.x1, want.y1 = before.y1;
                check(drawn(b[0], b[1], scissor, mode) == want, "the pass is not what it was, cut to the picture", w, h);
                check(mode == (in.mode | 2), "another bit of the mode has changed", w, h);
                check((was_on ? scissor[0] == first : scissor[0] == 0x80000000u) && !(scissor[1] >> 31), "the first corner has changed", w, h);
                // Asked again it says the same.
                const std::uint32_t once = scissor[1];
                screen_pass::hold(scissor, mode, w, h);
                check(scissor[1] == once, "held twice is not held once", w, h);
            }
        }
    }
    if (g_failed) return std::printf("screen_pass_test: %d failed\n", g_failed), 1;
    std::printf("screen_pass_test: ok\n");
    return 0;
}
