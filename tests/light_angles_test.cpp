// The directions of an area's lights (engine/light_angles.h), in the loaded
// eboot's own code:
//   - The 17 places and the follow camera's are every place of the text that
//     takes 1.0000001 less an |x| into a root, and each has the bytes ours
//     replace.
//   - From each of them to its quotient, ours leaves every register the code
//     goes on with as the game's does, for any x to 1 and for what is no
//     number; for one past 1 as the game's does for 1, whatever the upper
//     lanes held, and counted.
//   - The arcsine and the arccosine the game calls as functions: finite and
//     within 0.0002 of the C library's to 1 and past it.
//   - The light set's update (sub_26e0860) over ten seconds of frames, with
//     lights straight up and down, a few degrees from it and anywhere: every
//     light's direction is the one its angles give and stays to the bit, and
//     so do the angles. The game's own moves them.
// Each planted mistake is caught. Skips without the 1.09 eboot.
#include "engine/light_angles.h"

#include "decomp/eboot_kit.h"
#include "guest_abi.h"

#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <vector>

namespace {

constexpr std::uint32_t kLimit = 0x3f800001;  // 1.0000001, the game's constant
constexpr std::uint64_t kCamera = 0x183c0b8;  // the copy behind a test for |x| < 1
constexpr std::uint64_t kAsin = 0x24b5340, kAcos = 0x24b53d0, kLights = 0x26e0860;
// From a place to the end of `vdivss xmm2, xmm2, xmm4`, the quotient; the
// load of the constant in between.
constexpr std::size_t kToQuotient = 0x2d, kToLimit = 0x19;
// vmulss xmm2, xmm1, x; vmulss xmm3, xmm2, x; vsubss xmm2, x, xmm2; vmovss xmm4, [rip + d]
constexpr std::uint8_t kLoad[4] = {0xc5, 0xfa, 0x10, 0x25};
// vsubss xmm4, xmm4, xmm1; vsqrtss xmm4, xmm0, xmm4; vdivss xmm2, xmm2, xmm4
constexpr std::uint8_t kRoot[12] = {0xc5, 0xda, 0x5c, 0xe1, 0xc5, 0xfa, 0x51, 0xe4, 0xc5, 0xea, 0x5e, 0xd4};

struct Regs {
    alignas(16) float x[8][4];  // xmm0 to xmm7
    std::uint64_t rbx, r14;
};

}  // namespace

// The registers, the code to its quotient (where a jump to light_angles_ret
// lies), and what it leaves.
extern "C" void light_angles_run(Regs* r, const void* code);
extern "C" void light_angles_ret();
asm(".text\n.globl light_angles_run\nlight_angles_run:\n"
    " push %rbx\n push %rbp\n push %r12\n push %r13\n push %r14\n push %r15\n push %rdi\n"
    " mov %rsi, %r11\n mov 128(%rdi), %rbx\n mov 136(%rdi), %r14\n"
    " vmovaps 0(%rdi), %xmm0\n vmovaps 16(%rdi), %xmm1\n vmovaps 32(%rdi), %xmm2\n vmovaps 48(%rdi), %xmm3\n"
    " vmovaps 64(%rdi), %xmm4\n vmovaps 80(%rdi), %xmm5\n vmovaps 96(%rdi), %xmm6\n vmovaps 112(%rdi), %xmm7\n"
    " call *%r11\n"
    " pop %rdi\n"
    " vmovaps %xmm0, 0(%rdi)\n vmovaps %xmm1, 16(%rdi)\n vmovaps %xmm2, 32(%rdi)\n vmovaps %xmm3, 48(%rdi)\n"
    " vmovaps %xmm4, 64(%rdi)\n vmovaps %xmm5, 80(%rdi)\n vmovaps %xmm6, 96(%rdi)\n vmovaps %xmm7, 112(%rdi)\n"
    " mov %rbx, 128(%rdi)\n mov %r14, 136(%rdi)\n"
    " pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rbp\n pop %rbx\n ret\n"
    ".globl light_angles_ret\nlight_angles_ret:\n ret\n");

namespace {

int g_failed = 0;
bool g_quiet = false;
void check(bool ok, const char* what, double a = 0, double b = 0) {
    if (ok) return;
    if (++g_failed <= 20 && !g_quiet) std::printf("FAIL: %s (%.9g, %.9g)\n", what, a, b);
}

template <class T>
T get(const std::uint8_t* at) {
    T v;
    std::memcpy(&v, at, sizeof(v));
    return v;
}
float of_bits(std::uint32_t u) { return get<float>(reinterpret_cast<const std::uint8_t*>(&u)); }

volatile std::uint32_t* g_held = nullptr;  // what the stubs count in
std::uint8_t* g_page = nullptr;   // kKeep, then the stubs
constexpr std::size_t kEach = 80;

std::uint64_t stub_of(std::size_t i) { return reinterpret_cast<std::uint64_t>(g_page) + 16 + i * kEach; }

// The game's bytes at every place, or the jumps to our stubs.
void place(bool ours) {
    for (std::size_t i = 0; i < std::size(light_angles::kSites); ++i) {
        const light_angles::Site& s = light_angles::kSites[i];
        std::uint8_t b[light_angles::kSiteBytes];
        light_angles::site_bytes(s.x, b);
        if (ours) check(light_angles::jump(b, s.at, stub_of(i)), "a stub is out of reach");
        std::memcpy(eboot_kit::at(s.at), b, sizeof(b));
    }
}

// Every place of the text that takes the constant less an |x| into a root.
void places() {
    const eboot_kit::Range text = eboot_kit::text("light_angles_test");
    std::vector<std::uint64_t> found;
    const std::uint8_t* p = eboot_kit::at(text.lo);
    for (std::uint64_t at = text.lo; at + 32 < text.hi; ++at, ++p) {
        if (p[0] != 0xc5 || (p[1] & 0x07) != 0x02 || p[2] != 0x10 || (p[3] & 0xc7) != 0x05) continue;  // vmovss xmm, [rip + d]
        const std::uint64_t from = at + 8 + static_cast<std::int64_t>(get<std::int32_t>(p + 4));
        const std::uint8_t* c = eboot_kit::file_at("light_angles_test", from);
        if (!c || get<std::uint32_t>(c) != kLimit) continue;
        // A root of what is left within the next four instructions: vsqrtss.
        bool root = false;
        for (int k = 8; k < 24; ++k) root = root || (p[k] == 0xc5 && (p[k + 1] & 0x83) == 0x82 && p[k + 2] == 0x51);
        if (root) found.push_back(at - kToLimit);
    }
    std::vector<std::uint64_t> want{kCamera};
    for (const light_angles::Site& s : light_angles::kSites) want.push_back(s.at);
    std::sort(want.begin(), want.end());
    check(found == want, "the places are not every one of the text", static_cast<double>(found.size()), static_cast<double>(want.size()));
    if (found != want)
        for (const std::uint64_t f : found) std::printf("  found 0x%llx\n", static_cast<unsigned long long>(f));
    check(std::memcmp(eboot_kit::at(light_angles::kKept), light_angles::kKeptBytes, sizeof(light_angles::kKeptBytes)) == 0,
          "the bytes that keep the direction's angles are not the ones expected");
    for (const light_angles::Site& s : light_angles::kSites) {
        std::uint8_t b[light_angles::kSiteBytes];
        light_angles::site_bytes(s.x, b);
        const std::uint8_t* at = eboot_kit::at(s.at);
        check(std::memcmp(at, b, sizeof(b)) == 0 && std::memcmp(at + kToLimit, kLoad, sizeof(kLoad)) == 0 &&
                  std::memcmp(at + kToLimit + 8, kRoot, sizeof(kRoot)) == 0,
              "a place's bytes are not the ones expected", s.at);
    }
}

// A place's code to its quotient, the game's or ours. The jump back to the
// test lies behind it, over the bytes put back afterwards.
void to_quotient(eboot_kit::Rng& rng, int cases) {
    static const float kValues[] = {0.0f, -0.0f, 0.5f, 1.0f, -1.0f, of_bits(0x3f7fffff), of_bits(0xbf7fffff), of_bits(0x3f800001), of_bits(0xbf800001),
                                    of_bits(0x3f800002), 1.5f, -8.0f, 3e38f, HUGE_VALF, -HUGE_VALF, of_bits(0x7fc00000), of_bits(0xffc12345),
                                    of_bits(0x7f800001), of_bits(1), of_bits(0x80000001)};
    for (std::size_t i = 0; i < std::size(light_angles::kSites); ++i) {
        const light_angles::Site& s = light_angles::kSites[i];
        std::uint8_t* end = eboot_kit::at(s.at + kToQuotient);
        std::uint8_t kept[14];
        std::memcpy(kept, end, sizeof(kept));
        eboot_kit::stub(s.at + kToQuotient, reinterpret_cast<const void*>(&light_angles_ret));
        mprotect(reinterpret_cast<void*>(s.at & ~0xfffull), 0x2000, PROT_READ | PROT_WRITE | PROT_EXEC);
        for (int c = 0; c < cases; ++c) {
            Regs r;
            for (auto& x : r.x)
                for (float& f : x) f = of_bits(rng.u32());
            r.rbx = rng.next();
            r.r14 = rng.next();
            float& x = r.x[s.x][0];
            const bool given = c < static_cast<int>(std::size(kValues));
            x = given ? kValues[c] : c % 3 == 0 ? of_bits(rng.u32()) : c % 3 == 1 ? rng.uniform(-1.0f, 1.0f) : of_bits((rng.u32() & 0x80000000u) | (0x3f7ffff0u + (rng.u32() & 31)));
            const bool past = std::fabs(x) > 1.0f;
            Regs game = r, ours = r;
            if (past) game.x[s.x][0] = std::copysign(1.0f, x);
            place(false);
            light_angles_run(&game, eboot_kit::at(s.at));
            place(true);
            const std::uint32_t held = *g_held;
            light_angles_run(&ours, eboot_kit::at(s.at));
            check(std::memcmp(&game, &ours, sizeof(Regs)) == 0, past ? "past 1: not what the game makes of 1" : "to 1: not the game's", x, s.at);
            check(*g_held - held == (past ? 1u : 0u), "the count is wrong", x, s.at);
        }
        std::memcpy(end, kept, sizeof(kept));
    }
}

// The game's own two functions.
void functions() {
    place(true);
    const auto game_asin = eboot_kit::fn<float(GUEST_ABI*)(float)>(kAsin), game_acos = eboot_kit::fn<float(GUEST_ABI*)(float)>(kAcos);
    double worst = 0;
    const auto one = [&](float x) {
        const double held = std::clamp(static_cast<double>(x), -1.0, 1.0);
        const double a = std::fabs(static_cast<double>(game_asin(x)) - std::asin(held)), b = std::fabs(static_cast<double>(game_acos(x)) - std::acos(held));
        check(a < 2e-4 && b < 2e-4, "the arcsine or the arccosine is off", x, std::fmax(a, b));
        if (a < 1 && b < 1) worst = std::fmax(worst, std::fmax(a, b));
    };
    for (int i = -20000; i <= 20000; ++i) one(static_cast<float>(i) / 20000.0f);
    for (std::uint32_t u = 0x3f7fff00; u < 0x3f800100; ++u) {
        one(of_bits(u));
        one(-of_bits(u));
    }
    if (!g_quiet) std::printf("the game's arcsine and arccosine: within %.6f of the C library's\n", worst);
}

GUEST_ABI float host_fsin(std::uint32_t quadrant, std::uint32_t, float x) { return (quadrant & 1) ? std::cos(x) : std::sin(x); }
GUEST_ABI float host_atan2f(float y, float x) { return std::atan2(y, x); }

constexpr int kLightsInSet = 4;
constexpr std::size_t kLight = 0x60, kDirection = 0x40, kAngles = 0x70, kCopy = 0x84;
constexpr float kUp = 1.57079601f;  // a quarter turn, as the files give it

// Frames of the light set's update from the angles given: the most a light's
// direction is off the one those give, infinity when it is no number; and
// whether the direction and the angles stayed to the bit.
struct After {
    double off = 0;
    bool same = true;
};
After after(const float (&angles)[kLightsInSet][2], int frames) {
    alignas(16) static std::uint8_t set[0x400];
    const auto update = eboot_kit::fn<void(GUEST_ABI*)(std::uint8_t*)>(kLights);
    std::memset(set, 0, sizeof(set));
    for (int i = 0; i < kLightsInSet; ++i) std::memcpy(set + i * kLight + kAngles, angles[i], 8);
    After r;
    float first[kLightsInSet][4];
    for (int f = 0; f < frames; ++f) {
        update(set);
        for (int i = 0; i < kLightsInSet; ++i) {
            float d[4], xzy[3], a[2];
            std::memcpy(d, set + i * kLight + kDirection, 16);
            std::memcpy(xzy, set + i * kLight + kCopy, 12);
            std::memcpy(a, set + i * kLight + kAngles, 8);
            if (f == 0) std::memcpy(first[i], d, 16);
            r.same = r.same && std::memcmp(d, first[i], 16) == 0 && std::memcmp(a, angles[i], 8) == 0 && xzy[0] == d[0] && xzy[1] == d[2] && xzy[2] == d[1];
            const double p = static_cast<double>(angles[i][0]), y = static_cast<double>(angles[i][1]);
            const double want[3] = {std::cos(p) * std::sin(y), -std::sin(p), std::cos(p) * std::cos(y)};
            for (int k = 0; k < 3; ++k) r.off = std::isfinite(d[k]) ? std::fmax(r.off, std::fabs(static_cast<double>(d[k]) - want[k])) : HUGE_VAL;
        }
    }
    return r;
}

// Sets of lights: one straight up, one straight down, one within five degrees
// of either, one anywhere.
void lights(eboot_kit::Rng& rng, int sets, int frames) {
    double off = 0;
    for (int n = 0; n < sets; ++n) {
        float angles[kLightsInSet][2] = {{-kUp, 0}, {kUp, 0}, {std::copysign(rng.uniform(1.4835f, kUp), n % 2 ? -1.0f : 1.0f), 0}, {rng.uniform(-kUp, kUp), 0}};
        for (auto& a : angles) a[1] = n == 0 ? 0.0f : rng.uniform(-3.14159f, 3.14159f);
        const After r = after(angles, frames);
        check(r.off < 1e-6, "a light's direction is not its angles'", r.off);
        check(r.same, "a light's direction or its angles do not stay");
        off = std::fmax(off, r.off);
    }
    if (!g_quiet) std::printf("the light set, %d sets over %d frames: within %.9f of the directions its angles give\n", sets, frames, off);
}

void keep_angles(bool ours) {
    std::memcpy(eboot_kit::at(light_angles::kKept), ours ? light_angles::kLeftBytes : light_angles::kKeptBytes, sizeof(light_angles::kKeptBytes));
}

}  // namespace

int main() {
    const char* const name = "light_angles_test";
    eboot_kit::load(name);
    for (const light_angles::Site& s : light_angles::kSites)
        if (mprotect(reinterpret_cast<void*>(s.at & ~0xfffull), 0x2000, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
            std::printf("%s: the code cannot be written\n", name);
            return 1;
        }
    void* near = mmap(reinterpret_cast<void*>(0x20000000), 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    static volatile std::uint32_t held = 0;
    if (near == MAP_FAILED || !eboot_kit::bind("_FSin", reinterpret_cast<const void*>(&host_fsin)) ||
        !eboot_kit::bind("atan2f", reinterpret_cast<const void*>(&host_atan2f))) {
        std::printf("%s: no page near the image, or an import is missing\n", name);
        return 1;
    }
    g_held = &held;
    g_page = static_cast<std::uint8_t*>(near);
    places();
    std::memcpy(g_page, light_angles::kKeep, sizeof(light_angles::kKeep));
    const auto write_stubs = [] {
        for (std::size_t i = 0; i < std::size(light_angles::kSites); ++i) {
            const light_angles::Site& s = light_angles::kSites[i];
            check(light_angles::stub(reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(stub_of(i))), stub_of(i), s.x,
                                   reinterpret_cast<std::uint64_t>(g_page), s.at + light_angles::kSiteBytes, const_cast<const std::uint32_t*>(g_held)) == light_angles::kStubBytes,
                  "a stub cannot be written");
        }
    };
    write_stubs();
    if (g_failed) return 1;
    eboot_kit::Rng rng(0x3f800001);
    to_quotient(rng, 20000);
    functions();

    place(true);
    keep_angles(true);
    lights(rng, 60, 600);
    // The control: the game's own code moves the angles, whatever the
    // processor; a light straight up it loses only on some.
    place(false);
    keep_angles(false);
    const float up[kLightsInSet][2] = {{kUp, 0}, {kUp, 0}, {kUp, 0}, {kUp, 0}}, near_up[kLightsInSet][2] = {{1.55f, 0}, {1.55f, 0}, {1.55f, 0}, {1.55f, 0}};
    const After game_up = after(up, 600), game_near = after(near_up, 600);
    check(!game_near.same, "the game's own passes for ours");
    std::printf("the game's own over 600 frames on this processor: a light 1.2 degrees from the vertical is %.4f off, one straight up %s\n",
                game_near.off, std::isfinite(game_up.off) ? "keeps its direction" : "has no direction any more");

    const int failed = g_failed;
    // Planted, in every stub: past 1 passed on, a NaN held too, not counted,
    // held to 1.0000001, held to 0 - and the sign or the upper lanes lost;
    // then the light set with the game's own angles.
    constexpr struct {
        std::size_t at, n;
        std::uint8_t to[8];
    } kMistakes[] = {{14, 1, {0xeb}}, {21, 2, {0x90, 0x90}}, {33, 3, {0x90, 0x90, 0x90}}, {36, 5, {0xb8, 0x01, 0x00, 0x80, 0x3f}}, {53, 4, {0x0f, 0x1f, 0x40, 0x00}}};
    g_quiet = true;
    int caught = 0;
    const auto missed = [&](const char* what) {
        g_failed = 0;
        to_quotient(rng, 60);
        caught += g_failed != 0;
        if (!g_failed) std::printf("FAIL: not caught: %s\n", what);
    };
    for (const auto& m : kMistakes) {
        for (std::size_t i = 0; i < std::size(light_angles::kSites); ++i)
            std::memcpy(reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(stub_of(i))) + m.at, m.to, m.n);
        char what[32];
        std::snprintf(what, sizeof(what), "the mistake at %zu", m.at);
        missed(what);
        write_stubs();
    }
    const std::uint32_t masks[][4] = {{0, ~0u, ~0u, ~0u}, {0x80000000u, 0, 0, 0}};
    for (const auto& m : masks) {
        std::memcpy(g_page, m, 16);
        missed(m[0] ? "the upper lanes lost" : "the sign lost");
        std::memcpy(g_page, light_angles::kKeep, 16);
    }
    place(true);
    g_failed = 0;
    lights(rng, 2, 60);  // the angles still written back
    caught += g_failed != 0;
    const int planted = static_cast<int>(std::size(kMistakes) + std::size(masks)) + 1;
    std::printf("%s: %d failed; %d of %d planted mistakes caught\n", name, failed, caught, planted);
    return failed || caught != planted;
}
