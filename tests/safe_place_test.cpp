// The player's last safe place (engine/safe_place.h) in the game's own code:
// the in-game update's ring of five in the loaded eboot, run from where a
// place is put in to where the update goes on (0x1d4183d to 0x1d419ca), as
// the game has it and with ours in place.
//   - In a frame that begins a 30 fps frame - every frame at 30 - ours leaves
//     the ring, the last safe place and what the update reads next (the
//     frame's step, r15) as the game's does, whatever the ring held.
//   - In any other nothing is put in and nothing written, and the step and
//     r15 are there all the same.
//   - Of a player running 4 m a second the place kept is as far back at 60,
//     90, 120, 144, 240 and with frames of changing length as at 30, between
//     four and five 30 fps frames; the game's own, five frames back, is not.
// Each planted mistake in the stub is caught. Skips without the 1.09 eboot.
#include "engine/safe_place.h"

#include "decomp/eboot_kit.h"
#include "engine/frame_clock.h"

#include <sys/mman.h>

#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

constexpr std::uint64_t kGoesOn = 0x1d419ca, kGameStateMan = 0x5956678, kAreas = 0x5962878, kR15 = 0x593b120;
constexpr std::size_t kCount = 0x170, kNewest = 0x174;

struct Frame {
    std::uint64_t rbx, r13, r14, r15, rax;
    float step;
    float step_out;
    std::uint64_t r15_out;
};

}  // namespace

// The update's registers as the push finds them, its code, and what it leaves.
extern "C" void safe_place_run(Frame* f, const void* code);
extern "C" void safe_place_ret();
asm(".text\n.globl safe_place_run\nsafe_place_run:\n"
    " push %rbx\n push %rbp\n push %r12\n push %r13\n push %r14\n push %r15\n push %rdi\n"
    " mov %rsi, %r11\n mov 0(%rdi), %rbx\n mov 8(%rdi), %r13\n mov 16(%rdi), %r14\n mov 24(%rdi), %r15\n mov 32(%rdi), %rax\n"
    " vpcmpeqd %xmm2, %xmm2, %xmm2\n vmovss 40(%rdi), %xmm0\n call *%r11\n"
    " pop %rdi\n vmovss %xmm0, 44(%rdi)\n mov %r15, 48(%rdi)\n"
    " pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rbp\n pop %rbx\n ret\n"
    ".globl safe_place_ret\nsafe_place_ret:\n ret\n");

namespace {

// What the code reads and writes: the update's step object, the player down to
// the physics module's position and direction, and the two the place goes to.
struct World {
    alignas(16) std::uint8_t step[0x300];
    alignas(16) std::uint8_t body[0x200];
    alignas(16) std::uint8_t state[0x1700], areas[0x1700];
    std::uint8_t player[0x60], link[0x10], chr[0x3b8], modules[0x70];
};
World g_w;
// What the stub reads in place of frame_clock's ticks30, at an address whose
// low half, left in ecx, is a count that would write a place.
int* g_ticks = nullptr;

template <class T>
T get(const std::uint8_t* at) {
    T v;
    std::memcpy(&v, at, sizeof(v));
    return v;
}
template <class T>
void put(std::uint8_t* at, T v) {
    std::memcpy(at, &v, sizeof(v));
}

void link_world() {
    put(g_w.player + 0x58, g_w.link + 0);
    put(g_w.link + 8, g_w.chr + 0);
    put(g_w.chr + 0x3b0, g_w.modules + 0);
    put(g_w.modules + 0x68, g_w.body + 0);
    put(eboot_kit::at(kGameStateMan), g_w.state + 0);
    put(eboot_kit::at(kAreas), g_w.areas + 0);
}

Frame run(float step, std::uint32_t map = 0x18010000, int area = 2401, int play_area = 7) {
    Frame f{};
    f.rbx = reinterpret_cast<std::uint64_t>(g_w.player);
    f.r13 = reinterpret_cast<std::uint64_t>(g_w.step);
    f.r14 = map;
    f.r15 = static_cast<std::uint32_t>(play_area);
    f.rax = static_cast<std::uint32_t>(area);
    f.step = step;
    safe_place_run(&f, eboot_kit::at(safe_place::kPush));
    return f;
}

// The game's bytes at the push, or the jump to our stub.
void place(bool ours, std::uint64_t stub_at) {
    std::uint8_t b[sizeof(safe_place::kPushBytes)];
    std::memcpy(b, safe_place::kPushBytes, sizeof(b));
    if (ours) (void)safe_place::jump(b, 0, stub_at);
    std::memcpy(eboot_kit::at(safe_place::kPush), b, sizeof(b));
}

int g_failed = 0;
bool g_quiet = false;
void check(bool ok, const char* what, double a = 0, double b = 0) {
    if (ok) return;
    if (++g_failed <= 20 && !g_quiet) std::printf("FAIL: %s (%g, %g)\n", what, a, b);
}

// Ours against the game's on one frame each, from the same generated ring.
void frames(eboot_kit::Rng& rng, int cases, std::uint64_t stub_at) {
    static World before, game;
    for (int c = 0; c < cases; ++c) {
        for (std::uint8_t* p = g_w.step; p < g_w.areas + sizeof(g_w.areas); ++p) *p = static_cast<std::uint8_t>(rng.u32());
        put<int>(g_w.step + kCount, rng.range(0, 5));
        put<int>(g_w.step + kNewest, rng.range(-1, 4));
        std::memcpy(&before, &g_w, sizeof(g_w));
        const float step = rng.uniform(0.001f, 0.034f);
        const std::uint32_t map = rng.u32();
        const int area = rng.range(0, 9999), play_area = rng.range(-1, 9999);
        place(false, 0);
        const Frame a = run(step, map, area, play_area);
        std::memcpy(&game, &g_w, sizeof(g_w));
        check(a.r15_out == kR15 && a.step_out == step, "the game's own does not end as expected", a.step_out, step);
        place(true, stub_at);
        std::memcpy(&g_w, &before, sizeof(g_w));
        *g_ticks = 1;
        const Frame b = run(step, map, area, play_area);
        check(std::memcmp(&g_w, &game, sizeof(g_w)) == 0, "a 30 fps frame begun: the ring or the place is not the game's", c);
        check(b.r15_out == a.r15_out && b.step_out == a.step_out, "a 30 fps frame begun: the step or r15 is not the game's", b.step_out, step);
        std::memcpy(&g_w, &before, sizeof(g_w));
        *g_ticks = 0;
        const Frame n = run(step, map, area, play_area);
        check(std::memcmp(&g_w, &before, sizeof(g_w)) == 0, "none begun: something was put in or written", c);
        check(n.r15_out == a.r15_out && n.step_out == a.step_out, "none begun: the step or r15 is lost", n.step_out, step);
    }
}

// A player running 4 m a second for `seconds`: how far behind them the last
// safe place lies after each update, the least and the most.
struct Behind {
    double least = 1e9, most = 0;
};
constexpr double kSpeed = 4.0;
template <class Step>
Behind behind(Step&& next, double seconds) {
    std::memset(g_w.step, 0, sizeof(g_w.step));
    put<int>(g_w.step + kNewest, -1);
    frame_clock::g_tick_carry = 0.0;
    Behind out;
    double t = 0;
    for (int i = 0; t < seconds; ++i) {
        const float dt = next(i);
        frame_clock::publish(dt);
        *g_ticks = frame_clock::ticks30();
        t += static_cast<double>(dt);
        const float at[4] = {static_cast<float>(kSpeed * t), 0.0f, 0.0f, 1.0f};
        std::memcpy(g_w.body + 0x1e0, at, sizeof(at));
        run(dt);
        if (t < 0.5) continue;
        const double lies = kSpeed * t - static_cast<double>(get<float>(g_w.state + 0x15b0));
        out.least = std::fmin(out.least, lies);
        out.most = std::fmax(out.most, lies);
    }
    return out;
}

// Between four and five 30 fps frames back, to a frame of the rate's own.
bool as_at_30(const Behind& b, double longest) {
    return b.least > kSpeed * (4.0 / 30 - longest) - 1e-3 && b.most < kSpeed * (5.0 / 30 + longest) + 1e-3;
}

void rates(eboot_kit::Rng& rng, std::uint64_t stub_at) {
    place(true, stub_at);
    const Behind thirty = behind([](int) { return frame_clock::kThirtieth; }, 5);
    check(std::fabs(thirty.least - kSpeed * 4 / 30) < 1e-3 && std::fabs(thirty.most - kSpeed * 4 / 30) < 1e-3,
          "at 30 the place is not four frames back", thirty.least, thirty.most);
    for (const int fps : {60, 90, 120, 144, 240}) {
        const Behind b = behind([&](int) { return 1.0f / static_cast<float>(fps); }, 5);
        if (!g_quiet) std::printf("at %d: %.3f to %.3f m back (at 30: %.3f)\n", fps, b.least, b.most, thirty.least);
        check(as_at_30(b, fps % 30 ? 1.0 / fps : 0.0), "ours is not as far back as at 30", b.least, b.most);
    }
    const Behind b = behind([&](int) { return rng.uniform(1.0f / 240, 1.0f / 40); }, 20);
    if (!g_quiet) std::printf("at 40 to 240: %.3f to %.3f m back\n", b.least, b.most);
    check(as_at_30(b, 1.0 / 40), "with frames of changing length: ours is not as far back as at 30", b.least, b.most);
}

}  // namespace

int main() {
    const char* const name = "safe_place_test";
    eboot_kit::load(name);
    check(std::memcmp(eboot_kit::at(safe_place::kPush), safe_place::kPushBytes, sizeof(safe_place::kPushBytes)) == 0 &&
              std::memcmp(eboot_kit::at(safe_place::kCounted), safe_place::kCountedBytes, sizeof(safe_place::kCountedBytes)) == 0,
          "the code's bytes are not the ones expected");
    eboot_kit::stub(kGoesOn, reinterpret_cast<const void*>(&safe_place_ret));
    const std::uint64_t page = safe_place::kPush & ~0xfffull;
    void* near = mmap(reinterpret_cast<void*>(0x20000000), 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (near == MAP_FAILED || mprotect(reinterpret_cast<void*>(page), 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
        std::printf("%s: no page near the image\n", name);
        return 1;
    }
    auto* code = static_cast<std::uint8_t*>(near);
    const std::uint64_t at = reinterpret_cast<std::uint64_t>(near);
    g_ticks = reinterpret_cast<int*>(code + 0x800);
    check(safe_place::stub(code, at, 0, g_ticks) == safe_place::kStubBytes, "the stub cannot be written");
    link_world();
    if (g_failed) return 1;
    eboot_kit::Rng rng(0x1d4183d);
    frames(rng, 20000, at);
    rates(rng, at);
    // The control: the game's own code, a place a frame.
    place(false, 0);
    for (const int fps : {60, 120, 240}) {
        const Behind b = behind([&](int) { return 1.0f / static_cast<float>(fps); }, 5);
        std::printf("the game's own at %d: %.3f m back\n", fps, b.least);
        check(!as_at_30(b, 0.0), "the game's own passes for ours", b.least, b.most);
    }
    const int failed = g_failed;
    // Planted: the branch the other way round, the count not cleared, the step not kept.
    std::uint8_t good[safe_place::kStubBytes];
    std::memcpy(good, code, sizeof(good));
    constexpr struct {
        std::size_t at, n;
        std::uint8_t to[4];
    } kMistakes[] = {{13, 1, {0x75}}, {32, 2, {0x90, 0x90}}, {28, 4, {0x90, 0x90, 0x90, 0x90}}};
    g_quiet = true;
    int caught = 0;
    for (const auto& m : kMistakes) {
        std::memcpy(code + m.at, m.to, m.n);
        g_failed = 0;
        frames(rng, 200, at);
        rates(rng, at);
        caught += g_failed != 0;
        if (!g_failed) std::printf("FAIL: the mistake at %zu is not caught\n", m.at);
        std::memcpy(code, good, sizeof(good));
    }
    std::printf("%s: %d failed; %d of %zu planted mistakes caught\n", name, failed, caught, std::size(kMistakes));
    return failed || caught != static_cast<int>(std::size(kMistakes));
}
