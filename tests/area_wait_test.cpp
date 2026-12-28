// The wait between the last of an old area and the first of a new one
// (engine/area_wait.h), in the game's own code: the world's update
// (sub_1965450) in the loaded eboot over made-up frames, as the game has it
// and with ours in place.
//   - In play ours leaves the countdown as the game's own does, bit for bit,
//     and gives the areas the same time and the same word to hold.
//   - On a loading screen a new area begins three frames after the last of an
//     old one, however short they are, as it does at the console's 30 a
//     second; the areas still get the frame's own time.
// Each planted mistake is caught. Skips without the 1.09 eboot.
#include "engine/area_wait.h"

#include "decomp/eboot_kit.h"
#include "guest_abi.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr std::uint64_t kUpdate = 0x1965450, kEvents = 0x19659f0, kAreaLeft = 0x1951220, kAreaUpdate = 0x1951390;
constexpr int kMostAreas = 4;
constexpr float kConsole = 1.0f / 30.0f;

// The world, as far as its update reads it: no map block in it, and its areas.
struct alignas(16) World {
    std::uint8_t to2b18[0x2b18];
    std::int32_t areas, pad0;
    std::uint8_t* area;            // +0x2b20, 0x110 bytes each
    float countdown, set_back_to;  // +0x2b28
    std::int32_t blocks, pad1;
    void* block;
    std::int32_t wanted[3];  // +0x2b40
    std::uint8_t flags[4];   // +0x2b4c
    std::int32_t events;     // +0x2b50: 2, nothing of them on its way
    std::uint8_t rest[12];
};
static_assert(offsetof(World, area) == 0x2b20 && offsetof(World, countdown) == 0x2b28 && offsetof(World, block) == 0x2b38 && offsetof(World, events) == 0x2b50);
World g_world;
std::uint8_t g_area[kMostAreas][0x110];

std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// A frame: its time, the events' state, and the areas that have something of an old one left.
struct Frame {
    float dt;
    std::int32_t events;
    unsigned left;
};
// What the update made of it.
struct Made {
    std::uint32_t countdown = 0;
    std::uint32_t dt[kMostAreas] = {};
    std::uint32_t hold[kMostAreas] = {};
    int areas = 0;
    bool operator==(const Made& o) const { return std::memcmp(this, &o, sizeof(Made)) == 0; }
};
Frame g_now{};
Made g_made;

int area_of(const std::uint8_t* a) { return static_cast<int>((a - g_area[0]) / 0x110); }
GUEST_ABI void events(World*) {}
GUEST_ABI std::uint32_t area_left(const std::uint8_t* a) { return 0xabcd00u | (g_now.left >> area_of(a) & 1); }  // (its answer is al)
GUEST_ABI void area_update(const std::uint8_t* a, float dt, std::uint32_t hold) {
    const int i = area_of(a);
    g_made.dt[i] = bits(dt);
    g_made.hold[i] = hold;
    ++g_made.areas;
}

std::vector<Made> run(const std::vector<Frame>& frames, int areas) {
    std::memset(&g_world, 0, sizeof(g_world));
    g_world.areas = areas;
    g_world.area = g_area[0];
    g_world.set_back_to = 0.1f;
    std::vector<Made> made;
    for (const Frame& f : frames) {
        g_now = f;
        g_made = Made{};
        g_world.events = f.events;
        eboot_kit::fn<GUEST_ABI void (*)(World*, float)>(kUpdate)(&g_world, f.dt);
        g_made.countdown = bits(g_world.countdown);
        made.push_back(g_made);
    }
    return made;
}

// The same in plain words.
std::vector<Made> model(const std::vector<Frame>& frames, int areas, float least) {
    float t = 0;
    std::vector<Made> made;
    for (const Frame& f : frames) {
        t -= std::max(f.dt, least);
        bool hold = t > 0;
        if (!hold) t = 0;
        if (f.events != 2 || (areas && f.left & ((1u << areas) - 1))) t = 0.1f, hold = true;
        Made m;
        for (int i = 0; i < areas; ++i) m.dt[i] = bits(f.dt), m.hold[i] = hold;
        m.areas = areas;
        m.countdown = bits(t);
        made.push_back(m);
    }
    return made;
}

int g_failed = 0;
bool g_quiet = false;
void check(bool ok, const char* what, long a = 0, long b = 0) {
    if (ok) return;
    if (++g_failed <= 20 && !g_quiet) std::printf("FAIL: %s (%ld, %ld)\n", what, a, b);
}

void place(bool ours, std::uint64_t stub_at) {
    std::uint8_t b[sizeof(area_wait::kReadBytes)];
    std::memcpy(b, area_wait::kReadBytes, sizeof(b));
    if (ours) (void)area_wait::jump(b, 0, stub_at);
    std::memcpy(eboot_kit::at(area_wait::kRead), b, sizeof(b));
}

// From the last frame with something left to the first in which no area holds.
void waits(const std::vector<Frame>& frames, const std::vector<Made>& made, std::vector<int>& out) {
    int last = -1;
    for (std::size_t i = 0; i < frames.size(); ++i) {
        if (bits(0.1f) == made[i].countdown) last = static_cast<int>(i);
        else if (last >= 0 && made[i].areas && !made[i].hold[0]) out.push_back(static_cast<int>(i) - last), last = -1;
    }
}

struct Seen {
    std::vector<int> game, ours;
    long frames = 0;
};

void sequences(eboot_kit::Rng& rng, int cases, std::uint64_t stub_at, std::atomic<float>* least, float in_play, Seen& seen) {
    for (int c = 0; c < cases; ++c) {
        const int areas = rng.range(0, kMostAreas);
        const float rates[] = {kConsole, 1.0f / 60.0f, 1.0f / 120.0f, 0.0f};
        const float even = rates[rng.range(0, 3)];
        std::vector<Frame> frames(static_cast<std::size_t>(rng.range(50, 300)));
        int left_for = rng.range(0, 10);
        for (Frame& f : frames) {
            f.dt = even > 0 ? even : rng.chance(0.02) ? 0.0f : rng.uniform(0.002f, rng.chance(0.1) ? 0.2f : 0.02f);
            if (left_for == 0 && rng.chance(0.02)) left_for = rng.range(1, 10);
            const bool left = left_for > 0 && left_for-- > 0;
            const bool by_events = rng.chance(0.2);
            f.events = left && by_events ? rng.range(0, 1) : 2;
            f.left = left && !by_events ? 1u << rng.range(0, kMostAreas - 1) : 0;
        }
        place(false, 0);
        const std::vector<Made> game = run(frames, areas);
        check(game == model(frames, areas, 0.0f), "the game's own is not what this test takes it for", c, areas);
        place(true, stub_at);
        least->store(in_play);
        check(run(frames, areas) == game, "in play: otherwise than the game's own", c, areas);
        least->store(area_wait::kOnLoadingScreens);
        const std::vector<Made> ours = run(frames, areas);
        check(ours == model(frames, areas, kConsole), "on a loading screen: not the console's frames", c, areas);
        if (even == kConsole) check(ours == game, "on a loading screen at 30 a second: otherwise than the game's own", c, areas);
        waits(frames, game, seen.game);
        waits(frames, ours, seen.ours);
        seen.frames += static_cast<long>(frames.size());
    }
}

}  // namespace

int main() {
    const char* const name = "area_wait_test";
    eboot_kit::load(name);
    using namespace area_wait;
    check(std::memcmp(eboot_kit::at(kRead), kReadBytes, sizeof(kReadBytes)) == 0 && std::memcmp(eboot_kit::at(kReadOn), kOnBytes, sizeof(kOnBytes)) == 0,
          "the code's bytes are not the ones expected");
    eboot_kit::stub(kEvents, reinterpret_cast<const void*>(&events));
    eboot_kit::stub(kAreaLeft, reinterpret_cast<const void*>(&area_left));
    eboot_kit::stub(kAreaUpdate, reinterpret_cast<const void*>(&area_update));
    void* near = mmap(reinterpret_cast<void*>(0x20000000), 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (near == MAP_FAILED || mprotect(reinterpret_cast<void*>(kRead & ~0xfffull), 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
        std::printf("%s: no page near the image\n", name);
        return 1;
    }
    auto* code = static_cast<std::uint8_t*>(near);
    const std::uint64_t at = reinterpret_cast<std::uint64_t>(near);
    auto* least = new (code + 0x800) std::atomic<float>{kInPlay};
    check(stub(code, at, 0, least) == kStubBytes, "the stub cannot be written");
    if (g_failed) return 1;
    eboot_kit::Rng rng(kUpdate);
    Seen seen;
    sequences(rng, 2000, at, least, kInPlay, seen);
    if (seen.game.empty() || seen.ours.empty()) return std::printf("%s: no wait seen\n", name), 1;
    const auto [game_least, game_most] = std::minmax_element(seen.game.begin(), seen.game.end());
    const auto [ours_least, ours_most] = std::minmax_element(seen.ours.begin(), seen.ours.end());
    std::printf("%ld frames, %zu waits: %d to %d frames in play, %d to %d on a loading screen\n", seen.frames, seen.ours.size(), *game_least, *game_most, *ours_least,
                *ours_most);
    check(*ours_most == 3 && *game_most > 12, "the waits are not the ones expected", *ours_most, *game_most);
    const int failed = g_failed;
    // Planted: the lesser of the two times, the countdown not read, and a frame of play counted as one of the console's.
    g_quiet = true;
    int caught = 0;
    for (int m = 0; m < 3; ++m) {
        std::uint8_t good[kStubBytes];
        std::memcpy(good, code, sizeof(good));
        if (m == 0) code[16] = 0x5d;
        if (m == 1) std::memset(code + 18, 0x90, sizeof(kReadBytes));
        g_failed = 0;
        Seen ignored;
        sequences(rng, 100, at, least, m == 2 ? kOnLoadingScreens : kInPlay, ignored);
        caught += g_failed != 0;
        if (!g_failed) std::printf("FAIL: planted mistake %d is not caught\n", m + 1);
        std::memcpy(code, good, sizeof(good));
    }
    std::printf("%s: %d failed; %d of 3 planted mistakes caught\n", name, failed, caught);
    return failed || caught != 3;
}
