#include "guest_abi.h"
#include "engine/cloth_wind.h"

#include "core/elf.h"
#include "core/memory.h"
#include "engine/addr.h"
#include "engine/graphics_patch.h"
#include "log.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

// The three seeds' calls of fmodf (the thunk at 0x24b54f0), each after
// `vmovss xmm1, [1000.0]; vmovss xmm0, [the wind's clock]` and before
// `vmulss xmm0, xmm0, [1000.0]; vcvttss2si rsi, xmm0`.
constexpr std::uint64_t kFmodf = 0x24b54f0;
constexpr std::uint64_t kSeedCalls[] = {0x1452356, 0x1452b77, 0x1453db9};
// What follows each call: vmulss xmm0, xmm0, [rip+d]; vcvttss2si rsi, xmm0.
constexpr std::uint8_t kAfterCall[] = {0xc5, 0xfa, 0x59, 0x05};
constexpr std::uint8_t kToSeed[] = {0xc4, 0xe1, 0xfa, 0x2c, 0xf0};

constexpr int kSites = 3, kScaled = 2;

const bool g_wanted = [] {
    const char* e = std::getenv("BBHOST_CLOTH_WIND");
    return !(e && e[0] == '0');
}();
const bool g_trace = [] {
    const char* e = std::getenv("BBHOST_CLOTH_WIND_TRACE");
    return e && e[0] == '1';
}();

std::mutex g_mu;  // the cloth's winds are read from the cloth's jobs: some thirty calls a frame
cloth_wind::Holds g_holds[kSites];
double g_game_s = 0.0;   // game time, summed from the frames' steps (under g_mu)
std::uint64_t g_tick = 0;
bool g_holding = false;  // this frame is shorter than the game's own
float g_clock = 0.0f;    // the wind's clock as the first two sites last saw it
// The trace's second (under g_mu).
struct Trace {
    std::uint64_t calls = 0, held = 0, seeds = 0;
    float lo = 0.0f, hi = 0.0f;
    std::int32_t last_seed = -1;
};
Trace g_tr[kSites];
std::uint64_t g_frames = 0;
double g_trace_from = 0.0;

std::uint64_t slide_of(ElfImage* image) { return image->mem.slide - kPreferredGuestSlide; }

// fmodf's call: xmm0 the wind's clock (the stub keeps xmm0-7 at saved - 136,
// rewritable: core/thunk.h). Returns 0: the call goes on with what is there.
std::int64_t seed_call(int site, std::uint64_t* saved) {
    auto* xmm0 = reinterpret_cast<std::uint8_t*>(saved) - 136;
    float t = 0.0f;
    std::memcpy(&t, xmm0, sizeof(t));
    if (!(t == t)) return 0;  // NaN: as the game has it
    std::lock_guard<std::mutex> lock(g_mu);
    float seed_t = t;
    if (site != kScaled) g_clock = t;
    if (g_holding && g_wanted) {
        const float reach = cloth_wind::reach_of(cloth_wind::kReach, site == kScaled, t, g_clock);
        if (reach > 0.0f) seed_t = g_holds[site].hold(g_tick, t, reach);
        if (seed_t != t) std::memcpy(xmm0, &seed_t, sizeof(seed_t));
    }
    if (g_trace) {
        Trace& tr = g_tr[site];
        if (!tr.calls || t < tr.lo) tr.lo = t;
        if (!tr.calls || t > tr.hi) tr.hi = t;
        const std::int32_t seed = cloth_wind::seed_of(seed_t);
        if (seed != tr.last_seed) ++tr.seeds;
        tr.last_seed = seed;
        if (seed_t != t) ++tr.held;
        ++tr.calls;
    }
    return 0;
}
GUEST_ABI std::int64_t seed_hook_0(std::uint64_t, std::uint64_t* saved) { return seed_call(0, saved); }
GUEST_ABI std::int64_t seed_hook_1(std::uint64_t, std::uint64_t* saved) { return seed_call(1, saved); }
GUEST_ABI std::int64_t seed_hook_2(std::uint64_t, std::uint64_t* saved) { return seed_call(2, saved); }
void* const kHooks[kSites] = {reinterpret_cast<void*>(&seed_hook_0), reinterpret_cast<void*>(&seed_hook_1),
                              reinterpret_cast<void*>(&seed_hook_2)};

}  // namespace

bool cloth_wind_install(ElfImage* image) {
    if (!g_wanted && !g_trace) {
        host_log("cloth wind: the game's own (BBHOST_CLOTH_WIND=0): above 30 fps a new gust each 1/60 s, twice 30's");
        return false;
    }
    const std::uint64_t s = slide_of(image);
    for (const std::uint64_t at : kSeedCalls) {
        const auto* p = static_cast<const std::uint8_t*>(guest_ptr(image->mem, s + at));
        std::int32_t rel = 0;
        std::memcpy(&rel, p + 1, 4);
        if (p[0] != 0xe8 || s + at + 5 + static_cast<std::int64_t>(rel) != s + kFmodf ||
            std::memcmp(p + 5, kAfterCall, sizeof kAfterCall) != 0 || std::memcmp(p + 13, kToSeed, sizeof kToSeed) != 0) {
            host_log("cloth wind: 0x%llx is not a wind seed's fmodf; above 30 fps the cloth's gusts stay 1/60 s long, twice 30's count",
                     static_cast<unsigned long long>(at));
            return false;
        }
    }
    int placed = 0;
    for (int k = 0; k < kSites; ++k) {
        if (engine_call_site_hook(image, s + kSeedCalls[k], s + kFmodf, kHooks[k])) ++placed;
        else host_log("cloth wind: the seed at 0x%llx could not be hooked", static_cast<unsigned long long>(kSeedCalls[k]));
    }
    if (!placed) return false;
    host_log("cloth wind: a gust lasts a thirtieth of a second of game time at every frame rate - the %d wind seeds are made from "
             "the wind's clock as each 1/30 s began (engine/cloth_wind.h; BBHOST_CLOTH_WIND=0: a new gust each 1/60 s)%s",
             placed, g_wanted ? "" : " - traced only, not held (BBHOST_CLOTH_WIND=0)");
    return true;
}

void cloth_wind_frame(float step) {
    if (!(step > 0.0f)) return;
    std::lock_guard<std::mutex> lock(g_mu);
    g_game_s += static_cast<double>(step);
    g_tick = cloth_wind::tick_of(g_game_s);
    g_holding = cloth_wind::held_frame(step);
    if (!g_trace) return;
    ++g_frames;
    if (g_game_s - g_trace_from < 1.0) return;
    char sites[320];
    int n = 0;
    for (int k = 0; k < kSites && n < static_cast<int>(sizeof(sites)); ++k) {
        const Trace& tr = g_tr[k];
        n += std::snprintf(sites + n, sizeof(sites) - static_cast<std::size_t>(n), "; 0x%llx %llu calls (%llu held), %llu seeds, %.3f to %.3f",
                           static_cast<unsigned long long>(kSeedCalls[k]), static_cast<unsigned long long>(tr.calls),
                           static_cast<unsigned long long>(tr.held), static_cast<unsigned long long>(tr.seeds), static_cast<double>(tr.lo),
                           static_cast<double>(tr.hi));
        g_tr[k] = Trace{};
    }
    host_log("cloth wind: %.2f game s, %llu frames%s%s", g_game_s - g_trace_from, static_cast<unsigned long long>(g_frames), sites,
             g_holding ? "" : " (frames as long as the game's own: not held)");
    g_trace_from = g_game_s;
    g_frames = 0;
}
