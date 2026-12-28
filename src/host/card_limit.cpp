// The signs of host/card_limit.h, gathered: the card's by the thread that submits, the others by the main thread once a frame.
// What comes of them is Gpu::card_limit, which the draws into the main geometry pass go by.
#include "host/card_limit.h"

#include <cstdio>
#include <cstdlib>

#include "core/host_clock.h"
#include "host/gpu.h"
#include "host/gpu_internal.h"
#include "host/gxvk_lists.h"
#include "log.h"

namespace gpu {
namespace {
std::atomic<bool> g_on{false};   // the device has a saving that goes by this
std::atomic<bool> g_dry{false};  // since the last frame, a submission found the card with nothing left to do
// Written by the main thread alone, for the report.
struct Count {
    std::atomic<std::uint64_t> n{0};
    void one() { n.store(get() + 1, std::memory_order_relaxed); }
    std::uint64_t get() const { return n.load(std::memory_order_relaxed); }
} g_frames, g_held, g_dried, g_limited, g_turns;
}  // namespace

void card_limit_start() { g_on.store(true, std::memory_order_relaxed); }

int card_limit_told() {
    static const int told = [] {
        const char* const e = std::getenv("BBHOST_TEST_CARD_LIMIT");
        return e && *e >= '0' && *e <= '9' ? std::atoi(e) : -1;
    }();
    return told;
}

void card_limit_submits(std::uint64_t before) {
    // (One dry submission says it for the frame: the driver isn't asked again until the next.)
    if (!g_on.load(std::memory_order_relaxed) || g_dry.load(std::memory_order_relaxed)) return;
    std::uint64_t done = 0;
    if (vkGetSemaphoreCounterValue(g.device, g.timeline, &done) == VK_SUCCESS && done >= before) g_dry.store(true, std::memory_order_relaxed);
}

}  // namespace gpu

std::string host_gpu_card_limit_report(bool all) {
    using namespace gpu;
    using ull = unsigned long long;
    static std::atomic<std::uint64_t> last[5];
    ull n[5];
    const Count* const counts[5] = {&g_limited, &g_frames, &g_turns, &g_held, &g_dried};
    for (int k = 0; k < 5; ++k) {
        const std::uint64_t now = counts[k]->get();
        n[k] = static_cast<ull>(all ? now : now - last[k].exchange(now, std::memory_order_relaxed));
    }
    if (!n[1]) return {};
    char b[320];
    std::snprintf(b, sizeof(b),
                  "the graphics card the limit in %llu of %llu frames in the world (host/card_limit.h), %llu changes; held by the frame limiter "
                  "%llu, and %llu of the others with the card run dry",
                  n[0], n[1], n[2], n[3], n[4]);
    return card_limit_told() < 0 ? b : std::string(b) + "; the savings go by BBHOST_TEST_CARD_LIMIT instead";
}

void host_gpu_frame_paced(std::uint64_t wait_ns, bool loading, bool generating) {
    using namespace gpu;
    if (!g_on.load(std::memory_order_relaxed)) return;
    static card_limit::Judge judge;
    static std::uint64_t at = 0, busy_at = 0;  // the clocks at the window's start (0: none begun)
    static int since = 0;  // it changed, in frames
    const int told = card_limit_told();
    if (told == 0 || told == 1) {
        g.card_limit.store(told == 1, std::memory_order_relaxed);
    } else if (told > 1 && ++since >= told) {
        since = 0;
        g.card_limit.store(!g.card_limit.load(std::memory_order_relaxed), std::memory_order_relaxed);
    }
    const bool dry = g_dry.exchange(false, std::memory_order_relaxed), held = wait_ns >= card_limit::kHeldNs;
    if (loading) {
        judge.rest();
        at = 0;
        return;
    }
    const auto clocks = [] {
        at = host_clock_monotonic_ns();
        busy_at = gxvk_lists::cp_cpu_ns();
    };
    if (!at) clocks();
    const bool was = judge.limit();
    if (generating) {
        judge.generated();
        at = 0;
    } else if (judge.frame(held, dry)) {
        const std::uint64_t from = at, busy_from = busy_at;
        clocks();
        judge.decide(busy_at > busy_from ? busy_at - busy_from : 0, at - from);
    }
    const bool is = judge.limit();
    g_frames.one();
    if (held) g_held.one();
    else if (dry) g_dried.one();
    if (is) g_limited.one();
    if (is == was) return;
    g_turns.one();
    if (told >= 0) return;
    g.card_limit.store(is, std::memory_order_relaxed);
    if (g_turns.get() <= 8)
        host_log("gpu: %s (host/card_limit.h)",
                 is ? "the frame rate waits for the graphics card and the processor has room: the world's meshes and walls are drawn to spare the card"
                    : "the frame rate does not wait for the graphics card, or the processor has no room left: the world's meshes are drawn as the game has them");
}
