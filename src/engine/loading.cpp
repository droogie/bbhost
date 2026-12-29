#include "guest_abi.h"
#include "engine/loading.h"
#include "core/elf.h"
#include "core/memory.h"
#include "decomp/files/unpack.h"
#include "decomp/tasks/runner.h"
#include "engine/graphics_patch.h"

#include "engine/addr.h"
#include "engine/area_wait.h"
#include "engine/frame_rate.h"
#include "engine/map_parts.h"
#include "hle/fs.h"
#include "hle/modules.h"
#include "hle/np.h"
#include "host/gpu.h"
#include "host/settings.h"
#include "log.h"

#include <cstdlib>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>

namespace {

constexpr std::uint64_t kNowLoadingRequested = 0x596286b;  // u8
constexpr std::uint64_t kNowLoadingHelper = 0x593e8b8;     // CSNowLoadingHelper*
// SprjRemo* (written in SprjRemoStep::STEP_Init); its manager at +8 has a
// running flag in +0x168 bit 0 and a count of queued cutscenes at +0xf8
// (Kyo's offsets): a cutscene's events are timed for the frame rate, so a
// load it follows keeps the cap.
constexpr std::uint64_t kSprjRemo = 0x5940058;
std::atomic<bool> g_fast{false};
std::atomic<bool> g_cutscene{false};
const bool g_fast_enabled = [] {
    const char* e = std::getenv("BBHOST_FAST_LOADING");
    return !(e && e[0] == '0');
}();

std::uint64_t g_slide = 0;
std::atomic<bool> g_loading{false};
std::atomic<std::uint64_t> g_load_seq{0};  // loading screens so far (loading_tick)
std::atomic<bool> g_in_world{false};
std::chrono::steady_clock::time_point g_start;

template <typename T>
T at(std::uint64_t va) {
    return *reinterpret_cast<const volatile T*>(static_cast<std::uintptr_t>(va));
}

std::uint64_t guest(std::uint64_t bn) { return g_slide + (bn - kPreferredGuestSlide); }

// ---- the loading screen's wait for the shaders ----
// The in-game step's last state (sub_1d3a3e0; patches/quick-reentry.toml has
// the step) starts the game - InGameStart, the characters on, the loading
// screen down - once its minimum-time countdown (+0x278, seconds, which the
// step takes down by the frame's time) is at 0 and the area says it is ready;
// until then it returns and is called again the next frame, the world not
// yet updated (the in-game update, sub_1d3ac10, is the step after it). That
// is where the game sat out its 12 s minimum after a death or a lamp's
// travel, so holding the countdown up is waiting where the game itself waits:
// the loading screen stays up, the multiplayer wait (+0x27c) and the
// readiness check run as ever.
//
// It is held while the precompile still has work for the shaders the load
// made (host_gpu_load_backlog: the jobs its loading screen queued, with their
// predicted variants, not all done, and its work cold - translations missed
// since its loading screen came, or a start whose translation cache was
// empty), up to the cap: a warm load, whose shaders are all in the caches,
// does not wait at all, and the older jobs behind them keep no loading screen
// up (the minute after a wait that let them all wait wanted 1 of 883).
// Decided at the state's first call of each load, given up at the cap or when
// the load's jobs are done; one line a held load says how long, what was
// built and what was left.
// BBHOST_LOAD_HOLD=0 turns it off; BBHOST_LOAD_HOLD_S=<seconds> sets the cap;
// BBHOST_LOAD_HOLD_TEST_S=<seconds> (checks) holds every load that long
// whatever the shaders, to look at what a hold leaves the world as.
constexpr std::uint64_t kLoadLastState = 0x1d3a3e0;
// push rbp; mov rbp, rsp; push r15; push r14; push r13; push r12; push rbx; sub rsp, 0x58
constexpr std::uint8_t kLoadLastStatePrologue[17] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41,
                                                     0x55, 0x41, 0x54, 0x53, 0x48, 0x83, 0xec, 0x58};
constexpr std::uint64_t kStepMinimum = 0x278;  // float: the step's minimum-time countdown
const bool g_hold_enabled = [] {
    const char* e = std::getenv("BBHOST_LOAD_HOLD");
    return !(e && e[0] == '0');
}();
const double g_hold_cap_s = [] {
    const char* e = std::getenv("BBHOST_LOAD_HOLD_S");
    const double v = e && *e ? std::atof(e) : 10.0;
    return v > 0.0 ? v : 10.0;
}();
const double g_hold_test_s = [] {
    const char* e = std::getenv("BBHOST_LOAD_HOLD_TEST_S");
    return e && *e ? std::max(0.0, std::atof(e)) : 0.0;
}();
// The game's main thread alone runs the state (its in-game task line).
struct LoadHold {
    std::uint64_t load = ~0ull;  // the loading screen it was decided for (g_load_seq)
    bool holding = false, forced = false, test = false;
    std::chrono::steady_clock::time_point since{};
    std::size_t jobs_at_start = 0, own_at_start = 0, boot_at_start = 0;
};
LoadHold g_hold;
std::atomic<std::uint64_t> g_holds{0}, g_holds_capped{0}, g_held_ms{0};

bool hold_wanted() {
    const auto now = std::chrono::steady_clock::now();
    const std::uint64_t seq = g_load_seq.load(std::memory_order_relaxed);
    if (g_hold.load != seq) {
        g_hold = LoadHold{};
        g_hold.load = seq;
        // A load into another player's world never waits (nor one while the online state is in doubt): the host's game
        // sends a visitor back if it is long on the way. The trip home and solo loads keep the rule.
        if (const char* why = hle_np_load_must_not_wait()) {
            host_log("loading: not held - online: %s", why);
            return false;
        }
        const HostLoadBacklog b = host_gpu_load_backlog();
        g_hold.test = g_hold_test_s > 0.0;
        if (g_hold.test || (host_settings_ref().finish_shaders && b.cold && b.own > 0)) {
            g_hold.holding = true;
            g_hold.since = now;
            g_hold.jobs_at_start = b.jobs;
            g_hold.own_at_start = b.own;
            g_hold.boot_at_start = b.start_cold ? b.boot : 0;
            g_holds.fetch_add(1, std::memory_order_relaxed);
            host_gpu_set_load_hold(true);
        }
        return g_hold.holding;
    }
    if (!g_hold.holding) return false;
    const HostLoadBacklog b = host_gpu_load_backlog();
    const double s = std::chrono::duration<double>(now - g_hold.since).count();
    // Asked again at every frame of the hold: a guest can start to join, or an invitation come, while the screen is held.
    const char* const online = hle_np_load_must_not_wait();
    const bool drained = !g_hold.test && !b.own, capped = !g_hold.test && b.own && s >= g_hold_cap_s, tested = g_hold.test && s >= g_hold_test_s;
    if (online || drained || capped || tested) {
        g_hold.holding = false;
        host_gpu_set_load_hold(false);  // the builds left are noted, for what they were worth (host_gpu_load_hold_report)
        const std::uint64_t ms = static_cast<std::uint64_t>(s * 1000.0);
        g_held_ms.fetch_add(ms, std::memory_order_relaxed);
        if (capped && !online) g_holds_capped.fetch_add(1, std::memory_order_relaxed);
        host_log("loading: held %llu ms for the shaders, the load's %zu builds (%zu of them the start's; of %zu it queued) done but %zu, %zu older "
                 "ones left - released %s (flip %llu)", static_cast<unsigned long long>(ms), g_hold.own_at_start, g_hold.boot_at_start, b.own_queued, b.own,
                 b.jobs - std::min(b.jobs, b.own),
                 online ? (std::string("- online: ") + online).c_str() : drained ? "as the load's were done" : capped ? "at the cap" : "at BBHOST_LOAD_HOLD_TEST_S",
                 static_cast<unsigned long long>(hle_video_flip_count()));
    }
    return g_hold.holding;
}

// sub_1d3a3e0's entry: the step in rdi.
GUEST_ABI std::int64_t last_state_hook(std::uint64_t, const std::uint64_t* saved) {
    const std::uint64_t step = saved[5];
    if (!step || !g_hold_enabled) return 0;
    auto* minimum = reinterpret_cast<float*>(static_cast<std::uintptr_t>(step + kStepMinimum));
    if (hold_wanted()) {
        if (*minimum < 1.0f) {  // the game's own countdown, where it runs longer, is left to it
            *minimum = 1.0f;
            g_hold.forced = true;
        }
    } else if (g_hold.forced) {
        g_hold.forced = false;
        if (*minimum <= 1.0f) *minimum = 0.0f;  // the state goes on this frame
    }
    return 0;  // the state runs as ever
}

// ---- all the unpacking threads on a loading screen ----
// What the file loaders read is unpacked and built by the resource system's
// post-processors (Core.Res.PostProcessor_0 to _2; decomp/files/unpack.cpp),
// and SprjFileRepository::ApplyWorkerMode (sub_1827e50) lets two of the three
// work: _0 and _1 in play, _0 and _2 on a loading screen. The third is held,
// by a 0 in its state word. Here _1 goes on working on a loading screen: the
// 0 becomes the 2 it starts with and play leaves there, so it needs no waking.
// (All three in play: patches/ingame-post-processors.toml.)
// BBHOST_LOADING_UNPACKERS=2: two, as the game has it.
constexpr std::uint64_t kHoldsPostProcessor1 = 0x182804f;
void loading_unpackers_install(ElfImage* image) {
    if (const char* e = std::getenv("BBHOST_LOADING_UNPACKERS"); e && e[0] == '2') {
        host_log("loading: two of the three unpacking threads work on a loading screen, as the game has it (BBHOST_LOADING_UNPACKERS=2)");
        return;
    }
    static constexpr std::uint8_t kStores[8] = {0x41, 0xc7, 0x84, 0x24, 0x88, 0x09, 0x00, 0x00};  // mov dword [r12+0x988], and the 4 bytes it writes
    const std::uint64_t at = image->mem.slide + (kHoldsPostProcessor1 - kPreferredGuestSlide);
    auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, at));
    if (std::memcmp(p, kStores, sizeof kStores) != 0) {
        host_log("loading: refused, 0x%llx is not where the second unpacking thread is held; two work on a loading screen",
                 static_cast<unsigned long long>(kHoldsPostProcessor1));
        return;
    }
    if (p[8] == 0) {  // (a player's patch file may have set it)
        if (!guest_protect_rwx(&image->mem, at & ~0xfffull, 0x1000)) {
            host_log("loading: cannot unprotect the unpacking threads' switch; two work on a loading screen");
            return;
        }
        p[8] = 2;
        guest_protect_rx(&image->mem, at & ~0xfffull, 0x1000);
    }
    host_log("loading: all three unpacking threads work on a loading screen (BBHOST_LOADING_UNPACKERS=2: two, as the game has it)");
}

// ---- all of a map block's parts in a frame on a loading screen (engine/map_parts.h) ----
std::atomic<std::int32_t> g_parts_a_frame{map_parts::kInPlay};  // what the game's walk of them reads (loading_tick)
void loading_parts_install(ElfImage* image) {
    using namespace map_parts;
    if (const char* e = std::getenv("BBHOST_LOADING_PARTS"); e && std::atoi(e) == kInPlay) {
        host_log("loading: a loading screen goes through a map block's parts 20 a frame, as the game has it (BBHOST_LOADING_PARTS=20)");
        return;
    }
    static_assert(sizeof(g_parts_a_frame) == 4 && decltype(g_parts_a_frame)::is_always_lock_free);
    const std::uint64_t slide = image->mem.slide - kPreferredGuestSlide, budget = slide + kBudget;
    auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, budget));
    const bool ours = std::memcmp(p, kBudgetBytes, sizeof(kBudgetBytes)) == 0 && std::memcmp(p + (kBudgetOn - kBudget), kOnBytes, sizeof(kOnBytes)) == 0;
    auto* c = ours ? static_cast<std::uint8_t*>(engine_exec_page_near(budget)) : nullptr;
    const std::uint64_t at = reinterpret_cast<std::uint64_t>(c);
    const std::uint64_t lo = budget & ~0xfffull, hi = (slide + kAgain + sizeof(kNop) + 0xfff) & ~0xfffull;
    std::uint8_t to_stub[sizeof(kBudgetBytes)];
    if (!c || stub(c, at, slide, &g_parts_a_frame) != kStubBytes || !jump(to_stub, slide, at) || !guest_protect_rwx(&image->mem, lo, hi - lo)) {
        host_log("loading: refused, 0x%llx is not where a map block's parts are counted; a loading screen goes through them 20 a frame",
                 static_cast<unsigned long long>(kBudget));
        return;
    }
    std::memcpy(p + (kAgain - kBudget), kNop, sizeof(kNop));
    std::memcpy(p, to_stub, sizeof(to_stub));
    guest_protect_rx(&image->mem, lo, hi - lo);
    host_log("loading: a loading screen goes through all of a map block's parts in a frame (BBHOST_LOADING_PARTS=20: 20, as the game has it)");
}

// ---- the wait between two areas, counted in frames on a loading screen (engine/area_wait.h) ----
std::atomic<float> g_frame_counts{area_wait::kInPlay};  // the least a frame takes off the game's countdown (loading_tick)
void loading_wait_install(ElfImage* image) {
    using namespace area_wait;
    if (const char* e = std::getenv("BBHOST_LOADING_WAIT"); e && std::atoi(e) == 100) {
        host_log("loading: a loading screen waits 100 ms between two areas, as the game has it (BBHOST_LOADING_WAIT=100)");
        return;
    }
    static_assert(sizeof(g_frame_counts) == 4 && decltype(g_frame_counts)::is_always_lock_free);
    const std::uint64_t slide = image->mem.slide - kPreferredGuestSlide, read = slide + kRead;
    auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, read));
    const bool ours = std::memcmp(p, kReadBytes, sizeof(kReadBytes)) == 0 && std::memcmp(p + (kReadOn - kRead), kOnBytes, sizeof(kOnBytes)) == 0;
    auto* c = ours ? static_cast<std::uint8_t*>(engine_exec_page_near(read)) : nullptr;
    const std::uint64_t at = reinterpret_cast<std::uint64_t>(c);
    const std::uint64_t lo = read & ~0xfffull, hi = (read + sizeof(kReadBytes) + 0xfff) & ~0xfffull;
    std::uint8_t to_stub[sizeof(kReadBytes)];
    if (!c || stub(c, at, slide, &g_frame_counts) != kStubBytes || !jump(to_stub, slide, at) || !guest_protect_rwx(&image->mem, lo, hi - lo)) {
        host_log("loading: refused, 0x%llx is not where the wait between two areas is counted; a loading screen waits 100 ms there",
                 static_cast<unsigned long long>(kRead));
        return;
    }
    std::memcpy(p, to_stub, sizeof(to_stub));
    guest_protect_rx(&image->mem, lo, hi - lo);
    host_log("loading: a loading screen waits three frames between two areas (BBHOST_LOADING_WAIT=100: 100 ms, as the game has it)");
}

}  // namespace

void loading_install(ElfImage* image) {
    if (!image || image->sha256 != kEboot109Sha256) return;
    loading_unpackers_install(image);
    loading_parts_install(image);
    loading_wait_install(image);
    if (!g_hold_enabled) {
        host_log("loading: the loading screen does not wait for the shaders (BBHOST_LOAD_HOLD=0)");
        return;
    }
    const std::uint64_t at = image->mem.slide + (kLoadLastState - kPreferredGuestSlide);
    if (!engine_prologue_hook(image, at, kLoadLastStatePrologue, sizeof(kLoadLastStatePrologue),
                              reinterpret_cast<void*>(&last_state_hook))) {
        host_log("loading: the in-game step's last state (0x%llx) is not the expected code; the loading screen does not wait for the shaders",
                 static_cast<unsigned long long>(kLoadLastState));
    }
}

void loading_bind(std::uint64_t slide) {
    g_slide = slide;
    g_start = std::chrono::steady_clock::now();
}

bool loading_screen_up() { return g_loading.load(std::memory_order_relaxed); }
bool loading_in_world() { return g_in_world.load(std::memory_order_relaxed); }
bool loading_fast_now() { return g_fast.load(std::memory_order_relaxed); }
bool loading_cutscene() { return g_cutscene.load(std::memory_order_relaxed); }

void loading_tick(std::uint64_t flip) {
    if (!g_slide) return;
    host_gpu_load_hold_report();  // a minute after a wait's end: what the builds it left were worth
    static bool seen_world = false;
    static std::chrono::steady_clock::time_point began;
    static std::uint64_t began_flip = 0, began_unshown = 0;
    static UnpackTotals began_unpacked;
    static FsTotals began_files;
    static std::uint64_t broken_files = 0;
    const bool requested = at<std::uint8_t>(guest(kNowLoadingRequested)) != 0;
    const std::uint64_t helper = at<std::uint64_t>(guest(kNowLoadingHelper));
    const bool in_game = helper && (at<std::uint8_t>(helper + 0x50) || at<std::uint8_t>(helper + 0x51));
    const bool loading = requested && !in_game;
    g_in_world.store(in_game, std::memory_order_relaxed);
    const auto now = std::chrono::steady_clock::now();
    const bool was = g_loading.exchange(loading, std::memory_order_relaxed);
    if (loading != was) host_gpu_set_loading(loading);  // the memory keeper readies the coming area's memory
    bool cutscene = false;
    if (const std::uint64_t remo = at<std::uint64_t>(guest(kSprjRemo))) {
        if (const std::uint64_t man = at<std::uint64_t>(remo + 8)) {
            cutscene = (at<std::uint32_t>(man + 0x168) & 1) != 0 || at<std::uint64_t>(man + 0xf8) != 0;
        }
    }
    if (g_cutscene.exchange(cutscene, std::memory_order_relaxed) != cutscene)
        host_log("cutscene: %s, flip %llu", cutscene ? "begins" : "ends", static_cast<unsigned long long>(flip));
    // (While a cutscene plays or is queued the frames count, as below.)
    g_parts_a_frame.store(loading && !cutscene ? map_parts::kAll : map_parts::kInPlay, std::memory_order_relaxed);
    g_frame_counts.store(loading && !cutscene ? area_wait::kOnLoadingScreens : area_wait::kInPlay, std::memory_order_relaxed);
    const bool fast = g_fast_enabled && loading && !cutscene && frame_rate_converted();  // every converted rate
    if (g_fast.exchange(fast, std::memory_order_relaxed) != fast) hle_video_set_loading_uncapped(fast);
    if (loading && !was) {
        g_load_seq.fetch_add(1, std::memory_order_relaxed);
        began = now;
        began_flip = flip;
        began_unshown = hle_video_loading_unshown();
        began_unpacked = unpack_totals();
        began_files = hle_fs_totals();
        if (seen_world) host_log("loading: begins, flip %llu", static_cast<unsigned long long>(flip));  // a death or a warp
    } else if (!loading && was) {
        hle_np_load_ended();  // an arrival's load is over: the next load is judged as any other
        if (host_gpu_load_hold_active()) host_gpu_set_load_hold(false);  // its step ended while held: no later call ends the wait
        const UnpackTotals u = unpack_totals();
        const FsTotals f = hle_fs_totals();
        const std::uint64_t behind = f.behind - began_files.behind;
        char each[64] = "";
        if (behind) std::snprintf(each, sizeof(each), " (behind it, %.2f ms each)", static_cast<double>(f.behind_ns - began_files.behind_ns) / 1e6 / static_cast<double>(behind));
        host_log("loading: %.2f s (flips %llu-%llu, %llu of them not shown); %llu files opened in %.2f s%s, %.0f MiB read in %.2f; %llu packed files, "
                 "%.0f MiB to %.0f in %.2f s of their threads",
                 std::chrono::duration<double>(now - began).count(), static_cast<unsigned long long>(began_flip),
                 static_cast<unsigned long long>(flip), static_cast<unsigned long long>(hle_video_loading_unshown() - began_unshown),
                 static_cast<unsigned long long>(f.opens - began_files.opens), static_cast<double>(f.open_ns - began_files.open_ns) / 1e9, each,
                 static_cast<double>(f.read_bytes - began_files.read_bytes) / 1048576.0, static_cast<double>(f.read_ns - began_files.read_ns) / 1e9,
                 static_cast<unsigned long long>(u.files - began_unpacked.files), static_cast<double>(u.packed - began_unpacked.packed) / 1048576.0,
                 static_cast<double>(u.unpacked - began_unpacked.unpacked) / 1048576.0,
                 static_cast<double>(u.ticks - began_unpacked.ticks) / task_loop_ticks_per_ms() / 1000.0);
    }
    if (const std::uint64_t broken = unpack_totals().broken; broken != broken_files) {
        broken_files = broken;
        host_log("loading: %llu packed files (.dcx) broken so far. The game waits for such a file for ever: a mod's, or a damaged copy of the game's",
                 static_cast<unsigned long long>(broken));
    }
    if (in_game && !seen_world) {
        seen_world = true;
        host_gpu_world_reached();  // the start's shader compiles go back to a quarter of the threads
        if (g_hold_enabled && host_settings_ref().finish_shaders) host_gpu_cold_start_quiet();
        host_log("world: the first in-game frame, flip %llu, %.1f s after start", static_cast<unsigned long long>(flip),
                 std::chrono::duration<double>(now - g_start).count());
    }
}
