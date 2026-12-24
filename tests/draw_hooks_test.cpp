// Plugin API 31's draw hooks (host/draw_hooks.cpp) on their own, no game:
//   - on_draw refused before the draws are said to be offered, and when they
//     are not (never kept then); accepted once they are;
//   - the hooks called in their order, each with a zeroed edit of the host's
//     size, and their edits merged: any drop, the styles a game draw takes
//     (BB_DRAW_GBUFFER refused), each kind of state id from the first hook
//     that gives one of that kind (a later one, or one of the wrong kind,
//     refused and counted);
//   - a plugin off (its live switch) not called, and called again once on;
//   - a hook that throws caught, never called again, the others still called;
//   - the thread's plugin_calls::t_in naming the plugin inside its hook
//     only, also when that threw, and the callback around it again after it;
//     on_draw refused from inside a hook;
//   - two callbacks that take each other's away, a draw hook and one of
//     host/plugin_calls.h's lists on another thread: neither waits for ever;
//   - a removal while another thread is inside the hook: once on_draw(name,
//     NULL, user) returns, the hook is not running and not called again -
//     over hundreds of removals and re-adds against two calling threads;
//   - texture swaps merged slot by slot, the first plugin's kept, a fifth
//     refused;
//   - the program names interned by GX's shader object, the namer asked once
//     an object, the same pointer from every thread; one address and two
//     objects (another area's shader where the first one's code was), each
//     its own name;
//   - a refusal counted for a draw without ids after the call's section is
//     over, while another thread removes the hook (the plugin named by a note
//     the removal does not free);
//   - a hook that threw, registered again, called again;
//   - the census by edit: the pool's answers and the command processor's
//     tokens counted under each kind a draw carries, the reasons named by the
//     caller's names (by number without them).
#include "host/draw_hooks.h"

#include "decomp/gx/draw_tags.h"
#include "engine/gx_state.h"
#include "host/plugin_calls.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// The tags' table lives with the render queue (decomp/gx/render_queue.cpp).
namespace gx_tags {
Slot g_slots[kSlots];
std::atomic<bool> g_on{false};
std::atomic<std::uint32_t> g_contexts{0};
std::atomic<std::uint64_t> g_full{0};
}  // namespace gx_tags

namespace {

int g_failed = 0;
#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            ++g_failed;                                                   \
        }                                                                 \
    } while (0)

struct Asked {
    std::uint32_t drop = 0, style = 0, blend = 0, ds = 0, raster = 0, variant = 0;
    std::uint32_t n_swaps = 0;
    BbDrawSwap swap[BB_DRAW_SWAPS + 1] = {};
    int calls = 0;
    std::uint32_t size_seen = 0;
    bool zeroed = true;
    std::string in_call;
};

std::string in_now() {
    const plugin_calls::In in = plugin_calls::t_in;
    return in.plugin ? std::string(in.plugin) + ":" + in.what : "";
}

void asking(const BbDraw* d, BbDrawEdit* e, void* user) {
    auto* a = static_cast<Asked*>(user);
    ++a->calls;
    a->size_seen = e->size;
    a->zeroed = a->zeroed && !e->drop && !e->style && !e->blend && !e->depth_stencil && !e->raster && !e->variant;
    a->in_call = in_now();
    (void)d;
    e->drop = a->drop;
    e->style = a->style;
    e->blend = a->blend;
    e->depth_stencil = a->ds;
    e->raster = a->raster;
    e->variant = a->variant;
    e->n_swaps = a->n_swaps;
    for (std::uint32_t k = 0; k < a->n_swaps && k < BB_DRAW_SWAPS; ++k) e->swap[k] = a->swap[k];
}

void throwing(const BbDraw*, BbDrawEdit*, void* user) {
    ++*static_cast<int*>(user);
    throw std::runtime_error("a plugin's bug");
}

int g_inner = -1;
void reentrant(const BbDraw*, BbDrawEdit*, void* user) {
    g_inner = draw_hooks::add("inner", 6, &asking, user);
}

// The removal case's hook: inside it a while, counting itself in and out.
std::atomic<int> g_inside{0};
std::atomic<long> g_calls{0};
std::atomic<bool> g_removed{false};
std::atomic<long> g_after_removal{0};
std::uint32_t g_slow_blend = 0;
void slow(const BbDraw*, BbDrawEdit* e, void*) {
    e->blend = g_slow_blend;  // the edit names the plugin (Edits::state_by) past the call
    g_inside.fetch_add(1);
    if (g_removed.load()) g_after_removal.fetch_add(1);
    g_calls.fetch_add(1);
    for (int k = 0; k < 2000; ++k) std::atomic_signal_fence(std::memory_order_seq_cst);  // a while, not optimized away
    g_inside.fetch_sub(1);
}

// Two callbacks that take each other's away: a draw hook on one thread, one of plugin_calls' lists on another. Each is
// inside before either begins.
plugin_calls::List<plugin_calls::Entry> g_others;
std::atomic<int> g_both{0};
void both_in() {
    g_both.fetch_add(1);
    while (g_both.load() < 2) std::this_thread::yield();
}
void takes_the_other(const BbDraw*, BbDrawEdit*, void*) {
    both_in();
    auto lk = g_others.lock();
    g_others.remove(lk, [](const plugin_calls::Entry&) { return true; }, [] {});
}
void takes_the_draw_hook() {
    both_in();
    CHECK(draw_hooks::add("zeta", 7, nullptr, nullptr) == 0);
}

std::atomic<int> g_named{0};
int g_shift = 0;  // what lies at an address now: another program's code (its footer names it 1xxxxxxx)
std::string fake_namer(std::uint64_t code) {
    g_named.fetch_add(1);
    char buf[64];
    std::snprintf(buf, sizeof buf, "GXTest.ppo@%08llx", static_cast<unsigned long long>((code & 0xfffffffull) | (g_shift ? 0x10000000ull : 0)));
    return code == 0xdead00 ? std::string() : std::string(buf);
}

BbDraw a_draw() {
    BbDraw d{};
    d.size = sizeof d;
    d.from = BB_DRAW_FROM_GX;
    return d;
}

}  // namespace

int main() {
    // Two descriptions of each kind, interned as the game's are.
    GxBlendDesc b1{}, b2{};
    b2.rt[0].enable = 1;
    GxDepthStencilDesc d1{};
    d1.depth_enable = 1;
    GxRasterDesc r1{};
    r1.cull = 2;
    const std::uint32_t blend1 = gx_state_make(1, &b1, sizeof b1), blend2 = gx_state_make(1, &b2, sizeof b2);
    const std::uint32_t ds1 = gx_state_make(2, &d1, sizeof d1), raster1 = gx_state_make(3, &r1, sizeof r1);
    CHECK(blend1 && blend2 && ds1 && raster1 && blend1 != blend2);
    CHECK(gx_state_kind(blend1) == 1 && gx_state_kind(ds1) == 2 && gx_state_kind(raster1) == 3 && gx_state_kind(0) == 0);
    CHECK(gx_state_make(1, &b1, sizeof b1) == blend1);  // the same bytes, the same id
    CHECK(gx_state_make(1, &b1, 10) == 0 && gx_state_make(4, &b1, sizeof b1) == 0);

    // Not offered until said; refused and not kept when not offered.
    Asked first, second;
    CHECK(draw_hooks::add("alpha", 1, &asking, &first) == 1);
    draw_hooks::set_offered(false, "a test's reason");
    CHECK(draw_hooks::add("alpha", 1, &asking, &first) == 2);
    CHECK(!draw_hooks::on());
    draw_hooks::set_offered(true, nullptr);
    CHECK(draw_hooks::add("alpha", 1, &asking, &first) == 0);
    CHECK(draw_hooks::on() && gx_tags::on());
    CHECK(draw_hooks::add("beta", 2, &asking, &second) == 0);
    CHECK(draw_hooks::add(nullptr, 2, &asking, &second) == 1);

    // The merge.
    first = Asked{};
    second = Asked{};
    first.drop = 0;
    first.style = BB_DRAW_LINES;
    first.blend = blend1;
    second.drop = 1;
    second.style = BB_DRAW_BLACK | BB_DRAW_GBUFFER;
    second.blend = blend2;        // refused: alpha's came first
    second.raster = raster1;      // taken: none before
    second.ds = blend2;           // refused: not a depth-stencil id
    first.variant = 7;            // taken: (alpha's owner 1 << 16) | 7
    second.variant = 9;           // refused: alpha's came first
    first.n_swaps = 2;            // ps t0 and ps t1
    first.swap[0] = BbDrawSwap{BB_STAGE_PS, 0, 0, 11, 0x1000};
    first.swap[1] = BbDrawSwap{BB_STAGE_PS, 1, 0, 12, 0x2000};
    second.n_swaps = 2;           // ps t1 again (refused: alpha's came first) and vs t0 (taken)
    second.swap[0] = BbDrawSwap{BB_STAGE_PS, 1, 0, 13, 0x3000};
    second.swap[1] = BbDrawSwap{BB_STAGE_VS, 0, 0, 14, 0x4000};
    {
        const BbDraw d = a_draw();
        draw_hooks::Edits e;
        CHECK(draw_hooks::call(d, &e));
        CHECK(first.calls == 1 && second.calls == 1);
        CHECK(first.size_seen == sizeof(BbDrawEdit) && first.zeroed && second.zeroed);
        CHECK(first.in_call == "alpha:on_draw hook" && second.in_call == "beta:on_draw hook" && in_now().empty());
        CHECK(e.drop);
        CHECK(e.style == (BB_DRAW_LINES | BB_DRAW_BLACK));
        CHECK(e.blend == blend1 && e.depth_stencil == 0 && e.raster == raster1);
        CHECK(e.variant == (1u << 16 | 7u) && e.variant_by && std::strcmp(draw_hooks::note_name(e.variant_by), "alpha") == 0);
        CHECK(e.n_swaps == 3 && e.swaps[0].id == 11 && e.swaps[1].id == 12 && e.swaps[2].id == 14 && e.swaps[2].stage == BB_STAGE_VS);
        CHECK(e.swap_by[2] && std::strcmp(draw_hooks::note_name(e.swap_by[2]), "beta") == 0);
        CHECK(e.state_by && std::strcmp(draw_hooks::note_name(e.state_by), "beta") == 0);  // the raster id was beta's
    }
    // A variant past 65535 is refused.
    first = Asked{};
    second = Asked{};
    first.variant = 0x10000;
    first.n_swaps = BB_DRAW_SWAPS + 1;  // a fifth swap: refused, the first four taken
    for (int k = 0; k < BB_DRAW_SWAPS; ++k) first.swap[k] = BbDrawSwap{BB_STAGE_PS, static_cast<std::uint8_t>(k), 0, 20u + k, 0x5000};
    {
        draw_hooks::Edits e;
        draw_hooks::call(a_draw(), &e);
        CHECK(e.variant == 0 && e.n_swaps == BB_DRAW_SWAPS);
    }


    const std::string rep = draw_hooks::report();
    CHECK(rep.find("refused: style 1, state's kind 1, state taken 1, no ids 0, variant taken 1, variant past 65535 1, variant not GX's 0, "
                   "swaps too many 1, taken 1") != std::string::npos);
    if (g_failed) std::printf("report: %s\n", rep.c_str());

    // The census by edit: a draw with a swap and a state id counted under both kinds, one with a swap only under
    // its own; the command processor's tokens likewise; no line for a kind never met.
    CHECK(rep.find("through the draw pool") == std::string::npos);
    draw_hooks::pool_answer(draw_hooks::kEditedSwap | draw_hooks::kEditedState, 5);
    draw_hooks::pool_answer(draw_hooks::kEditedSwap, -1);
    draw_hooks::pool_answer(draw_hooks::kEditedSwap, 5);
    draw_hooks::pool_answer(draw_hooks::kEditedSwap, 99);  // (past the reasons: counted as the last)
    draw_hooks::cp_token(draw_hooks::kEditedSwap | draw_hooks::kEditedState, false, false);
    draw_hooks::cp_token(draw_hooks::kEditedSwap, true, false);
    draw_hooks::cp_token(draw_hooks::kEditedSwap, false, true);
    {
        const std::string named = draw_hooks::report([](int why) -> const char* { return why == 5 ? "images" : nullptr; });
        CHECK(named.find("plugin draws: textures swapped, through the draw pool: tokens at the command processor 3 (stored while the pool "
                         "rested 1, spliced 1); read by the pool 4, committed 1 (25.0%); not, by why: images 2; 31 1;") != std::string::npos);
        CHECK(named.find("plugin draws: other state, through the draw pool: tokens at the command processor 1 (stored while the pool rested "
                         "0, spliced 0); read by the pool 1, committed 0 (0.0%); not, by why: images 1;") != std::string::npos);
        CHECK(named.find("plugin draws: restyled, through") == std::string::npos && named.find("a shader variant, through") == std::string::npos);
        if (g_failed) std::printf("report: %s\n", named.c_str());
        const std::string numbered = draw_hooks::report();
        CHECK(numbered.find("read by the pool 4, committed 1 (25.0%); not, by why: 5 2; 31 1;") != std::string::npos);
    }

    // A plugin off is not called; on again, it is.
    draw_hooks::plugin_on("beta", false);
    {
        draw_hooks::Edits e;
        draw_hooks::call(a_draw(), &e);
        CHECK(first.calls == 2 && second.calls == 1);
    }
    draw_hooks::plugin_on("beta", true);
    {
        draw_hooks::Edits e;
        draw_hooks::call(a_draw(), &e);
        CHECK(first.calls == 3 && second.calls == 2);
    }

    // A hook that throws: caught, never called again; the others go on.
    int thrown = 0;
    CHECK(draw_hooks::add("gamma", 3, &throwing, &thrown) == 0);
    for (int k = 0; k < 3; ++k) {
        draw_hooks::Edits e;
        draw_hooks::call(a_draw(), &e);
    }
    CHECK(thrown == 1 && first.calls == 6 && second.calls == 5 && in_now().empty());
    {  // from inside another callback: that one's again after it
        const plugin_calls::Inside outer("omega", "on_render hook");
        draw_hooks::Edits e;
        draw_hooks::call(a_draw(), &e);
        CHECK(first.in_call == "alpha:on_draw hook" && in_now() == "omega:on_render hook");
    }
    CHECK(in_now().empty());
    // Registered again, the same fn and user: called again.
    CHECK(draw_hooks::add("gamma", 3, &throwing, &thrown) == 0);
    {
        draw_hooks::Edits e;
        draw_hooks::call(a_draw(), &e);
    }
    CHECK(thrown == 2);
    draw_hooks::drop_plugin("gamma");

    // on_draw from inside a hook: refused.
    Asked inner;
    CHECK(draw_hooks::add("delta", 4, &reentrant, &inner) == 0);
    {
        draw_hooks::Edits e;
        draw_hooks::call(a_draw(), &e);
    }
    CHECK(g_inner == 1);
    CHECK(draw_hooks::add("delta", 4, nullptr, &inner) == 0);
    CHECK(draw_hooks::add("alpha", 1, nullptr, &first) == 0);
    CHECK(draw_hooks::add("beta", 2, nullptr, &second) == 0);
    CHECK(!draw_hooks::on() && !gx_tags::on());

    // Removal while two threads call: once the removal returns, the hook is
    // neither running nor called.
    std::atomic<bool> stop{false};
    g_slow_blend = blend1;
    std::atomic<long> refused_after{0};
    const auto caller = [&] {
        while (!stop.load()) {
            draw_hooks::Edits e;
            draw_hooks::call(a_draw(), &e);
            // As the trace does for a draw whose state has no ids, after the
            // call's section is over: the plugin named by its note, which a
            // removal meanwhile does not free.
            if (e.state_by) {
                draw_hooks::count_refused(e.state_by, draw_hooks::kRefusedNoIds);
                refused_after.fetch_add(1);
            }
        }
    };
    std::thread t1(caller), t2(caller);
    int races = 0;
    for (int k = 0; k < 400; ++k) {
        g_removed.store(false);
        CHECK(draw_hooks::add("epsilon", 5, &slow, nullptr) == 0);
        const long before = g_calls.load();
        while (g_calls.load() < before + 4) std::this_thread::yield();
        if (g_inside.load() > 0) ++races;
        CHECK(draw_hooks::add("epsilon", 5, nullptr, nullptr) == 0);
        if (g_inside.load() != 0) {
            std::printf("FAIL: the hook still running after its removal returned (round %d)\n", k);
            ++g_failed;
            break;
        }
        g_removed.store(true);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    stop.store(true);
    t1.join();
    t2.join();
    CHECK(g_after_removal.load() == 0);
    CHECK(races > 0);  // the case met a call in flight at least once
    CHECK(refused_after.load() > 0);

    // Two callbacks that take each other's away.
    for (int k = 0; k < 50; ++k) {
        g_both = 0;
        CHECK(draw_hooks::add("zeta", 7, &takes_the_other, nullptr) == 0);
        const auto other = std::make_shared<plugin_calls::Entry>();
        other->name = "eta";
        {
            const auto lk = g_others.lock();
            g_others.add(other);
        }
        std::atomic<int> ended{0};
        std::thread draws([&] {
            draw_hooks::Edits e;
            draw_hooks::call(a_draw(), &e);
            ended.fetch_add(1);
        });
        std::thread others([&] {
            auto lk = g_others.lock();
            g_others.make(lk, other, "on_task callback", [](plugin_calls::Entry&) { takes_the_draw_hook(); });
            ended.fetch_add(1);
        });
        for (int ms = 0; ended.load() < 2; ++ms) {
            if (ms > 10000) {
                std::printf("FAIL: the two callbacks wait for each other (round %d)\n", k);
                std::fflush(stdout);
                std::_Exit(1);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        draws.join();
        others.join();
        CHECK(!draw_hooks::on() && g_others.entries().empty());
    }

    // The program names.
    draw_hooks::set_namer(&fake_namer);
    const char* n1 = draw_hooks::program_name(1, 0x1234500, "ps");
    CHECK(n1 && std::strcmp(n1, "GXTest.ppo@01234500.ps") == 0);
    CHECK(draw_hooks::program_name(1, 0x1234500, "ps") == n1 && g_named.load() == 1);
    CHECK(draw_hooks::program_name(2, 0xdead00, "vs") == nullptr && draw_hooks::program_name(0, 0x1234500, "vs") == nullptr);
    // One address, two objects: another area's shader landed where the first
    // one's code was. Named by the object, each keeps its own name.
    g_shift = 1;
    const char* n2 = draw_hooks::program_name(3, 0x1234500, "ps");
    CHECK(n2 && n2 != n1 && std::strcmp(n2, "GXTest.ppo@11234500.ps") == 0);
    CHECK(draw_hooks::program_name(1, 0x1234500, "ps") == n1 && draw_hooks::program_name(3, 0x1234500, "ps") == n2);
    g_shift = 0;
    // Four threads naming the same 512 programs at once: each named once, and
    // every answer for a program the same pointer (one another thread is still
    // naming answers null meanwhile).
    std::vector<std::thread> namers;
    static std::atomic<const char*> seen[512];
    std::atomic<int> differ{0};
    for (int k = 0; k < 4; ++k) {
        namers.emplace_back([&] {
            for (int i = 0; i < 512; ++i) {
                const char* a = draw_hooks::program_name(100u + static_cast<std::uint32_t>(i), 0x10000 + 0x100ull * static_cast<std::uint64_t>(i), "vs");
                if (!a) continue;
                const char* was = nullptr;
                if (!seen[i].compare_exchange_strong(was, a) && was != a) differ.fetch_add(1);
            }
        });
    }
    for (std::thread& t : namers) t.join();
    int named = 0;
    for (int i = 0; i < 512; ++i) {
        if (!seen[i].load()) seen[i].store(draw_hooks::program_name(100u + static_cast<std::uint32_t>(i), 0x10000 + 0x100ull * static_cast<std::uint64_t>(i), "vs"));
        named += seen[i].load() != nullptr;
    }
    CHECK(differ.load() == 0 && named == 512);
    CHECK(g_named.load() == 3 + 512);  // once an object (and 0xdead00's once)

    std::printf("draw_hooks_test: %d failures (removal races met: %d)\n", g_failed, races);
    return g_failed ? 1 : 0;
}
