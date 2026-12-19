#include "guest_abi.h"
#include "engine/shadow_cadence.h"

#include "core/elf.h"
#include "core/memory.h"
#include "engine/addr.h"
#include "engine/graphics_patch.h"
#include "hle/modules.h"
#include "host/settings.h"
#include "log.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>

namespace {

// sub_269cb70, the cascades' draw: its prologue (none rip-relative).
constexpr std::uint64_t kCsmDraw = 0x269cb70;
const std::uint8_t kCsmDrawPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                         0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0xd8, 0x09, 0x00, 0x00};
// The loop's top, where r14 is the cascade and r15 the view's CSM manager
// (the view + 0x1320): mov rdx, [rbp-0x998]; vmovaps xmm0, [rdx];
// vmovaps [rbp-0xc0], xmm0 - 19 bytes no branch lands inside, rax and the
// flags dead there.
constexpr std::uint64_t kLoopTop = 0x269cfc0, kLoopBack = 0x269cfd3, kLoopExit = 0x269d26d;
const std::uint8_t kLoopTopBytes[] = {0x48, 0x8b, 0x95, 0x68, 0xf6, 0xff, 0xff, 0xc5, 0xf8, 0x28,
                                      0x02, 0xc5, 0xf8, 0x29, 0x85, 0x40, 0xff, 0xff, 0xff};
// The loop's call fitting a cascade's camera: sub_12ac540(csm, cascade camera,
// the view's camera, &light direction, cascade). Cascade 0's is where this
// frame's draws are decided: the splits are this frame's by then (sub_12ac210).
constexpr std::uint64_t kFitCall = 0x269d064, kFit = 0x12ac540;
// sub_12acb30 op 0's call of sub_12b0d90 (the projector's matrices and, with
// its +0x118 set, the atlas' clear), after the `sete` that sets +0x118 for
// cascade 0 alone: rdi the projector.
constexpr std::uint64_t kProjectorCall = 0x12acbf9, kProjector = 0x12b0d90;
// The CSM manager (read from the code above): its four projectors at +0x130, the splits at
// +0x6d0..+0x6e4. The projector: its atlas' size at +0xf0/+0xf4, the depth
// texture at +0x100, the clear flag at +0x118, the quadrant's shift at
// +0x119 (1: a 2x2 atlas).
constexpr std::size_t kCsmOfView = 0x1320, kShadowsOn = 0x296c;
constexpr std::size_t kProjectors = 0x130, kSplits = 0x6d0, kNumSplits = 6;
constexpr std::size_t kAtlasW = 0xf0, kAtlasH = 0xf4, kDepthTex = 0x100, kClearFlag = 0x118, kShift = 0x119;

// What the stub reads: the main view's CSM manager and, by cascade, 1 to pass it over.
struct alignas(16) StubData {
    std::uint64_t csm;
    std::uint8_t skip[4];
};
constexpr std::size_t kDataAt = 0x100;
StubData* g_data = nullptr;

const unsigned g_skip_env = [] {
    const char* e = std::getenv("BBHOST_CSM_SKIP");
    return e && *e ? static_cast<unsigned>(std::strtoul(e, nullptr, 0)) & 0xfu : 0u;
}();
const int g_rate_env = [] {
    const char* e = std::getenv("BBHOST_CSM_RATE");
    return e && *e ? std::atoi(e) : -1;
}();
const bool g_trace = [] {
    const char* e = std::getenv("BBHOST_CSM_TRACE");
    return e && e[0] == '1';
}();

std::atomic<std::uint64_t> g_main_csm{0};
std::atomic<bool> g_off{false};  // given up for the run (a shared atlas, a clear that cleared whole)
std::uint64_t g_main_tex = 0;

// The decision's state (the scene thread that runs view 0's draw).
shadow_cadence::Far g_far[2];
double g_last_s = -1.0, g_dt_s = 1.0 / 60.0;
float g_splits[kNumSplits] = {}, g_light[3] = {};
std::uint32_t g_atlas = 0;
std::uint64_t g_tex = 0;
// The trace's counts.
std::uint64_t g_frames = 0, g_drawn[2] = {}, g_why[2][5] = {};
std::atomic<std::uint64_t> g_rect_asks{0};

std::uint64_t slide_of(ElfImage* image) { return image->mem.slide - kPreferredGuestSlide; }

template <class T>
T rd(std::uint64_t va) {
    T v;
    std::memcpy(&v, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), sizeof v);
    return v;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double period_s() {
    const int rate = g_rate_env >= 0 ? g_rate_env : (host_settings_ref().performance_mode ? 30 : 60);
    return rate > 0 ? 1.0 / rate : 0.0;
}

// sub_269cb70's entry: r9 the view's index, r8 the view.
GUEST_ABI std::int64_t csm_draw_hook(std::uint64_t, const std::uint64_t* saved) {
    const std::uint64_t view = saved[1];
    if (!view) return 0;
    const std::uint64_t csm = view + kCsmOfView;
    if (static_cast<std::uint32_t>(saved[0]) != 0) {
        // Another view's cascades into the main view's atlas would clear it whole: then none is left out.
        if (g_main_tex && rd<std::uint8_t>(view + kShadowsOn)) {
            const std::uint64_t p0 = rd<std::uint64_t>(csm + kProjectors);
            if (p0 && rd<std::uint64_t>(p0 + kDepthTex) == g_main_tex && !g_off.exchange(true))
                host_log("shadow cadence: off - another view draws into the main view's shadow atlas");
        }
        return 0;
    }
    g_data->csm = csm;
    g_main_csm.store(csm, std::memory_order_release);
    std::memset(g_data->skip, 0, sizeof g_data->skip);
    return 0;
}

// Cascade 0's fit (rdi csm, rdx the view's camera, rcx the light direction,
// r8 the cascade): this frame's far cascades decided.
GUEST_ABI std::int64_t fit_hook(std::uint64_t, const std::uint64_t* saved) {
    const std::uint64_t csm = saved[5], cam = saved[3], light = saved[2];
    if (static_cast<std::uint32_t>(saved[1]) != 0 || csm != g_data->csm || !cam || !light) return 0;
    if (g_skip_env) {
        for (int c = 0; c < 4; ++c) g_data->skip[c] = (g_skip_env >> c) & 1u;
        return 0;
    }
    const double period = period_s();
    if (period <= 0.0 || g_off.load(std::memory_order_relaxed)) return 0;
    if (!hle_gx_depth_clear_rects_work()) {  // known once GX is armed, after the install
        if (!g_off.exchange(true))
            host_log("shadow cadence: off - depth clears are not clear tokens here, so the atlas cannot be cleared a quadrant at a time");
        return 0;
    }
    const std::uint64_t p0 = rd<std::uint64_t>(csm + kProjectors);
    if (!p0 || rd<std::uint8_t>(p0 + kShift) != 1) return 0;
    if (hle_gx_depth_clear_rects_refused()) {
        if (!g_off.exchange(true)) host_log("shadow cadence: off - a quadrant's clear was not a clear token (it cleared the atlas whole)");
        return 0;
    }
    const double now = now_s();
    bool force = g_last_s < 0.0 || now - g_last_s > 0.1;
    if (g_last_s >= 0.0) g_dt_s = now - g_last_s;
    g_last_s = now;
    float splits[kNumSplits], l[3];
    std::memcpy(splits, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(csm + kSplits)), sizeof splits);
    std::memcpy(l, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(light)), sizeof l);
    for (std::size_t k = 0; k < kNumSplits; ++k) force |= !(std::fabs(splits[k] - g_splits[k]) <= 0.05f);
    force |= shadow_cadence::cos3(l, g_light) < 0.99995f;
    const std::uint32_t atlas = (rd<std::uint32_t>(p0 + kAtlasW) << 16) | (rd<std::uint32_t>(p0 + kAtlasH) & 0xffff);
    const std::uint64_t tex = rd<std::uint64_t>(p0 + kDepthTex);
    force |= atlas != g_atlas || tex != g_tex;
    std::memcpy(g_splits, splits, sizeof splits);
    std::memcpy(g_light, l, sizeof l);
    g_atlas = atlas;
    g_tex = g_main_tex = tex;
    float row0[3], row2[3], pos[3];
    std::memcpy(row0, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(cam)), sizeof row0);
    std::memcpy(row2, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(cam + 0x20)), sizeof row2);
    std::memcpy(pos, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(cam + 0x30)), sizeof pos);
    int why[2];
    shadow_cadence::decide(g_far, now, g_dt_s, period, force, row0, row2, pos, why);
    for (int i = 0; i < 2; ++i) {
        g_data->skip[2 + i] = why[i] ? 0 : 1;
        ++g_why[i][why[i]];
        g_drawn[i] += why[i] != 0;
    }
    if (g_trace && ++g_frames % 600 == 0) {
        host_log("shadow cadence: %llu frames at %.0f a second, the far cascades' rate %.0f: cascade 2 drawn %llu (due %llu, forced %llu, "
                 "moved %llu, overdue %llu), cascade 3 drawn %llu (due %llu, forced %llu, moved %llu, overdue %llu); %llu quadrant clears asked",
                 static_cast<unsigned long long>(g_frames), 1.0 / g_dt_s, 1.0 / period, static_cast<unsigned long long>(g_drawn[0]),
                 static_cast<unsigned long long>(g_why[0][1]), static_cast<unsigned long long>(g_why[0][2]),
                 static_cast<unsigned long long>(g_why[0][3]), static_cast<unsigned long long>(g_why[0][4]),
                 static_cast<unsigned long long>(g_drawn[1]), static_cast<unsigned long long>(g_why[1][1]),
                 static_cast<unsigned long long>(g_why[1][2]), static_cast<unsigned long long>(g_why[1][3]),
                 static_cast<unsigned long long>(g_why[1][4]), static_cast<unsigned long long>(g_rect_asks.load()));
        g_frames = 0;
        std::memset(g_drawn, 0, sizeof g_drawn);
        std::memset(g_why, 0, sizeof g_why);
    }
    return 0;
}

// sub_12b0d90's call in op 0 (rdi the projector, its +0x118 just set for
// cascade 0 alone): a projector of the main view's clears its own quadrant.
GUEST_ABI std::int64_t projector_hook(std::uint64_t, const std::uint64_t* saved) {
    const std::uint64_t proj = saved[5];
    const std::uint64_t csm = g_main_csm.load(std::memory_order_acquire);
    if (!proj || !csm || g_skip_env || g_off.load(std::memory_order_relaxed) || period_s() <= 0.0 || !hle_gx_depth_clear_rects_work()) return 0;
    int c = -1;
    for (int k = 0; k < 4; ++k) {
        if (rd<std::uint64_t>(csm + kProjectors + 8 * static_cast<std::uint64_t>(k)) == proj) c = k;
    }
    if (c < 0 || rd<std::uint8_t>(proj + kShift) != 1 || !rd<std::uint64_t>(proj + kDepthTex)) return 0;
    const std::uint32_t w = rd<std::uint32_t>(proj + kAtlasW), h = rd<std::uint32_t>(proj + kAtlasH);
    if (!w || !h || w > 0xffff || h > 0xffff) return 0;
    *reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(proj + kClearFlag)) = 1;
    hle_gx_depth_clear_rect_next((w << 16) | h, static_cast<std::uint16_t>((c & 1) * (w / 2)), static_cast<std::uint16_t>((c >> 1) * (h / 2)),
                                 static_cast<std::uint16_t>(w / 2), static_cast<std::uint16_t>(h / 2));
    g_rect_asks.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

bool rel32(std::uint64_t from_end, std::uint64_t to, std::uint8_t* out) {
    const std::int64_t d = static_cast<std::int64_t>(to) - static_cast<std::int64_t>(from_end);
    if (d < INT32_MIN || d > INT32_MAX) return false;
    const auto v = static_cast<std::int32_t>(d);
    std::memcpy(out, &v, 4);
    return true;
}

// The stub at the loop's top: `lea rax, [data]; cmp r15, [rax]; jne normal;
// cmp byte [rax + r14 + 8], 0; jne skip; normal: (the displaced bytes) jmp
// back; skip: inc r14d; cmp r14d, 4; jne top; jmp exit`.
bool place_loop_stub(ElfImage* image, std::uint64_t s) {
    const std::uint64_t top = s + kLoopTop;
    auto* p = static_cast<std::uint8_t*>(guest_ptr(image->mem, top));
    if (std::memcmp(p, kLoopTopBytes, sizeof kLoopTopBytes) != 0) return false;
    auto* c = static_cast<std::uint8_t*>(engine_exec_page_near(top));
    if (!c) return false;
    const std::uint64_t at = reinterpret_cast<std::uint64_t>(c);
    std::size_t n = 0;
    auto put = [&](std::initializer_list<std::uint8_t> b) {
        for (const std::uint8_t x : b) c[n++] = x;
    };
    put({0x48, 0x8d, 0x05});
    if (!rel32(at + n + 4, at + kDataAt, c + n)) return false;
    n += 4;
    put({0x4c, 0x3b, 0x38});
    put({0x75, 0x08});
    put({0x42, 0x80, 0x7c, 0x30, 0x08, 0x00});
    put({0x75, 0x18});
    std::memcpy(c + n, kLoopTopBytes, sizeof kLoopTopBytes);
    n += sizeof kLoopTopBytes;
    put({0xe9});
    if (!rel32(at + n + 4, s + kLoopBack, c + n)) return false;
    n += 4;
    put({0x41, 0xff, 0xc6});
    put({0x41, 0x83, 0xfe, 0x04});
    put({0x0f, 0x85});
    if (!rel32(at + n + 4, top, c + n)) return false;
    n += 4;
    put({0xe9});
    if (!rel32(at + n + 4, s + kLoopExit, c + n)) return false;
    n += 4;
    g_data = reinterpret_cast<StubData*>(c + kDataAt);
    std::memset(g_data, 0, sizeof *g_data);
    std::uint8_t jump[sizeof kLoopTopBytes];
    std::memset(jump, 0x90, sizeof jump);
    jump[0] = 0xe9;
    if (!rel32(top + 5, at, jump + 1)) return false;
    const std::uint64_t lo = top & ~0xfffull, hi = (top + sizeof kLoopTopBytes + 0xfff) & ~0xfffull;
    if (!guest_protect_rwx(&image->mem, lo, hi - lo)) return false;
    std::memcpy(p, jump, sizeof jump);
    guest_protect_rx(&image->mem, lo, hi - lo);
    return true;
}

}  // namespace

bool shadow_cadence_install(ElfImage* image) {
    if (!g_skip_env && g_rate_env == 0) {
        host_log("shadow cadence: off (BBHOST_CSM_RATE=0): every cascade drawn every frame");
        return false;
    }
    const std::uint64_t s = slide_of(image);
    // The hooks first: the stub skips nothing until the hooks set its data.
    if (!place_loop_stub(image, s)) {
        host_log("shadow cadence: 0x%llx is not the cascades' loop; every cascade drawn every frame", static_cast<unsigned long long>(kLoopTop));
        return false;
    }
    if (!engine_prologue_hook(image, s + kCsmDraw, kCsmDrawPrologue, sizeof kCsmDrawPrologue, reinterpret_cast<void*>(&csm_draw_hook)) ||
        !engine_call_site_hook(image, s + kFitCall, s + kFit, reinterpret_cast<void*>(&fit_hook)) ||
        (!g_skip_env && !engine_call_site_hook(image, s + kProjectorCall, s + kProjector, reinterpret_cast<void*>(&projector_hook)))) {
        g_data->csm = ~0ull;  // matches no manager: nothing left out
        host_log("shadow cadence: the cascades' draw, fit or projector call is not the game's; every cascade drawn every frame");
        return false;
    }
    if (g_skip_env) {
        host_log("shadow cadence: BBHOST_CSM_SKIP=0x%x - the main view's cascades in the mask are never drawn (a measurement: their shadows go)",
                 g_skip_env);
    } else {
        host_log("shadow cadence: the sun's far cascades (2 and 3) redrawn %s a second at most, one a frame, and whenever the camera turns "
                 "or moves from where they were drawn; each cascade clears its own quadrant of the atlas (engine/shadow_cadence.h; "
                 "BBHOST_CSM_RATE=0: every frame)",
                 g_rate_env > 0 ? std::to_string(g_rate_env).c_str() : "60 (30 with Performance mode)");
    }
    return true;
}
