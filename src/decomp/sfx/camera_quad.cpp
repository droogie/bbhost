// The quads an effect fixes in front of the camera to fill the view: two
// boss fights darken the arena with them (Mergo's Wet Nurse's 655103, the
// Living Failures' 640324) - three quads of 15 x 12.5 m, 8 m ahead of the
// camera and 2 m up, hiding everything farther off. That covers the game's
// own view, 43 degrees high at 16:9, with a third to spare. A wider one -
// the Field of view setting, a wider screen - saw past their sides: a dark
// rectangle in the middle of the picture (#193).
//
// An effect's node goes on the camera by the effect's action 46 (11 of the
// game's 7,464 effects have it): sub_2e85ca0 gives it a motion of class
// 0x570e710 {+8 the camera's axes and place in the world, a row each; +0x10
// the node's place by the camera, its offset at +0x40; +0x59 followed each
// frame}, whose update, sub_2e8a3d0, puts the node there. A quad (FFX types
// 0x14 and 0x3b) takes its size from two curves (its definition's +0x78 and
// +0x88) times its instance's (+0x20, +0x24) in sub_2eb6ac0, which writes
// the state it is drawn with (+4 the width, +8 the height).
//
// Both are the game's code still. After it, for a quad on the camera that
// fills the game's own view (sfx_camera_quad::fills_view, at its largest
// size), the offset and the size grow by as much as the view did, so it
// covers the same part of the picture as on a 16:9 screen at the game's
// field of view. The other nine effects on the camera have no quads: they are
// particles around it - Cainhurst's snow, the Fishing Hamlet's rain - and
// stay. BBHOST_SFX_CAMERA_QUADS=0: the game's own.
#include "decomp/sfx/camera_quad.h"

#include "decomp/decomp.h"
#include "decomp/guest.h"
#include "log.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

using namespace decomp;

namespace {

constexpr u64 kCameraMotion = 0x570e710;  // a node on the camera: its motion's vtable
constexpr u64 kGpuBinder = 0x56e3100;     // a node's binder to a GPU record: the record's type instance at *(+0x10) + 8
constexpr u64 kQuadMake = 0x2eb6950;      // both quad types' vtable slot +0x38
constexpr u64 kCurveMost = 0x56dc900;     // a curve's largest value, by its kind: (curve, the effect's parameters)

using MotionFn = GUEST_ABI void (*)(u64 motion, u64 node, const float* step, u64 local);
using QuadStateFn = GUEST_ABI void (*)(u64 type, u64 state, u64 before, u64 record, u64 parameters);
using CurveMostFn = GUEST_ABI float (*)(u64 curve, u64 parameters);

void* g_game_motion = nullptr;
void* g_game_quad_state = nullptr;

std::atomic<float> g_wide_x{1.0f}, g_wide_y{1.0f};
std::atomic<u64> g_quads{0};

// A size curve's largest value, for the kinds that need none of the effect's
// own parameters: a sequence of values (0 to 23) or one (24 and 25), with bit 1
// clear, and a curve (29, and 33 looped). Of 0x56dc900's 37 the others read
// them, or are nothing (28).
inline bool curve_most(u64 curve, float* out) {
    const u32 kind = load<u32>(curve);
    if (!(kind < 28 && !(kind & 2)) && kind != 29 && kind != 33) return false;
    *out = reinterpret_cast<CurveMostFn>(static_cast<std::uintptr_t>(load<u64>(game_address(kCurveMost) + 8ull * kind)))(curve, 0);
    return true;
}

// Whether `type`, a quad of `node`, fills the game's view from the offset its
// camera motion keeps.
inline bool quad_fills(u64 node, u64 motion, u64 type) {
    const u64 definition = load<u64>(type + 8), instance = load<u64>(node + 0x58);
    float w = 0, h = 0;
    if (!definition || !instance || !curve_most(definition + 0x78, &w)) return false;
    w *= load<float>(instance + 0x20);
    if (load<u8>(definition + 0x1e8) & 1) {
        h = w;
    } else {
        if (!curve_most(definition + 0x88, &h)) return false;
        h *= load<float>(instance + 0x24);
    }
    return sfx_camera_quad::fills_view(load<float>(motion + 0x40), load<float>(motion + 0x44), load<float>(motion + 0x48), w, h);
}

// The motion that has `node` on the camera, frame by frame; 0 for none.
inline u64 camera_motion(u64 node) {
    const u64 motion = node ? load<u64>(node + 0x90) : 0;
    return motion && load<u64>(motion) == game_address(kCameraMotion) && load<u8>(motion + 0x59) ? motion : 0;
}

// sub_2e8a3d0(motion, node, step, the frame the node is in): the node's place
// (+0) and turn (+0x10) from the camera's.
DECOMP_LEAF void sfx_camera_motion(u64 motion, u64 node, const float* step, u64 local) {
    reinterpret_cast<MotionFn>(g_game_motion)(motion, node, step, local);
    const float wx = g_wide_x.load(std::memory_order_relaxed), wy = g_wide_y.load(std::memory_order_relaxed);
    if (wx == 1.0f && wy == 1.0f) return;
    if (camera_motion(node) != motion) return;
    bool fills = false;
    u64 binder = load<u64>(node + 0xb0);
    for (int n = 0; binder && n < 16 && !fills; ++n, binder = load<u64>(binder + 0x18)) {
        const u64 target = load<u64>(binder + 0x20);
        if (!target || load<u64>(target) != game_address(kGpuBinder)) continue;
        const u64 record = load<u64>(target + 0x10), type = record ? load<u64>(record + 8) : 0, vt = type ? load<u64>(type) : 0;
        fills = vt && load<u64>(vt + 0x38) == game_address(kQuadMake) && quad_fills(node, motion, type);
    }
    if (!fills) return;
    const u64 camera = load<u64>(motion + 8);
    const float x = (wx - 1.0f) * load<float>(motion + 0x40), y = (wy - 1.0f) * load<float>(motion + 0x44);
    for (u64 k = 0; k < 12; k += 4) ref<float>(node + k) += x * load<float>(camera + k) + y * load<float>(camera + 0x10 + k);
}

// sub_2eb6ac0(quad, its new state, the one before, its record, the effect's
// parameters): the record's first word is its node.
DECOMP_LEAF void sfx_quad_state(u64 type, u64 state, u64 before, u64 record, u64 parameters) {
    reinterpret_cast<QuadStateFn>(g_game_quad_state)(type, state, before, record, parameters);
    const float wx = g_wide_x.load(std::memory_order_relaxed), wy = g_wide_y.load(std::memory_order_relaxed);
    if (wx == 1.0f && wy == 1.0f) return;
    const u64 node = load<u64>(record), motion = camera_motion(node), definition = load<u64>(type + 8);
    // (a size that adds up from the state before it, mode +0x1c0, is not set anew each time: left alone)
    if (!motion || !definition || load<u32>(definition + 0x1c0) || !quad_fills(node, motion, type)) return;
    ref<float>(state + 4) *= wx;
    ref<float>(state + 8) *= wy;
    g_quads.fetch_add(1, std::memory_order_relaxed);
}

// push rbp; mov rbp, rsp; push r14, rbx; sub rsp, 0xa0
constexpr u8 kMotionEntry[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x56, 0x53, 0x48, 0x81, 0xec, 0xa0, 0x00, 0x00, 0x00};
// push rbp; mov rbp, rsp; push r15, r14, r13, r12, rbx; sub rsp, 0x98
constexpr u8 kQuadStateEntry[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55,
                                  0x41, 0x54, 0x53, 0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00};

std::mutex g_mu;
float g_fov = 1.0f, g_wider = 1.0f;  // under g_mu

void publish() {
    const sfx_camera_quad::Widen w = sfx_camera_quad::widen(g_fov, g_wider);
    g_wide_x.store(w.any() ? w.x : 1.0f, std::memory_order_relaxed);
    g_wide_y.store(w.any() ? w.y : 1.0f, std::memory_order_relaxed);
}

void report() {
    if (const u64 n = g_quads.load())
        host_log("decomp: effect quads that fill the view from the camera: %llu drawn wider (now x%.3f across, x%.3f up; "
                 "BBHOST_SFX_CAMERA_QUADS=0: the game's own size)",
                 static_cast<ull>(n), static_cast<double>(g_wide_x.load()), static_cast<double>(g_wide_y.load()));
}

}  // namespace

void decomp_sfx_camera_quad_fov(float scale) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_fov = scale;
    publish();
}

void decomp_sfx_camera_quad_shape(float wider) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_wider = wider;
    publish();
}

void decomp_sfx_camera_quad_add() {
    if (const char* e = std::getenv("BBHOST_SFX_CAMERA_QUADS"); e && e[0] == '0') return;
    DecompFunction state{"sub_2eb6ac0", "sfx", 0x2eb6ac0, kQuadStateEntry, sizeof(kQuadStateEntry), reinterpret_cast<void*>(&sfx_quad_state),
                         DecompKind::Leaf, &g_game_quad_state};
    state.report = &report;
    decomp_add(state);
    decomp_add({"sub_2e8a3d0", "sfx", 0x2e8a3d0, kMotionEntry, sizeof(kMotionEntry), reinterpret_cast<void*>(&sfx_camera_motion), DecompKind::Leaf,
                &g_game_motion});
}
