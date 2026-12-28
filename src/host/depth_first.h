#pragma once

// The walls of the main geometry pass first, by their depth alone (BBHOST_DEPTH_FIRST).
//
// The pass shades what the game sends in the order it comes, and much of it is covered again by something nearer: on a Steam
// Deck that took 5 to 14% of a frame. So before the pass's first draw the depth of some of its own triangles is drawn, of the
// walls and floors that fill much of the screen (mesh_runs::walls). What lies behind them then fails its depth test and is not
// shaded. The pass itself is drawn as it was, with those triangles in their places.
//
// It has to leave the same in every pixel, to the last bit. Which triangles go first makes no difference to that; what makes
// one is what the pass draws up to them, so it can be told while the draws come in (Pass):
//
// Take a pixel, and the wall's fragment w whose depth stands there when the pass begins. Of the fragments up to and with w
// that write their depth and pass their tests, let v be the nearest, the last one if several are as near (it may be w). It is
// no farther than w, so it passes in both orders; and from v on both have the same depth, and let the same fragments through.
// So up to w the orders differ in one thing: of the fragments before v, those behind w are missing. If v leaves nothing of
// what they wrote, nothing is left of the difference; and from w on both go on from the same colours, depth and stencil,
// whatever is drawn. Hence, for every draw up to a wall's, and for the wall's own:
//
// - Its fragments pass by being nearer (or as near), or whatever the depth is, and then they leave the depth alone. One that
//   fails leaves no trace. (No other depth test, no depth bounds, no stencil test, no stencil operation for what lies behind.)
// - If it writes its depth, some fragment of it may be a v: it overwrites all that the draws before it may have written, and
//   all that it may write itself, for its own triangles can lie behind each other too.
//
// The first draw that is not so ends it: no wall from there on goes first, and those taken before stay right.
//
// A wall also has to pass its own depth (wall_tests()), which has to come out the same to the last bit both times: from the
// same vertex stage, by the same numbers, with the same viewport. That is the renderer's to see to (render.cpp).
//
// tests/depth_first_test.cpp draws both orders pixel by pixel.
#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace gpu::depth_first {

// BBHOST_DEPTH_FIRST (`env`): 0 as the game draws, 1 the walls first, "compare" the pass drawn both ways and compared. Unset,
// it goes by the device. Whether a wall's depth comes out the same both times is the driver's doing, so only the makers it has
// been compared on have it: AMD under Linux (a Steam Deck) and Windows (a Radeon 680M), NVIDIA under both (an RTX 4070 and an
// RTX 3070 Ti). On Mesa's software driver it doesn't: at one place in the Cathedral Ward some 250 pixels of a pass come out
// otherwise. An integrated GPU draws the walls first, a graphics card (`card`) while it is what the frame rate waits for
// (host/card_limit.h), and anything else as the game does.
enum Mode : int { kOff, kOn, kCompare, kByLimit };
constexpr std::int64_t kAmd = 0x1002, kNvidia = 0x10de;  // `vendor`, the PCI ids
inline int mode_for(const char* env, bool integrated, bool card, std::int64_t vendor) {
    if (env && *env) return std::strcmp(env, "compare") == 0 || env[0] == '2' ? kCompare : env[0] == '1' ? kOn : kOff;
    if (integrated) return vendor == kAmd ? kOn : kOff;
    return card && (vendor == kAmd || vendor == kNvidia) ? kByLimit : kOff;
}

// What a fragment that passes its draw's tests may change in its pixel, and of that, what it leaves nothing of.
// Bit 4 * t + c: channel c of colour target t; bit 32 + b: bit b of the stencil.
struct Marks {
    std::uint64_t writes = 0, covers = 0;
};
// The colours', by the pipeline's targets.
inline Marks colour_marks(const VkPipelineColorBlendAttachmentState* targets, std::size_t n) {
    Marks m;
    for (std::size_t t = 0; t < n && t < 8; ++t) {
        const std::uint64_t mask = std::uint64_t{targets[t].colorWriteMask & 0xfu} << (4 * t);
        m.writes |= mask;
        if (!targets[t].blendEnable) m.covers |= mask;
    }
    return m;
}

// A draw's depth and stencil state.
struct Tests {
    bool depth_test = false, depth_write = false, depth_bounds = false, stencil_test = false;
    VkCompareOp depth_compare = VK_COMPARE_OP_NEVER;
    VkStencilOpState front{}, back{};  // with the write masks the draw sets
    VkCullModeFlags cull = 0;
};
// Whether a triangle drawn with it passes against its own depth, and leaves it.
inline bool wall_tests(const Tests& t) {
    return t.depth_test && t.depth_write && t.depth_compare == VK_COMPARE_OP_LESS_OR_EQUAL && !t.depth_bounds;
}

// What a draw does to the pass.
struct Effect {
    Marks marks;
    bool plain = false;  // as the first of the two rules has it; also false for a draw that does more than draw (a query, a shader
                         // that writes elsewhere)
    bool depth = false;  // it writes its depth
};
inline Effect effect_of(const Tests& t, const Marks& colours) {
    Effect e;
    e.marks = colours;
    const bool nearer = t.depth_compare == VK_COMPARE_OP_LESS || t.depth_compare == VK_COMPARE_OP_LESS_OR_EQUAL;
    e.depth = t.depth_test && t.depth_write;  // (without the test there is no write)
    e.plain = !t.depth_bounds && (!t.depth_test || nearer || (t.depth_compare == VK_COMPARE_OP_ALWAYS && !t.depth_write));
    if (!t.stencil_test) return e;
    std::uint64_t writes = 0, covers = 0xff;
    for (int side = 0; side < 2; ++side) {
        if (t.cull & (side ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_FRONT_BIT)) continue;  // (none of these are drawn)
        const VkStencilOpState& s = side ? t.back : t.front;
        const std::uint64_t mask = s.writeMask & 0xff;
        if (s.compareOp != VK_COMPARE_OP_ALWAYS) e.plain = false;
        if (t.depth_test && s.depthFailOp != VK_STENCIL_OP_KEEP && mask) e.plain = false;
        if (s.passOp != VK_STENCIL_OP_KEEP) writes |= mask;
        covers &= s.passOp == VK_STENCIL_OP_REPLACE || s.passOp == VK_STENCIL_OP_ZERO ? mask : 0;
    }
    e.marks.writes |= writes << 32;
    e.marks.covers |= (covers & writes) << 32;
    return e;
}

// A pass's draws as they come, up to where no wall may go first any more, and why.
enum Why : std::uint8_t {
    kOpen,   // still open
    kTests,  // a draw that is not plain
    kLeft,   // one that writes its depth and may leave something standing
    kOther,  // something else than a draw between them
    kWhys
};
struct Pass {
    std::uint64_t written = 0;
    Why why = kOpen;

    // The next draw: whether walls of it may go first.
    bool draw(const Effect& e) {
        if (why != kOpen) return false;
        if (!e.plain) {
            why = kTests;
        } else if (e.depth && ((written | e.marks.writes) & ~e.marks.covers)) {
            why = kLeft;
        }
        written |= e.marks.writes;
        return why == kOpen;
    }
    void other() {
        if (why == kOpen) why = kOther;
    }
};

}  // namespace gpu::depth_first
