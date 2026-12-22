// GX's state descriptions made from register words (engine/gx_state_words.h)
// against a reading of the words themselves. For every value of every field
// of the words a draw's state comes from - CB_BLENDn_CONTROL with
// CB_COLORn_INFO's BLEND_BYPASS and CB_TARGET_MASK, DB_DEPTH_CONTROL,
// DB_STENCIL_CONTROL and DB_STENCILREFMASK, PA_SU_SC_MODE_CNTL and
// PA_CL_CLIP_CNTL, with the clip control's switch and
// VK_EXT_depth_clip_control either way - the Vulkan state the description
// gives through render.cpp's fixed state is the state the words give as the
// command processor read them before every draw had descriptions (v0.2.41's
// register branch, restated below with its enums; the descriptions' enums
// from host/state_vk.h). Then
// mutants of the conversion, each of which a check here must catch. And the
// registry (engine/gx_state.cpp): words interned, the colour write masks a
// draw is written through - none for a plugin's depth-only style - and the
// plugins' share of a kind, past which the game's own states still get ids.
#include "engine/gx_state_words.h"
#include "host/clip_control.h"
#include "host/state_vk.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>

namespace {

// ---- the register words' fields as Vulkan's enums (the register branch's, render.cpp until v0.2.42)
namespace words {
inline VkCompareOp compare_op(std::uint32_t f) {
    static const VkCompareOp ops[8] = {VK_COMPARE_OP_NEVER, VK_COMPARE_OP_LESS, VK_COMPARE_OP_EQUAL, VK_COMPARE_OP_LESS_OR_EQUAL,
                                       VK_COMPARE_OP_GREATER, VK_COMPARE_OP_NOT_EQUAL, VK_COMPARE_OP_GREATER_OR_EQUAL, VK_COMPARE_OP_ALWAYS};
    return ops[f & 7];
}
inline VkStencilOp stencil_op(std::uint32_t o) {
    switch (o & 0xf) {
    case 0: return VK_STENCIL_OP_KEEP;
    case 1: return VK_STENCIL_OP_ZERO;
    case 2: return VK_STENCIL_OP_KEEP;         // ONES: handled as replace with 0xff would need ref; keep
    case 3: return VK_STENCIL_OP_REPLACE;      // REPLACE_TEST
    case 4: return VK_STENCIL_OP_REPLACE;      // REPLACE_OP
    case 5: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
    case 6: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
    case 7: return VK_STENCIL_OP_INVERT;
    case 8: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    case 9: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    default: return VK_STENCIL_OP_KEEP;
    }
}
inline VkBlendFactor blend_factor(std::uint32_t f) {
    switch (f & 0x1f) {
    case 0: return VK_BLEND_FACTOR_ZERO;
    case 1: return VK_BLEND_FACTOR_ONE;
    case 2: return VK_BLEND_FACTOR_SRC_COLOR;
    case 3: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 4: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 5: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 6: return VK_BLEND_FACTOR_DST_ALPHA;
    case 7: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 8: return VK_BLEND_FACTOR_DST_COLOR;
    case 9: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 10: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 13: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 14: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 15: return VK_BLEND_FACTOR_SRC1_COLOR;
    case 16: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case 17: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case 18: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case 19: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 20: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    default: return VK_BLEND_FACTOR_ONE;
    }
}
inline VkBlendOp blend_op(std::uint32_t f) {
    switch (f & 7) {
    case 0: return VK_BLEND_OP_ADD;
    case 1: return VK_BLEND_OP_SUBTRACT;
    case 2: return VK_BLEND_OP_MIN;
    case 3: return VK_BLEND_OP_MAX;
    case 4: return VK_BLEND_OP_REVERSE_SUBTRACT;
    default: return VK_BLEND_OP_ADD;
    }
}
}  // namespace words

int g_failures = 0;
int g_quiet = 0;  // >0: count failures without printing them (the mutants' runs)
#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            if (!g_quiet && g_failures < 20)                                                  \
                std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                     \
        }                                                                                     \
    } while (0)

// ---- the conversion under test, or a mutant of it
struct Convert {
    void (*blend)(const GxStateWords&, GxBlendDesc&);
    void (*depth_stencil)(const GxStateWords&, GxDepthStencilDesc&);
    void (*raster)(const GxStateWords&, bool, GxRasterDesc&);
};
const Convert kReal = {gx_words::blend, gx_words::depth_stencil, gx_words::raster};

// ---- one target's blend state, as Vulkan takes it
struct Blend {
    bool enable;
    VkBlendFactor sc, dc, sa, da;
    VkBlendOp co, ao;
    std::uint32_t mask;
    bool operator==(const Blend& o) const {
        return enable == o.enable && sc == o.sc && dc == o.dc && sa == o.sa && da == o.da && co == o.co && ao == o.ao && mask == o.mask;
    }
};
// The register branch (render.cpp fixed_state until v0.2.42), with draw_targets' BLEND_BYPASS
// (the word's ENABLE cleared) and the mask as CB_TARGET_MASK gives it.
Blend reg_blend(std::uint32_t bc, std::uint32_t info, std::uint32_t target_mask, int t) {
    if ((info >> 16) & 1) bc &= ~(1u << 30);
    Blend b{};
    b.enable = (bc >> 30) & 1;
    b.sc = words::blend_factor(bc & 0x1f);
    b.co = words::blend_op((bc >> 5) & 7);
    b.dc = words::blend_factor((bc >> 8) & 0x1f);
    if (bc & (1u << 29)) {
        b.sa = words::blend_factor((bc >> 16) & 0x1f);
        b.ao = words::blend_op((bc >> 21) & 7);
        b.da = words::blend_factor((bc >> 24) & 0x1f);
    } else {
        b.sa = b.sc;
        b.ao = b.co;
        b.da = b.dc;
    }
    b.mask = (target_mask >> (4 * t)) & 0xf;
    return b;
}
// The description branch (a format that blends: the formats that cannot are a
// property of the target, the same either way).
Blend desc_blend(const GxBlendTarget& rt) {
    Blend b{};
    b.enable = rt.enable != 0;
    b.sc = gpu::gx_blend_factor(rt.src);
    b.dc = gpu::gx_blend_factor(rt.dst);
    b.co = static_cast<VkBlendOp>(rt.op);
    b.sa = gpu::gx_blend_factor(rt.src_alpha);
    b.da = gpu::gx_blend_factor(rt.dst_alpha);
    b.ao = static_cast<VkBlendOp>(rt.op_alpha);
    b.mask = rt.mask;
    return b;
}

void check_blend(const Convert& cv, std::uint32_t bc, std::uint32_t info, std::uint32_t target_mask, int t) {
    GxStateWords w;
    w.blend[t] = bc;
    w.color_info[t] = info;
    w.target_mask = target_mask;
    GxBlendDesc d;
    cv.blend(w, d);
    CHECK(desc_blend(d.rt[t]) == reg_blend(bc, info, target_mask, t));
    CHECK(d.alpha_to_coverage == 0);
}

// ---- depth and stencil, as Vulkan takes them
struct Depth {
    bool test, write, stencil, bounds;
    VkCompareOp compare;
    VkStencilOpState front, back;
    std::uint32_t read_mask, write_mask;
    bool operator==(const Depth& o) const {
        return test == o.test && write == o.write && stencil == o.stencil && bounds == o.bounds && compare == o.compare &&
               std::memcmp(&front, &o.front, sizeof(front)) == 0 && std::memcmp(&back, &o.back, sizeof(back)) == 0 &&
               read_mask == o.read_mask && write_mask == o.write_mask;
    }
};
// The register branch (render.cpp fixed_raster_depth until v0.2.42), with the
// stencil masks as the draw's dynamic state takes them (DB_STENCILREFMASK).
Depth reg_depth(std::uint32_t dc, std::uint32_t sc, std::uint32_t ref) {
    Depth d{};
    d.test = (dc & 2) != 0;
    d.write = (dc & 4) != 0;
    d.compare = words::compare_op((dc >> 4) & 7);
    d.stencil = (dc & 1) != 0;
    d.bounds = (dc & 8) != 0;
    d.front.failOp = words::stencil_op(sc & 0xf);
    d.front.passOp = words::stencil_op((sc >> 4) & 0xf);
    d.front.depthFailOp = words::stencil_op((sc >> 8) & 0xf);
    d.front.compareOp = words::compare_op((dc >> 8) & 7);
    d.back = d.front;
    if (dc & (1u << 7)) {
        d.back.failOp = words::stencil_op((sc >> 12) & 0xf);
        d.back.passOp = words::stencil_op((sc >> 16) & 0xf);
        d.back.depthFailOp = words::stencil_op((sc >> 20) & 0xf);
        d.back.compareOp = words::compare_op((dc >> 20) & 7);
    }
    d.read_mask = (ref >> 8) & 0xff;
    d.write_mask = (ref >> 16) & 0xff;
    return d;
}
Depth desc_depth(const GxDepthStencilDesc& ds) {
    Depth d{};
    d.test = ds.depth_enable != 0;
    d.write = ds.depth_write != 0;
    d.compare = static_cast<VkCompareOp>(ds.depth_func);
    d.stencil = ds.stencil_enable != 0;
    d.bounds = ds.bounds != 0;
    d.front = gpu::gx_stencil_face(ds.front);
    d.back = gpu::gx_stencil_face(ds.back);
    d.read_mask = ds.read_mask;
    d.write_mask = ds.write_mask;
    return d;
}
void check_depth(const Convert& cv, std::uint32_t dc, std::uint32_t sc, std::uint32_t ref) {
    GxStateWords w;
    w.depth_control = dc;
    w.stencil_control = sc;
    w.stencil_ref = ref;
    GxDepthStencilDesc d;
    cv.depth_stencil(w, d);
    CHECK(desc_depth(d) == reg_depth(dc, sc, ref));
    CHECK(d.pad == 0);
}

// ---- the rasterizer, as Vulkan takes it
struct Raster {
    VkCullModeFlags cull;
    VkFrontFace front;
    VkPolygonMode polygon;
    bool clamp, gl;
    float bias_constant, bias_slope;
    bool operator==(const Raster& o) const {
        return cull == o.cull && front == o.front && polygon == o.polygon && clamp == o.clamp && gl == o.gl &&
               bias_constant == o.bias_constant && bias_slope == o.bias_slope;
    }
};
// The register branch (render.cpp fixed_raster_depth and gl_clip_space_draw
// until v0.2.42; it set no depth bias). `dcc`: VK_EXT_depth_clip_control.
Raster reg_raster(std::uint32_t mode, std::uint32_t clip, bool decode, bool dcc) {
    Raster r{};
    r.cull = ((mode & 1) ? VK_CULL_MODE_FRONT_BIT : 0) | ((mode & 2) ? VK_CULL_MODE_BACK_BIT : 0);
    r.front = (mode & 4) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
    r.polygon = (mode & 0x10) && ((mode >> 5) & 7) == 1 ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    r.clamp = gpu::clip_control_state(clip, decode).depth_clamp;
    r.gl = dcc && !(clip & gpu::kDxClipSpaceDef);
    return r;
}
Raster desc_raster(const GxRasterDesc& d, bool dcc) {
    Raster r{};
    r.cull = gpu::gx_cull_mode(d.cull);
    r.front = d.front_ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    r.polygon = d.fill ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    r.clamp = !d.depth_clip;
    r.gl = dcc && d.gl_clip_space;
    // render.cpp applies a description's bias where it has one; words make none.
    r.bias_constant = static_cast<float>(d.depth_bias);
    r.bias_slope = d.slope_bias;
    return r;
}
void check_raster(const Convert& cv, std::uint32_t mode, std::uint32_t clip, bool decode) {
    GxStateWords w;
    w.su_sc_mode = mode;
    w.clip_cntl = clip;
    GxRasterDesc d;
    cv.raster(w, decode, d);
    for (bool dcc : {false, true}) CHECK(desc_raster(d, dcc) == reg_raster(mode, clip, decode, dcc));
    CHECK(d.pad == 0 && d.bias_clamp == 0.0f);
}

// Every field's every value, then random words.
void run_all(const Convert& cv) {
    // Blend: the colour equation exhaustively, with and without a separate
    // alpha one, ENABLE and BLEND_BYPASS both ways, every target slot.
    const std::uint32_t alphas[] = {0u, 0x1f1f1fu << 16, (13u | 4u << 5 | 20u << 8) << 16, (19u | 2u << 5 | 11u << 8) << 16};
    for (std::uint32_t c = 0; c < (1u << 13); ++c) {
        for (std::uint32_t a : alphas) {
            for (std::uint32_t top : {0u, 1u << 29, 1u << 30, 3u << 29, 1u << 31}) {
                const std::uint32_t bc = c | a | top;
                check_blend(cv, bc, 0, 0xffffffffu, static_cast<int>(c & 7));
                check_blend(cv, bc, 1u << 16, 0x12345678u, static_cast<int>((c >> 3) & 7));
            }
        }
    }
    // The alpha equation exhaustively (SEPARATE_ALPHA_BLEND on).
    for (std::uint32_t a = 0; a < (1u << 13); ++a) {
        for (std::uint32_t c : {0u, 0x1fffu, 5u | 1u << 5 | 4u << 8}) check_blend(cv, c | a << 16 | 3u << 29, 0, 0xfu, 0);
    }
    // Each target's write mask and bypass bit, alone.
    for (int t = 0; t < 8; ++t) {
        for (std::uint32_t m = 0; m < 16; ++m) {
            check_blend(cv, 1u << 30 | 4 | 5 << 8, 0, m << (4 * t), t);
            check_blend(cv, 1u << 30 | 4 | 5 << 8, (1u << 16) | (m << 2), ~(m << (4 * t)), t);
        }
    }
    // Depth and stencil: DB_DEPTH_CONTROL's bits 0-10 and 20-22 exhaustively,
    // each operation of each face of DB_STENCIL_CONTROL at every value.
    for (std::uint32_t lo = 0; lo < (1u << 11); ++lo) {
        for (std::uint32_t bf = 0; bf < 8; ++bf) {
            const std::uint32_t dc = lo | bf << 20;
            for (int nib = 0; nib < 6; ++nib) {
                for (std::uint32_t op = 0; op < 16; ++op) check_depth(cv, dc, op << (4 * nib) | (0x765432u & ~(0xfu << (4 * nib))), 0x00ff00u);
            }
        }
    }
    for (std::uint32_t ref = 0; ref < (1u << 16); ref += 0x101) check_depth(cv, 0x83u, 0x123456u, ref << 8 | 0x5au | 0x7f000000u);
    // The rasterizer: PA_SU_SC_MODE_CNTL's bits 0-10 exhaustively, under the
    // five PA_CL_CLIP_CNTL bits that matter in every combination and others
    // that do not, the clip control's switch both ways.
    const std::uint32_t clip_bits[5] = {1u << 16, 1u << 19, 1u << 22, 1u << 26, 1u << 27};
    for (std::uint32_t low = 0; low < (1u << 11); ++low) {
        // PA_SU_SC_MODE_CNTL's higher fields (the polygon offsets' enables,
        // the provoking vertex, perspective correction, multi-prim): none read.
        for (std::uint32_t high : {0u, 0x3800u, 0x390000u}) {
            const std::uint32_t mode = low | high;
            for (std::uint32_t k = 0; k < 32; ++k) {
                std::uint32_t clip = 0;
                for (int b = 0; b < 5; ++b) {
                    if ((k >> b) & 1) clip |= clip_bits[b];
                }
                for (std::uint32_t other : {0u, 0x3fu, 0x01a0e000u}) {
                    for (bool decode : {true, false}) check_raster(cv, mode, clip | other, decode);
                }
            }
        }
    }
    // Random words for everything at once.
    std::mt19937 rng(41);
    for (int i = 0; i < 200000; ++i) {
        const std::uint32_t bc = rng(), info = rng(), tm = rng(), dc = rng(), sc = rng(), ref = rng(), mode = rng(), clip = rng();
        const int t = static_cast<int>(rng() & 7);
        check_blend(cv, bc, info, tm, t);
        check_depth(cv, dc, sc, ref);
        check_raster(cv, mode, clip, (i & 1) != 0);
    }
}

// ---- mutants: each must fail some check
void m_factor(const GxStateWords& w, GxBlendDesc& d) {  // CONSTANT_COLOR (GCN 13) taken as SRC1_COLOR
    gx_words::blend(w, d);
    for (int t = 0; t < 8; ++t) {
        if ((w.blend[t] & 0x1f) == 13) d.rt[t].src = 13;
    }
}
void m_bypass(const GxStateWords& w, GxBlendDesc& d) {  // BLEND_BYPASS ignored
    GxStateWords v = w;
    for (std::uint32_t& i : v.color_info) i &= ~(1u << 16);
    gx_words::blend(v, d);
}
void m_alpha(const GxStateWords& w, GxBlendDesc& d) {  // the alpha equation always the colour's
    GxStateWords v = w;
    for (std::uint32_t& b : v.blend) b &= ~(1u << 29);
    gx_words::blend(v, d);
}
void m_op(const GxStateWords& w, GxBlendDesc& d) {  // MIN and REVERSE_SUBTRACT swapped
    gx_words::blend(w, d);
    for (int t = 0; t < 8; ++t) {
        if (((w.blend[t] >> 5) & 7) == 2) d.rt[t].op = 2;
    }
}
void m_backface(const GxStateWords& w, GxDepthStencilDesc& d) {  // BACKFACE_ENABLE ignored
    GxStateWords v = w;
    v.depth_control &= ~(1u << 7);
    gx_words::depth_stencil(v, d);
}
void m_ones(const GxStateWords& w, GxDepthStencilDesc& d) {  // STENCIL_ONES taken as ZERO
    gx_words::depth_stencil(w, d);
    if ((w.stencil_control & 0xf) == 2) d.front.fail = 1;
}
void m_masks(const GxStateWords& w, GxDepthStencilDesc& d) {  // the test and write masks swapped
    gx_words::depth_stencil(w, d);
    std::swap(d.read_mask, d.write_mask);
}
void m_gl(const GxStateWords& w, bool decode, GxRasterDesc& d) {  // GL's clip space lost
    gx_words::raster(w, decode, d);
    d.gl_clip_space = 0;
}
void m_both(const GxStateWords& w, bool decode, GxRasterDesc& d) {  // both faces culled read as none
    gx_words::raster(w, decode, d);
    if (d.cull == 3) d.cull = 0;
}
void m_zbits(const GxStateWords& w, bool decode, GxRasterDesc& d) {  // depth clip from CLIP_DISABLE alone
    gx_words::raster(w, decode, d);
    d.depth_clip = (w.clip_cntl >> 16) & 1 ? 0 : 1;
}

// ---- the plugins' share (engine/gx_state.cpp kPluginDescs): what plugins make -
// draw_state_make's descriptions, a style's copies - stops at 12,288 of a kind;
// the game's own states keep the rest of the 16,384.
void check_plugin_share() {
    GxRasterDesc r{};
    r.cull = 2;
    std::uint32_t last = 0;
    for (int i = 1; i < 20000; ++i) {
        r.depth_bias = 100000 + i;  // a bias a plugin animates: a new description each time
        const std::uint32_t id = gx_state_make(3, &r, sizeof r);
        if (!id) break;
        last = id;
    }
    CHECK(last != 0 && (last & 0x3fffffff) == 12287);  // the last index the share allows
    r.depth_bias = -7;
    CHECK(gx_state_make(3, &r, sizeof r) == 0);  // a new one past it: refused
    r.depth_bias = 100001;
    CHECK(gx_state_make(3, &r, sizeof r) != 0);  // one made before: still its id
    // The game's own: a new rasterizer state from its words still gets an id, past the plugins' share.
    GxStateWords w;
    w.su_sc_mode = 1;                                         // front faces culled
    w.clip_cntl = gpu::kDxClipSpaceDef | gpu::kClipDisable;  // z not clipped
    std::uint32_t ids[3] = {};
    gx_state_ids_from_words(w, kGxFromWrapper, ids);
    CHECK(ids[0] && ids[1] && ids[2] && (ids[2] & 0x3fffffff) >= 12288);
    // A plugin's style that would need a new description past the share leaves the draw's own state.
    std::uint32_t styled[3] = {ids[0], ids[1], ids[2]};
    gx_state_restyle(kGxDrawLines, styled);
    CHECK(styled[2] == ids[2]);
}

// ---- the registry (engine/gx_state.cpp): words interned as descriptions, and
// the colour write masks a draw is written through, a plugin's depth-only
// style's included.
void check_registry() {
    // Words: their descriptions, the same ids for the same words, others for others.
    GxStateWords w;
    w.blend[0] = 1u << 30 | 4 | 5 << 8;  // SRC_ALPHA, INV_SRC_ALPHA
    w.target_mask = 0xf;
    w.depth_control = 0x2 | 0x4 | 3 << 4;  // test and write, LESS_EQUAL
    w.su_sc_mode = 2;                      // back faces culled
    w.clip_cntl = 0;                       // GL's clip space
    std::uint32_t ids[3] = {}, again[3] = {}, other[3] = {};
    gx_state_ids_from_words(w, kGxFromScaleform, ids);
    CHECK(ids[0] && ids[1] && ids[2]);
    gx_state_ids_from_words(w, kGxFromWrapper, again);
    CHECK(std::memcmp(ids, again, sizeof(ids)) == 0);
    GxStateWords v = w;
    v.clip_cntl = gpu::kDxClipSpaceDef;  // D3D's: another rasterizer description, the rest the same
    gx_state_ids_from_words(v, kGxFromYebis, other);
    CHECK(other[0] == ids[0] && other[1] == ids[1] && other[2] && other[2] != ids[2]);
    const GxRasterDesc* r = gx_raster_desc(ids[2]);
    const GxBlendDesc* b = gx_blend_desc(ids[0]);
    CHECK(r && r->gl_clip_space == 1 && r->cull == 2 && r->front_ccw == 1);
    CHECK(b && b->rt[0].enable == 1 && b->rt[0].src == 4 && b->rt[0].dst == 5 && b->rt[0].mask == 0xf && b->rt[1].mask == 0);
    std::uint32_t mask = 0;
    CHECK(gx_blend_target_mask(ids[0], &mask) && mask == 0xf);
    CHECK(!gx_blend_target_mask(0, &mask));
    // A blend object as GX's builder leaves it (+0x24 the description: alpha to
    // coverage, independent, then eight 0x20-byte targets), not independent:
    // target 0's state, its write mask included, for every target.
    alignas(16) static std::uint8_t object[0x128] = {};
    std::uint8_t* t0 = object + 0x24 + 4;
    t0[0] = 1;
    const std::uint32_t f[6] = {4, 5, 0, 1, 0, 0};
    std::memcpy(t0 + 4, f, sizeof(f));
    t0[0x1c] = 0xf;
    const std::uint64_t at = reinterpret_cast<std::uint64_t>(object);
    const std::uint32_t plain = gx_blend_id(at);
    CHECK(plain != 0);
    CHECK(gx_blend_target_mask(plain, &mask) && mask == 0xffffffffu);
    // A plugin's depth-only style: no colour written to any target.
    gx_draw_style(kGxDrawDepthOnly);
    const std::uint32_t depth_only = gx_blend_id(at);
    CHECK(depth_only != 0 && depth_only != plain);
    CHECK(gx_blend_target_mask(depth_only, &mask) && mask == 0);
    // Black: zero written, every channel still written.
    gx_draw_style(kGxDrawBlack);
    const std::uint32_t black = gx_blend_id(at);
    CHECK(gx_blend_target_mask(black, &mask) && mask == 0xffffffffu);
    gx_draw_style(0);
    CHECK(gx_blend_id(at) == plain);
    CHECK(gx_draw_style_now() == 0);
}

}  // namespace

int main() {
    check_registry();
    std::printf("gx_state_words_test: the registry: %d failures\n", g_failures);
    run_all(kReal);
    check_plugin_share();  // (after the registry's other checks: it fills the plugins' share of the rasterizer descriptions)
    const int real = g_failures;
    std::printf("gx_state_words_test: the conversion: %d failures\n", real);
    struct Mutant {
        const char* what;
        Convert cv;
    };
    const Mutant mutants[] = {
        {"CONSTANT_COLOR as SRC1_COLOR", {m_factor, gx_words::depth_stencil, gx_words::raster}},
        {"BLEND_BYPASS ignored", {m_bypass, gx_words::depth_stencil, gx_words::raster}},
        {"no separate alpha", {m_alpha, gx_words::depth_stencil, gx_words::raster}},
        {"MIN as REVERSE_SUBTRACT", {m_op, gx_words::depth_stencil, gx_words::raster}},
        {"BACKFACE_ENABLE ignored", {gx_words::blend, m_backface, gx_words::raster}},
        {"STENCIL_ONES as ZERO", {gx_words::blend, m_ones, gx_words::raster}},
        {"stencil masks swapped", {gx_words::blend, m_masks, gx_words::raster}},
        {"GL clip space lost", {gx_words::blend, gx_words::depth_stencil, m_gl}},
        {"both faces culled as none", {gx_words::blend, gx_words::depth_stencil, m_both}},
        {"depth clip from CLIP_DISABLE alone", {gx_words::blend, gx_words::depth_stencil, m_zbits}},
    };
    int missed = 0;
    for (const Mutant& m : mutants) {
        const int before = g_failures;
        ++g_quiet;
        run_all(m.cv);
        --g_quiet;
        const int caught = g_failures - before;
        g_failures = before;
        std::printf("  mutant '%s': %d failures%s\n", m.what, caught, caught ? "" : " - NOT CAUGHT");
        if (!caught) ++missed;
    }
    if (real || missed) {
        std::fprintf(stderr, "gx_state_words_test: FAILED (%d failures, %d mutants not caught)\n", real, missed);
        return 1;
    }
    std::printf("gx_state_words_test: ok\n");
    return 0;
}
