// GX's render-state objects as host objects.
//
// GX makes blend, depth-stencil and rasterizer state the way D3D11 does: a
// description goes through a builder (0x2578050 blend, 0x25782b0
// depth-stencil, 0x2578550 rasterizer) into an immutable object, and a draw
// binds it by pointer (pending state +0x4d0, +0x4d8, +0x240). The builder
// encodes Gnm registers into the object, and the command processor has been
// decoding those registers back at every draw. This registry keeps what the
// game asked for instead: the description, which each builder also copies
// into the object, parsed into the fields below under an id the draw carries.
//
// Objects are identified by content, at the first draw that binds them.
// Hooking the creators (0x25658e0, 0x25659a0, 0x2565a80) sees almost none
// of them: the engine calls the builders itself on temporaries and copies the
// results where its draws bind them (0x25aeca0 alone builds 15 blend, 6
// depth-stencil and 12 rasterizer states), and GX builds its own defaults in
// place (0x2ad3280, 0x2ad3a00). So the recording thread, at the draw call,
// fingerprints the object's register words and looks its address up; a new
// or changed object is parsed from its own copy of the description.
//
// GX's enums are D3D11's, 0-based (the tables at 0x4c6fc50, 0x4c6fca0,
// 0x4c6fcc0, 0x4c6fe20): blend factors ZERO..INV_SRC1_ALPHA without D3D11's
// gap; ops ADD SUBTRACT REV_SUBTRACT MIN MAX, stencil ops KEEP..DECR and
// compare NEVER..ALWAYS in Vulkan's order; fill 0 solid, cull 0/1/2 none,
// front, back.
//
// An object's address is a lookup key only while the object is alive, and
// the command processor draws long after the game recorded the draw, when
// the address may belong to a newer object. So the id is taken at the call
// (gx_trace.cpp's snapshot) and travels with the draw. Ids name interned
// descriptions: identical states share one, and none is ever reused.
//
// The draws GX does not build - YEBIS's, Scaleform's and the Gnm wrapper's
// own (the gamma pass, the present) - have no such objects: their state is
// the Gnm register words their builders and the wrapper's setters wrote. Those
// words are turned into the same descriptions at the draw's call, on the
// recording thread (gx_state_ids_from_words, the reading in
// engine/gx_state_words.h), so every draw carries ids and the command
// processor makes a pipeline's state one way. A few things the words can say
// and D3D11's enums cannot are host values past GX's: blend factors 17 and 18
// (CONSTANT_ALPHA, ONE_MINUS_CONSTANT_ALPHA), cull 3 (both faces), and GL's
// clip space (GxRasterDesc::gl_clip_space).
//
// BBHOST_GX_STATE=0 leaves it off; =2 (compare) checks, at every draw that
// carries ids, the Vulkan state the descriptions give against what the
// register path gives (render.cpp) and reports the differences at exit.
// BBHOST_GX_STATE_WORDS=0 leaves the register words' draws without ids: their
// state from the registers, as before v0.2.41.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

struct ElfImage;

struct GxBlendTarget {
    std::uint8_t enable = 0, mask = 0;
    std::uint8_t src = 0, dst = 0, op = 0, src_alpha = 0, dst_alpha = 0, op_alpha = 0;
};
struct GxBlendDesc {
    std::uint8_t alpha_to_coverage = 0, independent = 0;
    GxBlendTarget rt[8];
};
struct GxStencilFace {
    std::uint8_t fail = 0, depth_fail = 0, pass = 0, func = 0;
};
struct GxDepthStencilDesc {
    std::uint8_t depth_enable = 0, depth_write = 0, depth_func = 0, bounds = 0;
    std::uint8_t stencil_enable = 0, read_mask = 0, write_mask = 0, pad = 0;
    GxStencilFace front, back;
};
struct GxRasterDesc {
    std::uint8_t fill = 0, cull = 0, front_ccw = 0, depth_clip = 0, scissor = 0, multisample = 0;
    // GL's clip space (z from -w to w: PA_CL_CLIP_CNTL's DX_CLIP_SPACE_DEF
    // clear), which no description of GX's asks for: Scaleform's and the
    // wrapper's draws, from their register words. It was a padding byte, 0 in
    // every description and pipeline recipe written before it, which read as
    // D3D's space.
    std::uint8_t gl_clip_space = 0, pad = 0;
    std::int32_t depth_bias = 0;
    float bias_clamp = 0.0f, slope_bias = 0.0f;
};
static_assert(sizeof(GxBlendDesc) == 66 && sizeof(GxDepthStencilDesc) == 16 && sizeof(GxRasterDesc) == 20,
              "the pipeline manifest stores these as bytes (render.cpp recipe_file, tools/pipeline_list.py)");

void gx_state_install(ElfImage* image);
// 0 off, 1 on, 2 compare (BBHOST_GX_STATE).
int gx_state_mode();
// A state object's id at the draw call, where the object is known to be
// alive; 0 when the registry never saw it created.
std::uint32_t gx_blend_id(std::uint64_t object);
std::uint32_t gx_depth_stencil_id(std::uint64_t object);
std::uint32_t gx_raster_id(std::uint64_t object);
// A plugin's own draws restyled (plugin API 16), on this thread until set back
// to 0, as the or of: kGxDrawLines - the rasterizer state's copy that draws
// lines (fill 1), pulled toward the viewer by a depth bias so the lines win
// over the faces they outline, and the depth not written; kGxDrawBlack - the
// blend state's copy that writes zero to every target; kGxDrawSubtract - the
// blend state's copy that writes the draw's colour less the target's, once a
// pixel (pulled toward the viewer a little, tested less-than, depth written);
// kGxDrawDepthOnly (API 17) - the blend state's copy that writes no colour,
// the depth tested and written; kGxDrawDepthEqual (API 17) - the depth
// tested less-or-equal and not written, pulled toward the viewer a little, so
// a draw lands on the depth an earlier depth-only draw of it wrote;
// kGxDrawGbuffer (API 19) - drawn into the G-buffer with the host's pixel
// shader in place of the draw's own (carried with the draw: gx_draw_gbuffer).
constexpr int kGxDrawLines = 1, kGxDrawBlack = 2, kGxDrawSubtract = 4, kGxDrawDepthOnly = 8, kGxDrawDepthEqual = 16, kGxDrawGbuffer = 32;
constexpr int kGxDrawAll = kGxDrawLines | kGxDrawBlack | kGxDrawSubtract | kGxDrawDepthOnly | kGxDrawDepthEqual | kGxDrawGbuffer;
void gx_draw_style(int style);
// The style this thread's draws are restyled with now (read at the call).
int gx_draw_style_now();
// Whether this thread's draws are restyled kGxDrawGbuffer (read at the call).
bool gx_draw_gbuffer();
// The depth-stencil description `depth_id` with `stencil_id`'s stencil test
// and operations, as an id (0: either unknown): a G-buffer draw of a plugin's
// marking the stencil as the map's G-buffer draws do, which the lights test.
std::uint32_t gx_depth_stencil_merged(std::uint32_t depth_id, std::uint32_t stencil_id);
// kGxDrawGbuffer draws' indirect light (plugin API 19; 0.03 by default,
// BBHOST_GBUFFER_SPEC's first value at the start).
void gx_gbuffer_ambient(float level);
float gx_gbuffer_ambient_level();
// A draw's state as the Gnm register words that make it (the register
// path's inputs: GpuDrawInputs's fields of the same names).
struct GxStateWords {
    std::uint32_t blend[8] = {};       // CB_BLENDn_CONTROL
    std::uint32_t color_info[8] = {};  // CB_COLORn_INFO: BLEND_BYPASS (bit 16) turns the target's blending off
    std::uint32_t target_mask = 0;     // CB_TARGET_MASK
    std::uint32_t depth_control = 0, stencil_control = 0, stencil_ref = 0;  // DB_DEPTH_CONTROL, DB_STENCIL_CONTROL, DB_STENCILREFMASK
    std::uint32_t su_sc_mode = 0, clip_cntl = 0;                           // PA_SU_SC_MODE_CNTL, PA_CL_CLIP_CNTL
};
// Where a draw's description came from, for the exit report (GxDrawObjects::state_from).
enum GxStateFrom : std::uint8_t { kGxFromObjects, kGxFromYebis, kGxFromScaleform, kGxFromWrapper, kGxFromGxWords, kGxFromKinds };
// Whether register words become descriptions (BBHOST_GX_STATE on and BBHOST_GX_STATE_WORDS not 0).
bool gx_state_words_on();
// The ids of the descriptions `w` makes, into ids[3] (blend, depth-stencil,
// rasterizer); all 0 when off, or when a table is full. At the draw's call,
// on the recording thread: the last descriptions each thread interned are
// kept, so a run of draws with the same state costs a compare.
void gx_state_ids_from_words(const GxStateWords& w, GxStateFrom from, std::uint32_t ids[3]);

// The colour write masks of the blend description `id` in CB_TARGET_MASK's
// form (target t's in bits 4t..4t+3) into *mask; false for an unknown id. A
// draw's colour targets are written through these (gx_trace.cpp build_inputs):
// the description GX encoded the word from, or a plugin's restyled copy of it.
bool gx_blend_target_mask(std::uint32_t id, std::uint32_t* mask);

// A plugin's per-draw style (plugin API 31's on_draw): ids[3] (blend,
// depth-stencil, rasterizer) replaced by their copies under `style`, as
// gx_draw_style's draws take them; an id the style leaves alone, or 0, stays.
void gx_state_restyle(int style, std::uint32_t ids[3]);
// The kind of description an id names (1 blend, 2 depth-stencil, 3
// rasterizer), 0 for none; and the description copied into out (up to size
// bytes), the same kind returned. Lock-free.
int gx_state_kind(std::uint32_t id);
int gx_state_copy(std::uint32_t id, void* out, std::size_t size);
// A description of a plugin's own (the bytes of a GxBlendDesc,
// GxDepthStencilDesc or GxRasterDesc, by kind) as an id: the same bytes give
// the same id, and none is ever freed. 0 for a bad kind or size, a full
// table, or with the descriptions off. Takes the registry's lock.
std::uint32_t gx_state_make(int kind, const void* desc, std::size_t size);

// The description behind an id; null for 0 or an unknown id. Stable for the run.
const GxBlendDesc* gx_blend_desc(std::uint32_t id);
const GxDepthStencilDesc* gx_depth_stencil_desc(std::uint32_t id);
const GxRasterDesc* gx_raster_desc(std::uint32_t id);
// Exit report: objects created, distinct descriptions, lookups.
std::string gx_state_report();
