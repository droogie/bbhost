#pragma once

// Plugin API 31's per-draw hook (include/bbhost_plugin.h on_draw): the hooks
// plugins register, the call that hands each of the game's draws to them on
// the thread that records it, and the merge of what they ask for. The GX
// trace (hle/gx_trace.cpp) fills the draw (BbDraw) and applies the merged
// edits to what the command processor and the pool read: the token, its
// objects and its records.
//
// Nothing runs while no plugin that is on has a hook (draw_hooks::on(), one
// load): the draws and the render queue's chunks are as they were.
//
// Calls run on several recording threads at once, so the hooks are a list
// published whole: a call reads the list without a lock. A removal (on_draw
// with no fn, a plugin taken away) publishes the list without the hook and
// then waits until no call that could have read the old list is still
// running. Each recording thread has a sequence that is odd while it is
// inside a call, and the removal waits for every odd one it sees to move on.
// So once a removal returns, the hook is not running on any thread and is not
// called again. A call from inside a hook is refused rather than waited on.

#include "bbhost_plugin.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace draw_hooks {

// A plugin as the draw hooks name it in their log lines: one a plugin name,
// made at its first registration and never freed, so an edit can say whose it
// was after the hook is gone (its removal frees the hook, not this).
struct Note;
const char* note_name(const Note* n);

// What the hooks asked for, merged over the plugins in their order. Each is
// checked where it is applied (gx_trace.cpp), which counts what it refuses.
struct Edits {
    bool drop = false;
    int style = 0;  // BB_DRAW_* that apply to a game's draw (kStyles)
    std::uint32_t blend = 0, depth_stencil = 0, raster = 0;  // 0: the draw's own
    const Note* state_by = nullptr;  // the plugin whose state ids were taken (for a refusal's line)
    // A plugin's shader variant (BbDrawEdit::variant) with its plugin's override
    // owner: (owner << 16) | variant, GxDrawObjects::variant's form; 0: none.
    std::uint32_t variant = 0;
    const Note* variant_by = nullptr;
    // Other views for some texture slots, each slot from the first plugin that
    // asks (BbDrawEdit::swap); checked where the records are (gx_trace.cpp).
    static constexpr int kMaxSwaps = 8;
    int n_swaps = 0;
    BbDrawSwap swaps[kMaxSwaps] = {};
    const Note* swap_by[kMaxSwaps] = {};
};

// The styles a game's draw can take (BB_DRAW_GBUFFER's host pixel shader is
// the debug draw's colour, nothing a game draw's interface gives).
constexpr int kStyles = BB_DRAW_LINES | BB_DRAW_BLACK | BB_DRAW_SUBTRACT | BB_DRAW_DEPTH_ONLY | BB_DRAW_DEPTH_EQUAL;

// The sources of the draws offered, by BbDraw::from.
enum Source : int { kGx = BB_DRAW_FROM_GX, kYebis = BB_DRAW_FROM_YEBIS, kScaleform = BB_DRAW_FROM_SCALEFORM, kWrapper = BB_DRAW_FROM_WRAPPER, kSources };

// Why an edit was not applied (the exit report's counts, a log line the first
// time each plugin meets each).
enum Refused : int {
    kRefusedStyle,        // a style bit a game draw cannot take (BB_DRAW_GBUFFER, unknown bits)
    kRefusedStateKind,    // a state id of another kind, or one no description has
    kRefusedStateTaken,   // another plugin's state id came first for that kind
    kRefusedNoIds,        // a style or state for a draw whose state has no ids
    kRefusedVariantTaken, // another plugin's variant came first for the draw
    kRefusedVariantRange, // a variant past 65535
    kRefusedVariantDraw,  // a variant for a draw that is not GX's (YEBIS's, Scaleform's, the wrapper's)
    kRefusedSwapMany,     // a swap past BB_DRAW_SWAPS, or past the draw's room for them
    kRefusedSwapTaken,    // a slot another plugin swapped first
    kRefusedSwapDraw,     // a swap for a draw that is not GX's
    kRefusedSwapEmpty,    // a swap for a slot no view is bound in (or a stage the draw has not)
    kRefusedSwapGone,     // a view no longer its id's
    kRefusedSwapType,     // a view of another kind of texture than the slot's
    kRefusedKinds
};

extern std::atomic<bool> g_on;
inline bool on() { return g_on.load(std::memory_order_relaxed); }

// Whether GX's draws are offered at all: drawn from tokens with their state
// as descriptions (hle_gx_trace_arm says so once the image is patched).
// Until it is said, and when it is not so, on_draw refuses with `why`.
void set_offered(bool offered, const char* why);
// Before the plugins' image phase: not offered, for `why`, unless it was said.
void settle_offered(const char* why);

// on_draw (host/plugins.cpp): fn and user for `name`'s plugin, replacing what
// fn and user had; fn null takes the plugin's hook with `user` away, after
// any call of it still running has returned. `owner`: the plugin's shader
// overrides' owner (host/shader_overrides.h), whose "#<n>" sources its
// variants take. 0 on success; 1 for a bad argument, or from inside a hook; 2
// when GX's draws are not offered.
int add(const char* name, int owner, BbDrawFn fn, void* user);
// A plugin turned on or off (a live switch; a visitor is off): its hooks
// called or not.
void plugin_on(const std::string& name, bool on);
// A plugin unloaded: its hooks go, once no call of them is running.
void drop_plugin(const std::string& name);

// The recording thread's: `d` handed to every hook of a plugin that is on, in
// their order, each with an edit of its own zeroed, and what they ask for
// merged into *out. False when no hook ran.
bool call(const BbDraw& d, Edits* out);
// A draw offered (tagged: from a render queue item), dropped, restyled or
// given other state; and an edit refused, by the plugin whose it was.
void count_offered(Source s, bool tagged);
void count_dropped(Source s);
void count_restyled(Source s);
void count_state(Source s);
void count_variant(Source s);
// GxDrawObjects::edited's bits: what a hook changed in a draw the token carries.
enum : std::uint8_t { kEditedStyle = 1, kEditedState = 2, kEditedVariant = 4, kEditedSwap = 8 };
// The draw pool's answer for an edited draw it read (render.cpp lists_commit), counted under each kEdited* bit the
// draw carries: `why` < 0 committed ahead of the command processor, else why not (render.cpp's ListWhy, whose first
// values are RunStop's; one at kPoolWhys or past it is counted as the last).
constexpr int kPoolWhys = 32;
void pool_answer(std::uint8_t edited, int why);
// An edited draw's token at the command processor (gnm_exec.cpp): `unfed`, stored while the pool rested (never the
// pool's); `spliced`, the pool's commit spliced in or a run's fork's draw taken - not drawn in order. A segment's
// members after its first, spliced with it whole (BBHOST_GXVK_LISTS=segments), are not counted here.
void cp_token(std::uint8_t edited, bool unfed, bool spliced);
// A texture slot swapped (a draw with four swaps counts four).
void count_swapped(Source s);
void count_refused(const Note* plugin, Refused why);

// The plugin whose on_draw this thread is inside (the crash reports name
// it), or null. Safe in a signal handler on the same thread.
const char* in_call();

// Who names a program by the address its code starts at: its stable name as
// the HLSL dump and edited shaders name it ("GXGuiShader_Tex.ppo@6d921b0b",
// gpu.cpp: its footer's GX name and its bundle's entry), "" when not known.
using NameFn = std::string (*)(std::uint64_t code);
void set_namer(NameFn fn);
// The interned name a draw's shader goes by in BbDraw::shader - "<the
// shader's stable name>.<stage>", as the HLSL dump and shader_override name
// it - for GX's shader object `id` (engine/gx_resources.h gx_object_id: an
// object's, never another's), whose code starts at `code`, the stage tag
// "vs", "hs", "ds", "gs" or "ps"; null for id 0 or a name not known. By the
// object, not the address: code stays at an address only while its object
// lives, and another area's shader can land there after. Lock-free once an
// object has been named; its first draw reads the code's footer.
const char* program_name(std::uint32_t id, std::uint64_t code, const char* stage);

// Exit report lines (empty when no hook was ever registered). `pool_why`: the
// name of a pool_answer reason (render.cpp's), for the census by edit; none,
// the reasons by number.
using WhyNameFn = const char* (*)(int why);
std::string report(WhyNameFn pool_why = nullptr);

}  // namespace draw_hooks
