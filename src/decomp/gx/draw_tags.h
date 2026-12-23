// Which render queue item a GX draw comes from (plugin API 31's on_draw).
//
// The scene's render queue is a list of items: a sort key and a command stream
// each (decomp/gx/render_queue.cpp). While a draw hook is on (on()), a chunk of
// it is recorded by our chunk job and run_items. At each item, run_items marks
// the GX context the item records into with the item's sort key and index.
// That context is the per-worker context's +0x438, the one the queue's prepare
// and the items' draws take. Between items, and after the chunk, the mark says
// "no item". The GX trace reads the mark of the context a draw names
// (gx_hook's r.ctx): a draw recorded inside an item is tagged. Any other is not:
// the immediate context's own, a plugin's on_scene_category segment, YEBIS's,
// Scaleform's, the wrapper's.
//
// The marks are an insert-only table keyed by the GX context. A context's slot
// is claimed once, with a compare-and-swap, and kept, because GX's contexts
// are pooled: the table holds as many as the pool ever made, and the exit
// report says how many. A slot's mark is written by the thread recording into
// its context and read by that thread's own draws, so plain fields are enough.
// A context moves to another thread only through the game's pool, which orders
// it. No host thread-local storage is used: run_items is a leaf on the guest's FS.
#pragma once

#include <atomic>
#include <cstdint>

namespace gx_tags {

constexpr unsigned kSlots = 1024;  // a power of two
constexpr unsigned kProbe = 64;    // the slots a context's search looks at

struct alignas(16) Slot {
    std::atomic<std::uint64_t> ctx{0};  // the GX context; 0: free
    std::uint32_t key = 0;               // the item's sort key
    std::uint32_t item = 0;              // its index in the queue + 1 while it records; 0 between items
};

extern Slot g_slots[kSlots];
// Set while a draw hook is on (host/draw_hooks.cpp): the chunks run ours, which tags.
extern std::atomic<bool> g_on;
// Slots claimed so far (the distinct contexts met), and the chunks whose
// context found no free slot within kProbe (their draws are untagged).
extern std::atomic<std::uint32_t> g_contexts;
extern std::atomic<std::uint64_t> g_full;

inline bool on() { return g_on.load(std::memory_order_relaxed); }
inline unsigned home(std::uint64_t ctx) { return static_cast<unsigned>((ctx * 0x9e3779b97f4a7c15ull) >> 54) & (kSlots - 1); }

// The host's reader: the slot of `ctx`, or null when no chunk was recorded
// into it while the hook was on. Static: each translation unit keeps its own
// copy, compiled with its own flags (the leaves' have no stack protector).
static inline const Slot* find(std::uint64_t ctx) {
    unsigned i = home(ctx);
    for (unsigned n = 0; n < kProbe; ++n, i = (i + 1) & (kSlots - 1)) {
        const std::uint64_t held = g_slots[i].ctx.load(std::memory_order_acquire);
        if (held == ctx) return &g_slots[i];
        if (!held) return nullptr;  // insert-only: a context's slot is never past a free one
    }
    return nullptr;
}

}  // namespace gx_tags
