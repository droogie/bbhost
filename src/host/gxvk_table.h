// GX on Vulkan, stage 1: the table of GX buffers the host keeps
// (host/gxvk.h), shared by the side that GX's threads call
// (gxvk_buffers.cpp) and the command processor's (gxvk_vk.cpp).
//
// An entry is made on the thread that made the buffer, and its handle - the
// tag, the entry's generation, its index - goes into the holder's +0x14. The
// command processor places it - a range of a device-local pool, the bytes
// copied in from the buffer's memory, or the import that holds that memory
// (BBHOST_GXVK_IN_PLACE) - at the first draw that binds it. Any
// thread may retire it: a write the host hears of, the holder's death, its
// memory's unmap. Only the command processor takes a retired entry back -
// its range freed once the work recorded with it has run, the entry free
// again under a new generation - so it never meets an entry reused under a
// draw it is recording, and a handle of an older generation no longer
// matches.
#pragma once

#include "host/cache_rw.h"
#include "host/gxvk.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace mesh_table {
struct Meshes;
}

namespace gxvk {

enum EntryState : std::uint32_t { kEntryFree = 0, kEntryMade = 1, kEntryPlaced = 2, kEntryRetired = 3 };

// BufferEntry::block of one that is not placed, and of one placed where the game keeps its buffer.
constexpr std::int32_t kNoBlock = -1, kInPlaceBlock = -2;

struct BufferEntry {
    // The generation (bits 8-15) and the state (bits 0-7). Published with
    // release once the fields above it are written; read with acquire.
    std::atomic<std::uint32_t> word{0};
    // Written by the thread that makes the entry, before its word.
    // Which buffer this is, of all that ever were: no other gets its number, where a handle's generation comes round again.
    // Read by a thread that may be late (host/mesh_table.h).
    std::atomic<std::uint64_t> number{0};
    std::uint64_t holder = 0, memory = 0;
    std::uint32_t bytes = 0;
    std::uint8_t usage = 0, bind = 0;
    std::atomic<std::uint8_t> retired_why{0};
    std::int8_t watch_slot = -1;  // a default buffer's slot in the copy watch (gxvk_buffers.cpp), under the table's lock
    // The command processor's to write (under its lock), by place(), let_go() and let_go_idle() below alone, as the pool's
    // draws read them: the placed copy, or the import's range that is the buffer's memory.
    std::uint64_t vk_buffer = 0, vk_offset = 0;
    std::int32_t block = kNoBlock;
    std::uint64_t placed_serial = 0;  // the recording whose uploads made the copy
    // When it was last bound: the flip (the copy pool's budget: the least recently bound goes first), or, placed where the
    // game keeps it, the imports' clock (gpu_internal.h g_import_tick). Stored by run parts' draws too (BBHOST_RUN_COMMIT)
    // and by the pool's, several threads at once, so an atomic.
    std::atomic<std::uint32_t> last_flip{0};
    std::uint64_t hash = 0;           // compare mode: the buffer's bytes when copied
    std::uint32_t binds = 0;          // compare mode: bindings so far, for the sampled checks
    // The command processor's: its copy found no room (BBHOST_GXVK_ROOM_RETRY) and is not placed since; no placement is
    // tried for it before flip room_retry_flip.
    bool room_refused = false;
    std::uint32_t room_retry_flip = 0;
    // An index buffer's meshes in runs of triangles (host/mesh_table.h): made by the draws that ask for them, taken from it
    // as the entry is taken back. Null in every entry that is free.
    std::atomic<mesh_table::Meshes*> meshes{nullptr};
};

// Where a placed entry's bytes lie: a range of one of the copy pool's blocks, or of an import (kInPlaceBlock).
struct Place {
    std::uint64_t vk_buffer = 0, vk_offset = 0;
    std::int32_t block = kNoBlock;
};

constexpr std::uint32_t kIndexBits = 20;
constexpr std::uint32_t kIndexMask = (1u << kIndexBits) - 1;
constexpr std::uint32_t kChunkBits = 12;
constexpr std::uint32_t kChunks = 1u << (kIndexBits - kChunkBits);

inline std::uint32_t entry_state(std::uint32_t word) { return word & 0xff; }
inline std::uint32_t entry_gen(std::uint32_t word) { return (word >> 8) & 0xff; }
inline std::uint32_t handle_of(std::uint32_t index, std::uint32_t gen) { return kHandleTag | ((gen & 0xff) << kIndexBits) | index; }
inline std::uint32_t handle_index(std::uint32_t handle) { return handle & kIndexMask; }
inline std::uint32_t handle_gen(std::uint32_t handle) { return (handle >> kIndexBits) & 0xff; }

// An entry's place given to it and taken from it: the command processor's three ways, each with the pool's draws shut out
// (cache_rw::kBuffers). Such a draw binds an entry that is placed, and one retired by its end by the place it had, some
// flips before the command processor splices it. So an entry shows no place before its bytes are there, nor one it then
// does not keep; and the range of one that was shown is not another's before those flips are over (gxvk_vk.cpp kEndFlips).

// Whether the entry is still the buffer a binding named, not yet placed. Asked once the recording its copy goes in has begun:
// a recording's beginning takes back every entry retired since the last one's (gxvk_begin_recording_locked), and one that shows
// no place may be another buffer's from then on, its memory and its size others. While that recording is open none is taken
// back: a yes stands for the entry's fields until the copy is recorded, whoever retires it meanwhile.
inline bool still_made(const BufferEntry& e, std::uint32_t gen) { return e.word.load(std::memory_order_acquire) == ((gen << 8) | kEntryMade); }

// Made -> placed at `p`. False when any thread retired it meanwhile: no draw has seen `p`, which stays the caller's.
inline bool place(BufferEntry& e, std::uint32_t gen, const Place& p) {
    const cache_rw::Write cw(cache_rw::kBuffers);
    std::uint32_t made = (gen << 8) | kEntryMade;
    if (!e.word.compare_exchange_strong(made, (gen << 8) | kEntryPlaced, std::memory_order_acq_rel)) return false;
    e.vk_buffer = p.vk_buffer;
    e.vk_offset = p.vk_offset;
    e.block = p.block;
    return true;
}
// Its place taken from it, whatever its state.
inline Place let_go(BufferEntry& e) {
    const cache_rw::Write cw(cache_rw::kBuffers);
    const Place was{e.vk_buffer, e.vk_offset, e.block};
    e.vk_buffer = 0;
    e.vk_offset = 0;
    e.block = kNoBlock;
    return was;
}
// Placed -> made and its place taken from it, if it is still idle: last bound at `last_flip`, as the caller read it with
// the pool's draws running. False when one of them bound it since, or any thread retired it.
inline bool let_go_idle(BufferEntry& e, std::uint32_t gen, std::uint32_t last_flip, Place& was) {
    const cache_rw::Write cw(cache_rw::kBuffers);
    if (e.last_flip.load(std::memory_order_relaxed) != last_flip) return false;
    std::uint32_t placed = (gen << 8) | kEntryPlaced;
    if (!e.word.compare_exchange_strong(placed, (gen << 8) | kEntryMade, std::memory_order_acq_rel)) return false;
    was = let_go(e);
    return true;
}

// The entry at an index, null past the entries made so far. Any thread.
BufferEntry* entry_at(std::uint32_t index);
// The command processor's: retired entries' indices not yet taken back, at
// most `cap` (each index once), and an entry taken back (free again, a new
// generation, its index reusable).
std::size_t take_retired(std::uint32_t* out, std::size_t cap);
void recycle(std::uint32_t index);
// An entry retired by its buffer's end - the holder released, the memory
// unmapped or given to a new resource - rather than by a write: its copy
// still holds what every draw recorded before the end reads, and no later
// draw carries its handle (a new buffer in that holder or memory has a new
// one). The command processor binds it until it takes it back, some flips on.
inline bool retired_by_end(std::uint32_t why) { return why == kRetireGone || why == kRetireUnmap || why == kRetireReplaced; }
// Retires an entry from any thread (from made or placed; a no-op for one
// retired or free already, or of another generation): counted by `why`, and
// queued for the command processor to take back.
bool retire(std::uint32_t index, std::uint32_t gen, Retire why);

// Counters the two sides share, for the exit report.
enum Fallback : int {
    kFallNoObject,     // no GX object behind the binding (Scaleform, YEBIS, a table the game binds itself)
    kFallNoHandle,     // a GX buffer the host does not keep (dynamic, a constant buffer, written by the GPU, made before the switch)
    kFallStale,        // a handle that names no entry of that holder (a clobbered dword)
    kFallRecycled,     // its entry taken back since the call (its buffer ended long before the draw ran)
    kFallRetired,      // its entry retired by a write since (UpdateSubresource, a Map, a GPU copy), or ended before it was copied
    kFallRange,        // the range bound runs past the buffer's end
    kFallNoRoom,       // no device memory and no host memory for the copy
    kFallNoSource,     // the buffer's bytes could not be reached for the copy
    kFallIndirect,     // an indirect draw's indices (their count unknown at the binding)
    kFallMixed,        // a vertex binding the plan shares between this buffer and another's
    kFallBudget,       // the copy pool at its budget with no idle copy to drop (small video memory): placed later if room comes
    kFalls,
};
extern std::atomic<std::uint64_t> g_bound[kUses], g_fallback[kUses][kFalls];
extern std::atomic<std::uint64_t> g_bound_after_end[kUses];  // of g_bound: by an entry retired by its end
extern std::atomic<std::uint64_t> g_made[2], g_not_kept[9], g_retired[kRetires];

}  // namespace gxvk
