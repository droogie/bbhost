#pragma once

// GX's buffers by where their memory starts, one word each: what a copy GX
// makes back to a buffer asks of it (hle/gx_trace.cpp native_copy: whether it
// holds constants, whether it is vertex data the CPU rewrites). A frame has
// some four hundred of these copies, from the five threads that record it and
// GX's own, and each took the lock of GX's registry (engine/gx_resources.cpp)
// and walked its index, one of seventy thousand resources, with it held: on a
// Steam Deck those threads spent 7 to 18% of a core waiting for each other
// there. So the registry keeps a word by address beside the index, written
// where the index is, with the lock held, and read without it
// (engine/live_table.h: a word is read whole).
//
// Whoever asks was handed the buffer by the thread that made it, so its word is
// there; one asked while its buffer is made or ended elsewhere gets the word
// from before or after, as it did from the lock.
//
// BBHOST_GX_BUFFER_TABLE: 1, the default; 0 the index asked under the lock, as
// before; compare both, and the differences counted (the exit report's
// gx-resources lines: none belongs there).

#include "engine/live_table.h"
#include "host/run_lookups.h"

#include <atomic>
#include <cstdint>
#include <cstring>

namespace buffers_at {

enum Mode : int { kLocked = 0, kTable = 1, kCompare = 2 };
inline int mode_of(const char* value) {
    if (!value || !*value) return kTable;
    if (std::strcmp(value, "compare") == 0 || std::strcmp(value, "2") == 0) return kCompare;
    return value[0] == '0' ? kLocked : kTable;
}

// A live buffer's: a bit that is always set, its usage, its bind flags and its
// size. 0: no live buffer's memory starts there - nothing's, or a texture's.
using Word = std::uint64_t;
constexpr Word word_of(bool alive, std::uint8_t type, std::uint8_t usage, std::uint8_t bind, std::uint32_t bytes) {
    if (!alive || type != 1) return 0;
    return 1 | static_cast<Word>(usage) << 8 | static_cast<Word>(bind) << 16 | static_cast<Word>(bytes) << 32;
}
constexpr std::uint8_t usage_of(Word w) { return static_cast<std::uint8_t>(w >> 8); }
constexpr std::uint8_t bind_of(Word w) { return static_cast<std::uint8_t>(w >> 16); }
constexpr std::uint64_t bytes_of(Word w) { return w >> 32; }

// A constant buffer: D3D11 joins no other bind flag to it.
constexpr bool constant(Word w) { return w && bind_of(w) == 0x4; }
// The first `bytes` of a dynamic buffer bound as vertex and index data alone
// (host/vertex_recorded.h).
constexpr bool rewritten_vertices(Word w, std::uint64_t bytes) {
    return w && bytes && bytes <= bytes_of(w) && usage_of(w) == 2 && (bind_of(w) & 0x3) && !(bind_of(w) & ~0x3);
}

using Table = LiveTable<1>;

// The registry's index by memory (`by_memory`: a memory's start -> its
// resource's key) changes only through these two, the lock held; `shape` is its
// generation (host/run_lookups.h), `idle` whether the table may be swept now.
inline void put(Table& table, std::uint64_t memory, Word w, bool idle) {
    Table::Value had;
    if (!w && !table.find(memory, &had)) return;  // a texture's memory: no word to take away
    table.put(memory, {w}, [](const Table::Value& v) { return v[0] != 0; }, idle);
}
template <class Map>
void taken(Map& by_memory, Table& table, std::uint64_t memory, std::uint64_t key, Word w, std::atomic<std::uint64_t>& shape, bool idle) {
    run_lookups::set_moved(by_memory, memory, key, shape);
    put(table, memory, w, idle);
}
template <class Map>
void left(Map& by_memory, Table& table, typename Map::iterator it, std::atomic<std::uint64_t>& shape, bool idle) {
    const std::uint64_t memory = it->first;
    run_lookups::erase_moved(by_memory, it, shape);
    put(table, memory, 0, idle);
}
// Any thread, without the lock.
inline Word at(const Table& table, std::uint64_t memory) {
    Table::Value v;
    return table.find(memory, &v) ? v[0] : 0;
}

}  // namespace buffers_at
