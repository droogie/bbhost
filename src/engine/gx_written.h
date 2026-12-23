#pragma once

// A write the command processor or the GPU makes into guest memory, and the GX
// textures it reaches (engine/gx_resources.cpp gx_note_memory_written): such a
// texture's memory is written as a Map writes it, and its write sequence
// (GxResourceInfo::write_seq) moves the same way - the one thing a texture
// known by its resource reads to learn that its memory holds something new
// (host/textures.cpp). The game's movies are the case: each decoded frame
// reaches the luma and chroma textures by a copy token, made without data and
// never mapped; with only Maps moving the sequence, the first frame was taken
// for "nothing wrote this memory" and cleared (green), and the frames after it
// uploaded every second one.

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>

namespace gx_written {

// The entries of `by_memory` (a live resource's memory base -> its key) whose
// resource the write [va, va + bytes) may reach: live resources do not overlap
// each other, so those starting inside the range and the one before it, which
// may reach in. The caller checks each resource's own range (reaches_texture).
template <class F>
void each_candidate(const std::map<std::uint64_t, std::uint64_t>& by_memory, std::uint64_t va, std::size_t bytes, F&& visit) {
    if (!bytes) return;
    auto it = by_memory.lower_bound(va);
    if (it != by_memory.begin()) visit(std::prev(it)->second);
    for (; it != by_memory.end() && it->first < va + bytes; ++it) visit(it->second);
}

// A live texture resource (GX types 2 to 4) whose memory [memory, memory +
// size) the write [va, va + bytes) reaches.
inline bool reaches_texture(bool alive, std::uint32_t type, std::uint64_t memory, std::uint64_t size, std::uint64_t va, std::size_t bytes) {
    return alive && type >= 2 && type <= 4 && bytes && memory < va + bytes && memory + size > va;
}

// A new image's first content, for a texture made without data: its memory's
// when anything wrote that memory since the resource was made - a Map, or a
// copy (landed, which moved `write_seq`, or still to land on the GPU) - and
// nothing of the texture's otherwise (cleared).
inline bool first_content_from_memory(std::uint64_t write_seq, bool gpu_write_pending) { return write_seq != 0 || gpu_write_pending; }

// A texture known by its resource is uploaded again when its resource was
// written since its last upload: `seen` is the sequence it uploaded at.
inline bool written_since(std::uint64_t write_seq, std::uint64_t seen) { return write_seq > seen; }

}  // namespace gx_written
