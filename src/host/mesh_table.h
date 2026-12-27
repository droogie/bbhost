#pragma once

// The meshes drawn from the game's buffers, cut into runs of triangles (host/mesh_runs.h) and kept by the index buffer that
// holds their triangles (host/gxvk_table.h).
//
// A draw names its mesh by where its indices lie in the index buffer, and where the two elements a mesh is cut by - its
// vertices' places, and the part each of them belongs to - lie in their vertex buffers. The first draw to ask for one gets
// nothing and is drawn whole; bb-meshes then reads the buffers where the game keeps them and cuts the mesh (host/mesh_thread.h),
// and the draws from then on have it.
//
// It has to be cut from the bytes the draws read. A buffer kept by handle never changes while it has its handle: one that is
// written, or ends, is retired first, and its entry becomes another buffer's some flips later. So every buffer has a number
// no other ever has (BufferEntry::number). A mesh is kept under the numbers of its buffers, and one whose buffers are not all
// still alive after their bytes were read is thrown away: those may have been another buffer's.
//
// Draws ask on the pool's threads, which hold the caches shared (host/cache_rw.h), and on the command processor's. That one
// alone takes buffers back, the pool's draws shut out, and with an index buffer its meshes: what find() returned is good for
// as long as the draw that asked holds the caches. An index buffer can outlive many vertex buffers drawn with it; once it has
// gathered some hundreds of meshes, those whose vertex buffers are gone go too.
#include "host/mesh_runs.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace gxvk {
struct BufferEntry;
}

namespace mesh_table {

// Triangles. Draws of fewer hold 0.4 to 2.9% of what the world has outside the view in five places, and are 39 to 52% of
// its draws.
constexpr std::uint32_t kLeast = 1024;

struct Element {
    const gxvk::BufferEntry* buffer = nullptr;  // null: the mesh has none
    std::uint32_t at = 0, stride = 0;           // vertex 0's, in bytes from the buffer's beginning; from one to the next
};
struct Draw {
    gxvk::BufferEntry* indices = nullptr;
    std::uint32_t at = 0, count = 0;  // the first, in bytes from the buffer's beginning; how many
    bool wide = false;                // of 32 bits, else 16
    std::int32_t base = 0;            // added to each
    Element position, part;           // the entries its handles name, as it found them just now
    mesh_runs::Field field;           // of the part's element
};
// The draw's mesh. Null: it is drawn whole - its mesh is still to be made, or cannot be cut.
const mesh_runs::Mesh* find(const Draw& d);

// The entry of an index or a vertex buffer is being taken back: its meshes go. The command processor's, the pool's draws shut
// out.
void forget(gxvk::BufferEntry& e);

// How the bytes are read, copied from where the game keeps them: false where nothing is mapped (host_read_safe). Set before
// the first draw.
using Read = bool (*)(const void* from, void* to, std::size_t bytes);
void read_with(Read read);

struct Counts {
    std::uint64_t asked = 0, made = 0, whole = 0, ended = 0;   // cut; not to be cut; whose buffers had ended meanwhile
    std::uint64_t swept = 0;                                   // of any of these, let go for their vertex buffers' end
    std::uint64_t triangles = 0, pieces = 0, bytes = 0, ns = 0;  // of the meshes cut so far; of those kept now; the maker's time
    std::uint64_t kept = 0;
};
Counts counts();
// The report's line, empty before the first draw that asked.
std::string report();

}  // namespace mesh_table
