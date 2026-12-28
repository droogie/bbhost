#pragma once

// The navigation meshes' changed faces, in tables that grow while other
// characters read them.
//
// A piece of the navigation mesh (Havok AI's mesh instance) shares its faces
// with the mesh it was made from and keeps the ones something changed as
// copies of its own: a table of faces (+0xf0), one of their data (+0x160) and
// a map from a face to its place in both (+0xe0). Enemies change faces as they
// walk: each one's act (sub_1cbdb20) takes a mark off the face it stood on and
// sets it on the one it stands on (sub_1cd92b0), by which the others go round
// it. The first mark gives a face its copy (sub_21ca7d0), and a table with no
// place left is given a block of twice the size: the old one's bytes copied,
// the old one freed, and only then the table's pointer written.
//
// Enemies act side by side, on the game's character threads. Those that mark a
// face hold a lock (the manager's +0xb0); those that read one - its centre
// (sub_29ae440), its closest point, a path's search - take none, and one of
// them that has the table's old pointer reads on in the freed block, whose
// first word is the free list's link by then: half a pointer, taken for the
// number of an edge. Found as a crash at 0x29ae555, 0.14 s after a loading
// screen into Cainhurst, where every table is new and small; the game has had
// it at every frame rate.
//
// The block a table outgrew now stays as it is until the frame's jobs are
// done. The two calls that grow a table find its block marked as not the
// table's own - Havok's bit for it, the highest of the capacity -, which the
// game's growth copies and leaves alone, and the next frame's start frees it.
// That is all it takes: a reader looks a face's place up in the map before it
// takes the table's pointer, and the map is written last, so it finds the old
// table or the new one, and either whole.
//
// BBHOST_NAV_FACES=0: freed at once, as the game has it.
// BBHOST_TEST_NAV_FACES=<us> (a test): each growth held that long - with
// BBHOST_NAV_FACES=0 between the old block's free and the new one's pointer -
// and an old block overwritten as it is freed, whenever that is.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

struct ElfImage;

namespace nav_faces {

// The game's code (Binary Ninja addresses): the two calls in sub_21ca7d0 and
// what they call - the faces' table, twice as many places (allocator, table,
// a place's bytes), and the data's, a number of them (allocator, table,
// places, a place's bytes).
inline constexpr std::uint64_t kFacesCall = 0x21ca85d, kDouble = 0x819100;
inline constexpr std::uint64_t kDataCall = 0x21ca8d5, kReserve = 0x819040;

// Havok's array.
struct Table {
    std::uint64_t data;
    std::int32_t count;
    std::uint32_t capacity;  // kNotOwn: the block is somebody else's to free
};
static_assert(sizeof(Table) == 16);
inline constexpr std::uint32_t kNotOwn = 0x80000000u, kPlaces = 0x3fffffffu;

// Whether growing it frees a block.
inline bool owns(const Table& t) { return t.data && !(t.capacity & kNotOwn); }

// Its allocator's methods: make(allocator, &bytes wanted, then given),
// free(allocator, block, bytes) and resize(allocator, block, bytes, &bytes).
inline constexpr std::size_t kMake = 0x20, kFree = 0x28, kResize = 0x30;

struct Block {
    std::uint64_t allocator, data;
    std::uint32_t bytes;
};

// The blocks tables outgrew this frame.
class Outgrown {
public:
    static constexpr std::size_t kMost = 4096;

    // Before the game gives `t` a larger block: the one it has stays, to be
    // freed by let_go. False where it has none of its own (or kMost wait).
    bool keep(std::uint64_t allocator, Table& t, std::uint32_t place_bytes) {
        if (!owns(t)) return false;
        const std::lock_guard<std::mutex> lk(mu_);
        if (blocks_.size() >= kMost) return false;
        blocks_.push_back({allocator, t.data, (t.capacity & kPlaces) * place_bytes});
        t.capacity |= kNotOwn;
        any_.store(true, std::memory_order_relaxed);
        return true;
    }

    // Between two frames, with no character's job running: release(block) for
    // each. How many there were.
    template <class Release>
    std::size_t let_go(Release&& release) {
        if (!any_.load(std::memory_order_relaxed)) return 0;
        std::vector<Block> mine;
        {
            const std::lock_guard<std::mutex> lk(mu_);
            mine.swap(blocks_);
            any_.store(false, std::memory_order_relaxed);
        }
        for (const Block& b : mine) release(b);
        return mine.size();
    }

private:
    std::mutex mu_;
    std::vector<Block> blocks_;
    std::atomic<bool> any_{false};
};

}  // namespace nav_faces

void nav_faces_install(ElfImage* image);
// Once a frame on the game's main thread, between two frames.
void nav_faces_frame();
// The exit report's line: how many tables grew, how many of them beside other
// characters' jobs, and the most blocks one frame kept.
void nav_faces_report();
