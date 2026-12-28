#pragma once

// What of a draw's mesh the GPU has to be given (host/draw_runs.cpp): a draw of one of the world's rigid meshes, cut down to
// the runs of triangles that may be on the screen (host/mesh_runs.h).
//
// It brings together what others keep: the recipe of the vertex stage for the draw's shape (host/recipe_table.h), the mesh the
// draw names, cut into runs (host/mesh_table.h), and the constant buffers' bytes, wherever the CPU can have them as the draw
// will read them (Source). When one of these is missing the draw is drawn whole, as it always was; nothing waits here.
#include "host/mesh_runs.h"
#include "host/recipe_table.h"

#include <cstdint>
#include <string>
#include <vector>

namespace gxvk {
struct BufferEntry;
}

namespace draw_runs {

// How a run draws the world's meshes: 0 whole, as the game does; 1 cut; 2 cut and checked (draw_runs_check.cpp); 3 cut while
// the graphics card is what the frame rate waits for (host/card_limit.h).
//
// BBHOST_MESH_RUNS (`env`) says it for any device. Unset, an integrated GPU cuts them. Uncapped that made 1.8 to 5.1% more
// frames on a Steam Deck at 1280x800, and 2.4 to 5.1% on a Radeon 680M under Windows, whose driver wants a call for each run
// (no VK_EXT_multi_draw). A graphics card (`card`) cuts them while it is the limit; anything else draws them whole.
constexpr int kByLimit = 3;
constexpr int mode_for(const char* env, bool integrated, bool card) {
    if (env && *env) return *env == '1' ? 1 : *env == '2' ? 2 : 0;
    return integrated ? 1 : card ? kByLimit : 0;
}

// Where the bytes of a constant buffer are for the CPU.
struct Source {
    enum Kind : std::uint8_t {
        kUnknown,  // it cannot have them, or they may still change before the draw runs
        kZero,     // the buffer is null: zeros
        kMemory,   // at `base`, and they stay
        kHome,     // in the home `home` names, where it holds what guest address `base` stands for (host/gxvk_homes.h)
    };
    Kind kind = kUnknown;
    std::uint32_t bytes = 0;  // of the draw's binding
    std::uint32_t home = 0;
    std::uint64_t base = 0;
};
constexpr std::uint32_t kMostBuffers = 32, kMostElements = 16;

// A vertex element as the draw's vertex stage gets it.
struct Element {
    const gxvk::BufferEntry* buffer = nullptr;  // null: it is not read from a buffer kept by handle (host/gxvk_table.h)
    std::uint32_t at = 0, stride = 0;           // vertex 0's, in bytes from the buffer's beginning; from one to the next
    std::uint8_t dfmt = 0;                      // its record's data format
    bool packed = false;                        // gcn::VertexElement::packed
};

// An indexed draw of a list of triangles, once or several times over.
constexpr std::uint32_t kMostInstances = 64;  // a draw of more is not asked about
struct Draw {
    recipe_table::Stage* stage = nullptr;
    const vertex_affine::Shape* shape = nullptr;
    const Source* constants = nullptr;  // by the stage's constant buffer, kMostBuffers
    const Element* elements = nullptr;  // by location, kMostElements
    gxvk::BufferEntry* indices = nullptr;
    std::uint32_t at = 0, count = 0;  // the first, in bytes from the buffer's beginning; how many
    bool wide = false;                // of 32 bits, else 16
    std::int32_t base = 0;            // added to each
    std::uint32_t instances = 1;      // numbered from 0
    // Which of its runs are walls is asked as well (Cut::front): those of at least this many pixels a triangle on this screen.
    // 0: it isn't.
    float wall = 0;
    mesh_runs::Screen screen = {};
};

constexpr std::uint32_t kMostHomes = 4;
constexpr std::size_t kMostRanges = 1024;  // what every device with VK_EXT_multi_draw takes in one call
struct Cut {
    std::vector<mesh_runs::Range> ranges;  // to be drawn, in this order, instance by instance; none: nothing of the mesh is on the screen
    // Its walls (Draw::wall), whether the draw is cut or drawn whole: some of the draw's own triangles, which hide what is drawn
    // behind them. They are a choice and rest on nothing: any others of the draw would do.
    std::vector<mesh_runs::Range> front;
    // The homes whose bytes it rests on, and their numbers. A draw worked out ahead of the command processor's walk is drawn
    // whole after all when one has another number at the draw's place (gpu::homes_bytes_hold).
    std::uint32_t homes = 0;
    struct Home {
        std::uint32_t handle, number;
    } home[kMostHomes];
};
// Whether some of the mesh can be left out; false: the draw is drawn whole. The caches it reads are held by who asks
// (host/cache_rw.h), on whichever thread.
bool cut(const Draw& d, Cut& out);

// BBHOST_MESH_RUNS_MUTANT, a planted mistake for BBHOST_MESH_RUNS=2 to find: 1, the screen's sides at four fifths of its half
// width and height; 3, at 99 hundredths, a few pixels; 2, a draw worked out ahead is not asked at its place whether its homes still
// hold the same (which showed nowhere yet: it happens, but not with anything moved far enough to see). 0: none.
int mutant();

struct Counts {
    std::uint64_t asked = 0, triangles = 0;                // draws, and what they have
    std::uint64_t cut = 0, nothing = 0, left_out = 0;      // of which some runs were left out, all of them; triangles left out
    std::uint64_t ranges = 0;                              // in the draws that were cut
    std::uint64_t all = 0;                                 // all of it may be seen
    std::uint64_t recipe = 0, elsewhere = 0, elements = 0;  // drawn whole: no recipe (yet), constants the CPU cannot have, vertices
    std::uint64_t mesh = 0, home = 0, numbers = 0;         // ... no mesh (yet), a home's bytes not known (yet), no matrix
    std::uint64_t unread = 0, untold = 0;                  // the triangles of those without a recipe, and of the others
    std::uint64_t walls = 0, wall_ranges = 0, wall_triangles = 0;  // draws with walls, and what those have
};
Counts counts();
// The report's line, empty before the first draw that asked; and the frame statistics' (BBHOST_FRAME_DETAIL), on the draws since
// it was asked for last, by one thread.
std::string report();
std::string lately();

}  // namespace draw_runs
