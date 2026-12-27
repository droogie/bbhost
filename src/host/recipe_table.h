#pragma once

// The recipes of the vertex stages (host/vertex_affine.h), kept by the pipelines that draw with them (host/recipe_table.cpp).
//
// A recipe is read out of the stage's module, and out of the draw's shape: the formats its vertices' elements have, the strides
// of the buffers it reads by index. That takes a good part of a millisecond, so the first draw of a stage gets none and is
// drawn whole, and bb-meshes reads it (host/mesh_thread.h). A draw of another shape asks once more. Which words of the shape a
// recipe rests on it says itself (Recipe::formats_read and its like), and so does the refusal of a stage that has none.
//
// Draws ask on the pool's threads and the command processor's. Nothing here is ever given back: a pipeline is not either.
#include "host/vertex_affine.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace recipe_table {

constexpr std::uint32_t kMost = 4;  // shapes a stage is read for; a draw of a further one is drawn whole

// The stage's words as the lift wrote them, asked for on bb-meshes. Empty: they are not to be had (an edited shader's).
using Words = std::function<std::vector<std::uint32_t>()>;
struct Stage;
// `bindings`: by constant buffer, its place in the descriptor set, in the module `words` gives.
Stage* make(Words words, std::vector<std::uint32_t> bindings);
// One that no draw has seen.
void drop(Stage* s);

// The stage's recipe for a draw of this shape. Null: the draw is drawn whole - its recipe is still to be read, or there is none.
const vertex_affine::Recipe* find(Stage& s, const vertex_affine::Shape& shape);

struct Counts {
    std::uint64_t stages = 0, read = 0, good = 0, past = 0;  // asked about; shapes read, and with a recipe; draws of one shape too many
    std::uint64_t ns = 0;                                    // bb-meshes' time
};
Counts counts();
// The report's line, empty before the first draw that asked.
std::string report();

}  // namespace recipe_table
