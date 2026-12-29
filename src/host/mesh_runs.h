#pragma once

// A mesh cut into runs of triangles, and which of them a draw has to give the GPU (host/mesh_runs.cpp).
//
// The game leaves out the pieces of a level that are outside the view, but the pieces it draws are big: of the triangles it
// sends for a picture, many lie in long stretches of its index buffers that are wholly off the screen, and the GPU finds that
// out by shading their vertices. Here every run of 128 triangles, in the order the file has them, gets the boxes its vertices
// lie in. A draw's constants give the screen's four sides in the mesh's own space (host/vertex_affine.h), and a run whose
// boxes all lie past one of them is left out. The rest is drawn as it was: the same indices, in the same order.
//
// A mesh can be made of several parts, each placed by a matrix of its own that every vertex names. A run then has one box for
// each part its vertices name, in that part's space, and is left out when there is one side of the screen that all of those
// lie past: so do all three vertices of each of its triangles, and nothing of such a triangle is ever drawn.
#include "host/vertex_affine.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mesh_runs {

constexpr std::uint32_t kRun = 128;       // triangles
constexpr std::uint32_t kMostParts = 64;  // a mesh of more is drawn whole
constexpr std::size_t kFetched = 1280;    // bytes fetch() asks for: the first 32 runs' (the processor sees where it goes from there)

// Where a vertex's element holds its part: of the `bytes` bytes at `byte`, the lowest first, `bits` bits from bit `shift`.
struct Field {
    std::uint8_t byte = 0, bytes = 0, shift = 0, bits = 0;  // bytes 0: there is none
    bool operator==(const Field&) const = default;
};
// The field of an element of data format `dfmt` (a vertex record's word 3) that a stage reads its part from, when it takes
// `bits` bits from bit `shift` of dword `dword` of the attribute (vertex_affine::Recipe). `packed`: the attribute's dwords are
// the element's bytes (gcn::VertexElement::packed); else each holds one component. None: it is not in the element (the
// attribute has a 0 or a 1 of its own there), or it is of components of 10 or 11 bits, which are not read here.
Field part_field(std::uint32_t dfmt, bool packed, std::uint32_t dword, std::uint32_t shift, std::uint32_t bits);
// Whether the attribute's first three dwords are the element's first three floats, as a recipe reads its position.
bool holds_position(std::uint32_t dfmt);

struct Source {
    const void* indices = nullptr;  // the draw's, from its first on
    std::uint32_t count = 0;
    bool wide = false;      // of 32 bits, else 16
    std::int32_t base = 0;  // added to each
    // Vertex 0's position, three floats, and the bytes from there to the buffer's end; the same for the element that names the
    // part (field.bytes 0: the mesh is one part, number 0).
    const std::uint8_t* position = nullptr;
    std::size_t position_bytes = 0;
    std::uint32_t position_stride = 0;
    const std::uint8_t* part = nullptr;
    std::size_t part_bytes = 0;
    std::uint32_t part_stride = 0;
    Field field;
};

struct Piece {  // what one part has in one run
    float middle[3];
    std::uint32_t part;  // its place in Mesh::parts
    float half[3];
    std::uint32_t run;
    // Of its triangles a, b, c with all three vertices in this part: (b - a) x (c - a), added up, and what each of those gives
    // times its a. How much surface a run turns to the screen, from wherever it is seen, comes out of these four (pixels()).
    float cross[3], off;
};
// The pieces of eight runs of a mesh of one part, each of their numbers side by side, for choose().
struct alignas(64) Eight {
    float middle[3][8], half[3][8], cross[3][8], off[8];
};
struct Mesh {
    std::uint32_t triangles = 0;
    float reach[3] = {};                    // no box goes farther from 0 along x, y and z
    std::vector<std::uint32_t> parts;       // the numbers its vertices name
    std::vector<vertex_affine::Box> whole;  // the box around all that each of them has
    std::vector<Piece> pieces;              // by run
    std::vector<Eight> eights;              // the same of a mesh of one part, whose run k has piece k alone; 0 behind the last. Else none
};
// Null, or why the mesh has to be drawn whole.
const char* make(const Source& s, Mesh& out);

struct Range {  // begins as VkMultiDrawIndexedInfoEXT does
    std::uint32_t first, count;
    std::int32_t base;
    std::uint32_t instance;
};
// What of the mesh may be seen, planes[k] being the screen's sides in the space of parts[k]: ranges of its indices in order,
// neighbouring runs as one, for the instance of this number, put behind what `out` holds. None: nothing of it is on the screen.
void keep(const Mesh& m, const vertex_affine::Planes* planes, std::int32_t base, std::uint32_t instance, std::vector<Range>& out);

// ---- the runs that hide much for little: walls, floors (host/depth_first.h)

// What a draw makes of its triangles on the way to the screen.
struct Screen {
    float width = 0, height = 0;             // the viewport's, as Vulkan has it: either may be below 0
    bool positive = false, negative = false;  // whether triangles are drawn whose area in the framebuffer is above 0, below 0 (Vulkan's
                                              // area, by which it tells the front from the back)
};
// One part's matrix, as pixels() wants it.
struct Surface {
    float cross[4];  // what stands before a piece's cross and off in its area on the screen times w^3
    float w[4];      // before x, y, z and 1 in w
    bool positive, negative;
};
Surface surface(const vertex_affine::Matrix& m, const Screen& s);
// About how many pixels the triangles of a piece fill, whatever hides them and however far they reach over the screen's edge:
// each as large as if it stood in the middle of the piece. Triangles that face away count against those that face the screen.
inline float pixels(const Piece& p, const Surface& s) {
    const auto size = [](float f) { return f < 0 ? -f : f; };
    const float area = s.cross[0] * p.cross[0] + s.cross[1] * p.cross[1] + s.cross[2] * p.cross[2] + s.cross[3] * p.off;
    const float middle = s.w[0] * p.middle[0] + s.w[1] * p.middle[1] + s.w[2] * p.middle[2] + s.w[3];
    // (A piece that reaches behind the eye is as near as half of what it stretches over.)
    const float reach = size(s.w[0]) * p.half[0] + size(s.w[1]) * p.half[1] + size(s.w[2]) * p.half[2];
    const float w = middle > reach ? middle : reach;
    if (!(area > 0 ? s.positive : s.negative) || !(w > 0)) return 0;
    return size(area) / (w * w * w);
}
// Of the `n` ranges keep() gave for one instance, the runs that fill at least `least` pixels a triangle, in order and
// neighbours as one, put behind what `out` holds. surfaces[k]: of parts[k].
void walls(const Mesh& m, const Surface* surfaces, float least, const Range* kept, std::size_t n, std::vector<Range>& out);

// keep() and walls() in one, to the same ranges, the walls' put behind what `front` holds; null: keep() alone, and `surfaces` and
// `least` (above 0) are not looked at. Of a mesh of one part, as nearly all of the game's are, eight runs are asked about at a time.
void choose(const Mesh& m, const vertex_affine::Planes* planes, const Surface* surfaces, float least, std::int32_t base, std::uint32_t instance,
            std::vector<Range>& out, std::vector<Range>* front);
// The mesh's numbers on their way to the processor, for a choose() soon to come.
inline void fetch(const Mesh& m) {
    const char* const at = reinterpret_cast<const char*>(m.eights.data());
    const std::size_t bytes = m.eights.size() * sizeof(Eight);
    for (std::size_t k = 0; k < bytes && k < kFetched; k += 64) __builtin_prefetch(at + k);
}

}  // namespace mesh_runs
