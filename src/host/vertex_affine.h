#pragma once

// Where a vertex stage puts a mesh on the screen, as a matrix, read out of the stage's own module (host/vertex_affine.cpp).
//
// The world's rigid meshes end in the same arithmetic: the vertex's place in its buffer, through the matrix of the part it
// belongs to (three rows of a constant buffer, picked by a byte of the vertex), less the camera's place, through the view's
// projection. All of it but the vertex's three coordinates and its part belongs to the draw. So what the stage makes of a
// whole run of triangles can be said before it runs, from a box around them: when the box lies past one side of the screen,
// so do the triangles, and the GPU would shade their vertices to throw them away (host/mesh_runs.h).
//
// A Recipe is that arithmetic, taken from the module and not from a list of known shaders. read() follows gl_Position back
// through the module's values. What the draw's shape decides - how each attribute's bits are read, a buffer's stride - is
// worked out there and then; what is left must be sums and products of numbers from the constant buffers, with x, y and z
// in them to the first degree. Anything else (skinning, wind, a position the vertex's number decides, a branch, a write to
// memory, which a triangle left out would leave out too) and there is no recipe: read() says why, and the mesh is drawn whole.
// A mesh drawn several times at once has a matrix more for each: which rows it reads may rest on the instance's number.
//
// evaluate() then gives, for one draw's constant buffers, one part and one instance, the matrix; planes() the screen's four
// sides in the mesh's own space; and past() which of them a box lies past.
//
// The answer must never be wrong in one direction: a run left out that would have been seen is a hole. The GPU works in
// 32-bit floats and rounds, and so do we. Beside each number of the matrix goes the sum of the magnitudes that made it, and a
// box counts as outside only when it is so by more than all that rounding could move it (kSlack of that sum).

#include <cstdint>
#include <string>
#include <vector>

namespace vertex_affine {

// The words of the stage's parameters block that decide how it reads its inputs (gcn::StageParams): the vertex elements'
// format descriptors, and for the constant buffers read by index their strides and words 3.
struct Shape {
    std::uint32_t vertex_formats[16] = {};
    std::uint32_t cb_stride[16] = {};
    std::uint32_t cb_w3[16] = {};
};

struct Recipe {
    // The vertex: x, y and z are the first three dwords, as floats, of the attribute at this location.
    int position = -1;
    // The part: `part_bits` bits from `part_shift` of dword `part_dword` of the attribute at this location, as the stage gets it
    // (gcn::VertexElement: four bytes are one dword or four); -1, one matrix for the whole draw.
    int part = -1;
    std::uint8_t part_dword = 0, part_shift = 0, part_bits = 0;
    std::uint32_t buffers = 0;  // bit k: it reads constant buffer k (TranslateResult::buffers)
    bool by_instance = false;   // which dwords it reads rests on the instance's number
    // Which words of the Shape it was made with, bit n each: another draw's recipe is the same when these are.
    std::uint32_t formats_read = 0, strides_read = 0, w3_read = 0;

    // Registers hold four floats, what stands before x, y, z and 1; a number from a constant buffer has the last alone. The
    // first five are 0, 1, x, y and z; then the constants, the loads, the steps' results.
    static constexpr std::uint32_t kZero = 0, kOne = 1, kX = 2, kFirstFree = 5, kMostRegisters = 160;
    struct Constant {
        float value;
    };
    struct Whole {  // dword at + instance x instance_step of a constant buffer, used as a whole number
        std::uint32_t buffer, at, instance_step;
    };
    struct Load {  // dword at + part x part_step + instance x instance_step + whole[a] x a_step + whole[b] x b_step of a buffer (-1: none)
        std::uint32_t buffer, at, part_step, instance_step;
        std::int32_t a, b;
        std::uint32_t a_step, b_step;
    };
    struct Step {  // register dst = (last lane of k) x a + c
        std::uint16_t dst, k, a, c;
    };
    std::vector<Constant> constants;
    std::vector<Whole> wholes;
    std::vector<Load> loads;
    std::vector<Step> steps;
    std::uint16_t out[4] = {};  // the registers of the clip position's x, y, z and w
};

// The recipe of a vertex stage's SPIR-V as the lift writes it (never DXC's module, which has other names for the same), with
// buffers[k] at bindings[k] of its descriptor set. False: there is none, and `why`.
bool read(const std::vector<std::uint32_t>& spirv, const std::vector<std::uint32_t>& bindings, const Shape& shape, Recipe& out,
          std::string* why = nullptr);

struct Buffer {  // a constant buffer's bytes from its V#'s base
    const void* bytes = nullptr;
    std::uint32_t dwords = 0;
};

struct Matrix {
    float at[4][4];   // clip x, y, z and w: what stands before x, y, z and 1
    float sum[4][4];  // the magnitudes that were added up for each
};
// `instance`: gl_InstanceIndex, the draw's first instance counted in.
// False: a buffer is missing or too short for what the recipe reads, or a number is not finite.
bool evaluate(const Recipe& r, const Buffer* buffers, std::uint32_t part, std::uint32_t instance, Matrix& out);

struct Box {
    float middle[3], half[3];
};
typedef float F4 __attribute__((vector_size(16)));
struct Planes {
    F4 nx, ny, nz, d;   // the four sides: left, right, bottom, top
    F4 ax, ay, az;      // |nx|, |ny|, |nz|
};
constexpr float kSlack = 1.0f / (1 << 18);  // 64 times what one operation rounds by
// ... which holds while no number is rounded more often than this on its way into the position: as often again by the GPU, and
// some 12 times more until a box is said to lie past a side. A stage of more steps, one after another, has no recipe.
constexpr unsigned kMostRounds = 26;
// The sides lie this much of the screen's half width (height) outside it: a card moves vertices by a part of a pixel, and
// the upscaler the picture by up to half of one, and nothing here depends on how either treats what all but touches the edge.
constexpr float kEdge = 1.0f / 256;
// `reach`: at least the largest |x|, |y| and |z| any box asked about holds. False: a number is not finite.
bool planes(const Matrix& m, const float reach[3], Planes& out);

// The sides the whole box lies past, bit 0 left, 1 right, 2 bottom, 3 top: 0, it may be seen. Triangles with vertices in
// several boxes are off the screen when there is one side that all of those lie past.
inline F4 all(float f) { return F4{f, f, f, f}; }
inline unsigned past(const Planes& p, const float middle[3], const float half[3]) {
    const F4 most = all(middle[0]) * p.nx + all(middle[1]) * p.ny + all(middle[2]) * p.nz + p.d  // the box's farthest corner in
                    + all(half[0]) * p.ax + all(half[1]) * p.ay + all(half[2]) * p.az;
    return (most[0] < 0.0f ? 1u : 0u) | (most[1] < 0.0f ? 2u : 0u) | (most[2] < 0.0f ? 4u : 0u) | (most[3] < 0.0f ? 8u : 0u);
}

}  // namespace vertex_affine
