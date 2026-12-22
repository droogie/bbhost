// host/vertex_plan.h without a GPU: a pipeline recipe recorded where draws
// pack their 8- and 16-bit vertex elements (fast-linked pipeline libraries,
// formats from the params), replayed where draws do not pack them (formats as
// constants: no libraries, BBHOST_VERTEX_FORMAT_PARAMS=0, BBHOST_VERTEX_PACK=0).
// The replayed plan, taken apart again, must be the plan such a draw makes -
// its elements and attributes byte for byte, which is all of the pipeline's
// vertex identity besides the bindings - and the vertex shader stage key of a
// packed element must differ from an unpacked one's where formats are
// constants (a stage that reads packed dwords must never serve a draw that
// gives one component a channel), while an unpacked element's key stays its
// word 3, as before the packing was keyed (no key a default run makes moves),
// and a stage reading its formats from the params keys neither.
//
// And a draw's elements as bindings (bind_vertex_elements, pack_vertex_elements):
// a draw reading two records bound from their copies in one ring must be
// planned the same wherever the ring put the copies - the plan's identity
// (its elements, bindings and attributes: the pipeline's) the one guest
// memory's layout gives it - with each element bound from a copy in its own
// record's binding and each copy on its record's low byte (vertex_copy_pad).
// The plan is also checked to move with the placement under either mistake: a
// binding taken across two records' copies, or a copy on the ring's 256-byte
// line.
#include "host/vertex_plan.h"

#include <cstdio>
#include <cstring>
#include <vector>
#include <utility>
#include <cstdint>

static int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

namespace {

// A V# word 3: data and number format, DST_SEL x y z w.
std::uint32_t word3(std::uint32_t dfmt, std::uint32_t nfmt) { return dfmt << 15 | nfmt << 12 | 4u | 5u << 3 | 6u << 6 | 7u << 9; }

struct Element {
    std::uint32_t dfmt, nfmt, packed;  // packed: what pack_vertex_input gives the element where draws pack
    VkFormat packed_format;
};
// A skinned mesh's record as the game's vertex layouts have it: a float3
// position, an 8_8_8_8 snorm normal, 16_16 float texture coordinates, 8_8_8_8
// uint bone indices and unorm weights, 16_16_16_16 snorm tangent.
const Element kMesh[] = {
    {13, 7, 0, VK_FORMAT_UNDEFINED},
    {10, 1, 8, VK_FORMAT_R32_UINT},
    {5, 7, 16, VK_FORMAT_R32_UINT},
    {10, 4, 8, VK_FORMAT_R32_UINT},
    {10, 0, 8, VK_FORMAT_R32_UINT},
    {12, 1, 16, VK_FORMAT_R32G32_UINT},
};

struct Plan {
    std::vector<gcn::VertexElement> elements;
    std::vector<VkVertexInputAttributeDescription> attributes;
};
Plan plan(bool packed) {
    Plan p;
    std::uint32_t offset = 0, vgpr = 4;
    for (std::uint32_t k = 0; k < sizeof(kMesh) / sizeof(kMesh[0]); ++k) {
        const Element& e = kMesh[k];
        gcn::VertexElement el;
        el.location = k;
        el.vdata = vgpr;
        el.count = 4;
        el.w3 = word3(e.dfmt, e.nfmt);
        el.packed = packed ? e.packed : 0;
        p.elements.push_back(el);
        p.attributes.push_back({k, 0, packed && e.packed ? e.packed_format : gpu::vertex_format(e.dfmt), offset});
        offset += gpu::vertex_format_bytes(e.dfmt);
        vgpr += 4;
    }
    return p;
}
bool same(const Plan& a, const Plan& b) {
    return a.elements.size() == b.elements.size() && a.attributes.size() == b.attributes.size() &&
           std::memcmp(a.elements.data(), b.elements.data(), a.elements.size() * sizeof(gcn::VertexElement)) == 0 &&
           std::memcmp(a.attributes.data(), b.attributes.data(), a.attributes.size() * sizeof(VkVertexInputAttributeDescription)) == 0;
}

// ---- a draw's elements as bindings ----
// render.cpp's VertexInputPlan, as far as bind_vertex_elements and pack_vertex_elements read it.
struct BindPlan {
    std::vector<gcn::VertexElement> elements;
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputAttributeDescription> attributes;
    VkBuffer buffer[16] = {};
    VkDeviceSize offset[16] = {};
    std::uint64_t va[16] = {};
    std::uint64_t bytes[16] = {};
};
// What render.cpp's vertex_plan_hash covers - the pipeline's vertex identity.
std::vector<std::uint8_t> identity(const BindPlan& p) {
    std::vector<std::uint8_t> v;
    const auto add = [&](const void* d, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(d);
        v.insert(v.end(), b, b + n);
    };
    add(p.elements.data(), p.elements.size() * sizeof(gcn::VertexElement));
    add(p.bindings.data(), p.bindings.size() * sizeof(VkVertexInputBindingDescription));
    add(p.attributes.data(), p.attributes.size() * sizeof(VkVertexInputAttributeDescription));
    return v;
}
// A vertex record: its guest address, its stride, its vertices and its elements (data format, offset in the vertex).
struct Record {
    std::uint64_t va;
    std::uint32_t stride, vertices;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> elements;
};
// A skinned mesh's two streams of one stride, the case a binding across two copies would join. The position stream:
// a float3 position, 8_8_8_8 normal, 16_16 texture coordinates, 8_8_8_8 colour, at a low byte of 0x1c. The skinning
// stream: 16_16_16_16 tangent, 8_8_8_8 bone indices and weights, at a low byte of 0x06 - two bytes off a dword, so in
// guest memory's layout none of its elements packs.
const Record kStreams[2] = {
    {0x2340001cull, 24, 900, {{13, 0}, {10, 12}, {5, 16}, {10, 20}}},
    {0x3a7c0006ull, 24, 900, {{12, 0}, {10, 8}, {10, 12}}},
};
const VkBuffer kRing = reinterpret_cast<VkBuffer>(std::uintptr_t{0x51});
const VkBuffer kImport[2] = {reinterpret_cast<VkBuffer>(std::uintptr_t{0x61}), reinterpret_cast<VkBuffer>(std::uintptr_t{0x62})};
// How a draw's records reach it.
enum Rule {
    kLayout,     // each in its own import, at its own address: guest memory's layout
    kRule,       // copied into one ring, each copy on its record's low byte and its elements its record's
    kAcross,     // the mistake: copies in one ring sharing bindings across records (no group)
    kOnLines,    // the mistake: copies on the ring's 256-byte lines
};
// The draw's plan with record r's copy at ring offset at[r] (kLayout: its address within its import), as the binder
// makes it and the draw packs it.
BindPlan plan_of(Rule rule, const std::uint64_t at[2]) {
    BindPlan p;
    gpu::PlacedElement pl[16];
    std::uint64_t ends[16];
    std::size_t n = 0;
    for (int r = 0; r < 2; ++r) {
        const Record& rec = kStreams[r];
        const VkBuffer buffer = rule == kLayout ? kImport[r] : kRing;
        const std::uint64_t base = rule == kLayout ? (rec.va & 0xffff) : at[r];
        for (const auto& [dfmt, off] : rec.elements) {
            gcn::VertexElement el;
            el.location = static_cast<std::uint32_t>(n);
            el.vdata = 4 + 4 * static_cast<std::uint32_t>(n);
            el.count = 4;
            el.w3 = word3(dfmt, 0);
            p.elements.push_back(el);
            const std::uint64_t group = rule == kLayout || rule == kAcross ? 0 : 1 + static_cast<std::uint64_t>(r);
            pl[n] = {buffer, base + off, rec.stride, gpu::vertex_format(dfmt), rec.va + off, group};
            ends[n] = rec.va + off + static_cast<std::uint64_t>(rec.vertices - 1) * rec.stride + gpu::vertex_format_bytes(dfmt);
            ++n;
        }
    }
    std::uint32_t binding_of[16];
    if (!gpu::bind_vertex_elements(p, pl, ends, n, false, binding_of)) gpu::bind_vertex_elements(p, pl, ends, n, true, binding_of);
    gpu::pack_vertex_elements(p, [](VkFormat) { return true; });
    return p;
}
// Where a ring whose next free byte is `next` puts record r's copy, by the rule (on its low byte) or on 256-byte lines.
std::uint64_t place(std::uint64_t next, int r, bool on_lines) {
    const std::uint64_t line = (next + 255) & ~std::uint64_t{255};
    return on_lines ? line : line + gpu::vertex_copy_pad(line, kStreams[r].va);
}
std::uint64_t copy_bytes(int r) { return static_cast<std::uint64_t>(kStreams[r].vertices) * kStreams[r].stride; }

}  // namespace

int main() {
    // The formats one component a channel takes and their sizes.
    CHECK(gpu::vertex_format(10) == VK_FORMAT_R8G8B8A8_UINT && gpu::vertex_format(5) == VK_FORMAT_R16G16_UINT);
    CHECK(gpu::vertex_format(12) == VK_FORMAT_R16G16B16A16_UINT && gpu::vertex_format(13) == VK_FORMAT_R32G32B32_UINT);
    CHECK(gpu::vertex_format(7) == VK_FORMAT_R32_UINT && gpu::vertex_format(0) == VK_FORMAT_UNDEFINED);
    CHECK(gpu::vertex_format_bytes(10) == 4 && gpu::vertex_format_bytes(12) == 8 && gpu::vertex_format_bytes(13) == 12);

    // The recipe recorded packed, replayed where draws do not pack: the draw's own plan.
    Plan recorded = plan(true);
    const Plan draw = plan(false);
    CHECK(!same(recorded, draw));
    CHECK(gpu::unpack_vertex_attributes(recorded.elements, recorded.attributes));
    CHECK(same(recorded, draw));
    CHECK(!gpu::unpack_vertex_attributes(recorded.elements, recorded.attributes));  // nothing left to take apart
    Plan unpacked = draw;
    CHECK(!gpu::unpack_vertex_attributes(unpacked.elements, unpacked.attributes) && same(unpacked, draw));

    // The stage key's words.
    const Plan packed = plan(true);
    for (std::size_t k = 0; k < packed.elements.size(); ++k) {
        const gcn::VertexElement& p = packed.elements[k];
        const gcn::VertexElement& u = draw.elements[k];
        // An unpacked element's word is its word 3, as before: a default run's keys do not move.
        CHECK(gpu::vertex_stage_key_word(u, false, true) == u.w3);
        CHECK(gpu::vertex_stage_key_word(u, false, false) == u.w3);
        // Constant formats: packed and unpacked stages never share a key.
        if (p.packed) CHECK(gpu::vertex_stage_key_word(p, false, true) != gpu::vertex_stage_key_word(u, false, true));
        else CHECK(gpu::vertex_stage_key_word(p, false, true) == gpu::vertex_stage_key_word(u, false, true));
        // As before the packing was keyed (BBHOST_VERTEX_KEY_PACKING=0), they did: the collision.
        CHECK(gpu::vertex_stage_key_word(p, false, false) == gpu::vertex_stage_key_word(u, false, false));
        // Formats from the params: the descriptor says how an element arrives; no word.
        CHECK(gpu::vertex_stage_key_word(p, true, true) == 0 && gpu::vertex_stage_key_word(u, true, true) == 0);
    }

    // A copy's place keeps its record's low byte wherever the ring stands.
    for (std::uint64_t at = 0; at < 1024; ++at) {
        for (std::uint64_t low = 0; low < 256; low += 5) {
            const std::uint64_t pad = gpu::vertex_copy_pad(at, 0x7f00000000ull + low);
            CHECK(pad < 256 && ((at + pad) & 255) == low);
        }
    }
    // Which served kinds lie in guest memory's layout; any other is a copy, a kind added later too.
    CHECK(gpu::vertex_served_in_layout(gpu::kServedHandle) && gpu::vertex_served_in_layout(gpu::kServedHeap));
    CHECK(gpu::vertex_served_in_layout(gpu::kServedMirror) && gpu::vertex_served_in_layout(gpu::kServedInPlace));
    for (int k : {int{gpu::kServedUnknown}, int{gpu::kServedVersion}, int{gpu::kServedWindow}, int{gpu::kServedSnapshot},
                  int{gpu::kServedStaged}, int{gpu::kServedRecorded}, int{gpu::kServedKinds}})
        CHECK(!gpu::vertex_served_in_layout(k));

    // Two records copied into one ring: the plan of guest memory's layout at every placement - back to back in either
    // order (the second within a binding's 2047 bytes of the first only where the first is short: here it is not, so
    // gaps are tried too), with gaps of every size up to past the attribute offsets' limit, from ring offsets across a
    // 256-byte line.
    const std::uint64_t none[2] = {0, 0};
    const std::vector<std::uint8_t> layout = identity(plan_of(kLayout, none));
    {
        const BindPlan lp = plan_of(kLayout, none);
        CHECK(lp.bindings.size() == 2);  // one binding a stream
        int packed = 0;
        for (const gcn::VertexElement& el : lp.elements) packed += el.packed ? 1 : 0;
        CHECK(packed == 3);  // the position stream's normal, texture coordinates and colour; none of the skinning stream's
    }
    int placements = 0, lines_differ = 0;
    std::vector<std::vector<std::uint8_t>> across_plans;  // the distinct plans a binding across the copies gave
    for (std::uint64_t start = 0; start < 512; start += 37) {
        for (int first = 0; first < 2; ++first) {
            for (std::uint64_t gap : {0, 1, 3, 100, 700, 1500, 2100, 9000}) {
                // The second copy right after the first's read range, or the first copy short: a few hundred bytes only.
                for (std::uint64_t first_bytes : {copy_bytes(first), std::uint64_t{64} + 13 * static_cast<std::uint64_t>(first)}) {
                    const int second = 1 - first;
                    std::uint64_t at[2], lines[2];
                    at[first] = place(start, first, false);
                    at[second] = place(at[first] + first_bytes + gap, second, false);
                    lines[first] = place(start, first, true);
                    lines[second] = place(lines[first] + first_bytes + gap, second, true);
                    ++placements;
                    CHECK(identity(plan_of(kRule, at)) == layout);
                    const std::vector<std::uint8_t> across = identity(plan_of(kAcross, at));
                    bool seen = false;
                    for (const std::vector<std::uint8_t>& a : across_plans) seen = seen || a == across;
                    if (!seen) across_plans.push_back(across);
                    if (identity(plan_of(kOnLines, lines)) != layout) ++lines_differ;
                }
            }
        }
    }
    // The mistakes the rule stands against are real here: a binding across the records' copies plans by the placement,
    // and copies on 256-byte lines pack the skinning stream as guest memory never does.
    CHECK(placements > 100);
    CHECK(across_plans.size() > 1);
    CHECK(lines_differ == placements);

    if (g_failures) {
        std::fprintf(stderr, "vertex_plan_test: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("vertex_plan_test ok: a recipe recorded packed, replayed where draws do not pack, is the draw's plan byte for byte; "
                "constant-format stages of packed and unpacked elements never share a key, an unpacked element's key is its word 3 "
                "as before, params-format stages key neither; two records' copies in one ring are planned as guest memory's layout "
                "plans them at %d placements (a binding across the records' copies made %zu plans of them, copies on 256-byte lines "
                "differed from it at all)\n",
                placements, across_plans.size());
    return 0;
}
