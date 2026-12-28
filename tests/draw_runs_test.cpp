// What of a draw's mesh the GPU has to be given (host/draw_runs.h).
//
// Draws of random meshes by a recipe such as the world's shaders have: a palette of parts, the first of them picked by a word
// of a constant buffer, one for the draw or one for each of its instances, and a view. The stage's recipe, the cut meshes and the homes are stood in for here, and what a home
// holds changes from draw to draw. What is left out is checked against the vertices, put on the screen here a second time from
// what the buffers hold at that moment. Then everything that must leave a draw whole, one thing at a time, and the counts.
#include "host/draw_runs.h"

#include "host/gxvk_table.h"
#include "host/home_bytes.h"
#include "host/mesh_table.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <thread>
#include <vector>

static std::atomic<int> g_failures{0};
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            if (++g_failures < 40) std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                                 \
    } while (0)

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using vertex_affine::Recipe;

// ---- what is stood in for

struct recipe_table::Stage {
    Recipe recipe;
    bool there = true;
    vertex_affine::Shape shape;
};
namespace {
thread_local const mesh_table::Draw* t_expected = nullptr;  // the draw the mesh is asked for with
thread_local const mesh_runs::Mesh* t_mesh = nullptr;
struct FakeHome {
    u64 memory = 0;
    std::vector<u32> words;
    u32 number = 2;
    bool known = true;
};
thread_local std::map<u32, FakeHome> t_homes;  // by handle
thread_local u64 t_reads = 0;
thread_local u32 t_most = home_bytes::kMost / 4;  // no more dwords than the draw's bindings have
}  // namespace
namespace recipe_table {
const Recipe* find(Stage& s, const vertex_affine::Shape& shape) {
    CHECK(!std::memcmp(&s.shape, &shape, sizeof shape));
    return s.there ? &s.recipe : nullptr;
}
}  // namespace recipe_table
namespace mesh_table {
const mesh_runs::Mesh* find(const Draw& d) {
    const Draw& e = *t_expected;
    const auto same = [](const Element& a, const Element& b) { return a.buffer == b.buffer && a.at == b.at && a.stride == b.stride; };
    CHECK(d.indices == e.indices && d.at == e.at && d.count == e.count && d.wide == e.wide && d.base == e.base);
    CHECK(same(d.position, e.position) && same(d.part, e.part) && d.field == e.field);
    return t_mesh;
}
}  // namespace mesh_table
namespace gpu {
std::uint32_t homes_read_bytes(std::uint32_t handle, std::uint64_t base, std::uint32_t dwords, std::uint32_t* to, std::uint32_t* number) {
    ++t_reads;
    const FakeHome& h = t_homes.at(handle);
    CHECK(dwords <= home_bytes::kMost / 4 && dwords <= t_most);
    if (!h.known || base < h.memory || base - h.memory >= h.words.size() * 4) return 0;
    const auto at = static_cast<std::size_t>(base - h.memory) / 4;
    const u32 n = std::min(dwords, static_cast<u32>(h.words.size() - at));
    std::memcpy(to, h.words.data() + at, n * 4);
    *number = h.number;
    return n;
}
bool homes_bytes_hold(std::uint32_t handle, std::uint32_t number) {
    const FakeHome& h = t_homes.at(handle);
    return h.known && h.number == number;
}
}  // namespace gpu

namespace {

struct Rng {
    std::mt19937 g;
    explicit Rng(u32 seed) : g(seed) {}
    u32 below(u32 n) { return static_cast<u32>(g() % n); }
    float in(float a, float b) { return a + (b - a) * static_cast<float>(g() % 65536) / 65535.0f; }
};

// ---- the stage

constexpr u32 kIndex = 0, kPalette = 2, kView = 3;             // its constant buffers
constexpr u32 kIndexAt = 5, kCamera = 3, kProjection = 8;      // dwords of them
constexpr u32 kViewDwords = kProjection + 16;

// clip = projection x (palette[index + part] x (x, y, z, 1) - camera), the index `apart` dwords on for each instance
Recipe recipe_of(bool parts, u32 apart) {
    Recipe r;
    r.position = 0;
    if (parts) {
        r.part = 1;
        r.part_dword = 0;
        r.part_shift = 24;
        r.part_bits = 8;
    }
    r.buffers = 1u << kIndex | 1u << kPalette | 1u << kView;
    r.constants.push_back({-1.0f});
    r.wholes.push_back({kIndex, kIndexAt, apart});
    r.by_instance = apart != 0;
    const auto load = [&](u32 buffer, u32 at, bool part) {
        r.loads.push_back({buffer, at, part && parts ? 12u : 0u, 0, part ? 0 : -1, -1, part ? 12u : 0u, 0});
        return static_cast<std::uint16_t>(Recipe::kFirstFree + r.constants.size() + r.loads.size() - 1);
    };
    std::uint16_t row[3][4], camera[3], projection[4][4];
    for (u32 i = 0; i < 3; ++i)
        for (u32 j = 0; j < 4; ++j) row[i][j] = load(kPalette, i * 4 + j, true);
    for (u32 i = 0; i < 3; ++i) camera[i] = load(kView, kCamera + i, false);
    for (u32 i = 0; i < 4; ++i)
        for (u32 j = 0; j < 4; ++j) projection[i][j] = load(kView, kProjection + i * 4 + j, false);
    const auto step = [&](u32 k, u32 a, u32 c) {
        const auto dst = static_cast<std::uint16_t>(Recipe::kFirstFree + r.constants.size() + r.loads.size() + r.steps.size());
        r.steps.push_back({dst, static_cast<std::uint16_t>(k), static_cast<std::uint16_t>(a), static_cast<std::uint16_t>(c)});
        return dst;
    };
    std::uint16_t world[3];
    for (u32 i = 0; i < 3; ++i) {
        std::uint16_t v = step(row[i][3], Recipe::kOne, Recipe::kZero);
        for (u32 j = 0; j < 3; ++j) v = step(row[i][j], Recipe::kX + j, v);
        world[i] = step(Recipe::kFirstFree, camera[i], v);
    }
    for (u32 i = 0; i < 4; ++i) {
        std::uint16_t v = step(projection[i][3], Recipe::kOne, Recipe::kZero);
        for (u32 j = 0; j < 3; ++j) v = step(projection[i][j], world[j], v);
        r.out[i] = v;
    }
    return r;
}

// ---- a mesh in buffers

struct Mesh {
    gxvk::BufferEntry indices_entry, vertices_entry, parts_entry;
    std::vector<std::uint8_t> indices, vertices, names;  // the entries' bytes
    draw_runs::Element elements[draw_runs::kMostElements];
    mesh_table::Draw expected;
    mesh_runs::Mesh cut;
    u32 parts = 1, count = 0;
    bool named = false;
    std::uint8_t name[8] = {};  // the numbers its parts go by, in the order they come
    u32 instances = 1, step = 0;  // how often it is drawn at once; from one's index to the next one's (0: all have the same)
};
struct Vertex {
    float at[3];
    u32 part;
};
Vertex vertex_of(const Mesh& m, u32 i) {
    const mesh_table::Draw& e = m.expected;
    u32 v = 0;
    std::memcpy(&v, m.indices.data() + e.at + std::size_t{i} * (e.wide ? 4 : 2), e.wide ? 4 : 2);
    v += static_cast<u32>(e.base);
    Vertex r;
    std::memcpy(r.at, m.vertices.data() + e.position.at + std::size_t{v} * e.position.stride, 12);
    r.part = m.named ? m.names[e.part.at + std::size_t{v} * e.part.stride + 3] : 0;
    return r;
}
void build(Rng& g, Mesh& m, u32 triangles) {
    m.named = g.below(4) != 0;
    m.parts = m.named ? 1 + g.below(5) : 1;
    for (std::uint8_t k = 0; k < 8 && m.named; ++k) m.name[k] = k;
    std::shuffle(m.name, m.name + 8, g.g);
    m.count = triangles * 3;
    m.instances = g.below(2) ? 1 : 2 + g.below(5);
    m.step = g.below(4) ? 1 + g.below(4) : 0;
    const u32 across = 24 + g.below(60), vertices = across * (triangles / across / 2 + 2) + 64;
    const u32 lead = g.below(40);  // vertices before the mesh's own
    mesh_table::Draw& e = m.expected;
    e.indices = &m.indices_entry;
    e.wide = vertices > 60000 || g.below(2);
    e.at = 4 * g.below(50);
    e.count = m.count;
    e.base = static_cast<std::int32_t>(g.below(lead + 1));
    e.position = {&m.vertices_entry, 4 * g.below(9), 12 + 4 * g.below(6)};
    m.elements[0] = {e.position.buffer, e.position.at, e.position.stride, static_cast<std::uint8_t>(13 + (e.position.stride >= 16 ? g.below(2) : 0)), false};
    m.elements[1] = {};
    if (m.named) {
        e.part = {&m.parts_entry, 4 * g.below(9), 4 + 4 * g.below(6)};
        m.elements[1] = {e.part.buffer, e.part.at, e.part.stride, 10, true};  // four bytes in one dword, the last the part
        e.field = {3, 1, 0, 8};
    }
    const std::size_t room = lead + vertices + 1;
    m.vertices.assign(e.position.at + room * e.position.stride + 16, 0);
    m.names.assign(e.part.at + room * std::max<std::size_t>(e.part.stride, 1) + 16, 0);
    for (u32 v = 0; v < room; ++v) {
        const float p[3] = {static_cast<float>(v % across) + g.in(-0.2f, 0.2f), static_cast<float>(v / across) + g.in(-0.2f, 0.2f), g.in(-0.5f, 0.5f)};
        std::memcpy(m.vertices.data() + e.position.at + std::size_t{v} * e.position.stride, p, 12);
        if (m.named) m.names[e.part.at + std::size_t{v} * e.part.stride + 3] = m.name[v * m.parts / room];
    }
    m.indices.assign(e.at + std::size_t{m.count} * (e.wide ? 4 : 2) + 16, 0xff);
    for (u32 t = 0; t < triangles; ++t) {
        const u32 q = t / 2 % (vertices - across - 2) + lead - static_cast<u32>(e.base);
        const u32 corner[3] = {t & 1 ? q + 1 : q, t & 1 ? q + across : q + 1, t & 1 ? q + across + 1 : q + across};
        for (u32 k = 0; k < 3; ++k) std::memcpy(m.indices.data() + e.at + std::size_t{t * 3 + k} * (e.wide ? 4 : 2), &corner[k], e.wide ? 4 : 2);
    }
    mesh_runs::Source s;
    s.indices = m.indices.data() + e.at;
    s.count = m.count;
    s.wide = e.wide;
    s.base = e.base;
    s.position = m.vertices.data() + e.position.at;
    s.position_bytes = m.vertices.size() - e.position.at;
    s.position_stride = e.position.stride;
    if (m.named) {
        s.part = m.names.data() + e.part.at;
        s.part_bytes = m.names.size() - e.part.at;
        s.part_stride = e.part.stride;
        s.field = e.field;
    }
    const char* const why = mesh_runs::make(s, m.cut);
    CHECK(!why);
}

// ---- its constants

struct Constants {
    std::vector<u32> bytes[4];  // by buffer, as the draw would read them
};
// Another view, another palette.
void place(Rng& g, const Mesh& m, Constants& c) {
    const u32 parts = m.named ? 8 : 1;
    c.bytes[kIndex].assign(kIndexAt + (m.instances - 1) * m.step + 1 + g.below(4), 0);
    u32 lead = 0;
    for (u32 i = 0; i < m.instances; ++i) {
        const u32 from = g.below(3) + (m.step ? i * parts : 0);
        c.bytes[kIndex][kIndexAt + i * m.step] = from;
        lead = std::max(lead, from);
    }
    const auto put = [](std::vector<u32>& to, std::size_t at, float f) { std::memcpy(&to[at], &f, 4); };
    c.bytes[kPalette].assign((lead + parts) * 12 + g.below(8), 0);
    for (u32 k = 0; k < lead + parts; ++k) {
        const float a = g.in(-3.1f, 3.1f), s = std::sin(a), n = std::cos(a);
        const float row[12] = {n, 0, s, g.in(-40, 40), 0, 1, 0, g.in(-20, 20), -s, 0, n, g.in(-40, 40)};
        for (u32 j = 0; j < 12; ++j) put(c.bytes[kPalette], k * 12 + j, row[j]);
    }
    c.bytes[kView].assign(kViewDwords + g.below(8), 0);
    for (u32 i = 0; i < 3; ++i) put(c.bytes[kView], kCamera + i, g.in(-30, 30));
    const float a = g.in(-3.1f, 3.1f), s = std::sin(a), n = std::cos(a), wide = g.in(0.6f, 1.8f), high = g.in(0.8f, 2.0f);
    const float projection[16] = {n * wide, 0, s * wide, g.in(-0.01f, 0.01f), 0, high, 0, 0, -s * 0.99f, 0, n * 0.99f, -0.1f, -s, 0, n, 0};
    for (u32 j = 0; j < 16; ++j) put(c.bytes[kView], kProjection + j, projection[j]);
}
// Where a vertex goes, its index at that dword.
void clip_of(const Constants& c, const Vertex& v, u32 index_at, double clip[4]) {
    const auto f = [&](u32 buffer, std::size_t at) {
        float r;
        std::memcpy(&r, &c.bytes[buffer].at(at), 4);
        return static_cast<double>(r);
    };
    const std::size_t row = (std::size_t{c.bytes[kIndex][index_at]} + v.part) * 12;
    double world[3];
    for (u32 i = 0; i < 3; ++i) {
        world[i] = f(kPalette, row + i * 4 + 3) - f(kView, kCamera + i);
        for (u32 j = 0; j < 3; ++j) world[i] += f(kPalette, row + i * 4 + j) * static_cast<double>(v.at[j]);
    }
    for (u32 i = 0; i < 4; ++i) {
        clip[i] = f(kView, kProjection + i * 4 + 3);
        for (u32 j = 0; j < 3; ++j) clip[i] += f(kView, kProjection + i * 4 + j) * world[j];
    }
}
// The sides of the screen it lies past, each as far out as the draw's planes have it (vertex_affine::kEdge). What is on the screen
// has a w above 0 and lies inside all four, so a triangle with its three corners past one of them is not on it - also with a
// corner behind the eye, for which the margin counts the other way round: there it need not be past the screen's own side.
unsigned past(const Constants& c, const Vertex& v, u32 index_at) {
    double clip[4];
    clip_of(c, v, index_at, clip);
    clip[3] *= 1 + 1.0 / 256;
    return (clip[0] < -clip[3] ? 1u : 0u) | (clip[0] > clip[3] ? 2u : 0u) | (clip[1] < -clip[3] ? 4u : 0u) | (clip[1] > clip[3] ? 8u : 0u);
}
// Whether every triangle that `ranges` leave out lies past a side; how many those are. The ranges come as one draw of them all
// would: instance by instance, each one's in the order of the list, and never two that could be one.
bool all_out(const Mesh& m, const Constants& c, const std::vector<mesh_runs::Range>& ranges, u32* left_out) {
    const u32 triangles = m.count / 3;
    std::vector<bool> kept(std::size_t{triangles} * m.instances);
    const mesh_runs::Range* last = nullptr;
    for (const mesh_runs::Range& r : ranges) {
        CHECK(r.base == m.expected.base && r.count && !(r.first % 3) && !(r.count % 3) && r.first + r.count <= m.count && r.instance < m.instances);
        CHECK(!last || r.instance > last->instance || (r.instance == last->instance && r.first > last->first + last->count));
        last = &r;
        for (u32 t = r.first / 3; t < (r.first + r.count) / 3 && r.instance < m.instances; ++t) kept[std::size_t{triangles} * r.instance + t] = true;
    }
    bool good = true;
    *left_out = 0;
    for (u32 i = 0; i < m.instances; ++i) {
        for (u32 t = 0; t < triangles; ++t) {
            if (kept[std::size_t{triangles} * i + t]) continue;
            ++*left_out;
            unsigned sides = 15;
            for (u32 k = 0; k < 3; ++k) sides &= past(c, vertex_of(m, t * 3 + k), kIndexAt + i * m.step);
            good = good && sides;
        }
    }
    return good;
}

// ---- a draw of it

struct Setup {
    recipe_table::Stage stage;
    draw_runs::Source sources[draw_runs::kMostBuffers];
    draw_runs::Draw draw;
    Constants now;
    u32 homes = 0;
};
void name(Setup& s, Mesh& m) {
    s.stage.recipe = recipe_of(m.named, m.step);
    s.draw = {&s.stage, &s.stage.shape, s.sources, m.elements, &m.indices_entry, m.expected.at, m.count, m.expected.wide, m.expected.base, m.instances};
    t_expected = &m.expected;
    t_mesh = &m.cut;
}
// Each constant buffer in memory of its own or somewhere in a home, one of four a buffer; the first now and then a null one.
void put_constants(Rng& g, Setup& s, Constants& kept) {
    kept = s.now;  // (the memory they lie in)
    s.homes = 0;
    t_most = 0;
    for (const u32 k : {kIndex, kPalette, kView}) {
        std::vector<u32>& bytes = kept.bytes[k];
        draw_runs::Source& to = s.sources[k];
        to = {draw_runs::Source::kMemory, static_cast<u32>(bytes.size() * 4), 0, reinterpret_cast<std::uintptr_t>(bytes.data())};
        if (k == kIndex && !g.below(3)) {
            to = {draw_runs::Source::kZero, static_cast<u32>(bytes.size() * 4), 0, 0};
            s.now.bytes[k].assign(bytes.size(), 0);
        } else if (g.below(4)) {
            const u32 handle = 0x100 * (k + 1) + g.below(4), lead = 4 * g.below(3);
            FakeHome& h = t_homes[handle];
            h.memory = 0x100000ull * handle;
            std::vector<u32> words(lead + bytes.size(), 0x7fc00000);
            std::copy(bytes.begin(), bytes.end(), words.begin() + lead);
            if (h.words != words) h.number += 2;
            h.words = words;
            h.known = true;
            to = {draw_runs::Source::kHome, static_cast<u32>(bytes.size() * 4), handle, h.memory + lead * 4};
            t_most = std::max(t_most, static_cast<u32>(bytes.size()));
            ++s.homes;
        }
    }
}

struct Sums {
    u64 asked = 0, triangles = 0, cut = 0, nothing = 0, left_out = 0, ranges = 0, all = 0;
    u64 several = 0, apart = 0;  // cut draws of more than one instance; those whose instances kept different parts
    u64 walls = 0, wall_ranges = 0, wall_triangles = 0;  // draws with walls, and what they have
    u64 surely = 0, surely_not = 0;                      // runs well over what it takes to be one, and well under
};
// Its walls, against what its triangles fill of the screen, one by one, with each instance's own constants.
void walls(const Mesh& m, const Setup& s, const draw_runs::Cut& out, bool some, Sums& n) {
    if (!(s.draw.wall > 0)) {
        CHECK(out.front.empty());
        return;
    }
    const u32 runs = (m.count / 3 + mesh_runs::kRun - 1) / mesh_runs::kRun;
    const auto marked = [&](const std::vector<mesh_runs::Range>& ranges, u32 more) {
        std::vector<bool> is(std::size_t{runs} * m.instances);
        const mesh_runs::Range* last = nullptr;
        for (const mesh_runs::Range& r : ranges) {
            CHECK(r.base == m.expected.base && r.count && r.first % (3 * mesh_runs::kRun) == 0 && r.first + r.count <= m.count && r.instance < m.instances);
            CHECK(!last || r.instance > last->instance || (r.instance == last->instance && r.first >= last->first + last->count + more));
            last = &r;
            for (u32 k = r.first; k < r.first + r.count; k += 3 * mesh_runs::kRun) is[std::size_t{runs} * r.instance + k / (3 * mesh_runs::kRun)] = true;
        }
        return is;
    };
    const std::vector<bool> kept = marked(out.ranges, 1), wall = marked(out.front, 1);
    n.walls += !out.front.empty();
    n.wall_ranges += out.front.size();
    for (const mesh_runs::Range& r : out.front) n.wall_triangles += r.count / 3;
    for (u32 i = 0; i < m.instances; ++i) {
        for (u32 run = 0; run < runs; ++run) {
            const std::size_t at = std::size_t{runs} * i + run;
            CHECK(!wall[at] || !some || kept[at]);  // (one that is left out hides nothing)
            if (some && !kept[at]) continue;
            const u32 first = run * 3 * mesh_runs::kRun, end = std::min(m.count, first + 3 * mesh_runs::kRun);
            struct Part {
                double sum = 0, low[3] = {1e30, 1e30, 1e30}, high[3] = {-1e30, -1e30, -1e30};
            };
            std::map<u32, Part> parts;
            for (u32 k = first; k < end; k += 3) {
                double c[3][4];
                Vertex v[3];
                for (u32 j = 0; j < 3; ++j) {
                    v[j] = vertex_of(m, k + j);
                    clip_of(s.now, v[j], kIndexAt + i * m.step, c[j]);
                    Part& p = parts[v[j].part];
                    for (int a = 0; a < 3; ++a) p.low[a] = std::min<double>(p.low[a], v[j].at[a]), p.high[a] = std::max<double>(p.high[a], v[j].at[a]);
                }
                if (v[0].part != v[1].part || v[0].part != v[2].part) continue;
                // -1/2 of the sum of x y' - x' y over its sides, in pixels, times its three w's.
                parts[v[0].part].sum -= double{s.draw.screen.width} * s.draw.screen.height / 8 *
                                        (c[0][0] * (c[1][1] * c[2][3] - c[2][1] * c[1][3]) - c[1][0] * (c[0][1] * c[2][3] - c[2][1] * c[0][3]) +
                                         c[2][0] * (c[0][1] * c[1][3] - c[1][1] * c[0][3]));
            }
            // Each part's as large as if it all stood in the middle of the part's box, no nearer than half of what the box reaches over.
            double filled = 0;
            for (const auto& [part, p] : parts) {
                Vertex v = {{}, part};
                double c[4], w = 0, reach = 0;
                for (int a = 0; a < 3; ++a) v.at[a] = static_cast<float>((p.low[a] + p.high[a]) / 2);
                clip_of(s.now, v, kIndexAt + i * m.step, c);
                w = c[3];
                for (int a = 0; a < 3; ++a) {
                    Vertex far = v;
                    far.at[a] = static_cast<float>(p.high[a]);
                    clip_of(s.now, far, kIndexAt + i * m.step, c);
                    reach += std::fabs(c[3] - w);
                }
                w = std::max(w, reach);
                if (p.sum > 0 ? s.draw.screen.positive : s.draw.screen.negative) filled += std::fabs(p.sum) / (w * w * w);
            }
            const double wanted = double{s.draw.wall} * ((end - first) / 3);
            const bool surely = filled > wanted * 1.01, surely_not = filled < wanted * 0.99;
            CHECK(!surely || wall[at]);
            CHECK(!surely_not || !wall[at]);
            n.surely += surely;
            n.surely_not += surely_not;
        }
    }
}
void one(const Mesh& m, Setup& s, Sums& n) {
    draw_runs::Cut out;
    out.ranges.push_back({7, 7, 7});
    out.front.push_back({7, 7, 7, 7});
    out.homes = 77;
    const bool some = draw_runs::cut(s.draw, out);
    walls(m, s, out, some, n);
    ++n.asked;
    n.triangles += u64{m.count / 3} * m.instances;
    if (!some) {
        CHECK(out.ranges.empty() && !out.homes);
        ++n.all;
        return;
    }
    u32 left = 0;
    CHECK(all_out(m, s.now, out.ranges, &left));
    CHECK(left);
    ++(out.ranges.empty() ? n.nothing : n.cut);
    n.left_out += left;
    n.ranges += out.ranges.size();
    if (m.instances > 1 && !out.ranges.empty()) {
        ++n.several;
        bool differ = false;
        for (const mesh_runs::Range& r : out.ranges) {
            const auto same = [&](const mesh_runs::Range& o) { return o.first == r.first && o.count == r.count; };
            differ = differ || std::count_if(out.ranges.begin(), out.ranges.end(), same) != m.instances;
        }
        CHECK(m.step || !differ);
        n.apart += differ;
    }
    CHECK(out.homes == s.homes);
    for (u32 k = 0, at = 0; k < draw_runs::kMostBuffers && at < out.homes; ++k) {
        if (s.sources[k].kind != draw_runs::Source::kHome) continue;
        CHECK(out.home[at].handle == s.sources[k].home && out.home[at].number == t_homes.at(s.sources[k].home).number);
        ++at;
    }
}

Sums many(u32 seed, int rounds) {
    Rng g(seed);
    Sums n;
    auto m = std::make_unique<Mesh>();
    Setup s;
    Constants kept;
    t_reads = 0;
    u64 homes = 0;
    for (int round = 0; round < rounds; ++round) {
        if (round % 10 == 0) {
            m = std::make_unique<Mesh>();
            build(g, *m, 300 + g.below(4000));
        }
        name(s, *m);
        if (g.below(4)) {
            s.draw.wall = std::exp(g.in(-2, 5));
            s.draw.screen.width = g.in(640, 3840) * (g.below(4) ? 1.0f : -1.0f);
            s.draw.screen.height = g.in(480, 2160) * (g.below(2) ? 1.0f : -1.0f);
            const u32 sides = g.below(5);
            s.draw.screen.positive = sides != 1;
            s.draw.screen.negative = sides != 2;
        }
        if (g.below(3) || round % 10 == 0) place(g, *m, s.now);
        put_constants(g, s, kept);
        homes += s.homes;
        one(*m, s, n);
        // The same again: nothing is read twice. Then with one word of one home moved.
        const u64 reads = t_reads;
        one(*m, s, n);
        CHECK(t_reads == reads);
        homes += 2 * s.homes;
        if (s.sources[kView].kind == draw_runs::Source::kHome) {
            FakeHome& h = t_homes.at(s.sources[kView].home);
            const std::size_t at = (s.sources[kView].base - h.memory) / 4 + kCamera + g.below(3);
            const float f = g.in(-60, 60);
            std::memcpy(&h.words[at], &f, 4);
            std::memcpy(&s.now.bytes[kView][at - (s.sources[kView].base - h.memory) / 4], &f, 4);
            h.number += 2;
        }
        one(*m, s, n);
    }
    CHECK(t_reads < homes);
    return n;
}

// ---- drawn whole

template <class F> void expect(std::uint64_t draw_runs::Counts::*why, const Setup& s, F change) {
    Setup x = s;
    x.draw.stage = &x.stage;
    x.draw.shape = &x.stage.shape;
    x.draw.constants = x.sources;
    draw_runs::Element elements[draw_runs::kMostElements];
    std::copy(s.draw.elements, s.draw.elements + draw_runs::kMostElements, elements);
    x.draw.elements = elements;
    change(x, elements);
    const draw_runs::Counts before = draw_runs::counts();
    draw_runs::Cut out;
    out.ranges.push_back({7, 7, 7});
    out.front.push_back({7, 7, 7, 7});
    out.homes = 77;
    x.draw.wall = 1e-9f;  // (all that can be told of it would be wall)
    x.draw.screen.width = 1280, x.draw.screen.height = 800;
    x.draw.screen.positive = x.draw.screen.negative = true;
    CHECK(!draw_runs::cut(x.draw, out) && out.ranges.empty() && out.front.empty() && !out.homes);
    const draw_runs::Counts after = draw_runs::counts();
    u64 others = 0;
    for (const auto k : {&draw_runs::Counts::cut, &draw_runs::Counts::nothing, &draw_runs::Counts::all, &draw_runs::Counts::recipe,
                         &draw_runs::Counts::elsewhere, &draw_runs::Counts::elements, &draw_runs::Counts::mesh, &draw_runs::Counts::home,
                         &draw_runs::Counts::numbers})
        if (k != why) others += after.*k - before.*k;
    CHECK(after.*why == before.*why + 1 && !others && after.asked == before.asked + 1 && after.left_out == before.left_out &&
          after.ranges == before.ranges && after.walls == before.walls && after.wall_ranges == before.wall_ranges && after.wall_triangles == before.wall_triangles);
    // (Its triangles among those without a recipe, or among the others that could not be told.)
    const u64 triangles = u64{x.draw.count / 3} * x.draw.instances, unread = why == &draw_runs::Counts::recipe ? triangles : 0;
    CHECK(after.triangles == before.triangles + triangles && after.unread == before.unread + unread &&
          after.untold == before.untold + (triangles - unread));
}

// What is remembered of a home is the bytes at one place of one home: here two views in one, and in two homes that go by the
// same memory and the same number (the second its successor).
void memo(Rng& g, const Mesh& m, const Setup& from) {
    using draw_runs::Source;
    Constants at[2] = {from.now, from.now};
    draw_runs::Cut out[2], now;
    Setup s = from;
    s.draw.stage = &s.stage;
    s.draw.shape = &s.stage.shape;
    s.draw.constants = s.sources;
    const auto differ = [&] {
        return out[0].ranges.size() != out[1].ranges.size() || std::memcmp(out[0].ranges.data(), out[1].ranges.data(), out[0].ranges.size() * sizeof(mesh_runs::Range));
    };
    do {  // two views that see different parts of it
        for (int k = 0; k < 2; ++k) {
            Constants other;
            place(g, m, other);
            at[k].bytes[kView] = other.bytes[kView];
            at[k].bytes[kView].resize(kViewDwords);
            s.sources[kView] = {Source::kMemory, kViewDwords * 4, 0, reinterpret_cast<std::uintptr_t>(at[k].bytes[kView].data())};
            draw_runs::cut(s.draw, out[k]);
        }
    } while (out[0].ranges.empty() || out[1].ranges.empty() || !differ());
    t_most = 4 * kViewDwords;
    for (const u32 apart : {1u, 2u, 4u}) {
        // (their handles share the memo's place, or not)
        FakeHome &one = t_homes[0x5000], &two = t_homes[0x5000 + apart];
        one.memory = two.memory = 0x7000000;
        one.words = at[0].bytes[kView];
        one.words.insert(one.words.end(), at[1].bytes[kView].begin(), at[1].bytes[kView].end());
        two.words = at[1].bytes[kView];
        two.number = one.number;
        const auto draws = [&](u32 home, u64 lead, u32 bytes, int as) {
            s.sources[kView] = {Source::kHome, bytes, home, 0x7000000 + lead * 4};
            const bool some = draw_runs::cut(s.draw, now);
            if (as < 0) CHECK(!some);
            else CHECK(some && now.ranges.size() == out[as].ranges.size() && !std::memcmp(now.ranges.data(), out[as].ranges.data(), now.ranges.size() * sizeof(mesh_runs::Range)));
        };
        draws(0x5000, 0, kViewDwords * 4, 0);
        draws(0x5000, kViewDwords, kViewDwords * 4, 1);
        draws(0x5000, 0, kViewDwords * 4, 0);
        draws(0x5000 + apart, 0, kViewDwords * 4, 1);
        draws(0x5000, 0, kViewDwords * 4 - 4, -1);
        draws(0x5000, 0, kViewDwords * 4, 0);
        draws(0x5000, 0, kViewDwords * 4 - 4, -1);
    }
    // A binding, and a home, of more than is ever kept of one.
    FakeHome& big = t_homes[0x6000];
    big.memory = 0x8000000;
    big.words.assign(3000, 0);
    std::copy(at[0].bytes[kView].begin(), at[0].bytes[kView].end(), big.words.begin());
    s.sources[kView] = {Source::kHome, 12000, 0x6000, big.memory};
    t_most = 3000;
    CHECK(draw_runs::cut(s.draw, now) && now.ranges.size() == out[0].ranges.size());
}

void whole() {
    using draw_runs::Counts;
    using draw_runs::Source;
    Rng g(3);
    auto m = std::make_unique<Mesh>();
    while (!m->named || m->instances < 3 || !m->step) {
        m = std::make_unique<Mesh>();
        build(g, *m, 2000);
    }
    const u32 last_index = kIndexAt + (m->instances - 1) * m->step;
    // All three from homes, a view that sees part of it.
    Setup s;
    Constants kept;
    draw_runs::Cut out;
    name(s, *m);
    do {
        place(g, *m, s.now);
        put_constants(g, s, kept);
    } while (s.homes != 3 || !draw_runs::cut(s.draw, out) || out.ranges.empty());
    using E = draw_runs::Element;
    expect(&Counts::recipe, s, [](Setup& x, E*) { x.stage.there = false; });
    for (const u32 k : {kIndex, kPalette, kView}) expect(&Counts::elsewhere, s, [&](Setup& x, E*) { x.sources[k].kind = Source::kUnknown; });
    // (one the stage does not read is no matter)
    {
        Setup x = s;
        x.draw = s.draw;
        x.draw.constants = x.sources;
        x.sources[1].kind = Source::kUnknown;
        CHECK(draw_runs::cut(x.draw, out));
    }
    expect(&Counts::elements, s, [](Setup&, E* e) { e[0].buffer = nullptr; });
    expect(&Counts::elements, s, [](Setup&, E* e) { e[1].buffer = nullptr; });
    expect(&Counts::elements, s, [](Setup&, E* e) { e[0].dfmt = 12; });
    // (a part of 10 or 11 bits, or past the element's end)
    for (const std::uint8_t dfmt : {0, 3, 6, 7, 8, 9, 15}) expect(&Counts::elements, s, [&](Setup&, E* e) { e[1].dfmt = dfmt; });
    expect(&Counts::elements, s, [](Setup& x, E*) { x.stage.recipe.part_dword = 1; });
    expect(&Counts::elements, s, [](Setup& x, E*) { x.stage.recipe.position = 16; });
    expect(&Counts::elements, s, [](Setup& x, E*) { x.stage.recipe.part = 17; });
    t_mesh = nullptr;
    expect(&Counts::mesh, s, [](Setup&, E*) {});
    t_mesh = &m->cut;
    for (const u32 k : {kIndex, kPalette, kView}) {
        FakeHome& h = t_homes.at(s.sources[k].home);
        h.known = false;
        expect(&Counts::home, s, [](Setup&, E*) {});
        h.known = true;
        CHECK(draw_runs::cut(s.draw, out) && out.homes == 3);
        // Shorter than what the recipe reads: the binding (all of it known from the draw before), and the home. (Of the
        // instances' indices only the last is missing: what was found out for the others goes too.)
        expect(&Counts::numbers, s, [&](Setup& x, E*) { x.sources[k].bytes = k == kIndex ? last_index * 4 : k == kView ? (kViewDwords - 1) * 4 : 44; });
        const std::vector<u32> words = h.words;
        h.words.resize((s.sources[k].base - h.memory) / 4 + (k == kIndex ? last_index : k == kView ? kViewDwords - 1 : 11));
        h.number += 2;
        expect(&Counts::numbers, s, [](Setup&, E*) {});
        h.words = words;
        h.number += 2;
    }
    memo(g, *m, s);
    expect(&Counts::numbers, s, [&](Setup& x, E*) {
        x.sources[kPalette] = {Source::kMemory, 44, 0, reinterpret_cast<std::uintptr_t>(s.now.bytes[kPalette].data())};
    });
    expect(&Counts::numbers, s, [&](Setup& x, E*) {
        x.sources[kView] = {Source::kMemory, kViewDwords * 4 - 4, 0, reinterpret_cast<std::uintptr_t>(s.now.bytes[kView].data())};
    });
    {
        const std::vector<u32> far(last_index + 1, 100);  // (the hundredth part of a palette that is null)
        expect(&Counts::numbers, s, [&](Setup& x, E*) {
            x.sources[kIndex] = {Source::kMemory, (last_index + 1) * 4, 0, reinterpret_cast<std::uintptr_t>(far.data())};
            x.sources[kPalette] = {Source::kZero, 1 << 20, 0, 0};
        });
        const float reach = m->cut.reach[1];
        m->cut.reach[1] = 1e31f;  // (a mesh so large that no side can be told)
        expect(&Counts::numbers, s, [](Setup&, E*) {});
        m->cut.reach[1] = reach;
    }
    CHECK(draw_runs::cut(s.draw, out));
    // No numbers at all: a matrix of zeros puts everything in the middle of nothing, and no side is past.
    for (const u32 k : {kPalette, kView}) {
        Setup x = s;
        x.draw = s.draw;
        x.draw.constants = x.sources;
        x.sources[k].kind = Source::kZero;
        x.sources[k].bytes = 1 << 20;
        const u64 all = draw_runs::counts().all;
        if (k == kView) CHECK(!draw_runs::cut(x.draw, out) && draw_runs::counts().all == all + 1);
        else draw_runs::cut(x.draw, out);
    }
    // More homes than a draw may rest on: the stage reads five more buffers, each from one.
    expect(&Counts::home, s, [&](Setup& x, E*) {
        for (u32 k = 4; k < 9; ++k) {
            x.stage.recipe.buffers |= 1u << k;
            x.sources[k] = s.sources[kView];
        }
    });
}

// A mesh in more pieces than one call takes, its instances' counted together: every other run far to the left.
void pieces() {
    for (const auto& [runs, instances] : {std::pair{2048u, 1u}, {2050u, 1u}, {1024u, 2u}, {1026u, 2u}, {512u, 4u}, {514u, 4u}}) {
        auto m = std::make_unique<Mesh>();
        m->instances = instances;
        m->count = runs * mesh_runs::kRun * 3;
        mesh_table::Draw& e = m->expected;
        e.indices = &m->indices_entry;
        e.count = m->count;
        e.wide = true;
        e.position = {&m->vertices_entry, 0, 12};
        m->elements[0] = {e.position.buffer, 0, 12, 13, false};
        const float at[6][3] = {{0, 0, 5}, {0.1f, 0, 5}, {0, 0.1f, 5}, {-90, 0, 5}, {-90.1f, 0, 5}, {-90, 0.1f, 5}};
        m->vertices.resize(sizeof at);
        std::memcpy(m->vertices.data(), at, sizeof at);
        m->indices.resize(std::size_t{m->count} * 4);
        for (u32 i = 0; i < m->count; ++i) {
            const u32 v = i / 3 / mesh_runs::kRun % 2 * 3 + i % 3;
            std::memcpy(&m->indices[std::size_t{i} * 4], &v, 4);
        }
        mesh_runs::Source from;
        from.indices = m->indices.data();
        from.count = m->count;
        from.wide = true;
        from.position = m->vertices.data();
        from.position_bytes = m->vertices.size();
        from.position_stride = 12;
        CHECK(!mesh_runs::make(from, m->cut));
        Setup s;
        name(s, *m);
        s.now.bytes[kIndex].assign(kIndexAt + 1, 0);
        const float palette[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0}, view[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, -0.1f, 0, 0, 1, 0};
        s.now.bytes[kPalette].resize(12);
        std::memcpy(s.now.bytes[kPalette].data(), palette, sizeof palette);
        s.now.bytes[kView].assign(kViewDwords, 0);
        std::memcpy(&s.now.bytes[kView][kProjection], view, sizeof view);
        for (const u32 k : {kIndex, kPalette, kView})
            s.sources[k] = {draw_runs::Source::kMemory, static_cast<u32>(s.now.bytes[k].size() * 4), 0, reinterpret_cast<std::uintptr_t>(s.now.bytes[k].data())};
        s.draw.wall = 4;
        s.draw.screen.width = 1280, s.draw.screen.height = 800;
        s.draw.screen.positive = s.draw.screen.negative = true;
        draw_runs::Cut out;
        const bool some = draw_runs::cut(s.draw, out);
        CHECK(some == (runs * instances == 2048) && out.ranges.size() == (some ? 1024u : 0u));
        CHECK(out.front.size() == out.ranges.size() && !std::memcmp(out.front.data(), out.ranges.data(), out.ranges.size() * sizeof(mesh_runs::Range)));
        for (std::size_t k = 0; k < out.ranges.size(); ++k) CHECK(out.ranges[k].instance == k / (runs / 2) && out.ranges[k].first == k % (runs / 2) * 6 * mesh_runs::kRun);
    }
}

// Who cuts the meshes: the switch on any device, and without it an integrated GPU, and a graphics card while it is the limit.
void modes() {
    using draw_runs::mode_for;
    for (const bool integrated : {false, true}) {
        const bool card = !integrated;
        CHECK(mode_for("0", integrated, card) == 0 && mode_for("0", false, false) == 0);
        CHECK(mode_for("1", integrated, card) == 1 && mode_for("1", false, false) == 1);
        CHECK(mode_for("2", integrated, card) == 2 && mode_for("2", false, false) == 2);
        CHECK(mode_for("x", integrated, card) == 0);
        for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
            CHECK(mode_for(unset, integrated, card) == (integrated ? 1 : draw_runs::kByLimit));
            CHECK(mode_for(unset, false, false) == 0);  // (a software driver)
        }
    }
}

}  // namespace

int main() {
    CHECK(draw_runs::report().empty());
    modes();
    whole();
    pieces();
    const draw_runs::Counts before = draw_runs::counts();
    Sums sums[4];
    std::vector<std::thread> threads;
    for (u32 t = 0; t < 4; ++t) threads.emplace_back([&, t] { sums[t] = many(100 + t, 1000); });
    for (std::thread& t : threads) t.join();
    Sums all;
    for (const Sums& x : sums) {
        all.asked += x.asked;
        all.triangles += x.triangles;
        all.cut += x.cut;
        all.nothing += x.nothing;
        all.left_out += x.left_out;
        all.ranges += x.ranges;
        all.all += x.all;
        all.several += x.several;
        all.apart += x.apart;
        all.walls += x.walls;
        all.wall_ranges += x.wall_ranges;
        all.wall_triangles += x.wall_triangles;
        all.surely += x.surely;
        all.surely_not += x.surely_not;
    }
    const draw_runs::Counts after = draw_runs::counts();
    CHECK(after.asked - before.asked == all.asked && after.triangles - before.triangles == all.triangles);
    CHECK(after.cut - before.cut == all.cut && after.nothing - before.nothing == all.nothing && after.all - before.all == all.all);
    CHECK(after.left_out - before.left_out == all.left_out && after.ranges - before.ranges == all.ranges);
    CHECK(after.walls - before.walls == all.walls && after.wall_ranges - before.wall_ranges == all.wall_ranges && after.wall_triangles - before.wall_triangles == all.wall_triangles);
    CHECK(all.walls > 1000 && all.surely > 1000 && all.surely_not > 1000);
    CHECK(after.unread == before.unread && after.untold == before.untold);  // (all of these could be told)
    CHECK(all.cut > 1000 && all.nothing > 500 && all.all > 100 && all.several > 500 && all.apart > 300);  // (each often enough to have been tried)
    CHECK(draw_runs::report().find(" cut (") != std::string::npos);
    CHECK(draw_runs::lately().find(std::to_string(after.asked) + " draws; ") != std::string::npos);  // (since the beginning)
    CHECK(draw_runs::lately().empty());
    std::printf("draw_runs_test: %llu draws, %llu cut (%llu of several instances, %llu of those apart), %llu with nothing left, %llu whole; %llu of %llu triangles left out\n",
                static_cast<unsigned long long>(all.asked), static_cast<unsigned long long>(all.cut), static_cast<unsigned long long>(all.several),
                static_cast<unsigned long long>(all.apart), static_cast<unsigned long long>(all.nothing),
                static_cast<unsigned long long>(all.all), static_cast<unsigned long long>(all.left_out),
                static_cast<unsigned long long>(all.triangles));
    std::printf("draw_runs_test: walls in %llu draws, %llu ranges of %llu triangles; %llu runs well over what it takes and %llu well under\n",
                static_cast<unsigned long long>(all.walls), static_cast<unsigned long long>(all.wall_ranges), static_cast<unsigned long long>(all.wall_triangles),
                static_cast<unsigned long long>(all.surely), static_cast<unsigned long long>(all.surely_not));
    if (g_failures) {
        std::fprintf(stderr, "draw_runs_test: %d checks failed\n", g_failures.load());
        return 1;
    }
    return 0;
}
