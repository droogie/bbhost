// A mesh's runs of triangles, and the ones a draw leaves out (host/mesh_runs.h).
//
// Random meshes of one to many parts, in buffers laid out in every way a draw may have them, seen by random cameras. What is
// left out is checked triangle by triangle against the vertices themselves, read here a second time: all three must lie past
// the same side of the screen. What is kept must be in order and whole, and a run whose boxes lie clearly past a side must be
// left out. Meshes of one part, asked about four runs at a time, must give the same ranges. Then what a mesh must not be made of.
#include "host/mesh_runs.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

static int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            if (++g_failures < 40) std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                                 \
    } while (0)

namespace {

using u32 = std::uint32_t;
using namespace mesh_runs;
// The sides' margin, written out (vertex_affine::kEdge).
constexpr double kWide = 1 + 1.0 / 256;

struct Rng {
    std::mt19937 g{20261224};
    u32 below(u32 n) { return static_cast<u32>(g() % n); }
    float in(float a, float b) { return a + (b - a) * static_cast<float>(g() % 65536) / 65535.0f; }
};

// ---- the part's place in its element

// The four dwords a stage gets of an element of `dfmt` whose bytes are `e`, as Vulkan hands them over: packed, an attribute of
// one or two dwords over the element's bytes; else a component a channel, 0 and at last 1 where there is none.
void attribute(u32 dfmt, bool packed, const std::uint8_t* e, u32 out[4]) {
    static const std::map<u32, std::pair<u32, u32>> formats = {{1, {1, 1}}, {2, {1, 2}}, {3, {2, 1}},  {4, {1, 4}},  {5, {2, 2}},
                                                               {10, {4, 1}}, {11, {2, 4}}, {12, {4, 2}}, {13, {3, 4}}, {14, {4, 4}}};
    const auto [count, bytes] = formats.at(dfmt);
    out[0] = out[1] = out[2] = 0;
    out[3] = 1;
    if (packed) {
        for (u32 b = 0; b < count * bytes; ++b) out[b / 4] = (b % 4 ? out[b / 4] : 0) | u32{e[b]} << (b % 4 * 8);
        return;
    }
    for (u32 c = 0; c < count; ++c) {
        out[c] = 0;
        std::memcpy(&out[c], e + c * bytes, bytes);
    }
}
u32 field_of(const Field& f, const std::uint8_t* e) {
    u32 v = 0;
    std::memcpy(&v, e + f.byte, f.bytes);
    return f.bits > 31 ? v >> f.shift : v >> f.shift & ((1u << f.bits) - 1);
}
void fields() {
    Rng g;
    int found = 0;
    for (const u32 dfmt : {1, 2, 3, 4, 5, 10, 11, 12, 13, 14})
        for (const bool packed : {false, true}) {
            if (packed && dfmt != 3 && dfmt != 5 && dfmt != 10 && dfmt != 12) continue;  // (gcn::vertex_packed_bits)
            const u32 size = dfmt == 1 ? 1 : dfmt < 4 ? 2 : dfmt == 11 || dfmt == 12 ? 8 : dfmt == 13 ? 12 : dfmt == 14 ? 16 : 4;
            for (u32 dword = 0; dword < 4; ++dword)
                for (u32 shift = 0; shift < 32; ++shift)
                    for (const u32 bits : {1u, 4u, 8u, 13u, 16u, 32u}) {
                        const Field f = part_field(dfmt, packed, dword, shift, std::min(bits, 32 - shift));
                        if (!f.bytes) {  // nothing of the element is there: the same for every vertex
                            std::set<u32> values;
                            for (int k = 0; k < 8; ++k) {
                                std::uint8_t e[16];
                                for (auto& b : e) b = static_cast<std::uint8_t>(g.below(256));
                                u32 a[4];
                                attribute(dfmt, packed, e, a);
                                values.insert(a[dword] >> shift);
                            }
                            CHECK(values.size() == 1);
                            continue;
                        }
                        ++found;
                        CHECK(f.bytes <= 4 && f.byte + f.bytes <= static_cast<int>(size) && f.shift < 8);
                        for (int k = 0; k < 4; ++k) {
                            std::uint8_t e[16];
                            for (auto& b : e) b = static_cast<std::uint8_t>(g.below(256));
                            u32 a[4];
                            attribute(dfmt, packed, e, a);
                            const u32 n = std::min(bits, 32 - shift);
                            CHECK(field_of(f, e) == (a[dword] >> shift & (n > 31 ? ~0u : (1u << n) - 1)));
                        }
                    }
        }
    CHECK(found > 2000);
    CHECK(!part_field(6, false, 0, 0, 8).bytes && !part_field(0, true, 0, 0, 8).bytes && !part_field(10, true, 0, 3, 0).bytes);
    CHECK(holds_position(13) && holds_position(14) && !holds_position(12) && !holds_position(10) && !holds_position(6));
}

// ---- meshes

struct Made {
    std::vector<std::uint8_t> indices, one, other;  // the vertices' bytes, in one buffer or two
    Source s;
    std::vector<u32> part_names;  // the numbers its parts go by
};
struct Vertex {
    float at[3];
    u32 part;
};
u32 index_of(const Made& m, u32 i) {  // read again, as the GPU does
    if (m.s.wide) return static_cast<u32>(m.indices[4 * i] | m.indices[4 * i + 1] << 8 | m.indices[4 * i + 2] << 16 | u32{m.indices[4 * i + 3]} << 24) + static_cast<u32>(m.s.base);
    return static_cast<u32>(m.indices[2 * i] | m.indices[2 * i + 1] << 8) + static_cast<u32>(m.s.base);
}
Vertex vertex_of(const Made& m, u32 i) {
    const std::size_t v = index_of(m, i);
    Vertex r;
    std::memcpy(r.at, m.s.position + v * m.s.position_stride, 12);
    r.part = m.s.field.bytes ? field_of(m.s.field, m.s.part + v * m.s.part_stride) : 0;
    return r;
}

// `parts` pieces of a wall, each a sheet of squares in its own space, their triangles one after another or in a loose order.
void build(Rng& g, Made& m, u32 parts, u32 squares, bool wide, bool apart, bool mixed) {
    m = {};
    static const Field kFields[] = {{3, 1, 0, 8}, {0, 1, 0, 8}, {2, 2, 0, 16}, {0, 4, 0, 32}, {1, 1, 4, 4}, {0, 2, 3, 9}};
    const Field f = parts > 1 || g.below(2) ? kFields[g.below(parts > 15 ? 4 : 6)] : Field{};
    std::set<u32> names;
    const u32 most = f.bits > 9 ? 40000 : f.bits ? (1u << std::min<u32>(f.bits, 8)) : 1;
    while (names.size() < (f.bytes ? parts : 1)) names.insert(f.bytes ? g.below(most) : 0);
    m.part_names.assign(names.begin(), names.end());
    std::shuffle(m.part_names.begin(), m.part_names.end(), g.g);
    parts = static_cast<u32>(m.part_names.size());

    const u32 position_offset = 4 * g.below(4), part_offset = apart ? 4 * g.below(3) : position_offset + 12 + 4 * g.below(2);
    m.s.position_stride = (apart ? position_offset + 12 : part_offset + 4) + 4 * g.below(4);
    m.s.part_stride = apart ? part_offset + 4 + 4 * g.below(3) : m.s.position_stride;
    const u32 lead = g.below(20);  // vertices of another mesh ahead of ours
    std::vector<Vertex> vertices;
    std::vector<u32> list;
    for (u32 p = 0; p < parts; ++p) {
        const u32 across = 1 + g.below(12), down = squares / across + 1;
        const float size = g.in(0.2f, 4.0f), x = g.in(-30, 30), y = g.in(-10, 10), z = g.in(-30, 30), lean = g.in(-1, 1);
        const u32 from = static_cast<u32>(vertices.size());
        for (u32 j = 0; j <= down; ++j)
            for (u32 i = 0; i <= across; ++i)
                vertices.push_back({{x + size * static_cast<float>(i), y + size * static_cast<float>(j) + g.in(-0.1f, 0.1f), z + lean * static_cast<float>(j)}, m.part_names[p]});
        for (u32 j = 0; j < down; ++j)
            for (u32 i = 0; i < across; ++i) {
                const u32 a = from + j * (across + 1) + i, b = a + across + 1;
                for (const u32 k : {a, a + 1, b, a + 1, b + 1, b}) list.push_back(k);
            }
    }
    if (mixed) {  // triangles in any order, and some whose vertices belong to several parts
        for (std::size_t k = list.size() / 3; k-- > 1;) {
            const std::size_t o = g.below(static_cast<u32>(k + 1));
            for (int c = 0; c < 3; ++c) std::swap(list[3 * k + static_cast<std::size_t>(c)], list[3 * o + static_cast<std::size_t>(c)]);
        }
        for (std::size_t k = 0; k < list.size(); k += 17) list[k] = g.below(static_cast<u32>(vertices.size()));
    }
    const u32 extra = g.below(3);  // indices past the last whole triangle
    for (u32 k = 0; k < extra; ++k) list.push_back(0);
    const std::int32_t base = static_cast<std::int32_t>(g.below(200)) - 100;
    // The indices plus `base` give the vertex: neither may go below 0 in the list.
    const u32 shift = lead + (base > 0 ? static_cast<u32>(base) : 0);
    const std::size_t count = vertices.size() + shift;
    m.one.assign(position_offset + count * m.s.position_stride, 0xcd);
    if (apart) m.other.assign(part_offset + count * m.s.part_stride, 0xcd);
    for (auto& b : m.one) b = static_cast<std::uint8_t>(g.below(256));
    for (auto& b : m.other) b = static_cast<std::uint8_t>(g.below(256));
    std::uint8_t* const part_at = apart ? m.other.data() + part_offset : m.one.data() + part_offset;
    for (std::size_t v = 0; v < vertices.size(); ++v) {
        std::memcpy(m.one.data() + position_offset + (v + shift) * m.s.position_stride, vertices[v].at, 12);
        if (!f.bytes) continue;
        u32 w = 0;
        std::uint8_t* const e = part_at + (v + shift) * m.s.part_stride + f.byte;
        std::memcpy(&w, e, f.bytes);
        const u32 mask = (f.bits > 31 ? ~0u : (1u << f.bits) - 1) << f.shift;
        w = (w & ~mask) | vertices[v].part << f.shift;
        std::memcpy(e, &w, f.bytes);
    }
    m.s.wide = wide;
    m.s.base = base;
    m.s.count = static_cast<u32>(list.size());
    for (const u32 k : list) {
        const u32 i = k + shift - static_cast<u32>(base);
        for (u32 b = 0; b < (wide ? 4u : 2u); ++b) m.indices.push_back(static_cast<std::uint8_t>(i >> (8 * b)));
    }
    m.s.indices = m.indices.data();
    m.s.position = m.one.data() + position_offset;
    m.s.position_bytes = m.one.size() - position_offset;
    m.s.part = part_at;
    m.s.part_bytes = (apart ? m.other.size() : m.one.size()) - part_offset;
    m.s.field = f;
}

struct Total {
    std::uint64_t meshes = 0, draws = 0, runs = 0, out = 0, whole = 0, nothing = 0, triangles = 0;
    std::uint64_t asked = 0, walls = 0, measured = 0, turned = 0;  // of what may be seen: runs, those chosen; pieces measured, facing away
};

vertex_affine::Matrix product(const double a[4][4], const double b[4][4]) {
    vertex_affine::Matrix m;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            double at = 0, sum = 0;
            for (int k = 0; k < 4; ++k) at += a[r][k] * b[k][c], sum += std::fabs(a[r][k] * b[k][c]);
            m.at[r][c] = static_cast<float>(at);
            m.sum[r][c] = static_cast<float>(sum);
        }
    return m;
}

bool same(const std::vector<Range>& a, const std::vector<Range>& b) { return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof a[0])); }

// The runs that fill much of the screen, of those `kept`: a piece's pixels against the areas of its own triangles as Vulkan counts
// them, one by one, and the choice against the pieces' sums.
void fronts(Rng& g, const Made& m, const Mesh& mesh, const std::map<u32, vertex_affine::Matrix>& matrices, const std::vector<vertex_affine::Planes>& planes,
            const std::vector<Range>& kept, u32 instance, Total& t) {
    Screen screen;
    screen.width = g.in(640, 3840) * (g.below(4) ? 1.0f : -1.0f);
    screen.height = g.in(480, 2160) * (g.below(2) ? 1.0f : -1.0f);
    const u32 sides = g.below(8);
    screen.positive = sides == 0 || (sides & 1);
    screen.negative = sides == 0 || (sides & 2);
    std::vector<Surface> surfaces;
    for (const u32 part : mesh.parts) surfaces.push_back(surface(matrices.at(part), screen));
    const float least = std::exp(g.in(-3, 6));
    std::vector<bool> wanted(mesh.triangles / kRun + 1);
    for (const Range& r : kept) {
        for (u32 first = r.first; first < r.first + r.count; first += 3 * kRun) {
            const u32 end = std::min(r.first + r.count, first + 3 * kRun), run = first / (3 * kRun);
            float filled = 0;
            for (const Piece& p : mesh.pieces) {
                if (p.run != run) continue;
                const Surface& s = surfaces[p.part];
                const vertex_affine::Matrix& at = matrices.at(mesh.parts[p.part]);
                const float said = pixels(p, s);
                filled += said;
                // Its own triangles: the determinants of their corners' x, y and w, and their areas.
                double sum = 0, area = 0, low = 1e300, high = -1e300;
                int ways = 0;
                for (u32 i = first; i < end; i += 3) {
                    double c[3][3];
                    bool own = true;
                    for (u32 k = 0; k < 3; ++k) {
                        const Vertex v = vertex_of(m, i + k);
                        own = own && v.part == mesh.parts[p.part];
                        for (int j = 0; j < 3; ++j) {
                            const float* const row = at.at[j == 2 ? 3 : j];
                            c[k][j] = double{row[0]} * v.at[0] + double{row[1]} * v.at[1] + double{row[2]} * v.at[2] + row[3];
                        }
                    }
                    if (!own) continue;
                    const double det = c[0][0] * (c[1][1] * c[2][2] - c[2][1] * c[1][2]) - c[1][0] * (c[0][1] * c[2][2] - c[2][1] * c[0][2]) +
                                       c[2][0] * (c[0][1] * c[1][2] - c[1][1] * c[0][2]);
                    sum += det;
                    double x[3], y[3];
                    for (u32 k = 0; k < 3; ++k) {
                        low = std::min(low, c[k][2]), high = std::max(high, c[k][2]);
                        x[k] = screen.width / 2.0 * (c[k][0] / c[k][2]), y[k] = screen.height / 2.0 * (c[k][1] / c[k][2]);
                    }
                    double a = 0;  // the specification's: -1/2 of the sum of x y' - x' y over its sides
                    for (u32 k = 0; k < 3; ++k) a -= (x[k] * y[(k + 1) % 3] - x[(k + 1) % 3] * y[k]) / 2;
                    area += a;
                    ways |= a > 0 ? 1 : a < 0 ? 2 : 0;
                }
                double w = at.at[3][3], reach = 0, terms = std::fabs(double{s.cross[3]} * p.off), sizes = std::fabs(w);
                for (int a = 0; a < 3; ++a) {
                    w += double{at.at[3][a]} * p.middle[a];
                    sizes += std::fabs(double{at.at[3][a]} * p.middle[a]);
                    reach += std::fabs(double{at.at[3][a]}) * p.half[a];
                    terms += std::fabs(double{s.cross[a]} * p.cross[a]);
                }
                w = std::max(w, reach);
                if (w < 1e-3) continue;
                const double by = -double{screen.width} * screen.height / 8, cube = w * w * w, off = 1e-4 * terms / cube;
                const bool shown = by * sum > 0 ? screen.positive : screen.negative;
                const double loose = 1e-5 + 3e-6 * sizes / w;  // (what the floats of w^3 may be off by)
                if (std::fabs(by * sum) > 1e-4 * terms) CHECK(std::fabs(said - (shown ? std::fabs(by * sum) / cube : 0)) <= off + loose * said);
                if (low < 0.01 || ways == 3 || !ways || high > 4 * low) continue;  // (areas of both kinds, or one that passes the eye)
                ++t.measured;
                if (!(ways == 1 ? screen.positive : screen.negative)) {
                    ++t.turned;
                    CHECK(said <= off);
                    continue;
                }
                const double least_w = low / w, most_w = high / w;
                CHECK(said >= std::fabs(area) * least_w * least_w * least_w * (1 - loose) - off &&
                      said <= std::fabs(area) * most_w * most_w * most_w * (1 + loose) + off);
            }
            wanted[run] = filled * 3 >= least * static_cast<float>(end - first);
            ++t.asked;
            t.walls += wanted[run];
        }
    }
    const Range there = {3, (kept.empty() ? 0 : kept[0].first) - 3, m.s.base, instance};  // (it ends where the first may begin)
    std::vector<Range> out = {there};
    walls(mesh, surfaces.data(), least, kept.data(), kept.size(), out);
    CHECK(!std::memcmp(&out[0], &there, sizeof there));
    u32 after = 0;
    for (std::size_t r = 1; r < out.size(); ++r) {
        CHECK(out[r].base == m.s.base && out[r].instance == instance && out[r].count && out[r].first % (3 * kRun) == 0 && (r == 1 || out[r].first > after));
        after = out[r].first + out[r].count;
        CHECK(after % (3 * kRun) == 0 || after == m.s.count / 3 * 3);
        for (u32 first = out[r].first; first < after; first += 3 * kRun) {
            CHECK(wanted[first / (3 * kRun)]);
            wanted[first / (3 * kRun)] = false;
        }
    }
    CHECK(std::count(wanted.begin(), wanted.end(), true) == 0);
    // (What stood in the first list is not asked about for walls.)
    std::vector<Range> seen = {{0, m.s.count / 3 * 3, m.s.base, instance}}, front = {there};
    choose(mesh, planes.data(), surfaces.data(), least, m.s.base, instance, seen, &front);
    CHECK(seen[0].first == 0 && seen[0].count == m.s.count / 3 * 3);
    seen.erase(seen.begin());
    CHECK(same(seen, kept) && same(front, out));
}

void views(Rng& g, const Made& m, const Mesh& mesh, int rounds, Total& t) {
    for (int k = 0; k < rounds; ++k) {
        const double yaw = g.in(-3.1f, 3.1f), pitch = g.in(-1, 1), wide = 1 / std::tan(g.in(0.2f, 0.8f)), aspect = g.in(1, 3.6f);
        const double far = 500, near = 0.1;
        const double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
        const double axes[3][3] = {{cy, 0, -sy}, {sy * sp, cp, cy * sp}, {sy * cp, -sp, cy * cp}};
        const double cam[3] = {g.in(-60, 60), g.in(-20, 20), g.in(-60, 60)};
        double vp[4][4];
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r) {
                const double* const n = axes[r < 2 ? r : 2];
                const double by = r == 0 ? wide / aspect : r == 1 ? wide : r == 2 ? far / (far - near) : 1;
                vp[r][c] = by * (c < 3 ? n[c] : -(n[0] * cam[0] + n[1] * cam[1] + n[2] * cam[2])) + (r == 2 && c == 3 ? -near * far / (far - near) : 0);
            }
        std::map<u32, vertex_affine::Matrix> matrices;
        std::vector<vertex_affine::Planes> planes(mesh.parts.size());
        for (std::size_t p = 0; p < mesh.parts.size(); ++p) {
            const double turn = g.in(-3, 3), size = g.in(0.5f, 2);
            const double place[4][4] = {{size * std::cos(turn), 0, size * std::sin(turn), g.in(-20, 20)}, {0, size, 0, g.in(-10, 10)},
                                        {-size * std::sin(turn), 0, size * std::cos(turn), g.in(-20, 20)}, {0, 0, 0, 1}};
            matrices[mesh.parts[p]] = product(vp, place);
            CHECK(vertex_affine::planes(matrices[mesh.parts[p]], mesh.reach, planes[p]));
        }
        const u32 instance = g.below(9);
        std::vector<Range> kept;
        keep(mesh, planes.data(), m.s.base, instance, kept);
        ++t.draws;
        // Behind what is there already, and never joined to it, not even to a range that ends where the first begins.
        std::vector<Range> more = {{5, (kept.empty() ? 0 : kept[0].first) - 5, m.s.base, instance}};
        const Range there = more[0];
        keep(mesh, planes.data(), m.s.base, instance, more);
        CHECK(more.size() == kept.size() + 1 && !std::memcmp(&more[0], &there, sizeof there) &&
              (kept.empty() || !std::memcmp(&more[1], kept.data(), kept.size() * sizeof there)));
        std::vector<Range> alone = {there};
        choose(mesh, planes.data(), nullptr, 0, m.s.base, instance, alone, nullptr);
        CHECK(same(alone, more));
        const u32 end = m.s.count / 3 * 3;
        std::vector<bool> drawn(end / 3);
        u32 after = 0;
        for (std::size_t r = 0; r < kept.size(); ++r) {
            CHECK(kept[r].base == m.s.base && kept[r].instance == instance && kept[r].count && kept[r].first % (3 * kRun) == 0 && kept[r].first + kept[r].count <= end);
            CHECK(kept[r].count % (3 * kRun) == 0 || kept[r].first + kept[r].count == end);
            CHECK(r == 0 || kept[r].first > after);  // (one that begins where the last ended would be part of it)
            after = kept[r].first + kept[r].count;
            for (u32 i = kept[r].first / 3; i < after / 3 && i < end / 3; ++i) drawn[i] = true;
        }
        if (k % 4 == 0) fronts(g, m, mesh, matrices, planes, kept, instance, t);
        t.whole += kept.size() == 1 && kept[0].count == end;
        t.nothing += kept.empty();
        for (u32 first = 0; first < end / 3; first += kRun) {
            const u32 last = std::min(end / 3, first + kRun);
            ++t.runs;
            if (drawn[first]) {  // would a side have done, by the exact boxes and with room to spare?
                struct Box3 {
                    double low[3] = {1e30, 1e30, 1e30}, high[3] = {-1e30, -1e30, -1e30};
                };
                std::map<u32, Box3> boxes;
                for (u32 i = 3 * first; i < 3 * last; ++i) {
                    const Vertex v = vertex_of(m, i);
                    Box3& b = boxes[v.part];
                    for (int a = 0; a < 3; ++a) b.low[a] = std::min<double>(b.low[a], v.at[a]), b.high[a] = std::max<double>(b.high[a], v.at[a]);
                }
                for (int side = 0; side < 4; ++side) {
                    const double sign = side % 2 ? -1 : 1;
                    bool clear = true;
                    for (const auto& [part, b] : boxes) {
                        const vertex_affine::Matrix& at = matrices[part];
                        double most = kWide * at.at[3][3] + sign * at.at[side / 2][3], size = at.sum[3][3] + at.sum[side / 2][3];
                        for (int a = 0; a < 3; ++a) {
                            const double c = kWide * at.at[3][a] + sign * at.at[side / 2][a];
                            most += std::max(c * b.low[a], c * b.high[a]);
                            size += static_cast<double>(at.sum[3][a] + at.sum[side / 2][a]) * mesh.reach[a];
                        }
                        clear = clear && most < -1e-5 * size;
                    }
                    CHECK(!clear);
                }
                continue;
            }
            ++t.out;
            for (u32 i = first; i < last; ++i) {
                CHECK(!drawn[i]);
                bool past[4] = {true, true, true, true};
                for (u32 c = 0; c < 3; ++c) {
                    const Vertex v = vertex_of(m, 3 * i + c);
                    const vertex_affine::Matrix& at = matrices.at(v.part);
                    double clip[4];
                    for (int r = 0; r < 4; ++r) clip[r] = static_cast<double>(at.at[r][0]) * v.at[0] + static_cast<double>(at.at[r][1]) * v.at[1] + static_cast<double>(at.at[r][2]) * v.at[2] + at.at[r][3];
                    for (int side = 0; side < 4; ++side) past[side] = past[side] && kWide * clip[3] + (side % 2 ? -clip[side / 2] : clip[side / 2]) < 0;
                }
                CHECK(past[0] || past[1] || past[2] || past[3]);
                ++t.triangles;
            }
        }
    }
}

void check_mesh(const Made& m, const Mesh& mesh) {
    CHECK(mesh.triangles == m.s.count / 3 && mesh.whole.size() == mesh.parts.size() && mesh.parts.size() <= kMostParts);
    CHECK(std::set<u32>(mesh.parts.begin(), mesh.parts.end()).size() == mesh.parts.size());
    std::size_t at = 0;
    std::map<u32, std::pair<std::vector<double>, std::vector<double>>> whole;
    for (u32 run = 0; run * kRun < mesh.triangles; ++run) {
        std::map<u32, std::pair<std::vector<double>, std::vector<double>>> boxes;
        for (u32 i = run * kRun * 3; i < std::min(mesh.triangles, (run + 1) * kRun) * 3; ++i) {
            const Vertex v = vertex_of(m, i);
            for (auto* b : {&boxes, &whole}) {
                auto& [low, high] = (*b)[v.part];
                if (low.empty()) low.assign(3, 1e30), high.assign(3, -1e30);
                for (std::size_t a = 0; a < 3; ++a) low[a] = std::min<double>(low[a], v.at[a]), high[a] = std::max<double>(high[a], v.at[a]);
            }
        }
        const std::size_t from = at;
        for (; at < mesh.pieces.size() && mesh.pieces[at].run == run; ++at) {
            const Piece& p = mesh.pieces[at];
            CHECK(p.part < mesh.parts.size() && boxes.count(mesh.parts[p.part]));
            const auto [low, high] = boxes[mesh.parts[p.part]];
            boxes.erase(mesh.parts[p.part]);
            if (low.empty()) continue;
            for (std::size_t a = 0; a < 3; ++a) {
                CHECK(double{p.middle[a]} - p.half[a] <= low[a] && double{p.middle[a]} + p.half[a] >= high[a]);
                CHECK(p.half[a] <= (high[a] - low[a]) / 2 + 1e-6 * (std::fabs(low[a]) + std::fabs(high[a])) + 1e-30);
                CHECK(std::fabs(p.middle[a]) + p.half[a] <= mesh.reach[a]);
            }
        }
        CHECK(at > from && boxes.empty());  // a piece for every part of the run, and no other
    }
    CHECK(at == mesh.pieces.size() && whole.size() == mesh.parts.size());
    for (std::size_t k = 0; k < mesh.parts.size(); ++k) {
        const auto [low, high] = whole[mesh.parts[k]];
        if (low.empty()) continue;
        for (std::size_t a = 0; a < 3; ++a) {
            const vertex_affine::Box& b = mesh.whole[k];
            CHECK(double{b.middle[a]} - b.half[a] <= low[a] && double{b.middle[a]} + b.half[a] >= high[a]);
            CHECK(b.half[a] <= (high[a] - low[a]) / 2 + 1e-6 * (std::fabs(low[a]) + std::fabs(high[a])) + 1e-30);
        }
    }
}

void meshes() {
    Rng g;
    Total t;
    for (int k = 0; k < 240; ++k) {
        const u32 parts = k % 3 == 0 ? 1 : 1 + g.below(k % 3 == 1 ? 6 : 40);
        const u32 squares = 1 + g.below(k % 5 ? 700 : 40) / (parts > 6 ? 4 : 1);
        const bool wide = g.below(2), apart = g.below(2);
        Made m;
        build(g, m, parts, squares, wide, apart, k % 4 == 3);
        Mesh mesh;
        const char* const why = make(m.s, mesh);
        if (why) std::fprintf(stderr, "mesh %d: %s\n", k, why);
        CHECK(!why);
        if (why) continue;
        ++t.meshes;
        check_mesh(m, mesh);
        views(g, m, mesh, 24, t);
    }
    const auto ull = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    std::printf("mesh_runs_test: %llu meshes, %llu draws: %llu of %llu runs left out (%llu triangles, each looked at), %llu whole, %llu not at all\n",
                ull(t.meshes), ull(t.draws), ull(t.out), ull(t.runs), ull(t.triangles), ull(t.whole), ull(t.nothing));
    CHECK(t.out > t.runs / 5 && t.out < t.runs * 9 / 10 && t.whole > t.draws / 100 && t.nothing > t.draws / 20 && t.whole + t.nothing < t.draws * 3 / 4);
    std::printf("mesh_runs_test: walls: %llu of %llu runs asked about; %llu pieces measured triangle by triangle, %llu of them facing away\n", ull(t.walls),
                ull(t.asked), ull(t.measured), ull(t.turned));
    CHECK(t.walls > t.asked / 10 && t.walls < t.asked * 9 / 10 && t.measured > 1000 && t.turned > t.measured / 10 && t.turned < t.measured * 9 / 10);
}

// ---- a mesh of one part, asked about eight runs at a time

void choices() {
    Rng g;
    std::uint64_t runs = 0, kept_runs = 0, chosen_runs = 0, whole = 0, nothing = 0, ranges = 0, draws = 0;
    for (int k = 0; k < 400; ++k) {
        Made m;
        build(g, m, 1, 1 + g.below(k % 4 ? 5000 : 120), g.below(2), g.below(2), k % 3 == 1);
        if (k % 3 == 2) {  // its runs in a loose order: what is kept comes in many ranges
            const std::size_t run = 3 * kRun * (m.s.wide ? 4 : 2), n = m.s.count / 3 / kRun;
            for (std::size_t r = n; r-- > 1;) {
                const std::size_t o = g.below(static_cast<u32>(r + 1));
                if (o != r) std::swap_ranges(m.indices.begin() + static_cast<std::ptrdiff_t>(r * run), m.indices.begin() + static_cast<std::ptrdiff_t>((r + 1) * run), m.indices.begin() + static_cast<std::ptrdiff_t>(o * run));
            }
        }
        Mesh mesh;
        CHECK(!make(m.s, mesh));
        CHECK(mesh.parts.size() == 1 && mesh.eights.size() == (mesh.pieces.size() + 7) / 8 && mesh.pieces.size() == (mesh.triangles + kRun - 1) / kRun);
        if (mesh.eights.empty()) continue;
        for (std::size_t r = 0; r < 8 * mesh.eights.size(); ++r) {
            const Eight& e = mesh.eights[r / 8];
            const Piece none = {}, &p = r < mesh.pieces.size() ? mesh.pieces[r] : none;
            CHECK(r >= mesh.pieces.size() || p.run == r);
            for (int a = 0; a < 3; ++a) CHECK(e.middle[a][r % 8] == p.middle[a] && e.half[a][r % 8] == p.half[a] && e.cross[a][r % 8] == p.cross[a]);
            CHECK(e.off[r % 8] == p.off);
        }
        const vertex_affine::Box& box = mesh.whole[0];
        for (int v = 0; v < 48; ++v) {
            // A camera that looks at a place in the mesh, or about it, from near or far, with a lens that is wide or long.
            const double yaw = g.in(-3.1f, 3.1f), pitch = g.in(-1.2f, 1.2f), wide = 1 / std::tan(g.in(0.05f, 0.9f)), aspect = g.in(1, 3.6f), back = g.in(-2, 60);
            const double cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
            const double axes[3][3] = {{cy, 0, -sy}, {sy * sp, cp, cy * sp}, {sy * cp, -sp, cy * cp}};
            double cam[3], vp[4][4];
            for (int a = 0; a < 3; ++a) cam[a] = box.middle[a] + g.in(-1.2f, 1.2f) * box.half[a] - back * axes[2][a];
            for (int c = 0; c < 4; ++c)
                for (int r = 0; r < 4; ++r) {
                    const double* const n = axes[r < 2 ? r : 2];
                    const double by = r == 0 ? wide / aspect : r == 1 ? wide : 1;
                    vp[r][c] = by * (c < 3 ? n[c] : -(n[0] * cam[0] + n[1] * cam[1] + n[2] * cam[2]));
                }
            const double here[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
            const vertex_affine::Matrix at = product(vp, here);
            vertex_affine::Planes planes;
            CHECK(vertex_affine::planes(at, mesh.reach, planes));
            Screen screen;
            screen.width = g.in(640, 3840), screen.height = g.in(480, 2160) * (g.below(2) ? 1.0f : -1.0f);
            const u32 sides = g.below(8), instance = g.below(9);
            screen.positive = sides == 0 || (sides & 1), screen.negative = sides == 0 || (sides & 2);
            Surface surfaces = surface(at, screen);
            if (v % 16 == 15) std::fill(surfaces.w, surfaces.w + 4, 0.0f);  // (nothing has a size on that screen)
            const float least = std::exp(g.in(-3, 6));
            // What stood in the lists stays, and is not joined to, though it ends where the first range begins.
            std::vector<Range> kept, front;
            keep(mesh, &planes, m.s.base, instance, kept);
            walls(mesh, &surfaces, least, kept.data(), kept.size(), front);
            for (std::vector<Range>* l : {&kept, &front})
                l->insert(l->begin(), {5, (l->empty() ? 0 : l->front().first) - 5, m.s.base, instance});
            std::vector<Range> out = {kept[0]}, chosen = {front[0]}, alone = {kept[0]};
            choose(mesh, &planes, &surfaces, least, m.s.base, instance, out, &chosen);
            choose(mesh, &planes, nullptr, 0, m.s.base, instance, alone, nullptr);
            CHECK(same(out, kept) && same(chosen, front) && same(alone, kept));
            ++draws;
            runs += mesh.pieces.size();
            for (std::size_t r = 1; r < kept.size(); ++r) kept_runs += (kept[r].count + 3 * kRun - 1) / (3 * kRun);
            for (std::size_t r = 1; r < front.size(); ++r) chosen_runs += (front[r].count + 3 * kRun - 1) / (3 * kRun);
            whole += kept.size() == 2 && kept[1].count == mesh.triangles * 3;
            nothing += kept.size() == 1;
            ranges += kept.size() - 1;
        }
    }
    const auto ull = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    std::printf("mesh_runs_test: eight at a time: %llu draws of one part, %llu runs, %llu kept in %llu ranges, %llu of them walls; %llu whole, %llu not at all\n",
                ull(draws), ull(runs), ull(kept_runs), ull(ranges), ull(chosen_runs), ull(whole), ull(nothing));
    CHECK(kept_runs > runs / 5 && kept_runs < runs * 4 / 5 && chosen_runs > kept_runs / 10 && chosen_runs < kept_runs * 9 / 10 && ranges > draws &&
          whole > draws / 50 && nothing > draws / 50 && whole + nothing < draws * 3 / 4);
}

// ---- what is refused

void refusals() {
    Rng g;
    const auto said = [](const Source& s) {
        Mesh mesh;
        const char* const why = make(s, mesh);
        return std::string(why ? why : "");
    };
    for (int k = 0; k < 40; ++k) {
        Made m;
        build(g, m, 4, 200, k & 1, k & 2, k & 4);
        CHECK(said(m.s).empty());
        Source s = m.s;
        s.count = g.below(3);
        CHECK(said(s) == "no triangle");
        // The highest vertex it names, and one byte less than it takes; the same for the element with the part.
        std::size_t last = 0;
        for (u32 i = 0; i < m.s.count / 3 * 3; ++i) last = std::max<std::size_t>(last, index_of(m, i));
        s = m.s;
        s.position_bytes = last * s.position_stride + 12;
        CHECK(said(s).empty());
        s.position_bytes -= 1;
        CHECK(said(s) == "an index past the vertices");
        s.position_bytes = 0;
        CHECK(said(s) == "an index past the vertices");
        s = m.s;
        s.part_bytes = last * s.part_stride + s.field.byte + s.field.bytes;
        CHECK(said(s).empty());
        s.part_bytes -= 1;
        CHECK(said(s) == "an index past the vertices");
        // Its lowest vertex, moved to 0 and to one before it.
        std::size_t first = last;
        for (u32 i = 0; i < m.s.count / 3 * 3; ++i) first = std::min<std::size_t>(first, index_of(m, i));
        const std::vector<std::uint8_t> blank(std::max(m.one.size(), m.other.size()));  // (what lies before it is any bytes)
        s = m.s;
        s.position = s.part = blank.data();
        s.position_bytes = s.part_bytes = blank.size();
        s.base -= static_cast<std::int32_t>(first);
        CHECK(said(s).empty());
        s.base -= 1;
        CHECK(said(s) == "an index past the vertices");
        // A number that is none, in a vertex the draw uses.
        for (const float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
            Made n = m;
            n.s.position = n.one.data() + (m.s.position - m.one.data());
            const std::size_t at = std::size_t{index_of(m, g.below(m.s.count / 3 * 3))} * m.s.position_stride + 4 * g.below(3);
            std::memcpy(const_cast<std::uint8_t*>(n.s.position) + at, &bad, 4);
            CHECK(said(n.s) == "a place that is no number");
        }
    }
    for (const u32 parts : {kMostParts, kMostParts + 1}) {
        std::vector<float> places(3 * parts, 1.0f);
        std::vector<std::uint8_t> names(parts);
        std::vector<std::uint16_t> list;
        for (u32 k = 0; k < parts; ++k) {
            names[k] = static_cast<std::uint8_t>(200 - k);
            for (int c = 0; c < 3; ++c) list.push_back(static_cast<std::uint16_t>(k));
        }
        Source s;
        s.indices = list.data();
        s.count = static_cast<u32>(list.size());
        s.position = reinterpret_cast<const std::uint8_t*>(places.data());
        s.position_bytes = places.size() * 4;
        s.position_stride = 12;
        s.part = names.data();
        s.part_bytes = names.size();
        s.part_stride = 1;
        s.field = {0, 1, 0, 8};
        CHECK(said(s) == (parts > kMostParts ? "too many parts" : ""));
        s.field = {};  // named or not, without a field they are one
        Mesh mesh;
        CHECK(!make(s, mesh) && mesh.parts.size() == 1 && mesh.parts[0] == 0 && mesh.pieces.size() == 1);
        for (int a = 0; a < 3; ++a) CHECK(mesh.pieces[0].middle[a] == 1.0f && mesh.pieces[0].half[a] == 0.0f);
        s.position_stride = 0;  // every vertex the first
        s.position_bytes = 12;
        CHECK(said(s).empty());
        s.position_bytes = 11;
        CHECK(said(s) == "an index past the vertices");
    }
}

// What it costs (told, not judged: the machine may be busy).
void cost() {
    Rng g;
    Made m;
    build(g, m, 3, 40000, true, false, false);
    using clock = std::chrono::steady_clock;
    Mesh mesh;
    const auto t0 = clock::now();
    const char* const why = make(m.s, mesh);
    const auto t1 = clock::now();
    CHECK(!why);
    vertex_affine::Matrix one{};  // the top half of it is past the view's upper side
    float low = 1e30f, high = -1e30f;
    for (const vertex_affine::Box& b : mesh.whole) low = std::min(low, b.middle[1] - b.half[1]), high = std::max(high, b.middle[1] + b.half[1]);
    one.at[0][0] = one.sum[0][0] = 1e-6f;
    one.at[1][1] = one.sum[1][1] = 2 / (high - low);
    one.at[1][3] = -2 * low / (high - low);
    one.sum[1][3] = std::fabs(one.at[1][3]);
    one.at[3][3] = one.sum[3][3] = 1;
    std::vector<vertex_affine::Planes> planes(mesh.parts.size());
    for (auto& p : planes) CHECK(vertex_affine::planes(one, mesh.reach, p));
    std::vector<Range> kept;
    const auto ns = [](auto a, auto b) { return std::chrono::duration<double, std::nano>(b - a).count(); };
    double best = 1e30;
    for (int k = 0; k < 400; ++k) {
        kept.clear();
        const auto t2 = clock::now();
        keep(mesh, planes.data(), 0, 0, kept);
        best = std::min(best, ns(t2, clock::now()));
    }
    Screen screen;
    screen.width = 1280, screen.height = -800;
    screen.positive = screen.negative = true;
    const std::vector<Surface> surfaces(mesh.parts.size(), surface(one, screen));
    std::vector<Range> front;
    double choice = 1e30;
    for (int k = 0; k < 400; ++k) {
        front.clear();
        const auto t2 = clock::now();
        walls(mesh, surfaces.data(), 4, kept.data(), kept.size(), front);
        choice = std::min(choice, ns(t2, clock::now()));
    }
    std::printf("mesh_runs_test: %.1f ns a triangle to make, %.1f ns a piece to ask about (%zu pieces, %zu ranges), %.1f ns more to choose the walls\n",
                ns(t0, t1) / mesh.triangles, best / static_cast<double>(mesh.pieces.size()), mesh.pieces.size(), kept.size(),
                choice / static_cast<double>(mesh.pieces.size()));
    CHECK(!kept.empty() && kept[0].count < mesh.triangles * 3);  // (a side cuts it: the pieces were asked)

    build(g, m, 1, 40000, true, false, false);
    CHECK(!make(m.s, mesh));
    low = mesh.whole[0].middle[1] - mesh.whole[0].half[1], high = mesh.whole[0].middle[1] + mesh.whole[0].half[1];
    one.at[1][1] = one.sum[1][1] = 2 / (high - low);
    one.at[1][3] = -2 * low / (high - low);
    one.sum[1][3] = std::fabs(one.at[1][3]);
    CHECK(vertex_affine::planes(one, mesh.reach, planes[0]));
    const Surface face = surface(one, screen);
    double each = 1e30, both = 1e30;
    for (int k = 0; k < 400; ++k) {
        kept.clear(), front.clear();
        const auto t2 = clock::now();
        keep(mesh, planes.data(), 0, 0, kept);
        walls(mesh, &face, 4, kept.data(), kept.size(), front);
        const auto t3 = clock::now();
        kept.clear(), front.clear();
        const auto t4 = clock::now();
        choose(mesh, planes.data(), &face, 4, 0, 0, kept, &front);
        both = std::min(both, ns(t4, clock::now())), each = std::min(each, ns(t2, t3));
    }
    std::printf("mesh_runs_test: a mesh of one part (%zu pieces): %.1f ns a piece for both, one after another, %.1f ns eight at a time\n", mesh.pieces.size(),
                each / static_cast<double>(mesh.pieces.size()), both / static_cast<double>(mesh.pieces.size()));
}

}  // namespace

int main() {
    static_assert(sizeof(Piece) == 48 && sizeof(Range) == 16 && sizeof(Eight) == 320 && alignof(Eight) == 64);
    fields();
    meshes();
    choices();
    refusals();
    cost();
    if (g_failures) std::fprintf(stderr, "mesh_runs_test: %d failures\n", g_failures);
    return g_failures ? 1 : 0;
}
