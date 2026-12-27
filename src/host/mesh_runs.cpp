// A mesh's runs of triangles and their boxes, and the ones a draw keeps (host/mesh_runs.h).
#include "host/mesh_runs.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace mesh_runs {

using vertex_affine::Box;
using vertex_affine::F4;

namespace {

// Components and their width in bits, by data format: those whose attribute holds one a channel (host/vertex_plan.h
// vertex_format).
struct Components {
    std::uint8_t count, bits;
};
Components components_of(std::uint32_t dfmt) {
    switch (dfmt) {
    case 1: return {1, 8};
    case 2: return {1, 16};
    case 3: return {2, 8};
    case 4: return {1, 32};
    case 5: return {2, 16};
    case 10: return {4, 8};
    case 11: return {2, 32};
    case 12: return {4, 16};
    case 13: return {3, 32};
    case 14: return {4, 32};
    default: return {0, 0};
    }
}

// How many vertices of `need` bytes, `stride` apart, `bytes` bytes hold.
std::uint64_t room(std::size_t bytes, std::uint32_t need, std::uint32_t stride) {
    if (bytes < need) return 0;
    return stride ? (bytes - need) / stride + 1 : ~std::uint64_t{0};
}

constexpr float kFar = std::numeric_limits<float>::infinity();
struct Extent {
    F4 low = {kFar, kFar, kFar, kFar}, high = {-kFar, -kFar, -kFar, -kFar};
    double cross[3] = {}, off = 0;  // Piece's
    void take(const F4& from, const F4& to) {
        low = from < low ? from : low;
        high = to > high ? to : high;
    }
};

// The box around an extent. The middle and the half are rounded, so the half is taken from the middle as it came out, and up.
Box box_of(const Extent& e) {
    Box b;
    for (int k = 0; k < 3; ++k) {
        const double low = e.low[k], high = e.high[k];
        b.middle[k] = static_cast<float>((low + high) * 0.5);
        const double m = b.middle[k];
        const float half = static_cast<float>(std::max(high - m, m - low));
        b.half[k] = low == high ? 0.0f : std::nextafter(half, kFar);
    }
    return b;
}

// Whether no side of the screen reaches into the box: then none of what is in it lies past one.
bool inside(const vertex_affine::Planes& p, const Box& b) {
    using vertex_affine::all;
    const F4 least = all(b.middle[0]) * p.nx + all(b.middle[1]) * p.ny + all(b.middle[2]) * p.nz + p.d  // the nearest corner to each
                     - all(b.half[0]) * p.ax - all(b.half[1]) * p.ay - all(b.half[2]) * p.az;
    return least[0] > 0.0f && least[1] > 0.0f && least[2] > 0.0f && least[3] > 0.0f;
}

}  // namespace

Field part_field(std::uint32_t dfmt, bool packed, std::uint32_t dword, std::uint32_t shift, std::uint32_t bits) {
    const Components c = components_of(dfmt);
    std::uint32_t byte = 0, width = 0;  // the dword's own bytes in the element, and how many bits of it they fill
    if (packed) {
        const std::uint32_t all = c.count * c.bits / 8u;
        byte = dword * 4;
        width = byte < all ? std::min(all - byte, 4u) * 8 : 0;
    } else if (dword < c.count) {
        byte = dword * c.bits / 8u;
        width = c.bits;
    }
    if (shift >= width || !bits) return {};
    bits = std::min(bits, width - shift);
    byte += shift / 8;
    shift %= 8;
    return {static_cast<std::uint8_t>(byte), static_cast<std::uint8_t>((shift + bits + 7) / 8), static_cast<std::uint8_t>(shift),
            static_cast<std::uint8_t>(bits)};
}

bool holds_position(std::uint32_t dfmt) { return dfmt == 13 || dfmt == 14; }

const char* make(const Source& s, Mesh& out) {
    out = {};
    const std::uint32_t triangles = s.count / 3;
    if (!triangles) return "no triangle";
    std::uint64_t vertices = room(s.position_bytes, 12, s.position_stride);
    const Field f = s.field;
    if (f.bytes) vertices = std::min(vertices, room(s.part_bytes, f.byte + f.bytes, s.part_stride));
    const std::uint32_t mask = f.bits > 31 ? ~0u : (1u << f.bits) - 1;
    const auto* narrow = static_cast<const std::uint8_t*>(s.indices);

    out.triangles = triangles;
    out.pieces.reserve(triangles / kRun + 1);
    std::vector<Extent> whole;
    Extent now[kMostParts];                 // this run's, by the part's place in out.parts
    std::uint32_t run_of[kMostParts] = {};  // 1 + the last run that part was met in
    std::uint32_t met[kMostParts];          // the parts of this run, in the order they came
    F4 nothing = {0, 0, 0, 0};              // stays 0 while every number is finite
    for (std::uint32_t run = 0; run * kRun < triangles; ++run) {
        std::uint32_t parts = 0, last = 0, number = 0;
        const std::uint32_t first = run * kRun * 3, end = std::min(triangles, (run + 1) * kRun) * 3;
        F4 corner[3];
        std::uint32_t of[3];
        for (std::uint32_t i = first; i < end; ++i) {
            std::int64_t v = 0;
            if (s.wide) {
                std::uint32_t w;
                std::memcpy(&w, narrow + std::size_t{i} * 4, 4);
                v = w;
            } else {
                std::uint16_t w;
                std::memcpy(&w, narrow + std::size_t{i} * 2, 2);
                v = w;
            }
            v += s.base;
            if (v < 0 || static_cast<std::uint64_t>(v) >= vertices) return "an index past the vertices";
            const auto at = static_cast<std::size_t>(v);
            std::uint32_t named = 0;
            if (f.bytes) {
                std::memcpy(&named, s.part + at * s.part_stride + f.byte, f.bytes);
                named = named >> f.shift & mask;
            }
            if (i == first || named != number) {
                number = named;
                for (last = 0; last < out.parts.size() && out.parts[last] != named; ++last) {}
                if (last == out.parts.size()) {
                    if (last == kMostParts) return "too many parts";
                    out.parts.push_back(named);
                    whole.emplace_back();
                }
            }
            F4 p = {0, 0, 0, 0};
            std::memcpy(&p, s.position + at * s.position_stride, 12);
            nothing = nothing + p * 0.0f;
            if (run_of[last] != run + 1) {
                run_of[last] = run + 1;
                met[parts++] = last;
                now[last] = {};
            }
            now[last].take(p, p);
            corner[i % 3] = p;
            of[i % 3] = last;
            if (i % 3 != 2 || of[0] != last || of[1] != last) continue;
            const F4 a = corner[0];
            double b[3], c[3];
            for (int k = 0; k < 3; ++k) b[k] = double{corner[1][k]} - a[k], c[k] = double{p[k]} - a[k];
            const double x = b[1] * c[2] - b[2] * c[1], y = b[2] * c[0] - b[0] * c[2], z = b[0] * c[1] - b[1] * c[0];
            Extent& e = now[last];
            e.cross[0] += x;
            e.cross[1] += y;
            e.cross[2] += z;
            e.off += x * a[0] + y * a[1] + z * a[2];
        }
        if (nothing[0] != 0.0f || nothing[1] != 0.0f || nothing[2] != 0.0f) return "a place that is no number";
        for (std::uint32_t k = 0; k < parts; ++k) {
            const Extent& e = now[met[k]];
            const Box b = box_of(e);
            out.pieces.push_back({{b.middle[0], b.middle[1], b.middle[2]}, met[k], {b.half[0], b.half[1], b.half[2]}, run,
                                  {static_cast<float>(e.cross[0]), static_cast<float>(e.cross[1]), static_cast<float>(e.cross[2])}, static_cast<float>(e.off)});
            for (int a = 0; a < 3; ++a) out.reach[a] = std::max(out.reach[a], std::fabs(b.middle[a]) + b.half[a]);
            whole[met[k]].take(e.low, e.high);
        }
    }
    for (const Extent& e : whole) {
        out.whole.push_back(box_of(e));
        for (int a = 0; a < 3; ++a) out.reach[a] = std::max(out.reach[a], std::fabs(out.whole.back().middle[a]) + out.whole.back().half[a]);
    }
    return nullptr;
}

void keep(const Mesh& m, const vertex_affine::Planes* planes, std::int32_t base, std::uint32_t instance, std::vector<Range>& out) {
    const std::size_t before = out.size();
    unsigned off = 15;                      // the sides all of it lies past
    bool seen[kMostParts], every = true;    // the parts no side cuts: none of their pieces has to be asked about
    for (std::size_t k = 0; k < m.parts.size(); ++k) {
        const unsigned past = vertex_affine::past(planes[k], m.whole[k].middle, m.whole[k].half);
        off &= past;
        seen[k] = !past && inside(planes[k], m.whole[k]);
        every = every && seen[k];
    }
    const std::uint32_t end = m.triangles * 3;
    if (off) return;
    if (every) {
        out.push_back({0, end, base, instance});
        return;
    }
    for (std::size_t i = 0; i < m.pieces.size();) {
        const std::uint32_t run = m.pieces[i].run;
        for (off = 15; i < m.pieces.size() && m.pieces[i].run == run; ++i) {
            const Piece& p = m.pieces[i];
            off &= seen[p.part] ? 0 : vertex_affine::past(planes[p.part], p.middle, p.half);
        }
        if (off) continue;
        const std::uint32_t first = run * kRun * 3, after = std::min(end, first + kRun * 3);
        if (out.size() > before && out.back().first + out.back().count == first) out.back().count = after - out.back().first;
        else out.push_back({first, after - first, base, instance});
    }
}

Surface surface(const vertex_affine::Matrix& m, const Screen& s) {
    // With x, y and w the rows of the matrix that give a vertex those, and the triangle a, b, c: the determinant of its three
    // vertices' x, y and w is linear in (b - a) x (c - a) and that times a, by the determinants of the rows' columns; divided
    // by its three w's it is the determinant of the points it has on the screen, which is -2 areas as Vulkan counts them
    // (y down), in units of half the viewport each way.
    const auto minor = [&](int a, int b, int c) {
        const float *const x = m.at[0], *const y = m.at[1], *const w = m.at[3];
        return double{x[a]} * (double{y[b]} * w[c] - double{y[c]} * w[b]) - double{x[b]} * (double{y[a]} * w[c] - double{y[c]} * w[a]) +
               double{x[c]} * (double{y[a]} * w[b] - double{y[b]} * w[a]);
    };
    const double by = -double{s.width} * s.height / 8;
    return {{static_cast<float>(minor(1, 2, 3) * by), static_cast<float>(-minor(0, 2, 3) * by), static_cast<float>(minor(0, 1, 3) * by),
             static_cast<float>(minor(0, 1, 2) * by)},
            {m.at[3][0], m.at[3][1], m.at[3][2], m.at[3][3]},
            s.positive,
            s.negative};
}

void walls(const Mesh& m, const Surface* surfaces, float least, const Range* kept, std::size_t n, std::vector<Range>& out) {
    const std::size_t before = out.size();
    for (const Range* r = kept; r != kept + n; ++r) {
        const std::uint32_t end = r->first + r->count;
        auto p = std::lower_bound(m.pieces.begin(), m.pieces.end(), r->first / (3 * kRun), [](const Piece& a, std::uint32_t run) { return a.run < run; });
        while (p != m.pieces.end() && p->run * 3 * kRun < end) {
            const std::uint32_t run = p->run, first = run * 3 * kRun, count = std::min(end - first, 3 * kRun);
            float filled = 0;
            for (; p != m.pieces.end() && p->run == run; ++p) filled += pixels(*p, surfaces[p->part]);
            if (!(filled * 3 >= least * static_cast<float>(count))) continue;
            if (out.size() > before && out.back().first + out.back().count == first) out.back().count += count;
            else out.push_back({first, count, r->base, r->instance});
        }
    }
}

}  // namespace mesh_runs
