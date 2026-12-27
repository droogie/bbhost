// What of a draw's mesh the GPU has to be given (draw_runs.h).
#include "host/draw_runs.h"

#include "host/gxvk_table.h"
#include "host/home_bytes.h"
#include "host/mesh_table.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <memory>

namespace draw_runs {

namespace {

using vertex_affine::Buffer;
using vertex_affine::Recipe;

// Counted by draws on several threads: each has its own numbers, never given back, and the report adds them up.
enum Count : int {
    kAsked, kTriangles, kCut, kNothing, kLeftOut, kRanges, kAll, kRecipe, kElsewhere, kElements, kMesh, kHome, kNumbers, kUnread, kUntold, kWalls, kWallRanges, kWallTriangles, kCounts
};
struct Tally {
    std::atomic<std::uint64_t> n[kCounts] = {};
    Tally* next = nullptr;
    void add(Count c, std::uint64_t by = 1) { n[c].store(n[c].load(std::memory_order_relaxed) + by, std::memory_order_relaxed); }
};
std::atomic<Tally*> g_tallies{nullptr};
Tally& tally() {
    static thread_local Tally* const mine = [] {
        auto* const t = new Tally;
        t->next = g_tallies.load(std::memory_order_relaxed);
        while (!g_tallies.compare_exchange_weak(t->next, t, std::memory_order_release, std::memory_order_relaxed)) {
        }
        return t;
    }();
    return *mine;
}

constexpr std::uint32_t kMostDwords = home_bytes::kMost / 4;
const std::uint32_t kZeros[kMostDwords] = {};

// What a thread read from the homes last: the draws of a picture share their view's, and neighbours their parts'.
struct Held {
    std::uint32_t home = 0, number = 0, dwords = 0, asked = 0;
    std::uint64_t base = 0;
    std::uint32_t words[kMostDwords];
};
constexpr std::uint32_t kHeldWays = 4;
// (By `turn`, the how manieth home of its draw it is, so that no two of one draw take the same place.)
const Held* held(const Source& s, std::uint32_t turn) {
    static thread_local const std::unique_ptr<Held[]> table(new Held[kMostHomes * kHeldWays]);
    Held& h = table[turn * kHeldWays + (s.home ^ s.home >> 7) % kHeldWays];
    const std::uint32_t dwords = std::min(s.bytes / 4, kMostDwords);
    if (h.home == s.home && h.base == s.base && h.asked >= dwords && h.dwords && gpu::homes_bytes_hold(s.home, h.number)) return &h;
    h.home = s.home;
    h.base = s.base;
    h.asked = dwords;
    h.dwords = gpu::homes_read_bytes(s.home, s.base, dwords, h.words, &h.number);
    return h.dwords ? &h : nullptr;
}

}  // namespace

int mutant() {
    static const int m = [] {
        const char* const e = std::getenv("BBHOST_MESH_RUNS_MUTANT");
        return e ? std::atoi(e) : 0;
    }();
    return m;
}

bool cut(const Draw& d, Cut& out) {
    Tally& t = tally();
    const std::uint64_t triangles = std::uint64_t{d.count / 3} * d.instances;
    t.add(kAsked);
    t.add(kTriangles, triangles);
    out.homes = 0;
    out.front.clear();
    const auto whole = [&](Count why) {
        t.add(why);
        if (why != kAll) {
            t.add(why == kRecipe ? kUnread : kUntold, triangles);
            out.front.clear();
        }
        out.ranges.clear();
        out.homes = 0;
        return false;
    };
    const Recipe* const r = recipe_table::find(*d.stage, *d.shape);
    if (!r) return whole(kRecipe);
    for (std::uint32_t m = r->buffers; m; m &= m - 1)
        if (d.constants[__builtin_ctz(m)].kind == Source::kUnknown) return whole(kElsewhere);

    mesh_table::Draw mesh;
    const auto element = [&](int location, mesh_table::Element& to) -> const Element* {
        if (static_cast<std::uint32_t>(location) >= kMostElements) return nullptr;
        const Element& e = d.elements[location];
        to = {e.buffer, e.at, e.stride};
        return e.buffer ? &e : nullptr;
    };
    const Element* const position = element(r->position, mesh.position);
    if (!position || !mesh_runs::holds_position(position->dfmt)) return whole(kElements);
    if (r->part >= 0) {
        const Element* const part = element(r->part, mesh.part);
        if (!part) return whole(kElements);
        mesh.field = mesh_runs::part_field(part->dfmt, part->packed, r->part_dword, r->part_shift, r->part_bits);
        if (!mesh.field.bytes) return whole(kElements);
    }
    mesh.indices = d.indices;
    mesh.at = d.at;
    mesh.count = d.count;
    mesh.wide = d.wide;
    mesh.base = d.base;
    const mesh_runs::Mesh* const runs = mesh_table::find(mesh);
    if (!runs) return whole(kMesh);

    Buffer bytes[kMostBuffers];
    for (std::uint32_t m = r->buffers; m; m &= m - 1) {
        const int k = __builtin_ctz(m);
        const Source& s = d.constants[k];
        if (s.kind == Source::kZero) {
            bytes[k] = {kZeros, std::min(s.bytes / 4, kMostDwords)};
        } else if (s.kind == Source::kMemory) {
            bytes[k] = {reinterpret_cast<const void*>(static_cast<std::uintptr_t>(s.base)), s.bytes / 4};
        } else {
            const Held* const h = out.homes < kMostHomes ? held(s, out.homes) : nullptr;
            if (!h) return whole(kHome);
            bytes[k] = {h->words, std::min(h->dwords, s.bytes / 4)};
            out.home[out.homes++] = {s.home, h->number};
        }
    }
    out.ranges.clear();
    vertex_affine::Planes sides[mesh_runs::kMostParts];
    mesh_runs::Surface surfaces[mesh_runs::kMostParts];
    for (std::uint32_t instance = 0; instance < d.instances; ++instance) {
        for (std::size_t k = 0; k < runs->parts.size() && (!instance || r->by_instance); ++k) {
            vertex_affine::Matrix m;
            if (!vertex_affine::evaluate(*r, bytes, runs->parts[k], instance, m)) return whole(kNumbers);
            if (d.wall > 0) surfaces[k] = mesh_runs::surface(m, d.screen);
            if (mutant() == 1 || mutant() == 3)
                for (float& w : m.at[3]) w *= mutant() == 1 ? 0.8f : 0.99f;
            if (!vertex_affine::planes(m, runs->reach, sides[k])) return whole(kNumbers);
        }
        const std::size_t before = out.ranges.size();
        mesh_runs::keep(*runs, sides, d.base, instance, out.ranges);
        if (d.wall > 0) mesh_runs::walls(*runs, surfaces, d.wall, out.ranges.data() + before, out.ranges.size() - before, out.front);
    }
    if (out.front.size() > kMostRanges) out.front.clear();
    if (!out.front.empty()) {
        std::uint64_t walls = 0;
        for (const mesh_runs::Range& x : out.front) walls += x.count / 3;
        t.add(kWalls);
        t.add(kWallRanges, out.front.size());
        t.add(kWallTriangles, walls);
    }
    std::uint64_t kept = 0;
    for (const mesh_runs::Range& x : out.ranges) kept += x.count / 3;
    if (kept == triangles || out.ranges.size() > kMostRanges) return whole(kAll);
    t.add(kept ? kCut : kNothing);
    t.add(kLeftOut, triangles - kept);
    t.add(kRanges, out.ranges.size());
    return true;
}

Counts counts() {
    std::uint64_t n[kCounts] = {};
    for (const Tally* t = g_tallies.load(std::memory_order_acquire); t; t = t->next)
        for (int k = 0; k < kCounts; ++k) n[k] += t->n[k].load(std::memory_order_relaxed);
    Counts c;
    c.asked = n[kAsked];
    c.triangles = n[kTriangles];
    c.cut = n[kCut];
    c.nothing = n[kNothing];
    c.left_out = n[kLeftOut];
    c.ranges = n[kRanges];
    c.all = n[kAll];
    c.recipe = n[kRecipe];
    c.elsewhere = n[kElsewhere];
    c.elements = n[kElements];
    c.mesh = n[kMesh];
    c.home = n[kHome];
    c.numbers = n[kNumbers];
    c.unread = n[kUnread];
    c.untold = n[kUntold];
    c.walls = n[kWalls];
    c.wall_ranges = n[kWallRanges];
    c.wall_triangles = n[kWallTriangles];
    return c;
}

std::string report() {
    using ull = unsigned long long;
    const Counts c = counts();
    if (!c.asked) return {};
    const auto of = [](std::uint64_t part, std::uint64_t all) { return all ? 100.0 * static_cast<double>(part) / static_cast<double>(all) : 0.0; };
    char b[640];
    std::snprintf(b, sizeof b,
                  "meshes' triangles outside the view: %.1f M left out of the %.1f M (%.1f%%) in %llu draws asked about; %llu cut (%.1f ranges each), "
                  "%llu with nothing left, %llu that may be seen whole; drawn whole for want of a recipe %llu (%.1f M), the constants' bytes %llu (a "
                  "home's %llu), the vertices' buffers %llu, the mesh %llu, a matrix %llu (%.1f M)",
                  static_cast<double>(c.left_out) / 1e6, static_cast<double>(c.triangles) / 1e6, of(c.left_out, c.triangles), static_cast<ull>(c.asked),
                  static_cast<ull>(c.cut), c.cut ? static_cast<double>(c.ranges) / static_cast<double>(c.cut) : 0.0, static_cast<ull>(c.nothing),
                  static_cast<ull>(c.all), static_cast<ull>(c.recipe), static_cast<double>(c.unread) / 1e6, static_cast<ull>(c.elsewhere + c.home),
                  static_cast<ull>(c.home), static_cast<ull>(c.elements), static_cast<ull>(c.mesh), static_cast<ull>(c.numbers),
                  static_cast<double>(c.untold) / 1e6);
    return b;
}

std::string lately() {
    static Counts was;
    const Counts now = counts();
    const std::uint64_t asked = now.asked - was.asked;
    if (!asked) return {};
    const auto k = [](std::uint64_t to, std::uint64_t from) { return static_cast<unsigned long long>((to - from) / 1000); };
    char b[400];
    std::snprintf(b, sizeof b,
                  "meshes' triangles outside the view: %llu k left out of %llu k in %llu draws; %llu cut into %llu ranges, %llu with nothing left; "
                  "%llu k in draws without a recipe, %llu k in others that could not be told",
                  k(now.left_out, was.left_out), k(now.triangles, was.triangles), static_cast<unsigned long long>(asked),
                  static_cast<unsigned long long>(now.cut - was.cut), static_cast<unsigned long long>(now.ranges - was.ranges),
                  static_cast<unsigned long long>(now.nothing - was.nothing), k(now.unread, was.unread), k(now.untold, was.untold));
    was = now;
    return b;
}

}  // namespace draw_runs
