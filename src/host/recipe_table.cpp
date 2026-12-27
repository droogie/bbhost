// The recipes of the vertex stages, kept by the pipelines that draw with them (recipe_table.h).
#include "host/recipe_table.h"

#include "host/mesh_thread.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>
#include <utility>

namespace recipe_table {

namespace {

using vertex_affine::Recipe;
using vertex_affine::Shape;

struct Variant {
    Shape shape;
    Recipe recipe;  // no good, it still says which words of the shape it was refused over
    bool good = false;
    const Variant* next = nullptr;
};

struct Tally {
    std::atomic<std::uint64_t> stages{0}, read{0}, good{0}, past{0}, ns{0};
};
Tally g_n;
std::mutex g_whys_mu;
std::map<std::string, std::uint64_t> g_whys;  // under it: why there is none

bool same(std::uint32_t words, const std::uint32_t (&a)[16], const std::uint32_t (&b)[16]) {
    for (; words; words &= words - 1) {
        const int k = __builtin_ctz(words);
        if (a[k] != b[k]) return false;
    }
    return true;
}
const Variant* held(const Variant* v, const Shape& s) {
    for (; v; v = v->next) {
        if (same(v->recipe.formats_read, v->shape.vertex_formats, s.vertex_formats) && same(v->recipe.strides_read, v->shape.cb_stride, s.cb_stride) &&
            same(v->recipe.w3_read, v->shape.cb_w3, s.cb_w3))
            return v;
    }
    return nullptr;
}

}  // namespace

struct Stage {
    Words words;
    std::vector<std::uint32_t> bindings;
    std::atomic<const Variant*> first{nullptr};  // bb-meshes adds to them
    std::atomic<std::uint32_t> made{0};          // how many they are
    std::atomic<bool> asked{false};              // one is being read: for `wanted`, written by who set this
    Shape wanted;
};

namespace {

// On bb-meshes.
void read(void* with) {
    Stage& s = *static_cast<Stage*>(with);
    const Variant* const first = s.first.load(std::memory_order_relaxed);
    if (!held(first, s.wanted)) {  // (another draw may have asked for the same just before)
        const auto from = std::chrono::steady_clock::now();
        auto* const v = new Variant;
        v->shape = s.wanted;
        v->next = first;
        std::string why = "its words are not to be had";
        const std::vector<std::uint32_t> words = s.words();
        v->good = !words.empty() && vertex_affine::read(words, s.bindings, v->shape, v->recipe, &why);
        s.first.store(v, std::memory_order_release);
        s.made.fetch_add(1, std::memory_order_relaxed);
        g_n.read.fetch_add(1, std::memory_order_relaxed);
        if (v->good) {
            g_n.good.fetch_add(1, std::memory_order_relaxed);
        } else {
            std::lock_guard<std::mutex> lk(g_whys_mu);
            ++g_whys[why];
        }
        g_n.ns.fetch_add(static_cast<std::uint64_t>(std::chrono::nanoseconds(std::chrono::steady_clock::now() - from).count()),
                         std::memory_order_relaxed);
    }
    s.asked.store(false, std::memory_order_release);
}

}  // namespace

Stage* make(Words words, std::vector<std::uint32_t> bindings) {
    auto* const s = new Stage;
    s->words = std::move(words);
    s->bindings = std::move(bindings);
    g_n.stages.fetch_add(1, std::memory_order_relaxed);
    return s;
}

void drop(Stage* s) {
    g_n.stages.fetch_sub(1, std::memory_order_relaxed);
    delete s;
}

const Recipe* find(Stage& s, const Shape& shape) {
    if (const Variant* const v = held(s.first.load(std::memory_order_acquire), shape)) return v->good ? &v->recipe : nullptr;
    if (s.asked.load(std::memory_order_relaxed)) return nullptr;
    if (s.made.load(std::memory_order_relaxed) >= kMost) {
        g_n.past.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    if (s.asked.exchange(true, std::memory_order_acquire)) return nullptr;
    s.wanted = shape;
    mesh_thread::later(&read, &s);
    return nullptr;
}

Counts counts() {
    const auto of = [](const std::atomic<std::uint64_t>& a) { return a.load(std::memory_order_relaxed); };
    Counts c;
    c.stages = of(g_n.stages);
    c.read = of(g_n.read);
    c.good = of(g_n.good);
    c.past = of(g_n.past);
    c.ns = of(g_n.ns);
    return c;
}

std::string report() {
    using ull = unsigned long long;
    const Counts c = counts();
    if (!c.stages) return {};
    std::string whys;
    {
        std::lock_guard<std::mutex> lk(g_whys_mu);
        for (const auto& [why, n] : g_whys) whys += (whys.empty() ? ": " : ", ") + why + " " + std::to_string(n);
    }
    char b[256];
    std::snprintf(b, sizeof b, "vertex stages read for where they put a mesh: %llu, in %llu shapes (%.1f ms), %llu with a recipe, %llu without",
                  static_cast<ull>(c.stages), static_cast<ull>(c.read), static_cast<double>(c.ns) / 1e6, static_cast<ull>(c.good),
                  static_cast<ull>(c.read - c.good));
    std::string line = b + whys;
    if (c.past) line += "; draws of a fifth shape " + std::to_string(c.past);
    return line;
}

}  // namespace recipe_table
