// The recipes kept by the pipelines (host/recipe_table.h): a draw gets the one its own shape makes of the stage, or none.
// Played with the real thread that reads them; what reading a module gives (vertex_affine::read) is made up here, by rules the
// test knows, so that a recipe says which stage and which shape it was read from.
#include "host/mesh_thread.h"
#include "host/recipe_table.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

// The platform's (core/portable.h), as far as the thread needs it.
void host_thread_set_name(const char*) {}
void host_thread_below_normal() {}

namespace {

std::atomic<int> g_fail{0};
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c) && g_fail.fetch_add(1) < 12) {                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
        }                                                                 \
    } while (0)

using u32 = std::uint32_t;
using vertex_affine::Recipe;
using vertex_affine::Shape;

// A stage's words here: its number, the words of the shape it reads (formats, strides, words 3), and the sum of them it has no
// recipe for modulo five (5: it has one for all).
std::vector<u32> stage_words(u32 number, u32 formats, u32 strides, u32 w3, u32 none = 5) { return {number, formats, strides, w3, none}; }
u32 sum_of(const std::vector<u32>& w, const Shape& s) {
    u32 sum = 0;
    for (u32 k = 0; k < 16; ++k) {
        if ((w[1] >> k) & 1) sum = sum * 31 + s.vertex_formats[k];
        if ((w[2] >> k) & 1) sum = sum * 31 + s.cb_stride[k];
        if ((w[3] >> k) & 1) sum = sum * 31 + s.cb_w3[k];
    }
    return sum;
}
std::atomic<int> g_reads{0};

struct Rng {
    std::mt19937 g;
    explicit Rng(u32 seed) : g(seed) {}
    u32 below(u32 n) { return static_cast<u32>(g() % n); }
};

}  // namespace

namespace vertex_affine {
bool read(const std::vector<u32>& w, const std::vector<u32>& bindings, const Shape& shape, Recipe& out, std::string* why) {
    g_reads.fetch_add(1);
    out = {};
    out.formats_read = w[1];
    out.strides_read = w[2];
    out.w3_read = w[3];
    const u32 sum = sum_of(w, shape);
    if (bindings != std::vector<u32>{w[0], 112}) *why = "other bindings";
    else if (sum % 5 == w[4]) *why = "such a shape";
    else {
        out.constants = {{static_cast<float>(w[0])}};
        out.wholes = {{sum, w[0]}};
        return true;
    }
    return false;
}
}  // namespace vertex_affine

namespace {

recipe_table::Stage* stage_of(std::vector<u32> words) {
    const std::vector<u32> bindings = {words[0], 112};
    return recipe_table::make([words = std::move(words)] { return words; }, bindings);
}
bool is_of(const Recipe* r, const std::vector<u32>& w, const Shape& s) { return r && r->wholes.size() == 1 && r->wholes[0].buffer == sum_of(w, s) && r->wholes[0].at == w[0]; }

void steps() {
    using recipe_table::counts;
    using recipe_table::find;
    CHECK(recipe_table::report().empty());
    const std::vector<u32> w = stage_words(1, 0x9, 0x2, 0x8000);
    recipe_table::Stage* const s = stage_of(w);
    Shape a;
    for (u32 k = 0; k < 16; ++k) a.vertex_formats[k] = 100 + k, a.cb_stride[k] = 200 + k, a.cb_w3[k] = 300 + k;
    CHECK(!find(*s, a));
    mesh_thread::settle();
    const Recipe* const r = find(*s, a);
    CHECK(is_of(r, w, a) && find(*s, a) == r && g_reads == 1);
    // A word it doesn't read changes nothing; each it reads makes another.
    Shape b = a;
    for (u32 k = 0; k < 16; ++k) {
        if (k != 0 && k != 3) b.vertex_formats[k] = 1;
        if (k != 1) b.cb_stride[k] = 2;
        if (k != 15) b.cb_w3[k] = 3;
    }
    CHECK(find(*s, b) == r);
    Shape others[4] = {a, a, a, a};
    others[0].vertex_formats[3] = 7;
    others[1].cb_stride[1] = 7;
    others[2].cb_w3[15] = 7;
    others[3].vertex_formats[0] = 7;
    for (int k = 0; k < 3; ++k) {
        CHECK(!find(*s, others[k]));
        mesh_thread::settle();
        CHECK(is_of(find(*s, others[k]), w, others[k]) && find(*s, others[k]) != r);
    }
    // One shape too many: whole, and nothing more is read for it.
    CHECK(g_reads == 4 && counts().past == 0);
    CHECK(!find(*s, others[3]));
    mesh_thread::settle();
    CHECK(!find(*s, others[3]) && g_reads == 4 && counts().past == 2);
    CHECK(find(*s, a) == r);
    for (int k = 0; k < 3; ++k) CHECK(is_of(find(*s, others[k]), w, others[k]));
    CHECK(counts().stages == 1 && counts().read == 4 && counts().good == 4);

    // A stage without a recipe for one shape has one for another; what it was refused over is remembered like the rest.
    const std::vector<u32> half = stage_words(2, 0x1, 0, 0, 3);
    recipe_table::Stage* const h = stage_of(half);
    Shape no, yes;
    no.vertex_formats[0] = 13;
    yes.vertex_formats[0] = 14;
    for (int round = 0; round < 3; ++round) {
        CHECK(!find(*h, no));
        mesh_thread::settle();
        CHECK(!find(*h, no));
    }
    CHECK(g_reads == 5);
    CHECK(!find(*h, yes));
    mesh_thread::settle();
    CHECK(is_of(find(*h, yes), half, yes) && !find(*h, no) && g_reads == 6);

    // An edited shader has no words: whole in every shape, asked once.
    int asked = 0;
    recipe_table::Stage* const none = recipe_table::make([&asked] { return ++asked, std::vector<u32>{}; }, {});
    for (const Shape& x : others) {
        CHECK(!find(*none, x));
        mesh_thread::settle();
        CHECK(!find(*none, x));
    }
    CHECK(asked == 1 && g_reads == 6);
    recipe_table::drop(stage_of(w));
    CHECK(counts().stages == 3);
    const std::string line = recipe_table::report();
    CHECK(line.find("mesh: 3, in 7 shapes") != std::string::npos && line.find("5 with a recipe, 2 without: its words are not to be had 1, such a shape 1") != std::string::npos);
    CHECK(line.find("draws of a fifth shape 2") != std::string::npos);
}

// Two draws of the same new shape at once: it is read once, whoever comes when.
void once_each() {
    const std::vector<u32> w = stage_words(3, 0x1, 0, 0);
    std::atomic<bool> go{false};
    static std::atomic<bool> hold{true};
    mesh_thread::later([](void*) { while (hold.load()) std::this_thread::yield(); }, nullptr);  // (bb-meshes busy meanwhile)
    static std::vector<std::intptr_t> order;  // (bb-meshes')
    for (std::intptr_t k = 0; k < 5; ++k) mesh_thread::later([](void* n) { order.push_back(reinterpret_cast<std::intptr_t>(n)); }, reinterpret_cast<void*>(k));
    recipe_table::Stage* const s = stage_of(w);
    const int before = g_reads;
    Shape a, b;
    a.vertex_formats[0] = 1;
    b.vertex_formats[0] = 2;
    std::vector<std::thread> t;
    for (int k = 0; k < 4; ++k)
        t.emplace_back([&] {
            while (!go.load()) std::this_thread::yield();
            for (int n = 0; n < 1000; ++n) CHECK(!recipe_table::find(*s, a) && !recipe_table::find(*s, b));
        });
    go = true;
    for (std::thread& x : t) x.join();
    hold = false;
    mesh_thread::settle();
    CHECK(g_reads == before + 1);
    CHECK((order == std::vector<std::intptr_t>{0, 1, 2, 3, 4}));
    for (int n = 0; n < 2; ++n) {
        recipe_table::find(*s, a);
        recipe_table::find(*s, b);
        mesh_thread::settle();
    }
    CHECK(g_reads == before + 2 && is_of(recipe_table::find(*s, a), w, a) && is_of(recipe_table::find(*s, b), w, b));
}

// A draw that finds nothing, and asks when another's asking has just been answered: it isn't read again. Each stage
// waits for all five threads in turn, so a machine with no processor to spare does what it can in 20 seconds.
void late(int stages) {
    constexpr int kOver = -2;
    const int before = g_reads;
    std::atomic<int> round{-1}, done{0};
    std::atomic<recipe_table::Stage*> stage{nullptr};
    const Shape a;
    std::vector<std::thread> t;
    for (int k = 0; k < 4; ++k)
        t.emplace_back([&] {
            for (int n = 0;; ++n) {
                for (int now; (now = round.load()) != n; std::this_thread::yield())
                    if (now == kOver) return;
                recipe_table::Stage& s = *stage.load();
                while (!recipe_table::find(s, a)) {
                }
                done.fetch_add(1);
            }
        });
    int n = 0;
    for (const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(20); n < stages && std::chrono::steady_clock::now() < end; ++n) {
        stage = stage_of(stage_words(4, 1, 0, 0));
        done = 0;
        round = n;
        while (done.load() < 4) std::this_thread::yield();
    }
    round = kOver;
    for (std::thread& x : t) x.join();
    mesh_thread::settle();
    CHECK(n > 0 && g_reads == before + n);
}

// Many draws at once, of many stages in several shapes, more than one is kept for in some.
void storm(int draws) {
    struct Of {
        std::vector<u32> words;
        recipe_table::Stage* stage;
        u32 shapes;
    };
    std::vector<Of> all;
    Rng g(20261224);
    for (u32 k = 0; k < 300; ++k) {
        const u32 formats = 1u << g.below(16), strides = g.below(3) ? 0 : 1u << g.below(16), w3 = g.below(3) ? 0 : 1u << g.below(16);
        std::vector<u32> w = stage_words(1000 + k, formats, strides, w3, g.below(6));
        recipe_table::Stage* const s = stage_of(w);
        const u32 shapes = 1 + g.below(6);
        all.push_back({std::move(w), s, shapes});
    }
    const auto shape_of = [](u32 n) {
        Shape s;
        for (u32 k = 0; k < 16; ++k) s.vertex_formats[k] = n * 3 + k, s.cb_stride[k] = n * 5 + k, s.cb_w3[k] = n * 7 + k;
        return s;
    };
    std::atomic<unsigned long long> got{0}, none{0};
    std::vector<std::thread> t;
    for (u32 k = 0; k < 6; ++k)
        t.emplace_back([&, k] {
            Rng r(k + 1);
            for (int n = 0; n < draws; ++n) {
                const Of& o = all[std::min<u32>(r.below(300), static_cast<u32>(n) / 40)];
                const Shape s = shape_of(r.below(o.shapes));
                const Recipe* const x = recipe_table::find(*o.stage, s);
                CHECK(!x || is_of(x, o.words, s));
                (x ? got : none).fetch_add(1, std::memory_order_relaxed);
            }
        });
    for (std::thread& x : t) x.join();
    // All asked for by now: each stage of at most four shapes has the right answer for each.
    for (int round = 0; round < 6; ++round) {
        for (const Of& o : all)
            for (u32 n = 0; n < o.shapes; ++n) recipe_table::find(*o.stage, shape_of(n));
        mesh_thread::settle();
    }
    u32 refused = 0, whole = 0;
    for (const Of& o : all) {
        u32 with = 0;
        for (u32 n = 0; n < o.shapes; ++n) {
            const Shape s = shape_of(n);
            const Recipe* const x = recipe_table::find(*o.stage, s);
            const bool has = sum_of(o.words, s) % 5 != o.words[4];
            CHECK(!x || (has && is_of(x, o.words, s)));
            with += x != nullptr;
            if (o.shapes <= recipe_table::kMost) {
                CHECK(!x == !has);
                refused += !has;
            } else {
                whole += !x;
            }
        }
        CHECK(with <= recipe_table::kMost);
    }
    CHECK(refused > 20 && whole > 50 && got > none);
    std::printf("recipe_table_test: %llu draws with a recipe, %llu without; %s\n", got.load(), none.load(), recipe_table::report().c_str());
}

}  // namespace

int main(int argc, char** argv) {
    steps();
    once_each();
    const int draws = argc > 1 ? std::atoi(argv[1]) : 200000;
    late(draws / 10);
    storm(draws);
    if (g_fail) std::printf("recipe_table_test: %d failures\n", g_fail.load());
    return g_fail ? 1 : 0;
}
