// The scene's copy left out of the views nobody reads it in (engine/scene_copy.h),
// against a model of what the game does: renderers in the layout the game gives
// them, their views recorded and played in every order the game can bring about,
// and a texture whose contents are the number of the view last copied into it. A
// draw that takes the texture must find what it finds with every copy made; and
// where a view is recorded whole before its copy's turn, a copy no draw takes is
// left out.
#include "engine/scene_copy.h"
#include "engine/unread_maps.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {
int g_failures = 0;
#define CHECK(x)                                                         \
    do {                                                                 \
        if (!(x)) {                                                      \
            if (g_failures < 20) std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); \
            ++g_failures;                                                \
        }                                                                \
    } while (0)

// A renderer as the game lays it out: +0x1060 a texture object, whose +0x48 is
// its view, whose +0x10 begins the descriptor: the memory's address >> 8.
struct Model {
    alignas(16) std::uint8_t renderer[0x1100] = {};
    alignas(16) std::uint8_t texture[0x80] = {};
    alignas(16) std::uint8_t view[0x40] = {};
    std::uint64_t memory = 0;
    explicit Model(std::uint64_t at) { give(at); }
    void give(std::uint64_t at) {  // a texture of its own at `at`; 0: none
        memory = at;
        const std::uint64_t t = at ? reinterpret_cast<std::uintptr_t>(texture) : 0, v = reinterpret_cast<std::uintptr_t>(view);
        const std::uint32_t w = static_cast<std::uint32_t>(at >> 8);
        std::memcpy(renderer + 0x1060, &t, 8);
        std::memcpy(texture + 0x48, &v, 8);
        std::memcpy(view + 0x10, &w, 4);
    }
    std::uint32_t word() const { return static_cast<std::uint32_t>(memory >> 8); }
};

// What the command processor walks.
struct Op {
    enum { kCopy, kDraw } kind;
    std::uint64_t memory;     // the copy's destination, the draw's texture
    std::uint64_t picture;    // the copy's source: a number of its own
    std::uint64_t turn;
};

struct Screen {
    std::map<std::uint64_t, std::uint64_t> as_game, ours;  // each texture's picture
    std::uint64_t draws = 0, wrong = 0, copies = 0, left = 0;
    void walk(const Op& o) {
        if (o.kind == Op::kDraw) {
            ++draws;
            if (as_game[o.memory] != ours[o.memory]) ++wrong;
            return;
        }
        ++copies;
        as_game[o.memory] = o.picture;
        if (scene_copy::made(o.turn))
            ours[o.memory] = o.picture;
        else
            ++left;
    }
};

std::uint64_t g_picture = 0;

// The switch and the plain cases.
void one_view() {
    scene_copy::g_mode = unread_maps::kLeftOut;
    Model a(0x15dcb0000ull);
    Screen s;
    // A copy outside any view is made, and so is one into other memory.
    CHECK(scene_copy::copied(a.memory) == 0);
    scene_copy::begin(a.renderer);
    CHECK(scene_copy::copied(0x15dcb0000ull + 0x100) == 0);
    CHECK(scene_copy::copied(0x15dcb0000ull + 1) == 0);
    CHECK(scene_copy::copied(0) == 0);
    // Nobody reads it: left out once the view is recorded, made while it is not.
    std::uint64_t t = scene_copy::copied(a.memory);
    CHECK(t != 0);
    CHECK(scene_copy::made(t));
    scene_copy::recorded();
    CHECK(!scene_copy::made(t));
    CHECK(!scene_copy::made(t));  // asked again: the same
    CHECK(scene_copy::copied(a.memory) == 0);  // after the view's end: nobody's
    // The next view's draw takes it: that view's copy is made, the last one's still is not.
    scene_copy::begin(a.renderer);
    const std::uint64_t u = scene_copy::copied(a.memory);
    scene_copy::read(a.word());
    CHECK(!scene_copy::made(t));
    scene_copy::recorded();
    CHECK(scene_copy::made(u));
    CHECK(!scene_copy::made(t));
    // Two copies in one view - the water's and the effects' - go by the same draws.
    scene_copy::begin(a.renderer);
    const std::uint64_t w1 = scene_copy::copied(a.memory);
    scene_copy::read(a.word());
    const std::uint64_t w2 = scene_copy::copied(a.memory);
    scene_copy::recorded();
    CHECK(scene_copy::made(w1));
    CHECK(scene_copy::made(w2));
    // Other textures' words are nobody's.
    scene_copy::begin(a.renderer);
    const std::uint64_t v = scene_copy::copied(a.memory);
    for (std::uint32_t x = 1; x < 100000; ++x) {
        if (x != a.word()) scene_copy::read(x);
    }
    scene_copy::recorded();
    CHECK(!scene_copy::made(v));
    // A renderer without the texture, and none at all.
    Model none(0);
    scene_copy::begin(none.renderer);
    CHECK(scene_copy::copied(0x200) == 0);
    scene_copy::read(0);
    scene_copy::recorded();
    scene_copy::recorded();  // twice: nothing is running
    scene_copy::begin(nullptr);
    scene_copy::recorded();
    CHECK(!scene_copy::made(v));
    // A view of something else begins where one never said it was recorded: that one's copy is made, and what the
    // other's draws copy or take is nobody's.
    scene_copy::begin(a.renderer);
    const std::uint64_t o = scene_copy::copied(a.memory);
    scene_copy::begin(nullptr);
    CHECK(scene_copy::copied(a.memory) == 0);
    scene_copy::recorded();
    CHECK(scene_copy::made(o));
    // A view given up at its start: the next one is judged as ever, unless something took the texture in between.
    static Model c(0x1f0000000ull);  // (at an address no other model gets: what is taken outside a view stays so)
    scene_copy::begin(c.renderer);
    scene_copy::begin(c.renderer);
    const std::uint64_t p = scene_copy::copied(c.memory);
    scene_copy::recorded();
    CHECK(!scene_copy::made(p));
    scene_copy::begin(c.renderer);
    scene_copy::read(c.word());
    scene_copy::begin(c.renderer);
    const std::uint64_t q = scene_copy::copied(c.memory);
    scene_copy::recorded();
    CHECK(scene_copy::made(q));
}

// Taken outside its own view - by another renderer's, or by none's - it is made from then on.
void outside() {
    Model a(0x200000000ull), b(0x210000000ull);
    scene_copy::begin(a.renderer);
    std::uint64_t t = scene_copy::copied(a.memory);
    scene_copy::recorded();
    CHECK(!scene_copy::made(t));
    scene_copy::begin(b.renderer);
    scene_copy::read(a.word());
    const std::uint64_t u = scene_copy::copied(b.memory);
    CHECK(scene_copy::copied(a.memory) == 0);  // a's copy in b's view: made
    scene_copy::recorded();
    CHECK(scene_copy::made(t));
    CHECK(!scene_copy::made(u));
    scene_copy::begin(a.renderer);
    t = scene_copy::copied(a.memory);
    scene_copy::recorded();
    CHECK(scene_copy::made(t));
    scene_copy::read(b.word());
    CHECK(scene_copy::made(u));
    // A renderer gone, and the next one's texture where its was: what a draw of the new one's view takes is its own
    // copy, and says nothing of the old one's.
    static Model gone(0x220000000ull), next(gone.memory);
    scene_copy::begin(gone.renderer);
    t = scene_copy::copied(gone.memory);
    scene_copy::recorded();
    CHECK(!scene_copy::made(t));
    scene_copy::begin(next.renderer);
    const std::uint64_t n = scene_copy::copied(next.memory);
    scene_copy::read(next.word());
    scene_copy::recorded();
    CHECK(n && scene_copy::made(n));
    CHECK(!scene_copy::made(t));
    scene_copy::begin(gone.renderer);  // back after all, with the memory
    t = scene_copy::copied(gone.memory);
    scene_copy::recorded();
    CHECK(t && !scene_copy::made(t));
}

// Views of a few renderers, some of whose draws take the texture, played as soon
// as the game may: a view's items in parts, each played once it is recorded, the
// walk up to several views behind. `whole`: each view in one part.
void random_views(std::uint32_t seed, bool whole) {
    std::mt19937 rng(seed);
    const auto pick = [&](int n) { return static_cast<int>(rng() % static_cast<std::uint32_t>(n)); };
    std::vector<Model*> models;
    const int renderers = 1 + pick(9);  // up to three more than there are places
    for (int i = 0; i < renderers; ++i) models.push_back(new Model(0x300000000ull + 0x1000000ull * (seed % 97) * 16 + 0x1000000ull * i));
    std::vector<Op> stream;
    std::size_t at = 0;
    Screen s;
    std::uint64_t unread_views = 0, unread_copies = 0;
    const auto walk_to = [&](std::size_t end) {
        for (; at < end; ++at) s.walk(stream[at]);
    };
    for (int v = 0; v < 400; ++v) {
        Model*& place = models[renderers > 6 ? pick(renderers) : pick(renderers + 2) % renderers];
        if (pick(40) == 0) {  // gone, and the next one's texture is where its was
            Model* const next = new Model(place->memory);
            delete place;
            place = next;
        }
        Model& m = *place;
        if (pick(60) == 0) m.give(m.memory + 0x100000);  // made anew elsewhere
        scene_copy::begin(m.renderer);
        const int parts = whole ? 1 : 1 + pick(3);
        const bool water = pick(4) == 0, effects = pick(3) == 0;
        // The view's items in their order: [water's copy, water], the effects' copy, [effects].
        std::vector<Op> items;
        if (water) {
            items.push_back({Op::kCopy, m.memory, ++g_picture, 0});
            for (int i = 0; i < 3; ++i) items.push_back({Op::kDraw, m.memory, 0, 0});
        }
        items.push_back({Op::kCopy, m.memory, ++g_picture, 0});
        if (effects) {
            for (int i = 0; i < 3; ++i) items.push_back({Op::kDraw, m.memory, 0, 0});
        }
        for (int i = 0; i < 4; ++i) items.push_back({Op::kDraw, 0x7000000000ull, 0, 0});
        const std::size_t first = stream.size();
        std::size_t done = 0;
        for (int p = 0; p < parts; ++p) {
            const std::size_t end = p + 1 == parts ? items.size() : done + static_cast<std::size_t>(pick(static_cast<int>(items.size() - done) + 1));
            // A part is recorded in any order (its threads'), then played in the items'.
            std::vector<std::size_t> order;
            for (std::size_t i = done; i < end; ++i) order.push_back(i);
            for (std::size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[static_cast<std::size_t>(pick(static_cast<int>(i)))]);
            for (const std::size_t i : order) {
                if (items[i].kind == Op::kCopy)
                    items[i].turn = scene_copy::copied(items[i].memory);
                else
                    scene_copy::read(static_cast<std::uint32_t>(items[i].memory >> 8));
            }
            if (p + 1 == parts) scene_copy::recorded();
            for (std::size_t i = done; i < end; ++i) stream.push_back(items[i]);
            done = end;
            if (pick(3) == 0) walk_to(stream.size());  // the walk is right behind
        }
        if (!water && !effects) {
            ++unread_views;
            unread_copies += stream.size() - first - 4;
        }
        if (pick(4) == 0) walk_to(stream.size());
        if (pick(8) == 0) walk_to(at + static_cast<std::size_t>(pick(static_cast<int>(stream.size() - at) + 1)));
    }
    walk_to(stream.size());
    CHECK(s.wrong == 0);
    CHECK(s.draws > 0 && s.copies > 0);
    if (whole) CHECK(s.left == unread_copies);
    CHECK(s.left <= unread_copies);
    CHECK(unread_views > 0 && s.left > 0);
    for (Model* m : models) delete m;
}

// The threads as they are: one runs the views, four record, one walks.
void threads() {
    Model a(0x400000000ull);
    Screen s;
    std::uint64_t unread = 0;
    std::vector<Op> ready;
    for (int v = 0; v < 3000; ++v) {
        const bool effects = v % 7 == 3;
        unread += !effects;
        scene_copy::begin(a.renderer);
        Op copy{Op::kCopy, a.memory, ++g_picture, 0};
        std::vector<std::thread> workers;
        if (v % 50 == 3 || v % 7 == 3) {
            for (int i = 0; i < 4; ++i) {
                workers.emplace_back([&, i] {
                    if (i == v % 4) copy.turn = scene_copy::copied(a.memory);
                    for (std::uint32_t k = 0; k < 200; ++k) scene_copy::read(0x9000000u + k * 7919u);
                    if (effects && i == (v / 7) % 4) scene_copy::read(a.word());
                });
            }
            for (std::thread& t : workers) t.join();
        } else {
            copy.turn = scene_copy::copied(a.memory);
        }
        std::thread walker([&] {  // the last views', while this one's end is told
            for (const Op& o : ready) s.walk(o);
        });
        scene_copy::recorded();
        walker.join();
        ready.clear();
        ready.push_back(copy);
        if (effects) ready.push_back({Op::kDraw, a.memory, 0, 0});
    }
    for (const Op& o : ready) s.walk(o);
    CHECK(s.wrong == 0);
    CHECK(s.left == unread);
}

// compare: every copy is made, and a draw that reads one that would be left out is counted.
void compare() {
    scene_copy::g_mode = unread_maps::kCompare;
    Model a(0x500000000ull);
    const std::uint64_t other[2] = {0x500100000ull, 0}, both[2] = {0x500100000ull, a.memory};
    const auto reads = [] {
        const std::string r = scene_copy::report();
        const std::size_t n = r.rfind("draws that read one of those ");
        return n == std::string::npos ? -1L : std::strtol(r.c_str() + n + 29, nullptr, 10);
    };
    scene_copy::begin(a.renderer);
    std::uint64_t t = scene_copy::copied(a.memory);
    scene_copy::recorded();
    CHECK(scene_copy::made(t));
    CHECK(reads() == 0);
    scene_copy::drawn("other", other, 2);
    CHECK(reads() == 0);
    scene_copy::drawn("planted", both, 2);  // a read the recording was not told of
    CHECK(reads() == 1);
    scene_copy::begin(a.renderer);
    t = scene_copy::copied(a.memory);
    scene_copy::read(a.word());
    scene_copy::recorded();
    CHECK(scene_copy::made(t));
    scene_copy::drawn("told", both, 2);
    CHECK(reads() == 1);
    // A renderer gone behind a copy that would have been left out, the next one's texture where its was: a draw that
    // reads it before the new one's copy reads that; behind it, the new one's.
    static Model gone(0x510000000ull), next(gone.memory);
    const std::uint64_t it[1] = {gone.memory};
    scene_copy::begin(gone.renderer);
    t = scene_copy::copied(gone.memory);
    scene_copy::recorded();
    CHECK(scene_copy::made(t));
    scene_copy::begin(next.renderer);
    t = scene_copy::copied(next.memory);
    scene_copy::read(next.word());
    scene_copy::recorded();
    scene_copy::drawn("early", it, 1);
    CHECK(reads() == 2);
    CHECK(scene_copy::made(t));
    scene_copy::drawn("behind it", it, 1);
    CHECK(reads() == 2);
}

// BBHOST_UNREAD_MAPS=0: nothing is looked at.
void off() {
    scene_copy::g_mode = unread_maps::kDrawn;
    Model a(0x600000000ull);
    scene_copy::begin(a.renderer);
    const std::uint64_t t = scene_copy::copied(a.memory);
    CHECK(t == 0);
    scene_copy::recorded();
    CHECK(scene_copy::made(t));
}
}  // namespace

int main() {
    CHECK(scene_copy::report().empty());
    off();
    CHECK(scene_copy::report().empty());
    one_view();
    outside();
    for (std::uint32_t seed = 1; seed <= 300; ++seed) random_views(seed, seed % 3 == 0);
    threads();
    compare();
    if (g_failures) {
        std::fprintf(stderr, "scene_copy_test: %d failures\n", g_failures);
        return 1;
    }
    std::puts("scene_copy_test: ok");
    return 0;
}
