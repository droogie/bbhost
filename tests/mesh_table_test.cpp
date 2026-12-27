// The meshes kept by the buffers they are drawn from (host/mesh_table.h): what a draw gets for its mesh, and that it is never
// one cut from another buffer's bytes. Played with the real entries, the real lock and the real thread that cuts them, against
// a game that ends its buffers at any moment and gives their memory and their entries to others at once, a command processor
// that takes them back, and the pool's draws.
#include "host/cache_rw.h"
#include "host/gxvk_table.h"
#include "host/mesh_table.h"
#include "host/mesh_thread.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

// The platform's (core/portable.h), as far as the table needs it.
bool host_read_safe(const void* addr, void* out, std::size_t len) {
    std::memcpy(out, addr, len);
    return true;
}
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
using u64 = std::uint64_t;
using gxvk::BufferEntry;

struct Rng {
    std::mt19937 g;
    explicit Rng(u32 seed) : g(seed) {}
    u32 below(u32 n) { return static_cast<u32>(g() % n); }
};

// ---- memory both sides use at once: by words, each whole

constexpr u32 kWords = 1u << 14;  // of one buffer
struct Memory {
    std::vector<std::atomic<u32>> words = std::vector<std::atomic<u32>>(kWords);
    u64 at() const { return reinterpret_cast<u64>(words.data()); }
};
std::atomic<u32> g_reads{0};
std::atomic<const Memory*> g_unmapped{nullptr};  // this one is not there any more
std::atomic<void (*)()> g_between{nullptr};  // called once a buffer's bytes were read
bool read_words(const void* from, void* to, std::size_t bytes) {
    const u64 at = reinterpret_cast<u64>(from), low = at & ~u64{3};
    if (const Memory* const m = g_unmapped.load(); m && at >= m->at() && at < m->at() + kWords * 4) return false;
    std::vector<u32> all((at + bytes - low + 3) / 4);
    for (std::size_t k = 0; k < all.size(); ++k)
        all[k] = reinterpret_cast<const std::atomic<u32>*>(static_cast<std::uintptr_t>(low))[k].load(std::memory_order_relaxed);
    std::memcpy(to, reinterpret_cast<const char*>(all.data()) + (at - low), bytes);
    g_reads.fetch_add(1);
    if (void (*const f)() = g_between.load()) f();
    return true;
}
void put(Memory& m, u32 byte, const void* from, std::size_t bytes) {
    std::vector<u32> w((bytes + 3) / 4);
    std::memcpy(w.data(), from, bytes);
    for (std::size_t k = 0; k < w.size(); ++k) m.words[byte / 4 + k].store(w[k], std::memory_order_relaxed);
}

// ---- a strip of triangles whose places tell which buffer they came from

constexpr u32 kTriangles = 700, kVertices = kTriangles + 2, kStride = 16;
struct Vertex {
    float at[3];
    u32 part;
};
float place_of(u64 number, u32 v) { return static_cast<float>(number % 100000) * 8 + static_cast<float>(v % 5); }
void fill_vertices(Memory& m, u32 byte, u64 number) {
    std::vector<Vertex> v(kVertices);
    for (u32 k = 0; k < kVertices; ++k) v[k] = {{place_of(number, k), static_cast<float>(k), static_cast<float>(number % 7)}, (k / 350) % 3};
    put(m, byte, v.data(), v.size() * sizeof v[0]);
}
void fill_indices(Memory& m, u32 byte, u32 first, bool wide) {
    if (wide) {
        std::vector<u32> i;
        for (u32 t = 0; t < kTriangles; ++t) i.insert(i.end(), {first + t, first + t + 1, first + t + 2});
        put(m, byte, i.data(), i.size() * 4);
    } else {
        std::vector<std::uint16_t> i;
        for (u32 t = 0; t < kTriangles; ++t)
            for (u32 c = 0; c < 3; ++c) i.push_back(static_cast<std::uint16_t>(first + t + c));
        put(m, byte, i.data(), i.size() * 2);
    }
}
// Whether a mesh is the one of the vertices of `number`.
bool is_of(const mesh_runs::Mesh& m, u64 number) {
    if (m.triangles != kTriangles || m.pieces.empty() || m.parts.size() != 3) return false;
    for (const mesh_runs::Piece& p : m.pieces) {
        // (Any other's lie at least 4 off.)
        if (p.middle[0] - p.half[0] < place_of(number, 0) - 0.5f || p.middle[0] + p.half[0] > place_of(number, 4) + 0.5f) return false;
        if (std::fabs(p.middle[2] - static_cast<float>(number % 7)) > 0.01f) return false;
    }
    return true;
}

u64 g_numbers = 0;
void made(BufferEntry& e, const Memory& m, u32 bytes) {
    e.number = ++g_numbers;
    e.memory = m.at();
    e.bytes = bytes;
    e.word.store((gxvk::entry_gen(e.word.load()) << 8) | gxvk::kEntryMade, std::memory_order_release);
}
void ended(BufferEntry& e) { e.word.store((gxvk::entry_gen(e.word.load()) << 8) | gxvk::kEntryRetired, std::memory_order_seq_cst); }
void taken_back(BufferEntry& e) {
    const cache_rw::Write cw(cache_rw::kBuffers);
    mesh_table::forget(e);
    e.word.store(((gxvk::entry_gen(e.word.load()) + 1) & 0xff) << 8 | gxvk::kEntryFree, std::memory_order_release);
}

mesh_table::Draw draw_of(BufferEntry& i, const BufferEntry& v, bool wide = false) {
    mesh_table::Draw d;
    d.indices = &i;
    d.count = kTriangles * 3;
    d.wide = wide;
    d.position = {&v, 0, kStride};
    d.part = {&v, 12, kStride};
    d.field = {0, 1, 0, 8};
    return d;
}

// ---- one thread

struct Pair {
    Memory im, vm;
    BufferEntry i, v;
};

void steps() {
    Pair p;
    fill_indices(p.im, 0, 0, false);
    made(p.i, p.im, kWords * 4);
    made(p.v, p.vm, kWords * 4);
    fill_vertices(p.vm, 0, p.v.number);
    const mesh_table::Draw d = draw_of(p.i, p.v);
    const mesh_table::Counts c0 = mesh_table::counts();
    CHECK(!mesh_table::find(d));
    mesh_thread::settle();
    const mesh_runs::Mesh* const m = mesh_table::find(d);
    CHECK(m && is_of(*m, p.v.number) && mesh_table::find(d) == m);
    CHECK(mesh_table::counts().asked == c0.asked + 1 && mesh_table::counts().made == c0.made + 1 && mesh_table::counts().kept == c0.kept + 1);

    // Each thing a draw names its mesh by makes another of it.
    std::vector<mesh_table::Draw> others(9, d);
    others[0].at = 6;
    others[0].count -= 3;
    others[1].count -= 3;
    others[2].base = 1;
    others[2].count -= 3;
    others[3].position.at = 4;
    others[4].position.stride = 8;
    others[5].part.at = 8;
    others[6].part.stride = 4;
    others[7].field = {1, 1, 0, 8};
    others[8].field = {};
    for (const mesh_table::Draw& o : others) CHECK(!mesh_table::find(o));
    mesh_thread::settle();
    std::vector<const mesh_runs::Mesh*> got;
    for (const mesh_table::Draw& o : others) {
        const mesh_runs::Mesh* const g = mesh_table::find(o);
        CHECK(g && g != m);
        for (const mesh_runs::Mesh* const h : got) CHECK(g != h);
        got.push_back(g);
    }
    CHECK(got[0] && got[0]->triangles == kTriangles - 1 && got[2] && got[2]->pieces[0].middle[1] > m->pieces[0].middle[1]);
    CHECK(got[3] && got[3]->pieces[0].middle[0] == m->pieces[0].middle[1] && got[3]->pieces[0].middle[1] == m->pieces[0].middle[2]);
    CHECK(got[8] && got[8]->parts.size() == 1);
    // Many in one bucket, each found again.
    std::vector<const mesh_runs::Mesh*> many(400);
    mesh_table::Draw small = d;
    for (int round = 0; round < 2; ++round) {
        for (u32 k = 0; k < many.size(); ++k) {
            small.at = 6 * k;
            small.count = 3;
            many[k] = mesh_table::find(small);
            CHECK(!many[k] == !round);
        }
        mesh_thread::settle();
    }
    for (u32 k = 0; k < many.size(); ++k) CHECK(many[k] && many[k]->pieces.size() >= 1 && std::fabs(many[k]->whole[0].middle[1] - static_cast<float>(k)) < 1.6f);

    // Buffers the command processor has placed are as good as ones just made.
    CHECK(gxvk::place(p.i, 0, {1, 2, 3}) && gxvk::place(p.v, 0, {1, 2, 3}));
    mesh_table::Draw placed = d;
    placed.count -= 6;
    CHECK(!mesh_table::find(placed));
    mesh_thread::settle();
    CHECK(mesh_table::find(placed));

    // Another vertex buffer in the same entry, of the same generation: another mesh.
    const u64 was = p.v.number;
    ended(p.v);
    taken_back(p.v);
    p.v.word = 0;  // (its generation come round)
    fill_vertices(p.vm, 0, was + 1000);
    made(p.v, p.vm, kWords * 4);
    CHECK(!mesh_table::find(d));
    mesh_thread::settle();
    const mesh_runs::Mesh* const n = mesh_table::find(d);
    CHECK(n && n != m && is_of(*n, was + 1000));

    // An index buffer's end takes its meshes along; the next in its entry has none.
    ended(p.i);
    taken_back(p.i);
    CHECK(!p.i.meshes.load() && mesh_table::counts().kept == c0.kept && mesh_table::counts().bytes == c0.bytes &&
          mesh_table::counts().pieces == c0.pieces);
    made(p.i, p.im, kWords * 4);
    CHECK(!mesh_table::find(d));
    mesh_thread::settle();
    CHECK(mesh_table::find(d));
    ended(p.i);
    taken_back(p.i);
}

void refused() {
    Pair p;
    fill_indices(p.im, 0, 0, true);
    made(p.i, p.im, kTriangles * 12);
    made(p.v, p.vm, kVertices * kStride);
    fill_vertices(p.vm, 0, p.v.number);
    const auto whole = [&](const mesh_table::Draw& d) {
        const mesh_table::Counts a = mesh_table::counts();
        CHECK(!mesh_table::find(d));
        mesh_thread::settle();
        const bool none = !mesh_table::find(d);
        const mesh_table::Counts b = mesh_table::counts();
        CHECK(none == (b.kept == a.kept));
        CHECK(b.asked == a.asked + 1 && b.made + b.whole + b.ended == a.made + a.whole + a.ended + 1);
        return b.whole == a.whole + 1 && b.made == a.made && b.kept == a.kept;
    };
    const mesh_table::Draw d = draw_of(p.i, p.v, true);
    CHECK(!whole(d));  // all of both buffers, to the last byte
    mesh_table::Draw o = d;
    o.at = 4;  // one index past the end
    CHECK(whole(o));
    o = d;
    o.base = 1;  // the last vertex past the end
    CHECK(whole(o));
    o = d;
    o.base = -1;  // the first before the beginning
    CHECK(whole(o));
    o = d;
    o.position.at = 5;  // (its three floats end one byte past the last vertex's)
    CHECK(whole(o));
    o.position.at = 4;
    CHECK(!whole(o));
    o = d;
    o.part.at = 16;
    CHECK(whole(o));
    o.part.at = 15;
    CHECK(!whole(o));
    o = d;
    o.count = 2;
    CHECK(whole(o));
    // Memory that is not there any more: like a buffer that ended. The part from a buffer of its own.
    Memory pm;
    BufferEntry part;
    fill_vertices(pm, 0, 5);
    made(part, pm, kVertices * kStride);
    const Memory* const gone[3] = {&p.im, &p.vm, &pm};
    o = d;
    o.part.buffer = &part;
    CHECK(!whole(o));
    for (const Memory* const m : gone) {
        o.count -= 3;
        const mesh_table::Counts a = mesh_table::counts();
        g_unmapped = m;
        CHECK(!mesh_table::find(o));
        mesh_thread::settle();
        g_unmapped = nullptr;
        CHECK(!mesh_table::find(o) && mesh_table::counts().ended == a.ended + 1 && mesh_table::counts().whole == a.whole);
    }
    ended(part);  // ... which has ended, its bytes still there
    o.count -= 3;
    const mesh_table::Counts a = mesh_table::counts();
    CHECK(!mesh_table::find(o));
    mesh_thread::settle();
    CHECK(!mesh_table::find(o) && mesh_table::counts().ended == a.ended + 1);
    const std::string r = mesh_table::report();
    CHECK(r.find("an index past the vertices") != std::string::npos && r.find("a buffer of it had ended") != std::string::npos);
    ended(p.i);
    taken_back(p.i);
}

// A buffer that ends while its bytes are read: whichever of the two, before the first of the reads, between them or after.
Pair* g_ending = nullptr;
int g_which = 0, g_when = 0;
bool g_anew = false;  // ... and its entry is another's by then, of the same generation: the handles are the same
void ends_now() {
    if (--g_when) return;
    BufferEntry& e = g_which ? g_ending->v : g_ending->i;
    Memory& m = g_which ? g_ending->vm : g_ending->im;
    ended(e);
    for (std::atomic<u32>& w : m.words) w.store(g_which ? 0x41200000u : 0u, std::memory_order_relaxed);
    if (!g_anew) return;
    if (!g_which) mesh_table::forget(e);
    e.word = 0;
    made(e, m, kWords * 4);
}
void ends_while_read() {
    int thrown = 0;
    for (int which = 0; which < 2; ++which) {
        for (int when = 1; when <= 3; ++when) {
            for (int after = 0; after < 3; ++after) {
                const bool back = after == 1;
                g_anew = after == 2;
                Pair p;
                fill_indices(p.im, 0, 0, false);
                made(p.i, p.im, kWords * 4);
                made(p.v, p.vm, kWords * 4);
                fill_vertices(p.vm, 0, p.v.number);
                g_ending = &p;
                g_which = which;
                g_when = when;
                g_between = &ends_now;
                const mesh_table::Counts a = mesh_table::counts();
                CHECK(!mesh_table::find(draw_of(p.i, p.v)));
                // (Its entry given back while the mesh is made: the mesh goes when the maker is done with it.)
                if (back) taken_back(p.i);
                mesh_thread::settle();
                g_between = nullptr;
                thrown += mesh_table::counts().ended == a.ended + 1;
                CHECK(mesh_table::counts().kept == a.kept && mesh_table::counts().made == a.made);
                if (!back) {
                    CHECK(!mesh_table::find(draw_of(p.i, p.v)));
                    mesh_thread::settle();
                    taken_back(p.i);
                }
            }
        }
    }
    CHECK(thrown == 18);
}

// Threads that draw a new mesh in the same moment: one of them asks for it.
void at_once() {
    Pair p;
    fill_indices(p.im, 0, 0, false);
    made(p.i, p.im, kWords * 4);
    made(p.v, p.vm, kWords * 4);
    fill_vertices(p.vm, 0, p.v.number);
    constexpr u32 kDraws = 300;
    const mesh_table::Counts a = mesh_table::counts();
    std::atomic<u32> ready{0};
    std::vector<std::thread> all;
    for (int t = 0; t < 4; ++t) {
        all.emplace_back([&] {
            for (u32 k = 0; k < kDraws; ++k) {
                ready.fetch_add(1);
                while (ready.load() < 4 * (k + 1)) {}
                mesh_table::Draw d = draw_of(p.i, p.v);
                d.at = 6 * k;
                d.count = 3;
                const cache_rw::Read rd;
                mesh_table::find(d);
            }
        });
    }
    for (std::thread& t : all) t.join();
    mesh_thread::settle();
    CHECK(mesh_table::counts().asked == a.asked + kDraws && mesh_table::counts().made == a.made + kDraws);
    ended(p.i);
    taken_back(p.i);
    CHECK(mesh_table::counts().kept == a.kept);
}

// An index buffer that outlives most of the vertex buffers drawn with it: their meshes go, those of the others stay.
void outlived() {
    struct Vertices {
        Memory m;
        BufferEntry e;
    };
    const auto fresh = [](Vertices& v) {
        made(v.e, v.m, kWords * 4);
        fill_vertices(v.m, 0, v.e.number);
    };
    const mesh_table::Counts a = mesh_table::counts();
    Memory im;
    BufferEntry i;
    fill_indices(im, 0, 0, false);
    made(i, im, kWords * 4);
    std::vector<std::unique_ptr<Vertices>> stay;
    std::vector<const mesh_runs::Mesh*> meshes;
    for (int k = 0; k < 12; ++k) {
        stay.push_back(std::make_unique<Vertices>());
        fresh(*stay.back());
        CHECK(!mesh_table::find(draw_of(i, stay.back()->e)));
    }
    mesh_thread::settle();
    for (const auto& v : stay) meshes.push_back(mesh_table::find(draw_of(i, v->e)));
    ended(stay[0]->e);  // (... of which one has ended, and the draws before its end are still to come)
    const auto all_there = [&] {
        for (std::size_t k = 0; k < stay.size(); ++k) CHECK(meshes[k] && mesh_table::find(draw_of(i, stay[k]->e)) == meshes[k] && is_of(*meshes[k], stay[k]->e.number));
    };
    Rng g(11);
    Vertices come;
    constexpr u32 kCome = 2400;
    u64 most = 0;
    for (u32 k = 0; k < kCome; ++k) {
        fresh(come);
        mesh_table::Draw d = draw_of(i, come.e);
        if (k % 3 == 1) d.position.buffer = &stay[1 + g.below(11)]->e;  // the part's alone goes
        if (k % 3 == 2) d.part = {}, d.field = {};                      // the mesh is of one part
        CHECK(!mesh_table::find(d));
        if (g.below(4)) {
            mesh_thread::settle();
            CHECK(mesh_table::find(d));
        }
        ended(come.e);
        taken_back(come.e);
        most = std::max(most, mesh_table::counts().kept - a.kept);
        if (k % 100 == 0) all_there();
    }
    mesh_thread::settle();
    all_there();
    const mesh_table::Counts b = mesh_table::counts();
    CHECK(b.asked == a.asked + 12 + kCome && b.swept > a.swept + kCome - 260 && b.swept < a.swept + kCome);
    CHECK(most <= 256 && most > 128);
    // One that ends when it is due: with all it has.
    const auto fill = [&] {
        for (u32 k = 0; k < 256; ++k) {
            mesh_table::Draw d = draw_of(i, stay[1]->e);
            d.at = 6 * (k + 1);
            d.count = 3;
            CHECK(!mesh_table::find(d));
        }
        mesh_thread::settle();
    };
    ended(i);
    taken_back(i);
    CHECK(mesh_table::counts().kept == a.kept && mesh_table::counts().bytes == a.bytes);
    made(i, im, kWords * 4);
    fill();
    ended(i);
    taken_back(i);
    CHECK(mesh_table::counts().kept == a.kept && mesh_table::counts().swept == b.swept);
    // One whose meshes are all alive is looked through at twice as many each time, not at every new one.
    made(i, im, kWords * 4);
    fill();
    taken_back(come.e);  // (... is swept of nothing)
    std::vector<const mesh_runs::Mesh*> before;
    for (u32 round = 0; round < 2; ++round) {
        for (u32 k = 0; k < 256; ++k) {
            mesh_table::Draw d = draw_of(i, stay[1]->e);
            d.at = 6 * (k + 1);
            d.count = 3;
            const mesh_runs::Mesh* const m = mesh_table::find(d);
            CHECK(m);
            if (!round) before.push_back(m);
            else CHECK(m == before[k]);
        }
        if (!round) taken_back(come.e);
    }
    CHECK(mesh_table::counts().swept == b.swept);
    // ... and once it has gathered twice as many, others' that are gone go again. (Entries given back that no other has taken.)
    std::vector<std::unique_ptr<BufferEntry>> once;
    most = 0;
    for (u32 k = 0; k < 700; ++k) {
        once.push_back(std::make_unique<BufferEntry>());
        made(*once.back(), come.m, kWords * 4);
        CHECK(!mesh_table::find(draw_of(i, *once.back())));
        mesh_thread::settle();
        most = std::max(most, mesh_table::counts().kept - a.kept);
        ended(*once.back());
        taken_back(*once.back());
    }
    const u64 now = mesh_table::counts().swept - b.swept;
    CHECK(now >= 510 && now < 700);  // (as many at a time as there are that live)
    CHECK(most >= 512 && most <= 514);  // (... and the one being given back)
    ended(i);
    taken_back(i);
    CHECK(mesh_table::counts().kept == a.kept);
}

// ---- all of them at once

struct Slot {  // a mesh's two entries, and what the game says about them
    Memory im, vm;
    BufferEntry i, v;
    std::atomic<int> back{0};  // 1: both have ended, the command processor's to take back
};

void threads(int ms) {
    constexpr int kSlots = 6;
    const u64 swept = mesh_table::counts().swept;
    std::vector<std::unique_ptr<Slot>> slots;
    std::mutex game;  // (the entries' making and ending, as the table's lock)
    const auto fresh = [&](Slot& s, Rng& g) {
        std::lock_guard<std::mutex> lk(game);
        // The memory is given to the buffer, filled, and only then is it made: the old one has ended long before.
        const u64 number = g_numbers + 2;
        fill_indices(s.im, 0, 0, false);
        fill_vertices(s.vm, 0, number);
        made(s.i, s.im, kWords * 4);
        made(s.v, s.vm, kWords * 4);
        (void)g;
    };
    Rng start(1);
    for (int k = 0; k < kSlots; ++k) {
        slots.push_back(std::make_unique<Slot>());
        fresh(*slots.back(), start);
    }
    Memory every_im;  // the indices of an index buffer that is there all along, drawn with any slot's vertices
    BufferEntry every;
    fill_indices(every_im, 0, 0, false);
    {
        std::lock_guard<std::mutex> lk(game);
        const u64 number = g_numbers;
        made(every, every_im, kWords * 4);
        every.number = ~u64{0};
        g_numbers = number;
    }
    std::atomic<bool> stop{false};
    std::atomic<u64> right{0}, none{0}, rounds{0};
    std::vector<std::thread> all;
    for (int t = 0; t < 3; ++t) {
        all.emplace_back([&, t] {  // the pool's draws
            Rng g(static_cast<u32>(100 + t));
            while (!stop.load(std::memory_order_relaxed)) {
                Slot& s = *slots[g.below(kSlots)];
                const cache_rw::Read rd;
                const u32 wi = s.i.word.load(std::memory_order_acquire), wv = s.v.word.load(std::memory_order_acquire);
                const auto usable = [](u32 w) { return gxvk::entry_state(w) == gxvk::kEntryMade || gxvk::entry_state(w) == gxvk::kEntryPlaced; };
                if (!usable(wi) || !usable(wv)) continue;
                const u64 number = s.v.number.load(std::memory_order_relaxed);
                const mesh_runs::Mesh* const m = mesh_table::find(draw_of(g.below(3) ? s.i : every, s.v));
                if (!m) {
                    none.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                CHECK(is_of(*m, number));
                right.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    all.emplace_back([&] {  // the game: a slot's buffers end, and others come once the command processor has taken them back
        Rng g(7);
        while (!stop.load(std::memory_order_relaxed)) {
            Slot& s = *slots[g.below(kSlots)];
            if (s.back.load(std::memory_order_acquire) == 0 && gxvk::entry_state(s.i.word.load()) == gxvk::kEntryFree) {
                fresh(s, g);
                rounds.fetch_add(1, std::memory_order_relaxed);
            } else if (s.back.load(std::memory_order_acquire) == 0) {
                {
                    std::lock_guard<std::mutex> lk(game);
                    if (g.below(2)) ended(s.v), ended(s.i);
                    else ended(s.i), ended(s.v);
                }
                // Their memory is another's at once: other bytes in it.
                for (std::atomic<u32>& w : s.vm.words) w.store(0x42280000u, std::memory_order_relaxed);
                s.back.store(1, std::memory_order_release);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(g.below(4) ? 20 + g.below(400) : 0));
        }
    });
    all.emplace_back([&] {  // the command processor
        while (!stop.load(std::memory_order_relaxed)) {
            for (std::unique_ptr<Slot>& s : slots) {
                if (s->back.load(std::memory_order_acquire) != 1) continue;
                std::lock_guard<std::mutex> lk(game);
                taken_back(s->i);
                taken_back(s->v);
                s->back.store(0, std::memory_order_release);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    stop = true;
    for (std::thread& t : all) t.join();
    mesh_thread::settle();
    for (std::unique_ptr<Slot>& s : slots) {
        ended(s->i);
        taken_back(s->i);
    }
    ended(every);
    taken_back(every);
    const mesh_table::Counts c = mesh_table::counts();
    std::printf("mesh_table_test: %llu draws had their mesh, %llu not yet; %llu buffers came and went; %s\n", static_cast<unsigned long long>(right.load()),
                static_cast<unsigned long long>(none.load()), static_cast<unsigned long long>(rounds.load()), mesh_table::report().c_str());
    CHECK(right > 1000 && rounds > 50 && c.ended > 0);
    CHECK(rounds < 1000 || c.swept > swept);
    CHECK(c.kept == 0 && c.bytes == 0 && c.pieces == 0);
    CHECK(c.made + c.whole + c.ended == c.asked);
}

}  // namespace

int main() {
    mesh_table::read_with(&read_words);
    cache_rw::g_readers = true;
    steps();
    refused();
    ends_while_read();
    at_once();
    outlived();
    threads(1500);
    if (g_fail) std::printf("mesh_table_test: %d failures\n", g_fail.load());
    return g_fail ? 1 : 0;
}
