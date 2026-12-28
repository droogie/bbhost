// A navigation mesh's changed faces (engine/nav_faces.h) in the game's own
// code: sub_21ca7d0, which gives a face its copy and grows the two tables it
// lies in, and sub_29ae440, the centre of a face, which other characters'
// threads read out of the same tables - the pair of the crash at 0x29ae555.
//   - Every centre is right whenever it is asked for: while a table grows,
//     before the frame ends and after the old blocks are freed.
//   - The tables, the map and the data come out as the game's own do.
//   - A block a table outgrew is freed once, with the bytes it was made with,
//     between two frames, and holds what it held until then.
//   - The same with three threads reading while a fourth marks faces.
// The control: with the game's own growth a centre asked for between the old
// block's free and the new pointer is wrong. Skips without the 1.09 eboot.
#include "engine/nav_faces.h"

#include "decomp/eboot_kit.h"

#include <sys/mman.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <thread>

namespace {

using nav_faces::Table;

constexpr std::uint64_t kCopyFace = 0x21ca7d0, kCentre = 0x29ae440, kAllocator = 0x58018b0;
constexpr int kFaces = 300, kStride = 1;

struct Face {
    std::int32_t first_edge, first_user_edge;
    std::int16_t edges, user_edges;
    std::uint32_t rest;
};
struct Edge {
    std::int32_t a, b, opposite_edge, opposite_face;
    std::uint32_t rest;
};
struct Point {
    float v[4];
};
static_assert(sizeof(Face) == 16 && sizeof(Edge) == 20 && sizeof(Point) == 16);

// The mesh every instance shares.
std::vector<Face> g_faces;
std::vector<Edge> g_edges;
alignas(16) Point g_points[kFaces * 5 + 8];
int g_point_count = 0;
std::vector<std::uint32_t> g_data;
std::vector<Point> g_centres;  // of the untouched mesh

// Havok's mesh instance, as far as the two functions read it.
struct alignas(16) Instance {
    std::uint8_t bytes[0x200];
    template <class T>
    T& at(std::size_t offset) {
        return *reinterpret_cast<T*>(bytes + offset);
    }
    Table& map() { return at<Table>(0xe0); }
    Table& faces() { return at<Table>(0xf0); }
    Table& data() { return at<Table>(0x160); }
};

std::uint64_t address(const void* p) { return reinterpret_cast<std::uint64_t>(p); }

struct Mesh {
    Instance in{};
    std::vector<std::int32_t> map = std::vector<std::int32_t>(kFaces, -1);
    std::vector<std::int32_t> edge_map = std::vector<std::int32_t>(g_edges.size(), -1);
    Mesh() {
        in.at<std::uint64_t>(0x10) = address(g_faces.data());
        in.at<std::int32_t>(0x18) = kFaces;
        in.at<std::uint64_t>(0x20) = address(g_edges.data());
        in.at<std::int32_t>(0x28) = static_cast<std::int32_t>(g_edges.size());
        in.at<std::uint64_t>(0x30) = address(g_points);
        in.at<std::int32_t>(0x38) = g_point_count;
        in.at<std::uint64_t>(0x40) = address(g_data.data());
        in.at<std::int32_t>(0x48) = kStride;
        for (int i = 0; i < 4; ++i) in.at<float>(0x70 + 20 * static_cast<std::size_t>(i)) = 1.0f;  // turned by nothing
        in.at<float>(0xa0) = 11.0f;                                                                 // moved by a little
        in.at<float>(0xac) = 0.0f;
        in.map() = {address(map.data()), kFaces, kFaces | nav_faces::kNotOwn};
        in.at<Table>(0xd0) = {address(edge_map.data()), in.at<std::int32_t>(0x28), nav_faces::kNotOwn};
        for (const std::size_t t : {0xf0, 0x100, 0x110, 0x120, 0x130, 0x140, 0x160, 0x180})
            in.at<Table>(t) = {0, 0, nav_faces::kNotOwn};
    }
};

int g_failed = 0;
void check(bool ok, const char* what, long long a = 0, long long b = 0) {
    if (ok) return;
    if (++g_failed <= 20) std::printf("FAIL: %s (%lld, %lld)\n", what, a, b);
}

// ---- The readers ----

bool centre_right(Instance& in, int face) {
    alignas(16) Point got{};
    eboot_kit::fn<void (*)(Instance*, int, Point*)>(kCentre)(&in, face, &got);
    return std::memcmp(&got, &g_centres[static_cast<std::size_t>(face)], sizeof(got)) == 0;
}
int wrong_centres(Instance& in) {
    int n = 0;
    for (int f = 0; f < kFaces; ++f) n += !centre_right(in, f);
    return n;
}

// ---- The allocator the game's growth calls ----

// A freed block reads as faces with other edges: a wrong centre, no crash.
void spoil(void* p, std::size_t bytes) {
    const Face other{0, -1, 3, 0, 0};
    for (std::size_t i = 0; i + sizeof(other) <= bytes; i += sizeof(other)) std::memcpy(static_cast<std::uint8_t*>(p) + i, &other, sizeof(other));
}

struct Heap {
    std::map<std::uint64_t, std::size_t> live;                       // block: its bytes
    std::map<std::uint64_t, std::vector<std::uint8_t>> outgrown;     // what a kept block held when it was outgrown
    std::vector<std::uint64_t> old;                                  // freed ones, given back to the host at the end
    Instance* watched = nullptr;                                     // read whenever the game calls here
    int wrong = 0;                                                   // of its centres, there
    bool threads = false;                                            // readers run beside it: no reads here, but a pause
    ~Heap() {
        for (const auto& [p, n] : live) std::free(reinterpret_cast<void*>(p));
        for (const std::uint64_t p : old) std::free(reinterpret_cast<void*>(p));
    }
    void look() {
        if (threads) std::this_thread::sleep_for(std::chrono::microseconds(30));
        else if (watched) wrong += wrong_centres(*watched);
    }
    void* make(std::int32_t& bytes) {
        bytes = (bytes + 31) & ~31;
        void* const p = std::aligned_alloc(32, static_cast<std::size_t>(bytes));
        std::memset(p, 0xcd, static_cast<std::size_t>(bytes));
        live[address(p)] = static_cast<std::size_t>(bytes);
        return p;
    }
    void release(std::uint64_t p, std::int64_t bytes) {
        const auto it = live.find(p);
        check(it != live.end(), "a block is freed that is not there, or twice");
        if (it == live.end()) return;
        check(static_cast<std::int64_t>(it->second) == bytes, "a block is freed with other bytes than it was made with", bytes,
              static_cast<long long>(it->second));
        spoil(reinterpret_cast<void*>(p), it->second);
        old.push_back(p);
        live.erase(it);
    }
};
Heap* g_heap = nullptr;

void* heap_make(void*, std::int32_t* bytes) {
    void* const p = g_heap->make(*bytes);
    g_heap->look();
    return p;
}
void heap_free(void*, void* p, std::int32_t bytes) { g_heap->release(address(p), bytes); }
void* heap_resize(void*, void* p, std::int32_t had, std::int32_t* bytes) {
    void* const to = g_heap->make(*bytes);
    std::memcpy(to, p, static_cast<std::size_t>(std::min(had, *bytes)));
    g_heap->release(address(p), had);
    g_heap->look();  // the crash's place: the old block freed, the table still pointing at it
    return to;
}
const void* g_methods[8];

// ---- The two calls, with ours before the game's ----

nav_faces::Outgrown* g_ours = nullptr;
void before(std::uint64_t allocator, Table& t, std::int32_t place) {
    const std::uint64_t had = t.data;
    if (!g_ours || !g_ours->keep(allocator, t, static_cast<std::uint32_t>(place))) return;
    const auto it = g_heap->live.find(had);
    if (it != g_heap->live.end()) g_heap->outgrown[had].assign(eboot_kit::at(had), eboot_kit::at(had) + it->second);
}
void faces_call(std::uint64_t allocator, Table* t, std::int32_t place) {
    before(allocator, *t, place);
    eboot_kit::fn<void (*)(std::uint64_t, Table*, std::int32_t)>(nav_faces::kDouble)(allocator, t, place);
}
void data_call(std::uint64_t allocator, Table* t, std::int32_t places, std::int32_t place) {
    before(allocator, *t, place);
    eboot_kit::fn<int (*)(std::uint64_t, Table*, std::int32_t, std::int32_t)>(nav_faces::kReserve)(allocator, t, places, place);
}
// The call at `at`, which must go to `target`, sent to `host` by way of `near`.
bool redirect(std::uint64_t at, std::uint64_t target, std::uint8_t* near, const void* host) {
    std::uint8_t* const p = eboot_kit::at(at);
    std::int32_t rel;
    std::memcpy(&rel, p + 1, 4);
    if (p[0] != 0xe8 || at + 5 + static_cast<std::uint64_t>(static_cast<std::int64_t>(rel)) != target) return false;
    const std::uint64_t to = address(host);
    near[0] = 0x48, near[1] = 0xb8, near[10] = 0xff, near[11] = 0xe0;  // movabs rax, host; jmp rax
    std::memcpy(near + 2, &to, 8);
    rel = static_cast<std::int32_t>(static_cast<std::int64_t>(address(near)) - static_cast<std::int64_t>(at + 5));
    std::memcpy(p + 1, &rel, 4);
    return true;
}

// Between two frames.
std::size_t frame_ends() {
    return g_ours->let_go([](const nav_faces::Block& b) {
        const auto it = g_heap->outgrown.find(b.data);
        check(it != g_heap->outgrown.end() && std::memcmp(eboot_kit::at(b.data), it->second.data(), it->second.size()) == 0,
              "a kept block did not stay as it was until the frame's end");
        if (it != g_heap->outgrown.end()) g_heap->outgrown.erase(it);
        heap_free(eboot_kit::at(b.allocator), eboot_kit::at(b.data), static_cast<std::int32_t>(b.bytes));
    });
}

// ---- The writer ----

// The mark on a face, as sub_21c9be0 writes it.
void mark(Instance& in, int face, std::uint32_t value) {
    using CopyFace = std::uint32_t* (*)(const Face*, int, Table*, Table*, const std::uint32_t*, Table*, Table*, int, int);
    std::uint32_t* const data = eboot_kit::fn<CopyFace>(kCopyFace)(g_faces.data(), kFaces, &in.faces(), &in.at<Table>(0x180), g_data.data(),
                                                                   &in.data(), &in.map(), face, kStride);
    *data = value;
}

void make_mesh(eboot_kit::Rng& rng) {
    for (int f = 0; f < kFaces; ++f) {
        const int n = rng.range(3, 5);
        g_faces.push_back({static_cast<std::int32_t>(g_edges.size()), -1, static_cast<std::int16_t>(n), 0, 0xcdcd0000u});
        for (int k = 0; k < n; ++k) {
            g_points[g_point_count] = {{rng.uniform(-90, 90), rng.uniform(-9, 9), rng.uniform(-90, 90), 0.0f}};
            g_edges.push_back({g_point_count, g_point_count - k + (k + 1) % n, -1, -1, 0});
            ++g_point_count;
        }
        g_data.push_back(rng.u32() & 0x3ffff);
    }
    Mesh m;
    g_centres.resize(kFaces);
    for (int f = 0; f < kFaces; ++f) {
        alignas(16) Point p{};
        eboot_kit::fn<void (*)(Instance*, int, Point*)>(kCentre)(&m.in, f, &p);
        g_centres[static_cast<std::size_t>(f)] = p;
    }
}

// The same faces marked in the same order, `ours` in place or the game's own.
struct Outcome {
    std::vector<std::uint8_t> faces, data;
    std::vector<std::int32_t> map;
    std::uint32_t capacity[2];
    int wrong = 0;
    std::size_t kept = 0, most = 0;
};
Outcome run(const std::vector<int>& order, bool ours, int marks_a_frame) {
    Outcome out;
    Heap heap;
    nav_faces::Outgrown kept;
    g_heap = &heap;
    g_ours = ours ? &kept : nullptr;
    Mesh m;
    heap.watched = &m.in;
    const auto end = [&] {
        const std::size_t n = frame_ends();
        out.kept += n;
        out.most = std::max(out.most, n);
        heap.look();
    };
    int marks = 0;
    for (const int f : order) {
        mark(m.in, f, static_cast<std::uint32_t>(f) | 0x40000u);
        if (ours && ++marks % marks_a_frame == 0) end();
    }
    if (ours) {
        end();
        check(frame_ends() == 0, "blocks are left after a frame's end");
        check(heap.live.size() == 2, "blocks are left that no table holds", static_cast<long long>(heap.live.size()));
    }
    heap.look();
    out.wrong = heap.wrong;
    const auto bytes = [](const Table& t, std::size_t place) {
        return std::vector<std::uint8_t>(eboot_kit::at(t.data), eboot_kit::at(t.data) + static_cast<std::size_t>(t.count) * place);
    };
    out.faces = bytes(m.in.faces(), sizeof(Face));
    out.data = bytes(m.in.data(), 4);
    out.map = m.map;
    out.capacity[0] = m.in.faces().capacity;
    out.capacity[1] = m.in.data().capacity;
    check(static_cast<std::size_t>(m.in.faces().count) == order.size() && static_cast<std::size_t>(m.in.data().count) == order.size(),
          "not every marked face has its place", m.in.faces().count, m.in.data().count);
    g_ours = nullptr;
    g_heap = nullptr;
    return out;
}

// A table that begins in somebody else's block (Havok's bit set, as a mesh
// read from a file has it): that one is nobody's to free here.
void lent_block() {
    Heap heap;
    nav_faces::Outgrown kept;
    g_heap = &heap;
    g_ours = &kept;
    Mesh m;
    alignas(16) Face lent[2]{};
    m.in.faces() = {address(lent), 0, 2 | nav_faces::kNotOwn};
    for (int f = 0; f < 3; ++f) mark(m.in, f, 0);
    check(m.in.faces().data != address(lent), "the table did not leave the lent block");
    check(frame_ends() == 0, "a lent block is kept, to be freed");
    for (int f = 3; f < 40; ++f) mark(m.in, f, 0);
    check(frame_ends() > 0 && heap.live.size() == 2, "the blocks after a lent one are not let go", static_cast<long long>(heap.live.size()));
    check(wrong_centres(m.in) == 0, "a centre is wrong behind a lent block");
    g_ours = nullptr;
    g_heap = nullptr;
}

// As many blocks as wait at most: the next one is the game's to free.
void full_list() {
    nav_faces::Outgrown kept;
    Table none{0, 0, 0};
    check(!kept.keep(7, none, 16) && none.capacity == 0, "a table without a block has one kept");
    std::uint64_t bytes = 0;
    for (std::size_t i = 0; i < nav_faces::Outgrown::kMost; ++i) {
        Table t{64 * (i + 1), 1, 2};
        check(kept.keep(7, t, 16) && t.capacity == (2 | nav_faces::kNotOwn), "a block is not kept", static_cast<long long>(i));
    }
    Table t{64, 1, 2};
    check(!kept.keep(7, t, 16) && t.capacity == 2, "a block is kept past the most, or its table lost it");
    std::size_t n = kept.let_go([&](const nav_faces::Block& b) { bytes += b.allocator == 7 && b.data ? b.bytes : 0; });
    check(n == nav_faces::Outgrown::kMost && bytes == 32 * nav_faces::Outgrown::kMost, "not every kept block is let go",
          static_cast<long long>(n), static_cast<long long>(bytes));
    check(kept.keep(7, t, 16) && kept.let_go([](const nav_faces::Block&) {}) == 1, "the list does not begin anew");
}

// Three threads that ask for centres while a fourth marks every face.
long long beside(eboot_kit::Rng& rng, bool ours, int rounds, long long& asked) {
    std::atomic<long long> wrong{0}, reads{0};
    for (int r = 0; r < rounds; ++r) {
        Heap heap;
        heap.threads = true;
        nav_faces::Outgrown kept;
        g_heap = &heap;
        g_ours = ours ? &kept : nullptr;
        Mesh m;
        std::vector<int> order(24);
        for (int& f : order) f = rng.range(0, kFaces - 1);
        std::atomic<bool> stop{false};
        std::atomic<int> ready{0};
        std::vector<std::thread> readers;
        for (int t = 0; t < 3; ++t)
            readers.emplace_back([&, t] {
                eboot_kit::guest_fp();
                ready.fetch_add(1);
                long long n = 0, bad = 0;
                for (std::size_t i = static_cast<std::size_t>(t); !stop.load(std::memory_order_acquire); ++i, ++n)
                    bad += !centre_right(m.in, order[i % order.size()]);
                reads.fetch_add(n);
                wrong.fetch_add(bad);
            });
        while (ready.load() < 3) std::this_thread::yield();
        for (const int f : order) mark(m.in, f, 0x40000u);
        stop.store(true, std::memory_order_release);
        for (std::thread& t : readers) t.join();
        if (ours) frame_ends();
        g_ours = nullptr;
        g_heap = nullptr;
    }
    asked = reads.load();
    return wrong.load();
}

}  // namespace

int main() {
    const char* const name = "nav_faces_test";
    eboot_kit::load(name);
    const std::uint64_t page = kCopyFace & ~0xfffull;
    void* const near = mmap(reinterpret_cast<void*>(0x20000000), 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (near == MAP_FAILED || mprotect(reinterpret_cast<void*>(page), 0x1000, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
        std::printf("%s: no page near the image\n", name);
        return 1;
    }
    auto* const code = static_cast<std::uint8_t*>(near);
    check(redirect(nav_faces::kFacesCall, nav_faces::kDouble, code, reinterpret_cast<const void*>(&faces_call)),
          "the faces' growth is not called there");
    check(redirect(nav_faces::kDataCall, nav_faces::kReserve, code + 16, reinterpret_cast<const void*>(&data_call)),
          "the data's growth is not called there");
    if (g_failed) return 1;
    g_methods[nav_faces::kMake / 8] = reinterpret_cast<const void*>(&heap_make);
    g_methods[nav_faces::kFree / 8] = reinterpret_cast<const void*>(&heap_free);
    g_methods[nav_faces::kResize / 8] = reinterpret_cast<const void*>(&heap_resize);
    const std::uint64_t methods = address(g_methods);
    std::memcpy(eboot_kit::at(kAllocator), &methods, 8);

    eboot_kit::Rng rng(0x29ae555);
    make_mesh(rng);
    int control = 0;
    std::size_t kept = 0, most = 0;
    constexpr int kCases = 300;
    for (int c = 0; c < kCases; ++c) {
        std::vector<int> order(kFaces);
        std::iota(order.begin(), order.end(), 0);
        for (int i = kFaces - 1; i > 0; --i) std::swap(order[static_cast<std::size_t>(i)], order[static_cast<std::size_t>(rng.range(0, i))]);
        order.resize(static_cast<std::size_t>(rng.range(1, c < 30 ? kFaces : 40)));
        const Outcome game = run(order, false, 1), ours = run(order, true, rng.range(1, 12));
        check(ours.wrong == 0, "a centre is wrong with ours in place", ours.wrong, c);
        check(ours.faces == game.faces && ours.data == game.data && ours.map == game.map && ours.capacity[0] == game.capacity[0] &&
                  ours.capacity[1] == game.capacity[1],
              "the tables are not the game's", c);
        control += game.wrong != 0;
        if (order.size() > 8) check(game.wrong != 0, "the game's own growth shows no wrong centre: the test sees nothing", c);
        kept += ours.kept;
        most = std::max(most, ours.most);
    }
    lent_block();
    full_list();
    long long asked = 0, asked_game = 0;
    const long long wrong = beside(rng, true, 60, asked), wrong_game = beside(rng, false, 60, asked_game);
    check(wrong == 0, "a centre read on another thread is wrong with ours in place", wrong, asked);
    std::printf("%s: %d failed; %d cases, %zu blocks kept, at most %zu in a frame; a wrong centre in %d of them with the game's own growth; "
                "beside three threads %lld of %lld centres wrong, with the game's own %lld of %lld\n",
                name, g_failed, kCases, kept, most, control, wrong, asked, wrong_game, asked_game);
    return g_failed != 0;
}
