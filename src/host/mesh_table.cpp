// The meshes drawn from the game's buffers, cut into runs of triangles (mesh_table.h).
#include "host/mesh_table.h"

#include "core/portable.h"
#include "host/gxvk_table.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace mesh_table {

namespace {

using ull = unsigned long long;

struct Key {
    struct Of {
        std::uint64_t buffer = 0;  // its number; 0: none
        std::uint32_t at = 0, stride = 0;
        bool operator==(const Of&) const = default;
    };
    std::uint32_t at = 0, count = 0;
    std::int32_t base = 0;
    bool wide = false;
    mesh_runs::Field field;
    Of position, part;
    bool operator==(const Key&) const = default;
};

// A buffer as the draw that asked found it. Its entry may have become another's when the maker looks: only what is atomic in
// it is read then.
struct Source {
    const gxvk::BufferEntry* entry = nullptr;
    std::uint64_t number = 0, memory = 0;
    std::uint32_t bytes = 0;
};

enum State : std::uint32_t { kAsked, kReady, kWhole };

struct Node {
    Key key;
    Source indices, position, part;
    Node* next = nullptr;               // in its bucket; set before it is there
    std::atomic<std::uint32_t> state{kAsked};
    std::atomic<std::uint32_t> held{2};  // by its index buffer, and by the maker until it is done with it
    mesh_runs::Mesh mesh;               // the maker's until the state says ready
};

constexpr std::uint32_t kBucketBits = 6;

struct Tally {
    std::atomic<std::uint64_t> asked{0}, made{0}, whole{0}, ended{0}, triangles{0}, pieces{0}, bytes{0}, ns{0}, kept{0};
};
Tally g_n;
std::atomic<Read> g_read{&host_read_safe};

std::size_t bytes_of(const Node& n) {
    return sizeof n + n.mesh.parts.capacity() * sizeof n.mesh.parts[0] + n.mesh.whole.capacity() * sizeof n.mesh.whole[0] +
           n.mesh.pieces.capacity() * sizeof n.mesh.pieces[0];
}

void let_go(Node* n) {
    if (n->held.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
    if (n->state.load(std::memory_order_relaxed) == kReady) {
        g_n.kept.fetch_sub(1, std::memory_order_relaxed);
        g_n.pieces.fetch_sub(n->mesh.pieces.size(), std::memory_order_relaxed);
        g_n.bytes.fetch_sub(bytes_of(*n), std::memory_order_relaxed);
    }
    delete n;
}

// Whether it is still the buffer the draw found, alive: asked once its bytes were read, so that they were its own.
bool alive(const Source& s) {
    const std::uint32_t state = gxvk::entry_state(s.entry->word.load(std::memory_order_acquire));
    return (state == gxvk::kEntryMade || state == gxvk::kEntryPlaced) && s.entry->number.load(std::memory_order_relaxed) == s.number;
}

struct Maker {
    std::mutex mu;
    std::condition_variable work, idle;
    std::deque<Node*> asked;       // under mu
    bool busy = false;             // under mu
    std::map<std::string, std::uint64_t> whys;  // under mu: why meshes are drawn whole

    // The maker's own.
    std::vector<std::uint8_t> indices, position, part;

    void run() {
        host_thread_set_name("bb-meshes");
        host_thread_below_normal();
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            if (asked.empty()) {
                busy = false;
                idle.notify_all();
                work.wait(lk, [this] { return !asked.empty(); });
            }
            busy = true;
            Node* const n = asked.front();
            asked.pop_front();
            lk.unlock();
            const auto from = std::chrono::steady_clock::now();
            const char* const why = make(*n);
            g_n.ns.fetch_add(static_cast<std::uint64_t>(std::chrono::nanoseconds(std::chrono::steady_clock::now() - from).count()),
                             std::memory_order_relaxed);
            lk.lock();
            if (why) ++whys[why];
            lk.unlock();
            let_go(n);
            lk.lock();
        }
    }

    bool copy(const Source& s, std::uint64_t at, std::uint64_t bytes, std::vector<std::uint8_t>& to) {
        to.resize(bytes);
        return g_read.load(std::memory_order_relaxed)(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(s.memory + at)), to.data(), bytes);
    }

    // The mesh cut and shown to the draws. Null, or why it is drawn whole.
    const char* make(Node& n) {
        const char* const why = cut(n);
        if (why) {
            n.mesh = {};
            n.state.store(kWhole, std::memory_order_release);
            return why;
        }
        g_n.made.fetch_add(1, std::memory_order_relaxed);
        g_n.triangles.fetch_add(n.mesh.triangles, std::memory_order_relaxed);
        g_n.kept.fetch_add(1, std::memory_order_relaxed);
        g_n.pieces.fetch_add(n.mesh.pieces.size(), std::memory_order_relaxed);
        g_n.bytes.fetch_add(bytes_of(n), std::memory_order_relaxed);
        n.state.store(kReady, std::memory_order_release);
        return nullptr;
    }

    const char* cut(Node& n) {
        static const char* const kEnded = "a buffer of it had ended";
        const auto ended = [] {
            g_n.ended.fetch_add(1, std::memory_order_relaxed);
            return kEnded;
        };
        const auto refused = [](const char* why) {
            g_n.whole.fetch_add(1, std::memory_order_relaxed);
            return why;
        };
        const Key& k = n.key;
        const std::uint32_t size = k.wide ? 4 : 2, count = k.count / 3 * 3;
        if (!count || k.at > n.indices.bytes || std::uint64_t{count} * size > n.indices.bytes - k.at) return refused("its indices run past their buffer");
        if (!copy(n.indices, k.at, std::uint64_t{count} * size, indices)) return ended();
        std::int64_t low = INT64_MAX, high = INT64_MIN;
        for (std::uint32_t i = 0; i < count; ++i) {
            std::uint32_t v = 0;
            std::memcpy(&v, indices.data() + std::size_t{i} * size, size);
            low = std::min(low, std::int64_t{v} + k.base);
            high = std::max(high, std::int64_t{v} + k.base);
        }
        // The vertices they name, and no more: [low, high] of either element.
        const auto fits = [&](const Source& s, const Key::Of& e, std::uint32_t bytes) {
            return low >= 0 && static_cast<std::uint64_t>(high) * e.stride + e.at + bytes <= s.bytes;
        };
        const auto span = [&](const Key::Of& e, std::uint32_t bytes) { return static_cast<std::uint64_t>(high - low) * e.stride + bytes; };
        const std::uint32_t reach = std::uint32_t{k.field.byte} + k.field.bytes;
        mesh_runs::Source s;
        s.indices = indices.data();
        s.count = count;
        s.wide = k.wide;
        s.field = k.field;
        // (Vertex `low` is the copies' first.)
        const std::int64_t base = k.base - low;
        const bool in = fits(n.position, k.position, 12) && (!k.field.bytes || fits(n.part, k.part, reach));
        if (in) {
            if (!copy(n.position, static_cast<std::uint64_t>(low) * k.position.stride + k.position.at, span(k.position, 12), position)) return ended();
            if (k.field.bytes && !copy(n.part, static_cast<std::uint64_t>(low) * k.part.stride + k.part.at, span(k.part, reach), part)) return ended();
        }
        // The bytes read, the buffers asked: one that has ended since may have had another's bytes in its memory. (Read
        // first, asked then; the other side retires a buffer first and gives its memory away then.)
        std::atomic_thread_fence(std::memory_order_acquire);
        if (!alive(n.indices) || !alive(n.position) || (k.field.bytes && !alive(n.part))) return ended();
        if (!in || base < INT32_MIN || base > INT32_MAX) return refused("an index past the vertices");
        s.base = static_cast<std::int32_t>(base);
        s.position = position.data();
        s.position_bytes = position.size();
        s.position_stride = k.position.stride;
        if (k.field.bytes) {
            s.part = part.data();
            s.part_bytes = part.size();
            s.part_stride = k.part.stride;
        }
        if (const char* const why = mesh_runs::make(s, n.mesh)) return refused(why);
        n.mesh.pieces.shrink_to_fit();
        return nullptr;
    }
};

Maker& maker() {
    static Maker* const m = [] {
        auto* const made = new Maker;  // never destroyed: its thread runs until the program's end
        std::thread([made] { made->run(); }).detach();
        return made;
    }();
    return *m;
}

Source source_of(const gxvk::BufferEntry* e) {
    if (!e) return {};
    return {e, e->number.load(std::memory_order_relaxed), e->memory, e->bytes};
}

}  // namespace

struct Meshes {
    std::atomic<Node*> bucket[1u << kBucketBits] = {};
};

const mesh_runs::Mesh* find(const Draw& d) {
    Key k;
    k.at = d.at;
    k.count = d.count;
    k.base = d.base;
    k.wide = d.wide;
    k.position = {d.position.buffer->number.load(std::memory_order_relaxed), d.position.at, d.position.stride};
    if (d.field.bytes) {
        k.field = d.field;
        k.part = {d.part.buffer->number.load(std::memory_order_relaxed), d.part.at, d.part.stride};
    }
    const std::uint32_t b = (d.at / 2) * 0x9e3779b1u >> (32 - kBucketBits);
    Meshes* of = d.indices->meshes.load(std::memory_order_acquire);
    if (!of) {
        auto* const first = new Meshes;
        if (d.indices->meshes.compare_exchange_strong(of, first, std::memory_order_acq_rel, std::memory_order_acquire)) of = first;
        else delete first;
    }
    Node* const head = of->bucket[b].load(std::memory_order_acquire);
    const auto in = [&k](Node* from, const Node* to) {
        while (from != to && !(from->key == k)) from = from->next;
        return from == to ? nullptr : from;
    };
    if (const Node* const n = in(head, nullptr)) return n->state.load(std::memory_order_acquire) == kReady ? &n->mesh : nullptr;
    // The first draw of it: asked for, unless another thread's draw has just done so.
    auto* const n = new Node;
    n->key = k;
    n->indices = source_of(d.indices);
    n->position = source_of(d.position.buffer);
    if (d.field.bytes) n->part = source_of(d.part.buffer);
    n->next = head;
    while (!of->bucket[b].compare_exchange_weak(n->next, n, std::memory_order_acq_rel, std::memory_order_acquire)) {
        if (in(n->next, head)) {
            delete n;
            return nullptr;
        }
    }
    g_n.asked.fetch_add(1, std::memory_order_relaxed);
    Maker& m = maker();
    {
        std::lock_guard<std::mutex> lk(m.mu);
        m.asked.push_back(n);
    }
    m.work.notify_one();
    return nullptr;
}

void forget(gxvk::BufferEntry& e) {
    Meshes* const of = e.meshes.exchange(nullptr, std::memory_order_acquire);
    if (!of) return;
    for (std::atomic<Node*>& b : of->bucket) {
        for (Node* n = b.load(std::memory_order_acquire); n;) {
            Node* const next = n->next;
            let_go(n);
            n = next;
        }
    }
    delete of;
}

void read_with(Read read) { g_read.store(read, std::memory_order_relaxed); }

void settle() {
    Maker& m = maker();
    std::unique_lock<std::mutex> lk(m.mu);
    m.idle.wait(lk, [&m] { return m.asked.empty() && !m.busy; });
}

Counts counts() {
    const auto of = [](const std::atomic<std::uint64_t>& a) { return a.load(std::memory_order_relaxed); };
    Counts c;
    c.asked = of(g_n.asked);
    c.made = of(g_n.made);
    c.whole = of(g_n.whole);
    c.ended = of(g_n.ended);
    c.triangles = of(g_n.triangles);
    c.pieces = of(g_n.pieces);
    c.bytes = of(g_n.bytes);
    c.ns = of(g_n.ns);
    c.kept = of(g_n.kept);
    return c;
}

std::string report() {
    const Counts c = counts();
    if (!c.asked) return {};
    std::string whys;
    {
        Maker& m = maker();
        std::lock_guard<std::mutex> lk(m.mu);
        for (const auto& [why, n] : m.whys) whys += (whys.empty() ? " (" : ", ") + why + " " + std::to_string(n);
    }
    if (!whys.empty()) whys += ")";
    char b[512];
    std::snprintf(b, sizeof b,
                  "meshes in runs of %u triangles: %llu asked for, %llu cut (%.1f M triangles, %.1f ms of bb-meshes' time), %llu drawn whole%s; "
                  "%llu kept now, %.1f MiB, %llu pieces",
                  mesh_runs::kRun, static_cast<ull>(c.asked), static_cast<ull>(c.made), static_cast<double>(c.triangles) / 1e6,
                  static_cast<double>(c.ns) / 1e6, static_cast<ull>(c.whole + c.ended), whys.c_str(), static_cast<ull>(c.kept),
                  static_cast<double>(c.bytes) / (1 << 20), static_cast<ull>(c.pieces));
    return b;
}

}  // namespace mesh_table
