// GX's buffers by where their memory starts (engine/buffers_at.h): what a word
// says, against the resource's own fields; the table, against the index it
// stands beside, through every change the registry makes; and read by other
// threads meanwhile.

#include "engine/buffers_at.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

namespace run_lookups {
const int g_mode = 1;
}

namespace {

int g_failed = 0;
#define CHECK(x)                                                        \
    do {                                                                \
        if (!(x)) {                                                     \
            std::printf("%s:%d: %s\n", __FILE__, __LINE__, #x);         \
            if (++g_failed > 20) std::exit(1);                          \
        }                                                               \
    } while (0)

using namespace buffers_at;

struct Resource {
    bool alive = true;
    std::uint8_t type = 1, usage = 0, bind = 0;
    std::uint64_t memory = 0;
    std::uint32_t bytes = 0;
    Word word() const { return word_of(alive, type, usage, bind, bytes); }
};

void modes() {
    CHECK(mode_of(nullptr) == kTable && mode_of("") == kTable && mode_of("1") == kTable && mode_of("yes") == kTable);
    CHECK(mode_of("0") == kLocked && mode_of("compare") == kCompare && mode_of("2") == kCompare);
}

// What the registry's lock was taken for, and what it answered.
void words() {
    for (const bool alive : {false, true}) {
        for (int type = 0; type < 5; ++type) {
            for (int usage = 0; usage < 4; ++usage) {
                for (int bind = 0; bind < 256; ++bind) {
                    for (const std::uint32_t bytes : {0u, 1u, 16u, 4096u, 0x7fffffffu, 0xffffffffu}) {
                        const Word w = word_of(alive, static_cast<std::uint8_t>(type), static_cast<std::uint8_t>(usage), static_cast<std::uint8_t>(bind), bytes);
                        const bool buffer = alive && type == 1;
                        CHECK((w != 0) == buffer);
                        CHECK(constant(w) == (buffer && bind == 0x4));
                        for (const std::uint64_t n : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{bytes} - (bytes ? 1 : 0), std::uint64_t{bytes}, std::uint64_t{bytes} + 1}) {
                            CHECK(rewritten_vertices(w, n) == (buffer && n && n <= bytes && usage == 2 && (bind & 3) && !(bind & ~3)));
                        }
                        if (!buffer) continue;
                        CHECK(usage_of(w) == usage && bind_of(w) == bind && bytes_of(w) == bytes);
                    }
                }
            }
        }
    }
}

// The registry in small: holders and the index by memory, changed as
// gx_resources.cpp changes them.
struct Registry {
    std::unordered_map<std::uint64_t, Resource> by_holder;
    std::map<std::uint64_t, std::uint64_t> by_memory;
    std::atomic<std::uint64_t> shape{1};
    Table table{64};
    bool idle = false;

    void make(std::uint64_t key, const Resource& r) {
        end(key);
        if (const auto m = by_memory.find(r.memory); m != by_memory.end() && m->second != key) by_holder.erase(m->second);
        taken(by_memory, table, r.memory, key, r.word(), shape, idle);
        by_holder[key] = r;
    }
    void end(std::uint64_t key) {
        const auto h = by_holder.find(key);
        if (h == by_holder.end()) return;
        if (const auto m = by_memory.find(h->second.memory); m != by_memory.end() && m->second == key) left(by_memory, table, m, shape, idle);
        by_holder.erase(h);
    }
    void move(std::uint64_t key, std::uint64_t memory) {
        const auto h = by_holder.find(key);
        if (h == by_holder.end() || h->second.memory == memory) return;
        if (const auto m = by_memory.find(h->second.memory); m != by_memory.end() && m->second == key) left(by_memory, table, m, shape, idle);
        h->second.memory = memory;
        taken(by_memory, table, memory, key, h->second.word(), shape, idle);
    }
    void unmap(std::uint64_t va, std::uint64_t len) {
        for (auto it = by_memory.lower_bound(va); it != by_memory.end() && it->first < va + len;) {
            if (const auto h = by_holder.find(it->second); h != by_holder.end()) h->second.alive = false;
            const auto here = it++;
            left(by_memory, table, here, shape, idle);
        }
    }
    // The answer under the lock.
    Word asked(std::uint64_t memory) const {
        const auto m = by_memory.find(memory);
        if (m == by_memory.end()) return 0;
        const auto h = by_holder.find(m->second);
        return h == by_holder.end() ? 0 : h->second.word();
    }
};

std::uint64_t place(std::mt19937& r, int places) { return 0x200000000ull + 0x100ull * (r() % static_cast<unsigned>(places)); }

void changes() {
    std::mt19937 r(12);
    std::uint64_t words = 0, asked = 0;
    for (const int places : {4, 40, 4000}) {
        Registry g;
        for (int n = 0; n < 60000; ++n) {
            const std::uint64_t key = 1 + r() % static_cast<unsigned>(places);
            g.idle = r() % 50 == 0;
            const std::uint64_t before = g.shape.load();
            switch (r() % 8) {
                case 0:
                case 1:
                case 2:
                case 3: {
                    Resource s;
                    s.type = static_cast<std::uint8_t>(r() % 4 ? 1 : 3);
                    s.usage = static_cast<std::uint8_t>(r() % 3);
                    s.bind = static_cast<std::uint8_t>(r() % 2 ? 4 : r() % 16);
                    s.bytes = 16 * (1 + r() % 100);
                    s.memory = place(r, places);
                    g.make(key, s);
                    CHECK(g.shape.load() != before);
                    break;
                }
                case 4:
                case 5: g.end(key); break;
                case 6: g.move(key, place(r, places)); break;
                default:
                    if (r() % 40 == 0) g.unmap(place(r, places), 0x100ull * (1 + r() % 20));
            }
            for (int k = 0; k < 4; ++k) {
                const std::uint64_t at_ = place(r, places) + (r() % 10 ? 0 : 0x10);
                const Word w = g.asked(at_);
                CHECK(at(g.table, at_) == w);
                words += w != 0;
                ++asked;
            }
        }
        for (int k = 0; k < places; ++k) CHECK(at(g.table, 0x200000000ull + 0x100ull * static_cast<unsigned>(k)) == g.asked(0x200000000ull + 0x100ull * static_cast<unsigned>(k)));
        CHECK(places < 4000 || g.table.sweeps() > 0);
    }
    CHECK(words > asked / 8 && words < asked);
    CHECK(at(Table{64}, 0) == 0);
}

// A long session's: buffers made and ended at ever new places, textures' memory
// among them, and a few that stay. The table holds what is alive.
void session() {
    Registry g;
    std::uint64_t memory = 0x400000000ull;
    for (std::uint64_t n = 1; n <= 200000; ++n) {
        Resource s;
        s.type = n % 3 ? 1 : 3;
        s.bind = 4;
        s.bytes = 0x100;
        s.memory = memory += 0x100;
        g.make(n, s);
        if (n > 20) g.end(n - 20);
    }
    CHECK(g.by_memory.size() == 20 && g.table.sweeps() > 100 && g.table.slots() <= 256);
    for (std::uint64_t k = 0; k < 40; ++k) CHECK(at(g.table, memory - 0x100 * k) == g.asked(memory - 0x100 * k));
}

// Buffers that stay are read whole and right while others come and go beside them.
void threads() {
    Registry g;
    constexpr int kStay = 300;
    const auto stays = [](int k) {
        Resource s;
        s.usage = static_cast<std::uint8_t>(k % 3);
        s.bind = static_cast<std::uint8_t>(k % 2 ? 4 : 1 + k % 3);
        s.bytes = 16u * static_cast<unsigned>(1 + k);
        s.memory = 0x300000000ull + 0x1000ull * static_cast<unsigned>(k);
        return s;
    };
    for (int k = 0; k < kStay; ++k) g.make(100000 + static_cast<unsigned>(k), stays(k));
    std::atomic<bool> done{false};
    std::atomic<std::uint64_t> read{0}, wrong{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 3; ++t) {
        readers.emplace_back([&, t] {
            std::uint64_t n = 0;
            for (int k = t; !done.load(std::memory_order_acquire); k = (k + 7) % kStay, ++n) {
                const Resource s = stays(k);
                if (at(g.table, s.memory) != s.word()) wrong.fetch_add(1);
            }
            read.fetch_add(n);
        });
    }
    std::mt19937 r(5);
    for (int n = 0; n < 200000; ++n) {
        const std::uint64_t key = 1 + r() % 5000;
        if (r() % 2) {
            Resource s;
            s.bind = 4;
            s.bytes = 16;
            s.memory = place(r, 20000);
            g.make(key, s);
        } else {
            g.end(key);
        }
    }
    done.store(true, std::memory_order_release);
    for (std::thread& t : readers) t.join();
    CHECK(wrong.load() == 0);
    CHECK(g.table.sweeps() > 3);
    std::printf("buffers at: %llu looks beside %u sweeps, %llu wrong\n", static_cast<unsigned long long>(read.load()), g.table.sweeps(), static_cast<unsigned long long>(wrong.load()));
}

}  // namespace

int main() {
    modes();
    words();
    changes();
    session();
    threads();
    std::printf("buffers at: %s\n", g_failed ? "FAILED" : "ok");
    return g_failed ? 1 : 0;
}
