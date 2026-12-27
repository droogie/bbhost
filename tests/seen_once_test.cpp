// Things said once (host/seen_once.h).
//
//  - A key is the first once, and never again; so is 0, and the key 0 stands for is its own.
//  - Keys that begin at the same place keep apart.
//  - Past its most keys none is the first, and those it has stay known.
//  - Threads asking the same keys at once: each key is the first for exactly one of them.
#include "host/seen_once.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <set>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;
#define CHECK(cond)                                                \
    do {                                                           \
        if (!(cond)) {                                             \
            std::printf("%s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                          \
        }                                                          \
    } while (0)

void alone() {
    SeenOnce<64, 16> s;
    CHECK(s.size() == 0);
    CHECK(s.first(5) && !s.first(5) && s.first(6) && !s.first(5) && !s.first(6));
    CHECK(s.first(0) && !s.first(0));
    CHECK(s.size() == 3);
    // Against a set, addresses as keys (their low bits alike).
    auto t = std::make_unique<SeenOnce<8192, 4096>>();
    std::set<std::uint64_t> model;
    std::uint64_t x = 88172645463325252ull;
    for (int i = 0; i < 20000; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        const std::uint64_t key = 0x7f0000000000ull + (x % 3000) * 64;
        CHECK(t->first(key) == model.insert(key).second);
    }
    CHECK(t->size() == model.size());
}

// Keys whose places begin together: found one after another.
void together() {
    SeenOnce<8, 4> s;
    std::vector<std::uint64_t> keys;
    for (std::uint64_t k = 1; keys.size() < 4; ++k) {
        if ((((k * 0x9e3779b97f4a7c15ull) >> 32) & 7) == 6) keys.push_back(k);  // (the last places: the search goes round)
    }
    for (const std::uint64_t k : keys) CHECK(s.first(k));
    for (const std::uint64_t k : keys) CHECK(!s.first(k));
    CHECK(s.size() == 4);
}

void full() {
    SeenOnce<64, 16> s;
    int firsts = 0;
    for (std::uint64_t k = 1; k <= 100; ++k) firsts += s.first(k);
    CHECK(firsts == 16 && s.size() == 16);
    for (std::uint64_t k = 1; k <= 100; ++k) CHECK(!s.first(k));
}

void threads() {
    constexpr int kThreads = 6, kKeys = 2000, kRounds = 40;
    for (int round = 0; round < kRounds; ++round) {
        auto s = std::make_unique<SeenOnce<8192, 4096>>();
        auto firsts = std::make_unique<std::atomic<int>[]>(kKeys);
        std::atomic<int> go{0};
        std::vector<std::thread> all;
        for (int t = 0; t < kThreads; ++t) {
            all.emplace_back([&, t] {
                go.fetch_add(1);
                while (go.load() < kThreads) {}
                for (int k = 0; k < kKeys; ++k) {
                    const int key = t % 2 ? kKeys - 1 - k : k;  // (from both ends: they meet at every key)
                    if (s->first(0x100000ull + static_cast<std::uint64_t>(key) * 8)) firsts[key].fetch_add(1);
                }
            });
        }
        for (std::thread& t : all) t.join();
        int wrong = 0;
        for (int k = 0; k < kKeys; ++k) wrong += firsts[k].load() != 1;
        CHECK(wrong == 0);
        CHECK(s->size() == static_cast<std::size_t>(kKeys));
    }
}

}  // namespace

int main() {
    alone();
    together();
    full();
    threads();
    if (g_failures) std::printf("%d failed\n", g_failures);
    else std::printf("seen_once_test: all passed\n");
    return g_failures ? 1 : 0;
}
