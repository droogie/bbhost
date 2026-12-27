// The meshes the game moves (host/moving_meshes.h).
//
//  - A mesh noted is known, once in the number however often it is drawn.
//  - A draw recorded ahead that asked in vain is told at its place of its own mesh's joining, and of no other's.
//  - The same beside a thread that notes meshes, by a model of the drawing pool: recorders ask ahead, one thread goes through the stream and learns
//    at the draws' places, and each draw it takes as recorded says what it would have said made there. (Without the
//    question at the splice it does not: checked too, the model shows the defect.)
#include "host/moving_meshes.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;
#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("%s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                \
        }                                                                \
    } while (0)

void alone() {
    MovingMeshes m;
    CHECK(m.number() == 0);
    CHECK(!m.known(0x1000));
    const std::uint64_t asked = 0x1000;
    std::uint64_t at = m.number();
    CHECK(!m.joined(&asked, 1, at));
    m.note(0x2000);
    m.note(0x2000);
    CHECK(m.number() == 1);
    CHECK(m.known(0x2000));
    CHECK(!m.joined(&asked, 1, at));  // another's
    m.note(0x1000);
    CHECK(m.number() == 2);
    CHECK(m.joined(&asked, 1, at));
    const std::uint64_t three[3] = {0x3000, 0x4000, 0x1000};
    CHECK(m.joined(three, 3, at));
    CHECK(!m.joined(three, 2, at));
    CHECK(!m.joined(three, 3, m.number()));  // none has joined since
    at = m.number();
    m.note(0x4000);
    CHECK(m.joined(three, 2, at));
}

// The stream: draws of the G-buffer and of the velocity pass, a mesh's first velocity draw somewhere behind its first
// G-buffer draws. `kAhead` recorder threads prepare the G-buffer's draws, each up to some draws before the stream's place.
struct Draw {
    std::uint64_t va = 0;
    bool velocity = false;
    std::atomic<int> state{0};  // 0 not recorded, 1 recorded
    bool moving = false;        // as recorded
    std::uint64_t at = 0;
};
std::uint64_t wrong(bool ask, std::uint64_t* taken) {
    constexpr int kDraws = 60000, kThreads = 3, kFar = 64;
    MovingMeshes m;
    std::unique_ptr<Draw[]> d(new Draw[kDraws]);
    std::uint64_t seed = 0x9e3779b97f4a7c15ull;
    const auto rnd = [&] {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    for (int k = 0; k < kDraws; ++k) {
        d[k].va = 0x1000 * (1 + k / 40 + rnd() % 8);  // eight meshes at a time, others as the stream goes on
        d[k].velocity = rnd() % 5 == 0;
    }
    std::atomic<int> place{0}, next{0};
    std::vector<std::thread> t;
    for (int w = 0; w < kThreads; ++w) {
        t.emplace_back([&] {
            for (;;) {
                const int k = next.fetch_add(1);
                if (k >= kDraws) return;
                while (place.load(std::memory_order_acquire) + kFar < k) std::this_thread::yield();
                if (d[k].velocity) continue;
                d[k].at = m.number();
                d[k].moving = m.known(d[k].va);
                d[k].state.store(1, std::memory_order_release);
            }
        });
    }
    std::uint64_t bad = 0;
    *taken = 0;
    for (int k = 0; k < kDraws; ++k) {
        place.store(k, std::memory_order_release);
        if (d[k].velocity) {
            m.note(d[k].va);
            continue;
        }
        if (k % 3 == 0) std::this_thread::yield();
        if (d[k].state.load(std::memory_order_acquire) != 1) continue;            // not recorded yet: made in order
        if (d[k].moving) continue;                                                // a character's: in order as well
        if (ask && m.joined(&d[k].va, 1, d[k].at)) continue;                      // joined since: in order
        ++*taken;
        if (m.known(d[k].va)) ++bad;
    }
    for (std::thread& x : t) x.join();
    return bad;
}

}  // namespace

int main() {
    alone();
    std::uint64_t taken = 0, all = 0, bad = 0;
    for (int r = 0; r < 6; ++r) {
        bad += wrong(true, &taken);
        all += taken;
    }
    CHECK(bad == 0);
    CHECK(all > 1000);
    std::uint64_t shown = 0;
    for (int r = 0; r < 40 && !shown; ++r) shown = wrong(false, &taken);
    CHECK(shown > 0);
    std::printf("moving_meshes_test: %llu draws taken as recorded, %llu wrong; without the question %llu wrong\n",
                static_cast<unsigned long long>(all), static_cast<unsigned long long>(bad), static_cast<unsigned long long>(shown));
    if (!g_failures) std::printf("moving_meshes_test: ok\n");
    return g_failures ? 1 : 0;
}
