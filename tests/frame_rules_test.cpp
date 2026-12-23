// The rules a draw is made by (host/frame_rules.h).
//
//  - The same from one frame to the next while nothing changes: a pool's draw recorded in one frame is drawn in the next.
//  - Others where any of it changes: the scene or its depth, the settings, the method, its mip bias, a switch.
//  - The scene's and its depth's changes are counted, a value set again as it is not.
//  - The upscaler's run and the scene's last draw hold for eight flips, counted as before; a flip count read a moment
//    before the run's own is no pause.
//  - The mip bias counts only while it is taken.
//  - A commit beside a thread that changes them, by a model: what it read at any moment is what its rules say, or it is
//    given up. Without the second look it is not (checked too: the model shows the defect).
#include "host/frame_rules.h"

#include <atomic>
#include <cstdio>
#include <thread>

using frame_rules::Changes;
using frame_rules::Learned;
using frame_rules::Now;
using frame_rules::recent;
using frame_rules::Rules;
using frame_rules::rules_of;

namespace {

int g_failures = 0;
#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            std::printf("%s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_failures;                                                \
        }                                                                \
    } while (0)

int g_settings[2];

Now frame(std::uint64_t flip) {
    Now n;
    n.learned = 4;
    n.flip = flip;
    n.ran_flip = flip;   // the frame before's (its flip + 1)
    n.seen_flip = flip;
    n.settings = &g_settings[0];
    n.bias = -1.0f;
    n.method = 4;
    return n;
}

void same_and_other() {
    for (std::uint64_t f = 1; f < 100; ++f) CHECK(rules_of(frame(f)) == rules_of(frame(f + 1)));
    const Rules r = rules_of(frame(50));
    const auto other = [&](auto change) {
        Now n = frame(50);
        change(n);
        return !(rules_of(n) == r);
    };
    CHECK(other([](Now& n) { n.learned = 6; }));
    CHECK(other([](Now& n) { n.settings = &g_settings[1]; }));
    CHECK(other([](Now& n) { n.capture = true; }));
    CHECK(other([](Now& n) { n.method = 0; }));
    CHECK(other([](Now& n) { n.method = 1; }));
    CHECK(other([](Now& n) { n.bias = -1.585f; }));
    CHECK(other([](Now& n) { n.framegen = true; }));
    CHECK(other([](Now& n) { n.hooks = true; }));
    CHECK(other([](Now& n) { n.hooks_motion = true; }));
    CHECK(other([](Now& n) { n.ran_flip = 0; }));
    CHECK(other([](Now& n) { n.seen_flip = 0; }));
}

void changes() {
    Learned<std::uint64_t> scene, depth;
    Changes c;
    CHECK(scene == 0 && depth == 0 && c.number() == 0);
    c.set<std::uint64_t>(scene, 0x110000000);
    c.set<std::uint64_t>(depth, 0x120000000);
    const std::uint64_t n = c.number();
    CHECK(scene == 0x110000000 && depth == 0x120000000 && n == 4);
    c.set<std::uint64_t>(depth, 0x120000000);  // each draw into the scene says it again
    CHECK(c.number() == n);
    c.set<std::uint64_t>(depth, 0);
    c.set<std::uint64_t>(depth, 0x120000000);  // forgotten and learned again: the values are back, the number is not
    CHECK(depth == 0x120000000 && c.number() != n);
}

void pauses() {
    CHECK(!recent(0, 0) && !recent(0, 5));
    // As the renderer counted before: `at && flip + 1 - at <= 8`.
    for (std::uint64_t at = 1; at < 40; ++at) {
        for (std::uint64_t flip = at - 1; flip < 60; ++flip) CHECK(recent(at, flip) == (flip + 1 - at <= 8));
    }
    CHECK(recent(21, 19));  // run at flip 20, the count read as 19 a moment before
    Now n = frame(50);
    n.flip = 57;
    CHECK(rules_of(n) == rules_of(frame(50)));
    n.flip = 58;
    CHECK(!(rules_of(n) == rules_of(frame(50))));
    // The bias counts only while it is taken: with the upscaler's last run long past, or none running, another is no change.
    Now a = frame(50), b = frame(50);
    a.ran_flip = b.ran_flip = 3;
    b.bias = -0.5f;
    CHECK(rules_of(a) == rules_of(b));
    a = b = frame(50);
    a.method = b.method = 0;
    b.bias = -0.5f;
    CHECK(rules_of(a) == rules_of(b));
}

// A commit reads the depth twice, as a draw does (its camera block, then its viewport), beside a thread that forgets it
// and learns another, over and over. Counts the commits kept with two reads that differ - one is not their rules' - and
// those a look at the rules before it alone would have kept.
void beside_a_change() {
    Learned<std::uint64_t> depth;
    Changes changes;
    std::atomic<bool> stop{false};
    std::thread writer([&] {
        for (std::uint64_t k = 1; !stop.load(std::memory_order_relaxed); ++k) {
            changes.set<std::uint64_t>(depth, 0);
            for (int i = 0; i < 40; ++i) std::atomic_signal_fence(std::memory_order_seq_cst);
            changes.set<std::uint64_t>(depth, 1 + k % 2);  // (values come back: the number tells them apart)
            for (int i = 0; i < 400; ++i) std::atomic_signal_fence(std::memory_order_seq_cst);
        }
    });
    const auto now = [&] {
        Now n = frame(50);
        n.learned = changes.number();
        return rules_of(n);
    };
    std::uint64_t kept = 0, wrong = 0, wrong_once = 0;
    Rules last = now();
    for (int c = 0; (c < 400000 || !wrong_once || !kept) && c < 40000000; ++c) {
        const std::uint64_t first = depth;
        for (int i = 0; i < 20; ++i) std::atomic_signal_fence(std::memory_order_seq_cst);
        const std::uint64_t second = depth;
        if (first != second) ++wrong_once;
        const Rules end = now();
        if (end == last && !(end.learned & 1)) {  // (odd: no draw's place has such rules)
            ++kept;
            if (first != second) ++wrong;
        }
        last = end;  // (the next commit's rules before it began)
    }
    stop = true;
    writer.join();
    std::printf("commits kept %llu, kept with another read %llu; by one look %llu\n", static_cast<unsigned long long>(kept),
                static_cast<unsigned long long>(wrong), static_cast<unsigned long long>(wrong_once));
    CHECK(kept > 0);
    CHECK(wrong == 0);
    CHECK(wrong_once > 0);
}

}  // namespace

int main() {
    same_and_other();
    changes();
    pauses();
    beside_a_change();
    if (g_failures) std::printf("%d failed\n", g_failures);
    else std::printf("frame_rules_test: all passed\n");
    return g_failures ? 1 : 0;
}
