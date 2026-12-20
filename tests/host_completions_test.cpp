// Host completions (host/host_completions.cpp), without the game or a GPU: a
// counter stands for the timeline. Nothing is stored before its submission has
// run; what is due is stored, 4 bytes or 8, and stored once; applied() is past
// a completion's submission before its value is in memory; ~0 (no GPU any more)
// stores everything; a completion stored at once is counted apart; the compare
// mode counts a token due with its label's submission, one earlier, one later
// and one with no label. Then a command processor adding, a GPU running and two
// appliers racing: every value lands exactly once, never before its
// submission, and whoever reads it finds applied() past that submission. And
// the guard: nothing stored into a node or marker no longer at 2, counted.
// Built again with mutants (HOST_COMPLETIONS_MUTANTS), each of which must fail.
#include "host/host_completions.cpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

int g_hc_mutant = 0;

namespace {

int g_failed = 0;
bool g_quiet = false;
void check_that(bool ok, const char* what, int line) {
    if (ok) return;
    if (++g_failed <= 40 && !g_quiet) std::printf("FAIL (line %d): %s\n", line, what);
}
#define CHECK(x) check_that((x), #x, __LINE__)

using host_completions::kPoolRelease;
using host_completions::kArenaRetire;

// Nodes, as the pool has them: a state word each, 2 when released.
struct alignas(8) Node {
    std::uint64_t state = 2;
    std::uint64_t pad[5] = {};
};

std::uint64_t va_of(void* p) { return reinterpret_cast<std::uint64_t>(p); }

void basics() {
    host_completions::test_reset();
    Node a, b, c;
    host_completions::add(kPoolRelease, 3, va_of(&a), 4, 4);
    host_completions::add(kPoolRelease, 3, va_of(&b), 4, 4);
    host_completions::add(kPoolRelease, 5, va_of(&c), 0x1122334455667788ull, 8);
    CHECK(host_completions::queued() == 3);
    // Three submissions run (0, 1, 2): submission 3's are not due.
    CHECK(host_completions::apply(3) == 0);
    CHECK(a.state == 2 && b.state == 2 && c.state == 2);
    CHECK(host_completions::applied() == 3);
    // Four: submission 3's two are stored, as 32 bits over the state's low half.
    CHECK(host_completions::apply(4) == 2);
    CHECK(a.state == 4 && b.state == 4 && c.state == 2);
    CHECK(host_completions::queued() == 1);
    // A count that goes back stores nothing more and keeps applied() where it was.
    CHECK(host_completions::apply(2) == 0);
    CHECK(host_completions::applied() == 4);
    // Stored once: a later apply does not store again over a node the walk reset.
    a.state = 0;
    CHECK(host_completions::apply(5) == 0);
    CHECK(a.state == 0 && c.state == 2);
    // Eight bytes, whole.
    CHECK(host_completions::apply(6) == 1);
    CHECK(c.state == 0x1122334455667788ull);
    CHECK(host_completions::queued() == 0 && host_completions::stored() == 3);
    // No GPU any more: everything.
    Node d, e;
    host_completions::add(kPoolRelease, 100, va_of(&d), 4, 4);
    host_completions::add(kPoolRelease, 1000, va_of(&e), 4, 4);
    CHECK(host_completions::apply(~0ull) == 2);
    CHECK(d.state == 4 && e.state == 4);
    // At once.
    Node f;
    host_completions::stored_at_once(kPoolRelease, va_of(&f), 4, 4);
    CHECK(f.state == 4 && host_completions::stored() == 6);
    // Out of order (after 1000): counted, and the later one waits behind the earlier (never early).
    Node g, h;
    host_completions::add(kPoolRelease, 50, va_of(&g), 4, 4);
    host_completions::add(kPoolRelease, 40, va_of(&h), 4, 4);
    CHECK(host_completions::apply(45) == 0);
    CHECK(g.state == 2 && h.state == 2);
    CHECK(host_completions::apply(51) == 2);
    CHECK(g.state == 4 && h.state == 4);
    CHECK(host_completions::report().find("2 out of order") != std::string::npos);  // 50 and 40, both after 1000
}

void compare() {
    host_completions::test_reset();
    host_completions::compare_token(kPoolRelease, 0x1000, 7);
    host_completions::compare_label(0x2000, 7);  // another writer's label: not this token's
    host_completions::compare_label(0x1000, 7);  // its own: the same submission
    host_completions::compare_token(kPoolRelease, 0x1100, 8);
    host_completions::compare_label(0x1100, 9);  // the token earlier than its label
    host_completions::compare_token(kPoolRelease, 0x1200, 9);
    host_completions::compare_label(0x1200, 8);  // later
    host_completions::compare_token(kPoolRelease, 0x1300, 9);
    host_completions::compare_token(kPoolRelease, 0x1400, 9);  // the one before met no label
    host_completions::compare_label(0x1400, 9);
    CHECK(host_completions::g_cmp_same.load() == 2);
    CHECK(host_completions::g_cmp_earlier.load() == 1);
    CHECK(host_completions::g_cmp_later.load() == 1);
    CHECK(host_completions::g_cmp_no_label.load() == 1);
}

// The strict check: a token's submission against the one the command processor recorded its work before it into.
void strict() {
    host_completions::test_reset();
    host_completions::check_due(kPoolRelease, 0x1000, 7, ~0ull);  // nothing recorded yet on this thread: not checked
    host_completions::check_due(kPoolRelease, 0x1000, 7, 7);      // its own submission
    host_completions::check_due(kArenaRetire, 0x2000, 9, 7);      // a later one (the recording went between them)
    host_completions::check_due(kPoolRelease, 0x3000, 6, 7);      // before its work: the one that must never be
    CHECK(host_completions::g_strict_checked.load() == 3);
    CHECK(host_completions::g_strict_earlier.load() == 1);
    CHECK(host_completions::report().find("1 due earlier (must be 0)") != std::string::npos);
}

// A command processor adds with growing submissions, a GPU runs them, two
// threads apply; each node remembers the submission it was due with, and a
// reader that sees its value checks the GPU had run it and applied() is past
// it. Every loop has a deadline: a mutant that never empties the queue fails
// rather than hangs.
void race() {
    host_completions::test_reset();
    constexpr int kNodes = 200000;
    std::vector<Node> nodes(kNodes);
    std::vector<std::uint64_t> due(kNodes);
    std::atomic<std::uint64_t> gpu{0};       // submissions run
    std::atomic<std::uint64_t> recorded{0};  // the submission being recorded
    std::atomic<bool> done{false}, gpu_done{false};
    std::atomic<int> early{0}, behind{0}, twice{0};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    const auto late = [&] { return std::chrono::steady_clock::now() > deadline; };
    std::thread cp([&] {
        for (int k = 0; k < kNodes; ++k) {
            if ((k & 63) == 0) recorded.fetch_add(1);
            due[k] = recorded.load();
            __atomic_store_n(&nodes[k].state, 2, __ATOMIC_RELAXED);
            host_completions::add(kPoolRelease, due[k], va_of(&nodes[k]), 4, 4);
        }
        done = true;
    });
    // The GPU runs what has been handed over: the recording under way only once the command processor is done.
    std::thread gpu_thread([&] {
        while (!late()) {
            const bool fin = done.load();
            const std::uint64_t limit = fin ? recorded.load() + 1 : recorded.load();
            if (gpu.load() < limit) {
                gpu.fetch_add(1);
            } else if (fin) {
                break;
            } else {
                std::this_thread::yield();
            }
        }
        gpu_done = true;
    });
    auto applier = [&] {
        while (!(gpu_done.load() && host_completions::stored() >= static_cast<std::uint64_t>(kNodes)) && !late()) {
            host_completions::apply(gpu.load());
            std::this_thread::yield();
        }
    };
    std::thread a1(applier), a2(applier);
    std::thread reader([&] {
        for (int k = 0; k < kNodes && !late();) {
            const std::uint64_t s = __atomic_load_n(&nodes[k].state, __ATOMIC_ACQUIRE);
            if (s == 4) {
                if (gpu.load() <= due[k]) early.fetch_add(1);
                if (host_completions::applied() <= due[k]) behind.fetch_add(1);
                ++k;
            } else if (s != 2) {
                twice.fetch_add(1);
                ++k;
            }
        }
    });
    cp.join();
    gpu_thread.join();
    a1.join();
    a2.join();
    reader.join();
    CHECK(!late());
    int stored = 0;
    for (const Node& n : nodes) stored += n.state == 4;
    CHECK(stored == kNodes);
    CHECK(early.load() == 0);
    CHECK(behind.load() == 0);
    CHECK(twice.load() == 0);
    CHECK(host_completions::stored() == static_cast<std::uint64_t>(kNodes));
    CHECK(host_completions::queued() == 0);
}

// applied() is past a completion's submission before its value is stored:
// looked at just before each store.
std::uint64_t g_watch_due = 0;
int g_watch_behind = 0, g_watch_seen = 0;
void on_store(std::uint64_t) {
    ++g_watch_seen;
    if (host_completions::applied() <= g_watch_due) ++g_watch_behind;
}
void order() {
    host_completions::test_reset();
    Node a;
    g_watch_due = 9;
    host_completions::add(kPoolRelease, 9, va_of(&a), 4, 4);
    host_completions::g_test_on_store = &on_store;
    host_completions::apply(10);
    host_completions::g_test_on_store = nullptr;
    CHECK(g_watch_seen == 1);
    CHECK(g_watch_behind == 0);
    CHECK(a.state == 4);
}

// The guard: a completion goes only into a word still at 2. A node the pool
// freed and handed out again (its holder's bytes used, or free at 0), a marker
// of a chunk in use again (1): left as they are, counted, and in the report's
// strict part; the ones still waiting are stored as ever.
void guarded() {
    host_completions::test_reset();
    Node held, freed, waiting;
    held.state = 0x100;  // the draw tables' bytes used: a holder's block, released and handed out again since
    freed.state = 0;
    std::uint64_t in_use = 1, retired = 2;
    host_completions::add(kPoolRelease, 1, va_of(&held), 4, 4);
    host_completions::add(kPoolRelease, 1, va_of(&freed), 4, 4);
    host_completions::add(kPoolRelease, 1, va_of(&waiting), 4, 4);
    host_completions::add(kArenaRetire, 1, va_of(&in_use), 0, 8);
    host_completions::add(kArenaRetire, 1, va_of(&retired), 0, 8);
    CHECK(host_completions::apply(2) == 2);
    CHECK(held.state == 0x100 && freed.state == 0 && in_use == 1);
    CHECK(waiting.state == 4 && retired == 0);
    CHECK(host_completions::refused(kPoolRelease) == 2 && host_completions::refused(kArenaRetire) == 1);
    CHECK(host_completions::queued() == 0);  // refused ones leave the queue too
    host_completions::check_due(kPoolRelease, 0x1000, 7, 7);
    CHECK(host_completions::report().find("0 due earlier (must be 0), 3 completions refused") != std::string::npos);
}

// Every check once; the failures it found.
int check_all() {
    const int before = g_failed;
    basics();
    compare();
    strict();
    order();
    race();
    guarded();
    return g_failed - before;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (check_all()) {
        std::printf("host_completions_test: %d failures\n", g_failed);
        return 1;
    }
    static const char* const kMistake[] = {"",
                                           "a completion due one submission early",
                                           "applied() raised after the stores",
                                           "a completion stored with its own submission still running",
                                           "eight bytes stored as four",
                                           "the queue's count not taken down",
                                           "a completion stored into a word no longer at 2"};
    int missed = 0;
    for (int m = 1; m <= 6; ++m) {
        g_hc_mutant = m;
        g_quiet = true;
        const int bad = check_all();
        g_quiet = false;
        g_hc_mutant = 0;
        g_failed -= bad;
        if (bad) {
            std::printf("  mistake %d (%s) caught: %d checks failed\n", m, kMistake[m], bad);
        } else {
            std::printf("FAIL: mistake %d (%s) not caught\n", m, kMistake[m]);
            ++missed;
        }
    }
    if (missed) {
        std::printf("host_completions_test: %d mistakes not caught\n", missed);
        return 1;
    }
    std::printf("host_completions_test: ok\n");
    return 0;
}
