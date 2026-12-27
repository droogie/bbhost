// How long an import stays once it is gone while GX's buffers are bound in it
// (host/import_linger.h): played against a command processor, a pool and a
// queue at random - no import freed that a commit still to be spliced or a
// recording still to run names - and freed in the end.
#include "host/import_linger.h"

#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

using namespace import_linger;

void test_steps() {
    Wait w = gone(100);
    look(w, 100, 7);
    look(w, 100 + kCommitAge, 8);
    CHECK(!w.aged && !over(w, 1000));  // a commit made at flip 100 is still spliced here
    look(w, 101 + kCommitAge, 9);
    CHECK(w.aged && w.serial == 9);
    CHECK(!over(w, 9));  // the recording open then has not run
    CHECK(over(w, 10));
    look(w, 200, 50);  // (its serial stays the first one's)
    CHECK(w.serial == 9 && over(w, 10));
}

// A few that wait to be freed keep the whole gap between them; of many, half
// are gone in 0.7 s however many they are.
void test_pace() {
    CHECK(free_gap_ms(50, 0) == 50 && free_gap_ms(50, 1) == 50 && free_gap_ms(50, 20) == 50);
    CHECK(free_gap_ms(50, 21) == 47 && free_gap_ms(50, 100) == 10 && free_gap_ms(50, 5000) == 0);
    CHECK(free_gap_ms(0, 0) == 0 && free_gap_ms(0, 100) == 0);
    for (const std::size_t burst : {5, 20, 40, 100, 373, 6291}) {
        std::uint64_t half = 0, all = 0;
        for (std::size_t waiting = burst; waiting--;) {
            all += free_gap_ms(50, waiting);
            if (waiting >= burst / 2) half += free_gap_ms(50, waiting);
        }
        CHECK(half <= 1000);
        if (burst <= 20) CHECK(all == burst * 50);
    }
}

// One import at a time, named by commits of the pool while it lives; the
// command processor splices or drops them, submits recordings, and the queue
// runs them some time later.
void play(std::uint32_t seed) {
    std::mt19937 rng(seed);
    const auto roll = [&](std::uint32_t n) { return rng() % n; };
    struct Import {
        bool live = true, freed = false;
        Wait wait;
    };
    struct Commit {
        std::size_t import;
        std::uint64_t flip;
    };
    struct Recording {
        std::uint64_t serial;
        std::vector<std::size_t> names;
    };
    std::vector<Import> imports(1);
    std::deque<Commit> commits;
    std::deque<Recording> queue;
    std::uint64_t flip = 1000, serial = 1, completed = 1;
    Recording open{serial, {}};
    std::uint64_t went = 0, freed = 0, spliced_after = 0;
    for (int step = 0; step < 20000; ++step) {
        switch (roll(12)) {
            case 0: ++flip; break;
            case 1: case 2: case 3:  // the pool commits a draw in the import that lives
                commits.push_back({imports.size() - 1, flip});
                break;
            case 4: case 5: case 6:  // the command processor at the oldest commit's token
                if (!commits.empty()) {
                    const Commit c = commits.front();
                    commits.pop_front();
                    if (c.flip + kCommitAge < flip) break;  // too old: drawn in order
                    const Import& i = imports[c.import];
                    CHECK(!i.freed);
                    spliced_after += !i.live;
                    open.names.push_back(c.import);
                }
                break;
            case 7:  // a recording submitted
                queue.push_back(std::move(open));
                open = Recording{++serial, {}};
                break;
            case 8: case 9:  // the oldest one has run: the imports waited for are looked at
                if (!queue.empty()) {
                    for (const std::size_t n : queue.front().names) CHECK(!imports[n].freed);
                    completed = queue.front().serial + 1;
                    queue.pop_front();
                    for (Import& i : imports) {
                        if (i.live || i.freed) continue;
                        look(i.wait, flip, open.serial);
                        if (over(i.wait, completed)) i.freed = true, ++freed;
                    }
                }
                break;
            case 10:  // the import goes, another takes its place
                if (roll(8) == 0) {
                    imports.back().live = false;
                    imports.back().wait = gone(flip);
                    imports.emplace_back();
                    ++went;
                }
                break;
            default: break;
        }
        // Nothing in the queue names a freed one either.
        if (step % 64 == 0) {
            for (const Recording& r : queue)
                for (const std::size_t n : r.names) CHECK(!imports[n].freed);
        }
        if (g_fail > 8) return;
    }
    CHECK(went > 20 && spliced_after > 20);  // the case it is there for did happen
    CHECK(freed + 12 > went);                // and none stays for good
}

}  // namespace

int main() {
    test_steps();
    test_pace();
    for (std::uint32_t s = 1; s <= 40; ++s) play(s);
    if (g_fail) {
        std::printf("import_linger_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("import_linger_test: ok\n");
    return 0;
}
