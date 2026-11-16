// The image heap's haste for the vertex copies (host/heap_drain.h,
// BBHOST_HEAP_DRAIN_FOR_COPIES): the switch; pressure while the copies or the
// mirrors were refused room in the last two seconds; the targets' drain's
// quiet time (2 s under pressure, 30 s without); its choice of block - the
// emptiest, one it cannot move passed over for the next under pressure (up to
// four), a block it could not empty passed over a while; and the keeper's
// give-back of an emptied block (at once under pressure).
#include "host/heap_drain.h"

#include <cstdio>

namespace {

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

using namespace heap_drain;

constexpr std::uint64_t M = 1ull << 20;
constexpr std::uint64_t kBlock = 256 * M;
constexpr std::uint64_t kMost = 64 * M, kMostPressed = 160 * M, kSpare = 32 * M;

void test_switch() {
    CHECK(on(nullptr));  // unset: on
    CHECK(on(""));
    CHECK(on("1"));
    CHECK(!on("0"));  // today's
}

void test_pressure() {
    Pressure p;
    CHECK(!p.update(0, 0));      // no refusal yet
    CHECK(!p.update(0, 50000));  // still none
    CHECK(p.update(5, 1000));    // a refusal
    CHECK(p.update(5, 2999));    // within two seconds
    CHECK(!p.update(5, 3000));   // two seconds on: over
    CHECK(!p.update(5, 9000));
    CHECK(p.update(7, 10000));   // another
    CHECK(p.update(9, 11500));   // and another: the window starts again
    CHECK(p.update(9, 13499));
    CHECK(!p.update(9, 13500));
}

void test_quiet() {
    CHECK(quiet_after_emptied(true) == 2000);
    CHECK(quiet_after_emptied(false) == 30000);
    CHECK(quiet_after_failed(true) == 2000);
    CHECK(quiet_after_failed(false) == 30000);
}

void test_held() {
    Held h;
    h.add(3, 1000);
    CHECK(h.at(1000).size() == 1 && h.at(1000)[0] == 3);
    CHECK(h.at(30999).size() == 1);
    CHECK(h.at(31000).empty());  // 30 s on: tried again
    CHECK(h.until.empty());      // and forgotten
}

void test_emptiest() {
    const std::vector<Block> blocks = {{0, 100 * M}, {1, 50 * M}, {2, 200 * M}};
    std::uint64_t used = 0, room = 0;
    CHECK(emptiest(blocks, {}, kBlock, &used, &room) == 1);
    CHECK(used == 50 * M && room == (156 + 56) * M);  // the others' free room
    CHECK(emptiest(blocks, {1}, kBlock, &used, &room) == 0);
    CHECK(used == 100 * M && room == (206 + 56) * M);  // a passed-over block's room still counts
    CHECK(emptiest({{4, 10 * M}}, {}, kBlock, &used, &room) == -1);  // one block: never drained into nothing
    CHECK(emptiest({{0, 50 * M}, {1, 50 * M}}, {}, kBlock, &used, &room) == 0);  // the first of equals
    CHECK(emptiest(blocks, {0, 1, 2}, kBlock, &used, &room) == -1);
}

void test_choose() {
    const std::vector<Block> blocks = {{0, 100 * M}, {1, 40 * M}, {2, 200 * M}, {3, 60 * M}, {4, 150 * M}};
    const auto all = [](int) { return true; };
    // The emptiest within the limits.
    Choice c = choose(blocks, kBlock, false, kMost, kSpare, all);
    CHECK(c.block == 1 && c.used == 40 * M && c.quiet_ms == 0);
    // Without pressure one it cannot move ends the turn, and the quiet time follows.
    const auto not1 = [](int b) { return b != 1; };
    c = choose(blocks, kBlock, false, kMost, kSpare, not1);
    CHECK(c.block == -1 && c.quiet_ms == 30000);
    // Under pressure the next emptiest is taken.
    c = choose(blocks, kBlock, true, kMostPressed, kSpare, not1);
    CHECK(c.block == 3 && c.used == 60 * M);
    // Under pressure, up to four looked at: the fifth emptiest is not.
    const std::vector<Block> six = {{0, 10 * M}, {1, 20 * M}, {2, 30 * M}, {3, 40 * M}, {4, 50 * M}, {5, 60 * M}};
    c = choose(six, kBlock, true, kMostPressed, kSpare, [](int b) { return b == 3; });
    CHECK(c.block == 3);
    c = choose(six, kBlock, true, kMostPressed, kSpare, [](int b) { return b == 4; });
    CHECK(c.block == -1 && c.quiet_ms == 5000);
    // Every block it may drain held: a short wait, then again.
    const std::vector<Block> three = {{0, 30 * M}, {1, 40 * M}, {2, 50 * M}};
    c = choose(three, kBlock, true, kMostPressed, kSpare, [](int) { return false; });
    CHECK(c.block == -1 && c.quiet_ms == 5000);
    // One over the limit ends the turn with no quiet time (it is looked at again next turn).
    c = choose(blocks, kBlock, false, 30 * M, kSpare, all);
    CHECK(c.block == -1 && c.quiet_ms == 0);
    // The pressed limit takes a fuller block.
    c = choose({{0, 120 * M}, {1, 250 * M}}, kBlock, true, kMostPressed, 0, all);
    CHECK(c.block == -1);  // the other's 6 MiB free cannot take 120
    c = choose({{0, 120 * M}, {1, 20 * M}, {2, 130 * M}}, kBlock, true, kMostPressed, kSpare, [](int b) { return b != 1; });
    CHECK(c.block == 0 && c.used == 120 * M);
    CHECK(choose({{0, 120 * M}, {1, 20 * M}}, kBlock, false, kMost, kSpare, [](int b) { return b != 1; }).block == -1);
    // Room: the others' free room must take its bytes and the spare.
    c = choose({{0, 60 * M}, {1, 200 * M}}, kBlock, false, kMost, kSpare, all);
    CHECK(c.block == -1 && c.quiet_ms == 0);  // 56 MiB free elsewhere, 60 + 32 wanted
    c = choose({{0, 20 * M}, {1, 200 * M}}, kBlock, false, kMost, kSpare, all);
    CHECK(c.block == 0 && c.room == 56 * M);  // 20 + 32 fits
    // Held blocks are passed over from the start under pressure, and only then.
    c = choose(blocks, kBlock, true, kMostPressed, kSpare, all, {1});
    CHECK(c.block == 3);
    c = choose(blocks, kBlock, false, kMost, kSpare, all, {1});
    CHECK(c.block == 1);
}

void test_give_back() {
    const std::uint64_t keep = kBlock;  // the keeper's spare in play: none, so a block's room must be over one block
    CHECK(give_back(true, false, 0, true, 0, keep));       // short: at once
    CHECK(give_back(false, true, 0, true, 0, keep));       // pressed: at once, the spare rule aside
    CHECK(!give_back(false, false, 9999, true, 512 * M, keep));  // otherwise after 10 s ...
    CHECK(give_back(false, false, 10000, true, 512 * M, keep));
    CHECK(!give_back(false, false, 60000, true, 100 * M, keep));  // ... and above the spare
    CHECK(give_back(false, false, 10000, false, 0, keep));  // a block of host memory: once empty 10 s
}

}  // namespace

int main() {
    test_switch();
    test_pressure();
    test_quiet();
    test_held();
    test_emptiest();
    test_choose();
    test_give_back();
    if (g_fail) {
        std::printf("heap_drain_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("heap_drain_test: ok\n");
    return 0;
}
