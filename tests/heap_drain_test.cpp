// The image heap's haste for the vertex copies (host/heap_drain.h,
// BBHOST_HEAP_DRAIN_FOR_COPIES): the switch; pressure while the copies or the
// mirrors were refused room in the last two seconds; the targets' drain's
// quiet time (2 s under pressure, 30 s without); its choice of block - the
// emptiest, one it cannot move passed over for the next under pressure (up to
// four), a block it could not empty passed over a while; and the keeper's
// give-back of an emptied block (at once under pressure). And
// BBHOST_HEAP_DRAIN_FINISH: a drained block's last few given video memory of
// their own, the surfaces the GPU wrote moved however many under pressure,
// and an image the other blocks cannot take put in the block being emptied
// rather than in a new one.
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

// Why a turn chose none: what the log says.
void test_why() {
    const auto all = [](int) { return true; };
    CHECK(choose({{0, 20 * M}, {1, 200 * M}}, kBlock, false, kMost, kSpare, all).why == kChosen);
    CHECK(choose({{0, 40 * M}}, kBlock, false, kMost, kSpare, all).why == kFewBlocks);
    CHECK(choose({{0, 100 * M}, {1, 100 * M}}, kBlock, false, kMost, kSpare, all).why == kFull);
    CHECK(choose({{0, 60 * M}, {1, 200 * M}}, kBlock, false, kMost, kSpare, all).why == kRoom);  // 56 MiB elsewhere for 60 + 32
    CHECK(choose({{0, 30 * M}, {1, 40 * M}, {2, 50 * M}}, kBlock, true, kMostPressed, kSpare, [](int) { return false; }).why == kHeld);
    CHECK(choose({{0, 30 * M}, {1, 40 * M}}, kBlock, false, kMost, kSpare, [](int) { return false; }).why == kHeld);  // not pressed: ends there
    // Every block held from the start under pressure.
    CHECK(choose({{0, 30 * M}, {1, 40 * M}}, kBlock, true, kMostPressed, kSpare, all, {0, 1}).why == kHeld);
}

// Under the finish rule a block is drained when the others' holes take all
// but kLeftoverMost of it, no spare asked: the arrival where the one block of
// 160 MiB or less held 94 MiB and the other targets' blocks 36 MiB of holes.
void test_choose_own() {
    const auto all = [](int) { return true; };
    const std::vector<Block> arrival = {{1, 253 * M}, {2, 240 * M}, {3, 254 * M}, {6, 241 * M}, {7, 94 * M}};
    Choice c = choose(arrival, kBlock, true, kMostPressed, kSpare, all);
    CHECK(c.block == -1 && c.why == kRoom);  // as before: 36 MiB of room for 94 + 32
    c = choose(arrival, kBlock, true, kMostPressed, kSpare, all, {}, true);
    CHECK(c.block == 7 && c.used == 94 * M && c.room == 36 * M);
    // More than kLeftoverMost over the others' room: still none.
    c = choose({{0, 250 * M}, {1, 110 * M}}, kBlock, true, kMostPressed, kSpare, all, {}, true);
    CHECK(c.block == -1 && c.why == kRoom);  // 6 MiB of room, 110 - 64 = 46 over it
    c = choose({{0, 250 * M}, {1, 70 * M}}, kBlock, true, kMostPressed, kSpare, all, {}, true);
    CHECK(c.block == 1);  // 6 + 64 takes 70
    c = choose({{0, 250 * M}, {1, 71 * M}}, kBlock, true, kMostPressed, kSpare, all, {}, true);
    CHECK(c.block == -1);  // one MiB more: not
    // The limit on what a block may hold still applies.
    c = choose({{0, 100 * M}, {1, 170 * M}}, kBlock, true, kMostPressed, kSpare, [](int b) { return b != 0; }, {}, true);
    CHECK(c.block == -1 && c.why == kFull);
}

void test_finish_switch() {
    CHECK(finish_on(nullptr));
    CHECK(finish_on("1"));
    CHECK(!finish_on("0"));
}

// Old Yharnam's stuck arrival: a block down to 29 MiB of targets, no hole of
// that size elsewhere, 412 MiB of headroom; and right after another arrival,
// the headroom down near the reserve of 256, a block's last two 9 MiB targets.
void test_leftover_own() {
    const std::int64_t head = 412 * static_cast<std::int64_t>(M);
    CHECK(leftover_own(true, 29 * M, 29 * M, head));
    CHECK(!leftover_own(false, 29 * M, 29 * M, head));         // no pressure: passed over as before
    CHECK(leftover_own(true, 64 * M, 31 * M, head));           // a quarter of a block left: still
    CHECK(!leftover_own(true, 64 * M + 1, 31 * M, head));      // more: passed over
    CHECK(!leftover_own(true, 20 * M, 21 * M, head));          // more than is left: not this block's
    CHECK(leftover_own(true, 18 * M, 9 * M, static_cast<std::int64_t>(260 * M)));  // into the reserve, as a target may
    CHECK(leftover_own(true, 40 * M, 40 * M, static_cast<std::int64_t>(40 * M)));       // within the budget, to the byte
    CHECK(!leftover_own(true, 40 * M, 40 * M, static_cast<std::int64_t>(40 * M) - 1));  // over it: no
    CHECK(!leftover_own(true, 40 * M, 40 * M, -static_cast<std::int64_t>(M)));          // over budget already
}

// A quiet time set without pressure is cut to the pressed one from its start
// once the copies are pressed (with the finish rule); one set under pressure
// keeps its length.
void test_quiet_cut() {
    Quiet q;
    CHECK(q.over(0, false) && q.over(0, true));  // none set yet
    q.set(1000, 30000, false);                     // a block emptied as a load ended
    CHECK(!q.over(2999, true));
    CHECK(q.over(3000, true));     // pressed now: 2 s from its start
    CHECK(!q.over(3000, false));   // not pressed (or the rule off): the whole 30 s
    CHECK(!q.over(30999, false));
    CHECK(q.over(31000, false));
    q.set(1000, 5000, true);  // set under pressure (every block held): kept
    CHECK(!q.over(3000, true));
    CHECK(!q.over(5999, true));
    CHECK(q.over(6000, true));
    q.set(1000, 1000, false);  // shorter than the pressed one: never lengthened
    CHECK(q.over(2000, true));
}

// A turn under the finish rule that moved nothing while a target found no
// hole ends the drain; one that moved anything goes on.
void test_turn_stuck() {
    CHECK(turn_stuck(1, 0, 0, false));
    CHECK(!turn_stuck(0, 0, 0, false));        // nothing refused: an emptied block's turn
    CHECK(!turn_stuck(2, 16 * M, 0, false));   // other targets moved
    CHECK(!turn_stuck(2, 0, 4 * M, false));    // textures let go
    CHECK(!turn_stuck(2, 0, 0, true));         // surfaces the GPU wrote still to move
    CHECK(kNoRoomTurn == 8);
}

// A block taken back by an arrival's targets is passed over a short while,
// and no drain begins within kArrivalMs of a load's end (with the rule's
// scope; before any load, at once).
void test_arrival() {
    Held h;
    h.add(7, 1000, kHeldTakenMs);
    CHECK(h.at(5999).size() == 1);
    CHECK(h.at(6000).empty());  // 5 s on: tried again
    CHECK(kHeldTakenMs == 5000 && kHeldMs == 30000);
    CHECK(!may_begin(true, 0));
    CHECK(!may_begin(true, 2999));
    CHECK(may_begin(true, 3000));
    CHECK(may_begin(true, UINT64_MAX));  // no load ended yet
    CHECK(may_begin(false, 0));          // outside the rule's scope: as before
}

void test_relocate_most() {
    CHECK(relocate_most(false) == 32 * M);
    CHECK(relocate_most(true) > 256 * M);  // a whole block's
}

void test_into_avoided() {
    CHECK(into_avoided(false, true, true));    // nothing else took it, a block would be made, the emptied block has a hole
    CHECK(!into_avoided(true, true, true));    // placed elsewhere
    CHECK(!into_avoided(false, false, true));  // no new block wanted (the drain's own moves, a texture held to the reserve)
    CHECK(!into_avoided(false, true, false));  // no hole there either: a new block
}

int main() {
    test_switch();
    test_pressure();
    test_quiet();
    test_held();
    test_emptiest();
    test_choose();
    test_give_back();
    test_why();
    test_choose_own();
    test_finish_switch();
    test_leftover_own();
    test_quiet_cut();
    test_turn_stuck();
    test_arrival();
    test_relocate_most();
    test_into_avoided();
    if (g_fail) {
        std::printf("heap_drain_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("heap_drain_test: ok\n");
    return 0;
}
