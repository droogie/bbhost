#pragma once
// The image heap's haste for the vertex copies (BBHOST_HEAP_DRAIN_FOR_COPIES,
// on unless 0): the rule the targets' drain (render.cpp
// drain_target_blocks_locked) and the memory keeper (gpu.cpp) follow while
// GX's buffer copies or the buffer shadow's mirrors are refused video memory,
// kept apart from Vulkan so a test can drive it.
//
// Why. With small video memory the copies and the mirrors grow only while the
// headroom keeps the reserve, the mirrors' cushion and a block above it, and
// the image heap's free room inside its blocks does not count. After a load
// the heap holds the blocks the area left half empty, and until they go back
// the scene's static vertex and index data are read from host memory across
// the bus: an RTX 4070 held to a 4 GB card's budget (BBHOST_TEST_VRAM_MB=2950)
// at 2560x1600 ran Old Yharnam at 70 fps uncapped, the GPU 14 ms a flip
// against 7, its main pipeline's draws 20-60 times longer each. The drain
// gave a block back at most every 30 s (its quiet time), none at all while
// the emptiest block held surfaces the GPU wrote that it cannot move, and the
// keeper waited 10 s for an emptied block. With this rule the same arrivals
// recovered within 4-11 s: 102 fps.
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace heap_drain {

constexpr std::uint64_t kPressedMs = 2000;       // a refusal this recent is pressure
constexpr std::uint64_t kQuietMs = 30000;        // after a drained block, before the next, without pressure
constexpr std::uint64_t kQuietPressedMs = 2000;  // the same under pressure
constexpr std::uint64_t kQuietHeldMs = 5000;     // under pressure, every block looked at held what cannot move
constexpr int kTriesPressed = 4;                 // blocks looked at a turn under pressure, emptiest first
constexpr std::uint64_t kKeeperWaitMs = 10000;   // an emptied block's wait for the keeper without pressure
constexpr std::uint64_t kHeldMs = 30000;         // under pressure, a block a drain could not empty is passed over this long
constexpr std::uint64_t kLeftoverMost = 64ull << 20;  // BBHOST_HEAP_DRAIN_FINISH: a block's last few given memory of their own (below)
constexpr std::uint64_t kHeldTakenMs = 5000;  // BBHOST_HEAP_DRAIN_FINISH: a block an image the heap had no other room for went in
constexpr std::uint64_t kArrivalMs = 3000;    // BBHOST_HEAP_DRAIN_FINISH: after a load's end, before a drain begins

// BBHOST_HEAP_DRAIN_FOR_COPIES: on unless 0.
inline bool on(const char* env) { return !(env && env[0] == '0'); }

// The copies' and the mirrors' refusals for want of room, summed as counted
// so far: pressure while one came within kPressedMs.
struct Pressure {
    std::uint64_t seen = 0, last_ms = 0;
    bool any = false;
    bool update(std::uint64_t refusals, std::uint64_t now_ms) {
        if (refusals != seen) {
            seen = refusals;
            last_ms = now_ms;
            any = true;
        }
        return any && now_ms - last_ms < kPressedMs;
    }
};

// The quiet time after a block's drain emptied it.
inline std::uint64_t quiet_after_emptied(bool pressed) { return pressed ? kQuietPressedMs : kQuietMs; }

// The quiet time after a block's drain ended without emptying it (a target
// with no room elsewhere, something that stayed): under pressure the next
// emptiest is tried soon, that block passed over for kHeldMs (Held).
inline std::uint64_t quiet_after_failed(bool pressed) { return pressed ? kQuietPressedMs : kQuietMs; }

// The quiet time a drain keeps after one ends, with whether the copies were
// pressed when it was set. Under BBHOST_HEAP_DRAIN_FINISH, pressure that came
// after a quiet set without it cuts that quiet to the pressed one from its
// start: a block emptied as a load ended, before the area's draws asked for
// their copies, kept the next drain waiting 30 s while the scene read its
// vertices across the bus.
struct Quiet {
    std::uint64_t set_ms = 0, until_ms = 0;
    bool pressed = false;
    void set(std::uint64_t now_ms, std::uint64_t quiet_ms, bool pressed_now) {
        set_ms = now_ms;
        until_ms = now_ms + quiet_ms;
        pressed = pressed_now;
    }
    // Over at `now_ms`, `finish_pressed` the copies pressed now with the finish rule on.
    bool over(std::uint64_t now_ms, bool finish_pressed) const {
        if (finish_pressed && !pressed) return now_ms >= std::min(until_ms, set_ms + kQuietPressedMs);
        return now_ms >= until_ms;
    }
};

// The blocks passed over until a time.
struct Held {
    std::vector<std::pair<int, std::uint64_t>> until;  // block, the time it may be tried again
    void add(int block, std::uint64_t now_ms, std::uint64_t for_ms = kHeldMs) { until.emplace_back(block, now_ms + for_ms); }
    // Those still held at `now_ms` (the rest forgotten).
    std::vector<int> at(std::uint64_t now_ms) {
        std::vector<int> out;
        std::vector<std::pair<int, std::uint64_t>> keep;
        for (const auto& [b, t] : until) {
            if (t <= now_ms) continue;
            keep.emplace_back(b, t);
            out.push_back(b);
        }
        until.swap(keep);
        return out;
    }
};

// A targets' block in video memory as the drain sees it: its index in the
// heap and the bytes it holds.
struct Block {
    int index = -1;
    std::uint64_t used = 0;
};

// The emptiest block not passed over (the first of equals), its bytes and
// the free room of all the others (passed-over blocks still take its images);
// -1 with fewer than two blocks.
inline int emptiest(const std::vector<Block>& blocks, const std::vector<int>& skip, std::uint64_t block_bytes, std::uint64_t* used,
                    std::uint64_t* room_elsewhere) {
    int best = -1;
    std::uint64_t room = 0, best_used = 0;
    for (const Block& b : blocks) {
        room += block_bytes - b.used;
        if (std::find(skip.begin(), skip.end(), b.index) != skip.end()) continue;
        if (best < 0 || b.used < best_used) {
            best = b.index;
            best_used = b.used;
        }
    }
    if (best < 0 || blocks.size() < 2) return -1;
    if (used) *used = best_used;
    if (room_elsewhere) *room_elsewhere = room - (block_bytes - best_used);
    return best;
}

// A turn's choice: the block to drain (-1: none), and the quiet time to keep
// before the next try (0: try again at the next turn).
// Why none was chosen (the last block looked at), for the log.
enum Why { kChosen, kFewBlocks, kFull, kRoom, kHeld };
struct Choice {
    int block = -1;
    std::uint64_t used = 0, room = 0;
    std::uint64_t quiet_ms = 0;
    Why why = kChosen;
};

// The block a turn drains: the emptiest first; one holding more than `most`
// or whose bytes the others' room (less `spare`) does not take ends the turn
// with none; one whose surfaces cannot move (`movable(index)` false - it may
// also ask them to move, as the real one does) is passed over for the next
// emptiest under pressure, up to kTriesPressed, else ends the turn and the
// quiet time follows (kQuietHeldMs under pressure once one was passed over
// and none is left to drain). Under pressure the blocks `held` are passed
// over from the start (Held). With `own` (the finish rule under pressure,
// below) the others' room need only take what is over kLeftoverMost, which
// gets video memory of its own, and no spare.
template <class Movable>
Choice choose(const std::vector<Block>& blocks, std::uint64_t block_bytes, bool pressed, std::uint64_t most, std::uint64_t spare,
              Movable&& movable, const std::vector<int>& held = {}, bool own = false) {
    Choice c;
    std::vector<int> skip;
    if (pressed) skip = held;
    bool passed = false;  // a block passed over this turn for what cannot move
    for (int tries = 0; tries < (pressed ? kTriesPressed : 1); ++tries) {
        std::uint64_t used = 0, room = 0;
        const int b = emptiest(blocks, skip, block_bytes, &used, &room);
        const bool room_short = own ? room + kLeftoverMost < used : room < used + spare;
        if (b < 0 || used > most || room_short) {
            c.why = b < 0 ? (passed || !skip.empty() ? kHeld : kFewBlocks) : used > most ? kFull : kRoom;
            if (passed) c.quiet_ms = kQuietHeldMs;
            return c;
        }
        if (movable(b)) {
            c.block = b;
            c.used = used;
            c.room = room;
            return c;
        }
        c.why = kHeld;
        if (!pressed) {
            c.quiet_ms = kQuietMs;
            return c;
        }
        skip.push_back(b);
        passed = true;
    }
    c.quiet_ms = kQuietHeldMs;
    return c;
}

// BBHOST_HEAP_DRAIN_FINISH (on unless 0; with the rule above on): a drain
// under pressure finishes the block it began. At Old Yharnam at 2560x1600
// under a 4 GB card's budget the arrival's render targets and the surfaces
// the GPU wrote as the area loaded (~360 MiB of them in about half the
// arrivals, ~170 in the rest) filled the other targets' blocks' holes while the
// drain emptied the emptiest: its last 29 MiB of targets found no hole that
// large, it was passed over for 30 s, every other block held over 160 MiB,
// and the scene read its vertices across the bus for the whole visit (54 fps
// uncapped against 88-94, the GPU 18 ms a flip against 7). So under pressure:
// - An image the other blocks' holes do not take, moved out of a block left
//   holding kLeftoverMost or less, is made again in video memory of its own
//   (the block goes back for its 256 MiB; what stays costs a quarter of that
//   at most), within the budget - the reserve too, which is kept for render
//   targets (right after an arrival the headroom was down near it, and a
//   block's last two 9 MiB targets kept it from going back); one moved out of
//   a fuller block waits for a later turn while the rest still moves
//   (turn_stuck). So a block is drained when the others' holes take all but
//   kLeftoverMost of it (choose's `own`): at the same place in another
//   arrival the one block holding 160 MiB or less held 94 MiB with 36 MiB of
//   holes in the other targets' blocks, and none began.
// - The surfaces the GPU wrote in the block move with it, by copies on the
//   GPU, however many there are (a flush's worth at a time), not only a block
//   holding 32 MiB of them at most.
// - The image heap makes no new block while one is being emptied: an image
//   no other block takes goes in the one being emptied, and its drain ends
//   (the heap kept a block it was giving back and made another for an
//   arrival's targets beside it); that block is passed over only
//   kHeldTakenMs, and no drain begins within kArrivalMs of a load's end, while
//   the area's first frames make its render targets (a drain begun as the
//   load ended had its block taken back by them and, passed over 30 s, the
//   one block it could empty waited that long). These wherever the rule
//   applies, with pressure or not.
// - A quiet time set before the pressure came is cut to the pressed one
//   (Quiet, above).
// =0: as the rule above alone.
inline bool finish_on(const char* env) { return !(env && env[0] == '0'); }

// Whether an image of `bytes` moved out of a block now holding `left` (its
// own bytes among them), which no other block's hole takes, gets video memory
// of its own: under pressure, the block left with kLeftoverMost at most, and
// `headroom` (video memory this process may still take) taking its bytes.
inline bool leftover_own(bool pressed, std::uint64_t left, std::uint64_t bytes, std::int64_t headroom) {
    return pressed && bytes <= left && left <= kLeftoverMost && headroom >= static_cast<std::int64_t>(bytes);
}

// Under the finish rule a target no hole takes is left for a later turn while
// the drain still moves something out of the block - other targets, textures
// let go, surfaces the GPU wrote - since each of those makes its last few
// fewer (and own memory possible) or opens holes; a turn that moved nothing
// ends the drain (passed over, as without the rule). At most kNoRoomTurn such
// targets a turn: each try is a driver call.
constexpr int kNoRoomTurn = 8;
inline bool turn_stuck(int no_room, std::uint64_t moved, std::uint64_t dropped, bool pinned_left) {
    return no_room > 0 && !moved && !dropped && !pinned_left;
}

// The surfaces the GPU wrote a block may hold for a drain to move them:
// kRelocateMost without pressure, any under it.
constexpr std::uint64_t kRelocateMost = 32ull << 20;
inline std::uint64_t relocate_most(bool pressed) { return pressed ? UINT64_MAX : kRelocateMost; }

// Whether an image goes in the block being emptied: none of the others took
// it, the heap would make a new block for it (`may_grow`), and that block has
// a hole for it.
inline bool into_avoided(bool placed_elsewhere, bool may_grow, bool avoided_fits) { return !placed_elsewhere && may_grow && avoided_fits; }

// Whether a drain may begin a block now: under the finish rule's scope not
// within kArrivalMs of a load's end (`since_load_end_ms`: UINT64_MAX before
// any).
inline bool may_begin(bool scope, std::uint64_t since_load_end_ms) { return !scope || since_load_end_ms >= kArrivalMs; }

// Whether the keeper gives an empty image heap block back now: at once when
// video memory is short or the copies are pressed; otherwise once it has been
// empty kKeeperWaitMs, and a video-memory block only above the spare room the
// keeper keeps.
inline bool give_back(bool short_now, bool pressed, std::uint64_t empty_for_ms, bool vram_block, std::uint64_t spare_room,
                      std::uint64_t keep_room) {
    if (short_now || pressed) return true;
    if (empty_for_ms < kKeeperWaitMs) return false;
    return !vram_block || spare_room >= keep_room;
}

}  // namespace heap_drain
