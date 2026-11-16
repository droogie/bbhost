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

// The blocks passed over until a time.
struct Held {
    std::vector<std::pair<int, std::uint64_t>> until;  // block, the time it may be tried again
    void add(int block, std::uint64_t now_ms) { until.emplace_back(block, now_ms + kHeldMs); }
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
struct Choice {
    int block = -1;
    std::uint64_t used = 0, room = 0;
    std::uint64_t quiet_ms = 0;
};

// The block a turn drains: the emptiest first; one holding more than `most`
// or whose bytes the others' room (less `spare`) does not take ends the turn
// with none; one whose surfaces cannot move (`movable(index)` false - it may
// also ask them to move, as the real one does) is passed over for the next
// emptiest under pressure, up to kTriesPressed, else ends the turn and the
// quiet time follows (kQuietHeldMs under pressure once one was passed over
// and none is left to drain). Under pressure the blocks `held` are passed
// over from the start (Held).
template <class Movable>
Choice choose(const std::vector<Block>& blocks, std::uint64_t block_bytes, bool pressed, std::uint64_t most, std::uint64_t spare,
              Movable&& movable, const std::vector<int>& held = {}) {
    Choice c;
    std::vector<int> skip;
    if (pressed) skip = held;
    bool passed = false;  // a block passed over this turn for what cannot move
    for (int tries = 0; tries < (pressed ? kTriesPressed : 1); ++tries) {
        std::uint64_t used = 0, room = 0;
        const int b = emptiest(blocks, skip, block_bytes, &used, &room);
        if (b < 0 || used > most || room < used + spare) {
            if (passed) c.quiet_ms = kQuietHeldMs;
            return c;
        }
        if (movable(b)) {
            c.block = b;
            c.used = used;
            c.room = room;
            return c;
        }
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
