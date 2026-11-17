// The recorder's hold on the list packet it replayed last (recorder.cpp
// replay_block: stage 4b.1b's chained splices, Op::kListDraw, and a
// segment's runs, Op::kListRun). A pool-committed packet replayed right
// after another leaves out every bind - pipeline, sets, dynamic state, index
// and vertex buffers - that equals the one before's (replay_packet's
// `prev`), so the one before must stay what the command buffer was given
// until the next one has been compared against it. Its replay is published -
// which frees the packet for the pool's threads (recorder_list_packet_free) -
// once the next one has been replayed, or the chain has ended. Published at
// once, a pool thread could commit another token's draw into it first, and
// the next draw would leave out a bind its own state differs in from the
// command buffer's: drawn with the state of no draw.
// Pure: tests/list_hold_test.cpp replays chains and runs beside a pool that
// commits into a packet the moment it is free, and the mistake.
#pragma once

#include <cstdint>

#ifdef LIST_HOLD_MUTANTS
extern int g_list_hold_mutant;
#define LIST_HOLD_MUTANT(n) (g_list_hold_mutant == (n))
#else
#define LIST_HOLD_MUTANT(n) false
#endif

namespace list_hold {

// The packet held: its index and the token it was spliced for.
struct Held {
    static constexpr std::uint64_t kNone = ~0ull;
    std::uint64_t index = kNone, id = 0;

    // Packet `index`, spliced for token `id`, replayed (against the one held,
    // when it is chained to it): that one published now, this one held.
    // `publish(index, id)` frees a packet for the pool.
    template <class Publish>
    void replayed(std::uint64_t at, std::uint64_t token, Publish&& publish) {
        if (LIST_HOLD_MUTANT(1)) {  // (published at once)
            publish(at, token);
            return;
        }
        end(publish);
        index = at;
        id = token;
    }
    // The chain ended (another op, or the run's end): the one held published.
    template <class Publish>
    void end(Publish&& publish) {
        if (index == kNone) return;
        publish(index, id);
        index = kNone;
    }
};

}  // namespace list_hold
