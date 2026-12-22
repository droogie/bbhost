// The recorder's hold on a replayed list packet (host/list_hold.h), without
// the game: a model of recorder.cpp's replay_block - chained Op::kListDraw
// splices, Op::kListRun runs, other ops between - beside a pool that commits
// another token's draw into a packet the moment the recorder publishes it
// (recorder_list_packet_free), and a command buffer that keeps the state of
// the packets replayed into it.
//
// A packet replayed after another leaves out the binds equal to the one
// before's, so at every such replay the packet before must still hold what
// the command buffer was given. Every packet replayed is published once, for
// the token it was spliced for, in the order replayed, and none before its
// replay; the packet replayed last stays held (not free for the pool) until
// the next is replayed or the chain ends.
//
// The fault, publishing a packet as soon as it is replayed, must be caught.
#define LIST_HOLD_MUTANTS
#include "host/list_hold.h"

#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

int g_list_hold_mutant = 0;

namespace {

int g_failed = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    if (!g_list_hold_mutant) std::printf("FAIL: %s\n", what);
}

using u64 = std::uint64_t;
constexpr u64 kPackets = 8;

struct Model {
    // Each packet: the state of the draw committed into it last (standing for its binds), the token it was spliced
    // for and the one the recorder published its replay for.
    u64 state[kPackets] = {};
    u64 spliced[kPackets] = {}, replayed[kPackets] = {};
    u64 next_state = 1000;
    u64 cmd_state = 0;  // the command buffer's: the state of the packet replayed into it last
    std::vector<std::pair<u64, u64>> published, replays;  // (packet, token) in order
    bool free(u64 i) const { return !spliced[i] || replayed[i] == spliced[i]; }  // recorder_list_packet_free
    // The pool: a token's draw committed into a free packet, spliced for that token.
    void commit(u64 i, u64 token) {
        check(free(i), "the pool commits only into a free packet");
        state[i] = next_state++;
        spliced[i] = token;
    }
    // The recorder publishes a packet's replay: free for the pool, which commits into it at once (the worst case).
    void publish(u64 i, u64 token) {
        check(spliced[i] == token, "a packet published for the token it was spliced for");
        bool was_replayed = false;
        for (const auto& r : replays) was_replayed |= r.first == i && r.second == token;
        check(was_replayed, "no packet published before its replay");
        replayed[i] = token;
        published.emplace_back(i, token);
        commit(i, 900000 + i * 100 + published.size());  // another token's draw
    }
    // replay_packet: chained to `prev`, the binds equal to its state are left out - right only while `prev` still
    // holds what the command buffer was given.
    void replay(u64 i, u64 token, const u64* prev) {
        if (prev) check(*prev == cmd_state, "a chained replay compares against the state the command buffer has");
        cmd_state = state[i];
        replays.emplace_back(i, token);
    }
};

// One op of the stream: a chained or unchained list draw, a run of list packets, or something else.
struct Op {
    enum Kind { kListDraw, kListRun, kOther } kind;
    u64 index = 0, token = 0;
    bool chained = false;
    std::vector<std::pair<u64, u64>> run;  // (packet, token) for kListRun
};

// recorder.cpp's replay_block, its list ops and the end of a chain (ListPrevEnd).
void replay_block(Model& m, const std::vector<Op>& ops) {
    list_hold::Held t_list_held;
    const u64* t_list_prev = nullptr;
    auto publish = [&](u64 i, u64 token) { m.publish(i, token); };
    for (const Op& op : ops) {
        bool kept = false;
        if (op.kind == Op::kListDraw) {
            const u64* prev = op.chained && t_list_prev ? t_list_prev : nullptr;
            m.replay(op.index, op.token, prev);
            t_list_held.replayed(op.index, op.token, publish);
            t_list_prev = &m.state[op.index];
            kept = true;
            check(!m.free(op.index), "the packet replayed last is held from the pool");
        } else if (op.kind == Op::kListRun) {
            list_hold::Held held;
            const u64* prev = nullptr;
            for (const auto& [i, token] : op.run) {
                m.replay(i, token, prev);
                held.replayed(i, token, publish);
                prev = &m.state[i];
                check(!m.free(i), "a run's packet replayed last is held while the next may compare against it");
            }
            held.end(publish);
        }
        if (!kept) {
            t_list_prev = nullptr;
            t_list_held.end(publish);
        }
    }
}

void cases() {
    {
        // A chain of three, something else, an unchained draw and a chained one after it, the block's end.
        Model m;
        for (u64 i = 0; i < 5; ++i) m.commit(i, 10 + i);
        std::vector<Op> ops = {
            {Op::kListDraw, 0, 10, false, {}}, {Op::kListDraw, 1, 11, true, {}}, {Op::kListDraw, 2, 12, true, {}},
            {Op::kOther, 0, 0, false, {}},     {Op::kListDraw, 3, 13, true, {}},  {Op::kListDraw, 4, 14, true, {}},
            {Op::kOther, 0, 0, false, {}},
        };
        replay_block(m, ops);
        check(m.published.size() == 5, "every packet replayed is published once");
        bool order = m.published.size() == 5;
        for (u64 k = 0; order && k < 5; ++k) order = m.published[k] == std::make_pair(k, 10 + k);
        check(order, "... in the order replayed, each for its token");
    }
    {
        // A run of four, with a chained draw before it (the run's first is not chained to it).
        Model m;
        for (u64 i = 0; i < 6; ++i) m.commit(i, 20 + i);
        Op run{Op::kListRun, 0, 0, false, {{2, 22}, {3, 23}, {4, 24}, {5, 25}}};
        std::vector<Op> ops = {{Op::kListDraw, 0, 20, false, {}}, {Op::kListDraw, 1, 21, true, {}}, run, {Op::kOther, 0, 0, false, {}}};
        replay_block(m, ops);
        check(m.published.size() == 6, "a run's packets and the chain's all published once");
        bool order = m.published.size() == 6;
        const u64 want[6] = {0, 2, 3, 4, 5, 1};  // (the chain's last is published at the run's op's end)
        for (u64 k = 0; order && k < 6; ++k) order = m.published[k].first == want[k];
        check(order, "... each once the next one has been replayed");
    }
    {
        // A chain whose packets come round again: each committed anew once free, then replayed in a later chain.
        Model m;
        for (u64 i = 0; i < 2; ++i) m.commit(i, 30 + i);
        replay_block(m, {{Op::kListDraw, 0, 30, false, {}}, {Op::kListDraw, 1, 31, true, {}}, {Op::kOther, 0, 0, false, {}}});
        const u64 t0 = m.spliced[0], t1 = m.spliced[1];
        replay_block(m, {{Op::kListDraw, 0, t0, false, {}}, {Op::kListDraw, 1, t1, true, {}}, {Op::kOther, 0, 0, false, {}}});
        check(m.published.size() == 4, "the packets taken again by the pool are replayed and published again");
    }
}

}  // namespace

int main() {
    cases();
    int failed = g_failed;
    g_failed = 0;
    g_list_hold_mutant = 1;
    cases();
    g_list_hold_mutant = 0;
    if (g_failed == 0) {
        std::printf("FAIL: mistake 1 (a packet published as soon as it is replayed) not caught\n");
        ++failed;
    } else {
        std::printf("mistake 1 (a packet published as soon as it is replayed) caught: %d checks failed\n", g_failed);
    }
    std::printf(failed ? "list_hold_test: %d failed\n" : "list_hold_test: ok\n", failed);
    return failed ? 1 : 0;
}
