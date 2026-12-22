// Stage 4b.5 (S6): a GX list as one token (host/gxvk_lists.h list_token()).
//
// Ours of ExecuteCommandList(s) writes a list token {kGxListMagic, list,
// identity, spans} into the immediate context's stream where the list's spans
// begin (decomp/gx/command_list.cpp), and publishes the execution: the list,
// its recording's identity - its FinishCommandList's sequence
// (gxvk_lists::token_seq_next) - and its spans as they are about to be
// submitted (gxvk_lists::list_executed). The submission that carries the spans
// finds it by the first span's range and gives the list its program there,
// whether the draw pool works or not: the packets the command processor acts
// on in the spans, in order, as the hand-over copies them (host/host_lists.h).
// That is the pool's when it made one for this recording once the list closed
// (the draws heading a segment ready to splice marked) and it is ready; else it
// is built right there from the spans' host lists, in place of the hand-over's
// copy - one copy, not two. The program belongs to the job, at the range of its
// first span, until the command processor is done with it.
//
// S6.0 (BBHOST_GXVK_LIST_TOKEN=2, compare): nothing is skipped; at a program's
// first range the command processor checks it against its walk of the ranges -
// each span by its guest range, and every packet it acts on in them, op and
// dwords, in order - and the program must end with the last span. Agreements and
// differences are counted by reason, the first differences logged.
//
// S6.1 (BBHOST_GXVK_LIST_TOKEN=1, the run - the default): at a program's first
// range the command processor runs its packets in place of the ranges' walk
// (hle/gnm_exec.cpp run_list_program): each as the walk would act on it, except
// that a segment's first member the pool found ready, its members the very draws
// that follow it with nothing between them done in order, is spliced without
// the walk's look-up and look-ahead, and the members are given back without a
// walk of their tokens.
//
// Both: the list token met last is checked against each program met - its list,
// its recording, its spans' count, the range it begins at - so the programs run
// in execution order (counted by why not); a token whose spans came with no
// program is counted at the next token.
#pragma once

#include "host/gxvk_lists.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace list_token {

// BBHOST_GXVK_LIST_TOKEN (`env`, null when unset): 1, the run (S6.1), unless it is 0 - the command processor walks
// every list's spans, as before the lists were programs - or 2, the compare (S6.0); unset, empty or anything else is 1.
// (0 and 2 are kept for a release after the default turned.)
constexpr int mode_from_env(const char* env) {
    if (!env || !env[0]) return 1;
    return env[0] == '0' ? 0 : env[0] == '2' ? 2 : 1;
}

// The pool, for list record `rec` (host/gxvk_lists_internal.h g_recs) as the
// feed hands it on: build() before its segments are cut copies its packets
// (the program held, null when none is built - counted by why); publish() once
// they are cut marks each draw that heads a segment ready to splice (S6.1) and
// makes the program ready for its execution's submission to claim.
struct Building;
Building* build(std::uint32_t rec);
void publish(Building* b);

// A list's program (the .cpp's).
struct Program;
// The submitting thread (hosted), before the job is queued: the program of the executed list `e`, whose spans are the
// job's ranges from where its first span lies (the caller checked them) - the pool's, claimed (`*pool` true), or one
// built there; null when none can be had (counted by why).
Program* submit_program(const gxvk_lists::ExecSpans& e, bool* pool);
// Why an executed list's spans went without a program at their submission: the caller's checks (the job's ranges from
// its first span not its spans, a constant-engine buffer beside one, more spans than kept) and submit_program's (a
// span with no host list, a span's host list filled up, a packet past its span's end).
enum SubmitMiss : int { kSmRanges, kSmConstantEngine, kSmMoreSpans, kSmNoHostList, kSmOverflowed, kSmPastEnd, kSmKinds };
void submit_miss(int why);
// Span j of the program as the hand-over gives its range: its packets, whole, in order (`*bytes` of them).
const std::uint32_t* span_packets(const Program* p, std::uint32_t j, std::size_t* bytes);
// Back once the job is done with it: run, compared, or neither.
void submit_release(Program* p, bool pool);

// The program as the command processor runs it (S6.1): its spans and its
// packets, each with the segment it heads.
struct RunItem {
    const std::uint32_t* packet;   // the header, then n - 1 dwords of body
    std::uint32_t n;               // dwords, the header among them
    std::uint32_t head;            // a segment's first member: its member count (2-256); else 0
    std::uint64_t word;            // the segment's word (host_gpu_splice_segment)
    const std::uint64_t* members;  // its members after the first (head - 1 of them)
};
struct RunView {
    std::uint32_t nspans;
    const std::uint64_t* span_va;
    const std::uint32_t* span_bytes;
    const std::uint32_t* span_items;  // the item each span begins at; nspans + 1 entries
    const RunItem* items;
};
struct RunStats {
    std::uint64_t items = 0, heads = 0, heads_missed = 0, members = 0;
};

// The command processor (one thread at a time per queue): a list token for the list object `list`'s recording `seq`
// with `spans` spans (~0u: not said); a program met at its first range - `va`, the range as the game submitted it - its
// order checked against the token met last, and its view (S6.1); then what its run did.
void cp_token(std::uint64_t list, std::uint32_t seq, std::uint32_t spans);
void cp_program(const Program* p, std::uint64_t va, RunView* out);
void cp_ran(const Program* p, const RunStats& st);
// S6.0's compare: each range the walk begins (its guest range; `attached`: the program met at its first range, else
// null) and ends, and each packet it acts on at the top level of a range while a list's span is under way.
void cp_range_begin(std::uint64_t va, std::uint64_t bytes, const Program* attached);
void cp_range_end();
extern thread_local bool t_in_span;  // a list's span under way: cp_packet wants every packet acted on
void cp_packet(std::uint32_t op, const std::uint32_t* body, std::size_t n);

std::string report();
std::string report_items();  // the programs' packets by kind

}  // namespace list_token
