// Stage 4b.5 (S6): a GX list as one token (host/gxvk_lists.h list_token()).
//
// Today the command processor walks every packet of every GX list's spans -
// handed over as their host lists' packets (host/host_lists.h) - meets each of
// a spliced segment's members one token at a time and gives it back, and reads
// the stream ahead at each segment's first token. Here, once a list is closed
// (FinishCommandList) the pool builds the list's program: the packets the
// command processor acts on in the list's spans, in order, copied from the
// spans' host lists, as the hand-over would copy them. Ours of
// ExecuteCommandList(s) writes a list token {kGxListMagic, list, identity} into
// the immediate context's stream where the list's spans begin
// (decomp/gx/command_list.cpp): the identity is the recording's - its
// FinishCommandList's sequence (gxvk_lists::token_seq_next) - which its program
// carries too, so a program built from one recording of a list object is never
// taken for another.
//
// S6.0 (BBHOST_GXVK_LIST_TOKEN=2, compare): nothing is skipped; at a list
// token the command processor takes the list's program and checks it against
// its walk of the ranges that follow - the list's spans, each by its guest
// range, and every packet it acts on in them, op and dwords, in order - and the
// program must end with the last span. Agreements and differences are counted
// by reason, the first differences logged.
//
// S6.1 (BBHOST_GXVK_LIST_TOKEN=1, the run): at a list token the command
// processor takes the program at the range after it, checks that the job's
// ranges from there are the program's spans - each a guest range as the game
// submitted it, handed over as its host list's packets, no constant-engine
// buffer beside it - and runs the program's packets in their place, the ranges
// skipped (hle/gnm_exec.cpp run_list_program): each packet as the walk would
// act on it, except that a segment's first member the pool found ready, its
// members the very draws that follow it with nothing between them done in
// order, is spliced without the walk's look-up and look-ahead, and the members
// are given back without a walk of their tokens. Anything else walks the ranges
// as before, counted by why.
#pragma once

#include <cstdint>
#include <string>

namespace list_token {

// The pool, for list record `rec` (host/gxvk_lists_internal.h g_recs) as the
// feed hands it on: build() before its segments are cut copies its packets
// (the program held, null when none is built - counted by why); publish() once
// they are cut marks each draw that heads a segment ready to splice (S6.1) and
// makes the program ready.
struct Building;
Building* build(std::uint32_t rec);
void publish(Building* b);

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
// Why a list token's ranges were walked as before (S6.1).
enum RunMiss : int { kRmNotReady, kRmOther, kRmFewRanges, kRmNotSpans, kRmNotHandedOver, kRmConstantEngine, kRmKinds };
// The command processor after a list token (t_run_due): the program for the token's list and recording whose first
// span is the range [va, va + bytes) - taken, its view in *out - or false, counted by why.
extern thread_local bool t_run_due;
bool cp_take(std::uint64_t va, std::uint64_t bytes, RunView* out);
// The program cp_take took last, given back: run (`why` < 0, with what the run did) or not, by why.
struct RunStats {
    std::uint64_t items = 0, heads = 0, heads_missed = 0, members = 0;
};
void cp_release(int why, const RunStats& st = {});

// The command processor (one thread at a time per queue): a list token for the
// list object `list`'s recording `seq`; the next range it walks (its guest range,
// `va` and `bytes`) and the end of it; a packet it acts on at the top level of a
// range.
void cp_token(std::uint64_t list, std::uint32_t seq);
void cp_range_begin(std::uint64_t va, std::uint64_t bytes);
void cp_range_end();
extern thread_local bool t_in_span;  // a list's span under way: cp_packet wants every packet acted on
void cp_packet(std::uint32_t op, const std::uint32_t* body, std::size_t n);

std::string report();
std::string report_items();  // the programs' packets by kind

}  // namespace list_token
