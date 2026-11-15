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
#pragma once

#include <cstdint>
#include <string>

namespace list_token {

// The pool, for list record `rec` (host/gxvk_lists_internal.h g_recs) as the
// feed hands it on, before its segments are cut: the list's program built,
// or the reason none is, counted.
void build(std::uint32_t rec);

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
