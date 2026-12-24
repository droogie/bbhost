// What the command processor is handed for a submitted range: its program, nothing, or none.
//
// A range reaches the command processor as the packets its host list holds (host/host_lists.h hand_over), which it
// runs as a program - each packet once, in order, through its handlers - or, holding nothing but NOPs of no token, as
// nothing. Anything else has no program, and with the walk of the command buffers gone nothing else can run it: a
// range with no list and more than NOPs in it, a list that filled up, a packet past the range's end, memory not
// mapped. An indirect buffer's callee is taken the same way where the call is met, and a constant-engine buffer beside
// a range is dropped when all it does stays in constant RAM (host_lists::ce_inert). What has no program - a range, a
// callee, a constant-engine buffer that does more, a packet of a kind the command processor does not run (a draw or
// dispatch packet, one that writes or moves memory, a constant-RAM dump) - is counted by kind and why (NotRun), the
// first of each kind is logged with its first dwords, and none of it runs: a range with none gets no entry in its job
// (Handed), so the command processor has nothing to run for it. The exit report's `cp programs` line counts them; at
// the 12 places, on every device, there are none.
//
// Header-only: hle/gnm_exec.cpp builds a job's ranges with it on the submitting thread, and tests/cp_handover_test.cpp
// checks it without the game.
#pragma once

#include "host/gxvk_list_token.h"
#include "host/host_lists.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>
#include <utility>
#include <vector>

// tests/cp_handover_test.cpp builds this header with mutants: small wrong turns it switches on one at a time and must
// catch.
#ifdef CP_HANDOVER_MUTANTS
extern int g_cp_handover_mutant;
#define CP_HANDOVER_MUTANT(n) (g_cp_handover_mutant == (n))
#else
#define CP_HANDOVER_MUTANT(n) false
#endif

namespace cp_handover {

// Why a range or a callee has no program: host_lists::Refusal's reasons (kRefNoList: no list, and more than NOPs of
// no token), then these.
constexpr int kUnmapped = host_lists::kRefusals;        // its memory not mapped
constexpr int kTooDeep = host_lists::kRefusals + 1;     // a callee more than four calls deep
constexpr int kNotAtSpans = host_lists::kRefusals + 2;  // a list's program not at its spans (the submission puts it there)
constexpr int kWhys = host_lists::kRefusals + 3;
inline const char* why_name(int why) {
    switch (why) {
        case host_lists::kRefNoList: return "no list, and more than NOPs of no token";
        case kUnmapped: return "not mapped";
        case kTooDeep: return "more than four calls deep";
        case kNotAtSpans: return "a list's program not at its spans";
        default: return host_lists::refusal_name(why);
    }
}

// What a range or callee [va, va + bytes) becomes. kProgram: the packets its list holds, copied out whole and in
// order into `out`, each one's place in `packets`. kNops: nothing to run - no list, and nothing in it but NOPs of no
// token. kNone: no program (`*why`). `mapped(va, bytes)` says whether the memory is the game's; it is asked only when
// the list is refused, before the range is read. `counted`: the hand-over's counts (a submitted range's), not a
// callee's (host_lists::copy_listed).
enum What : int { kProgram, kNops, kNone };
template <class Mapped>
What take_program(std::uint64_t va, std::size_t bytes, Mapped&& mapped, bool counted, std::vector<std::uint8_t>* out,
                  std::vector<host_lists::Packet>* packets, int* why) {
    static thread_local host_lists::Taken taken;
    host_lists::take(va, bytes, &taken);
    int refused = -1;
    if (counted) {
        if (!host_lists::hand_over(va, bytes, taken, out, packets, &refused)) refused = refused >= 0 ? refused : host_lists::kRefNoList;
    } else {
        refused = host_lists::copy_listed(va, bytes, taken, out, packets);
    }
    if (refused < 0) return kProgram;
    const bool is_mapped = CP_HANDOVER_MUTANT(4) || mapped(va, bytes);
    if (is_mapped && refused == host_lists::kRefNoList &&
        (CP_HANDOVER_MUTANT(1) || host_lists::nop_only(reinterpret_cast<const std::uint32_t*>(static_cast<std::uintptr_t>(va)), bytes / 4)))
        return kNops;
    *why = is_mapped ? refused : kUnmapped;
    return kNone;
}

// A range of a job as the command processor runs it: its packets, the job's items [lo, hi) - none for a NOP-only
// range (`nops`) or one of no dword.
struct RangeProgram {
    std::uint32_t range = 0, lo = 0, hi = 0;
    bool nops = false;
};

// A job's ranges as its submission hands them over, in range order.
struct Handed {
    std::deque<std::vector<std::uint8_t>> owned;  // the programs' copies (a deque: push_back moves none of them)
    std::vector<RangeProgram> ranges;             // one per range with a program or nothing to run; none for kNone
    std::vector<list_token::RunItem> items;       // the programs' packets, each in its range's copy in `owned`
    std::vector<host_lists::Packet> placed;       // (add's scratch)

    // Range k, [va, va + bytes) as the game submitted it: `*cb` what the job keeps for it - its program's copy,
    // (nullptr, 0) for nothing or none, the range itself when it has no dword.
    template <class Mapped>
    What add(std::size_t k, std::uint64_t va, std::size_t bytes, Mapped&& mapped, std::pair<const void*, std::size_t>* cb, int* why) {
        RangeProgram rp;
        rp.range = static_cast<std::uint32_t>(k);
        rp.lo = rp.hi = static_cast<std::uint32_t>(items.size());
        if (!va || bytes < 4) {  // no dword: nothing to run
            *cb = {reinterpret_cast<const void*>(static_cast<std::uintptr_t>(va)), bytes};
            ranges.push_back(rp);
            return kNops;
        }
        std::vector<std::uint8_t> copy;
        const What w = take_program(va, bytes, mapped, true, &copy, &placed, why);
        *cb = {nullptr, 0};
        if (w == kNone) {
            if (CP_HANDOVER_MUTANT(2)) ranges.push_back(rp);
            return kNone;  // no entry: nothing to run
        }
        if (w == kNops) {
            rp.nops = true;
            ranges.push_back(rp);
            return kNops;
        }
        owned.push_back(std::move(copy));
        const auto* const base = reinterpret_cast<const std::uint32_t*>(owned.back().data());
        if (items.empty()) items.reserve(256);
        for (const host_lists::Packet& p : placed) items.push_back({base + p.at, p.n, 0, 0, nullptr});
        rp.hi = static_cast<std::uint32_t>(items.size());
        ranges.push_back(rp);
        *cb = {owned.back().data(), owned.back().size()};
        return kProgram;
    }

    // The command processor, through the job in range order: range k's entry, or null - none, nothing to run.
    // `cursor` starts at 0 and moves forward with k.
    const RangeProgram* at(std::size_t k, std::size_t& cursor) const {
        while (cursor < ranges.size() && ranges[cursor].range < k) ++cursor;
        return cursor < ranges.size() && ranges[cursor].range == k ? &ranges[cursor] : nullptr;
    }
};

// What had no program, by kind and why; none of it ran. Each kind's first is reported (true) for its caller to log.
struct NotRun {
    std::atomic<std::uint64_t> ranges[kWhys] = {}, callees[kWhys] = {}, ce_buffers{0}, packets[256] = {};
    std::atomic<bool> said[4] = {};
    bool first(int kind) { return !CP_HANDOVER_MUTANT(3) && !said[kind].exchange(true, std::memory_order_relaxed); }
    bool range(int why) {
        ranges[why >= 0 && why < kWhys ? why : 0].fetch_add(1, std::memory_order_relaxed);
        return first(0);
    }
    bool callee(int why) {
        callees[why >= 0 && why < kWhys ? why : 0].fetch_add(1, std::memory_order_relaxed);
        return first(1);
    }
    bool ce_buffer() {
        ce_buffers.fetch_add(1, std::memory_order_relaxed);
        return first(2);
    }
    bool packet(std::uint32_t op) {
        packets[op & 0xff].fetch_add(1, std::memory_order_relaxed);
        return first(3);
    }
    std::uint64_t total() const {
        std::uint64_t n = ce_buffers.load(std::memory_order_relaxed);
        for (int k = 0; k < kWhys; ++k) n += ranges[k].load(std::memory_order_relaxed) + callees[k].load(std::memory_order_relaxed);
        for (int op = 0; op < 256; ++op) n += packets[op].load(std::memory_order_relaxed);
        return n;
    }
    // "ranges: none; callees: none; constant-engine buffers: none; packets: none", each kind's counts by why (packets
    // by opcode) where it has some.
    std::string line() const {
        const auto by_why = [](const std::atomic<std::uint64_t>* v) {
            std::string out;
            for (int k = 0; k < kWhys; ++k)
                if (const std::uint64_t n = v[k].load(std::memory_order_relaxed))
                    out += std::string(out.empty() ? " " : ", ") + why_name(k) + " " + std::to_string(n);
            return out.empty() ? std::string(" none") : out;
        };
        std::string pk;
        for (int op = 0; op < 256; ++op) {
            if (const std::uint64_t n = packets[op].load(std::memory_order_relaxed)) {
                char b[32];
                std::snprintf(b, sizeof(b), "%s opcode 0x%02x %llu", pk.empty() ? "" : ",", op, static_cast<unsigned long long>(n));
                pk += b;
            }
        }
        const std::uint64_t ce = ce_buffers.load(std::memory_order_relaxed);
        return "ranges:" + by_why(ranges) + "; callees:" + by_why(callees) + "; constant-engine buffers: " +
               (ce ? std::to_string(ce) : std::string("none")) + "; packets:" + (pk.empty() ? std::string(" none") : pk);
    }
};

}  // namespace cp_handover
