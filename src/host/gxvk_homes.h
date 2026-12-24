// Stage 4b.3c, BBHOST_GXVK_HOMES=1: GX's constant buffers in device-local
// homes made when GX creates them, bound by handle.
//
// A constant buffer's own memory - its home - is written by GX alone, and only
// on the GPU: UpdateSubresource of a constant buffer always renames it (BN
// 0x2568a20: bind flag 4 -> 0x2aadb90, a copy carved from the upload heap),
// a Map of a dynamic one hands out a rename too (types 3 and 4), and the map
// resolves copy the renames back to the home in command order (0x2aadf50,
// 0x2ad1090 -> 0x2ab2810 / 0x2ab2670). Direct3D 11, which GX follows, lets no
// CPU write a default or dynamic buffer's own memory. Today the command
// processor turns each copy-back into a copy version at its token, and every
// later binding of the home asks the versions, the twins and the pending GPU
// writes what the home holds at that point of the walk: an answer only the
// command processor's order gives (stage 4's census: 66-83% of GX-native draws
// read a version, 14-44% a GPU write to land).
//
// Here each such buffer gets its home when GX makes it: a range of a
// device-local pool block, its place fixed for the buffer's life, and a handle
// (a tag, the entry's generation and its index) in the holder's spare dword at
// +0x14 (host/gxvk.h kHolderSpareA, which stage 1b uses for the vertex and
// index buffers it keeps and leaves 0 for a constant buffer). The GX thread
// copies the handle into a draw's records beside the constant buffer's record
// when the record names the home (no rename of it in the draw's context), and
// the command processor binds the home by the handle: an index into the table
// and a generation check. Nothing on that path asks the copy versions, the
// twins, the pending GPU writes or the snapshot memo: the home is the buffer,
// and the GPU's queue order is what puts each copy-back in it before the draws
// after the copy-back read it.
//
// The copy-backs keep stage 4b.3a(i)'s capture at the GX resolve
// (host/cb_capture.h) and land in the home as GPU copies from the captures'
// ring in stream order - at the token outside a render pass, else when the
// next pass starts (a draw in the same pass that binds the home binds the
// capture: counted, as an answer of the order). A copy into a home the capture
// missed (a single copy, one over 64 KiB, a ring that was busy) is staged on the
// CPU at its token and copied in the same way. A home is filled from the
// buffer's memory - its initial data, which nothing writes after the creation -
// in the uploads of the first recording that uses it, unless that use is a
// copy-back over the whole of it.
//
// What reads a home's memory without a handle - a dispatch's constant buffer,
// a stage without GX records, a copy, a fill, a device address - finds it by
// address (the command processor's index of the live homes, a page filter in
// front of it): locate() and guest_device_address() hand out the home, and
// every CPU copy of its guest bytes, which are stale, is refused, as for a
// twin. A page-table walk or a range across a home's edge reads guest memory:
// the home is copied back there first (a GPU copy, in stream order) and stays
// the home - no state of it changes, so the next binding's answer is the same.
// A home ends with its buffer (its holder released, its memory unmapped or
// given to another resource): its entry stays bindable for the draws recorded
// before the end (8 flips) and its range is freed once the work that read it
// has run. A Map that hands out a home's own memory (none in any census: D3D11
// forbids it for these usages) copies the home back and retires it - the
// buffer then takes today's path.
//
// BBHOST_GXVK_HOMES: unset, the default below; 0 today's path; 1 homes by
// handle (with the captures; the GPU particles' twins stay as they are);
// compare: today's path is bound, and the homes are kept as 1
// keeps them - made, filled, written by the copy-backs on the GPU, with a CPU
// mirror of what each holds - and each binding today's path makes of a home is
// checked against its mirror, a sample of homes read back from the GPU after
// their copies. (twins, stage 4b.3a(i)'s homes as level-2 twins, is gone; the
// level-2 twins themselves are BBHOST_GX_TWINS=2's.)
// On an integrated GPU by BBHOST_GXVK_HOMES_APU (below), on by default since
// v0.2.42 on every one. Off by default with small
// video memory under kSmallHomesFreeMiB free at the start (the pool's ~80 MiB
// pushed a 4 GB card's images into host memory) - unless their homes lie in
// host memory, as they do there by default since v0.2.40
// (BBHOST_GXVK_HOMES_SMALL, below); elsewhere the pool has a
// budget (128 MiB, or BBHOST_GXVK_HOMES_BUDGET_MB, which also turns the homes
// on with less video memory free): a buffer made past it gets no home and
// takes today's path for its life - decided at its creation, so no home is
// ever taken from a buffer that has one.
//
// Homes in host memory (memory_for): where video memory is the system's (a
// smaller integrated GPU: the Steam Deck's 1 GiB carve-out is full of images
// and targets) or too small for the pool (a discrete card under
// kSmallHomesFreeMiB free, or with tight memory), the pool's blocks can lie in
// host memory instead - a host-visible, host-coherent memory type of a heap
// that is not device-local, write-combined where the device has one - which
// the GPU reads across its link (on an integrated GPU, the same DRAM). Nothing
// else changes but a home's fill: its first bytes are written by the CPU into
// the home itself at its first use, no staging copy and no transfer (the range
// is new, or freed only once the work that read it had run). The copy-backs
// stay GPU copies from the captures' ring in stream order: a home's place must
// not move while the pool's commits, made 1-2 flips ahead, bind it - unless
// they are settled (host/gxvk_homes_settle.h; BBHOST_GXVK_HOMES_FLUSH=cpu, and
// unset on an integrated GPU): where the pool's segments are off, a copy-back
// captured whole is bound from its capture until the CPU copies it into the
// home, once nothing in flight reads the home's old bytes - no GPU copy,
// transfer batch or barrier for it.
// BBHOST_GXVK_HOMES_APU (0 / 1 / 2): the homes on an integrated GPU -
// device-local where it has 8 GiB of video memory or more, else in host memory
// - and on by default there at any frame rate (its CPU time is its GPU's
// power, and the homes take the copy-version lookups off the command
// processor); 2 makes them there in compare mode. BBHOST_GXVK_HOMES_SMALL
// (0 / 1 / 2): the homes in host memory on a discrete card under
// kSmallHomesFreeMiB free or with tight memory, by default; 2 the same in
// compare mode; 0 the rule before (off there, Windows' run commit on). Unset
// since v0.2.40 it is 1 under kSmallHomesFreeMiB free and 0 with tight memory
// (RuleSwitches::tight; a graphics card's by BBHOST_TIGHT_MEMORY=1 alone since
// v0.2.42): there GX's buffers stay on today's path and the pool's segments
// with them, so under Windows the run commit would give way to the homes
// alone. BBHOST_GXVK_HOMES_RATE (0 / 1 / 2): the default at 60
// fps and below where the run commit is not on by the platform's default
// (Linux) - 1, on, unset since v0.2.40; 0 the rule before (above 60 only); 2
// compare there. _APU unset is 1 on an integrated GPU (unset_for: a smaller
// one, such as a Steam Deck, since v0.2.40 under Linux and v0.2.42 under
// Windows; one with 8 GiB of video memory or more since v0.2.42); 0 keeps the
// rule before it.
// BBHOST_GXVK_HOMES_MEMORY=device|host picks the memory wherever homes are
// made (a measurement: the bus's cost of constants in host memory).
#pragma once

#include <atomic>
#include <cstdint>
#include <string_view>

namespace gxvk_homes {

enum class Mode : int { kOff = 0, kHandle = 1, kCompare = 2, kAuto = 4 };
// BBHOST_GXVK_HOMES as given (the device's decision aside): kAuto when unset.
Mode env_mode();

// The default (BBHOST_GXVK_HOMES unset), decided once with the device
// (homes_decide): the homes - and with them the draw segments stage 4b.2's pool
// prepares on its own threads (host/gxvk_lists.h settle), the run batching and
// the copy-back captures, as 1 turns them on - only where the frame rate can
// gain from them: a graphics card with room, or with small video memory and
// kSmallHomesFreeMiB or more free at the start (the device rule above: no
// tight memory) - and since v0.2.40 a discrete card with less
// free, its homes in host memory (BBHOST_GXVK_HOMES_SMALL unset or 1; with tight
// memory only at 1), and an integrated GPU (BBHOST_GXVK_HOMES_APU unset or 1: a
// smaller one since v0.2.40 and v0.2.42, one with room since v0.2.42) - with the pool's threads from the process's
// CPUs (host/gxvk_lists.h pool_threads_for: two from 16 hardware threads, one
// from 6, none under 6 - the homes alone there), and a frame rate above 60 (a
// fixed rate above 60, or Display-Limited on a display above 60 Hz) where the
// run commit is not on by the platform's default. On an RTX 4070 uncapped they took
// the command processor's time a flip down 27-31% and the frame rate up 6.5%
// where the command processor limited; at 60 and below, where the frame waits
// for its limit anyway, the pool's threads cost about a core more for nothing
// (before it rested at a cap: host/gxvk_rest.h), and Linux's path at 60 is the
// command processor drawing in order. Where the run commit is on by the
// platform's default (Windows), the homes take its place at any frame rate:
// at a true 60 under Windows on an RTX 3070 Ti Laptop GPU (1080p) the homes,
// the run commit giving way and the pool resting at the cap, took 15-33
// points of CPU less than the run commit at Old Yharnam, the Nightmare of
// Mensis, Cainhurst's courtyard, Central Yharnam and the sewers under it, the
// frame rate and the slowest frames the same. With fewer hardware threads the
// old path's command processor competes with the game's own threads, and the
// homes win more: with the game confined to 8, 6 and 4 hardware threads of an
// RTX 4070's Xeon (uncapped) the homes ran Old Yharnam 51%, 9.0% and 1.4%
// faster than the old path, Central Yharnam 5.1%, 5.5% and 2.8%, the sewer pit
// 6.7%, 4.2% and 5.1% - the pool's one thread at 8, the homes alone at 6 and 4.
// Nor with the run commit turned on by BBHOST_RUN_COMMIT: the pool's splices
// give way to it, so its threads would commit ahead for nothing. Where the run
// commit is on by the platform's default alone (Windows), it gives way instead
// wherever the homes are bound - by this rule or by BBHOST_GXVK_HOMES=1
// (run_commit_gives_way): under Windows on an
// RTX 3070 Ti Laptop GPU with 16 hardware threads (1080p, uncapped) the homes
// and the segments without the run commit ran Old Yharnam 27% faster than the
// run commit, the Nightmare of Mensis, Cainhurst's courtyard and Central
// Yharnam 3.0-4.0% faster, on the card's 8 GB as shipped (7,249 MiB free at
// the start: small video memory, the pool's 128 MiB budget, the window imports
// kept, the shared GPU memory unchanged at 2.1 GB); taken as a card with room,
// 29% and 2.2-3.4%. The homes are made as their buffers are, so the choice
// holds for the run: a frame rate changed in play applies at the next start.
// The reasons it is off, as bits (none: on).
enum DefaultOff : unsigned {
    kDefaultOffIntegrated = 1u << 0,  // an integrated GPU (its video memory is the system's)
    kDefaultOffTight = 1u << 1,       // tight memory (host/memory_policy.h tight)
    kDefaultOffSmall = 1u << 2,       // small video memory under kSmallHomesFreeMiB free, no BBHOST_GXVK_HOMES_BUDGET_MB (small_refused)
    kDefaultOffRate = 1u << 4,        // a frame rate of kDefaultAboveFps or less (frame_rate_game_fps), the run commit not on by default
    kDefaultOffRunCommit = 1u << 5,   // the run commit turned on by BBHOST_RUN_COMMIT (list_resolve::commit_by_setting)
};
constexpr int kDefaultAboveFps = 60;
// Small video memory (gpu.cpp small_vram: a discrete GPU under 7,680 MiB free
// at the start): the homes from this much free, with the pool's budget as on a
// card with room - an 8 GB card's 7,249 MiB under Windows (above), and a 6 GB
// card's: acted out at 5,000 MiB free (BBHOST_TEST_VRAM_MB, the device-local
// types held to it too) the homes ran Old Yharnam 36.5% faster than the run
// commit under Windows on an RTX 3070 Ti Laptop GPU and 24% faster than the
// old path on an RTX 4070 under Linux, the other places 2.6-6.3% or level, the
// GPU's time at most 2.6% longer. Under it they stay off unless
// BBHOST_GXVK_HOMES_BUDGET_MB gives a budget: a 4 GB card's images went to host
// memory beside them.
constexpr unsigned long long kSmallHomesFreeMiB = 5000;
constexpr bool small_refused(bool small_vram, unsigned long long free_mib, bool budget_given) {
    return small_vram && !budget_given && free_mib < kSmallHomesFreeMiB;
}
constexpr unsigned default_off(bool integrated, bool tight, bool small_refused, int fps, bool run_commit_set, bool run_commit_by_default) {
    return (integrated ? kDefaultOffIntegrated : 0u) | (tight ? kDefaultOffTight : 0u) | (small_refused ? kDefaultOffSmall : 0u) |
           (fps <= kDefaultAboveFps && !run_commit_by_default ? kDefaultOffRate : 0u) | (run_commit_set ? kDefaultOffRunCommit : 0u);
}
// Whether the homes end bound by handle (homes_decide): the default where
// nothing keeps them off by the rule above (`off` none), and
// BBHOST_GXVK_HOMES=1 wherever the device takes them - not on an integrated
// GPU or with tight memory, nor with small video memory under
// kSmallHomesFreeMiB free unless a budget is given (small_refused); the rule's
// other reasons (the frame rate, the run commit's setting) do not stop 1. BBHOST_GXVK_HOMES=0 and compare bind none.
constexpr bool homes_bound(Mode homes, unsigned off, bool integrated, bool tight, bool small_refused) {
    if (homes == Mode::kAuto) return off == 0;
    return homes == Mode::kHandle && !integrated && !tight && !small_refused;
}
// Whether the run commit, on by the platform's default alone (BBHOST_RUN_COMMIT
// unset: Windows, list_resolve::commit_by_default), gives way: wherever the
// homes are bound (homes_bound), the draws are committed in order but for the
// pool's splices. The run commit kept beside them - BBHOST_GXVK_HOMES=1 with
// the game paced at 60 kept it until 2026-11-09 - had the pool commit 86% of
// the draws for nothing on an RTX 3070 Ti Laptop GPU (1080p), 106-152 points of
// CPU over the run commit alone; given way, the homes at a true 60 took 9-34
// points less than the run commit. BBHOST_RUN_COMMIT set keeps its own answer.
constexpr bool run_commit_gives_way(bool bound, bool run_commit_by_default) {
    return bound && run_commit_by_default;
}

// ---- The setups the rule above keeps off, and where their homes lie (BBHOST_GXVK_HOMES_RATE, _APU, _SMALL, _MEMORY) ----

// Where a home's memory lies (kNone: no homes made).
enum class Memory : int { kNone = 0, kDevice = 1, kHost = 2 };

// The device as the homes see it: the memory policy's classes (host/memory_policy.h device_of, tight, small_vram) and
// the video memory free at the start (BBHOST_TEST_VRAM_MB's limit when a smaller card is acted out).
struct DeviceInfo {
    bool integrated = false;       // an integrated GPU
    bool integrated_room = false;  // ... with 8 GiB of video memory or more, and not tight (kIntegratedRoomy)
    bool tight = false;            // little memory in all its heaps (a graphics card's by BBHOST_TIGHT_MEMORY=1 alone)
    bool small_vram = false;       // a discrete GPU under 7,680 MiB free at the start
    unsigned long long free_mib = 0;
};

// BBHOST_GXVK_HOMES_RATE, _APU and _SMALL as read: 0 the rule before them (v0.2.35's), 1 the setup's homes (on by
// default there), 2 made in compare mode there (today's path bound, each binding checked against the home's mirror).
// _SMALL says for two setups, `small` (a discrete card under kSmallHomesFreeMiB free) and `tight` (a discrete card with
// tight memory): set, the same for both; unset, each its own (rule_switches).
struct RuleSwitches {
    int rate = 0, apu = 0, small = 0, tight = 0;
};
// The switches unset: BBHOST_GXVK_HOMES_RATE 1 since v0.2.40 - with a card with room the homes are on by default at
// 60 fps and below under Linux too (an RTX 4070 at a true 60 at six places and at 30 at three: the frame rate, the
// slowest frames and the process's CPU within their run-to-run noise) - _SMALL 1 since v0.2.40 under
// kSmallHomesFreeMiB free - a 4 GB card acted out (BBHOST_TEST_VRAM_MB=2950, 1080p) ran 1.9-2.7% faster uncapped on an
// RTX 4070 under Linux and 1.6% faster on an RTX 3070 Ti Laptop GPU under Windows (against the run commit), level at 60
// on both - and 1 with tight memory since v0.3.0, GX's buffers by handle where the game keeps them beside it (host/gxvk.h):
// the same laptop's RTX 3070 Ti acted out as such a card (BBHOST_TIGHT_MEMORY=1 BBHOST_TEST_VRAM_MB=3245, 1080p, uncapped)
// ran 2.0, 1.8, 4.6 and 0.4% faster than on the path before, the run commit's, at four places - and _APU 0 but on an
// integrated GPU (unset_for).
constexpr RuleSwitches kRuleSwitchesUnset{1, 0, 1, 1};
// The switches unset on a device: kRuleSwitchesUnset, with _APU 1 on an integrated GPU: on a smaller one - under 8 GiB
// of video memory, or tight: its homes in host memory, settled by the CPU (BBHOST_GXVK_HOMES_FLUSH unset) - under Linux
// since v0.2.40 and under Windows since v0.2.42; on one with room, its homes device-local, since v0.2.42.
// On a Steam Deck (alternating runs at its 30 and 60 fps profiles, Old Yharnam, the Nightmare of Mensis and Central
// Yharnam, both orders of the runs at 30) they took 0.1-0.4 ms of GPU time a frame off, the frame rate, the slowest
// frames and the APU's power the same, and the command processor's time the same but at Central Yharnam at 60
// (+0.15-0.25 ms), for 112 MiB of host memory (the homes' blocks and the captures' ring).
// Under Windows, where the homes make the run commit give way, a Radeon 680M acted out as a smaller one
// (BBHOST_TIGHT_MEMORY=1) ran 2-3% faster with them and the pool that follows them, its slowest frames 11-16% shorter
// (docs/rendering.md).
// The 680M as it is, with room (10.8 GiB), alternating runs, uncapped, its GPU the limit: at 960x540 the same frame
// rate (-0.3, -0.6, +0.8% at three places) with the slowest frames 10-16% shorter; at 640x360 -0.4, -0.6 and -2.4%
// with them 10-17% shorter, the command processor's thread busy 29-42% of the time instead of 54-70%. Where the
// processor is the limit the same laptop's RTX 3070 Ti gained 3-27% by the same path over the run commit. (An early
// version, at v0.2.35, had run a Radeon 8060S 2-6% slower uncapped.)
constexpr RuleSwitches unset_for(const DeviceInfo& d) {
    RuleSwitches s = kRuleSwitchesUnset;
    if (d.integrated) s.apu = 1;
    return s;
}
// A switch's value from its variable's text: `unset` when unset or empty, 1 for "1", 2 for "2" or "compare", 0 for
// anything else (0 itself: the rule before them).
constexpr int rule_switch_value(const char* text, int unset) {
    if (!text || !*text) return unset;
    if (std::string_view(text) == "compare") return 2;
    return text[0] == '1' ? 1 : text[0] == '2' ? 2 : 0;
}
// The switches from their variables' texts (BBHOST_GXVK_HOMES_RATE, _APU, _SMALL; null when unset): each unset its
// `unset` value (kRuleSwitchesUnset, or the device's: unset_for), _SMALL's for both of its setups, small video memory and
// tight memory.
constexpr RuleSwitches rule_switches(const char* rate, const char* apu, const char* small, const RuleSwitches& unset = kRuleSwitchesUnset) {
    RuleSwitches s;
    s.rate = rule_switch_value(rate, unset.rate);
    s.apu = rule_switch_value(apu, unset.apu);
    s.small = rule_switch_value(small, unset.small);
    s.tight = rule_switch_value(small, unset.tight);
    return s;
}

// The memory homes take on a device: device-local on a discrete GPU with room, or with small video memory from
// kSmallHomesFreeMiB free (or under it with BBHOST_GXVK_HOMES_BUDGET_MB, as before), and on an integrated GPU with
// 8 GiB of video memory or more (as GX's buffer copies already are there); host memory on a smaller integrated GPU,
// with tight memory, and on a discrete card under kSmallHomesFreeMiB free without a budget. BBHOST_GXVK_HOMES_MEMORY
// (`forced`) wins.
constexpr Memory memory_for(const DeviceInfo& d, bool budget_given, Memory forced = Memory::kNone) {
    if (forced != Memory::kNone) return forced;
    if (d.integrated) return d.integrated_room && !d.tight ? Memory::kDevice : Memory::kHost;
    if (d.tight) return Memory::kHost;
    return small_refused(d.small_vram, d.free_mib, budget_given) ? Memory::kHost : Memory::kDevice;
}

// Whether homes may be made on the device at all (BBHOST_GXVK_HOMES=1 or compare, or the default): the device rule
// of before - none on an integrated GPU, with tight memory, or under kSmallHomesFreeMiB free without a budget -
// unless the setup's switch lets them in there (_APU on an integrated GPU, _SMALL's two on a discrete card: `tight`
// with tight memory, `small` under kSmallHomesFreeMiB free - both where both hold), or a memory is forced. With every
// switch 0 it answers as homes_bound's device test did.
constexpr bool homes_allowed(const DeviceInfo& d, bool budget_given, const RuleSwitches& s, bool memory_forced) {
    if (memory_forced) return true;
    if (d.integrated) return s.apu != 0;
    if (d.tight && s.tight == 0) return false;
    if (small_refused(d.small_vram, d.free_mib, budget_given)) return s.small != 0;
    return true;
}

// The default's reasons with each setup's homes let in (`rate`, `apu`, `small`, `tight`) or not: default_off's reasons,
// less those the switches take away. With all four false it is default_off. An integrated GPU with its homes let in has
// no frame-rate reason: its command processor's CPU time is its GPU's power at any rate.
constexpr unsigned default_off_at(const DeviceInfo& d, bool budget_given, int fps, bool run_commit_set, bool run_commit_by_default, bool rate,
                                  bool apu, bool small, bool tight) {
    unsigned off = 0;
    if (d.integrated) {
        if (!apu) off |= kDefaultOffIntegrated | (d.tight ? kDefaultOffTight : 0u);
    } else {
        if (d.tight && !tight) off |= kDefaultOffTight;
        if (small_refused(d.small_vram, d.free_mib, budget_given) && !small) off |= kDefaultOffSmall;
    }
    if (fps <= kDefaultAboveFps && !run_commit_by_default && !rate && !(d.integrated && apu)) off |= kDefaultOffRate;
    if (run_commit_set) off |= kDefaultOffRunCommit;
    return off;
}

// Whether the device is one whose GX buffers can be on today's path beside the homes (host/memory_policy.h: tight
// memory or a smaller integrated GPU, with BBHOST_GXVK_BUFFERS=0): where they are, the pool's segments stay off with the homes
// on - its list mode stops at every vertex record no GX buffer's handle binds - and so does the part machinery they need
// (gpu.cpp, homes_decide).
constexpr bool device_keeps_buffers(const DeviceInfo& d) { return (d.integrated && !d.integrated_room) || d.tight; }

// The default (BBHOST_GXVK_HOMES unset): off with its reasons, bound by handle, or - where a switch at 2 lets in what
// it keeps off at 0 - made in compare mode.
enum class Default : int { kOff, kBound, kCompare };
struct DefaultIs {
    Default is = Default::kOff;
    unsigned off = 0;  // its reasons when off
};
constexpr DefaultIs default_at(const DeviceInfo& d, bool budget_given, int fps, bool run_commit_set, bool run_commit_by_default,
                               const RuleSwitches& s) {
    const unsigned now =
        default_off_at(d, budget_given, fps, run_commit_set, run_commit_by_default, s.rate != 0, s.apu != 0, s.small != 0, s.tight != 0);
    if (now) return {Default::kOff, now};
    const unsigned at1 =
        default_off_at(d, budget_given, fps, run_commit_set, run_commit_by_default, s.rate == 1, s.apu == 1, s.small == 1, s.tight == 1);
    return {at1 ? Default::kCompare : Default::kBound, 0u};
}
// Whether the homes end bound by handle: the default where it binds, BBHOST_GXVK_HOMES=1 wherever homes may be made.
constexpr bool bound_at(Mode homes, const DefaultIs& def, bool allowed) {
    if (homes == Mode::kAuto) return def.is == Default::kBound;
    return homes == Mode::kHandle && allowed;
}

// The homes' memory policy: decided once with the device (gpu homes_decide), before any home is made, and fixed for
// the run, so it is read without a lock after it. Every kind of home GX's buffers get takes its blocks from it - the
// memory (gpu homes_block_make) - and its room from its kind's line of the budget (gpu homes_budget_take/_give): the
// constant buffers' homes here, stage 4b's S5 homes for GX's dynamic vertex and index buffers next, which add their
// own line, not a second policy.
enum class Kind : int { kConstant = 0, kVertex = 1, kKinds = 2 };
// When the copy-backs pending into homes are put in place (BBHOST_GXVK_HOMES_FLUSH): at the next pass's start - so the
// draws of the passes after it bind the home itself, which the pool's commits need (a home with a copy pending stops
// them) - or deferred, as the copy versions are, to the next transfer batch, dispatch or submission (or a binding across
// a pending copy's edge), the draws meanwhile binding the copy's source (the capture): about a third of the transfer
// batches (an RTX 4070 at a true 60: 14.6 batches of the homes' copies a flip against the copy versions' 4.7 on the
// old path). kAuto defers while the pool commits nothing (resting, or off). Homes in host memory on a discrete GPU
// defer: each of their batches reads and writes host memory across the link, which an RTX 2060's device losses fell in.
// kCpu (settled homes, host/gxvk_homes_settle.h; unset, an integrated GPU's homes in host memory): homes in host
// memory, where the pool's segments are off, take no GPU copy for a copy-back captured whole - the bindings take its
// capture until the CPU copies it into the home at the retire of the last submission that read the home's own bytes;
// the copies the captures miss defer as kDefer's. The captures' ring then lies in host-cached memory (the CPU reads it
// to settle) and so do the homes, as the copy versions' and the imports' constant buffers do where homes are off.
enum class Flush : int { kPass = 0, kDefer = 1, kAuto = 2, kCpu = 3 };
struct MemoryPolicy {
    Memory memory = Memory::kNone;           // where every home's blocks lie
    std::uint32_t memory_type = 0xffffffffu;  // host memory: the Vulkan memory type its blocks take (device-local: create_dev_buffer's)
    std::uint64_t line[static_cast<int>(Kind::kKinds)] = {};  // bytes each kind's homes may hold in ranges taken (0: none)
    Flush flush = Flush::kPass;              // when the pending copy-backs into homes are put in place
};
// The flush by the switch's value (null or empty: unset), the homes' memory and the GPU (`integrated`): unset, homes in
// host memory on an integrated GPU are settled by the CPU (kCpu: the GPU reads the DRAM the CPU writes, so a copy-back
// takes no GPU copy or transfer batch), on a discrete GPU they defer (the CPU would write across its link), and
// device-local memory flushes at each pass's start (as before). "cpu" only with homes in host memory (the CPU writes
// them): with device-local ones it defers.
constexpr Flush flush_for(const char* env, Memory memory, bool integrated) {
    if (env && *env) {
        if (env[0] == 'd') return Flush::kDefer;  // "defer"
        if (env[0] == 'a') return Flush::kAuto;   // "auto"
        if (env[0] == 'p') return Flush::kPass;   // "pass"
        if (env[0] == 'c') return memory == Memory::kHost ? Flush::kCpu : Flush::kDefer;  // "cpu"
    }
    if (memory == Memory::kHost) return integrated ? Flush::kCpu : Flush::kDefer;
    return Flush::kPass;
}
// The policy once the homes are made (made_on: 1, compare, or the default's); before, or with no homes, Memory::kNone
// and no lines.
const MemoryPolicy& memory_policy();
// The constant buffers' line: 128 MiB, 96 on a smaller integrated GPU (host memory the system shares), or
// BBHOST_GXVK_HOMES_BUDGET_MB.
constexpr std::uint64_t constant_line_mib(const DeviceInfo& d, Memory m, bool budget_given, std::uint64_t budget_mib) {
    if (budget_given) return budget_mib;
    return d.integrated && m == Memory::kHost ? 96 : 128;
}

// The handle in a holder's +0x14: the tag, the entry's generation (8 bits) and
// its index (20 bits). Stage 1b's handles have tag 0xa.
constexpr std::uint32_t kTag = 0xb0000000u, kTagMask = 0xf0000000u;
constexpr std::uint32_t kIndexBits = 20, kIndexMask = (1u << kIndexBits) - 1;
inline bool is_handle(std::uint32_t w) { return (w & kTagMask) == kTag; }
inline std::uint32_t handle_of(std::uint32_t index, std::uint32_t gen) { return kTag | ((gen & 0xff) << kIndexBits) | index; }
inline std::uint32_t handle_index(std::uint32_t h) { return h & kIndexMask; }
inline std::uint32_t handle_gen(std::uint32_t h) { return (h >> kIndexBits) & 0xff; }

// The splice's second look at a home a pool thread's list-mode draw read (stage 4b.1b). The draw is committed beside
// the command processor, which may put a copy into the home, end it, or take it back and make it again before it
// reaches the draw's token; the splice asks each home the draw noted, as it stands there (render.cpp, both splices).
// A home bound by handle (homes_bind_locked: a constant buffer GX's records name) is noted by its handle, and holds
// while it has the generation it was bound at, live or ended (a draw recorded before its buffer's end still binds it),
// filled, with no copy pending into it. A home a range is read inside by address (the pool's homes_holding_locked) is
// noted with kAddrTag, and holds only while it is still the home the command processor's own lookup would find there:
// the same generation, live, filled, no copy pending, and none of the homes' events waiting (`events_waiting`: that
// lookup would take them first, and a newer home made over the range ends this one; the splice takes none itself - an
// end can copy a home back, which ends the pass) - until 2026-11-16 such a home was noted nowhere, and a copy put into
// it between the pool's look and the splice left the spliced draw reading the bytes from before it, where the draw in
// order read the copy's.
constexpr std::uint32_t kAddrTag = 0xc0000000u;
constexpr std::uint32_t addr_note(std::uint32_t index, std::uint32_t gen) { return kAddrTag | ((gen & 0xff) << kIndexBits) | (index & kIndexMask); }
constexpr bool noted_by_address(std::uint32_t note) { return (note & kTagMask) == kAddrTag; }
// A home's word: its generation << 8 | its state (gxvk_homes_vk.cpp Home::word).
enum HomeState : std::uint32_t { kHomeFree = 0, kHomeLive = 1, kHomeEnded = 2, kHomeMapped = 3 };
constexpr bool splice_holds(std::uint32_t note, std::uint32_t word, bool filled, std::uint32_t pending, bool events_waiting) {
    const std::uint32_t state = word & 0xff;
    if (((word >> 8) & 0xff) != ((note >> kIndexBits) & 0xff) || !filled || pending) return false;
    return noted_by_address(note) ? state == kHomeLive && !events_waiting : state == kHomeLive || state == kHomeEnded;
}

// The pool's blocks: a home is a range of one. A binding by handle binds its
// block whole, the home's place in the dwords' bias (one descriptor for every
// home in a block, as the constant-buffer snapshots bind their ring whole).
constexpr std::uint64_t kBlockBytes = 16ull << 20;

// Whether homes are made at creation (1 or compare, on a device that allows
// them): what GX's threads ask before they look for a handle. False until the
// device is chosen.
extern std::atomic<bool> g_made;
inline bool made_on() { return g_made.load(std::memory_order_relaxed); }
// Whether bindings take the homes (1), rather than only check them (compare).
extern std::atomic<bool> g_bind;
inline bool bind_on() { return g_bind.load(std::memory_order_relaxed); }
// Whether the homes are kept beside today's path and checked against it: BBHOST_GXVK_HOMES=compare, or a setup's
// switch (BBHOST_GXVK_HOMES_RATE, _APU, _SMALL) at 2 where the default lets them in.
inline bool compare_on() { return made_on() && !bind_on(); }

// Why a buffer got no home, and why a binding with a handle took today's path.
enum NoHome : int {
    kNoHomeNotConstant,  // not a constant buffer, or usage immutable or staging (nothing GX's copies write)
    kNoHomeOtherBind,    // a constant buffer bound as something else too (vertex data: read by address, past its end)
    kNoHomeCpu,          // CPU access other than a dynamic buffer's write (staging-like)
    kNoHomeSize,         // empty, or over 64 KiB
    kNoHomeBudget,       // the pool at its budget
    kNoHomeNoRoom,       // no device memory for a block
    kNoHomeTable,        // the table full
    kNoHomeNoDevice,     // made before the device (or homes off on it)
    kNoHomes,
};
enum BindFall : int {
    kFallStale,      // the handle names no live entry of that buffer (taken back, a clobbered dword)
    kFallRetired,    // its entry retired by a CPU map of its own memory
    kFallRange,      // the binding runs outside the home
    kFallPart,       // a run part's draw (BBHOST_RUN_COMMIT) with a fill to do: in order
    kFallFill,       // its bytes could not be reached for its fill
    kFalls,
};
// How a home ends. The last two hand the buffer to today's path (the home copied back to its memory first): a Map
// that hands out its own memory, and a GPU access of guest memory across the home's edge (a copy, a fill, a binding
// past its end) or a page-table walk's stores over it - none expected, each counted.
enum End : int { kEndGone, kEndReplaced, kEndUnmapped, kEndCpuMapped, kEndEdge, kEnds };

}  // namespace gxvk_homes
