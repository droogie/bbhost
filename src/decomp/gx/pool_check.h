// GX's block pool checked (on by default, BBHOST_GX_POOL_CHECK=0 off; decomp/gx/pool_check.cpp):
// what each release, each release token and each host completion found in the
// node's state word, a ring of the last events by node, and before every walk
// the pool's four release lists followed under the pool's lock - a list that
// runs into a cycle is logged with its nodes and their history and set aside,
// so the walk (0x2aaa860), which follows a list until it ends, does not spin
// on it for good.
#pragma once

#include <cstdint>

namespace decomp_gx {

// The checks on (BBHOST_GX_POOL_CHECK unset or anything but 0). Set by
// decomp_gx_pool_check_settle before any of the game's code runs; read by the
// leaves.
extern bool g_pool_check;

// What happened to a node, for the ring.
enum PoolEvent : std::uint8_t {
    kEvRelease = 1,   // a release pushed it (aux: the list's offset in the pool)
    kEvShare = 2,     // a release onto a shared label (aux: the list; state: the label | 1 it was given)
    kEvToken = 3,     // the command processor met its release token (aux: the submission it is due with)
    kEvStore = 4,     // its host completion stored (aux: the submission)
    kEvListed = 5,    // a walk's check found it on a release list (aux: the list)
};

// Leaf-safe: the event, with the state word as it was (`state`), into the
// ring; a release's state is also counted by what it was.
void pool_note(std::uint64_t node, std::uint64_t state, std::uint64_t aux, PoolEvent what);

// What a state word holds, as the pool's code reads it.
enum StateClass : std::uint8_t { kStZero, kStTwo, kStFour, kStOdd, kStCount, kStOther, kStClasses };
inline StateClass state_class(std::uint64_t s) {
    if (s == 0) return kStZero;
    if (s == 2) return kStTwo;
    if (s & 1) return kStOdd;                   // a shared label's address | 1 (or anything else odd)
    if (static_cast<std::uint32_t>(s) == 4) return kStFour;  // done, as the walk reads it (its low 32 bits)
    if (s <= 0x10000) return kStCount;          // the draw tables' bytes used, while their holder has the block
    return kStOther;                            // a pointer: the node allocator's free link, or garbage
}
const char* state_class_name(StateClass c);

}  // namespace decomp_gx

// After decomp_install (hle/runtime.cpp): BBHOST_GX_POOL_CHECK read, and with
// it on, each host completion of a release looked at before its store.
void decomp_gx_pool_check_settle();
// BBHOST_GX_POOL_SIZES=1, a measurement (hle/runtime.cpp, with the image): a
// hook at the draw tables' sub-allocator (0x2aaddc0) counting the requests of
// 0 and of 4 bytes - by caller, and those that take a fresh block (no partial
// block can serve them), which a block holding only them leaves reading 0 or
// 4 in its state word.
struct ElfImage;
void decomp_gx_pool_sizes_install(ElfImage* image);
// The draw tables' fresh block held (on unless BBHOST_GX_POOL_HELD=0): the
// sub-allocator (0x2aaddc0) keeps the bytes it has handed out of a block in
// the block's state word, so a request of 0 bytes that takes a fresh block
// leaves it reading 0 - free, to the walk's merges, while the tables hold it
// and it sits on their full list. A site hook after that store
// (0x2aadf22) sets such a state back to 2, what the pool's hand-out gave it,
// and counts them: the exit report says whether the game ever asks for one.
void decomp_gx_pool_held_install(ElfImage* image);
// Hosted, with the pool's lock held: its four release lists followed. False
// when one ran into a cycle and was set aside (logged).
bool decomp_gx_pool_check_lists(std::uint64_t pool);
// Hosted: the command processor met a release token for `node`, due with
// `due`; a host completion is about to store `node`'s 4.
void decomp_gx_pool_check_token(std::uint64_t node, std::uint64_t due);
void decomp_gx_pool_check_store(std::uint64_t node, std::uint64_t due);
// The counts, for the exit report.
void decomp_gx_pool_check_report();
