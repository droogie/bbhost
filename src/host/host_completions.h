// Completions the host writes once their submission has run, with no label
// packet recorded for them (docs/rendering.md, "Labels").
//
// GX's upload heap hands its blocks out again only after the work that used
// them has run: a block's release pushes its node on a list and has the GPU
// write 4 into the node's state at the end of the work before it (an
// end-of-pipe label), and the pool's reclaim walk frees the nodes that read 4
// (decomp/gx/block_release.cpp, decomp/gx/block_reclaim.cpp). Nothing on the
// GPU reads the state, and nothing on the CPU but that walk - whose every
// caller comes through our reclaim. So the release writes a token in the
// label's place; the command processor queues the node here with the
// submission the work before the token is recorded into (`add`), and the
// reclaim, before each walk, stores 4 into every node whose submission has run
// (`apply`, with the timeline's count): no label recorded, landed or filled -
// on Windows no GPU write into imported memory for it.
//
// BBHOST_GX_HOST_COMPLETIONS: 1 (the default) the tokens, as above; 0 the
// releases write the game's labels, as before; 2 compare: the token and
// the label both, the label driving the walk, and the command processor checks
// at each label that the token before it named the same address and the same
// submission (`compare_token`, `compare_label`).
#pragma once

#include <cstdint>
#include <string>

namespace host_completions {

// What a completion is: a block-pool node's release (its state's 4), or a
// command-arena chunk's retirement (its marker's 0: decomp/gx/arena_retire.cpp).
enum Kind : std::uint8_t { kPoolRelease, kArenaRetire, kKinds };

// The mode asked for each kind (0, 1, 2), read once: BBHOST_GX_HOST_COMPLETIONS
// for the releases, BBHOST_GX_ARENA_COMPLETIONS for the retirements.
int requested_mode(Kind kind = kPoolRelease);

// The command processor: `bytes` (4 or 8) of `value` are due at `va` once
// submission `due` has run (submissions counted from 0, as
// host_gpu_submissions_completed counts them).
void add(Kind kind, std::uint64_t due, std::uint64_t va, std::uint64_t value, std::uint32_t bytes);
// Stores every queued completion whose submission is below `completed`
// (`completed` submissions have run; ~0: everything), oldest first, after
// raising applied() to `completed`; the count stored (a refused one is taken
// off the queue and not counted).
std::uint64_t apply(std::uint64_t completed);
// Every submission below this count has had its completions stored, or is
// having them stored now: raised before the stores, so a thread that has read
// one finds this count past its submission (the release-order proof's count,
// host/gxvk_arena.cpp).
std::uint64_t applied();
// Completions queued and not yet stored (relaxed: a hint for a fast path).
std::uint64_t queued();
// Completions stored so far, every kind (relaxed: for the 300-flip lines).
std::uint64_t stored();
// Stored at once, with no GPU to wait for (as the label would have been).
void stored_at_once(Kind kind, std::uint64_t va, std::uint64_t value, std::uint32_t bytes);
// Every store is guarded: a completion goes only into a word that still holds
// 2 - a node released and waiting for its 4, a marker retired and waiting for
// its 0 - and one that finds anything else is refused, the word left as it is
// (a node freed and handed out again, a chunk in use again): counted here and
// in the report's strict part (must be 0), the first few logged.
std::uint64_t refused(Kind kind);

// BBHOST_GX_HOST_COMPLETIONS=2, on a command processor's thread: a token
// named `va`, due with submission `due`; then a label recorded into
// submission `serial` for `label_va`. A label for the token's address must
// follow it and carry its submission.
void compare_token(Kind kind, std::uint64_t va, std::uint64_t due);
void compare_label(std::uint64_t label_va, std::uint64_t serial);

// Every mode, on a command processor's thread, at each token: the strict
// check - the token's submission `due` against `recorded`, the submission the
// command processor recorded its last work into before the token (its draws,
// splices of the pool's work, copies, and the deferred writes that land at
// that submission's end; ~0: none yet). Due before it would store the
// completion before work the release stands behind had run: counted, the
// first ones logged; must stay 0. (The compare above checks against the
// label, which lands one submission later when another thread submits the
// recording between the token and its label - which is not this.)
void check_due(Kind kind, std::uint64_t va, std::uint64_t due, std::uint64_t recorded);

std::string report();

// A look at each completion just before it is stored (BBHOST_GX_POOL_CHECK:
// decomp/gx/pool_check.h), or null.
extern void (*g_before_store)(Kind kind, std::uint64_t va, std::uint64_t due);
// A refused store's report (decomp/gx/pool_check.h: with the node's last
// events), or null: the first few logged here.
extern void (*g_on_refused)(Kind kind, std::uint64_t va, std::uint64_t found, std::uint64_t due);

// For tests: the queue and the counts emptied.
void test_reset();

}  // namespace host_completions
