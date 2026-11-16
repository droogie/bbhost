// GX's command-arena chunk retirement as ours (decomp/gx/arena_retire.cpp): the
// mode the host sets once its patches are in, and the leaf (for the test).
#pragma once

#include "guest_abi.h"

#include <cstdint>

namespace decomp_gx {

// What a retirement writes (BBHOST_GX_ARENA_COMPLETIONS as settled): 0 the
// game's end-of-pipe label of 0 onto the chunk's marker, 1 (the default) a
// host-completion token, 2 both (compare). Set before any of the game's code runs.
extern std::uint8_t g_retire_mode;

}  // namespace decomp_gx

// After the command-arena acquire's patch (hle/runtime.cpp): the mode asked
// for, taken only where the acquire that stores the tokens' 0 is ours
// (hle_gx_arena_acquire) and the early free (BBHOST_ARENA_EARLY_FREE, which
// frees a chunk at its retirement's label) is off.
void decomp_gx_arena_retire_settle(int requested, bool acquire_ours, bool early_free);

// gx_command_arena_retire_chunk (0x2ad3c80): (arena allocator, command buffer, chunk).
GUEST_ABI std::uint64_t gx_command_arena_retire_chunk(std::uint64_t arena, std::uint64_t cb, std::uint64_t chunk);
