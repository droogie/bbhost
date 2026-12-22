// GX's block-pool releases as ours (decomp/gx/block_release.cpp): the mode the
// host sets once the decomp list is placed, and the four leaves (for the test).
#pragma once

#include "guest_abi.h"

#include <cstdint>

namespace decomp_gx {

// What the releases write (BBHOST_GX_HOST_COMPLETIONS as settled): 0 the
// game's end-of-pipe label, 1 (the default) a host-completion token, 2 both (compare). Set
// before any of the game's code runs; read by the leaves.
extern std::uint8_t g_release_mode;

}  // namespace decomp_gx

// After decomp_install (hle/runtime.cpp): the mode asked for, taken only where
// the reclaim that stores the tokens' 4 (sub_2aaa860, block_reclaim.cpp) is ours.
void decomp_gx_block_release_settle(int requested, bool reclaim_ours);

// gx_block_pool_release_node_push (0x2aaa5a0) and 0x2aaa620: (pool, &command
// buffer, node); 0x2aaa6a0 and 0x2aaa780: (pool, &command buffer, node, shared
// label or 0).
GUEST_ABI std::uint64_t gx_block_pool_release_node_push(std::uint64_t pool, std::uint64_t cb_ref, std::uint64_t node);
GUEST_ABI std::uint64_t gx_block_pool_release_node_push_top(std::uint64_t pool, std::uint64_t cb_ref, std::uint64_t node);
GUEST_ABI std::uint64_t gx_block_pool_release_node_or_share(std::uint64_t pool, std::uint64_t cb_ref, std::uint64_t node, std::uint64_t shared);
GUEST_ABI std::uint64_t gx_block_pool_release_node_or_share_top(std::uint64_t pool, std::uint64_t cb_ref, std::uint64_t node,
                                                               std::uint64_t shared);
