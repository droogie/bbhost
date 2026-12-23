// Gnm's DMA_DATA writer as our source (decomp/gx/dma.cpp, docs/decomp.md):
// what the command processor's setup tells it.
#pragma once

#include <cstdint>

// hle_gx_trace_arm: whether the two moves through GDS around a counting
// dispatch are written (false: nothing - the counters ride in the dispatch
// tokens). Before any of the game's code runs.
void gnm_dma_configure(bool gds_moves_dead);

// Whether the writer is ours (on the decomp list and placed), after
// decomp_install.
bool gnm_dma_placed();
