// The packed files ours has unpacked (files/unpack.cpp), for the loading
// screens' lines in the log (engine/loading.cpp).
#pragma once

#include <cstdint>

struct UnpackTotals {
    std::uint64_t files = 0;                 // begun
    std::uint64_t packed = 0, unpacked = 0;  // bytes taken and written
    std::uint64_t ticks = 0;                 // of the processor's clock (__rdtsc), over all the threads that unpack
    std::uint64_t broken = 0;                // no valid data: the game never sees such a file finished
};
UnpackTotals unpack_totals();
