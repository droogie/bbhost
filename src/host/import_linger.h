#pragma once
// How long an import that nothing finds any more stays.
//
// First how long it must, while GX's buffers are bound in it where the game
// keeps them (BBHOST_GXVK_IN_PLACE, host/gxvk.h).
//
// The command processor's own draws name an import only in the recording they
// are in, so one that goes is freed once the recording then open has run. A
// draw the pool committed (host/gxvk_lists.h) names it before that: its commit
// waits for its token, for kCommitAge flips at most, and is spliced into
// whichever recording is open there. So the import stays until no commit made
// before it went can be spliced, and then until the recording open at that
// moment, which may hold one, has run.
//
// Its entries are let go under the lock that shuts the pool out, before gone()
// reads the flip: a commit that named the import noted its flip earlier.
//
// Kept apart from Vulkan so a test can drive it.
#include <cstddef>
#include <cstdint>

namespace import_linger {

// The flips a commit may wait for its splice (render.cpp's kListMaxAge): one
// made at flip f is spliced while the flip is f + kCommitAge or less.
constexpr std::uint64_t kCommitAge = 4;

struct Wait {
    std::uint64_t gone_flip = 0;  // the flip when it went
    std::uint64_t serial = 0;     // the recording open when the last commit that names it was too old (`aged`)
    bool aged = false;
};

inline Wait gone(std::uint64_t flip) { return {flip, 0, false}; }

// A look at it, on the command processor: `flip` now, `open` the serial of the
// recording open now or made next.
inline void look(Wait& w, std::uint64_t flip, std::uint64_t open) {
    if (w.aged || flip <= w.gone_flip + kCommitAge) return;
    w.aged = true;
    w.serial = open;
}

// Whether it may be freed: every recording up to its serial has run
// (`completed`: the serial after the last one that has).
inline bool over(const Wait& w, std::uint64_t completed) { return w.aged && completed > w.serial; }

// Then how soon it goes, on the thread that frees them one after another
// (gpu.cpp's bb-import-free): `gap` ms after the one before, or sooner while so
// many wait that whole gaps would take them longer than kQueueMs - a long queue
// halves in 0.7 s. Until it is freed an import counts against what the driver
// can map, beside the new import of the same window: a Steam Deck maps 8 GB,
// and with 373 of them waiting (5.9 GB) a submission found no room and the
// device was lost.
constexpr std::uint32_t kQueueMs = 1000;
constexpr std::uint32_t free_gap_ms(std::uint32_t gap, std::size_t waiting) {
    return waiting * gap <= kQueueMs ? gap : static_cast<std::uint32_t>(kQueueMs / waiting);
}

}  // namespace import_linger
