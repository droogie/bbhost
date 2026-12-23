#pragma once
// How long an import that nothing finds any more must stay while GX's buffers
// are bound in it where the game keeps them (BBHOST_GXVK_IN_PLACE, host/gxvk.h).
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

}  // namespace import_linger
