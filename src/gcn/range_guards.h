// Lights that end somewhere, in the shaders that add up to twelve of them.
//
// The game sorts its lights into large tiles of the screen and computes every
// light of a tile for every pixel in it: distance, falloff, the whole specular
// term. Then it multiplies by a factor that is exactly 0 from the light's radius
// on (max(0, 1/d2 - 1/r2), 1 - clamp(d2/r2)), and two pixels in three are out of
// the reach of the light they compute.
//
// range_guards finds those factors in a lifted pixel shader by what they do, not
// by how they look: it supposes a factor (or two, where a light's diffuse and
// specular have one each) to be 0 and lets go of every operation that nothing
// needs then. What falls away for good reason is put behind a branch on the
// factor, light by light, and around them one more branch for what all the
// lights share. What the branch leaves out reads as 0, which is what it was.
//
// The same picture: every output has the bits it had, but for the sign of a zero
// and what goes by that alone, and for what comes of a 0 times an infinity, which
// is a NaN in the game's shader and a 0 past a branch. What reads such a 0 in a way
// that tells the two apart (a division, its bits) keeps it as it was made.
// tests/range_guards_test.cpp runs the game's shaders both ways.
//
// drop_masked_writes (gcn/masked_writes.h) goes first: the leftovers of old
// registers tie the lights to each other.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gcn {

struct RangeGuards {
    std::vector<std::uint32_t> spirv;  // the module with its branches; empty where it got none
    struct Guard {
        int factors = 0;  // values its test looks at
        int behind = 0;   // what it leaves out, in plain operations
        int inside = -1;  // the guard around it, -1
    };
    std::vector<Guard> guards;
    int steps = 0;    // what the whole shader does, in the same measure
    std::string why;  // where `spirv` is empty: a form the pass does not read, or nothing worth a branch
};

// Which branches: the timing arms try them one by one.
struct RangeGuardOptions {
    bool around = true;  // one around all the lights
};

RangeGuards range_guards(const std::vector<std::uint32_t>& module, const RangeGuardOptions& options = {});

}  // namespace gcn
