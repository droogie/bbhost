// Masked register writes whose old value nobody reads.
//
// GCN runs a short if without a branch: the exec mask is cut down to the lanes
// that take it, and every instruction in it writes its register for those lanes
// alone. The lift says so for each of them, select(mask, new, old) (lift.h), and
// a driver has to compute every one: it cannot know that the lanes outside the
// mask never look at the register again. Mostly they do not - what the if was
// there for leaves it by one last select, and the temporaries of its fifty
// instructions are read under the mask that wrote them.
//
// drop_masked_writes proves that, value by value: from the outputs back it
// collects the conditions that hold whenever anything needs a value ("only where
// `mask`"). A reader that knows a select's condition reads its own side, and a
// select nobody else reads is gone. The same for a phi whose readers know which
// way they came; a way nothing reads it by gets an undefined value for the old
// register's, so that nothing is carried there. A loop does not carry what no
// round reads.
//
// Exact: every value an output, a store, a branch or a neighbouring pixel can
// see has the bits it had. What a lane loads and throws away it may load from
// elsewhere: by an index of 0 for the old value of a register, in front of
// where it read. tests/masked_writes_test.cpp runs the game's shaders both ways.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace gcn {

struct MaskedWrites {
    std::vector<std::uint32_t> spirv;  // the module without them; empty where there were none
    int selects = 0;                   // selects whose readers read their sides
    int phis = 0;                      // phis whose readers read what their way brought
    int ways = 0;                      // ways into a phi that nothing reads
    int zeros = 0;                     // old values that only went into the address of a word thrown away: 0 now
    int reads = 0;                     // words of what is left that name another value
    std::string why;                   // a form the pass does not read (`spirv` is empty then)
};

MaskedWrites drop_masked_writes(const std::vector<std::uint32_t>& module);

}  // namespace gcn
