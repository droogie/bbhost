// range_guards.h: how.
//
// The function is read as a list of operations in an order that computes every
// operand first, each with the arm of an if it stands in (`Arm`), a phi as an
// operation that reads one value from each arm. All of them are pure: only the
// stores to the outputs, and the reads that look at the neighbouring pixels,
// have to stay where they are.
//
// `suppose` takes some values for 0 and works out what is 0 with them (a product
// with one, a sum of two, ...). An operation that reads a 0 does not need it
// computed, a multiply-add with a 0 factor does not need the other factor either.
// Whoever loses the last operation that needs it is `gone`, and takes its own
// operands' uses along. The factors themselves are kept: the test reads them.
//
// `find` tries the values that can be 0 (a clamp's, a max with 0's, 1 minus a
// clamp, a product of two such), alone and by twos, and takes for each light what
// leaves out the most.
//
// Then the operations are laid out anew (`need`, `fill`, `place`), in their old
// order as far as that goes: a guard comes where its first result is read, behind
// everything it reads itself. An if of the shader can fall into parts: one in
// front of the guard for what the other lights read as well, one inside. A value
// that is read where its block does not reach leaves it by phis, with a 0 for the
// way around.
#include "gcn/range_guards.h"

#include "gcn/spirv_read.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <queue>
#include <unordered_map>
#include <utility>

namespace gcn {
namespace {

using Word = std::uint32_t;
using Id = std::uint32_t;

constexpr Word kFragment = 4;            // an execution model
constexpr int kLeastBehind = 40;       // what a branch has to leave out, in plain operations

struct Refused {
    std::string why;
};

// GLSL.std.450
enum : Word {
    kFAbs = 4, kSin = 13, kCos = 14, kPow = 26, kExp2 = 29, kLog2 = 30, kSqrt = 31, kInverseSqrt = 32, kFMax = 40, kFClamp = 43, kFma = 50, kNMax = 80,
    kNClamp = 81,
};

class Pass {
public:
    Pass(const std::vector<Word>& words, const RangeGuardOptions& o) : w(words), options(o) {}

    RangeGuards run() {
        RangeGuards r;
        try {
            globals();
            read_function();
            link();
            for (std::size_t i = 0; i < ops.size(); ++i) r.steps += alive[i] ? cost(static_cast<int>(i)) : 0;
            find();
            settle();
            if (regions.size() > 1) {
                lay_out();
                write(r.spirv);
                for (std::size_t g = 1; g < regions.size(); ++g) r.guards.push_back({static_cast<int>(regions[g].factors.size()), regions[g].behind, regions[g].parent - 1});
            } else {
                r.why = "nothing worth a branch";
            }
        } catch (const Refused& x) {
            r.spirv.clear();
            r.guards.clear();
            r.why = x.why;
        }
        return r;
    }

private:
    struct Op {
        std::uint32_t at;  // its first word
        std::uint16_t op;
        int arm;
        int first, reads;  // its part of `read`; a phi's: what the one arm gives it, what the other, the condition
        Id id;             // 0: a store
        int fork;          // a phi's if, -1
    };
    struct Read {
        Id id;
        int from;  // the operation, -1 for a constant
        int by;
    };
    struct Arm {
        int parent, fork;
        bool side;
    };
    struct Fork {
        Id condition;
        Word control;
        int arm[2];
    };
    struct Region {
        int parent = 0;
        std::vector<int> factors;
        int behind = 0;  // what its own operations cost, without those of the regions inside
        int list = 0, state = 0;
        Id test = 0;
    };
    // The new layout: lists of nodes, an if's node with two lists of its own.
    struct Node {
        int op = -1, fork = -1, region = -1;  // one of them
        int list[2] = {-1, -1};
        std::vector<int> phis;              // of the shader's, at the if's end
        std::vector<std::pair<int, Id>> out;  // values read behind it, and what they are called there
    };
    struct List {
        int node = -1, parent = -1;  // the node it belongs to, and the list that stands in
        std::vector<int> nodes;
    };

    const std::vector<Word>& w;
    const RangeGuardOptions& options;
    Id bound = 0, glsl = 0, t_bool = 0, t_float = 0;
    std::size_t entry = 0, body = 0, close = 0;  // the function's first word, its first block's label, its end
    std::unordered_map<Id, Word> type_op;        // type -> its operation
    std::unordered_map<Id, float> number;        // a constant of 32 bits
    std::unordered_map<Id, Id> undefined;        // type -> its undefined value
    std::unordered_map<Id, char> nothing;        // an undefined value
    std::unordered_map<Id, Id> null;             // type -> its 0
    std::vector<Word> made;                      // constants the pass adds

    std::vector<Op> ops;
    std::vector<Read> read;
    std::vector<Arm> arms;    // 0: the function's own level
    std::vector<Fork> forks;
    std::vector<int> def;     // value -> its operation
    std::vector<int> reader_first, reader;  // operation -> its uses in `read`
    std::vector<char> alive, fixed;         // fixed: never behind a branch
    std::unordered_map<Id, std::uint32_t> block_at;  // label -> the word behind it

    // One supposition, and what it takes to forget it.
    std::vector<char> zero, gone, fallen;  // operation, operation, use
    std::vector<int> left;                 // operation -> the uses that need it
    std::vector<int> was_zero, was_gone, was_fallen, was_kept;

    std::vector<Region> regions;  // 0: outside
    std::vector<int> region;      // operation -> its region
    std::vector<Node> nodes;
    std::vector<List> lists;
    std::vector<int> where;       // operation -> the list it stands in
    std::vector<char> placed;     // 1 on the way, 2 done
    std::vector<char> tested;     // a guard's factor
    int filling = 0;

    std::vector<Word> out;
    Id block = 0;                 // the block being written

    // ---- reading ---------------------------------------------------------------------

    Id type_of(const Op& o) const { return w[o.at + 1]; }
    std::uint32_t words_of(const Op& o) const { return w[o.at] >> 16; }
    bool is_opaque(Id type) const {
        const auto t = type_op.find(type);
        return t != type_op.end() && (t->second == spv::OpTypeImage || t->second == spv::OpTypeSampler || t->second == spv::OpTypeSampledImage);
    }
    // An operation without a place of its own: made anew beside whoever reads it.
    static bool goes_along(std::uint16_t op) { return op == spv::OpAccessChain || op == spv::OpSampledImage || op == spv::OpImage_ || op == spv::OpConvertUToPtr; }
    Word extended(const Op& o) const { return o.op == spv::OpExtInst && w[o.at + 3] == glsl ? w[o.at + 4] : 0; }

    void globals() {
        if (w.size() < 5 || w[0] != 0x07230203u) throw Refused{"not a SPIR-V module"};
        bound = w[3];
        std::size_t i = 5;
        for (; i < w.size() && (w[i] & 0xffff) != spv::OpFunction; i += w[i] >> 16) {
            const Word n = w[i] >> 16, op = w[i] & 0xffff;
            if (!n || i + n > w.size()) throw Refused{"a malformed instruction"};
            if (op == spv::OpExtInstImport) glsl = w[i + 1];
            if (op == spv::OpEntryPoint && w[i + 1] != kFragment) throw Refused{"no pixel shader"};
            if (op == spv::OpDecorate && w[i + 2] == 5300 /* NonUniform */) throw Refused{"a descriptor that differs by lane"};
            if (op >= spv::OpTypeVoid && op <= spv::OpTypePointer) type_op[w[i + 1]] = op;
            if (op == spv::OpTypeBool) t_bool = w[i + 1];
            if (op == spv::OpTypeFloat && w[i + 2] == 32) t_float = w[i + 1];
            if (op == spv::OpConstant && w[i + 1] == t_float) number[w[i + 2]] = std::bit_cast<float>(w[i + 3]);
            if (op == spv::OpUndef) undefined.emplace(w[i + 1], w[i + 2]), nothing[w[i + 2]] = 1;
        }
        entry = i;
    }
    bool is_number(Id id, float v) const {
        const auto n = number.find(id);
        return n != number.end() && n->second == v;
    }

    void read_function() {
        std::size_t i = entry;
        if (i >= w.size()) throw Refused{"no function"};
        i += w[i] >> 16;
        if (i >= w.size() || (w[i] & 0xffff) != spv::OpLabel) throw Refused{"a function with parameters"};
        body = i;
        for (; i < w.size() && (w[i] & 0xffff) != spv::OpFunctionEnd; i += w[i] >> 16) {
            if (!(w[i] >> 16) || i + (w[i] >> 16) > w.size()) throw Refused{"a malformed instruction"};
            if ((w[i] & 0xffff) == spv::OpLabel) block_at[w[i + 1]] = static_cast<std::uint32_t>(i + 2);
        }
        if (i >= w.size()) throw Refused{"a malformed instruction"};
        close = i;
        if (i + (w[i] >> 16) != w.size()) throw Refused{"more than one function"};
        def.assign(bound, -1);
        arms.push_back({-1, -1, false});
        walk(w[body + 1], 0, 0, 0);
        tell_ways_apart();
    }

    // From block `label` on until `stop`; the block that goes there.
    Id walk(Id label, Id stop, int arm, int depth) {
        if (depth > 16) throw Refused{"ifs too deep"};
        Id then_end = 0, else_end = 0;
        int fork = -1;
        for (;;) {
            const auto b = block_at.find(label);
            if (b == block_at.end()) throw Refused{"a branch to no block"};
            Id merge = 0;
            Word control = 0;
            for (std::size_t i = b->second;; i += w[i] >> 16) {
                const std::uint16_t op = static_cast<std::uint16_t>(w[i] & 0xffff);
                if (op == spv::OpSelectionMerge) {
                    merge = w[i + 1];
                    control = w[i + 2];
                } else if (op == spv::OpBranch) {
                    if (w[i + 1] == stop) return label;
                    label = w[i + 1];
                    fork = -1;
                    break;
                } else if (op == spv::OpBranchConditional) {
                    if (!merge || w[i + 2] == w[i + 3]) throw Refused{"a branch that is no if"};
                    fork = static_cast<int>(forks.size());
                    forks.push_back({w[i + 1], control, {}});
                    const Id to[2] = {w[i + 2], w[i + 3]};
                    Id end[2];
                    for (int side = 0; side < 2; ++side) {
                        const int mine = static_cast<int>(arms.size());
                        forks[static_cast<std::size_t>(fork)].arm[side] = mine;
                        arms.push_back({arm, fork, side == 0});
                        end[side] = to[side] == merge ? label : walk(to[side], merge, mine, depth + 1);
                    }
                    then_end = end[0], else_end = end[1];
                    label = merge;
                    break;
                } else if (op == spv::OpReturn) {
                    if (arm) throw Refused{"a return in an if"};
                    return label;
                } else if (op == spv::OpPhi) {
                    if (fork < 0 || (w[i] >> 16) != 7) throw Refused{"a phi behind no if"};
                    const bool first = w[i + 4] == then_end;
                    if (w[first ? i + 6 : i + 4] != else_end || w[first ? i + 4 : i + 6] != then_end) throw Refused{"a phi from elsewhere"};
                    add(i, op, arm, fork);
                    read.push_back({w[first ? i + 3 : i + 5], -1, 0});
                    read.push_back({w[first ? i + 5 : i + 3], -1, 0});
                    read.push_back({forks[static_cast<std::size_t>(fork)].condition, -1, 0});
                } else if (op == spv::OpStore) {
                    if (arm) throw Refused{"a store in an if"};
                    add(i, op, arm);
                    read.push_back({w[i + 1], -1, 0});
                    read.push_back({w[i + 2], -1, 0});
                } else if (spv::has_effect(op) || op == spv::OpVariable) {
                    throw Refused{"operation " + std::to_string(op)};
                } else if (op != spv::OpNop && op != spv::OpLine_ && op != spv::OpNoLine_) {
                    if (spv::reads_other_lanes(op) && arm) throw Refused{"a read of the neighbours in an if"};
                    add(i, op, is_opaque(w[i + 1]) ? 0 : arm);
                    if (!spv::each_read(&w[i], [&](std::uint32_t k) { read.push_back({w[i + k], -1, 0}); })) throw Refused{"operation " + std::to_string(op)};
                }
            }
        }
    }
    void add(std::size_t at, std::uint16_t op, int arm, int fork = -1) {
        const Id id = op == spv::OpStore ? 0 : w[at + 2];
        if (id >= bound) throw Refused{"an id past the bound"};
        if (id) def[id] = static_cast<int>(ops.size());
        ops.push_back({static_cast<std::uint32_t>(at), op, arm, static_cast<int>(read.size()), 0, id, fork});
    }

    // 1 or 0: what a condition is wherever this arm runs; -1: not known.
    int known(Id c, int arm) const {
        bool turned = false;
        c = without_not(c, turned);
        for (int a = arm; a > 0; a = arms[static_cast<std::size_t>(a)].parent) {
            const Arm& x = arms[static_cast<std::size_t>(a)];
            bool other = false;
            if (without_not(forks[static_cast<std::size_t>(x.fork)].condition, other) == c) return x.side != (other != turned);
        }
        return -1;
    }
    Id without_not(Id c, bool& turned) const {
        while (c < def.size() && def[c] >= 0 && ops[static_cast<std::size_t>(def[c])].op == spv::OpLogicalNot) {
            c = w[ops[static_cast<std::size_t>(def[c])].at + 3];
            turned = !turned;
        }
        return c;
    }
    // A register two ifs use for two things is one phi in the lift: a light's
    // result from the arm of the one, a direction from the other. Whoever reads it
    // inside an arm of the next if on the same condition always gets the same of
    // the two, and reads that one here (it leaves its arm as `find_ways_out` has it).
    void tell_ways_apart() {
        for (std::size_t i = 0; i < ops.size(); ++i) {
            const Op& o = ops[i];
            const int end = i + 1 < ops.size() ? ops[i + 1].first : static_cast<int>(read.size());
            for (int k = o.first; k < end; ++k) {
                const int arm = o.op == spv::OpPhi && k < o.first + 2 ? forks[static_cast<std::size_t>(o.fork)].arm[k - o.first] : o.arm;
                Id& v = read[static_cast<std::size_t>(k)].id;
                const int d = v < def.size() ? def[v] : -1;
                if (d < 0 || ops[static_cast<std::size_t>(d)].op != spv::OpPhi) continue;
                const Op& phi = ops[static_cast<std::size_t>(d)];
                const int is = known(forks[static_cast<std::size_t>(phi.fork)].condition, arm);
                if (is >= 0) v = read[static_cast<std::size_t>(phi.first + (is ? 0 : 1))].id;
            }
        }
    }
    // What nobody reads.
    Id undefined_of(Id type) {
        const auto it = undefined.find(type);
        if (it != undefined.end()) return it->second;
        made.insert(made.end(), {3u << 16 | spv::OpUndef, type, bound});
        undefined.emplace(type, bound);
        nothing[bound] = 1;
        return bound++;
    }

    void link() {
        const std::size_t n = ops.size();
        for (std::size_t i = 0; i < n; ++i) {
            Op& o = ops[i];
            o.reads = (i + 1 < n ? ops[i + 1].first : static_cast<int>(read.size())) - o.first;
            for (int k = o.first; k < o.first + o.reads; ++k) {
                Read& r = read[static_cast<std::size_t>(k)];
                r.by = static_cast<int>(i);
                r.from = r.id < bound ? def[r.id] : -1;
                if (r.from >= static_cast<int>(i)) throw Refused{"a value read before it is there"};
            }
        }
        // Who needs whom, from the stores and the neighbours' reads back.
        alive.assign(n, 0);
        fixed.assign(n, 0);
        for (std::size_t i = n; i-- > 0;) {
            const Op& o = ops[i];
            if (o.op == spv::OpStore) alive[i] = 1;
            if (!alive[i]) continue;
            if (spv::reads_other_lanes(o.op)) fixed[i] = 1;
            for (int k = o.first; k < o.first + o.reads; ++k) {
                if (const int f = read[static_cast<std::size_t>(k)].from; f >= 0) alive[static_cast<std::size_t>(f)] = 1;
            }
        }
        reader_first.assign(n + 1, 0);
        for (const Read& r : read) {
            if (r.from >= 0 && alive[static_cast<std::size_t>(r.by)]) ++reader_first[static_cast<std::size_t>(r.from) + 1];
        }
        for (std::size_t i = 0; i < n; ++i) reader_first[i + 1] += reader_first[i];
        reader.resize(static_cast<std::size_t>(reader_first[n]));
        std::vector<int> next(reader_first.begin(), reader_first.end() - 1);
        for (std::size_t k = 0; k < read.size(); ++k) {
            if (const Read& r = read[k]; r.from >= 0 && alive[static_cast<std::size_t>(r.by)]) reader[static_cast<std::size_t>(next[static_cast<std::size_t>(r.from)]++)] = static_cast<int>(k);
        }
        zero.assign(n, 0);
        gone.assign(n, 0);
        fallen.assign(read.size(), 0);
        left.assign(n, 0);
        for (std::size_t i = 0; i < n; ++i) left[i] = reader_first[i + 1] - reader_first[i];
        region.assign(n, 0);
    }

    // In plain operations, as a graphics chip counts them.
    int cost(int i) const {
        const Op& o = ops[static_cast<std::size_t>(i)];
        switch (o.op) {
        case spv::OpLoad: case spv::OpStore: case spv::OpBitcast: case spv::OpCompositeExtract: case spv::OpCompositeConstruct: case spv::OpFNegate:
        case spv::OpCopyObject_: case spv::OpUndef: case spv::OpVectorShuffle: case spv::OpPhi:
            return 0;
        case spv::OpFDiv: return 4;
        case spv::OpExtInst:
            switch (extended(o)) {
            case kFAbs: return 0;
            case kSin: case kCos: case kExp2: case kLog2: case kSqrt: case kInverseSqrt: return 4;
            case kPow: return 9;
            default: return 1;
            }
        default:
            if (goes_along(o.op)) return 0;
            return o.op >= spv::OpImageSampleImplicitLod && o.op <= spv::OpImageRead ? 8 : 1;
        }
    }

    // ---- where some values are 0 --------------------------------------------------------

    bool is_0(const Read& r) const { return r.from >= 0 ? zero[static_cast<std::size_t>(r.from)] != 0 : is_number(r.id, 0); }
    // Whether an operation is 0 by what it reads.
    bool comes_to_0(const Op& o) const {
        const Read* const r = &read[static_cast<std::size_t>(o.first)];
        const Word x = extended(o);
        switch (o.op) {
        case spv::OpFMul: return is_0(r[0]) || is_0(r[1]);
        case spv::OpFAdd: case spv::OpFSub: case spv::OpPhi: return is_0(r[0]) && is_0(r[1]);
        case spv::OpSelect: return is_0(r[1]) && is_0(r[2]);
        case spv::OpFNegate: return is_0(r[0]);
        default: return x == kFma ? (is_0(r[0]) || is_0(r[1])) && is_0(r[2]) : (x == kFAbs || x == kSqrt) && is_0(r[0]);
        }
    }
    // Whether an operation tells one 0 from the other.
    bool minds_the_sign(const Op& o) const {
        const Word x = extended(o);
        return o.op == spv::OpBitcast || o.op == spv::OpFDiv || x == kInverseSqrt || x == kPow;
    }

    void forget() {
        for (const int i : was_zero) zero[static_cast<std::size_t>(i)] = 0;
        for (const int i : was_gone) gone[static_cast<std::size_t>(i)] = 0;
        for (const int k : was_fallen) fallen[static_cast<std::size_t>(k)] = 0, ++left[static_cast<std::size_t>(read[static_cast<std::size_t>(k)].from)];
        for (const int i : was_kept) --left[static_cast<std::size_t>(i)];
        was_zero.clear();
        was_gone.clear();
        was_fallen.clear();
        was_kept.clear();
    }
    void fall(int k, std::vector<int>& dead) {
        const Read& r = read[static_cast<std::size_t>(k)];
        if (r.from < 0 || fallen[static_cast<std::size_t>(k)]) return;
        fallen[static_cast<std::size_t>(k)] = 1;
        was_fallen.push_back(k);
        if (--left[static_cast<std::size_t>(r.from)] == 0 && !fixed[static_cast<std::size_t>(r.from)]) dead.push_back(r.from);
    }
    // Supposes the values of these operations to be 0: `gone` is what nobody needs then.
    void suppose(const std::vector<int>& factors) {
        forget();
        std::priority_queue<int, std::vector<int>, std::greater<int>> next;
        const auto passes_on = [&](int i) {
            for (int k = reader_first[static_cast<std::size_t>(i)]; k < reader_first[static_cast<std::size_t>(i) + 1]; ++k) next.push(read[static_cast<std::size_t>(reader[static_cast<std::size_t>(k)])].by);
        };
        const auto keep = [&](int i) {
            if (i >= 0) ++left[static_cast<std::size_t>(i)], was_kept.push_back(i);
        };
        for (const int f : factors) {  // the test reads it, and the ifs it stands in their conditions
            keep(f);
            for (int a = ops[static_cast<std::size_t>(f)].arm; a > 0; a = arms[static_cast<std::size_t>(a)].parent) keep(condition_of(arms[static_cast<std::size_t>(a)].fork));
        }
        for (const int f : factors) {
            zero[static_cast<std::size_t>(f)] = 1;
            was_zero.push_back(f);
            passes_on(f);
        }
        std::vector<int> touched, dead;
        while (!next.empty()) {
            const int i = next.top();
            next.pop();
            if (!touched.empty() && touched.back() == i) continue;
            touched.push_back(i);
            if (zero[static_cast<std::size_t>(i)] || !comes_to_0(ops[static_cast<std::size_t>(i)])) continue;
            zero[static_cast<std::size_t>(i)] = 1;
            was_zero.push_back(i);
            passes_on(i);
        }
        for (const int i : touched) {
            const Op& o = ops[static_cast<std::size_t>(i)];
            if (minds_the_sign(o)) continue;
            const bool product = extended(o) == kFma && (is_0(read[static_cast<std::size_t>(o.first)]) || is_0(read[static_cast<std::size_t>(o.first) + 1]));
            for (int k = 0; k < o.reads; ++k) {
                if ((product && k < 2) || (read[static_cast<std::size_t>(o.first + k)].from >= 0 && is_0(read[static_cast<std::size_t>(o.first + k)]))) fall(o.first + k, dead);
            }
        }
        while (!dead.empty()) {
            const int i = dead.back();
            dead.pop_back();
            gone[static_cast<std::size_t>(i)] = 1;
            was_gone.push_back(i);
            for (int k = 0; k < ops[static_cast<std::size_t>(i)].reads; ++k) fall(ops[static_cast<std::size_t>(i)].first + k, dead);
        }
    }
    // A guard on these factors round what they leave out and no other guard has, if that is worth it.
    bool take(const std::vector<int>& factors) {
        suppose(factors);
        Region g;
        g.factors = factors;
        for (const int i : was_gone) g.behind += region[static_cast<std::size_t>(i)] == 0 ? cost(i) : 0;
        if (g.behind < kLeastBehind) return false;
        for (const int i : was_gone) {
            if (region[static_cast<std::size_t>(i)] == 0) region[static_cast<std::size_t>(i)] = static_cast<int>(regions.size());
        }
        regions.push_back(std::move(g));
        return true;
    }

    // ---- finding the factors ---------------------------------------------------------------

    // 0 for a good part of what it reads, and not only where something it reads is:
    // a max with 0, a clamp from 0, 1 minus a clamp to 1 or its root.
    bool is_base(const Op& o) const {
        const Read* const r = &read[static_cast<std::size_t>(o.first)];
        const Word x = extended(o);
        if (x == kFMax || x == kNMax) return is_number(r[0].id, 0) || is_number(r[1].id, 0);
        if (x == kFClamp || x == kNClamp) return is_number(r[1].id, 0);
        return o.op == spv::OpFSub && is_number(r[0].id, 1) && goes_to_1(r[1]);
    }
    bool goes_to_1(const Read& r) const {
        if (r.from < 0) return false;
        const Op& o = ops[static_cast<std::size_t>(r.from)];
        const Word x = extended(o);
        if (x == kSqrt) return goes_to_1(read[static_cast<std::size_t>(o.first)]);
        return (x == kFClamp || x == kNClamp) && is_number(read[static_cast<std::size_t>(o.first) + 2].id, 1);
    }

    void find() {
        const std::size_t n = ops.size();
        regions.emplace_back();
        // The candidates: what can be 0 by itself, and where two of those meet. Only
        // what the pixel's place decides (one image read, the depth): what its
        // material does to the light is hardly ever 0, and rarely for one light.
        std::vector<int> candidate;
        std::vector<std::vector<int>> made_of;  // the words each is computed from
        std::vector<char> can(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            const Op& o = ops[i];
            if (!alive[i]) continue;
            const auto of = [&](int k) { const int f = read[static_cast<std::size_t>(o.first + k)].from; return f >= 0 && can[static_cast<std::size_t>(f)]; };
            const bool base = is_base(o);
            bool both = false;
            if (o.op == spv::OpFMul || o.op == spv::OpPhi) can[i] = of(0) || of(1), both = of(0) && of(1);
            if (o.op == spv::OpSelect) can[i] = of(1) || of(2), both = of(1) && of(2);
            if (base) can[i] = 1;
            if (!base && !both) continue;
            int images = 0;
            std::vector<int> loads;
            under(static_cast<int>(i), false, [&](int k) {
                const Op& u = ops[static_cast<std::size_t>(k)];
                if (u.op == spv::OpLoad && !is_opaque(type_of(u))) loads.push_back(k);
                images += u.op >= spv::OpImageSampleImplicitLod && u.op <= spv::OpImageRead;
            });
            if (images > 1) continue;
            std::sort(loads.begin(), loads.end());
            candidate.push_back(static_cast<int>(i));
            made_of.push_back(std::move(loads));
        }
        struct Set {
            std::vector<int> factors;
            int cost;
            std::vector<int> gone;
        };
        std::vector<Set> sets;
        const auto attempt = [&](std::vector<int> factors) {
            suppose(factors);
            Set s{std::move(factors), 0, was_gone};
            for (const int i : s.gone) s.cost += cost(i);
            for (const int f : s.factors) {
                under(f, true, [&](int k) { s.cost = gone[static_cast<std::size_t>(k)] ? 0 : s.cost; });  // (the test would wait for what it leaves out)
            }
            sets.push_back(std::move(s));
            return sets.back().cost;
        };
        std::vector<int> alone;
        for (const int c : candidate) alone.push_back(attempt({c}));
        // Where one of them is multiplied by others (a spot's cone by its range, for
        // each of the light's parts), those products say more.
        for (const int c : candidate) {
            std::vector<int> products;
            for (int k = reader_first[static_cast<std::size_t>(c)]; k < reader_first[static_cast<std::size_t>(c) + 1]; ++k) {
                const int by = read[static_cast<std::size_t>(reader[static_cast<std::size_t>(k)])].by;
                if (ops[static_cast<std::size_t>(by)].op == spv::OpFMul && std::binary_search(candidate.begin(), candidate.end(), by) && (products.empty() || products.back() != by)) products.push_back(by);
            }
            if (products.size() > 1) attempt(std::move(products));
        }
        for (std::size_t a = 0; a < candidate.size(); ++a) {
            for (std::size_t b = a + 1; b < candidate.size(); ++b) {
                if (same_light(made_of[a], made_of[b]) && attempt({candidate[a], candidate[b]}) <= std::max(alone[a], alone[b])) sets.pop_back();
            }
        }
        // The best first; of those that leave out nearly as much, the one that is 0
        // wherever they are, and in more places (a spot's cone times its range, not
        // the cone). No two guards share an operation.
        for (;;) {
            const auto best = std::max_element(sets.begin(), sets.end(), [](const Set& a, const Set& b) { return a.cost < b.cost; });
            if (best == sets.end() || best->cost < kLeastBehind) break;
            const int enough = best->cost * 4;
            std::vector<char> tried(sets.size(), 0);
            std::size_t wide = static_cast<std::size_t>(best - sets.begin());
            for (std::size_t next = wide; next < sets.size();) {
                wide = next;
                tried[wide] = 1;
                suppose(sets[wide].factors);
                for (next = 0; next < sets.size(); ++next) {
                    const Set& s = sets[next];
                    if (!tried[next] && s.cost * 5 >= enough && std::all_of(s.factors.begin(), s.factors.end(), [&](int f) { return zero[static_cast<std::size_t>(f)] != 0; })) break;
                }
            }
            take(sets[wide].factors);
            std::erase_if(sets, [&](const Set& s) { return std::any_of(s.gone.begin(), s.gone.end(), [&](int i) { return region[static_cast<std::size_t>(i)] != 0; }); });
        }
    }
    // Operation i and all it is computed from; `ifs`: and the conditions of the ifs these stand in.
    template <class F>
    void under(int i, bool ifs, F&& f) {
        seen.resize(ops.size(), 0);
        ++looked;
        std::vector<int> next{i};
        while (!next.empty()) {
            const int k = next.back();
            next.pop_back();
            if (std::exchange(seen[static_cast<std::size_t>(k)], looked) == looked) continue;
            f(k);
            const Op& o = ops[static_cast<std::size_t>(k)];
            for (int j = 0; j < o.reads; ++j) {
                if (const int from = read[static_cast<std::size_t>(o.first + j)].from; from >= 0) next.push_back(from);
            }
            for (int a = ifs ? o.arm : 0; a > 0; a = arms[static_cast<std::size_t>(a)].parent) {
                if (const int c = condition_of(arms[static_cast<std::size_t>(a)].fork); c >= 0) next.push_back(c);
            }
        }
    }
    std::vector<int> seen;
    int looked = 0;
    static bool same_light(const std::vector<int>& a, const std::vector<int>& b) {
        return std::includes(a.begin(), a.end(), b.begin(), b.end()) || std::includes(b.begin(), b.end(), a.begin(), a.end());
    }

    // ---- the order ---------------------------------------------------------------------------

    // What an operation has to find computed: its operands (through those that go
    // along with it) and the conditions of the ifs around it.
    template <class F>
    void waits_for(int i, F&& f) const {
        const Op& o = ops[static_cast<std::size_t>(i)];
        for (int k = 0; k < o.reads; ++k) operand(read[static_cast<std::size_t>(o.first + k)].from, f);
        for (int a = o.arm; a > 0; a = arms[static_cast<std::size_t>(a)].parent) operand(condition_of(arms[static_cast<std::size_t>(a)].fork), f);
    }
    template <class F>
    void operand(int from, F&& f) const {
        if (from < 0) return;
        const Op& o = ops[static_cast<std::size_t>(from)];
        if (!goes_along(o.op)) return f(from);
        for (int k = 0; k < o.reads; ++k) operand(read[static_cast<std::size_t>(o.first + k)].from, f);
    }
    int condition_of(int fork) const {
        const Id c = forks[static_cast<std::size_t>(fork)].condition;
        return c < bound ? def[c] : -1;
    }

    // Whether guard g can be where it is. What waits for one of its results comes
    // behind it, and an operation of its own that waits for such a one has to stay
    // outside: `fixed`, and the guard is to be made anew. Never if its own test
    // waits for it, or another guard inside it would have to stay outside.
    enum Stands { kYes, kAnew, kNever };
    Stands stands(int g) {
        std::vector<char> behind(ops.size(), 0);
        Stands r = kYes;
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (!alive[i] || goes_along(ops[i].op)) continue;
            const bool in = within(region[i], g);
            waits_for(static_cast<int>(i), [&](int f) { behind[i] = behind[i] || behind[static_cast<std::size_t>(f)] || (!in && within(region[static_cast<std::size_t>(f)], g)); });
            if (!in || !behind[i]) continue;
            if (region[i] != g) return kNever;
            fixed[i] = 1;
            r = kAnew;
        }
        const std::vector<int>& factors = regions[static_cast<std::size_t>(g)].factors;
        return std::any_of(factors.begin(), factors.end(), [&](int f) { return behind[static_cast<std::size_t>(f)] != 0; }) ? kNever : r;
    }
    void settle() {
        for (bool all = false; !all;) {
            all = true;
            std::vector<std::vector<int>> stay;
            for (std::size_t g = 1; g < regions.size(); ++g) {
                const Stands s = stands(static_cast<int>(g));
                all = all && s == kYes;
                if (s != kNever) stay.push_back(regions[g].factors);
            }
            if (all) break;
            regions.resize(1);
            region.assign(ops.size(), 0);
            for (const std::vector<int>& factors : stay) take(factors);
        }
        if (options.around && regions.size() > 2) add_around();
    }
    // One guard round all of them, for what nothing needs where all of the lights are 0.
    void add_around() {
        const std::vector<int> before = region;
        const int mine = static_cast<int>(regions.size());
        std::vector<int> all;
        for (const Region& r : regions) all.insert(all.end(), r.factors.begin(), r.factors.end());
        while (take(all)) {
            for (int g = 1; g < mine; ++g) regions[static_cast<std::size_t>(g)].parent = mine;
            const Stands s = stands(mine);
            if (s == kYes) return;
            for (int g = 1; g < mine; ++g) regions[static_cast<std::size_t>(g)].parent = 0;
            regions.pop_back();
            region = before;
            if (s == kNever) return;
        }
    }

    bool within(int r, int around) const {
        while (r && r != around) r = regions[static_cast<std::size_t>(r)].parent;
        return r == around;
    }

    void lay_out() {
        lists.emplace_back();
        where.assign(ops.size(), -1);
        placed.assign(ops.size(), 0);
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (alive[i] && region[i] == 0 && !goes_along(ops[i].op)) need(static_cast<int>(i));
        }
    }
    void need(int i) {
        const int r = region[static_cast<std::size_t>(i)];
        if (placed[static_cast<std::size_t>(i)] == 2) return;
        if (r != filling && within(r, filling)) {
            int child = r;
            while (regions[static_cast<std::size_t>(child)].parent != filling) child = regions[static_cast<std::size_t>(child)].parent;
            return fill(child);
        }
        if (placed[static_cast<std::size_t>(i)] == 1 || r != filling) throw Refused{"an operation that waits for itself"};
        placed[static_cast<std::size_t>(i)] = 1;
        waits_for(i, [&](int f) { need(f); });
        place(i);
        placed[static_cast<std::size_t>(i)] = 2;
    }
    void fill(int g) {
        Region& r = regions[static_cast<std::size_t>(g)];
        if (r.state) throw Refused{"a guard that waits for itself"};
        r.state = 1;
        for (const int f : r.factors) need(f);
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (!region[i] || !within(region[i], g) || goes_along(ops[i].op)) continue;
            waits_for(static_cast<int>(i), [&](int f) {
                if (!within(region[static_cast<std::size_t>(f)], g)) need(f);
            });
        }
        const int node = new_node(regions[static_cast<std::size_t>(filling)].list);
        nodes[static_cast<std::size_t>(node)].region = g;
        r.list = side_of(node, 0);
        const int before = filling;
        filling = g;
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (region[i] && within(region[i], g) && !goes_along(ops[i].op)) need(static_cast<int>(i));
        }
        filling = before;
        r.state = 2;
    }
    int new_node(int list) {
        nodes.emplace_back();
        lists[static_cast<std::size_t>(list)].nodes.push_back(static_cast<int>(nodes.size()) - 1);
        node_list.push_back(list);
        return static_cast<int>(nodes.size()) - 1;
    }
    std::vector<int> node_list;  // node -> the list it stands in
    int side_of(int node, int side) {
        int& l = nodes[static_cast<std::size_t>(node)].list[side];
        if (l < 0) {
            l = static_cast<int>(lists.size());
            lists.push_back({node, node_list[static_cast<std::size_t>(node)], {}});
        }
        return nodes[static_cast<std::size_t>(node)].list[side];
    }
    // The last node of a list if it is this if's: what follows can go in there as well.
    int part_of(int fork, int list) {
        const std::vector<int>& in = lists[static_cast<std::size_t>(list)].nodes;
        if (!in.empty() && nodes[static_cast<std::size_t>(in.back())].fork == fork) return in.back();
        const int node = new_node(list);
        nodes[static_cast<std::size_t>(node)].fork = fork;
        return node;
    }
    void place(int i) {
        const Op& o = ops[static_cast<std::size_t>(i)];
        int list = regions[static_cast<std::size_t>(filling)].list;
        int path[32], n = 0;
        for (int a = o.arm; a > 0; a = arms[static_cast<std::size_t>(a)].parent) path[n++] = a;
        while (n-- > 0) {
            const Arm& a = arms[static_cast<std::size_t>(path[n])];
            list = side_of(part_of(a.fork, list), a.side ? 0 : 1);
        }
        where[static_cast<std::size_t>(i)] = list;
        if (o.op == spv::OpPhi) nodes[static_cast<std::size_t>(part_of(o.fork, list))].phis.push_back(i);
        else nodes[static_cast<std::size_t>(new_node(list))].op = i;
    }

    // ---- writing ------------------------------------------------------------------------------

    bool reaches(int from, int to) const {
        while (to >= 0 && to != from) to = lists[static_cast<std::size_t>(to)].parent;
        return to == from;
    }
    // A value's name in a list, made ready to leave the blocks it is in.
    void leaves_for(int i, int to) {
        for (int l = where[static_cast<std::size_t>(i)]; !reaches(l, to); l = lists[static_cast<std::size_t>(l)].parent) {
            auto& o = nodes[static_cast<std::size_t>(lists[static_cast<std::size_t>(l)].node)].out;
            if (std::none_of(o.begin(), o.end(), [&](const auto& x) { return x.first == i; })) o.push_back({i, bound++});
        }
    }
    Id name_in(int i, int to) const {
        Id id = ops[static_cast<std::size_t>(i)].id;
        for (int l = where[static_cast<std::size_t>(i)]; !reaches(l, to); l = lists[static_cast<std::size_t>(l)].parent) {
            for (const auto& [v, name] : nodes[static_cast<std::size_t>(lists[static_cast<std::size_t>(l)].node)].out) {
                if (v == i) id = name;
            }
        }
        return id;
    }
    void read_from(int from, int list) {
        operand(from, [&](int f) { leaves_for(f, list); });
    }
    void find_ways_out() {
        tested.assign(ops.size(), 0);
        for (std::size_t k = 0; k < nodes.size(); ++k) {
            const int list = node_list[k];
            if (const int i = nodes[k].op; i >= 0) {
                for (int j = 0; j < ops[static_cast<std::size_t>(i)].reads; ++j) read_from(read[static_cast<std::size_t>(ops[static_cast<std::size_t>(i)].first + j)].from, list);
            }
            if (const int f = nodes[k].fork; f >= 0) read_from(condition_of(f), list);
            for (const int p : nodes[k].phis) {
                for (int side = 0; side < 2; ++side) read_from(read[static_cast<std::size_t>(ops[static_cast<std::size_t>(p)].first + side)].from, nodes[k].list[side] < 0 ? list : nodes[k].list[side]);
            }
            if (const int g = nodes[k].region; g >= 0) {
                for (const int f : regions[static_cast<std::size_t>(g)].factors) leaves_for(f, list), tested[static_cast<std::size_t>(f)] = 1;
            }
        }
    }

    void emit(Word op, std::initializer_list<Word> a) {
        out.push_back(static_cast<Word>(a.size() + 1) << 16 | op);
        out.insert(out.end(), a.begin(), a.end());
    }
    Id null_of(Id type) {
        const auto it = null.find(type);
        if (it != null.end()) return it->second;
        made.insert(made.end(), {3u << 16 | spv::OpConstantNull, type, bound});
        null.emplace(type, bound);
        return bound++;
    }
    // What an operand is called here; what goes along is made anew.
    Id named(Id id, int from, int list) {
        if (from < 0) return id;
        const Op& o = ops[static_cast<std::size_t>(from)];
        if (!goes_along(o.op)) return name_in(from, list);
        const Id mine = again.insert(from).second ? o.id : bound++;
        copy(o, mine, list);
        return mine;
    }
    struct Again {
        std::vector<char> seen;
        std::pair<int, bool> insert(int i) {
            if (seen.size() <= static_cast<std::size_t>(i)) seen.resize(static_cast<std::size_t>(i) + 1, 0);
            const bool fresh = !seen[static_cast<std::size_t>(i)];
            seen[static_cast<std::size_t>(i)] = 1;
            return {i, fresh};
        }
    } again;
    void copy(const Op& o, Id mine, int list) {
        std::vector<Word> a(w.begin() + o.at, w.begin() + o.at + words_of(o));
        int k = o.first;
        spv::each_read(&w[o.at], [&](std::uint32_t j) { a[j] = named(a[j], read[static_cast<std::size_t>(k++)].from, list); });
        if (spv::makes_value(o.op)) a[2] = mine;
        out.insert(out.end(), a.begin(), a.end());
    }
    void label(Id id) {
        emit(spv::OpLabel, {id});
        block = id;
    }
    // True where any factor is not 0 (a NaN is not). A guard around others is
    // true where one of theirs is, and they ask the same again.
    Id test_of(int g, int list) {
        Region& r = regions[static_cast<std::size_t>(g)];
        if (r.test) return r.test;
        std::vector<Id> all;
        for (std::size_t h = 1; h < regions.size(); ++h) {
            if (regions[h].parent == g) all.push_back(test_of(static_cast<int>(h), list));
        }
        for (std::size_t k = 0; k < r.factors.size() && (all.empty() || k); ++k) {
            const Id t = bound++;
            emit(spv::OpFUnordNotEqual, {t_bool, t, name_in(r.factors[k], list), null_of(type_of(ops[static_cast<std::size_t>(r.factors[k])]))});
            all.push_back(t);
        }
        Id any = all[0];
        for (std::size_t k = 1; k < all.size(); ++k) {
            const Id t = bound++;
            emit(spv::OpLogicalOr, {t_bool, t, any, all[k]});
            any = t;
        }
        return r.test = any;
    }

    void write_list(int l) {
        for (std::size_t j = 0; j < lists[static_cast<std::size_t>(l)].nodes.size(); ++j) write_node(lists[static_cast<std::size_t>(l)].nodes[j], l);
    }
    void write_node(int k, int l) {
        const Node node = nodes[static_cast<std::size_t>(k)];
        if (node.op >= 0) {
            const Op& o = ops[static_cast<std::size_t>(node.op)];
            return copy(o, o.op == spv::OpStore ? 0 : o.id, l);
        }
        const auto way = [&](int phi, int side) {
            const Read& r = read[static_cast<std::size_t>(ops[static_cast<std::size_t>(phi)].first + side)];
            return named(r.id, r.from, node.list[side] < 0 ? l : node.list[side]);
        };
        const Id condition = node.region >= 0 ? test_of(node.region, l) : named(forks[static_cast<std::size_t>(node.fork)].condition, condition_of(node.fork), l);
        if (node.list[0] < 0 && node.list[1] < 0) {  // nothing left in either arm
            for (const int p : node.phis) {
                const Op& o = ops[static_cast<std::size_t>(p)];
                const auto unread = [&](int side) { return nothing.count(read[static_cast<std::size_t>(o.first + side)].id) != 0; };
                if (unread(0) || unread(1)) emit(spv::OpCopyObject_, {type_of(o), o.id, way(p, unread(0) ? 1 : 0)});
                else emit(spv::OpSelect, {type_of(o), o.id, condition, way(p, 0), way(p, 1)});
            }
            return;
        }
        const Id before = block, merge = bound++;
        Id side[2] = {merge, merge}, from[2] = {before, before};
        for (int s = 0; s < 2; ++s) {
            if (node.list[s] >= 0) side[s] = bound++;
        }
        emit(spv::OpSelectionMerge, {merge, node.region >= 0 ? 2u /* DontFlatten */ : forks[static_cast<std::size_t>(node.fork)].control});
        emit(spv::OpBranchConditional, {condition, side[0], side[1]});
        for (int s = 0; s < 2; ++s) {
            if (node.list[s] < 0) continue;
            label(side[s]);
            write_list(node.list[s]);
            from[s] = block;
            emit(spv::OpBranch, {merge});
        }
        label(merge);
        for (const int p : node.phis) emit(spv::OpPhi, {type_of(ops[static_cast<std::size_t>(p)]), ops[static_cast<std::size_t>(p)].id, way(p, 0), from[0], way(p, 1), from[1]});
        for (const auto& [i, name] : node.out) {
            // Past a guard it is read, as the 0 it is there; past an arm of the shader's own by a guard's test alone.
            const Id type = type_of(ops[static_cast<std::size_t>(i)]), none = node.region >= 0 || tested[static_cast<std::size_t>(i)] ? null_of(type) : undefined_of(type);
            Id at[2] = {none, none};
            for (int s = 0; s < 2; ++s) {
                if (node.list[s] >= 0 && reaches(node.list[s], where[static_cast<std::size_t>(i)])) at[s] = name_in(i, node.list[s]);
            }
            emit(spv::OpPhi, {type, name, at[0], from[0], at[1], from[1]});
        }
    }

    void write(std::vector<Word>& r) {
        find_ways_out();
        out.assign(w.begin() + static_cast<std::ptrdiff_t>(entry), w.begin() + static_cast<std::ptrdiff_t>(body));
        label(w[body + 1]);
        write_list(0);
        emit(spv::OpReturn, {});
        // The names of what is not there any more would name nothing.
        std::vector<char> here(bound, 1);
        for (const int i : def) {
            if (i >= 0) here[ops[static_cast<std::size_t>(i)].id] = 0;
        }
        for (std::size_t i = 0; i < out.size(); i += out[i] >> 16) {
            if (spv::makes_value(static_cast<std::uint16_t>(out[i] & 0xffff))) here[out[i + 2]] = 1;
        }
        r.assign(w.begin(), w.begin() + 5);
        r[3] = bound;
        for (std::size_t i = 5; i < entry; i += w[i] >> 16) {
            const Word op = w[i] & 0xffff;
            if ((op == spv::OpName || op == spv::OpDecorate) && !here[w[i + 1]]) continue;
            r.insert(r.end(), w.begin() + static_cast<std::ptrdiff_t>(i), w.begin() + static_cast<std::ptrdiff_t>(i + (w[i] >> 16)));
        }
        r.insert(r.end(), made.begin(), made.end());
        r.insert(r.end(), out.begin(), out.end());
        r.insert(r.end(), w.begin() + static_cast<std::ptrdiff_t>(close), w.end());
    }
};

}  // namespace

RangeGuards range_guards(const std::vector<std::uint32_t>& module, const RangeGuardOptions& options) { return Pass(module, options).run(); }

}  // namespace gcn
