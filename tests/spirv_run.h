// One invocation of a shader module, run on the processor: for the tests of the
// passes over the game's shaders (masked_writes_test, range_guards_test), which
// run a module before and behind a pass and compare all that can be seen of it.
//
// The world outside is made up from a seed: what a load from a buffer, an input
// or an image gives is a function of the address, the coordinates and the seed
// alone, with the values that matter (0, 1, infinities, NaNs, small integers)
// often enough. The arithmetic is the processor's own and the same for both
// versions: nothing here is meant to be a GPU's result.
//
// What can be seen goes into a log, in order: stores, image writes, atomics,
// emitted vertices, discards, the branches taken, the address of every load, and
// what an operation is given that reads its neighbours (a derivative, a sample
// that chooses its mip level), for a neighbour sees it.
#pragma once

#include "gcn/spirv_read.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace spv {
// Names the module builder has no use for (gcn/spirv.h).
enum More : std::uint16_t {
    OpLine = 8, OpTypeForwardPointer = 39, OpSpecConstantTrue = 48, OpSpecConstantFalse = 49, OpSpecConstantComposite = 51, OpSpecConstantOp = 52,
    OpInBoundsAccessChain = 66, OpCopyObject = 83, OpImage = 100, OpVectorTimesScalar = 142, OpFwidth = 209, OpDPdxFine = 210, OpDPdyFine = 211,
    OpFwidthFine = 212, OpDPdxCoarse = 213, OpDPdyCoarse = 214, OpNoLine = 317,
};
}  // namespace spv

namespace spirv_run {

using Word = std::uint32_t;
using Bits = std::uint64_t;  // one scalar: a float's 32 bits, an integer, a bool, a pointer, an image

inline Bits mix(Bits a, Bits b) {
    a ^= b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2);
    a = (a ^ a >> 32) * 0xff51afd7ed558ccdull;
    a = (a ^ a >> 29) * 0xc4ceb9fe1a85ec53ull;
    return a ^ a >> 32;
}

// A 32-bit word of the world outside.
inline std::uint32_t made_word(Bits h) {
    const auto between = [&](float lo, float hi) { return std::bit_cast<std::uint32_t>(lo + (hi - lo) * (static_cast<float>(h & 0xffffff) / 16777216.0f)); };
    const unsigned k = static_cast<unsigned>(h >> 56);
    if (k < 110) return between(-2, 2);
    if (k < 170) return between(0, 1);
    if (k < 188) return 0;
    if (k < 198) return std::bit_cast<std::uint32_t>(1.0f);
    if (k < 204) return std::bit_cast<std::uint32_t>(-1.0f);
    if (k < 222) return h >> 20 & 15;
    if (k < 238) return between(-300, 300);
    if (k < 244) return static_cast<std::uint32_t>(h >> 12);
    if (k < 246) return std::bit_cast<std::uint32_t>(h & 1 ? INFINITY : -INFINITY);
    if (k < 248) return 0x7fc00000u;
    if (k < 250) return 0x80000000u;
    return between(-1e-18f, 1e-18f);
}

enum Kind : std::uint32_t { kStore, kImageWrite, kAtomic, kBranch, kAddress, kNeighbour, kDiscard, kDemote, kEmit, kBarrier, kEnd };
inline const char* name_of(std::uint32_t k) {
    static const char* const n[] = {"a store", "an image write", "an atomic", "a branch", "a load's address", "what a neighbour reads", "a discard", "a demotion", "a vertex", "a barrier", "the end"};
    return k <= kEnd ? n[k] : "?";
}

struct Event {
    std::uint32_t kind, key;    // key: the instruction's result, or its number among those that have none
    std::uint32_t first, size;  // its values
    int steps;                  // operations run before it
};
struct Log {
    std::vector<Event> events;
    std::vector<Bits> values;
    int steps = 0;
    int lost = 0;        // products of a 0 with an infinity or a NaN (a NaN each, unless zero_wins)
    bool ended = false;  // ran to its end (a loop over a made-up count may not)
};

struct Unknown : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Machine {
public:
    explicit Machine(const std::vector<Word>& words) : w(words) { decode(); }

    // The values something that can be seen depends on, by its text.
    std::vector<char> live() const {
        std::vector<char> r(bound, 0);
        std::vector<std::uint32_t> todo;
        const auto reads = [&](const Ins& in) {
            spv::each_read(&w[in.at], [&](std::uint32_t j) {
                const Word v = w[in.at + j];
                if (v < bound && !r[v]) r[v] = 1, todo.push_back(v);
            });
        };
        for (const Ins& in : code) {
            if (spv::has_effect(in.op)) reads(in);
        }
        while (!todo.empty()) {
            const Word v = todo.back();
            todo.pop_back();
            if (def[v] >= 0) reads(code[static_cast<std::size_t>(def[v])]);
        }
        return r;
    }

    // `seen`: which loads' addresses and neighbours' reads count (live() of the
    // version behind the pass; an operation nobody uses is not there for a driver).
    const Log& run(Bits seed_, const std::vector<char>& seen_, int most = 60000) {
        seed = seed_;
        seen = &seen_;
        left = most;
        log.events.clear();
        log.values.clear();
        log.lost = 0;
        log.ended = false;
        std::copy(constants.begin(), constants.end(), regs.begin());
        std::fill(regs.begin() + static_cast<std::ptrdiff_t>(constants.size()), regs.end(), 0);
        std::fill(own.begin(), own.end(), 0);
        for (const Word v : outer) begins(v);
        for (const Word v : undefined) {
            for (int i = 0; i < size[v]; ++i) regs[slot[v] + i] = undefined_is_0 ? 0 : mix(mix(seed, 77), mix(v, i)) & (scalar(type[v], i).kind == 'b' ? 1 : 0xffffffffu);
        }
        stopped = false;
        function(entry);
        log.ended = left > 0;
        log.steps = most - left;
        if (log.ended) event(kEnd, 0);
        return log;
    }

    // 0 times anything is 0, an infinity and a NaN as well.
    bool zero_wins = false;
    // What is undefined is a 0, and not any number: nothing may go by which.
    bool undefined_is_0 = false;
    // The integers of the world outside are small ones: a sum or a product of a
    // few of them is what it is on paper.
    bool small = false;

    std::uint32_t ids() const { return bound; }
    std::string text_of(Word id) const { return id < bound && def[id] >= 0 ? "operation " + std::to_string(code[static_cast<std::size_t>(def[id])].op) + " %" + std::to_string(id) : "%" + std::to_string(id); }
    // A value of the last run, for a look at a difference.
    std::vector<Bits> value(Word id) const { return id < bound && size[id] ? std::vector<Bits>(regs.begin() + slot[id], regs.begin() + slot[id] + size[id]) : std::vector<Bits>(); }

private:
    // A 0 times what is no number: the only product a 0 does not win by itself.
    bool lost_zero(float x, float y) {
        const bool l = (x == 0 && !std::isfinite(y)) || (y == 0 && !std::isfinite(x));
        log.lost += l;
        return l;
    }
    struct Type {
        Word op = 0, elem = 0, count = 0, storage = 0;
        int width = 0, comps = 1;
        char kind = '?';  // b bool, u integer, f float, p pointer, o an image, a sampler or both, c several of them
        bool is_signed = false;
        std::vector<Word> members;
        std::vector<int> offsets;
    };
    struct Ins {
        std::uint32_t at, key;
        std::uint16_t op;
    };
    struct Block {
        std::uint32_t first, end;  // behind its label .. its last instruction
        Word label;
    };
    struct Function {
        std::vector<Block> blocks;
        std::vector<Word> parameters, variables;
    };

    std::vector<Word> w;
    Word bound = 0, entry = 0, glsl = 0;
    std::vector<Type> types;
    std::vector<Word> type;             // value -> its type
    std::vector<std::uint32_t> slot;    // value -> its first scalar
    std::vector<int> size;              // and how many it has
    std::vector<int> def;
    std::vector<Ins> code;
    std::vector<int> block_of;          // label -> its block in its function
    std::unordered_map<Word, Function> functions;
    std::vector<Word> undefined;
    std::vector<Bits> constants, regs;  // regs begin with the constants
    std::vector<int> home;              // variable -> its place in `own`, -1
    std::vector<Word> initial, outer;   // variable -> the constant it begins with, 0; the module's own that begin with one
    std::vector<Bits> own;              // the outputs and the functions' variables, by their ids: at the same place in both versions
    const std::vector<char>* seen = nullptr;
    Bits seed = 0;
    int left = 0;
    bool stopped = false;
    Log log;
    std::vector<Bits> moved;

    enum : Word { kOutput = 3, kPrivate = 6, kFunction = 7 };  // the storage classes with storage of their own here
    static constexpr Bits kOwn = 1ull << 63;  // a pointer into `own`; the others are names of places outside

    const Type& scalar(Word t, int i) const {
        const Type* k = &types[t];
        while (k->kind == 'c') {
            if (k->members.empty()) {
                const int n = types[k->elem].comps;
                i %= n;
                k = &types[k->elem];
            } else {
                std::size_t m = 0;
                while (m + 1 < k->members.size() && i >= k->offsets[m + 1]) ++m;
                i -= k->offsets[m];
                k = &types[k->members[m]];
            }
        }
        return *k;
    }
    void give_slot(Word id, Word t) {
        type[id] = t;
        size[id] = types[t].comps;
        slot[id] = static_cast<std::uint32_t>(regs.size());
        regs.resize(regs.size() + static_cast<std::size_t>(size[id]));
    }

    void decode() {
        if (w.size() < 5 || w[0] != 0x07230203u) throw Unknown("not a SPIR-V module");
        bound = w[3];
        types.resize(bound);
        type.assign(bound, 0);
        slot.assign(bound, 0);
        size.assign(bound, 0);
        def.assign(bound, -1);
        block_of.assign(bound, -1);
        home.assign(bound, -1);
        initial.assign(bound, 0);
        Word main = 0;
        std::uint32_t nameless = 0;
        std::vector<Word> variables;
        Function* f = nullptr;
        for (std::size_t i = 5; i < w.size(); i += w[i] >> 16) {
            const Word n = w[i] >> 16, op = w[i] & 0xffff;
            const Word* o = &w[i];
            if (!n || i + n > w.size()) throw Unknown("a malformed instruction");
            if (f) {
                if (op == spv::OpFunctionEnd) {
                    f = nullptr;
                    continue;
                }
                if (op == spv::OpFunctionParameter) {
                    give_slot(o[2], o[1]);
                    f->parameters.push_back(o[2]);
                    continue;
                }
                if (op == spv::OpLabel) {
                    block_of[o[1]] = static_cast<int>(f->blocks.size());
                    f->blocks.push_back({static_cast<std::uint32_t>(code.size()), 0, o[1]});
                    continue;
                }
                const bool makes = spv::makes_value(static_cast<std::uint16_t>(op));
                if (makes) {
                    def[o[2]] = static_cast<int>(code.size());
                    give_slot(o[2], o[1]);
                    if (op == spv::OpVariable) f->variables.push_back(o[2]), initial[o[2]] = n > 4 ? o[4] : 0;
                }
                f->blocks.back().end = static_cast<std::uint32_t>(code.size());
                code.push_back({static_cast<std::uint32_t>(i), makes ? o[2] : ++nameless, static_cast<std::uint16_t>(op)});
                continue;
            }
            switch (op) {
            case spv::OpExtInstImport: glsl = o[1]; break;
            case spv::OpEntryPoint: main = o[2]; break;
            case spv::OpFunction:
                if (constants.empty()) constants = regs;
                f = &functions[o[2]];
                break;
            case spv::OpTypeVoid: types[o[1]] = {op, 0, 0, 0, 0, 0, 'v', false, {}, {}}; break;
            case spv::OpTypeBool: types[o[1]] = {op, 0, 0, 0, 1, 1, 'b', false, {}, {}}; break;
            case spv::OpTypeInt: types[o[1]] = {op, 0, 0, 0, static_cast<int>(o[2]), 1, 'u', o[3] != 0, {}, {}}; break;
            case spv::OpTypeFloat:
                if (o[2] != 32 && o[2] != 16) throw Unknown("a float of " + std::to_string(o[2]) + " bits");
                types[o[1]] = {op, 0, 0, 0, static_cast<int>(o[2]), 1, 'f', false, {}, {}};
                break;
            case spv::OpTypeVector: types[o[1]] = {op, o[2], o[3], 0, 0, static_cast<int>(o[3]) * types[o[2]].comps, 'c', false, {}, {}}; break;
            case spv::OpTypeArray: {
                const Word count = static_cast<Word>(regs[slot[o[3]]]);
                types[o[1]] = {op, o[2], count, 0, 0, static_cast<int>(count) * types[o[2]].comps, 'c', false, {}, {}};
                break;
            }
            case spv::OpTypeRuntimeArray: types[o[1]] = {op, o[2], 0, 0, 0, 0, 'c', false, {}, {}}; break;
            case spv::OpTypeStruct: {
                Type t{op, 0, 0, 0, 0, 0, 'c', false, {}, {}};
                for (Word m = 2; m < n; ++m) {
                    t.members.push_back(o[m]);
                    t.offsets.push_back(t.comps);
                    t.comps += types[o[m]].comps;
                }
                types[o[1]] = t;
                break;
            }
            case spv::OpTypePointer: types[o[1]] = {op, o[3], 0, o[2], 64, 1, 'p', false, {}, {}}; break;
            case spv::OpTypeImage: case spv::OpTypeSampler: case spv::OpTypeSampledImage: types[o[1]] = {op, 0, 0, 0, 64, 1, 'o', false, {}, {}}; break;
            case spv::OpTypeForwardPointer: case spv::OpTypeFunction: break;
            case spv::OpConstantTrue: case spv::OpSpecConstantTrue: give_slot(o[2], o[1]), regs[slot[o[2]]] = 1; break;
            case spv::OpConstantFalse: case spv::OpSpecConstantFalse: case spv::OpConstantNull: give_slot(o[2], o[1]); break;
            case spv::OpConstant: case spv::OpSpecConstant: give_slot(o[2], o[1]), regs[slot[o[2]]] = o[3] | (n > 4 ? static_cast<Bits>(o[4]) << 32 : 0); break;
            case spv::OpConstantComposite: case spv::OpSpecConstantComposite: {
                give_slot(o[2], o[1]);
                std::uint32_t to = slot[o[2]];
                for (Word m = 3; m < n; ++m) {
                    for (int j = 0; j < size[o[m]]; ++j) regs[to++] = regs[slot[o[m]] + static_cast<std::uint32_t>(j)];
                }
                break;
            }
            case spv::OpUndef: give_slot(o[2], o[1]), undefined.push_back(o[2]); break;
            case spv::OpVariable:
                give_slot(o[2], o[1]), variables.push_back(o[2]), initial[o[2]] = n > 4 ? o[4] : 0;
                break;
            default:
                if (op == spv::OpSpecConstantOp) throw Unknown("a computed specialization constant");
                break;
            }
            if (op == spv::OpFunction) functions[o[2]] = {};
        }
        if (!main || !functions.count(main)) throw Unknown("no entry point");
        entry = main;
        for (const auto& [id, fn] : functions) variables.insert(variables.end(), fn.variables.begin(), fn.variables.end());
        std::sort(variables.begin(), variables.end());
        for (const Word v : variables) {
            const Type& p = types[type[v]];
            if (p.storage != kOutput && p.storage != kPrivate && p.storage != kFunction) continue;
            home[v] = static_cast<int>(own.size());
            own.resize(own.size() + static_cast<std::size_t>(types[p.elem].comps));
            if (def[v] < 0 && initial[v]) outer.push_back(v);
        }
        for (const Word v : variables) (def[v] < 0 ? constants[slot[v]] : regs[slot[v]]) = home[v] >= 0 ? kOwn | static_cast<Bits>(home[v]) : mix(0x7a11, v) >> 1;
    }

    // ---- running ------------------------------------------------------------------------

    static float flt(Bits b) { return std::bit_cast<float>(static_cast<std::uint32_t>(b)); }
    static Bits bits(float f) { return std::bit_cast<std::uint32_t>(f); }

    Bits made(Word t, int i, Bits h) const {
        const Type& k = scalar(t, i);
        h = mix(mix(h, static_cast<Bits>(i)), seed);
        if (k.kind == 'b') return h & 1;
        if (small && k.kind == 'u') return h % 16;
        if (k.kind == 'f' && k.width == 16) return half_of(flt(made_word(h)));
        if (k.kind == 'f' || (k.kind == 'u' && k.width == 32)) return made_word(h);
        if (k.kind == 'p') return h >> 1;
        return k.width >= 64 ? h : h & ((1ull << k.width) - 1);
    }
    void event(std::uint32_t kind, std::uint32_t key) { log.events.push_back({kind, key, static_cast<std::uint32_t>(log.values.size()), 0, left}); }
    void note(Bits v) {
        log.values.push_back(v);
        ++log.events.back().size;
    }
    void note_value(Word id) {
        for (int i = 0; i < size[id]; ++i) note(regs[slot[id] + static_cast<std::uint32_t>(i)]);
    }

    void begins(Word v) {
        const int n = types[types[type[v]].elem].comps;
        for (int i = 0; i < n; ++i) own[static_cast<std::size_t>(home[v] + i)] = initial[v] ? regs[slot[initial[v]] + static_cast<std::uint32_t>(i)] : 0;
    }
    void function(Word id) {
        const Function& f = functions.at(id);
        for (const Word v : f.variables) {
            regs[slot[v]] = kOwn | static_cast<Bits>(home[v]);
            begins(v);
        }
        int b = 0;
        Word from = 0;
        for (;;) {
            const Block& k = f.blocks[static_cast<std::size_t>(b)];
            std::uint32_t i = k.first;
            moved.clear();
            for (; i < k.end && code[i].op == spv::OpPhi; ++i) {
                const Word* o = &w[code[i].at];
                Word v = 0;
                for (Word j = 3; j + 1 < o[0] >> 16; j += 2) {
                    if (o[j + 1] == from) v = o[j];
                }
                if (!v) throw Unknown("a phi without the way taken");
                for (int c = 0; c < size[v]; ++c) moved.push_back(regs[slot[v] + static_cast<std::uint32_t>(c)]);
            }
            std::size_t m = 0;
            for (std::uint32_t j = k.first; j < i; ++j) {
                const Word r = w[code[j].at + 2];
                for (int c = 0; c < size[r]; ++c) regs[slot[r] + static_cast<std::uint32_t>(c)] = moved[m++];
            }
            for (; i < k.end; ++i) {
                step(code[i]);
                if (--left <= 0 || stopped) return;
            }
            if (--left <= 0) return;
            const Ins& t = code[k.end];
            const Word* o = &w[t.at];
            Word to = 0;
            switch (t.op) {
            case spv::OpBranch: to = o[1]; break;
            case spv::OpBranchConditional:
                event(kBranch, t.key);
                note(regs[slot[o[1]]]);
                note(k.end > k.first && code[k.end - 1].op == spv::OpSelectionMerge ? w[code[k.end - 1].at + 2] : 0);  // the merge's control word
                to = regs[slot[o[1]]] ? o[2] : o[3];
                break;
            case spv::OpReturn: return;
            case spv::OpReturnValue: returned.assign(regs.begin() + slot[o[1]], regs.begin() + slot[o[1]] + size[o[1]]); return;
            case spv::OpKill:
                event(kDiscard, t.key);
                stopped = true;
                return;
            default: throw Unknown("a block that ends in operation " + std::to_string(t.op));
            }
            from = k.label;
            b = block_of[to];
        }
    }
    std::vector<Bits> returned;

    static std::uint32_t half_of(float f) {
        const std::uint32_t b = std::bit_cast<std::uint32_t>(f), sign = b >> 16 & 0x8000;
        const float a = std::fabs(f);
        if (std::isnan(f)) return sign | 0x7e00;
        if (a >= 65520.0f) return sign | 0x7c00;
        if (a < 6.103515625e-05f) return sign | static_cast<std::uint32_t>(std::nearbyintf(a * 16777216.0f));
        const std::uint32_t m = (b & 0x7fffffff) - 0x38000000u;
        const std::uint32_t r = m >> 13, rest = m & 0x1fff;
        return sign | (r + (rest > 0x1000 || (rest == 0x1000 && (r & 1))));
    }
    static float of_half(std::uint32_t h) {
        const std::uint32_t e = h >> 10 & 31, m = h & 0x3ff;
        const float a = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(static_cast<float>(m | 0x400), static_cast<int>(e) - 25) : std::ldexp(static_cast<float>(m), -24);
        return h & 0x8000 ? -a : a;
    }

    bool is_half(Word v) const {
        if (v >= bound || !size[v]) return false;
        const Type& k = scalar(type[v], 0);
        return k.kind == 'f' && k.width == 16;
    }

    void step(const Ins& in) {
        const Word* o = &w[in.at];
        const Word words = o[0] >> 16;
        const bool makes = spv::makes_value(in.op);
        Bits* const r = makes ? &regs[slot[o[2]]] : nullptr;
        const int n = makes ? size[o[2]] : 0;
        const auto arg = [&](Word j) { return &regs[slot[o[j]]]; };
        const auto seen_here = [&] { return o[2] < seen->size() && (*seen)[o[2]]; };
        const Bits* const a = makes && words > 3 && o[3] < bound ? arg(3) : nullptr;
        const Bits* const b = makes && words > 4 && o[4] < bound ? arg(4) : nullptr;
        const bool half = makes && words > 3 && is_half(o[3]);  // (of the operands)
        const auto in_f = [&](Bits v) { return half ? of_half(static_cast<std::uint32_t>(v)) : flt(v); };
        const auto out_f = [&](float f) -> Bits { return half ? half_of(f) : bits(f); };
        const auto f2 = [&](auto g) { for (int i = 0; i < n; ++i) r[i] = out_f(g(in_f(a[i]), in_f(b[i]))); };
        const auto test = [&](auto g) { for (int i = 0; i < n; ++i) r[i] = g(in_f(a[i]), in_f(b[i])); };
        const int width = makes && words > 3 && o[3] < bound && size[o[3]] ? scalar(type[o[3]], 0).width : 32;
        const Bits mask = width >= 64 ? ~0ull : (1ull << width) - 1;
        const auto result_mask = [&] { const int k = scalar(o[1], 0).width; return k >= 64 ? ~0ull : (1ull << k) - 1; };
        const auto u2 = [&](auto g) { const Bits m = result_mask(); for (int i = 0; i < n; ++i) r[i] = g(a[i], b[i]) & m; };
        const auto utest = [&](auto g) { for (int i = 0; i < n; ++i) r[i] = g(a[i] & mask, b[i] & mask); };
        const auto sext = [&](Bits v) { return static_cast<std::int64_t>(v << (64 - width)) >> (64 - width); };
        const auto stest = [&](auto g) { for (int i = 0; i < n; ++i) r[i] = g(sext(a[i]), sext(b[i])); };
        // An operation of the world outside: a value for these operands.
        const auto outside = [&](Word first) {
            Bits h = mix(in.op, words);
            for (Word j = first; j < words; ++j) {
                if (!is_value(in.op, j, o)) h = mix(h, o[j]);
                else for (int i = 0; i < size[o[j]]; ++i) h = mix(h, regs[slot[o[j]] + static_cast<std::uint32_t>(i)]);
            }
            return h;
        };
        const auto neighbours = [&] {
            if (!seen_here()) return;
            event(kNeighbour, in.key);
            spv::each_read(o, [&](std::uint32_t j) { note_value(o[j]); });
        };
        switch (in.op) {
        case spv::OpNop: case spv::OpLine: case spv::OpNoLine: case spv::OpVariable: case spv::OpSelectionMerge: case spv::OpLoopMerge: break;
        case spv::OpUndef: for (int i = 0; i < n; ++i) r[i] = undefined_is_0 ? 0 : made(o[1], i, mix(78, o[2])); break;
        case spv::OpExtInst: extended(o, words, r, n); break;
        case spv::OpFunctionCall: {
            const Function& f = functions.at(o[3]);
            for (std::size_t p = 0; p < f.parameters.size(); ++p) {
                for (int i = 0; i < size[f.parameters[p]]; ++i) regs[slot[f.parameters[p]] + static_cast<std::uint32_t>(i)] = regs[slot[o[4 + p]] + static_cast<std::uint32_t>(i)];
            }
            returned.clear();
            function(o[3]);
            for (int i = 0; i < n && i < static_cast<int>(returned.size()); ++i) r[i] = returned[static_cast<std::size_t>(i)];
            break;
        }
        case spv::OpLoad: {
            const Bits p = a[0];
            if (seen_here()) {
                event(kAddress, in.key);
                note(p);
                const Ins* way = def[o[3]] >= 0 ? &code[static_cast<std::size_t>(def[o[3]])] : nullptr;
                if (way && (way->op == spv::OpAccessChain || way->op == spv::OpInBoundsAccessChain)) {
                    for (Word j = 4; j < w[way->at] >> 16; ++j) note(regs[slot[w[way->at + j]]] & 0xffffffffu);
                }
            }
            for (int i = 0; i < n; ++i) r[i] = p & kOwn ? own[(p & ~kOwn) + static_cast<Bits>(i)] : made(o[1], i, p);
            break;
        }
        case spv::OpStore: {
            const Bits p = regs[slot[o[1]]];
            event(kStore, in.key);
            note(p);
            note_value(o[2]);
            if (p & kOwn) std::copy_n(regs.begin() + slot[o[2]], size[o[2]], own.begin() + static_cast<std::ptrdiff_t>(p & ~kOwn));
            break;
        }
        case spv::OpAccessChain: case spv::OpInBoundsAccessChain: {
            Bits p = a[0];
            Word t = types[type[o[3]]].elem;
            for (Word j = 4; j < words; ++j) {
                const Bits at = *arg(j) & 0xffffffffu;
                const Type& k = types[t];
                const bool in_struct = !k.members.empty();
                if (p & kOwn && at < (in_struct ? k.members.size() : k.count)) p += static_cast<Bits>(in_struct ? k.offsets[at] : static_cast<int>(at) * types[k.elem].comps);
                else p = mix(p, at) >> 1;
                t = in_struct ? k.members[std::min<std::size_t>(at, k.members.size() - 1)] : k.elem;
            }
            r[0] = p;
            break;
        }
        case spv::OpConvertUToPtr: r[0] = a[0] & ~kOwn; break;
        case spv::OpCompositeConstruct: {
            int to = 0;
            for (Word j = 3; j < words; ++j) {
                for (int i = 0; i < size[o[j]]; ++i) r[to++] = arg(j)[i];
            }
            break;
        }
        case spv::OpCompositeExtract: case spv::OpCompositeInsert: {
            const bool insert = in.op == spv::OpCompositeInsert;
            Word t = type[o[insert ? 4 : 3]];
            int at = 0;
            for (Word j = insert ? 5 : 4; j < words; ++j) {
                const Type& k = types[t];
                at += k.members.empty() ? static_cast<int>(o[j]) * types[k.elem].comps : k.offsets[o[j]];
                t = k.members.empty() ? k.elem : k.members[o[j]];
            }
            if (insert) {
                std::copy_n(b, n, r);
                for (int i = 0; i < size[o[3]]; ++i) r[at + i] = a[i];
            } else {
                for (int i = 0; i < n; ++i) r[i] = a[at + i];
            }
            break;
        }
        case spv::OpVectorShuffle:
            for (Word j = 5; j < words; ++j) r[j - 5] = o[j] == 0xffffffffu ? 0 : static_cast<int>(o[j]) < size[o[3]] ? a[o[j]] : b[o[j] - static_cast<Word>(size[o[3]])];
            break;
        case spv::OpCopyObject: std::copy_n(a, n, r); break;
        case spv::OpSampledImage: r[0] = mix(a[0], b[0]); break;
        case spv::OpImage: r[0] = a[0]; break;
        case spv::OpImageSampleImplicitLod: case spv::OpImageSampleDrefImplicitLod: case spv::OpImageQueryLod: neighbours(); [[fallthrough]];
        case spv::OpImageSampleExplicitLod: case spv::OpImageSampleDrefExplicitLod: case spv::OpImageFetch: case spv::OpImageGather: case spv::OpImageDrefGather: case spv::OpImageRead: {
            const Bits h = outside(3);
            for (int i = 0; i < n; ++i) r[i] = made(o[1], i, h);
            break;
        }
        case spv::OpImageQuerySizeLod: case spv::OpImageQuerySize: case spv::OpImageQueryLevels: {
            const Bits h = outside(3);
            for (int i = 0; i < n; ++i) r[i] = 1 + mix(h, static_cast<Bits>(i)) % (in.op == spv::OpImageQueryLevels ? 12 : 2048);
            break;
        }
        case spv::OpImageWrite:
            event(kImageWrite, in.key);
            spv::each_read(o, [&](std::uint32_t j) { note_value(o[j]); });
            break;
        case spv::OpConvertFToU: for (int i = 0; i < n; ++i) { const float f = in_f(a[i]); r[i] = !(f > 0) ? 0 : f >= 4294967296.0f ? 0xffffffffu : static_cast<std::uint32_t>(f); } break;
        case spv::OpConvertFToS: for (int i = 0; i < n; ++i) { const float f = in_f(a[i]); r[i] = static_cast<std::uint32_t>(std::isnan(f) ? 0 : f >= 2147483648.0f ? INT32_MAX : f <= -2147483648.0f ? INT32_MIN : static_cast<std::int32_t>(f)); } break;
        case spv::OpConvertSToF: for (int i = 0; i < n; ++i) r[i] = is_half(o[2]) ? static_cast<Bits>(half_of(static_cast<float>(sext(a[i])))) : bits(static_cast<float>(sext(a[i]))); break;
        case spv::OpConvertUToF: for (int i = 0; i < n; ++i) r[i] = is_half(o[2]) ? static_cast<Bits>(half_of(static_cast<float>(a[i] & mask))) : bits(static_cast<float>(a[i] & mask)); break;
        case spv::OpUConvert: for (int i = 0; i < n; ++i) r[i] = a[i] & mask & result_mask(); break;
        case spv::OpSConvert: for (int i = 0; i < n; ++i) r[i] = static_cast<Bits>(sext(a[i])) & result_mask(); break;
        case spv::OpBitcast:
            if (size[o[3]] == n) {
                std::copy_n(a, n, r);
            } else {  // (into one of more parts, or of fewer: up to 64 bits)
                const int to = scalar(o[1], 0).width;
                if (size[o[3]] * width > 64 || n * to > 64) throw Unknown("a bitcast of more than 64 bits");
                Bits all = 0;
                for (int i = 0; i < size[o[3]]; ++i) all |= (a[i] & mask) << (i * width);
                for (int i = 0; i < n; ++i) r[i] = all >> (i * to) & result_mask();
            }
            break;
        case spv::OpFConvert: for (int i = 0; i < n; ++i) r[i] = is_half(o[2]) ? static_cast<Bits>(half_of(in_f(a[i]))) : bits(in_f(a[i])); break;
        case spv::OpFNegate: for (int i = 0; i < n; ++i) r[i] = a[i] ^ (half ? 0x8000u : 0x80000000u); break;
        case spv::OpSNegate: for (int i = 0; i < n; ++i) r[i] = (0 - a[i]) & result_mask(); break;
        case spv::OpIAdd: u2([](Bits x, Bits y) { return x + y; }); break;
        case spv::OpISub: u2([](Bits x, Bits y) { return x - y; }); break;
        case spv::OpIMul: u2([](Bits x, Bits y) { return x * y; }); break;
        case spv::OpUDiv: u2([](Bits x, Bits y) { return y ? x / y : ~0ull; }); break;
        case spv::OpUMod: u2([](Bits x, Bits y) { return y ? x % y : 0; }); break;
        case spv::OpSDiv: u2([&](Bits x, Bits y) { return sext(y) == 0 || sext(y) == -1 ? 0 - x : static_cast<Bits>(sext(x) / sext(y)); }); break;
        case spv::OpFAdd: f2([](float x, float y) { return x + y; }); break;
        case spv::OpFSub: f2([](float x, float y) { return x - y; }); break;
        case spv::OpFMul: f2([&](float x, float y) { return lost_zero(x, y) && zero_wins ? 0.0f : x * y; }); break;
        case spv::OpFDiv: f2([](float x, float y) { return x / y; }); break;
        case spv::OpVectorTimesScalar: for (int i = 0; i < n; ++i) r[i] = out_f(in_f(a[i]) * in_f(b[0])); break;
        case spv::OpIAddCarry: { const Bits s = a[0] + b[0]; r[0] = s & 0xffffffffu, r[1] = s >> 32 & 1; break; }
        case spv::OpISubBorrow: { const Bits x = a[0], y = b[0]; r[0] = (x - y) & 0xffffffffu, r[1] = x < y; break; }
        case spv::OpUMulExtended: { const Bits s = a[0] * b[0]; r[0] = s & 0xffffffffu, r[1] = s >> 32; break; }
        case spv::OpSMulExtended: { const Bits s = static_cast<Bits>(sext(a[0]) * sext(b[0])); r[0] = s & 0xffffffffu, r[1] = s >> 32; break; }
        case spv::OpAny: r[0] = std::any_of(a, a + size[o[3]], [](Bits x) { return x != 0; }); break;
        case spv::OpAll: r[0] = std::all_of(a, a + size[o[3]], [](Bits x) { return x != 0; }); break;
        case spv::OpIsNan: for (int i = 0; i < n; ++i) r[i] = std::isnan(in_f(a[i])); break;
        case spv::OpIsInf: for (int i = 0; i < n; ++i) r[i] = std::isinf(in_f(a[i])); break;
        case spv::OpLogicalEqual: for (int i = 0; i < n; ++i) r[i] = a[i] == b[i]; break;
        case spv::OpLogicalNotEqual: for (int i = 0; i < n; ++i) r[i] = a[i] != b[i]; break;
        case spv::OpLogicalOr: for (int i = 0; i < n; ++i) r[i] = a[i] | b[i]; break;
        case spv::OpLogicalAnd: for (int i = 0; i < n; ++i) r[i] = a[i] & b[i]; break;
        case spv::OpLogicalNot: for (int i = 0; i < n; ++i) r[i] = a[i] ^ 1; break;
        case spv::OpSelect: {
            const Bits* const c = arg(5);
            const bool each = size[o[3]] == n;
            for (int i = 0; i < n; ++i) r[i] = a[each ? i : 0] ? b[i] : c[i];
            break;
        }
        case spv::OpIEqual: utest([](Bits x, Bits y) { return x == y; }); break;
        case spv::OpINotEqual: utest([](Bits x, Bits y) { return x != y; }); break;
        case spv::OpUGreaterThan: utest([](Bits x, Bits y) { return x > y; }); break;
        case spv::OpUGreaterThanEqual: utest([](Bits x, Bits y) { return x >= y; }); break;
        case spv::OpULessThan: utest([](Bits x, Bits y) { return x < y; }); break;
        case spv::OpULessThanEqual: utest([](Bits x, Bits y) { return x <= y; }); break;
        case spv::OpSGreaterThan: stest([](std::int64_t x, std::int64_t y) { return x > y; }); break;
        case spv::OpSGreaterThanEqual: stest([](std::int64_t x, std::int64_t y) { return x >= y; }); break;
        case spv::OpSLessThan: stest([](std::int64_t x, std::int64_t y) { return x < y; }); break;
        case spv::OpSLessThanEqual: stest([](std::int64_t x, std::int64_t y) { return x <= y; }); break;
        case spv::OpFOrdEqual: test([](float x, float y) { return x == y; }); break;
        case spv::OpFUnordEqual: test([](float x, float y) { return !(x < y || x > y); }); break;
        case spv::OpFOrdNotEqual: test([](float x, float y) { return x < y || x > y; }); break;
        case spv::OpFUnordNotEqual: test([](float x, float y) { return x != y; }); break;
        case spv::OpFOrdLessThan: test([](float x, float y) { return x < y; }); break;
        case spv::OpFUnordLessThan: test([](float x, float y) { return !(x >= y); }); break;
        case spv::OpFOrdGreaterThan: test([](float x, float y) { return x > y; }); break;
        case spv::OpFUnordGreaterThan: test([](float x, float y) { return !(x <= y); }); break;
        case spv::OpFOrdLessThanEqual: test([](float x, float y) { return x <= y; }); break;
        case spv::OpFUnordLessThanEqual: test([](float x, float y) { return !(x > y); }); break;
        case spv::OpFOrdGreaterThanEqual: test([](float x, float y) { return x >= y; }); break;
        case spv::OpFUnordGreaterThanEqual: test([](float x, float y) { return !(x < y); }); break;
        case spv::OpShiftRightLogical: u2([&](Bits x, Bits y) { return (x & mask) >> (y & static_cast<Bits>(width - 1)); }); break;
        case spv::OpShiftRightArithmetic: u2([&](Bits x, Bits y) { return static_cast<Bits>(sext(x) >> (y & static_cast<Bits>(width - 1))); }); break;
        case spv::OpShiftLeftLogical: u2([&](Bits x, Bits y) { return x << (y & static_cast<Bits>(width - 1)); }); break;
        case spv::OpBitwiseOr: u2([](Bits x, Bits y) { return x | y; }); break;
        case spv::OpBitwiseXor: u2([](Bits x, Bits y) { return x ^ y; }); break;
        case spv::OpBitwiseAnd: u2([](Bits x, Bits y) { return x & y; }); break;
        case spv::OpNot: for (int i = 0; i < n; ++i) r[i] = ~a[i] & result_mask(); break;
        case spv::OpBitFieldInsert: {
            const Bits at = *arg(5) & 63, count = *arg(6) & 63, m = (count >= 32 ? 0xffffffffu : (1ull << count) - 1) << at;
            for (int i = 0; i < n; ++i) r[i] = ((a[i] & ~m) | (b[i] << at & m)) & 0xffffffffu;
            break;
        }
        case spv::OpBitFieldSExtract: case spv::OpBitFieldUExtract: {
            const Bits at = b[0] & 31, count = std::min<Bits>(*arg(5) & 63, 32 - at);
            for (int i = 0; i < n; ++i) {
                const Bits v = count ? a[i] >> at & ((1ull << count) - 1) : 0;
                r[i] = in.op == spv::OpBitFieldUExtract || !count ? v : static_cast<std::uint32_t>(static_cast<std::int64_t>(v << (64 - count)) >> (64 - count));
            }
            break;
        }
        case spv::OpBitReverse:
            for (int i = 0; i < n; ++i) {
                std::uint32_t v = static_cast<std::uint32_t>(a[i]), z = 0;
                for (int j = 0; j < 32; ++j) z = z << 1 | (v >> j & 1);
                r[i] = z;
            }
            break;
        case spv::OpBitCount: for (int i = 0; i < n; ++i) r[i] = static_cast<Bits>(std::popcount(a[i] & mask)); break;
        // What a neighbour's lane or the others hand over: made up from what this one gives.
        case spv::OpDPdx: case spv::OpDPdy: case spv::OpFwidth: case spv::OpDPdxFine: case spv::OpDPdyFine: case spv::OpFwidthFine: case spv::OpDPdxCoarse: case spv::OpDPdyCoarse:
        case spv::OpGroupNonUniformQuadBroadcast: case spv::OpGroupNonUniformQuadSwap: {
            neighbours();
            const Bits h = outside(3);
            for (int i = 0; i < n; ++i) r[i] = made(o[1], i, h);
            break;
        }
        case spv::OpGroupNonUniformElect: r[0] = 1; break;
        case spv::OpGroupNonUniformBroadcastFirst: case spv::OpGroupNonUniformBroadcast: neighbours(), std::copy_n(b, n, r); break;
        case spv::OpGroupNonUniformBallot: neighbours(), r[0] = b[0], r[1] = r[2] = r[3] = 0; break;
        case spv::OpGroupNonUniformBallotBitCount: neighbours(), r[0] = o[4] == 0 ? static_cast<Bits>(std::popcount(arg(5)[0] & 0xffffffffu)) : 0; break;
        case spv::OpAtomicIAdd: case spv::OpAtomicISub: case spv::OpAtomicLoad: case spv::OpAtomicUMin: case spv::OpAtomicUMax: case spv::OpAtomicSMin: case spv::OpAtomicSMax:
        case spv::OpAtomicAnd: case spv::OpAtomicOr: case spv::OpAtomicXor: case spv::OpAtomicExchange: case spv::OpAtomicCompareExchange: case spv::OpAtomicIIncrement: case spv::OpAtomicIDecrement: {
            event(kAtomic, in.key);
            spv::each_read(o, [&](std::uint32_t j) { note_value(o[j]); });
            r[0] = made(o[1], 0, outside(3));
            break;
        }
        case spv::OpEmitVertex: case spv::OpEndPrimitive: event(kEmit, in.key); break;
        case spv::OpControlBarrier: case spv::OpMemoryBarrier: event(kBarrier, in.key); break;
        case spv::OpDemoteToHelperInvocation: event(kDemote, in.key); break;
        default: throw Unknown("operation " + std::to_string(in.op));
        }
    }

    // Whether word j of an instruction names a value.
    static bool is_value(std::uint16_t, Word j, const Word* o) {
        bool r = false;
        spv::each_read(o, [&](std::uint32_t k) { r = r || k == j; });
        return r;
    }

    void extended(const Word* o, Word words, Bits* r, int n) {
        if (o[3] != glsl) throw Unknown("an extended instruction set");
        const Bits* const a = &regs[slot[o[5]]];
        const Bits* const b = words > 6 ? &regs[slot[o[6]]] : nullptr;
        const Bits* const c = words > 7 ? &regs[slot[o[7]]] : nullptr;
        const bool half = is_half(o[5]);
        const auto in_f = [&](Bits v) { return half ? of_half(static_cast<std::uint32_t>(v)) : flt(v); };
        const auto out_f = [&](float f) -> Bits { return half ? half_of(f) : bits(f); };
        const auto f1 = [&](auto g) { for (int i = 0; i < n; ++i) r[i] = out_f(g(in_f(a[i]))); };
        const auto f2 = [&](auto g) { for (int i = 0; i < n; ++i) r[i] = out_f(g(in_f(a[i]), in_f(b[i]))); };
        const auto f3 = [&](auto g) { for (int i = 0; i < n; ++i) r[i] = out_f(g(in_f(a[i]), in_f(b[i]), in_f(c[i]))); };
        const auto u2 = [&](auto g) { for (int i = 0; i < n; ++i) r[i] = static_cast<std::uint32_t>(g(static_cast<std::uint32_t>(a[i]), static_cast<std::uint32_t>(b[i]))); };
        const auto s2 = [&](auto g) { for (int i = 0; i < n; ++i) r[i] = static_cast<std::uint32_t>(g(static_cast<std::int32_t>(a[i]), static_cast<std::int32_t>(b[i]))); };
        const auto least = [](float x, float y) { return y < x ? y : x; };
        const auto most = [](float x, float y) { return x < y ? y : x; };
        switch (o[4]) {
        case 1: case 2: f1([](float x) { return std::nearbyintf(x); }); break;
        case 3: f1([](float x) { return std::truncf(x); }); break;
        case 4: for (int i = 0; i < n; ++i) r[i] = a[i] & (half ? 0x7fffu : 0x7fffffffu); break;
        case 6: f1([](float x) { return x > 0 ? 1.0f : x < 0 ? -1.0f : x; }); break;
        case 8: f1([](float x) { return std::floor(x); }); break;
        case 9: f1([](float x) { return std::ceil(x); }); break;
        case 10: f1([](float x) { return x - std::floor(x); }); break;
        case 13: f1([](float x) { return std::sin(x); }); break;
        case 14: f1([](float x) { return std::cos(x); }); break;
        case 26: f2([](float x, float y) { return std::pow(x, y); }); break;
        case 27: f1([](float x) { return std::exp(x); }); break;
        case 28: f1([](float x) { return std::log(x); }); break;
        case 29: f1([](float x) { return std::exp2(x); }); break;
        case 30: f1([](float x) { return std::log2(x); }); break;
        case 31: f1([](float x) { return std::sqrt(x); }); break;
        case 32: f1([](float x) { return 1.0f / std::sqrt(x); }); break;
        case 37: f2(least); break;
        case 38: u2([](std::uint32_t x, std::uint32_t y) { return std::min(x, y); }); break;
        case 39: s2([](std::int32_t x, std::int32_t y) { return std::min(x, y); }); break;
        case 40: f2(most); break;
        case 41: u2([](std::uint32_t x, std::uint32_t y) { return std::max(x, y); }); break;
        case 42: s2([](std::int32_t x, std::int32_t y) { return std::max(x, y); }); break;
        case 43: f3([&](float x, float lo, float hi) { return least(most(x, lo), hi); }); break;
        case 46: f3([](float x, float y, float t) { return x * (1 - t) + y * t; }); break;
        case 50: f3([&](float x, float y, float z) { return lost_zero(x, y) && zero_wins ? z : std::fma(x, y, z); }); break;
        case 53: for (int i = 0; i < n; ++i) r[i] = out_f(std::ldexp(in_f(a[i]), std::clamp(static_cast<std::int32_t>(b[i]), -300, 300))); break;
        case 58: r[0] = half_of(flt(a[0])) | half_of(flt(a[1])) << 16; break;
        case 62: { const std::uint32_t v = static_cast<std::uint32_t>(a[0]); r[0] = bits(of_half(v & 0xffff)), r[1] = bits(of_half(v >> 16)); break; }
        case 73: for (int i = 0; i < n; ++i) r[i] = a[i] ? static_cast<Bits>(std::countr_zero(a[i])) : 0xffffffffu; break;
        case 75: for (int i = 0; i < n; ++i) r[i] = static_cast<std::uint32_t>(a[i]) ? static_cast<Bits>(31 - std::countl_zero(static_cast<std::uint32_t>(a[i]))) : 0xffffffffu; break;
        case 79: f2([](float x, float y) { return std::isnan(x) ? y : std::isnan(y) ? x : std::min(x, y); }); break;
        case 80: f2([](float x, float y) { return std::isnan(x) ? y : std::isnan(y) ? x : std::max(x, y); }); break;
        case 81: f3([](float x, float lo, float hi) { return std::isnan(x) ? lo : std::min(std::max(x, lo), hi); }); break;
        default: throw Unknown("extended instruction " + std::to_string(o[4]));
        }
    }
};

// What may be of a load's address in the second log (what is loaded there is
// another value then, and shows wherever it matters).
enum Addresses { kTheSame, kLower, kAnyAddress };  // kLower: the same, or one no index of which is higher

// The first thing that differs between two logs ("" where nothing does).
inline std::string differs(const Log& a, const Log& b, Addresses may = kTheSame) {
    const std::size_t n = std::min(a.events.size(), b.events.size());
    for (std::size_t i = 0; i < n; ++i) {
        const Event &x = a.events[i], &y = b.events[i];
        std::string at = std::string(name_of(x.kind)) + " (%" + std::to_string(x.key) + ", event " + std::to_string(i) + ")";
        if (x.kind != y.kind || x.key != y.key || x.size != y.size) return at + " against " + name_of(y.kind) + " (%" + std::to_string(y.key) + ")";
        if (x.kind == kAddress && may == kAnyAddress) continue;
        for (std::uint32_t k = 0; k < x.size; ++k) {
            const Bits p = a.values[x.first + k], q = b.values[y.first + k];
            if (p == q || (x.kind == kAddress && may == kLower && x.size > 1 && (k == 0 || q < p))) continue;
            char text[96];
            std::snprintf(text, sizeof text, ": value %u is %llx, not %llx", k, static_cast<unsigned long long>(q), static_cast<unsigned long long>(p));
            return at + text;
        }
    }
    if (a.ended && b.ended && a.events.size() != b.events.size()) return "one runs on behind event " + std::to_string(n);
    return "";
}

}  // namespace spirv_run
