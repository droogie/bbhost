// A vertex stage's clip position as a matrix of its draw, read out of the stage's module (host/vertex_affine.h).
#include "host/vertex_affine.h"

#include "gcn/spirv.h"
#include "gcn/translate.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <map>
#include <unordered_map>
#include <utility>

namespace vertex_affine {
namespace {

using u32 = std::uint32_t;

float as_float(u32 b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
u32 as_bits(float f) {
    u32 b;
    std::memcpy(&b, &f, 4);
    return b;
}

// What a value of the module is, once what the shape decides is worked out.
struct Value {
    enum Kind : std::uint8_t {
        kNone,       // not a thing a recipe holds: `why` says what
        kKnown,      // 32 bits, or a truth value
        kField,      // bits of a dword of a vertex attribute, zero- or sign-extended
        kWhole,      // a sum of constant-buffer dwords, the part and the instance's number, each times a number, and a number
        kNumber,     // a float: a register of the recipe
        kComposite,  // several values
        kPointer,    // a variable, or a place in one
    };
    Kind kind = kNone;
    const char* why = "";
    u32 bits = 0;                         // kKnown; kWhole: the number added
    std::uint8_t location = 0, dword = 0, shift = 0, width = 0;  // kField
    bool sign = false;
    u32 part_step = 0, instance_step = 0;  // kWhole (a dword not used yet: instance_step of its place)
    std::vector<std::pair<u32, u32>> of;  // kWhole: (Recipe::wholes' index, its factor)
    // A dword of a constant buffer not used yet: a load, a whole number or a float by what reads it (kWhole with `raw`).
    bool raw = false;
    u32 buffer = 0, at = 0;
    std::uint16_t reg = 0;                // kNumber
    std::vector<Value> parts;             // kComposite
    u32 variable = 0;                     // kPointer
    std::vector<Value> path;
};

struct Ins {
    const u32* w;
    u32 op, n;
};

class Reader {
public:
    Reader(const std::vector<u32>& spirv, const std::vector<u32>& bindings, const Shape& shape, Recipe& out)
        : m_words(spirv), m_bindings(bindings), m_shape(shape), m_out(out) {}

    bool run(std::string* why) {
        m_out = Recipe{};
        if (!index()) return fail(why, m_why);
        const Value p = value(m_position_value, 0);
        Value lanes[4];
        if (p.kind != Value::kComposite || p.parts.size() != 4) return fail(why, p.kind == Value::kNone ? p.why : "the position is not four values");
        // (the vertex's attribute is known once x, y and z have been met: every use of one is checked against the first)
        for (int k = 0; k < 4; ++k) {
            lanes[k] = number(p.parts[static_cast<std::size_t>(k)]);
            if (lanes[k].kind != Value::kNumber) return fail(why, lanes[k].why);
            m_out.out[k] = lanes[k].reg;
        }
        if (m_out.position < 0) return fail(why, "no vertex attribute in the position");
        if (m_registers > Recipe::kMostRegisters) return fail(why, "too long");
        // The registers as evaluate() lays them out: the constants, the loads, then the steps' results.
        const u32 loads = Recipe::kFirstFree + static_cast<u32>(m_out.constants.size());
        const u32 steps = loads + static_cast<u32>(m_out.loads.size());
        const auto place = [&](std::uint16_t r) {
            if (r < Recipe::kFirstFree) return r;
            const Slot& s = m_slots[r - Recipe::kFirstFree];
            return static_cast<std::uint16_t>((s.kind == Slot::kConstant ? Recipe::kFirstFree : s.kind == Slot::kLoad ? loads : steps) + s.index);
        };
        for (Recipe::Step& s : m_out.steps) s = {place(s.dst), place(s.k), place(s.a), place(s.c)};
        for (std::uint16_t& r : m_out.out) r = place(r);
        // How often a number is rounded on its way, at most: a product as often as its factors together and once more, a sum
        // as often as the worse of the two and once more.
        unsigned rounds[Recipe::kMostRegisters] = {};
        for (std::size_t k = 0; k < m_out.steps.size(); ++k) {
            const Recipe::Step& s = m_out.steps[k];
            rounds[s.dst] = std::max(rounds[s.k] + rounds[s.a] + 1, rounds[s.c]) + 1 + m_more_rounds[k];
            if (rounds[s.dst] > kMostRounds) return fail(why, "too many steps one after another");
        }
        for (const Recipe::Whole& x : m_out.wholes) m_out.buffers |= 1u << x.buffer, m_out.by_instance |= x.instance_step != 0;
        for (const Recipe::Load& x : m_out.loads) m_out.buffers |= 1u << x.buffer, m_out.by_instance |= x.instance_step != 0;
        return true;
    }

private:
    static constexpr u32 kLastBeforeValues = 39;  // OpTypeForwardPointer: names, modes, types
    struct Slot {
        enum Kind : std::uint8_t { kConstant, kLoad, kStep } kind;
        u32 index;
        bool affine;  // x, y or z in it
    };
    struct Type {
        u32 op = 0, a = 0, b = 0;  // OpTypeInt width/signedness, OpTypeFloat width, OpTypeVector component/count, OpTypePointer class/pointee
        std::vector<u32> members;
    };
    struct Variable {
        u32 storage = 0, set = ~0u, binding = ~0u, location = ~0u, builtin = ~0u, type = 0;
        std::vector<u32> stored;  // the values stored to it whole, in order
        bool stored_in_part = false;
    };

    static bool fail(std::string* why, const char* w) {
        if (why) *why = w;
        return false;
    }
    static Value none(const char* why) {
        Value v;
        v.why = why;
        return v;
    }
    static Value known(u32 bits) {
        Value v;
        v.kind = Value::kKnown;
        v.bits = bits;
        return v;
    }
    static Value reg(std::uint16_t r) {
        Value v;
        v.kind = Value::kNumber;
        v.reg = r;
        return v;
    }

    // The module's definitions, and the value the stage leaves in gl_Position.
    bool index() {
        const std::vector<u32>& w = m_words;
        if (w.size() < 5 || w[0] != 0x07230203u) return m_why = "not a SPIR-V module", false;
        u32 entry = 0, position = 0, function = 0, entries = 0;
        std::vector<u32> open;  // the merge blocks of the constructs the walk is inside
        u32 merges_next = 0;
        bool left = false, jumps = false;  // it may have ended already; a branch out of a construct, whose blocks may be skipped
        bool writes = false;               // to something that is not its own: a buffer, an image, an address
        const auto own = [](const Variable& v) { return v.storage == spv::ScOutput || v.storage == spv::ScPrivate || v.storage == spv::ScFunction; };
        for (std::size_t i = 5; i < w.size();) {
            const u32 n = w[i] >> 16, op = w[i] & 0xffff;
            if (!n || i + n > w.size()) return m_why = "a malformed instruction", false;
            const u32* a = &w[i];
            i += n;
            switch (op) {
            case spv::OpEntryPoint:
                if (n < 4 || a[1] != 0 /* Vertex */) return m_why = "not a vertex stage", false;
                entry = a[2];
                ++entries;
                break;
            case spv::OpExtInstImport: {
                const char* s = reinterpret_cast<const char*>(a + 2);
                if (std::strncmp(s, "GLSL.std.450", 4 * (n - 2)) == 0) m_glsl = a[1];
                break;
            }
            case spv::OpDecorate:
                if (n < 4) break;
                if (a[2] == spv::DecBuiltIn) {
                    m_variables[a[1]].builtin = a[3];
                    if (a[3] == 0 /* Position */) position = a[1];
                } else if (a[2] == spv::DecLocation) {
                    m_variables[a[1]].location = a[3];
                } else if (a[2] == spv::DecDescriptorSet) {
                    m_variables[a[1]].set = a[3];
                } else if (a[2] == spv::DecBinding) {
                    m_variables[a[1]].binding = a[3];
                }
                break;
            case spv::OpMemberDecorate:
                if (n >= 5 && a[3] == spv::DecOffset) m_offsets[{a[1], a[2]}] = a[4];
                break;
            case spv::OpTypeInt: case spv::OpTypeFloat: case spv::OpTypeVector: case spv::OpTypePointer: case spv::OpTypeArray:
            case spv::OpTypeRuntimeArray: case spv::OpTypeStruct: case spv::OpTypeBool: {
                Type& t = m_types[a[1]];
                t.op = op;
                t.a = n > 2 ? a[2] : 0;
                t.b = n > 3 ? a[3] : 0;
                if (op == spv::OpTypeStruct) t.members.assign(a + 2, a + n);
                break;
            }
            case spv::OpVariable:
                if (n < 4) return m_why = "a malformed variable", false;
                m_variables[a[2]].storage = a[3];
                m_variables[a[2]].type = a[1];
                break;
            case spv::OpFunction:
                function = a[2];
                open.clear();
                merges_next = 0;
                left = jumps = false;
                break;
            case spv::OpLabel:
                while (!open.empty() && open.back() == a[1]) open.pop_back();
                break;
            case spv::OpSelectionMerge:
            case spv::OpLoopMerge:
                merges_next = a[1];
                break;
            case spv::OpBranchConditional:
            case spv::OpSwitch:
                if (merges_next) open.push_back(merges_next);
                else jumps = true;
                merges_next = 0;
                break;
            case spv::OpBranch:
                if (merges_next) open.push_back(merges_next);
                merges_next = 0;
                break;
            case spv::OpReturn: case spv::OpKill: case spv::OpUnreachable:
                if (!open.empty()) left = true;
                break;
            case spv::OpStore: {
                if (n < 3) return m_why = "a malformed store", false;
                const auto v = m_variables.find(a[1]);
                if (v != m_variables.end()) {
                    v->second.stored.push_back(a[2]);
                    writes = writes || !own(v->second);
                } else {
                    m_partial_stores.push_back(a[1]);
                }
                if (a[1] == position) {
                    if (m_position_value) return m_why = "the position stored twice", false;
                    if (function != entry || !open.empty() || left || jumps) return m_why = "a branch decides the position", false;
                    m_position_value = a[2];
                }
                break;
            }
            case spv::OpImageWrite: case spv::OpAtomicStore: case spv::OpAtomicExchange: case spv::OpAtomicCompareExchange:
            case spv::OpAtomicIIncrement: case spv::OpAtomicIDecrement: case spv::OpAtomicIAdd: case spv::OpAtomicISub:
            case spv::OpAtomicSMin: case spv::OpAtomicUMin: case spv::OpAtomicSMax: case spv::OpAtomicUMax: case spv::OpAtomicAnd:
            case spv::OpAtomicOr: case spv::OpAtomicXor:
                writes = true;
                break;
            default: break;
            }
            // Its result, where it has one of its own type (all the value reader asks for). What comes before the types has
            // none; of the rest, a definition stands before its uses, and the first with an id is the one kept.
            if (n >= 3 && (op == spv::OpExtInst || op > kLastBeforeValues) && op != spv::OpDecorate && op != spv::OpMemberDecorate) m_defs.emplace(a[2], Ins{a, op, n});
        }
        if (entries != 1 || !entry) return m_why = "not one entry point", false;
        if (!position || !m_position_value) return m_why = "no store to the position", false;
        for (const u32 p : m_partial_stores) {  // a store through an access chain: that variable's values are not followed
            const auto d = m_defs.find(p);
            const auto v = d != m_defs.end() && d->second.op == spv::OpAccessChain ? m_variables.find(d->second.w[3]) : m_variables.end();
            if (v == m_variables.end() || !own(v->second)) {
                writes = writes || !lifts_own(p, 0);
                continue;
            }
            if (v->first == position) return m_why = "the position stored in parts", false;
            v->second.stored_in_part = true;
        }
        if (writes) return m_why = "it writes to memory", false;
        return true;
    }
    // Whether an address comes from StageParams::lds_address: a copy of what the stage gives that the lift writes there, for a
    // draw that has an address in it. (That draw is drawn whole: host/render.cpp, cut_draw's caller.)
    bool lifts_own(u32 id, int depth) {
        const auto d = m_defs.find(id);
        if (d == m_defs.end() || depth > 16) return false;
        const Ins& x = d->second;
        if ((x.op == spv::OpAccessChain || x.op == spv::OpConvertUToPtr) && x.n > 3) return lifts_own(x.w[3], depth + 1);
        if (x.op == spv::OpIAdd && x.n > 4) return lifts_own(x.w[3], depth + 1) || lifts_own(x.w[4], depth + 1);
        if (x.op != spv::OpLoad || x.n < 4) return false;
        const auto p = m_defs.find(x.w[3]);
        if (p == m_defs.end() || p->second.op != spv::OpAccessChain || p->second.n != 5) return false;
        const auto v = m_variables.find(p->second.w[3]);
        const auto k = m_defs.find(p->second.w[4]);
        if (v == m_variables.end() || v->second.set != 0 || v->second.binding != 0 || k == m_defs.end() || k->second.op != spv::OpConstant) return false;
        const auto o = m_offsets.find({m_types[v->second.type].b, k->second.w[3]});
        return o != m_offsets.end() && o->second == offsetof(gcn::StageParams, lds_address);
    }
    Value value(u32 id, int depth) {
        const auto m = m_memo.find(id);
        if (m != m_memo.end()) return m->second;
        if (depth > 2000) return none("too deep");
        Value v = work_out(id, depth + 1);
        return m_memo.insert_or_assign(id, std::move(v)).first->second;
    }

    Value work_out(u32 id, int depth) {
        if (const auto var = m_variables.find(id); var != m_variables.end() && var->second.type) {
            Value v;
            v.kind = Value::kPointer;
            v.variable = id;
            return v;
        }
        const auto d = m_defs.find(id);
        if (d == m_defs.end()) return none("a value without a definition");
        const u32* a = d->second.w;
        const u32 n = d->second.n;
        const auto arg = [&](u32 k) { return 3 + k < n ? value(a[3 + k], depth) : none("a missing operand"); };
        switch (d->second.op) {
        case spv::OpConstant: case spv::OpSpecConstant:  // (a specialization constant's default, 0, sends the stage to the parameters block)
            return n == 4 ? known(a[3]) : none("a wide constant");
        case spv::OpConstantTrue: case 48 /* OpSpecConstantTrue */: return known(1);
        case spv::OpConstantFalse: case 49 /* OpSpecConstantFalse */: return known(0);
        case spv::OpConstantNull: {
            const auto t = m_types.find(a[1]);
            if (t != m_types.end() && t->second.op == spv::OpTypeVector) {
                Value v;
                v.kind = Value::kComposite;
                v.parts.assign(t->second.b, known(0));
                return v;
            }
            return known(0);
        }
        case spv::OpConstantComposite: case spv::OpCompositeConstruct: {
            Value v;
            v.kind = Value::kComposite;
            for (u32 k = 3; k < n; ++k) {
                Value x = value(a[k], depth);
                if (x.kind == Value::kComposite) v.parts.insert(v.parts.end(), x.parts.begin(), x.parts.end());
                else v.parts.push_back(std::move(x));
            }
            return v;
        }
        case spv::OpCompositeExtract: {
            Value v = arg(0);
            for (u32 k = 4; k < n; ++k) {
                if (v.kind != Value::kComposite || a[k] >= v.parts.size()) return none(v.kind == Value::kNone ? v.why : "an extract of what is not known");
                Value x = v.parts[a[k]];
                v = std::move(x);
            }
            return v;
        }
        case spv::OpCompositeInsert: {
            const Value x = arg(0);
            Value v = arg(1);
            if (n != 6 || v.kind != Value::kComposite || a[5] >= v.parts.size()) return none("an insert into what is not known");
            v.parts[a[5]] = x;
            return v;
        }
        case spv::OpVectorShuffle: {
            const Value x = arg(0), y = arg(1);
            if (x.kind != Value::kComposite || y.kind != Value::kComposite) return none("a shuffle of what is not known");
            Value v;
            v.kind = Value::kComposite;
            for (u32 k = 5; k < n; ++k) {
                if (a[k] < x.parts.size()) v.parts.push_back(x.parts[a[k]]);
                else if (a[k] - x.parts.size() < y.parts.size()) v.parts.push_back(y.parts[a[k] - x.parts.size()]);
                else v.parts.push_back(none("an undefined lane"));
            }
            return v;
        }
        case spv::OpBitcast: case 83 /* OpCopyObject */: return arg(0);
        case spv::OpAccessChain: {
            Value v = arg(0);
            if (v.kind != Value::kPointer) return none(v.kind == Value::kNone ? v.why : "a pointer from a value");
            for (u32 k = 4; k < n; ++k) v.path.push_back(value(a[k], depth));
            return v;
        }
        case spv::OpLoad: return load(arg(0), depth);
        case spv::OpSelect: {
            const Value c = arg(0);
            if (c.kind == Value::kKnown) return arg(c.bits ? 1 : 2);
            return none(c.kind == Value::kNone ? c.why : "a vertex or a constant chooses");
        }
        case spv::OpIAdd: return sum(arg(0), arg(1), 1);
        case spv::OpISub: return sum(arg(0), arg(1), ~0u);
        case spv::OpIMul: {
            const Value x = whole(arg(0)), y = whole(arg(1));
            if (x.kind == Value::kKnown) return times(y, x.bits);
            if (y.kind == Value::kKnown) return times(x, y.bits);
            return none(x.kind == Value::kNone ? x.why : y.kind == Value::kNone ? y.why : "a product of two whole numbers");
        }
        case spv::OpIAddCarry: {
            Value v;
            v.kind = Value::kComposite;
            const Value x = arg(0), y = arg(1);
            v.parts.push_back(sum(x, y, 1));
            v.parts.push_back(x.kind == Value::kKnown && y.kind == Value::kKnown ? known(x.bits + y.bits < x.bits) : none("a carry"));
            return v;
        }
        case spv::OpShiftLeftLogical: {
            const Value s = arg(1);
            if (s.kind != Value::kKnown || s.bits > 31) return none("a shift by what is not known");
            return times(whole(arg(0)), 1u << s.bits);
        }
        case spv::OpShiftRightLogical: {
            const Value x = arg(0), s = arg(1);
            if (s.kind != Value::kKnown || s.bits > 31) return none("a shift by what is not known");
            if (x.kind == Value::kKnown) return known(x.bits >> s.bits);
            return bits_of(x, s.bits, 32 - s.bits, false);
        }
        case spv::OpBitFieldUExtract: case spv::OpBitFieldSExtract: {
            const Value x = arg(0), at = arg(1), count = arg(2);
            if (at.kind != Value::kKnown || count.kind != Value::kKnown || at.bits > 31 || count.bits > 32 - at.bits) return none("a bit field at what is not known");
            return bits_of(x, at.bits, count.bits, d->second.op == spv::OpBitFieldSExtract);
        }
        case spv::OpBitwiseAnd: {
            const Value x = arg(0), y = arg(1);
            if (x.kind == Value::kKnown && y.kind == Value::kKnown) return known(x.bits & y.bits);
            const Value& k = x.kind == Value::kKnown ? x : y;
            const Value& v = x.kind == Value::kKnown ? y : x;
            if (k.kind != Value::kKnown) return none("bits of two values");
            if (k.bits == ~0u) return v;
            if (!k.bits) return known(0);
            if ((k.bits & (k.bits + 1)) == 0) return bits_of(v, 0, static_cast<u32>(__builtin_popcount(k.bits)), false);
            return none("scattered bits of a value");
        }
        case spv::OpBitwiseOr: case spv::OpBitwiseXor: {
            const Value x = arg(0), y = arg(1);
            if (x.kind == Value::kKnown && y.kind == Value::kKnown) return known(d->second.op == spv::OpBitwiseOr ? x.bits | y.bits : x.bits ^ y.bits);
            if (x.kind == Value::kKnown && !x.bits) return y;
            if (y.kind == Value::kKnown && !y.bits) return x;
            return none("bits of two values");
        }
        case spv::OpFAdd: return step(one(), number(arg(0)), number(arg(1)));
        case spv::OpFSub: return step(constant(-1.0f), number(arg(1)), number(arg(0)));
        case spv::OpFNegate: return step(constant(-1.0f), number(arg(0)), zero());
        case spv::OpFMul: return product(number(arg(0)), number(arg(1)), zero());
        case spv::OpFDiv: {
            const Value x = arg(0), y = arg(1);
            if (y.kind != Value::kKnown || !(std::fabs(as_float(y.bits)) >= 1e-30f)) return none("a division");
            if (x.kind == Value::kKnown && !(x.bits & 0x7fffffff)) return x;
            const Value v = product(constant(1.0f / as_float(y.bits)), number(x), zero());
            if (v.kind == Value::kNumber) m_more_rounds.back() = 4;  // (a GPU's may be off by five times as much as its other operations)
            return v;
        }
        case spv::OpExtInst: {
            if (a[3] != m_glsl) return none("an instruction of another set");
            const auto x = [&](u32 k) { return 5 + k < n ? value(a[5 + k], depth) : none("a missing operand"); };
            if (a[4] == spv::GlslFma) return product(number(x(0)), number(x(1)), number(x(2)));
            if (a[4] == spv::GlslUMin || a[4] == spv::GlslUMax) {
                const Value p = x(0), q = x(1);
                if (p.kind == Value::kKnown && q.kind == Value::kKnown)
                    return known(a[4] == spv::GlslUMin ? (p.bits < q.bits ? p.bits : q.bits) : (p.bits > q.bits ? p.bits : q.bits));
            }
            return none("a function that is no sum of products");
        }
        case spv::OpIEqual: case spv::OpINotEqual: case spv::OpULessThan: case spv::OpULessThanEqual: case spv::OpUGreaterThan: case spv::OpUGreaterThanEqual:
        case spv::OpLogicalOr: case spv::OpLogicalAnd: case spv::OpLogicalEqual: case spv::OpLogicalNotEqual: {
            const Value x = arg(0), y = arg(1);
            if (x.kind != Value::kKnown || y.kind != Value::kKnown) return none(x.kind == Value::kNone ? x.why : y.kind == Value::kNone ? y.why : "a comparison");
            switch (d->second.op) {
            case spv::OpIEqual: case spv::OpLogicalEqual: return known(x.bits == y.bits);
            case spv::OpINotEqual: case spv::OpLogicalNotEqual: return known(x.bits != y.bits);
            case spv::OpULessThan: return known(x.bits < y.bits);
            case spv::OpULessThanEqual: return known(x.bits <= y.bits);
            case spv::OpUGreaterThan: return known(x.bits > y.bits);
            case spv::OpUGreaterThanEqual: return known(x.bits >= y.bits);
            case spv::OpLogicalOr: return known(x.bits | y.bits);
            default: return known(x.bits & y.bits);
            }
        }
        case spv::OpLogicalNot: {
            const Value x = arg(0);
            return x.kind == Value::kKnown ? known(!x.bits) : none(x.kind == Value::kNone ? x.why : "a comparison");
        }
        case spv::OpConvertUToF: case spv::OpConvertSToF: {
            const Value x = arg(0);
            if (x.kind == Value::kKnown)
                return known(as_bits(d->second.op == spv::OpConvertUToF ? static_cast<float>(x.bits) : static_cast<float>(static_cast<std::int32_t>(x.bits))));
            return none(x.kind == Value::kNone ? x.why : "a whole number made a float");
        }
        case spv::OpPhi: return none("a branch chooses");
        case spv::OpFunctionCall: return none("a read by address");
        default: return none("another operation");
        }
    }

    // What a load through `p` gives.
    Value load(const Value& p, int depth) {
        if (p.kind != Value::kPointer) return none(p.kind == Value::kNone ? p.why : "a load through a value");
        const Variable& var = m_variables[p.variable];
        if (var.storage == 1 /* Input */) {
            if (var.builtin == 43 /* InstanceIndex */ && p.path.empty()) {
                Value v;
                v.kind = Value::kWhole;
                v.instance_step = 1;
                return v;
            }
            if (var.builtin != ~0u) return none("the vertex's number");
            if (var.location == ~0u || var.location > 31 || p.path.size() > 1) return none("an input without a location");
            const auto pt = m_types.find(var.type);
            const auto t = pt == m_types.end() ? m_types.end() : m_types.find(pt->second.b);
            if (t == m_types.end()) return none("an input of an unknown type");
            const u32 lanes = t->second.op == spv::OpTypeVector ? t->second.b : 1;
            Value v;
            v.kind = Value::kComposite;
            for (u32 k = 0; k < lanes; ++k) {
                Value f;
                f.kind = Value::kField;
                f.location = static_cast<std::uint8_t>(var.location);
                f.dword = static_cast<std::uint8_t>(k);
                f.width = 32;
                v.parts.push_back(f);
            }
            if (lanes == 1) return v.parts[0];
            if (p.path.empty()) return v;
            const Value& at = p.path[0];
            return at.kind == Value::kKnown && at.bits < lanes ? v.parts[at.bits] : none("a lane of an input that is not known");
        }
        if (var.storage == 7 /* Function */ || var.storage == 6 /* Private */) {
            if (var.stored.size() != 1 || var.stored_in_part || !p.path.empty()) return none("a variable written more than once");
            return value(var.stored[0], depth);
        }
        if (var.storage != 2 /* Uniform */ && var.storage != 12 /* StorageBuffer */) return none("a load by address");
        if (var.set == 0 && var.binding == 0) return parameter(p, var);
        std::size_t k = 0;
        while (k < m_bindings.size() && m_bindings[k] != var.binding) ++k;
        if (k >= m_bindings.size() || k > 31) return none("a buffer that is not one of the stage's");
        // A uniform block of uvec4s (member, vector, lane) or a storage buffer of dwords (member, dword).
        if (p.path.size() < 2 || p.path[0].kind != Value::kKnown || p.path[0].bits != 0) return none("a buffer of another layout");
        Value at = p.path[1];
        if (var.storage == 2) {
            if (p.path.size() != 3 || at.kind != Value::kKnown || p.path[2].kind != Value::kKnown || p.path[2].bits > 3) return none("a block read by an index");
            at = known(at.bits * 4 + p.path[2].bits);
        } else if (p.path.size() != 2) {
            return none("a buffer of another layout");
        }
        at = whole(at);
        if (at.kind == Value::kNone) return at;
        Value v;
        v.kind = Value::kWhole;
        v.raw = true;
        v.buffer = static_cast<u32>(k);
        if (at.kind == Value::kKnown || (!at.part_step && at.of.empty())) {
            v.at = at.bits;
            v.instance_step = at.instance_step;
            return v;
        }
        // At a place the draw's constants or the part decide: only ever a float.
        if (at.of.size() > 2) return none("a place of three numbers");
        Recipe::Load l{v.buffer, at.bits, at.part_step, at.instance_step, -1, -1, 0, 0};
        if (!at.of.empty()) l.a = static_cast<std::int32_t>(at.of[0].first), l.a_step = at.of[0].second;
        if (at.of.size() > 1) l.b = static_cast<std::int32_t>(at.of[1].first), l.b_step = at.of[1].second;
        return reg(loaded(l));
    }
    // A word of the parameters block: what decides the shape is known, and the buffers are given from their own first dword.
    Value parameter(const Value& p, const Variable& var) {
        const auto pt = m_types.find(var.type);
        if (pt == m_types.end() || p.path.empty()) return none("the parameters read whole");
        u32 offset = 0;
        for (std::size_t k = 0; k < p.path.size(); ++k) {
            if (p.path[k].kind != Value::kKnown) return none("a parameter by an index");
            if (k == 0) {
                const auto o = m_offsets.find({pt->second.b, p.path[0].bits});
                if (o == m_offsets.end()) return none("a parameter of another layout");
                offset = o->second;
            } else {
                offset += p.path[k].bits * (k == 1 && p.path.size() == 3 ? 16 : 4);
            }
        }
        const auto in = [&](std::size_t first) { return offset >= first && offset < first + 64; };
        if (offset % 4) return none("a parameter of another layout");
        if (in(offsetof(gcn::StageParams, cb_bias_dw))) return known(0);
        if (in(offsetof(gcn::StageParams, cb_stride))) {
            const u32 k = (offset - static_cast<u32>(offsetof(gcn::StageParams, cb_stride))) / 4;
            m_out.strides_read |= 1u << k;
            return known(m_shape.cb_stride[k]);
        }
        if (in(offsetof(gcn::StageParams, cb_w3))) {
            const u32 k = (offset - static_cast<u32>(offsetof(gcn::StageParams, cb_w3))) / 4;
            m_out.w3_read |= 1u << k;
            return known(m_shape.cb_w3[k]);
        }
        if (in(offsetof(gcn::StageParams, vertex_formats))) {
            const u32 k = (offset - static_cast<u32>(offsetof(gcn::StageParams, vertex_formats))) / 4;
            m_out.formats_read |= 1u << k;
            return known(m_shape.vertex_formats[k]);
        }
        return none("another parameter");
    }

    static Value bits_of(const Value& x, u32 at, u32 count, bool sign) {
        if (x.kind == Value::kNone) return x;
        if (!count) return known(0);
        if (x.kind == Value::kKnown) {
            const u32 up = x.bits << (32 - at - count);
            return known(sign ? static_cast<u32>(static_cast<std::int32_t>(up) >> (32 - count)) : up >> (32 - count));
        }
        if (at == 0 && count == 32) return x;
        if (x.kind != Value::kField || x.sign) return none("bits of a number that is worked out");
        if (at >= x.width) return known(0);
        Value v = x;
        v.shift = static_cast<std::uint8_t>(x.shift + at);
        v.sign = sign && at + count <= x.width;  // (past the field's top the bits are zero, the sign too)
        v.width = static_cast<std::uint8_t>(at + count < x.width ? count : x.width - at);
        return v;
    }

    // A value as a whole number: a sum the recipe can work out for a draw, a part and an instance.
    Value whole(const Value& x) {
        if (x.kind == Value::kKnown || x.kind == Value::kNone) return x;
        if (x.kind == Value::kField) {
            if (x.sign) return none("a signed value of the vertex's as a place");
            if (m_out.part >= 0 && (m_out.part != x.location || m_out.part_dword != x.dword || m_out.part_shift != x.shift || m_out.part_bits != x.width))
                return none("two parts in one vertex");
            m_out.part = x.location;
            m_out.part_dword = x.dword;
            m_out.part_shift = x.shift;
            m_out.part_bits = x.width;
            Value v;
            v.kind = Value::kWhole;
            v.part_step = 1;
            return v;
        }
        if (x.kind != Value::kWhole) return none("a float as a whole number");
        if (!x.raw) return x;
        Value v;
        v.kind = Value::kWhole;
        std::size_t k = 0;
        while (k < m_out.wholes.size() &&
               (m_out.wholes[k].buffer != x.buffer || m_out.wholes[k].at != x.at || m_out.wholes[k].instance_step != x.instance_step))
            ++k;
        if (k == m_out.wholes.size()) m_out.wholes.push_back({x.buffer, x.at, x.instance_step});
        v.of.push_back({static_cast<u32>(k), 1});
        return v;
    }
    Value sum(const Value& a, const Value& b, u32 b_times) {
        const Value x = whole(a), y = times(whole(b), b_times);
        if (x.kind == Value::kNone) return x;
        if (y.kind == Value::kNone) return y;
        if (x.kind == Value::kKnown && y.kind == Value::kKnown) return known(x.bits + y.bits);
        Value v = x.kind == Value::kKnown ? y : x;
        const Value& o = x.kind == Value::kKnown ? x : y;
        v.bits += o.bits;
        if (o.kind == Value::kKnown) return v;
        v.part_step += o.part_step;
        v.instance_step += o.instance_step;
        for (const auto& [w, f] : o.of) {
            bool met = false;
            for (auto& t : v.of)
                if (t.first == w) t.second += f, met = true;
            if (!met) v.of.push_back({w, f});
        }
        return v;
    }
    static Value times(const Value& x, u32 by) {
        if (x.kind == Value::kNone) return x;
        if (x.kind == Value::kKnown) return known(x.bits * by);
        if (x.kind != Value::kWhole || x.raw) return none("a product of what is no whole number");
        Value v = x;
        v.bits *= by;
        v.part_step *= by;
        v.instance_step *= by;
        for (auto& t : v.of) t.second *= by;
        return v;
    }

    // A value as a float: a register.
    Value number(const Value& x) {
        switch (x.kind) {
        case Value::kNone: case Value::kNumber: return x;
        case Value::kKnown: return constant(as_float(x.bits));
        case Value::kField:
            if (x.shift || x.width != 32 || x.dword > 2) return none("the vertex's place is not three floats");
            if (m_out.position >= 0 && m_out.position != x.location) return none("two attributes in the position");
            m_out.position = x.location;
            return reg(static_cast<std::uint16_t>(Recipe::kX + x.dword));
        case Value::kWhole:
            if (x.raw) return reg(loaded({x.buffer, x.at, 0, x.instance_step, -1, -1, 0, 0}));
            return none("a whole number's bits as a float");
        default: return none("several values where one is asked for");
        }
    }
    Value zero() const { return reg(Recipe::kZero); }
    Value one() const { return reg(Recipe::kOne); }
    bool affine(std::uint16_t r) const {
        return r < Recipe::kFirstFree ? r >= Recipe::kX : m_slots[r - Recipe::kFirstFree].affine;
    }
    std::uint16_t slot(Slot::Kind kind, std::size_t index, bool is_affine) {
        m_slots.push_back({kind, static_cast<u32>(index), is_affine});
        m_registers = Recipe::kFirstFree + static_cast<u32>(m_slots.size());
        return static_cast<std::uint16_t>(m_registers - 1);
    }
    Value constant(float f) {
        if (as_bits(f) == 0) return zero();
        if (f == 1.0f) return one();
        for (std::size_t k = 0; k < m_slots.size(); ++k)
            if (m_slots[k].kind == Slot::kConstant && as_bits(m_out.constants[m_slots[k].index].value) == as_bits(f))
                return reg(static_cast<std::uint16_t>(Recipe::kFirstFree + k));
        m_out.constants.push_back({f});
        return reg(slot(Slot::kConstant, m_out.constants.size() - 1, false));
    }
    std::uint16_t loaded(const Recipe::Load& l) {
        for (std::size_t k = 0; k < m_slots.size(); ++k) {
            if (m_slots[k].kind != Slot::kLoad) continue;
            const Recipe::Load& o = m_out.loads[m_slots[k].index];
            if (o.buffer == l.buffer && o.at == l.at && o.part_step == l.part_step && o.instance_step == l.instance_step && o.a == l.a && o.b == l.b &&
                o.a_step == l.a_step && o.b_step == l.b_step)
                return static_cast<std::uint16_t>(Recipe::kFirstFree + k);
        }
        m_out.loads.push_back(l);
        return slot(Slot::kLoad, m_out.loads.size() - 1, false);
    }
    // k x a + c, with k a number of the draw's.
    Value step(const Value& k, const Value& a, const Value& c) {
        for (const Value* v : {&k, &a, &c})
            if (v->kind != Value::kNumber) return *v;
        if (m_slots.size() > Recipe::kMostRegisters) return none("too long");
        m_out.steps.push_back({0, k.reg, a.reg, c.reg});
        m_more_rounds.push_back(0);
        const std::uint16_t r = slot(Slot::kStep, m_out.steps.size() - 1, affine(a.reg) || affine(c.reg));
        m_out.steps.back().dst = r;
        return reg(r);
    }
    Value product(const Value& a, const Value& b, const Value& c) {
        for (const Value* v : {&a, &b, &c})
            if (v->kind != Value::kNumber) return *v;
        if (!affine(a.reg)) return step(a, b, c);
        if (!affine(b.reg)) return step(b, a, c);
        return none("the vertex times the vertex");
    }

    const std::vector<u32>& m_words;
    const std::vector<u32>& m_bindings;
    const Shape& m_shape;
    Recipe& m_out;
    const char* m_why = "";
    u32 m_glsl = 0, m_position_value = 0, m_registers = Recipe::kFirstFree;
    std::unordered_map<u32, Ins> m_defs;
    std::unordered_map<u32, Variable> m_variables;
    std::unordered_map<u32, Type> m_types;
    std::map<std::pair<u32, u32>, u32> m_offsets;
    std::vector<u32> m_partial_stores;
    std::vector<unsigned> m_more_rounds;  // of each step, beside its own two
    std::unordered_map<u32, Value> m_memo;
    std::vector<Slot> m_slots;
};

F4 magnitude(F4 v) {
    typedef std::int32_t I4 __attribute__((vector_size(16)));
    const I4 all = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
    return reinterpret_cast<F4>(reinterpret_cast<I4>(v) & all);
}

}  // namespace

bool read(const std::vector<std::uint32_t>& spirv, const std::vector<std::uint32_t>& bindings, const Shape& shape, Recipe& out, std::string* why) {
    return Reader(spirv, bindings, shape, out).run(why);
}

bool evaluate(const Recipe& r, const Buffer* buffers, std::uint32_t part, std::uint32_t instance, Matrix& out) {
    F4 at[Recipe::kMostRegisters], sum[Recipe::kMostRegisters];
    at[0] = sum[0] = F4{0, 0, 0, 0};
    at[1] = sum[1] = F4{0, 0, 0, 1};
    at[2] = sum[2] = F4{1, 0, 0, 0};
    at[3] = sum[3] = F4{0, 1, 0, 0};
    at[4] = sum[4] = F4{0, 0, 1, 0};
    std::uint32_t n = Recipe::kFirstFree;
    for (const Recipe::Constant& c : r.constants) {
        at[n] = F4{0, 0, 0, c.value};
        sum[n++] = F4{0, 0, 0, std::fabs(c.value)};
    }
    std::uint32_t whole[8];
    if (r.wholes.size() > 8) return false;
    for (std::size_t k = 0; k < r.wholes.size(); ++k) {
        const Buffer& b = buffers[r.wholes[k].buffer];
        const std::uint32_t place = r.wholes[k].at + r.wholes[k].instance_step * instance;
        if (place >= b.dwords) return false;
        std::memcpy(&whole[k], static_cast<const std::uint32_t*>(b.bytes) + place, 4);
    }
    for (const Recipe::Load& l : r.loads) {
        const Buffer& b = buffers[l.buffer];
        std::uint32_t place = l.at + l.part_step * part + l.instance_step * instance;
        if (l.a >= 0) place += whole[l.a] * l.a_step;
        if (l.b >= 0) place += whole[l.b] * l.b_step;
        if (place >= b.dwords) return false;
        float f;
        std::memcpy(&f, static_cast<const std::uint32_t*>(b.bytes) + place, 4);
        at[n] = F4{0, 0, 0, f};
        sum[n++] = F4{0, 0, 0, std::fabs(f)};
    }
    for (const Recipe::Step& s : r.steps) {
        const float k = at[s.k][3], m = sum[s.k][3];
        at[n] = F4{k, k, k, k} * at[s.a] + at[s.c];
        sum[n++] = F4{m, m, m, m} * sum[s.a] + sum[s.c];
    }
    bool finite = true;
    for (int c = 0; c < 4; ++c) {
        const F4 a = at[r.out[c]], s = sum[r.out[c]];
        for (int k = 0; k < 4; ++k) {
            out.at[c][k] = a[k];
            out.sum[c][k] = s[k];
            finite = finite && s[k] <= 1e30f;  // (|a| is no larger, and a NaN fails it)
        }
    }
    return finite;
}

bool planes(const Matrix& m, const float reach[3], Planes& out) {
    bool finite = true;
    float n[4][4];  // by side: before x, y, z, and the rest with the slack in it
    constexpr float kWide = 1.0f + kEdge;
    for (int side = 0; side < 4; ++side) {
        const int axis = side / 2;
        const float sign = side % 2 ? -1.0f : 1.0f;  // w + x, w - x, w + y, w - y (w made wider): below 0, past that side
        float slack = kWide * m.sum[3][3] + m.sum[axis][3];
        for (int k = 0; k < 3; ++k) {
            n[side][k] = kWide * m.at[3][k] + sign * m.at[axis][k];
            slack += (kWide * m.sum[3][k] + m.sum[axis][k]) * reach[k];
        }
        n[side][3] = kWide * m.at[3][3] + sign * m.at[axis][3] + slack * kSlack + 1e-30f;
        finite = finite && slack <= 1e30f;
    }
    out.nx = F4{n[0][0], n[1][0], n[2][0], n[3][0]};
    out.ny = F4{n[0][1], n[1][1], n[2][1], n[3][1]};
    out.nz = F4{n[0][2], n[1][2], n[2][2], n[3][2]};
    out.d = F4{n[0][3], n[1][3], n[2][3], n[3][3]};
    out.ax = magnitude(out.nx);
    out.ay = magnitude(out.ny);
    out.az = magnitude(out.nz);
    return finite;
}

}  // namespace vertex_affine
