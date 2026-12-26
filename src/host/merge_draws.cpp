// Two draws over the whole screen made one: the second's pixel shader given the first's colour, or the first's given the
// second's alpha (host/merge_draws.h).
#include "host/merge_draws.h"

#include "gcn/spirv.h"

#include <algorithm>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace merge_draws {
namespace {

using u32 = std::uint32_t;

enum : u32 {
    kOpLine = 8,
    kOpVectorExtractDynamic = 77,
    kOpVectorInsertDynamic = 78,
    kOpCopyObject = 83,
    kOpTranspose = 84,
    kOpSpecConstantOp = 52,
    kOpImage = 100,
    kOpInBoundsAccessChain = 66,
    kOpNoLine = 317,
    kOpModuleProcessed = 330,
    kOpExecutionModeId = 331,
    kExDepthReplacing = 12,
    kFormatUnknown = 0,
    kVersion14 = 0x00010400u,
};

struct Ins {
    std::size_t at;
    u32 op, n;
};

std::vector<u32> mk(u32 op, std::initializer_list<u32> operands) {
    std::vector<u32> w;
    w.reserve(operands.size() + 1);
    w.push_back(static_cast<u32>(operands.size() + 1) << 16 | op);
    w.insert(w.end(), operands.begin(), operands.end());
    return w;
}
void add(std::vector<u32>& to, const std::vector<u32>& i) { to.insert(to.end(), i.begin(), i.end()); }

std::string text(const u32* a, std::size_t from, std::size_t end) {
    std::string s;
    for (std::size_t k = from; k < end; ++k) {
        for (int b = 0; b < 4; ++b) {
            const char c = static_cast<char>((a[k] >> (8 * b)) & 0xff);
            if (!c) return s;
            s += c;
        }
    }
    return s;
}
std::size_t text_words(const u32* a, std::size_t from, std::size_t end) {  // a literal string's words, its terminator's included
    for (std::size_t k = from; k < end; ++k) {
        for (int b = 0; b < 4; ++b) {
            if (!((a[k] >> (8 * b)) & 0xff)) return k - from + 1;
        }
    }
    return end - from;
}

bool annotation(u32 op) { return op == spv::OpDecorate || op == spv::OpMemberDecorate || (op >= 73 && op <= 75) || op == 332 || op == 5632 || op == 5633; }
bool preamble(u32 op) {
    return op == spv::OpCapability || op == spv::OpExtension || op == spv::OpExtInstImport || op == spv::OpMemoryModel || op == spv::OpEntryPoint ||
           op == spv::OpExecutionMode || op == kOpExecutionModeId || (op >= 2 && op <= 7) || op == kOpModuleProcessed || annotation(op);
}

// The ids an instruction of the function's body reads, its result and result type apart. False: one this does not know,
// or one that does more than give a value (a store other than OpStore, an atomic, a discard).
bool reads(const u32* a, u32 op, u32 n, std::vector<u32>& ids) {
    ids.clear();
    const auto from = [&](u32 first, u32 end) {
        for (u32 k = first; k < end && k < n; ++k) ids.push_back(a[k]);
    };
    // An image operation's operands past the coordinates: a mask, then ids.
    const auto image = [&](u32 mask_at) {
        from(3, mask_at);
        from(mask_at + 1, n);
    };
    switch (op) {
    case spv::OpUndef:
    case spv::OpVariable: return true;
    case spv::OpExtInst: from(5, n); return true;  // (the set and the instruction's number are not values)
    case spv::OpLoad: from(3, 4); return true;     // (what follows says how the memory is read)
    case spv::OpStore: from(1, 3); return true;
    case spv::OpAccessChain:
    case kOpInBoundsAccessChain:
    case spv::OpCompositeConstruct:
    case kOpVectorExtractDynamic:
    case kOpVectorInsertDynamic:
    case kOpCopyObject:
    case kOpTranspose:
    case spv::OpSampledImage:
    case kOpImage:
    case spv::OpImageQuerySizeLod:
    case spv::OpImageQuerySize:
    case spv::OpImageQueryLod:
    case spv::OpImageQueryLevels: from(3, n); return true;
    case spv::OpCompositeExtract:
    case spv::OpArrayLength: from(3, 4); return true;
    case spv::OpCompositeInsert:
    case spv::OpVectorShuffle: from(3, 5); return true;
    case spv::OpImageSampleImplicitLod:
    case spv::OpImageSampleExplicitLod:
    case spv::OpImageFetch: image(5); return true;
    case spv::OpImageSampleDrefImplicitLod:
    case spv::OpImageSampleDrefExplicitLod:
    case spv::OpImageGather:
    case spv::OpImageDrefGather: image(6); return true;
    case spv::OpPhi:
        for (u32 k = 3; k < n; k += 2) ids.push_back(a[k]);
        return true;
    default: break;
    }
    // Conversions, arithmetic, comparisons, bit operations, derivatives: every operand an id.
    const bool plain = (op >= 109 && op <= 124) || (op >= 126 && op <= 152) || (op >= 154 && op <= 191) || (op >= 194 && op <= 205) || (op >= 207 && op <= 215);
    if (plain) from(3, n);
    return plain;
}

// A fragment stage as the rewrites below need it: what it declares, and that it writes its one output, a vec4 at location 0,
// once on every path.
struct Fragment {
    const std::vector<u32>& w;
    std::vector<Ins> ins;
    u32 glsl = 0, t_f32 = 0, t_f16 = 0, t_i32 = 0, t_u32 = 0, t_bool = 0;
    bool float16 = false, toward_zero16 = false, denorms16 = false;  // 16-bit floats, converted to toward zero, small ones kept
    std::size_t entry_ins = 0, first_fn = 0, last_annot = 0, first_global = 0, last_import = 0, memory_model = 0;  // (ins.size(): none)
    std::map<u32, std::pair<u32, u32>> vec, ptr;            // vector: component, count; pointer: storage class, pointee
    std::map<u32, u32> builtin, location, in_set, in_binding, spec_id;
    std::set<u32> flat;                                     // not worked out across the triangle as the others are
    std::set<u32> plain_image;                              // OpTypeImage: 2D, float, one layer, one sample, sampled
    std::map<u32, std::pair<u32, u32>> var;                 // variable: storage class, pointee
    std::map<u32, u32> type_of;                             // a constant's or a value's type
    std::vector<u32> outputs, inputs, interface;
    std::map<u32, std::size_t> def;                         // a value of the body's: its instruction
    std::map<u32, u32> root;                                // a pointer's variable
    u32 v4f = 0;
    std::size_t store_at = 0;                               // the store of its output

    explicit Fragment(const std::vector<u32>& words) : w(words) {}
    std::string read();  // empty, or what of it is not so
    bool is_v4f(u32 type) const {
        const auto v = vec.find(type);
        return v != vec.end() && v->second.first == t_f32 && v->second.second == 4;
    }
    u32 vector_of(u32 component, u32 count) const {  // 0: it declares none
        for (const auto& [id, v] : vec) {
            if (v.first == component && v.second == count) return id;
        }
        return 0;
    }
    u32 pointer_to(u32 storage, u32 type) const {
        for (const auto& [id, p] : ptr) {
            if (p.first == storage && p.second == type) return id;
        }
        return 0;
    }
    std::pair<u32, u32> kind_of(u32 id) const {  // a value's component type and how many it has of it
        const auto type = type_of.find(id);
        if (type == type_of.end()) return {0, 1};
        const auto v = vec.find(type->second);
        return v == vec.end() ? std::pair<u32, u32>{type->second, 1} : v->second;
    }
    // A component of a value, followed to what it is: to the scalar where a vector is put together, and through a conversion
    // to halves and back (gcn/half.h native_half_rtz), which takes each component by itself.
    struct Component {
        u32 id = 0, at = 0;   // a scalar, or a vector and the component of it
        bool halved = false;  // made a 16-bit float on the way
    };
    std::string component(u32 id, u32 at, Component& c) const;  // empty, or what of it is not known
    u32 loaded_from(u32 id) const {                             // the variable a value is loaded from (0: it is no such value)
        const auto d = def.find(id);
        if (d == def.end() || ins[d->second].op != spv::OpLoad) return 0;
        const auto r = root.find(w[ins[d->second].at + 3]);
        return r == root.end() ? 0 : r->second;
    }
    // The sampler `image` is sampled through, where there is one and it samples nothing else (0: not so). `both`: the type of
    // the two together.
    u32 own_sampler(u32 image, u32& both) const {
        u32 own = 0;
        for (const bool others : {false, true}) {
            for (const Ins& x : ins) {
                if (x.op != spv::OpSampledImage || x.n != 5) continue;
                const u32* a = &w[x.at];
                const u32 sampler = loaded_from(a[4]);
                if ((loaded_from(a[3]) == image) == others) continue;
                if (others ? sampler == own || !sampler : own && sampler != own) return 0;
                if (!others) own = sampler, both = a[1];
            }
            if (!own) return 0;
        }
        return own;
    }
    bool texel_or_constant(u32 id) const {                      // nothing the shader works out
        const auto d = def.find(id);
        return d == def.end() || (ins[d->second].op >= spv::OpImageSampleImplicitLod && ins[d->second].op <= spv::OpImageRead);
    }
};

std::string Fragment::read() {
    const auto fail = [](const std::string& why) { return why; };
    if (w.size() < 5 || w[0] != 0x07230203u) return fail("not a SPIR-V module");
    for (std::size_t i = 5; i < w.size();) {
        const u32 n = w[i] >> 16;
        if (!n || i + n > w.size()) return fail("a malformed instruction");
        ins.push_back({i, w[i] & 0xffff, n});
        i += n;
    }
    // What the module declares.
    u32 entries = 0, model = ~0u, entry = 0, functions = 0;
    first_fn = last_annot = first_global = last_import = memory_model = ins.size();
    for (std::size_t k = 0; k < ins.size(); ++k) {
        const Ins& x = ins[k];
        const u32* a = &w[x.at];
        if (x.op == spv::OpFunction) ++functions;
        if (x.op == spv::OpFunction && first_fn == ins.size()) first_fn = k;
        if (first_fn != ins.size()) continue;
        if (annotation(x.op)) last_annot = k;
        if (!preamble(x.op) && x.op != kOpLine && x.op != kOpNoLine && first_global == ins.size()) first_global = k;
        switch (x.op) {
        case spv::OpCapability: float16 = float16 || (x.n > 1 && a[1] == spv::CapFloat16); break;
        case spv::OpEntryPoint: {
            if (x.n < 4) return fail("a malformed entry point");
            ++entries;
            model = a[1];
            entry = a[2];
            entry_ins = k;
            const std::size_t name = text_words(a, 3, x.n);
            interface.assign(a + 3 + name, a + x.n);
            break;
        }
        case spv::OpExecutionMode:
            if (x.n >= 3 && a[2] == kExDepthReplacing) return fail("it writes a depth");
            toward_zero16 = toward_zero16 || (x.n >= 4 && a[2] == spv::ExRoundingModeRTZ && a[3] == 16);
            denorms16 = denorms16 || (x.n >= 4 && a[2] == spv::ExDenormPreserve && a[3] == 16);
            break;
        case spv::OpExtInstImport:
            last_import = k;
            if (x.n > 2 && text(a, 2, x.n) == "GLSL.std.450") glsl = a[1];
            break;
        case spv::OpMemoryModel: memory_model = k; break;
        case spv::OpDecorate:
            if (x.n == 3 && (a[2] == spv::DecFlat || a[2] == spv::DecNoPerspective || a[2] == spv::DecCentroid)) flat.insert(a[1]);
            if (x.n < 4) break;
            if (a[2] == spv::DecBuiltIn) builtin[a[1]] = a[3];
            if (a[2] == spv::DecLocation) location[a[1]] = a[3];
            if (a[2] == spv::DecDescriptorSet) in_set[a[1]] = a[3];
            if (a[2] == spv::DecBinding) in_binding[a[1]] = a[3];
            if (a[2] == spv::DecSpecId) spec_id[a[1]] = a[3];
            break;
        case spv::OpTypeBool: t_bool = a[1]; break;
        case spv::OpTypeFloat:
            if (x.n >= 3 && a[2] == 32) t_f32 = a[1];
            if (x.n >= 3 && a[2] == 16) t_f16 = a[1];
            break;
        case spv::OpTypeInt:
            if (x.n >= 4 && a[2] == 32) (a[3] ? t_i32 : t_u32) = a[1];
            break;
        case spv::OpTypeVector:
            if (x.n >= 4) vec[a[1]] = {a[2], a[3]};
            break;
        case spv::OpTypePointer:
            if (x.n >= 4) ptr[a[1]] = {a[2], a[3]};
            break;
        case spv::OpTypeImage:
            // (sampled type, Dim, depth, arrayed, multisampled, sampled)
            if (x.n >= 9 && a[2] == t_f32 && a[3] == spv::Dim2D && a[5] == 0 && a[6] == 0 && a[7] == 1) plain_image.insert(a[1]);
            break;
        case spv::OpVariable: {
            if (x.n < 4) return fail("a malformed variable");
            const auto p = ptr.find(a[1]);
            if (p == ptr.end()) return fail("a variable of no pointer type");
            var[a[2]] = p->second;
            if (a[3] == spv::ScOutput) outputs.push_back(a[2]);
            if (a[3] == spv::ScInput) inputs.push_back(a[2]);
            break;
        }
        default:
            if ((x.op == spv::OpUndef || (x.op >= spv::OpConstantTrue && x.op <= kOpSpecConstantOp)) && x.n >= 3) type_of[a[2]] = a[1];
            break;
        }
    }
    if (entries != 1) return fail("not one entry point");
    if (model != spv::EmFragment) return fail("not a fragment stage");
    if (functions != 1 || w[ins[first_fn].at + 2] != entry) return fail("not one function");
    if (memory_model == ins.size() || first_global == ins.size() || !t_f32) return fail("no 32-bit float type");
    if (outputs.size() != 1) return fail("not one output");
    const u32 out_var = outputs[0];
    if (builtin.count(out_var) || !location.count(out_var) || location[out_var] != 0 || !is_v4f(var[out_var].second)) return fail("its output is not a vec4 at location 0");
    v4f = var[out_var].second;

    // The body: each value's definition, the one store of the output, in the block of the one return.
    for (const auto& [id, v] : var) root[id] = id;
    store_at = ins.size();
    std::size_t store_block = 0, return_at = ins.size(), return_block = 0, block = 0;
    std::vector<u32> ids;
    for (std::size_t k = first_fn + 1; k < ins.size(); ++k) {
        const Ins& x = ins[k];
        const u32* a = &w[x.at];
        switch (x.op) {
        case spv::OpLabel: block = k; continue;
        case spv::OpReturn:
            if (return_at != ins.size()) return fail("more than one return");
            return_at = k, return_block = block;
            continue;
        case spv::OpFunctionEnd: case kOpLine: case kOpNoLine: case spv::OpNop: case spv::OpSelectionMerge: case spv::OpLoopMerge: case spv::OpBranch:
        case spv::OpBranchConditional: case spv::OpSwitch: case spv::OpUnreachable: continue;
        case spv::OpKill: case spv::OpDemoteToHelperInvocation: case 4416: return fail("it may leave a pixel out");
        default: break;
        }
        if (!reads(a, x.op, x.n, ids)) return fail("an instruction it does not know (" + std::to_string(x.op) + ")");
        if (x.op == spv::OpStore) {
            if (x.n < 3) return fail("a malformed store");
            const auto r = root.find(a[1]);
            if (r == root.end()) return fail("a store through an unknown pointer");
            if (r->second == out_var) {
                if (a[1] != out_var || store_at != ins.size()) return fail("its output is written in parts or more than once");
                store_at = k, store_block = block;
            } else if (var[r->second].first != spv::ScFunction && var[r->second].first != spv::ScPrivate) {
                return fail("it writes memory");
            }
            continue;
        }
        if (x.n < 3) return fail("a malformed instruction");
        def[a[2]] = k;
        type_of[a[2]] = a[1];
        if (x.op == spv::OpVariable) {
            const auto p = ptr.find(a[1]);
            if (p == ptr.end()) return fail("a variable of no pointer type");
            var[a[2]] = p->second;
            root[a[2]] = a[2];
        } else if (x.op == spv::OpAccessChain || x.op == kOpInBoundsAccessChain) {
            if (const auto r = root.find(a[3]); r != root.end()) root[a[2]] = r->second;
        } else if (x.op == spv::OpLoad) {
            const auto r = root.find(a[3]);
            if (r == root.end()) return fail("a load through an unknown pointer");
            if (r->second == out_var) return fail("its output is read back");
        }
    }
    if (store_at == ins.size() || return_at == ins.size() || store_block != return_block || store_at > return_at) return fail("its output is not written on every path");
    return std::string();
}

std::string Fragment::component(u32 id, u32 at, Component& c) const {
    c = {id, at, false};
    for (int step = 0; step < 32; ++step) {
        const auto d = def.find(c.id);
        if (d == def.end()) break;  // a constant
        const Ins& x = ins[d->second];
        const u32* a = &w[x.at];
        const bool scalar = kind_of(c.id).second == 1;
        if (x.op == spv::OpFConvert) {
            c.halved = c.halved || (t_f16 && kind_of(c.id).first == t_f16);
            c.id = a[3];
        } else if (scalar && x.op == spv::OpCompositeExtract && x.n == 5 && kind_of(a[3]).second > 1) {
            c.id = a[3], c.at = a[4];
        } else if (scalar) {
            break;  // what the shader works out
        } else if (x.op == spv::OpCompositeConstruct) {
            u32 k = 3, left = c.at;
            for (; k < x.n && left >= kind_of(a[k]).second; ++k) left -= kind_of(a[k]).second;
            if (k == x.n) return "its alpha is put together in a way it does not know";
            c.id = a[k], c.at = left;
        } else if (x.op == spv::OpCompositeInsert && x.n == 6) {
            c.id = a[5] == c.at ? a[3] : a[4];
        } else if (x.op == spv::OpVectorShuffle && x.n > 5 + c.at) {
            const u32 from = a[5 + c.at], first = kind_of(a[3]).second;
            if (from >= first + kind_of(a[4]).second) return "its alpha is no value";  // (a component left undefined)
            c.id = from < first ? a[3] : a[4];
            c.at = from < first ? from : from - first;
        } else {
            break;  // the whole of it, then
        }
    }
    return std::string();
}

// What goes into a stage: declarations, and values worked out ahead of the store of its output, which then stores another.
struct Addition {
    Fragment& f;
    u32 bound, digits = 0;
    std::vector<u32> globals, imports, decorations, interface, body;

    explicit Addition(Fragment& fragment) : f(fragment), bound(fragment.w[3]) {}
    u32 global(u32 op, std::initializer_list<u32> operands) {  // a type: its id is the first operand
        const u32 id = bound++;
        std::vector<u32> i = mk(op, operands);
        i.insert(i.begin() + 1, id);
        i[0] += 1u << 16;
        add(globals, i);
        return id;
    }
    u32 constant(u32 type, u32 word) {
        const u32 id = bound++;
        add(globals, mk(spv::OpConstant, {type, id, word}));
        return id;
    }
    u32 value(u32 op, u32 type, std::initializer_list<u32> operands) {
        const u32 id = bound++;
        body.push_back(static_cast<u32>(operands.size() + 3) << 16 | op);
        body.push_back(type);
        body.push_back(id);
        body.insert(body.end(), operands.begin(), operands.end());
        return id;
    }
    u32 variable(u32 storage, u32 pointer) {
        const u32 id = bound++;
        add(globals, mk(spv::OpVariable, {pointer, id, storage}));
        return id;
    }
    u32 i32() { return f.t_i32 ? f.t_i32 : f.t_i32 = global(spv::OpTypeInt, {32, 1}); }
    u32 u32_() { return f.t_u32 ? f.t_u32 : f.t_u32 = global(spv::OpTypeInt, {32, 0}); }
    u32 boolean() { return f.t_bool ? f.t_bool : f.t_bool = global(spv::OpTypeBool, {}); }
    u32 f16() { return f.t_f16 ? f.t_f16 : f.t_f16 = global(spv::OpTypeFloat, {16}); }
    u32 vector(u32 component, u32 count) {
        if (const u32 id = f.vector_of(component, count)) return id;
        const u32 id = global(spv::OpTypeVector, {component, count});
        f.vec[id] = {component, count};
        return id;
    }
    u32 pointer(u32 storage, u32 type) {
        if (const u32 id = f.pointer_to(storage, type)) return id;
        const u32 id = global(spv::OpTypePointer, {storage, type});
        f.ptr[id] = {storage, type};
        return id;
    }
    // From SPIR-V 1.4 on the entry point names every variable it uses, not its inputs and outputs alone.
    void uses(u32 variable, bool always = false) {
        if (!always && f.w[1] < kVersion14) return;
        const auto named = [&](const std::vector<u32>& in) { return std::find(in.begin(), in.end(), variable) != in.end(); };
        if (!named(f.interface) && !named(interface)) interface.push_back(variable);
    }
    void glsl() {
        if (f.glsl) return;
        f.glsl = bound++;
        const char* const s = "GLSL.std.450";
        std::vector<u32> name(std::strlen(s) / 4 + 1, 0);
        for (std::size_t k = 0; s[k]; ++k) name[k / 4] |= static_cast<u32>(static_cast<unsigned char>(s[k])) << (8 * (k % 4));
        imports.push_back(static_cast<u32>(2 + name.size()) << 16 | spv::OpExtInstImport);
        imports.push_back(f.glsl);
        add(imports, name);
    }
    // `v` with its lower 13 bits off: what a 16-bit float has digits for, toward zero.
    u32 cut(u32 v) {
        const u32 t_u = u32_();
        if (!digits) digits = constant(t_u, 0xffffe000u);
        return value(spv::OpBitcast, f.t_f32, {value(spv::OpBitwiseAnd, t_u, {value(spv::OpBitcast, t_u, {v}), digits})});
    }
    // `v`, which the shader works out, made a 16-bit float by the device's conversion toward zero (gcn/half.h
    // native_half_rtz) and back. The conversion alone gives the same half, of a value rounded to 32 bits. But a driver may
    // make one operation of the conversion and the addition or product before it, and round their exact result once instead
    // of twice, which can come out a half's last digit nearer zero. RADV does so where both halves of a pair come from such
    // an operation (AMD's v_fma_mixhi_f16), so it depends on what stands beside the value, and that changes here. The bits
    // go off first, by an integer operation nothing is joined with; what the conversion is given then has no digit too many.
    u32 halved(u32 v) { return value(spv::OpFConvert, f.t_f32, {value(spv::OpFConvert, f16(), {cut(v)})}); }
    // `v` as a stage puts it out to a 16-bit float target, the way the lift writes it (gcn/lift.cpp): made a half by the device;
    // or its lower 13 bits off, with bit 0 of the word `wide` (its targets' formats) set a finite value brought into the
    // target's range first.
    u32 no_wide = 0;  // (its constants, once)
    u32 least = 0, most = 0, inf = 0, one = 0;
    u32 put_out(u32 v, bool device, u32 wide) {
        if (device) return halved(v);
        const u32 t_f = f.t_f32, t_u = u32_(), t_bool = boolean();
        if (!least) {
            least = constant(t_f, 0xc77fe000u), most = constant(t_f, 0x477fe000u), inf = constant(t_f, 0x7f800000u);
            one = constant(t_u, 1), no_wide = constant(t_u, 0);
        }
        const u32 inside = value(spv::OpExtInst, t_f, {f.glsl, spv::GlslNMin, value(spv::OpExtInst, t_f, {f.glsl, spv::GlslNMax, v, least}), most});
        const u32 finite = value(spv::OpFOrdLessThan, t_bool, {value(spv::OpExtInst, t_f, {f.glsl, spv::GlslFAbs, v}), inf});
        const u32 ranged = value(spv::OpSelect, t_f, {finite, cut(inside), v}), plain = cut(v);
        const u32 on = value(spv::OpINotEqual, t_bool, {value(spv::OpBitwiseAnd, t_u, {wide, one}), no_wide});
        return value(spv::OpSelect, t_f, {on, ranged, plain});
    }
    // A sample of `image` through `sampler` (the two together of type `both`), at the texture coordinates in x and y of the
    // input `uv`, of its first level (`aside`: one texel to the right).
    u32 sampled(u32 image, u32 sampler, u32 both, u32 uv, bool aside) {
        const u32 t_f = f.t_f32, v2f = vector(t_f, 2), level = constant(t_f, 0);
        u32 right = 0;
        if (aside) {
            const u32 t_i = i32(), v2i = vector(t_i, 2), i1 = constant(t_i, 1), i0 = constant(t_i, 0);
            right = bound++;
            add(globals, mk(spv::OpConstantComposite, {v2i, right, i1, i0}));
        }
        const u32 at = value(spv::OpLoad, f.v4f, {uv});
        const u32 st = value(spv::OpCompositeConstruct, v2f, {value(spv::OpCompositeExtract, t_f, {at, 0}), value(spv::OpCompositeExtract, t_f, {at, 1})});
        for (const u32 v : {image, sampler, uv}) uses(v);
        const u32 with = value(spv::OpSampledImage, both, {value(spv::OpLoad, f.var[image].second, {image}), value(spv::OpLoad, f.var[sampler].second, {sampler})});
        return aside ? value(spv::OpImageSampleExplicitLod, f.v4f, {with, st, spv::IoLod | spv::IoConstOffset, level, right})
                     : value(spv::OpImageSampleExplicitLod, f.v4f, {with, st, spv::IoLod, level});
    }
    // The texel of `image` at the pixel's own place, times `scale` where one is given (`aside`: one to the right).
    u32 texel(u32 image, bool aside, const u32 (&scale)[2] = {}) {
        u32 frag = 0;
        for (const u32 id : f.inputs) {
            const auto b = f.builtin.find(id);
            if (b != f.builtin.end() && b->second == spv::BiFragCoord) frag = id;
        }
        if (!frag) {
            frag = variable(spv::ScInput, pointer(spv::ScInput, f.v4f));
            add(decorations, mk(spv::OpDecorate, {frag, spv::DecBuiltIn, spv::BiFragCoord}));
            uses(frag, true);
        }
        const u32 t_i32 = i32(), v2i = vector(t_i32, 2), zero = constant(t_i32, 0), one = aside ? constant(t_i32, 1) : 0;
        const u32 place = value(spv::OpLoad, f.v4f, {frag});
        const auto along = [&](u32 axis) {
            const u32 at = value(spv::OpCompositeExtract, f.t_f32, {place, axis});
            return value(spv::OpConvertFToS, t_i32, {scale[axis] ? value(spv::OpFMul, f.t_f32, {at, scale[axis]}) : at});
        };
        u32 x = along(0);
        const u32 y = along(1);
        if (aside) x = value(spv::OpIAdd, t_i32, {x, one});
        const u32 xy = value(spv::OpCompositeConstruct, v2i, {x, y});
        uses(image);
        return value(spv::OpImageFetch, f.v4f, {value(spv::OpLoad, f.var[image].second, {image}), xy, spv::IoLod, zero});
    }
    bool frag_coord_known() const {  // a FragCoord of its own is a vec4 of floats
        for (const u32 id : f.inputs) {
            const auto b = f.builtin.find(id);
            if (b != f.builtin.end() && b->second == spv::BiFragCoord && !f.is_v4f(f.var[id].second)) return false;
        }
        return true;
    }
    // The stage with all of it, its output's store given `put`.
    std::vector<u32> stage(u32 put) const {
        const std::vector<u32>& w = f.w;
        const std::vector<Ins>& ins = f.ins;
        std::vector<u32> out(w.begin(), w.begin() + 5);
        out.reserve(w.size() + globals.size() + imports.size() + decorations.size() + body.size() + interface.size());
        for (std::size_t k = 0; k < ins.size(); ++k) {
            const Ins& i = ins[k];
            const auto begin = w.begin() + static_cast<std::ptrdiff_t>(i.at), end = begin + i.n;
            if (f.last_import == ins.size() && k == f.memory_model) add(out, imports);
            if (f.last_annot == ins.size() && k == f.first_global) add(out, decorations);
            if (k == f.first_fn) add(out, globals);
            if (k == f.store_at) add(out, body);
            const std::size_t first = out.size();
            out.insert(out.end(), begin, end);
            if (k == f.store_at) out[first + 2] = put;
            if (k == f.entry_ins && !interface.empty()) {
                add(out, interface);
                out[first] = static_cast<u32>(i.n + interface.size()) << 16 | i.op;
            }
            if (f.last_import != ins.size() && k == f.last_import) add(out, imports);
            if (f.last_annot != ins.size() && k == f.last_annot) add(out, decorations);
        }
        out[3] = bound;
        return out;
    }
};

}  // namespace

bool with_copy(std::vector<u32>& spirv, u32& set, u32& binding, std::string* why, bool aside, Filtered* filtered) {
    const auto fail = [&](const std::string& w) {
        if (why) *why = w;
        return false;
    };
    Fragment f(spirv);
    if (const std::string no = f.read(); !no.empty()) return fail(no);
    const std::vector<u32>& w = spirv;
    const std::vector<Ins>& ins = f.ins;
    std::vector<u32> ids;

    // What the alpha is: the stored vector's fourth component.
    const u32 stored = w[ins[f.store_at].at + 2];
    Fragment::Component alpha;
    if (const std::string no = f.component(stored, 3, alpha); !no.empty()) return fail(no);
    const bool device = f.float16 && f.toward_zero16 && f.denorms16;
    if (f.float16 && (!device || !alpha.halved || f.kind_of(alpha.id).first != f.t_f32)) return fail("its alpha is made a half in a way it does not know");

    // Everything a value of `image` reaches, by values, through the function's own variables and by a branch: does it come
    // to the alpha? (A branch on it could write anything: refused.)
    const auto reaches = [&](u32 image) {
        std::set<u32> from{image};  // ids and variables that hold something of it
        for (bool more = true; more;) {
            more = false;
            for (std::size_t k = f.first_fn + 1; k < ins.size(); ++k) {
                const Ins& x = ins[k];
                const u32* a = &w[x.at];
                if (x.op == spv::OpBranchConditional || x.op == spv::OpSwitch) {
                    if (from.count(a[1])) return true;
                    continue;
                }
                if (k == f.store_at || !reads(a, x.op, x.n, ids) || ids.empty()) continue;
                if (std::none_of(ids.begin(), ids.end(), [&](u32 id) { return from.count(id) != 0; })) continue;
                // (A store taints its variable, whatever the pointer; a pointer into it is a value read from it.)
                more = from.insert(x.op == spv::OpStore ? f.root[a[1]] : a[2]).second || more;
            }
        }
        return from.count(alpha.id) != 0;
    };
    std::vector<std::pair<u32, u32>> images;  // binding, variable: in the bindings' order
    for (const auto& [id, v] : f.var) {
        if (v.first == spv::ScUniformConstant && f.plain_image.count(v.second) && f.in_set.count(id) && f.in_binding.count(id)) images.push_back({f.in_binding[id], id});
    }
    std::sort(images.begin(), images.end());
    u32 image = 0;
    for (const auto& [b, id] : images) {
        if (reaches(id)) continue;
        image = id;
        break;
    }
    if (!image) return fail(images.empty() ? "no image of its own" : "every image reaches its alpha");

    // The scene through a filter: the image's own sampler, the coordinates, and how the stage makes a 16-bit float.
    u32 sampler = 0, both_type = 0, uv = 0, wide = 0;
    if (filtered) {
        sampler = f.own_sampler(image, both_type);
        if (!sampler || !f.in_set.count(sampler) || !f.in_binding.count(sampler)) return fail("its image has no sampler to itself");
        for (const u32 id : f.inputs) {
            if (f.location.count(id) && f.location[id] == 0 && f.is_v4f(f.var[id].second) && !f.flat.count(id)) uv = id;
        }
        if (!uv) return fail("no texture coordinates in a vec4 at location 0");
        for (const auto& [id, s] : f.spec_id) {
            if (s == filtered->wide_spec) wide = id;
        }
        if (!device && (!wide || !f.t_u32 || f.type_of[wide] != f.t_u32)) return fail("no word of its targets' formats");
    }

    // The rewrite.
    Addition more(f);
    if (!filtered && !more.frag_coord_known()) return fail("its FragCoord is not a vec4 of floats");
    more.glsl();
    const u32 zero = more.constant(f.t_f32, 0), texel = filtered ? more.sampled(image, sampler, both_type, uv, aside) : more.texel(image, aside);
    u32 rgb[3];
    for (u32 c = 0; c < 3; ++c) {
        rgb[c] = more.value(spv::OpExtInst, f.t_f32, {f.glsl, spv::GlslNMax, zero, more.value(spv::OpCompositeExtract, f.t_f32, {texel, c})});
        if (filtered) rgb[c] = more.put_out(rgb[c], device, wide);
    }
    // (Its alpha as it is; where the device makes it a half, that is done anew: what it was made a half beside is gone.)
    const auto part = [&](u32 vector, u32 at) { return more.value(spv::OpCompositeExtract, f.t_f32, {vector, at}); };
    const u32 kept = !device ? part(stored, 3) : more.halved(f.kind_of(alpha.id).second > 1 ? part(alpha.id, alpha.at) : alpha.id);
    const u32 both = more.value(spv::OpCompositeConstruct, f.v4f, {rgb[0], rgb[1], rgb[2], kept});
    std::vector<u32> out = more.stage(both);
    set = f.in_set[image];
    binding = f.in_binding[image];
    if (filtered) filtered->set = f.in_set[sampler], filtered->binding = f.in_binding[sampler];
    spirv = std::move(out);
    return true;
}

bool with_alpha(std::vector<u32>& spirv, const AlphaFrom& from, u32 wide_spec, std::string* why, bool aside) {
    const auto fail = [&](const std::string& w) {
        if (why) *why = w;
        return false;
    };
    Fragment f(spirv);
    if (const std::string no = f.read(); !no.empty()) return fail(no);
    for (const auto& [id, s] : f.in_set) {
        if (s == from.set) return fail("it has something in that set");
    }
    // How it puts out a pair of halves: by the device's own conversion, or by its bits and a word that says how its targets
    // hold them. As every pixel shader with a 16-bit float output does one or the other.
    u32 wide = 0;
    for (const auto& [id, s] : f.spec_id) {
        if (s == wide_spec) wide = id;
    }
    const bool device = f.float16 && f.toward_zero16 && f.denorms16;
    if (device != from.device_halves) return fail("its halves are rounded in another way");
    if (!device && (!wide || !f.t_u32 || f.type_of[wide] != f.t_u32)) return fail("no word of its targets' formats");
    // Its own alpha goes. Where the shader works that out as well, its blue may be rounded with it in one step (halved,
    // above), and would not be beside the new one.
    const u32 stored = f.w[f.ins[f.store_at].at + 2];
    Fragment::Component own;
    if (const std::string no = f.component(stored, 3, own); !no.empty()) return fail(no);
    if (device && !f.texel_or_constant(own.id)) return fail("its alpha is worked out, and its blue may be rounded with it");
    Addition more(f);
    if (!more.frag_coord_known()) return fail("its FragCoord is not a vec4 of floats");
    more.glsl();
    const u32 t_f = f.t_f32;
    const auto placed = [&](u32 variable, u32 at) {
        add(more.decorations, mk(spv::OpDecorate, {variable, spv::DecDescriptorSet, from.set}));
        add(more.decorations, mk(spv::OpDecorate, {variable, spv::DecBinding, at}));
        more.uses(variable);
    };
    // (A type of an image is declared once: its own, where it has one.)
    const u32 t_image = f.plain_image.empty() ? more.global(spv::OpTypeImage, {t_f, spv::Dim2D, 0, 0, 0, 1, kFormatUnknown}) : *f.plain_image.begin();
    const u32 depth = more.variable(spv::ScUniformConstant, more.pointer(spv::ScUniformConstant, t_image));
    f.var[depth] = {spv::ScUniformConstant, t_image};
    placed(depth, from.image);
    const u32 block = more.global(spv::OpTypeStruct, {f.v4f});
    add(more.decorations, mk(spv::OpDecorate, {block, spv::DecBlock}));
    add(more.decorations, mk(spv::OpMemberDecorate, {block, 0, spv::DecOffset, from.offset}));
    const u32 constants = more.variable(spv::ScUniform, more.pointer(spv::ScUniform, block));
    placed(constants, from.block);
    const u32 p_v4f = more.pointer(spv::ScUniform, f.v4f), t_i = more.i32(), first = more.constant(t_i, 0);

    // The second draw's own arithmetic, one multiply and add of the depth at the pixel's place.
    const u32 four = more.value(spv::OpLoad, f.v4f, {more.value(spv::OpAccessChain, p_v4f, {constants, first})});
    u32 number[4];
    for (u32 c = 0; c < 4; ++c) number[c] = more.value(spv::OpCompositeExtract, t_f, {four, c});
    const u32 texel = more.texel(depth, aside, {number[2], number[3]});
    const u32 v = more.value(spv::OpExtInst, t_f, {f.glsl, spv::GlslFma, number[0], more.value(spv::OpCompositeExtract, t_f, {texel, 0}), number[1]});
    const u32 alpha = more.put_out(v, device, wide);

    u32 rgb[3];
    for (u32 c = 0; c < 3; ++c) rgb[c] = more.value(spv::OpCompositeExtract, t_f, {stored, c});
    std::vector<u32> out = more.stage(more.value(spv::OpCompositeConstruct, f.v4f, {rgb[0], rgb[1], rgb[2], alpha}));
    spirv = std::move(out);
    return true;
}

}  // namespace merge_draws
