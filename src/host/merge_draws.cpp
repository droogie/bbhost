// Two draws over the whole screen made one: the second's pixel shader given the first's colour (host/merge_draws.h).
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

}  // namespace

bool with_copy(std::vector<u32>& spirv, u32& set, u32& binding, std::string* why, bool aside) {
    const auto fail = [&](const std::string& w) {
        if (why) *why = w;
        return false;
    };
    const std::vector<u32>& w = spirv;
    if (w.size() < 5 || w[0] != 0x07230203u) return fail("not a SPIR-V module");
    std::vector<Ins> ins;
    for (std::size_t i = 5; i < w.size();) {
        const u32 n = w[i] >> 16;
        if (!n || i + n > w.size()) return fail("a malformed instruction");
        ins.push_back({i, w[i] & 0xffff, n});
        i += n;
    }
    // What the module declares.
    struct Image {
        u32 type;       // its OpTypeImage
        u32 set = ~0u, binding = ~0u;
    };
    u32 glsl = 0, t_f32 = 0, t_i32 = 0, entries = 0, model = ~0u, entry = 0, functions = 0;
    std::size_t entry_ins = 0, first_fn = ins.size(), last_annot = ins.size(), first_global = ins.size(), last_import = ins.size(), memory_model = ins.size();
    std::map<u32, std::pair<u32, u32>> vec, ptr;            // vector: component, count; pointer: storage class, pointee
    std::map<u32, u32> builtin, location, in_set, in_binding;
    std::set<u32> plain_image;                              // OpTypeImage: 2D, float, one layer, one sample, sampled
    std::map<u32, std::pair<u32, u32>> var;                 // variable: storage class, pointee
    std::map<u32, u32> type_of;                             // a constant's or a value's type
    std::vector<u32> outputs, inputs;
    std::vector<u32> interface;
    for (std::size_t k = 0; k < ins.size(); ++k) {
        const Ins& x = ins[k];
        const u32* a = &w[x.at];
        if (x.op == spv::OpFunction) ++functions;
        if (x.op == spv::OpFunction && first_fn == ins.size()) first_fn = k;
        if (first_fn != ins.size()) continue;
        if (annotation(x.op)) last_annot = k;
        if (!preamble(x.op) && x.op != kOpLine && x.op != kOpNoLine && first_global == ins.size()) first_global = k;
        switch (x.op) {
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
            break;
        case spv::OpExtInstImport:
            last_import = k;
            if (x.n > 2 && text(a, 2, x.n) == "GLSL.std.450") glsl = a[1];
            break;
        case spv::OpMemoryModel: memory_model = k; break;
        case spv::OpDecorate:
            if (x.n < 4) break;
            if (a[2] == spv::DecBuiltIn) builtin[a[1]] = a[3];
            if (a[2] == spv::DecLocation) location[a[1]] = a[3];
            if (a[2] == spv::DecDescriptorSet) in_set[a[1]] = a[3];
            if (a[2] == spv::DecBinding) in_binding[a[1]] = a[3];
            break;
        case spv::OpTypeFloat:
            if (x.n >= 3 && a[2] == 32) t_f32 = a[1];
            break;
        case spv::OpTypeInt:
            if (x.n >= 4 && a[2] == 32 && a[3] == 1) t_i32 = a[1];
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
    const auto is_v4f = [&](u32 type) {
        const auto v = vec.find(type);
        return v != vec.end() && v->second.first == t_f32 && v->second.second == 4;
    };
    if (outputs.size() != 1) return fail("not one output");
    const u32 out_var = outputs[0];
    if (builtin.count(out_var) || !location.count(out_var) || location[out_var] != 0 || !is_v4f(var[out_var].second)) return fail("its output is not a vec4 at location 0");
    const u32 v4f = var[out_var].second;

    // The body: each value's definition, the one store of the output, in the block of the one return.
    std::map<u32, std::size_t> def;
    std::map<u32, u32> root;  // a pointer's variable
    for (const auto& [id, v] : var) root[id] = id;
    std::size_t store_at = ins.size(), store_block = 0, return_at = ins.size(), return_block = 0, block = 0;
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

    // What the alpha is: the stored vector's fourth component, followed to the scalar where the vector is put together.
    const u32 stored = w[ins[store_at].at + 2];
    u32 alpha = stored, at = 3;
    bool scalar = false;
    const auto components = [&](u32 id) {
        const auto type = type_of.find(id);
        const auto v = type == type_of.end() ? vec.end() : vec.find(type->second);
        return v == vec.end() ? 1u : v->second.second;
    };
    for (int step = 0; step < 32 && !scalar; ++step) {
        const auto d = def.find(alpha);
        if (d == def.end()) break;  // a constant
        const Ins& x = ins[d->second];
        const u32* a = &w[x.at];
        if (x.op == spv::OpCompositeConstruct) {
            u32 k = 3, left = at;
            for (; k < x.n && left >= components(a[k]); ++k) left -= components(a[k]);
            if (k == x.n) return fail("its alpha is put together in a way it does not know");
            alpha = a[k], at = left, scalar = components(a[k]) == 1;
        } else if (x.op == spv::OpCompositeInsert && x.n == 6) {
            if (a[5] == at) {
                alpha = a[3], scalar = true;
            } else {
                alpha = a[4];
            }
        } else if (x.op == spv::OpVectorShuffle && x.n > 5 + at) {
            const u32 from = a[5 + at], first = components(a[3]);
            if (from >= first + components(a[4])) return fail("its alpha is no value");  // (a component left undefined)
            alpha = from < first ? a[3] : a[4];
            at = from < first ? from : from - first;
        } else {
            break;  // the whole of it, then
        }
    }

    // Everything a value of `image` reaches, by values, through the function's own variables and by a branch: does it come
    // to the alpha? (A branch on it could write anything: refused.)
    const auto reaches = [&](u32 image) {
        std::set<u32> from{image};  // ids and variables that hold something of it
        for (bool more = true; more;) {
            more = false;
            for (std::size_t k = first_fn + 1; k < ins.size(); ++k) {
                const Ins& x = ins[k];
                const u32* a = &w[x.at];
                if (x.op == spv::OpBranchConditional || x.op == spv::OpSwitch) {
                    if (from.count(a[1])) return true;
                    continue;
                }
                if (k == store_at || !reads(a, x.op, x.n, ids) || ids.empty()) continue;
                if (std::none_of(ids.begin(), ids.end(), [&](u32 id) { return from.count(id) != 0; })) continue;
                // (A store taints its variable, whatever the pointer; a pointer into it is a value read from it.)
                more = from.insert(x.op == spv::OpStore ? root[a[1]] : a[2]).second || more;
            }
        }
        return from.count(alpha) != 0;
    };
    std::vector<std::pair<u32, u32>> images;  // binding, variable: in the bindings' order
    for (const auto& [id, v] : var) {
        if (v.first == spv::ScUniformConstant && plain_image.count(v.second) && in_set.count(id) && in_binding.count(id)) images.push_back({in_binding[id], id});
    }
    std::sort(images.begin(), images.end());
    u32 image = 0;
    for (const auto& [b, id] : images) {
        if (reaches(id)) continue;
        image = id;
        break;
    }
    if (!image) return fail(images.empty() ? "no image of its own" : "every image reaches its alpha");

    // The rewrite.
    u32 bound = w[3];
    std::vector<u32> globals, imports, decorations, more_interface;
    u32 frag = 0;
    for (const u32 id : inputs) {
        const auto b = builtin.find(id);
        if (b == builtin.end() || b->second != spv::BiFragCoord) continue;
        if (!is_v4f(var[id].second)) return fail("its FragCoord is not a vec4 of floats");
        frag = id;
    }
    if (!frag) {
        u32 p_in = 0;
        for (const auto& [id, p] : ptr) {
            if (p.first == spv::ScInput && p.second == v4f) p_in = id;
        }
        if (!p_in) {
            p_in = bound++;
            add(globals, mk(spv::OpTypePointer, {p_in, spv::ScInput, v4f}));
        }
        frag = bound++;
        add(globals, mk(spv::OpVariable, {p_in, frag, spv::ScInput}));
        add(decorations, mk(spv::OpDecorate, {frag, spv::DecBuiltIn, spv::BiFragCoord}));
        more_interface.push_back(frag);
    }
    // (From SPIR-V 1.4 on the entry point names every variable it uses, not its inputs and outputs alone.)
    if (w[1] >= kVersion14 && std::find(interface.begin(), interface.end(), image) == interface.end()) more_interface.push_back(image);
    if (!t_i32) {
        t_i32 = bound++;
        add(globals, mk(spv::OpTypeInt, {t_i32, 32, 1}));
    }
    u32 v2i = 0;
    for (const auto& [id, v] : vec) {
        if (v.first == t_i32 && v.second == 2) v2i = id;
    }
    if (!v2i) {
        v2i = bound++;
        add(globals, mk(spv::OpTypeVector, {v2i, t_i32, 2}));
    }
    const u32 zero_i = bound++, zero_f = bound++;
    add(globals, mk(spv::OpConstant, {t_i32, zero_i, 0}));
    add(globals, mk(spv::OpConstant, {t_f32, zero_f, 0}));
    u32 one_i = 0;
    if (aside) {
        one_i = bound++;
        add(globals, mk(spv::OpConstant, {t_i32, one_i, 1}));
    }
    if (!glsl) {
        glsl = bound++;
        const char* const s = "GLSL.std.450";
        std::vector<u32> name(std::strlen(s) / 4 + 1, 0);
        for (std::size_t k = 0; s[k]; ++k) name[k / 4] |= static_cast<u32>(static_cast<unsigned char>(s[k])) << (8 * (k % 4));
        imports.push_back(static_cast<u32>(2 + name.size()) << 16 | spv::OpExtInstImport);
        imports.push_back(glsl);
        add(imports, name);
    }
    std::vector<u32> body;
    const auto value = [&](u32 op, u32 type, std::initializer_list<u32> operands) {
        const u32 id = bound++;
        body.push_back(static_cast<u32>(operands.size() + 3) << 16 | op);
        body.push_back(type);
        body.push_back(id);
        body.insert(body.end(), operands.begin(), operands.end());
        return id;
    };
    const u32 place = value(spv::OpLoad, v4f, {frag});
    u32 x = value(spv::OpConvertFToS, t_i32, {value(spv::OpCompositeExtract, t_f32, {place, 0})});
    const u32 y = value(spv::OpConvertFToS, t_i32, {value(spv::OpCompositeExtract, t_f32, {place, 1})});
    if (aside) x = value(spv::OpIAdd, t_i32, {x, one_i});
    const u32 xy = value(spv::OpCompositeConstruct, v2i, {x, y});
    const u32 texel = value(spv::OpImageFetch, v4f, {value(spv::OpLoad, var[image].second, {image}), xy, spv::IoLod, zero_i});
    u32 rgb[3];
    for (u32 c = 0; c < 3; ++c) rgb[c] = value(spv::OpExtInst, t_f32, {glsl, spv::GlslNMax, zero_f, value(spv::OpCompositeExtract, t_f32, {texel, c})});
    const u32 both = value(spv::OpCompositeConstruct, v4f, {rgb[0], rgb[1], rgb[2], value(spv::OpCompositeExtract, t_f32, {stored, 3})});

    std::vector<u32> out(w.begin(), w.begin() + 5);
    out.reserve(w.size() + globals.size() + imports.size() + decorations.size() + body.size() + more_interface.size());
    for (std::size_t k = 0; k < ins.size(); ++k) {
        const Ins& i = ins[k];
        const auto begin = w.begin() + static_cast<std::ptrdiff_t>(i.at), end = begin + i.n;
        if (last_import == ins.size() && k == memory_model) add(out, imports);
        if (last_annot == ins.size() && k == first_global) add(out, decorations);
        if (k == first_fn) add(out, globals);
        if (k == store_at) add(out, body);
        const std::size_t first = out.size();
        out.insert(out.end(), begin, end);
        if (k == store_at) out[first + 2] = both;
        if (k == entry_ins && !more_interface.empty()) {
            add(out, more_interface);
            out[first] = static_cast<u32>(i.n + more_interface.size()) << 16 | i.op;
        }
        if (last_import != ins.size() && k == last_import) add(out, imports);
        if (last_annot != ins.size() && k == last_annot) add(out, decorations);
    }
    out[3] = bound;
    set = in_set[image];
    binding = in_binding[image];
    spirv = std::move(out);
    return true;
}

}  // namespace merge_draws
