#pragma once
// Whether a shader module can reach guest memory through the page table: the
// census that says whether the page table can go (render.cpp's exit report,
// "page-table walks in the modules that run").
//
// A walk starts by reading the page table's address, StageParams::l1_table:
// member 0 of the params block, the uniform block at binding
// gcn::kBindingParams of the stage's set (gcn/translate.h). The translator
// defines its walk (`xlate`) in every module it makes and calls it only where
// an access walks; the compute lift defines and calls its own where it walks
// the rest of what the translation binds; DXC's module of a lift (BBHOST_HLSL)
// keeps the member (gcn/hlsl.cpp params_member_name) and inlines the walk. So
// a module can walk where member 0 is read - through an access chain whose
// first index is the constant 0, or a load of the whole block - in a function
// that runs: an entry point, or one a call names. A function nothing calls
// does not count; a call in code that never runs does (the census leans
// towards counting).
//
// Pure: the words in, the answer out.
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>

namespace walk_census {

struct Scan {
    bool ok = false;          // a SPIR-V module whose instructions all parse
    bool reaches = false;     // it can read the page table's address in a function that runs
    std::uint32_t model = ~0u;  // the first entry point's execution model (0 vertex, 4 fragment, 5 compute, ...)
};

inline Scan scan(const std::uint32_t* w, std::size_t n, std::uint32_t params_binding = 0) {
    enum : std::uint32_t {
        kOpEntryPoint = 15, kOpConstant = 43, kOpFunction = 54, kOpFunctionEnd = 56, kOpFunctionCall = 57,
        kOpVariable = 59, kOpLoad = 61, kOpAccessChain = 65, kOpInBoundsAccessChain = 66, kOpDecorate = 71,
        kDecBinding = 33, kScUniform = 2,
    };
    Scan r;
    if (!w || n < 5 || w[0] != 0x07230203u) return r;
    std::unordered_map<std::uint32_t, std::uint32_t> binding;  // id -> its Binding decoration
    std::unordered_set<std::uint32_t> uniforms;                // Uniform-class variables
    std::unordered_map<std::uint32_t, std::uint64_t> constant;  // id -> scalar constant value
    std::unordered_set<std::uint32_t> runs;                    // entry points and functions a call names
    for (std::size_t i = 5; i < n;) {
        const std::uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (!len || i + len > n) return r;
        if (op == kOpDecorate && len >= 4 && w[i + 2] == kDecBinding) binding[w[i + 1]] = w[i + 3];
        if (op == kOpVariable && len >= 4 && w[i + 3] == kScUniform) uniforms.insert(w[i + 2]);
        if (op == kOpConstant && len >= 4) {
            std::uint64_t v = w[i + 3];
            if (len >= 5) v |= static_cast<std::uint64_t>(w[i + 4]) << 32;
            constant[w[i + 2]] = v;
        }
        if (op == kOpEntryPoint && len >= 3) {
            if (r.model == ~0u) r.model = w[i + 1];
            runs.insert(w[i + 2]);
        }
        if (op == kOpFunctionCall && len >= 4) runs.insert(w[i + 3]);
        i += len;
    }
    std::unordered_set<std::uint32_t> params;
    for (const std::uint32_t v : uniforms) {
        const auto it = binding.find(v);
        if (it != binding.end() && it->second == params_binding) params.insert(v);
    }
    std::uint32_t fn = 0;
    for (std::size_t i = 5; i < n;) {
        const std::uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (op == kOpFunction && len >= 3) fn = w[i + 2];
        if (op == kOpFunctionEnd) fn = 0;
        bool reads = false;
        if ((op == kOpAccessChain || op == kOpInBoundsAccessChain) && len >= 5 && params.count(w[i + 3])) {
            const auto c = constant.find(w[i + 4]);
            reads = c == constant.end() || c->second == 0;  // a member chosen at run time may be member 0
        }
        if (op == kOpLoad && len >= 4 && params.count(w[i + 3])) reads = true;  // the whole block
        if (reads && fn && runs.count(fn)) r.reaches = true;
        i += len;
    }
    r.ok = true;
    return r;
}

}  // namespace walk_census
