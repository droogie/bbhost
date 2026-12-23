#pragma once
// Which of the game's shaders let the driver fuse a multiply and the add after
// it (BBHOST_FP_CONTRACT). Every float operation of a lift is decorated
// NoContraction - as is DXC's module of it, its values `precise` - so that a
// module computes what GCN's separate multiply and add gave, bit for bit, and
// two modules that must agree on a position do. A GPU whose only fast
// multiply-add is a fused one pays two instructions for each of the game's
// v_mad: NVIDIA's since Kepler, AMD's since RDNA 2 has no other.
//
// Here the decorations come off a finished module's words, as it is handed to
// the driver: nothing the translation cache or the manifests hold changes.
// Stages that make positions (vertex, hull, domain, geometry) keep them, and
// so does a pixel shader that writes its depth: two passes must agree on both.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fp_contract {

enum : std::uint32_t { kModelFragment = 4, kModelCompute = 5 };

struct Module {
    bool ok = false;             // well-formed as far as the walk needs
    std::uint32_t model = ~0u;   // the first entry point's execution model
    bool writes_depth = false;   // a BuiltIn FragDepth decoration
    std::uint32_t marks = 0;     // NoContraction decorations
};

// What a module is, from its instructions up to the first function.
inline Module look(const std::uint32_t* w, std::size_t n) {
    Module m;
    if (n < 5 || w[0] != 0x07230203u) return m;
    for (std::size_t i = 5; i < n;) {
        const std::uint32_t len = w[i] >> 16, op = w[i] & 0xffffu;
        if (!len || len > n - i) return m;
        if (op == 54) break;                                                        // OpFunction: no decoration past it
        if (op == 15 && len >= 2 && m.model == ~0u) m.model = w[i + 1];             // OpEntryPoint
        if (op == 71 && len >= 4 && w[i + 2] == 11 && w[i + 3] == 22) m.writes_depth = true;       // OpDecorate BuiltIn FragDepth
        if (op == 72 && len >= 5 && w[i + 3] == 11 && w[i + 4] == 22) m.writes_depth = true;       // OpMemberDecorate
        if (op == 71 && len == 3 && w[i + 2] == 42) ++m.marks;                      // OpDecorate NoContraction
        i += len;
    }
    m.ok = m.model != ~0u;
    return m;
}

// Whether a module's float arithmetic may be fused: a pixel shader that does
// not write its depth (`pixel`), a compute shader (`compute`).
inline bool may(const Module& m, bool pixel, bool compute) {
    if (!m.ok || !m.marks) return false;
    return (pixel && m.model == kModelFragment && !m.writes_depth) || (compute && m.model == kModelCompute);
}

// `in` without its NoContraction decorations; nothing else changes.
inline void strip(const std::vector<std::uint32_t>& in, std::vector<std::uint32_t>& out) {
    out.clear();
    out.reserve(in.size());
    const std::size_t n = in.size();
    out.insert(out.end(), in.begin(), in.begin() + static_cast<std::ptrdiff_t>(n < 5 ? n : 5));
    std::size_t i = 5;
    while (i < n) {
        const std::uint32_t len = in[i] >> 16, op = in[i] & 0xffffu;
        if (!len || len > n - i || op == 54) break;
        if (!(op == 71 && len == 3 && in[i + 2] == 42))
            out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(i), in.begin() + static_cast<std::ptrdiff_t>(i + len));
        i += len;
    }
    if (i < n) out.insert(out.end(), in.begin() + static_cast<std::ptrdiff_t>(i), in.end());
}

}  // namespace fp_contract
