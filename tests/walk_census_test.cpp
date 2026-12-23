// The page-table walk census's scan (host/walk_census.h): hand-made modules for
// each rule, then the translator's own - a compute program whose one scalar
// load walks in the walking translation and binds in the lean one.
#include "host/walk_census.h"

#include "gcn/isa.h"
#include "gcn/translate.h"

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <vector>

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", what);
}

// A module's words: the header, then instructions given as (opcode, operands).
struct Module {
    std::vector<std::uint32_t> w{0x07230203u, 0x00010300u, 0u, 100u, 0u};
    Module& op(std::uint32_t code, std::initializer_list<std::uint32_t> operands) {
        w.push_back(static_cast<std::uint32_t>(operands.size() + 1) << 16 | code);
        w.insert(w.end(), operands);
        return *this;
    }
};
enum : std::uint32_t {
    kEntryPoint = 15, kConstant = 43, kFunction = 54, kFunctionEnd = 56, kFunctionCall = 57, kVariable = 59, kLoad = 61,
    kAccessChain = 65, kDecorate = 71, kLabel = 248, kReturn = 253,
};
// Ids: 1 void, 2 u32, 3 the params block's pointer type, 4 a member pointer, 5 the function type; 10 main, 11 a helper;
// 20 the params block; 30 the constant 0, 31 the constant 1.
Module base(std::uint32_t binding = 0, std::uint32_t storage = 2) {
    Module m;
    m.op(kEntryPoint, {5, 10, 0x6e69616d, 0});  // GLCompute, main, "main"
    m.op(kDecorate, {20, 33, binding});
    m.op(kVariable, {3, 20, storage});
    m.op(kConstant, {2, 30, 0});
    m.op(kConstant, {2, 31, 1});
    return m;
}
Module& helper(Module& m, std::uint32_t member, bool called) {
    m.op(kFunction, {1, 10, 0, 5}).op(kLabel, {12});
    if (called) m.op(kFunctionCall, {1, 13, 11});
    m.op(kReturn, {}).op(kFunctionEnd, {});
    m.op(kFunction, {1, 11, 0, 5}).op(kLabel, {14});
    m.op(kAccessChain, {4, 40, 20, member}).op(kReturn, {}).op(kFunctionEnd, {});
    return m;
}

walk_census::Scan scan(const Module& m) { return walk_census::scan(m.w.data(), m.w.size()); }

void hand_made() {
    {
        Module m = base();
        m.op(kFunction, {1, 10, 0, 5}).op(kLabel, {12}).op(kAccessChain, {4, 40, 20, 30}).op(kReturn, {}).op(kFunctionEnd, {});
        const walk_census::Scan s = scan(m);
        check(s.ok && s.reaches, "member 0 read in the entry point walks");
        check(s.model == 5, "the entry point's execution model");
    }
    {
        Module m = base();
        m.op(kFunction, {1, 10, 0, 5}).op(kLabel, {12}).op(kAccessChain, {4, 40, 20, 31}).op(kReturn, {}).op(kFunctionEnd, {});
        check(scan(m).ok && !scan(m).reaches, "member 1 is not the page table");
    }
    {
        Module m = base();
        helper(m, 30, false);
        check(scan(m).ok && !scan(m).reaches, "a walk in a function nothing calls does not count");
    }
    {
        Module m = base();
        helper(m, 30, true);
        check(scan(m).reaches, "a walk in a called function counts");
    }
    {
        Module m = base(3);
        m.op(kFunction, {1, 10, 0, 5}).op(kLabel, {12}).op(kAccessChain, {4, 40, 20, 30}).op(kReturn, {}).op(kFunctionEnd, {});
        check(scan(m).ok && !scan(m).reaches, "a block at another binding is not the params block");
    }
    {
        Module m = base(0, 12);
        m.op(kFunction, {1, 10, 0, 5}).op(kLabel, {12}).op(kAccessChain, {4, 40, 20, 30}).op(kReturn, {}).op(kFunctionEnd, {});
        check(scan(m).ok && !scan(m).reaches, "a storage buffer at binding 0 is not the params block");
    }
    {
        Module m = base();
        m.op(kFunction, {1, 10, 0, 5}).op(kLabel, {12}).op(kLoad, {3, 41, 20}).op(kReturn, {}).op(kFunctionEnd, {});
        check(scan(m).reaches, "the whole block loaded counts");
    }
    {
        Module m = base();
        m.w.push_back(0u);  // a zero-length instruction
        check(!scan(m).ok, "a malformed module does not parse");
        std::vector<std::uint32_t> bad{0x12345678u, 0, 0, 0, 0};
        check(!walk_census::scan(bad.data(), bad.size()).ok, "a module without the magic does not parse");
    }
}

// A scalar buffer load into SGPR 4 through the V# in user SGPRs 12-15 (dword 0x14), a wait for it and the end - the
// water's LS reads its base this way.
gcn::TranslateResult translate(const std::vector<std::uint32_t>& words, bool lean) {
    const gcn::Program p = gcn::decode(words.data(), words.size());
    gcn::TranslateOptions o;
    o.stage = gcn::Stage::Compute;
    o.rsrc2 = 16u << 1;  // 16 user SGPRs
    if (lean) {
        o.cb_ssbo = o.cb_no_fallback = true;  // as a dispatch's lean variant (gpu.cpp compute_options)
        o.cb_descriptor_set = 1;
    }
    return gcn::translate(p, o);
}

void translator() {
    const std::vector<std::uint32_t> load{0xc2020d14u, 0xbf8c007fu, 0xbf810000u};
    const std::vector<std::uint32_t> nothing{0xbf810000u};
    const gcn::TranslateResult walking = translate(load, false), lean = translate(load, true), empty = translate(nothing, false);
    check(walking.ok() && lean.ok() && empty.ok(), "the three translate");
    const walk_census::Scan a = walk_census::scan(walking.spirv.data(), walking.spirv.size());
    const walk_census::Scan b = walk_census::scan(lean.spirv.data(), lean.spirv.size());
    const walk_census::Scan c = walk_census::scan(empty.spirv.data(), empty.spirv.size());
    check(a.ok && a.reaches && a.model == 5, "the walking translation's load walks");
    check(b.ok && !b.reaches, "the lean translation's load binds and does not walk");
    check(c.ok && !c.reaches, "a translation that loads nothing defines its walk and never calls it");
    std::printf("walk_census_test: walking %d, lean %d, empty %d (buffers bound by the lean one: %zu)\n", a.reaches, b.reaches,
                c.reaches, lean.buffers.size());
}

}  // namespace

int main() {
    hand_made();
    translator();
    std::printf("walk_census_test: %d failures\n", g_failures);
    return g_failures ? 1 : 0;
}
