// host/fp_contract.h: which modules may have their multiply-adds fused, and
// that taking the decorations off changes nothing else. Modules written by
// hand, word by word, and one the lift's own builder makes.
#include "gcn/spirv.h"
#include "host/fp_contract.h"

#include <cstdint>
#include <cstdio>
#include <vector>

static int g_failures = 0;
#define CHECK(cond)                                                                       \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

namespace {

using Words = std::vector<std::uint32_t>;

void op(Words& w, std::uint32_t code, const Words& operands) {
    w.push_back(static_cast<std::uint32_t>(operands.size() + 1) << 16 | code);
    w.insert(w.end(), operands.begin(), operands.end());
}

// A module's front: header, one entry point of `model`, its decorations, then a function with a body whose words look
// like a decoration (they are none: past the first OpFunction nothing is taken).
Words module(std::uint32_t model, const std::vector<Words>& decorations) {
    Words w = {0x07230203u, 0x00010500u, 0, 100, 0};
    op(w, 17, {1});                          // OpCapability Shader
    op(w, 14, {0, 1});                       // OpMemoryModel
    op(w, 15, {model, 4, 0x6e69616du, 0});   // OpEntryPoint ... "main"
    for (const Words& d : decorations) op(w, 71, d);
    op(w, 72, {20, 0, 35, 0});               // OpMemberDecorate Offset 0
    op(w, 54, {2, 4, 0, 3});                 // OpFunction
    op(w, 71, {30, 42});                     // never taken
    op(w, 56, {});                           // OpFunctionEnd
    return w;
}

}  // namespace

int main() {
    using namespace fp_contract;
    const std::vector<Words> marks = {{10, 42}, {11, 30, 0}, {12, 42}, {13, 11, 15}, {14, 42}};  // three NoContraction among others
    const std::vector<Words> rest = {{11, 30, 0}, {13, 11, 15}};

    // A pixel shader: its three marks go, everything else stays, in order.
    const Words ps = module(kModelFragment, marks);
    const Module m = look(ps.data(), ps.size());
    CHECK(m.ok && m.model == kModelFragment && m.marks == 3 && !m.writes_depth);
    CHECK(may(m, true, false) && !may(m, false, true));
    Words out;
    strip(ps, out);
    CHECK(out == module(kModelFragment, rest));

    // One that writes its depth keeps them, by a variable's decoration or a block member's.
    std::vector<Words> depth = marks;
    depth.push_back({15, 11, 22});
    const Words pd = module(kModelFragment, depth);
    CHECK(look(pd.data(), pd.size()).writes_depth && !may(look(pd.data(), pd.size()), true, true));
    Words pm = module(kModelFragment, marks);
    Words member;
    op(member, 72, {20, 1, 11, 22});
    pm.insert(pm.begin() + 5, member.begin(), member.end());
    CHECK(look(pm.data(), pm.size()).writes_depth);

    // Compute only when asked for; the stages that make positions never.
    const Words cs = module(kModelCompute, marks);
    CHECK(may(look(cs.data(), cs.size()), false, true) && !may(look(cs.data(), cs.size()), true, false));
    for (std::uint32_t model : {0u, 1u, 2u, 3u}) {
        const Words v = module(model, marks);
        const Module vm = look(v.data(), v.size());
        CHECK(vm.ok && vm.model == model && !may(vm, true, true));
    }

    // Nothing to take, no entry point, no module at all, an instruction past the end: left alone.
    const Words plain = module(kModelFragment, rest);
    CHECK(!may(look(plain.data(), plain.size()), true, true));
    strip(plain, out);
    CHECK(out == plain);
    const Words none = {0x07230203u, 0x00010500u, 0, 100, 0};
    CHECK(!look(none.data(), none.size()).ok && !look(none.data(), 3).ok);
    Words cut = ps;
    cut.resize(cut.size() - 1);
    cut[5] = 0x00500011u;  // 80 words long in a shorter module
    CHECK(!look(cut.data(), cut.size()).ok);
    strip(cut, out);
    CHECK(out == cut);

    // The builder's own: every float operation it decorates loses its mark, and only that.
    spv::Module b;
    const auto t_f32 = b.type_float(32);
    const auto t_void = b.type_void();
    const auto fn = b.begin_function(t_void, b.type_function(t_void, {}));
    b.label();
    const auto two = b.const_f32(2.0f);
    b.emit(spv::OpFAdd, t_f32, {b.emit(spv::OpFMul, t_f32, {two, two}), two});
    b.emit_void(spv::OpReturn, {});
    b.end_function();
    b.entry_point(spv::EmFragment, fn, "main", {});
    const Words lift = b.assemble();
    const Module lm = look(lift.data(), lift.size());
    CHECK(lm.ok && lm.model == kModelFragment && lm.marks == 2);
    strip(lift, out);
    CHECK(out.size() == lift.size() - 6 && look(out.data(), out.size()).marks == 0);

    if (g_failures) return 1;
    std::printf("fp contract: ok\n");
    return 0;
}
