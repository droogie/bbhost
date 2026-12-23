// Two draws over the whole screen made one (host/merge_draws.h): the second's
// pixel shader given the copy's colour, on small hand-made modules in the two
// forms the renderer has them in (the lift's, and DXC's) and in ones that the
// rewrite must leave alone. Each rewrite is valid SPIR-V; keeps every
// instruction of the shader where it was; stores the fetched texel, at least 0,
// beside the alpha it had; and takes an image whose texels do not reach that
// alpha. A refusal leaves the module as it was.
#include "gcn/spirv.h"
#include "host/merge_draws.h"

#include <spirv-tools/libspirv.hpp>

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

static int g_failures = 0;
#define CHECK(cond)                                                                                      \
    do {                                                                                                 \
        if (!(cond)) {                                                                                   \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s (%s)\n", __FILE__, __LINE__, #cond, g_case.c_str()); \
            ++g_failures;                                                                                \
        }                                                                                                \
    } while (0)

namespace {
using u32 = std::uint32_t;
std::string g_case;

spv_target_env env_of(const std::vector<u32>& m) { return m[1] >= 0x00010500u ? SPV_ENV_VULKAN_1_2 : SPV_ENV_VULKAN_1_0; }

std::vector<u32> assemble(const std::string& text, spv_target_env env) {
    spvtools::SpirvTools tools(env);
    std::string said;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& p, const char* m) { said += std::to_string(p.line) + ": " + m + "\n"; });
    std::vector<u32> m;
    if (!tools.Assemble(text, &m, SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS)) {
        std::fprintf(stderr, "%s: does not assemble: %s\n", g_case.c_str(), said.c_str());
        ++g_failures;
        return {};
    }
    return m;
}
bool valid(const std::vector<u32>& m) {
    spvtools::SpirvTools tools(env_of(m));
    std::string said;
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* t) { said += t; });
    const bool ok = tools.Validate(m);
    if (!ok) std::fprintf(stderr, "%s: %s\n", g_case.c_str(), said.c_str());
    return ok;
}

// A module's instructions, each as its words.
std::vector<std::vector<u32>> instructions(const std::vector<u32>& m) {
    std::vector<std::vector<u32>> out;
    for (std::size_t i = 5; i < m.size() && m[i] >> 16; i += m[i] >> 16) out.emplace_back(m.begin() + static_cast<std::ptrdiff_t>(i), m.begin() + static_cast<std::ptrdiff_t>(i + (m[i] >> 16)));
    return out;
}
u32 op_of(const std::vector<u32>& i) { return i[0] & 0xffff; }

// What the rewrite promises of `after`, made from `before`; `aside`: the control's.
void check_rewrite(const std::vector<u32>& before, const std::vector<u32>& after, u32 set, u32 binding, bool aside) {
    CHECK(valid(after));
    const auto was = instructions(before), is = instructions(after);
    // Every instruction it had, in its order; the entry point with more of an interface, the store with another value.
    std::size_t at = 0;
    std::vector<std::vector<u32>> added;
    std::vector<u32> old_store, new_store;
    for (const auto& i : is) {
        bool same = at < was.size() && i == was[at];
        if (!same && at < was.size() && op_of(i) == op_of(was[at])) {
            if (op_of(i) == spv::OpEntryPoint) same = i.size() > was[at].size() && std::equal(was[at].begin() + 1, was[at].end(), i.begin() + 1);
            if (op_of(i) == spv::OpStore && i[1] == was[at][1]) same = true, old_store = was[at], new_store = i;
        }
        if (same) ++at;
        else added.push_back(i);
    }
    CHECK(at == was.size());
    CHECK(old_store.size() == 3 && new_store.size() == 3);
    if (old_store.size() != 3 || new_store.size() != 3) return;
    std::map<u32, std::vector<u32>> def;
    std::map<u32, u32> in_set, in_binding;
    for (const auto& i : is) {
        if (op_of(i) == spv::OpDecorate && i.size() == 4 && i[2] == spv::DecDescriptorSet) in_set[i[1]] = i[3];
        if (op_of(i) == spv::OpDecorate && i.size() == 4 && i[2] == spv::DecBinding) in_binding[i[1]] = i[3];
        if (i.size() >= 3 && op_of(i) != spv::OpStore && op_of(i) != spv::OpDecorate && op_of(i) != spv::OpMemberDecorate) def[i[2]] = i;
    }
    const auto& both = def[new_store[2]];
    CHECK(both.size() == 7 && op_of(both) == spv::OpCompositeConstruct);
    if (both.size() != 7) return;
    const auto& alpha = def[both[6]];
    CHECK(alpha.size() == 5 && op_of(alpha) == spv::OpCompositeExtract && alpha[3] == old_store[2] && alpha[4] == 3);
    u32 fetch = 0;
    for (u32 c = 0; c < 3; ++c) {
        const auto& most = def[both[3 + c]];  // max(0, texel)
        CHECK(most.size() == 7 && op_of(most) == spv::OpExtInst && most[4] == spv::GlslNMax);
        if (most.size() != 7) return;
        CHECK(op_of(def[most[5]]) == spv::OpConstant && def[most[5]][3] == 0);
        const auto& texel = def[most[6]];
        CHECK(texel.size() == 5 && op_of(texel) == spv::OpCompositeExtract && texel[4] == c && (!fetch || texel[3] == fetch));
        fetch = texel.size() == 5 ? texel[3] : 0;
    }
    const auto& f = def[fetch];
    CHECK(f.size() == 7 && op_of(f) == spv::OpImageFetch && f[5] == spv::IoLod);
    if (f.size() != 7) return;
    const auto& image = def[f[3]];
    CHECK(op_of(image) == spv::OpLoad && in_set[image[3]] == set && in_binding[image[3]] == binding);
    int adds = 0;
    for (const auto& i : added) adds += op_of(i) == spv::OpIAdd;
    CHECK(adds == (aside ? 1 : 0));
}

// A second draw's shader: `body` computes %rgba, the entry point stores it. Three images, three samplers, a uniform
// buffer of floats (its member 0's element k), the texture coordinates.
struct Text {
    std::string body;
    std::string interface = "%uv %out";
    std::string decorations, globals, modes;
    std::string end = "OpStore %out %rgba\nOpReturn\n";
    bool import = true;
    bool all = false;  // the entry point names every variable (SPIR-V 1.4's rule)
};
std::string text_of(const Text& t) {
    std::string s = "OpCapability Shader\nOpCapability DerivativeControl\n";
    if (t.import) s += "%glsl = OpExtInstImport \"GLSL.std.450\"\n";
    s += "OpMemoryModel Logical GLSL450\nOpEntryPoint Fragment %main \"main\" " + t.interface + (t.all ? " %img0 %img1 %img2 %smp %cb" : "") + "\n";
    s += "OpExecutionMode %main OriginUpperLeft\n" + t.modes;
    s += "OpDecorate %uv Location 0\nOpDecorate %out Location 0\n";
    for (int k = 0; k < 3; ++k) s += "OpDecorate %img" + std::to_string(k) + " DescriptorSet 1\nOpDecorate %img" + std::to_string(k) + " Binding " + std::to_string(16 + k) + "\n";
    s += "OpDecorate %smp DescriptorSet 1\nOpDecorate %smp Binding 48\nOpDecorate %cb DescriptorSet 2\nOpDecorate %cb Binding 138\n"
         "OpDecorate %cb_t Block\nOpMemberDecorate %cb_t 0 Offset 0\nOpDecorate %floats ArrayStride 16\n" +
         t.decorations;
    s += R"(
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%v2 = OpTypeVector %float 2
%v3 = OpTypeVector %float 3
%v4 = OpTypeVector %float 4
%f0 = OpConstant %float 0
%f1 = OpConstant %float 1
%u0 = OpConstant %uint 0
%u1 = OpConstant %uint 1
%u2 = OpConstant %uint 2
%u8 = OpConstant %uint 8
%zero4 = OpConstantNull %v4
%zero2 = OpConstantComposite %v2 %f0 %f0
%floats = OpTypeArray %v4 %u8
%cb_t = OpTypeStruct %floats
%p_cb = OpTypePointer Uniform %cb_t
%p_f = OpTypePointer Uniform %float
%image = OpTypeImage %float 2D 0 0 0 1 Unknown
%sampler = OpTypeSampler
%sampled = OpTypeSampledImage %image
%p_image = OpTypePointer UniformConstant %image
%p_sampler = OpTypePointer UniformConstant %sampler
%p_in = OpTypePointer Input %v4
%p_out = OpTypePointer Output %v4
%img0 = OpVariable %p_image UniformConstant
%img1 = OpVariable %p_image UniformConstant
%img2 = OpVariable %p_image UniformConstant
%smp = OpVariable %p_sampler UniformConstant
%cb = OpVariable %p_cb Uniform
%uv = OpVariable %p_in Input
%out = OpVariable %p_out Output
)" + t.globals +
         "%main = OpFunction %void None %fn\n%entry = OpLabel\n" + t.body + t.end + "OpFunctionEnd\n";
    return s;
}

// A sample of image `k` at the texture coordinates; `at`: at a value of its own.
std::string sample(const std::string& to, int k, const std::string& at = "%st") {
    const std::string n = std::to_string(k);
    return to + "_i = OpLoad %image %img" + n + "\n" + to + "_s = OpLoad %sampler %smp\n" + to + "_c = OpSampledImage %sampled " + to + "_i " + to + "_s\n" + to +
           " = OpImageSampleExplicitLod %v4 " + to + "_c " + at + " Lod %f0\n";
}
const std::string kPlace = "%uv4 = OpLoad %v4 %uv\n%st = OpVectorShuffle %v2 %uv4 %uv4 0 1\n";
const std::string kFlag = "%flag_p = OpAccessChain %p_f %cb %u0 %u1 %u0\n%flag = OpLoad %float %flag_p\n%on = OpFOrdEqual %bool %flag %f1\n";

// The game's second draw: a colour of image `colour` under the constants' flag, the alpha from the depth through a table.
std::string second(int colour, int depth, int table) {
    return kPlace + kFlag + "OpSelectionMerge %join None\nOpBranchConditional %on %yes %no\n%yes = OpLabel\n" + sample("%c", colour) +
           "%cr = OpCompositeExtract %float %c 0\n%cg = OpCompositeExtract %float %c 1\n%cb_ = OpCompositeExtract %float %c 2\nOpBranch %join\n%no = OpLabel\nOpBranch "
           "%join\n%join = OpLabel\n%r = OpPhi %float %cr %yes %f0 %no\n%g = OpPhi %float %cg %yes %f0 %no\n%b = OpPhi %float %cb_ %yes %f0 %no\n" +
           sample("%d", depth) + "%d0 = OpCompositeExtract %float %d 0\n%look = OpCompositeConstruct %v2 %d0 %f0\n" + sample("%t", table, "%look") +
           "%t0 = OpCompositeExtract %float %t 0\n%k_p = OpAccessChain %p_f %cb %u0 %u2 %u0\n%k = OpLoad %float %k_p\n%a = OpExtInst %float %glsl Fma %t0 %k %f1\n";
}

void accepted(const std::string& name, const Text& t, u32 want, spv_target_env env = SPV_ENV_VULKAN_1_0) {
    g_case = name;
    const std::vector<u32> before = assemble(text_of(t), env);
    if (before.empty()) return;
    CHECK(valid(before));
    for (const bool aside : {false, true}) {
        std::vector<u32> m = before;
        u32 set = 0, binding = 0;
        std::string why;
        const bool ok = merge_draws::with_copy(m, set, binding, &why, aside);
        if (!ok) std::fprintf(stderr, "%s: refused: %s\n", name.c_str(), why.c_str());
        CHECK(ok && set == 1 && binding == want);
        if (ok) check_rewrite(before, m, set, binding, aside);
    }
}
void refused(const std::string& name, const Text& t, const std::string& want, bool check_valid = true) {
    g_case = name;
    const std::vector<u32> before = assemble(text_of(t), SPV_ENV_VULKAN_1_0);
    if (before.empty()) return;
    if (check_valid) CHECK(valid(before));
    std::vector<u32> m = before;
    u32 set = 77, binding = 77;
    std::string why;
    const bool ok = merge_draws::with_copy(m, set, binding, &why);
    CHECK(!ok && m == before && set == 77 && binding == 77);
    if (why.find(want) == std::string::npos) {
        std::fprintf(stderr, "%s: refused for \"%s\", not \"%s\"\n", name.c_str(), why.c_str(), want.c_str());
        ++g_failures;
    }
}
}  // namespace

int main() {
    const std::string put = "%rgba = OpCompositeConstruct %v4 %r %g %b %a\n";
    // The game's shapes: the colour's image first, and one where it comes last.
    {
        Text t;
        t.body = second(0, 1, 2) + put;
        accepted("the game's second draw", t, 16);
        t.all = true;
        accepted("SPIR-V 1.5: every variable named", t, 16, SPV_ENV_VULKAN_1_2);
        t.all = false;
        t.body = second(2, 0, 1) + put;
        accepted("the colour's image is the last", t, 18);
        // Its place on the screen read already, and the pointer type with it.
        t.body = second(0, 1, 2) + "%fc = OpLoad %v4 %frag\n%fx = OpCompositeExtract %float %fc 0\n%a_ = OpFAdd %float %a %fx\n%rgba = OpCompositeConstruct %v4 %r %g %b %a_\n";
        t.interface = "%uv %frag %out";
        t.decorations = "OpDecorate %frag BuiltIn FragCoord\n";
        t.globals = "%frag = OpVariable %p_in Input\n";
        accepted("a FragCoord of its own", t, 16);
    }
    // An image it reads for nothing, or not at all, will do as well.
    {
        Text t;
        t.body = kPlace + sample("%d", 1) + "%a = OpCompositeExtract %float %d 0\n%rgba = OpCompositeConstruct %v4 %f0 %f0 %f0 %a\n";
        accepted("an image it does not read", t, 16);
        t.import = false;
        accepted("no GLSL.std.450", t, 16);
        t.globals = "%int = OpTypeInt 32 1\n%v2int = OpTypeVector %int 2\n%p_in2 = OpTypePointer Input %v2\n";
        accepted("its integer types there", t, 16);
    }
    // The vector put together in other ways: the alpha alone is followed.
    {
        Text t;
        t.body = second(0, 1, 2) + "%rgb = OpCompositeConstruct %v3 %r %g %b\n%rgba = OpCompositeConstruct %v4 %rgb %a\n";
        accepted("a vector and a scalar", t, 16);
        t.body = second(0, 1, 2) + "%ba = OpCompositeConstruct %v2 %b %a\n%rgba = OpCompositeConstruct %v4 %r %g %ba\n";
        accepted("the alpha in a vector with a colour of its image", t, 16);
        t.body = second(0, 1, 2) + "%xa = OpCompositeConstruct %v2 %f0 %a\n%rgba = OpCompositeConstruct %v4 %r %g %xa\n";
        accepted("the alpha in a vector", t, 16);
        t.body = second(0, 1, 2) + "%xa = OpCompositeConstruct %v2 %f0 %a\n%rgba = OpCompositeConstruct %v4 %zero2 %xa\n";
        accepted("a constant vector and the alpha's", t, 16);
        t.body = second(0, 1, 2) + "%c_all = OpCompositeConstruct %v4 %r %g %b %b\n%x = OpCompositeInsert %v4 %a %c_all 3\n%rgba = OpCompositeInsert %v4 %r %x 0\n";
        accepted("the alpha put in", t, 16);
        t.body = second(0, 1, 2) + "%c_all = OpCompositeConstruct %v4 %r %g %b %b\n%rgba = OpCompositeInsert %v4 %a %c_all 2\n";
        accepted("a colour for the alpha: the depth's image is free", t, 17);
        t.body = second(0, 1, 2) + "%c_all = OpCompositeConstruct %v4 %r %g %b %b\n%aa = OpCompositeConstruct %v2 %f0 %a\n%rgba = OpVectorShuffle %v4 %c_all %aa 0 1 2 5\n";
        accepted("a shuffle of the two", t, 16);
        t.body = second(0, 1, 2) + "%c_all = OpCompositeConstruct %v4 %r %g %b %b\n%aa = OpCompositeConstruct %v2 %f0 %a\n%rgba = OpVectorShuffle %v4 %c_all %aa 5 1 2 0\n";
        accepted("a shuffle with a colour in the alpha", t, 17);
        t.body = kPlace + sample("%d", 1) + "%rgba = OpFMul %v4 %d %d\n";
        accepted("the whole vector from another image", t, 16);
        t.body = kPlace + sample("%c", 0) + sample("%d", 1) + sample("%e", 2) + "%rgba = OpFAdd %v4 %c %d\n";
        accepted("the whole vector from two of three", t, 18);
        t.body = kPlace + sample("%c", 0) + sample("%d", 1) + sample("%e", 2) + "%ce = OpFAdd %v4 %c %e\n%rgba = OpFAdd %v4 %ce %d\n";
        refused("the whole vector from all", t, "every image reaches");
    }
    // An id that has the number of an instruction or an index beside it: %80 comes from the colour's image, and NMax is
    // GLSL's 80; %3 too, and the alpha's place is 3.
    {
        Text t;
        t.body = kPlace + sample("%c", 0) + "%80 = OpCompositeExtract %float %c 0\n%3 = OpFMul %float %80 %80\n" + sample("%d", 1) +
                 "%d3 = OpCompositeExtract %float %d 3\n%a = OpExtInst %float %glsl NMax %d3 %f0\n%all = OpCompositeConstruct %v4 %80 %3 %f0 %f0\n%rgba = OpCompositeInsert %v4 %a "
                 "%all 3\n";
        accepted("ids that look like literals", t, 16);
    }
    // Ways from an image to the alpha that a look at the values alone would miss.
    {
        Text t;
        t.globals = "%p_var = OpTypePointer Function %float\n%p_vec = OpTypePointer Function %v4\n";
        const std::string vars = "%var = OpVariable %p_var Function\n%vec = OpVariable %p_vec Function\n";
        const std::string all = "%rgba = OpCompositeConstruct %v4 %f0 %f0 %f0 %a\n";
        t.body = vars + kPlace + sample("%c", 0) + sample("%d", 1) + sample("%e", 2) +
                 "%c0 = OpCompositeExtract %float %c 0\nOpStore %var %c0\n%v = OpLoad %float %var\n%d0 = OpCompositeExtract %float %d 0\n%a = OpFAdd %float %v %d0\n" + all;
        accepted("through a variable", t, 18);
        t.body = vars + kPlace + sample("%c", 0) + sample("%d", 1) + sample("%e", 2) +
                 "%c0 = OpCompositeExtract %float %c 0\n%at = OpConvertFToU %uint %c0\n%two = OpBitwiseAnd %uint %at %u1\n%to = OpAccessChain %p_var %vec %two\nOpStore %to %f1\n"
                 "%from = OpAccessChain %p_var %vec %u0\n%v = OpLoad %float %from\n%d0 = OpCompositeExtract %float %d 0\n%a = OpFAdd %float %v %d0\n" + all;
        accepted("through a variable's index", t, 18);
        t.body = kPlace + sample("%c", 0) + sample("%d", 1) + sample("%e", 2) +
                 "%c0 = OpCompositeExtract %float %c 0\n%less = OpFOrdLessThan %bool %c0 %f1\nOpSelectionMerge %join None\nOpBranchConditional %less %yes %join\n%yes = "
                 "OpLabel\nOpBranch %join\n%join = OpLabel\n%a0 = OpPhi %float %f0 %entry %f1 %yes\n%d0 = OpCompositeExtract %float %d 0\n%a = OpFAdd %float %a0 %d0\n" + all;
        accepted("by a branch", t, 18);
        t.body = kPlace + sample("%c", 0) + "%c0 = OpCompositeExtract %float %c 0\n%c1 = OpCompositeExtract %float %c 1\n%look = OpCompositeConstruct %v2 %c0 %c1\n" +
                 sample("%d", 1, "%look") + sample("%e", 2) + "%a = OpCompositeExtract %float %d 0\n" + all;
        accepted("by where another is read", t, 18);
    }
    // What it must leave alone.
    {
        Text t;
        t.body = second(0, 1, 2) + put;
        t.end = "OpSelectionMerge %rest None\nOpBranchConditional %on %drop %rest\n%drop = OpLabel\nOpKill\n%rest = OpLabel\nOpStore %out %rgba\nOpReturn\n";
        refused("a discard", t, "may leave a pixel out");
        t.end = "OpSelectionMerge %rest None\nOpBranchConditional %on %early %rest\n%early = OpLabel\nOpReturn\n%rest = OpLabel\nOpStore %out %rgba\nOpReturn\n";
        refused("a return before the store", t, "more than one return");
        t.end = "OpSelectionMerge %rest None\nOpBranchConditional %on %some %rest\n%some = OpLabel\nOpStore %out %rgba\nOpBranch %rest\n%rest = OpLabel\nOpReturn\n";
        refused("a store on one path", t, "not written on every path");
        t.end = "OpStore %out %zero4\nOpStore %out %rgba\nOpReturn\n";
        refused("two stores", t, "more than once");
        t.end = "%part = OpAccessChain %p_outf %out %u0\nOpStore %part %r\nOpReturn\n";
        t.globals = "%p_outf = OpTypePointer Output %float\n";
        refused("a store of one channel", t, "in parts");
        t.end = "OpStore %out %rgba\n%again = OpLoad %v4 %out\nOpReturn\n";
        refused("its output read back", t, "read back");
        t.end = "OpStore %out %rgba\nOpStore %deep %r\nOpReturn\n";
        t.globals = "%p_outf = OpTypePointer Output %float\n%deep = OpVariable %p_outf Output\n";
        t.interface = "%uv %out %deep";
        t.decorations = "OpDecorate %deep BuiltIn FragDepth\n";
        t.modes = "OpExecutionMode %main DepthReplacing\n";
        refused("a depth of its own", t, "writes a depth");
        t = Text();
        t.body = second(0, 1, 2) + put + "%group = OpDPdxFine %float %a\n";
        accepted("a derivative", t, 16);
        t.body = kPlace + "%rgba = OpImageRead %v4 %zero2 %zero2\n";
        refused("an instruction it does not know", t, "does not know", false);
        t.body = second(0, 1, 2) + put;
        t.end = "OpStore %out %rgba\nOpStore %mem %f0\nOpReturn\n";
        t.globals = "%p_st = OpTypePointer StorageBuffer %float\n%mem = OpVariable %p_st StorageBuffer\n";
        refused("a store to memory", t, "writes memory", false);
    }
    g_case = "not a module";
    std::vector<u32> none = {1, 2, 3};
    u32 set = 0, binding = 0;
    CHECK(!merge_draws::with_copy(none, set, binding));
    g_case = "the switch";
    CHECK(merge_draws::mode_of(nullptr) == merge_draws::kDefault && merge_draws::mode_of("") == merge_draws::kDefault);
    CHECK(merge_draws::mode_of("0") == merge_draws::kApart && merge_draws::mode_of("1") == merge_draws::kMerged);
    CHECK(merge_draws::mode_of("compare") == merge_draws::kCompare);
    if (g_failures) {
        std::fprintf(stderr, "merge_draws_test: %d failures\n", g_failures);
        return 1;
    }
    std::puts("merge_draws_test: ok");
    return 0;
}
