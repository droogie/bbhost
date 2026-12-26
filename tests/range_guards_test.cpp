// range_guards (gcn/range_guards.h) against what a shader does: each one is run
// before and behind the pass on inputs made up from a seed (spirv_run.h), and
// what it writes has to be the same, bit for bit but for the sign of a zero:
// with products in which a 0 wins, as the lights are written for, and in plain
// arithmetic, unless the shader multiplied a 0 by an infinity or a NaN there
// (what then comes of its NaN is a 0's now).
//
// First lights written for a rule each - what goes behind a branch, and what
// looks as if it could and may not - then, with the dump (BBHOST_APP0), every
// pixel program of the game for two devices.
#include "game_shaders.h"
#include "spirv_run.h"

#include "gcn/masked_writes.h"
#include "gcn/range_guards.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <spirv-tools/libspirv.hpp>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
}

// a..h are eight inputs, two lights' worth; %f0 %f1 %fh %fm are 0, 1, 0.5 and -1,
// %h0 is a half's 0, %none is undefined. A body ends in the function's end and stores to %out and %out2
// (floats).
const char* const kHead = R"(
OpCapability Shader
OpCapability DerivativeControl
OpCapability Float16
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %main "main" %in %out %out2 %lights %picture %filter
OpExecutionMode %main OriginUpperLeft
OpDecorate %in Location 0
OpDecorate %out Location 0
OpDecorate %out2 Location 1
OpDecorate %numbers ArrayStride 4
OpDecorate %table Block
OpMemberDecorate %table 0 Offset 0
OpDecorate %lights DescriptorSet 0
OpDecorate %lights Binding 0
OpDecorate %picture DescriptorSet 0
OpDecorate %picture Binding 1
OpDecorate %filter DescriptorSet 0
OpDecorate %filter Binding 2
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%f32 = OpTypeFloat 32
%f16 = OpTypeFloat 16
%f32x2 = OpTypeVector %f32 2
%f32x4 = OpTypeVector %f32 4
%eight = OpConstant %u32 8
%inputs = OpTypeArray %f32 %eight
%pin = OpTypePointer Input %inputs
%pin1 = OpTypePointer Input %f32
%pout = OpTypePointer Output %f32
%numbers = OpTypeRuntimeArray %f32
%table = OpTypeStruct %numbers
%ptable = OpTypePointer StorageBuffer %table
%pnumber = OpTypePointer StorageBuffer %f32
%image = OpTypeImage %f32 2D 0 0 0 1 Unknown
%sampler = OpTypeSampler
%sampled = OpTypeSampledImage %image
%pimage = OpTypePointer UniformConstant %image
%psampler = OpTypePointer UniformConstant %sampler
%in = OpVariable %pin Input
%out = OpVariable %pout Output
%out2 = OpVariable %pout Output
%lights = OpVariable %ptable StorageBuffer
%picture = OpVariable %pimage UniformConstant
%filter = OpVariable %psampler UniformConstant
%none = OpUndef %f32
%f0 = OpConstant %f32 0
%f1 = OpConstant %f32 1
%fh = OpConstant %f32 0.5
%fm = OpConstant %f32 -1
%h0 = OpConstant %f16 0
%u0 = OpConstant %u32 0
%u1 = OpConstant %u32 1
%u2 = OpConstant %u32 2
%u3 = OpConstant %u32 3
%u4 = OpConstant %u32 4
%u5 = OpConstant %u32 5
%u6 = OpConstant %u32 6
%u7 = OpConstant %u32 7
)";
const char* const kMain = R"(
%main = OpFunction %void None %fn
%entry = OpLabel
%pa = OpAccessChain %pin1 %in %u0
%pb = OpAccessChain %pin1 %in %u1
%pc = OpAccessChain %pin1 %in %u2
%pd = OpAccessChain %pin1 %in %u3
%pe = OpAccessChain %pin1 %in %u4
%pf = OpAccessChain %pin1 %in %u5
%pg = OpAccessChain %pin1 %in %u6
%ph = OpAccessChain %pin1 %in %u7
%a = OpLoad %f32 %pa
%b = OpLoad %f32 %pb
%c = OpLoad %f32 %pc
%d = OpLoad %f32 %pd
%e = OpLoad %f32 %pe
%f = OpLoad %f32 %pf
%g = OpLoad %f32 %pg
%h = OpLoad %f32 %ph
)";
const char* const kEnd = R"(
OpReturn
OpFunctionEnd
)";

// The lines of a body that are none of SPIR-V's:
//   work NAME FROM N      N operations in a row, from %FROM on: %NAME
//   fade NAME A B         a light's fading, 0 out of its range: %NAME = 1 - clamp(A * A * B, 0, 1) (3 operations and one more)
//   lamp NAME A B FROM N  the two, and their product %NAME; the fading is %NAME_fade, the work %NAME_work
std::string spelled(const std::string& body) {
    std::istringstream lines(body);
    std::string r, line;
    const auto work = [&](const std::string& name, const std::string& from, int n) {
        std::string at = "%" + from;
        for (int k = 0; k < n; ++k) {
            const std::string id = k + 1 < n ? "%" + name + "_" + std::to_string(k) : "%" + name;
            r += id + (k % 2 ? " = OpFMul %f32 " : " = OpFAdd %f32 ") + at + (k % 3 ? " %a\n" : " %fh\n");
            at = id;
        }
    };
    const auto fade = [&](const std::string& name, const std::string& a, const std::string& b) {
        r += "%" + name + "_1 = OpFMul %f32 %" + a + " %" + a + "\n%" + name + "_2 = OpFMul %f32 %" + name + "_1 %" + b + "\n%" + name + "_3 = OpExtInst %f32 %glsl FClamp %" + name + "_2 %f0 %f1\n%" + name +
             " = OpFSub %f32 %f1 %" + name + "_3\n";
    };
    while (std::getline(lines, line)) {
        std::istringstream words(line);
        std::string what, name, a, b, from;
        int n = 0;
        words >> what;
        if (what == "work" && words >> name >> from >> n) work(name, from, n);
        else if (what == "fade" && words >> name >> a >> b) fade(name, a, b);
        else if (what == "lamp" && words >> name >> a >> b >> from >> n) {
            fade(name + "_fade", a, b);
            work(name + "_work", from, n);
            r += "%" + name + " = OpFMul %f32 %" + name + "_work %" + name + "_fade\n";
        } else r += line + "\n";
    }
    return r;
}

std::vector<std::uint32_t> assemble(const std::string& text, const std::string& what) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& at, const char* m) {
        std::fprintf(stderr, "%s: line %zu: %s\n", what.c_str(), at.line, m);
    });
    std::vector<std::uint32_t> words;
    if (!tools.Assemble(text, &words)) fail(what + ": the test's own text does not assemble");
    return words;
}

bool valid(const std::vector<std::uint32_t>& words, const std::string& what) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* m) { std::fprintf(stderr, "%s: %s\n", what.c_str(), m); });
    spvtools::ValidatorOptions options;
    options.SetScalarBlockLayout(true);
    return tools.Validate(words.data(), words.size(), options);
}

// What a run lets one see: its stores in their order, and all else by kind and place.
struct Seen {
    std::uint32_t kind, key;
    std::vector<spirv_run::Bits> v;
};
std::vector<Seen> seen(const spirv_run::Log& l) {
    std::vector<Seen> r;
    std::uint32_t stores = 0;
    for (const spirv_run::Event& e : l.events) {
        if (e.kind == spirv_run::kBranch || e.kind == spirv_run::kAddress) continue;
        r.push_back({e.kind, e.kind == spirv_run::kStore ? stores++ : e.kind == spirv_run::kEnd ? 0 : e.key, {l.values.begin() + e.first, l.values.begin() + e.first + e.size}});
    }
    std::stable_sort(r.begin(), r.end(), [](const Seen& a, const Seen& b) { return a.kind != b.kind ? a.kind < b.kind : a.key < b.key; });
    return r;
}
bool is_nan(spirv_run::Bits b) { return (b & 0x7fffffff) > 0x7f800000; }
std::string difference(const std::vector<Seen>& a, const std::vector<Seen>& b, bool lost) {
    if (a.size() != b.size()) return std::to_string(b.size()) + " things to be seen, not " + std::to_string(a.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].kind != b[i].kind || a[i].key != b[i].key || a[i].v.size() != b[i].v.size()) return std::string("another ") + spirv_run::name_of(a[i].kind);
        for (std::size_t k = 0; k < a[i].v.size(); ++k) {
            const spirv_run::Bits p = a[i].v[k], q = b[i].v[k];
            if (p == q) continue;
            // (the first is where the store goes)
            if (a[i].kind == spirv_run::kStore && k > 0 && (((p | q) & 0x7fffffff) == 0 || (is_nan(p) && is_nan(q)) || lost)) continue;
            char t[120];
            std::snprintf(t, sizeof(t), "%s %u, value %zu is %llx, not %llx", spirv_run::name_of(a[i].kind), a[i].key, k, static_cast<unsigned long long>(q), static_cast<unsigned long long>(p));
            return t;
        }
    }
    return "";
}

// The ways a run took.
std::vector<spirv_run::Bits> ways(const spirv_run::Log& l) {
    std::vector<spirv_run::Bits> r;
    for (const spirv_run::Event& e : l.events) {
        if (e.kind == spirv_run::kBranch) r.push_back(l.values[e.first]);
    }
    return r;
}
// Whether a module does the same whatever stands in what is undefined.
bool settled(spirv_run::Machine& m, std::uint64_t seed, const std::vector<char>& live) {
    const spirv_run::Log& l = m.run(seed, live);
    const std::vector<Seen> x = seen(l);
    const std::vector<spirv_run::Bits> way = ways(l);
    m.undefined_is_0 = true;
    const bool same = ways(m.run(seed, live)) == way && difference(x, seen(l), false).empty();
    m.undefined_is_0 = false;
    return same;
}

struct Ran {
    std::string bad;      // the first difference
    int in = 0, past = 0;  // runs that took every branch of the pass's, and none
    int lost = 0;          // plain ones with a 0 times an infinity or a NaN
    int steps_in = 0, steps_past = 1 << 30;  // the longest and the shortest
};
Ran compare(const std::vector<std::uint32_t>& before, const gcn::RangeGuards& r, int runs, std::uint64_t seed) {
    Ran all;
    spirv_run::Machine a(before), b(r.spirv);
    const std::vector<char> live = a.live();
    for (int plain = 0; plain < 2; ++plain) {
        a.zero_wins = b.zero_wins = !plain;
        for (int k = 0; k < runs; ++k) {
            a.small = b.small = k % 4 == 3;
            const spirv_run::Log& first = a.run(seed + static_cast<std::uint64_t>(k) * 7919, live);
            const bool lost = plain && first.lost > 0;
            all.lost += lost;
            const std::vector<Seen> x = seen(first);
            const spirv_run::Log& l = b.run(seed + static_cast<std::uint64_t>(k) * 7919, live);
            if (const std::string d = difference(x, seen(l), lost); !d.empty()) {
                all.bad = std::string(plain ? "in plain arithmetic" : "where a 0 wins") + ", run " + std::to_string(k) + ": " + d;
                return all;
            }
            bool some = false, none = true;
            for (const spirv_run::Event& e : l.events) {
                if (e.kind != spirv_run::kBranch || l.values[e.first + 1] != 2) continue;  // (the guards')
                (l.values[e.first] ? none : some) = l.values[e.first] ? false : true;
            }
            if (!some) ++all.in, all.steps_in = std::max(all.steps_in, l.steps);
            if (none) ++all.past, all.steps_past = std::min(all.steps_past, l.steps);
            const std::uint64_t s = seed + static_cast<std::uint64_t>(k) * 7919;
            if (!settled(b, s, live) && settled(a, s, live)) {
                all.bad = "run " + std::to_string(k) + " goes by what is undefined";
                return all;
            }
        }
    }
    return all;
}

struct Guard {
    int factors, behind, inside;
};
struct Rule {
    const char* name;
    std::vector<Guard> guards;  // expected; none: nothing worth a branch
    const char* body;
    bool around = true;
    int ifs = 0;  // behind the pass, the guards among them; 0: not counted
};

const std::vector<Rule> kRules = {
    // The work, and the product with the fading.
    {"a light out of its range", {{1, 45, -1}}, R"(
lamp one a b c 44
OpStore %out %one)"},
    {"too little for a branch", {}, R"(
lamp one a b c 38
OpStore %out %one)"},
    {"just enough", {{1, 40, -1}}, R"(
lamp one a b c 39
OpStore %out %one)"},
    {"what is wanted without the light", {}, R"(
lamp one a b c 44
OpStore %out2 %one_work
OpStore %out %one)"},
    // A root and a division are four operations, a power nine; an absolute value is none.
    {"dear work", {{1, 40, -1}}, R"(
fade one a b
work light c 22
%root = OpExtInst %f32 %glsl Sqrt %light
%part = OpFDiv %f32 %root %d
%size = OpExtInst %f32 %glsl FAbs %part
%shine = OpExtInst %f32 %glsl Pow %size %e
%lit = OpFMul %f32 %shine %one
OpStore %out %lit)"},
    {"what nobody reads", {{1, 45, -1}}, R"(
lamp one a b c 44
%dead = OpFMul %f32 %one_work %d
OpStore %out %one)"},
    // %shared stays, as does what it takes.
    {"what another reads as well", {{1, 43, -1}}, R"(
work shared c 30
lamp one a b shared 42
OpStore %out2 %shared
OpStore %out %one)"},
    {"a max with 0", {{1, 45, -1}}, R"(
%facing = OpExtInst %f32 %glsl FMax %b %f0
work light c 44
%lit = OpFMul %f32 %facing %light
OpStore %out %lit)"},
    {"a max with 0 the other way round", {{1, 45, -1}}, R"(
%facing = OpExtInst %f32 %glsl NMax %f0 %b
work light c 44
%lit = OpFMul %f32 %facing %light
OpStore %out %lit)"},
    {"a clamp from 0", {{1, 45, -1}}, R"(
%facing = OpExtInst %f32 %glsl NClamp %b %f0 %fh
work light c 44
%lit = OpFMul %f32 %light %facing
OpStore %out %lit)"},
    {"a clamp from more than 0", {}, R"(
%facing = OpExtInst %f32 %glsl FClamp %b %fh %f1
work light c 44
%lit = OpFMul %f32 %light %facing
OpStore %out %lit)"},
    {"a max with more than 0", {}, R"(
%facing = OpExtInst %f32 %glsl FMax %b %fh
work light c 44
%lit = OpFMul %f32 %facing %light
OpStore %out %lit)"},
    // 1 - x for an x that never is 1.
    {"1 minus a clamp to a half", {}, R"(
%part = OpExtInst %f32 %glsl FClamp %b %f0 %fh
%rest = OpFSub %f32 %f1 %part
work light c 44
%lit = OpFMul %f32 %rest %light
OpStore %out %lit)"},
    // Halves are left alone.
    {"a max with 0 in halves", {}, R"(
%half = OpFConvert %f16 %b
%facing = OpExtInst %f16 %glsl FMax %half %h0
work light c 44
%soft = OpFConvert %f16 %light
%p = OpFMul %f16 %soft %facing
%lit = OpFConvert %f32 %p
OpStore %out %lit)"},
    {"-1 minus a clamp", {}, R"(
%part = OpExtInst %f32 %glsl FClamp %b %f0 %f1
%rest = OpFSub %f32 %fm %part
work light c 44
%lit = OpFMul %f32 %rest %light
OpStore %out %lit)"},
    {"1 minus a root", {{1, 45, -1}}, R"(
%part = OpExtInst %f32 %glsl FClamp %b %f0 %f1
%root = OpExtInst %f32 %glsl Sqrt %part
%rest = OpFSub %f32 %f1 %root
work light c 44
%lit = OpFMul %f32 %rest %light
OpStore %out %lit)"},
    // One of two fadings, by a condition: both can be 0. One of a fading and anything else hardly ever is.
    {"one of two fadings", {{1, 45, -1}}, R"(
fade one a b
fade two a d
%m = OpFOrdLessThan %bool %e %f0
%s = OpSelect %f32 %m %one %two
work light c 44
%lit = OpFMul %f32 %s %light
OpStore %out %lit)"},
    {"one of two fadings by an if", {{1, 45, -1}}, R"(
fade one a b
fade two a d
%m = OpFOrdLessThan %bool %e %f0
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%s = OpPhi %f32 %one %then %two %else
work light c 44
%lit = OpFMul %f32 %s %light
OpStore %out %lit)"},
    {"a fading or something else", {}, R"(
fade one a b
%m = OpFOrdLessThan %bool %e %f0
%s = OpSelect %f32 %m %one %d
work light c 44
%lit = OpFMul %f32 %s %light
OpStore %out %lit)"},
    {"a fading or something else by an if", {}, R"(
fade one a b
%m = OpFOrdLessThan %bool %e %f0
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%s = OpPhi %f32 %one %then %d %else
work light c 44
%lit = OpFMul %f32 %s %light
OpStore %out %lit)"},
    // The game's multiply: 0 where either operand is.
    {"the game's own multiply", {{1, 48, -1}}, R"(
fade one a b
work light c 44
%s0 = OpExtInst %f32 %glsl FAbs %one
%s1 = OpExtInst %f32 %glsl FAbs %light
%s2 = OpExtInst %f32 %glsl FMin %s0 %s1
%is = OpFOrdEqual %bool %s2 %f0
%p = OpFMul %f32 %one %light
%lit = OpSelect %f32 %is %f0 %p
OpStore %out %lit)"},
    // Neither the light nor the product by itself, but the sum with something else has to stay.
    {"a sum with another light", {{1, 45, -1}}, R"(
lamp one a b c 44
%sum = OpFAdd %f32 %one %d
OpStore %out %sum)"},
    {"a multiply-add", {{1, 44, -1}}, R"(
fade one a b
work light c 44
%lit = OpExtInst %f32 %glsl Fma %one %light %d
OpStore %out %lit)"},
    {"a multiply-add of nothing more", {{1, 45, -1}}, R"(
fade one a b
work light c 44
%lit = OpExtInst %f32 %glsl Fma %light %one %f0
OpStore %out %lit)"},
    // The light's 0 on its way through each kind of operation that keeps it: %more goes as well.
    {"what a 0 stays a 0 in", {{1, 61, -1}}, R"(
lamp one a b c 20
%n1 = OpFNegate %f32 %one
%n2 = OpExtInst %f32 %glsl FAbs %n1
%n3 = OpExtInst %f32 %glsl Sqrt %n2
%m = OpFOrdLessThan %bool %d %f0
%n4 = OpSelect %f32 %m %n3 %one
%n5 = OpFSub %f32 %n4 %n1
%n6 = OpExtInst %f32 %glsl Fma %n5 %e %n4
%n7 = OpExtInst %f32 %glsl Fma %f %n6 %n5
work more e 30
%s = OpFMul %f32 %n7 %more
OpStore %out %s)"},
    // And where it is none any more: nothing but the light goes, none of the works.
    {"what a 0 does not stay a 0 in", {{1, 45, -1}}, R"(
lamp one a b c 44
%m = OpFOrdLessThan %bool %d %f0
%x1 = OpExtInst %f32 %glsl FMin %one %d
%x2 = OpExtInst %f32 %glsl FMax %d %one
%x3 = OpSelect %f32 %m %one %d
%x4 = OpFSub %f32 %d %one
%x5 = OpExtInst %f32 %glsl Fma %one %e %d
work w1 c 5
work w2 d 5
work w3 e 5
work w4 f 5
work w5 g 5
%y1 = OpFMul %f32 %x1 %w1
%y2 = OpFMul %f32 %x2 %w2
%y3 = OpFMul %f32 %x3 %w3
%y4 = OpFMul %f32 %x4 %w4
%y5 = OpFMul %f32 %x5 %w5
%s1 = OpFAdd %f32 %y1 %y2
%s2 = OpFAdd %f32 %y3 %y4
%s3 = OpFAdd %f32 %s1 %s2
%s4 = OpFAdd %f32 %s3 %y5
OpStore %out %s4)"},
    // What a division, an inverse root, a power or its bits make of a 0 depends on its sign.
    {"what tells one 0 from the other", {}, R"(
fade one a b
work light c 44
%lit = OpFMul %f32 %one %light
%far = OpFDiv %f32 %d %lit
OpStore %out %far)"},
    {"an inverse root of a 0", {}, R"(
fade one a b
work light c 44
%lit = OpFMul %f32 %one %light
%far = OpExtInst %f32 %glsl InverseSqrt %lit
OpStore %out %far)"},
    {"a power of a 0", {}, R"(
fade one a b
work light c 44
%lit = OpFMul %f32 %one %light
%far = OpExtInst %f32 %glsl Pow %lit %d
OpStore %out %far)"},
    {"the bits of a 0", {}, R"(
fade one a b
work light c 44
%lit = OpFMul %f32 %one %light
%bits = OpBitcast %u32 %lit
%some = OpConvertUToF %f32 %bits
OpStore %out %some)"},
    // Two lights, and what only they read: the outer branch is past both.
    {"two lights", {{1, 45, 2}, {1, 45, 2}, {2, 51, -1}}, R"(
work material c 50
lamp one a b material 44
lamp two d e material 44
%sum = OpFAdd %f32 %one %two
OpStore %out %sum)"},
    {"two lights without the outer branch", {{1, 45, -1}, {1, 45, -1}}, R"(
work material c 50
lamp one a b material 44
lamp two d e material 44
%sum = OpFAdd %f32 %one %two
OpStore %out %sum)", false},
    {"two lights and little they share", {{1, 45, -1}, {1, 45, -1}}, R"(
work material c 20
lamp one a b material 44
lamp two d e material 44
%sum = OpFAdd %f32 %one %two
OpStore %out %sum)"},
    {"two lights on a surface that is wanted anyway", {{1, 45, -1}, {1, 45, -1}}, R"(
work material c 50
lamp one a b material 44
lamp two d e material 44
%sum = OpFAdd %f32 %one %two
OpStore %out2 %material
OpStore %out %sum)"},
    // The one that leaves out more is the first.
    {"a small light and a large one", {{1, 51, -1}, {1, 45, -1}}, R"(
lamp one a b c 44
lamp two d e c 50
%sum = OpFAdd %f32 %one %two
OpStore %out %sum)"},
    // %both goes with the first light; the second has not enough left without it.
    {"a part both lights need", {{1, 98, -1}}, R"(
fade one a b
fade two d e
work first c 50
work both c 44
work second c 44
%x = OpFMul %f32 %first %one
%y0 = OpFMul %f32 %both %one
%y = OpFMul %f32 %y0 %two
%z = OpFMul %f32 %second %two
%s0 = OpFAdd %f32 %x %y
%sum = OpFAdd %f32 %s0 %z
OpStore %out %sum)"},
    // One light's two values, 0 together: neither alone leaves out much.
    {"a light of two parts", {{2, 53, -1}}, R"(
fade one a b
fade facing b a
work base c 20
work soft base 15
work hard base 15
%s = OpFMul %f32 %soft %one
%t = OpFMul %f32 %hard %facing
%sum = OpFAdd %f32 %s %t
OpStore %out %sum)"},
    {"a light of two parts, the second of fewer words", {{2, 53, -1}}, R"(
fade one a b
%turned = OpFNegate %f32 %b
%facing = OpExtInst %f32 %glsl FMax %turned %f0
work base c 20
work soft base 15
work hard base 15
%s = OpFMul %f32 %soft %one
%t = OpFMul %f32 %hard %facing
%sum = OpFAdd %f32 %s %t
OpStore %out %sum)"},
    {"a light of two parts, the second of more words", {{2, 53, -1}}, R"(
%turned = OpFNegate %f32 %b
%facing = OpExtInst %f32 %glsl FMax %turned %f0
fade one a b
work base c 20
work soft base 15
work hard base 15
%s = OpFMul %f32 %soft %one
%t = OpFMul %f32 %hard %facing
%sum = OpFAdd %f32 %s %t
OpStore %out %sum)"},
    // The first part's result is read before the second one's fading and %late are there: the guard waits for both.
    {"a light of two parts, the second further down", {{2, 62, -1}}, R"(
fade one a b
work base c 20
work soft base 15
%s = OpFMul %f32 %soft %one
%x = OpFAdd %f32 %s %d
fade facing b a
%late = OpFMul %f32 %d %e
work hard late 25
%t = OpFMul %f32 %hard %facing
%sum = OpFAdd %f32 %x %t
OpStore %out2 %late
OpStore %out %sum)"},
    // Both parts go into multiply-adds, which stay: nothing behind the branch reads the second fading, only the test does.
    {"a light of two parts, each in a multiply-add", {{2, 50, -1}}, R"(
fade one a b
work base c 20
work soft base 15
%s = OpExtInst %f32 %glsl Fma %soft %one %d
fade facing b a
work hard base 15
%sum = OpExtInst %f32 %glsl Fma %hard %facing %s
OpStore %out %sum)"},
    // As before, but of two lights: they are 0 in different places.
    {"parts of two lights", {}, R"(
fade one a b
%facing = OpExtInst %f32 %glsl FMax %d %f0
work base c 20
work soft base 15
work hard base 15
%s = OpFMul %f32 %soft %one
%t = OpFMul %f32 %hard %facing
%sum = OpFAdd %f32 %s %t
OpStore %out %sum)"},
    // A spot's cone times its range, for each of its two parts: the products are 0 more often than the cone.
    {"a spot's cone and its range", {{2, 63, -1}}, R"(
%cone = OpExtInst %f32 %glsl FClamp %b %f0 %f1
fade near a b
fade far a d
%p = OpFMul %f32 %cone %near
%q = OpFMul %f32 %cone %far
work soft c 30
work hard d 30
%s = OpFMul %f32 %soft %p
%t = OpFMul %f32 %hard %q
%sum = OpFAdd %f32 %s %t
OpStore %out %sum)"},
    // Two ranges of nothing in common but the cone.
    {"a spot of two ranges", {{2, 63, -1}}, R"(
%cone = OpExtInst %f32 %glsl FClamp %b %f0 %f1
fade near a e
fade far d f
%p = OpFMul %f32 %cone %near
%q = OpFMul %f32 %cone %far
work soft c 30
work hard c 30
%s = OpFMul %f32 %soft %p
%t = OpFMul %f32 %hard %q
%sum = OpFAdd %f32 %s %t
OpStore %out %sum)"},
    {"a spot of two ranges, and a glow by its cone alone", {{2, 63, -1}}, R"(
%cone = OpExtInst %f32 %glsl FClamp %b %f0 %f1
fade near a e
fade far d f
%p = OpFMul %f32 %cone %near
%q = OpFMul %f32 %cone %far
work soft c 30
work hard c 30
work glow g 3
%s = OpFMul %f32 %soft %p
%t = OpFMul %f32 %hard %q
%u = OpFMul %f32 %glow %cone
%two = OpFAdd %f32 %s %t
%sum = OpFAdd %f32 %two %u
OpStore %out %sum)"},
    // The same with a third part the cone does not end: both together would leave out a little more, and the cone alone
    // too, but they are 0 in fewer places.
    {"a spot and its halo", {{2, 63, -1}}, R"(
%cone = OpExtInst %f32 %glsl FClamp %b %f0 %f1
fade near a b
fade far a d
%p = OpFMul %f32 %cone %near
%q = OpFMul %f32 %cone %far
work soft c 30
work hard d 30
work halo e 6
%s = OpFMul %f32 %soft %p
%t = OpFMul %f32 %hard %q
%u = OpFMul %f32 %halo %near
%two = OpFAdd %f32 %s %t
%sum = OpFAdd %f32 %two %u
OpStore %out %sum)"},
    // %p and %two together leave out nearly as much as %one does alone, but where %one is 0 only %p is as well.
    {"a light with a cone in it, and another one", {{1, 108, -1}, {1, 51, -1}}, R"(
fade one a b
fade cone d e
fade two e d
%p = OpFMul %f32 %one %cone
work spot c 40
work glow c 60
work other c 50
%x = OpFMul %f32 %spot %p
%y = OpFMul %f32 %glow %one
%z = OpFMul %f32 %other %two
%s = OpFAdd %f32 %x %y
%sum = OpFAdd %f32 %s %z
OpStore %out %sum)"},
    // The colour of two pictures says what a surface does with the light, not whether there is one.
    {"a value two pictures decide", {}, R"(
%i = OpLoad %image %picture
%z = OpLoad %sampler %filter
%both = OpSampledImage %sampled %i %z
%at = OpCompositeConstruct %f32x2 %a %b
%there = OpCompositeConstruct %f32x2 %b %a
%p = OpImageSampleExplicitLod %f32x4 %both %at Lod %f0
%q = OpImageSampleExplicitLod %f32x4 %both %there Lod %f0
%px = OpCompositeExtract %f32 %p 0
%qx = OpCompositeExtract %f32 %q 0
%m = OpFSub %f32 %px %qx
%shine = OpExtInst %f32 %glsl FMax %m %f0
work light c 44
%lit = OpFMul %f32 %light %shine
OpStore %out %lit)"},
    {"a value the depth decides", {{1, 45, -1}}, R"(
%i = OpLoad %image %picture
%z = OpLoad %sampler %filter
%both = OpSampledImage %sampled %i %z
%at = OpCompositeConstruct %f32x2 %a %b
%p = OpImageSampleExplicitLod %f32x4 %both %at Lod %f0
%px = OpCompositeExtract %f32 %p 0
fade one px b
work light c 44
%lit = OpFMul %f32 %light %one
OpStore %out %lit)"},
    // The picture in the light goes behind the branch with it; what goes along is made anew inside.
    {"a picture in the light", {{1, 53, -1}}, R"(
%i = OpLoad %image %picture
%z = OpLoad %sampler %filter
%both = OpSampledImage %sampled %i %z
%at = OpCompositeConstruct %f32x2 %a %b
%there = OpCompositeConstruct %f32x2 %b %a
%p = OpImageSampleExplicitLod %f32x4 %both %at Lod %f0
%q = OpImageSampleExplicitLod %f32x4 %both %there Lod %f0
%px = OpCompositeExtract %f32 %p 0
%qx = OpCompositeExtract %f32 %q 1
fade one a b
work light qx 44
%lit = OpFMul %f32 %light %one
OpStore %out2 %px
OpStore %out %lit)"},
    // Nobody else reads the picture: it is not even looked up outside.
    {"a picture for the light alone", {{1, 53, -1}}, R"(
%i = OpLoad %image %picture
%z = OpLoad %sampler %filter
%both = OpSampledImage %sampled %i %z
%at = OpCompositeConstruct %f32x2 %b %a
%q = OpImageSampleExplicitLod %f32x4 %both %at Lod %f0
%qx = OpCompositeExtract %f32 %q 1
fade one a b
work light qx 44
%lit = OpFMul %f32 %light %one
OpStore %out %lit)"},
    // Looked up in an if, and read by both parts of it: no picture leaves an if.
    {"a picture in an if", {{1, 53, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
%i = OpLoad %image %picture
%z = OpLoad %sampler %filter
%both = OpSampledImage %sampled %i %z
%at = OpCompositeConstruct %f32x2 %a %b
%there = OpCompositeConstruct %f32x2 %b %a
%p = OpImageSampleExplicitLod %f32x4 %both %at Lod %f0
%q = OpImageSampleExplicitLod %f32x4 %both %there Lod %f0
%px = OpCompositeExtract %f32 %p 0
%qx = OpCompositeExtract %f32 %q 1
work light qx 44
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %light %then %f1 %entry
%stay = OpPhi %f32 %px %then %f0 %entry
%lit = OpFMul %f32 %some %one
OpStore %out2 %stay
OpStore %out %lit)"},
    // A sample that finds its own level reads the neighbouring pixels: it stays in front of the branch, the rest goes.
    {"a picture that looks at the neighbours", {{1, 45, -1}}, R"(
%i = OpLoad %image %picture
%z = OpLoad %sampler %filter
%both = OpSampledImage %sampled %i %z
%at = OpCompositeConstruct %f32x2 %a %b
%q = OpImageSampleImplicitLod %f32x4 %both %at
%qx = OpCompositeExtract %f32 %q 1
fade one a b
work light qx 44
%lit = OpFMul %f32 %light %one
OpStore %out %lit)"},
    // A light's numbers read from its table inside the light alone.
    {"a number from the light's table", {{1, 46, -1}}, R"(
%where = OpAccessChain %pnumber %lights %u0 %u5
%number = OpLoad %f32 %where
%strong = OpFMul %f32 %number %d
fade one a b
work light strong 44
%lit = OpFMul %f32 %light %one
OpStore %out %lit)"},
    // The work stands in the arm of an if the shader has already, and %other in the other one: all of it goes, and the if's condition.
    {"a light in an if", {{1, 47, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
work light c 44
OpBranch %merge
%else = OpLabel
%other = OpFMul %f32 %c %d
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %light %then %other %else
%lit = OpFMul %f32 %some %one
OpStore %out %lit)"},
    {"a light in an if, its phi the other way round", {{1, 47, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
work light c 44
OpBranch %merge
%else = OpLabel
%other = OpFMul %f32 %c %d
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %other %else %light %then
%lit = OpFMul %f32 %some %one
OpStore %out %lit)"},
    // The whole light in an if, its fading as well: where the if is not taken there is no light either, and the
    // conditions stay outside with the fading.
    {"a fading in an if", {{1, 45, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
fade one a b
work light c 44
%lit = OpFMul %f32 %light %one
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %lit %then %f0 %entry
%sum = OpFAdd %f32 %some %e
OpStore %out %sum)"},
    {"a fading two ifs deep", {{1, 45, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
%n = OpFOrdLessThan %bool %e %f0
OpSelectionMerge %inner None
OpBranchConditional %n %deep %inner
%deep = OpLabel
fade one a b
work light c 44
%lit = OpFMul %f32 %light %one
OpBranch %inner
%inner = OpLabel
%q = OpPhi %f32 %lit %deep %f0 %then
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %q %inner %f0 %entry
%sum = OpFAdd %f32 %some %f
OpStore %out %sum)"},
    // The same if holds what is wanted anyway: it falls into two, and into no more.
    {"an if that falls into two", {{1, 45, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
work light c 44
%kept = OpFMul %f32 %c %d
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %light %then %f1 %entry
%stay = OpPhi %f32 %kept %then %f0 %entry
%lit = OpFMul %f32 %some %one
OpStore %out2 %stay
OpStore %out %lit)", true, 3},
    // Two ifs, one in the other, fall into two; the inner one's condition is there from the first part.
    {"an if in an if that falls into two", {{1, 45, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
%n = OpFOrdLessThan %bool %c %e
OpSelectionMerge %inner None
OpBranchConditional %n %deep %inner
%deep = OpLabel
work light c 44
%kept = OpFMul %f32 %c %d
OpBranch %inner
%inner = OpLabel
%q = OpPhi %f32 %light %deep %f0 %then
%k = OpPhi %f32 %kept %deep %f0 %then
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %q %inner %f1 %entry
%stay = OpPhi %f32 %k %inner %f0 %entry
%lit = OpFMul %f32 %some %one
OpStore %out2 %stay
OpStore %out %lit)", true, 5},
    // Nothing is left in either arm: a select, and its condition goes along.
    {"an if with nothing in it", {{1, 46, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %c %then %e %else
lamp one a b some 44
OpStore %out %one)", true, 1},
    // %some is nothing where %m does not hold, and nobody asks for it there.
    {"an if with nothing in it, and nothing on one side", {{1, 46, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %c %then %none %else
work light some 43
%pick = OpSelect %f32 %m %light %e
%lit = OpFMul %f32 %pick %one
OpStore %out %lit)", true, 1},
    {"an if with nothing in it, and nothing on the other side", {{1, 46, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %none %then %c %else
work light some 43
%pick = OpSelect %f32 %m %e %light
%lit = OpFMul %f32 %pick %one
OpStore %out %lit)", true, 1},
    // One register for two things: the light's result in the first if's arm, something else in the other; the second if on the same condition reads its own.
    {"a register for two things", {{1, 47, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
work light c 44
%lit = OpFMul %f32 %light %one
OpBranch %merge
%else = OpLabel
%other = OpFMul %f32 %c %d
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %lit %then %other %else
OpSelectionMerge %last None
OpBranchConditional %m %more %less
%more = OpLabel
%twice = OpFMul %f32 %some %fh
%again = OpFMul %f32 %twice %e
OpBranch %last
%less = OpLabel
%once = OpFAdd %f32 %some %e
OpBranch %last
%last = OpLabel
%r = OpPhi %f32 %again %more %once %less
OpStore %out %r)"},
    // The same with a condition turned round, in the second if and in the first, and with one more if around the reader.
    {"a register for two things, the second if turned round", {{1, 46, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
%n = OpLogicalNot %bool %m
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
work light c 44
%lit = OpFMul %f32 %light %one
OpBranch %merge
%else = OpLabel
%other = OpFMul %f32 %c %d
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %lit %then %other %else
OpSelectionMerge %last None
OpBranchConditional %n %less %more
%less = OpLabel
%once = OpFAdd %f32 %some %e
OpBranch %last
%more = OpLabel
%twice = OpFMul %f32 %some %fh
OpBranch %last
%last = OpLabel
%r = OpPhi %f32 %once %less %twice %more
OpStore %out %r)"},
    {"a register for two things, the first if turned round", {{1, 46, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
%n = OpLogicalNot %bool %m
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %n %then %else
%then = OpLabel
%other = OpFMul %f32 %c %d
OpBranch %merge
%else = OpLabel
work light c 44
%lit = OpFMul %f32 %light %one
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %other %then %lit %else
OpSelectionMerge %last None
OpBranchConditional %m %more %less
%more = OpLabel
%twice = OpFMul %f32 %some %fh
OpBranch %last
%less = OpLabel
%once = OpFAdd %f32 %some %e
OpBranch %last
%last = OpLabel
%r = OpPhi %f32 %twice %more %once %less
OpStore %out %r)"},
    {"a register for two things, read an if deeper", {{1, 46, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
%k = OpFOrdLessThan %bool %e %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
work light c 44
%lit = OpFMul %f32 %light %one
OpBranch %merge
%else = OpLabel
%other = OpFMul %f32 %c %d
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %lit %then %other %else
OpSelectionMerge %last None
OpBranchConditional %m %more %less
%more = OpLabel
OpSelectionMerge %inner None
OpBranchConditional %k %deep %inner
%deep = OpLabel
%twice = OpFMul %f32 %some %fh
OpBranch %inner
%inner = OpLabel
%q = OpPhi %f32 %twice %deep %f %more
OpBranch %last
%less = OpLabel
%once = OpFAdd %f32 %some %e
OpBranch %last
%last = OpLabel
%r = OpPhi %f32 %q %inner %once %less
OpStore %out %r)"},
    // It is the way of a phi that reads it: 0 as the light is, and %more with it. Nobody is left who reads %other.
    {"a register for two things at the end of an arm", {{1, 53, -1}}, R"(
%m = OpFOrdLessThan %bool %d %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
work light c 20
%lit = OpFMul %f32 %light %one
OpBranch %merge
%else = OpLabel
%other = OpFMul %f32 %c %d
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %lit %then %other %else
OpSelectionMerge %last None
OpBranchConditional %m %yes %last
%yes = OpLabel
OpBranch %last
%last = OpLabel
%r = OpPhi %f32 %some %yes %f0 %merge
work more e 30
%s = OpFMul %f32 %r %more
OpStore %out %s)"},
    // The other light waits for this one's result.
    {"a light behind another", {{1, 45, -1}, {1, 45, -1}}, R"(
lamp one a b c 44
%sum = OpFAdd %f32 %one %d
lamp two e f sum 44
OpStore %out %two
OpStore %out2 %sum)"},
    // %limit is read on both sides of the guard and is computed from what the first light gives.
    {"a value the light waits for", {{1, 45, -1}}, R"(
fade one a b
work first c 44
%lit = OpFMul %f32 %first %one
%more = OpFAdd %f32 %lit %d
work second more 20
%r = OpFMul %f32 %second %one
%sum = OpFAdd %f32 %r %lit
OpStore %out2 %more
OpStore %out %sum)"},
    // The same with less of a light: what is left behind the guard is not worth it.
    {"a value too much of the light waits for", {}, R"(
fade one a b
work first c 30
%lit = OpFMul %f32 %first %one
%more = OpFAdd %f32 %lit %d
work second more 20
%r = OpFMul %f32 %second %one
%sum = OpFAdd %f32 %r %lit
OpStore %out2 %more
OpStore %out %sum)"},
    // Its second value is computed from its result: a test of both would wait for its own guard.
    {"a value that waits for its own light", {{1, 45, -1}}, R"(
fade one a b
work first c 30
%lit = OpFMul %f32 %first %one
%s = OpFAdd %f32 %lit %b
%late = OpExtInst %f32 %glsl FMax %s %f0
work second d 44
%r = OpFMul %f32 %second %late
OpStore %out %r)"},
    // Whether there is a second light, the first one's result says: the two are not asked for at once, though both
    // come of the same two words.
    {"a light in an if that waits for another", {{1, 45, -1}, {1, 45, -1}}, R"(
fade one a b
work first c 44
%lit = OpFMul %f32 %first %one
%m = OpFOrdLessThan %bool %lit %d
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
fade two b a
work second e 44
%r = OpFMul %f32 %second %two
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %r %then %f0 %entry
OpStore %out %p)"},
    // Each has a part that waits for one of the other's.
    {"two lights that wait for each other", {}, R"(
fade one a b
fade two d e
work p c 44
%x1 = OpFMul %f32 %p %one
%s1 = OpFAdd %f32 %x1 %f
work q s1 44
%y1 = OpFMul %f32 %q %two
work r c 44
%y2 = OpFMul %f32 %r %two
%s2 = OpFAdd %f32 %y2 %g
work t s2 44
%x2 = OpFMul %f32 %t %one
%keep = OpFAdd %f32 %s1 %s2
%sum = OpFAdd %f32 %x2 %y1
OpStore %out2 %keep
OpStore %out %sum)"},
    // %tone waits for something outside that waits for the first light, and stays outside with the product; the outer branch is there for the rest.
    {"two lights and a tone that waits for one", {{1, 45, 2}, {1, 45, 2}, {2, 51, -1}}, R"(
work material c 50
lamp one a b material 44
lamp two d e material 44
%s = OpFAdd %f32 %one %f
work tone s 10
%sum = OpFAdd %f32 %one %two
%lit = OpFMul %f32 %sum %tone
OpStore %out2 %s
OpStore %out %lit)"},
    // The first light's result says how far the second one reaches: nobody can ask for both at once.
    {"a light whose range another one gives", {{1, 45, -1}, {1, 45, -1}}, R"(
work material c 50
lamp one a b material 44
%s = OpFAdd %f32 %one %d
lamp two e s material 44
%sum = OpFAdd %f32 %s %two
OpStore %out %sum)"},
    {"a light whose range another one gives, each in a multiply-add", {{1, 44, -1}, {1, 44, -1}}, R"(
work material c 50
fade one a b
work first material 44
%s = OpExtInst %f32 %glsl Fma %first %one %d
fade two e s
work second material 44
%sum = OpExtInst %f32 %glsl Fma %second %two %s
OpStore %out %sum)"},
    // The second light's work waits for the sum of both, wanted outside: it cannot stand in the same branch as the first.
    {"a light that waits for something wanted", {{1, 46, -1}, {1, 45, -1}}, R"(
work material c 50
lamp one a b material 44
%s = OpFAdd %f32 %one %f
%both = OpFMul %f32 %material %s
lamp two d e both 44
%sum = OpFAdd %f32 %one %two
OpStore %out2 %s
OpStore %out %sum)"},
};

std::string module_of(const std::string& body, const char* functions = "") { return std::string(kHead) + functions + kMain + spelled(body) + kEnd; }

std::string told(const gcn::RangeGuards& r) {
    std::string s;
    for (const auto& g : r.guards) s += (s.empty() ? "{" : ", {") + std::to_string(g.factors) + ", " + std::to_string(g.behind) + ", " + std::to_string(g.inside) + "}";
    return s.empty() ? "no guard (" + r.why + ")" : s;
}

void rules() {
    for (const Rule& rule : kRules) {
        const std::string what = rule.name;
        const std::vector<std::uint32_t> before = assemble(module_of(rule.body), what);
        if (before.empty()) continue;
        if (!valid(before, what)) fail(what + ": the test's own module is not valid");
        gcn::RangeGuardOptions o;
        o.around = rule.around;
        const gcn::RangeGuards r = gcn::range_guards(before, o);
        bool as_expected = r.guards.size() == rule.guards.size();
        for (std::size_t k = 0; as_expected && k < rule.guards.size(); ++k) {
            as_expected = r.guards[k].factors == rule.guards[k].factors && r.guards[k].behind == rule.guards[k].behind && r.guards[k].inside == rule.guards[k].inside;
        }
        if (!as_expected) fail(what + ": " + told(r));
        if (r.spirv.empty() != r.guards.empty()) fail(what + ": a module without a guard, or guards without one");
        if (r.spirv.empty()) {
            if (r.why.empty()) fail(what + ": nothing says why");
            continue;
        }
        if (!valid(r.spirv, what)) fail(what + ": not valid behind the pass");
        int ifs = 0, asked = 0;  // (the driver is asked not to run both sides of a guard)
        for (std::size_t i = 5; i < r.spirv.size(); i += r.spirv[i] >> 16) {
            if ((r.spirv[i] & 0xffff) == spv::OpSelectionMerge) ++ifs, asked += r.spirv[i + 2] == 2;
        }
        if (asked != static_cast<int>(r.guards.size())) fail(what + ": " + std::to_string(asked) + " branches a driver may not flatten");
        if (rule.ifs && ifs != rule.ifs) fail(what + ": " + std::to_string(ifs) + " ifs, not " + std::to_string(rule.ifs));
        const Ran ran = compare(before, r, 400, 1);
        if (!ran.bad.empty()) fail(what + ": " + ran.bad);
        // Some of the runs have the light in range, some have not, and those are shorter by what is behind the branch
        // (some operations count for several there, and are one step).
        int behind = 0;
        for (const auto& g : r.guards) behind += g.behind;
        const std::string body = rule.body;
        for (const auto& [name, more] : {std::pair<const char*, int>{"OpImageSampleExplicitLod", 7}, {" Sqrt ", 3}, {"OpFDiv ", 3}, {" Pow ", 8}}) {
            for (std::size_t at = body.find(name); at != std::string::npos; at = body.find(name, at + 1)) behind -= more;
        }
        if (!ran.in || !ran.past) fail(what + ": " + std::to_string(ran.in) + " runs in range, " + std::to_string(ran.past) + " out of it");
        else if (ran.steps_past + behind > ran.steps_in) {
            fail(what + ": " + std::to_string(ran.steps_past) + " steps past the branch, " + std::to_string(ran.steps_in) + " through it");
        }
    }
}

// A name or a decoration of what is not there any more goes as well.
void names() {
    std::string t = module_of("lamp one a b c 44\n%dead = OpFMul %f32 %d %e\nOpStore %out %one");
    t.insert(t.find("OpDecorate %in Location 0"), "OpName %dead \"dead\"\nOpName %one \"one\"\nOpDecorate %dead NoContraction\nOpDecorate %one NoContraction\n");
    const gcn::RangeGuards r = gcn::range_guards(assemble(t, "names"));
    if (r.guards.size() != 1 || !valid(r.spirv, "names")) return fail("names: " + told(r));
    int names = 0;
    for (std::size_t i = 5; i < r.spirv.size(); i += r.spirv[i] >> 16) {
        const std::uint32_t op = r.spirv[i] & 0xffff;
        names += op == spv::OpName || (op == spv::OpDecorate && r.spirv[i + 2] == 42);
    }
    if (names != 2) fail("names: " + std::to_string(names) + " of what is there, not 2");
}

// An if that falls into two: what the second part reads of the first is undefined where the if is not taken, and
// not a 0 a driver would have to write.
void undefined() {
    const gcn::RangeGuards r = gcn::range_guards(assemble(module_of(R"(
%m = OpFOrdLessThan %bool %d %f0
fade one a b
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
%n = OpConvertFToU %u32 %c
%kept = OpConvertUToF %f32 %n
%n1 = OpIAdd %u32 %n %u1
%from = OpConvertUToF %f32 %n1
work light from 44
OpBranch %merge
%merge = OpLabel
%some = OpPhi %f32 %light %then %f1 %entry
%stay = OpPhi %f32 %kept %then %f0 %entry
%lit = OpFMul %f32 %some %one
OpStore %out2 %stay
OpStore %out %lit)"), "undefined"));
    if (r.guards.size() != 1 || !valid(r.spirv, "undefined")) return fail("undefined: " + told(r));
    std::vector<char> none(r.spirv[3], 0);
    std::uint32_t whole = 0;  // the type %n has
    int left = 0;
    for (std::size_t i = 5; i < r.spirv.size(); i += r.spirv[i] >> 16) {
        const std::uint32_t op = r.spirv[i] & 0xffff;
        if (op == spv::OpTypeInt) whole = r.spirv[i + 1];
        if (op == spv::OpUndef) none[r.spirv[i + 2]] = 1;
        left += op == spv::OpPhi && r.spirv[i + 1] == whole && none[r.spirv[i + 3]] + none[r.spirv[i + 5]] == 1;
    }
    if (left != 1) fail("undefined: " + std::to_string(left) + " whole numbers that are nothing past their if, not 1");
}

// What the pass does not read, it leaves alone, and says why.
void refusals() {
    const auto refused = [](const std::string& what, const std::vector<std::uint32_t>& w, const char* why) {
        const gcn::RangeGuards r = gcn::range_guards(w);
        if (!r.spirv.empty() || !r.guards.empty()) fail(what + " is taken");
        else if (r.why.find(why) == std::string::npos) fail(what + ": refused for '" + r.why + "'");
    };
    const std::string lit = "lamp one a b c 44\nOpStore %out %one";
    const std::vector<std::uint32_t> good = assemble(module_of(lit), "a light");
    if (gcn::range_guards(good).guards.size() != 1) fail("the light the refusals begin with");
    refused("no module", {}, "not a SPIR-V module");
    refused("a cut module", {good.begin(), good.end() - 3}, "malformed");
    refused("a cut head", {good.begin(), good.begin() + 40}, "");
    std::string t = module_of(lit);
    t.replace(t.find("OpEntryPoint Fragment"), 21, "OpEntryPoint Vertex");
    t.erase(t.find("OpExecutionMode"), std::string("OpExecutionMode %main OriginUpperLeft").size());
    refused("a vertex shader", assemble(t, "a vertex shader"), "no pixel shader");
    t = module_of(lit);
    t.insert(t.find("OpDecorate %in Location 0"), "OpDecorate %one NonUniform\n");
    t.insert(t.find("OpCapability DerivativeControl"), "OpCapability ShaderNonUniform\n");
    refused("a value that differs by lane", assemble(t, "a value that differs by lane"), "differs by lane");
    refused("a second function", assemble(module_of(lit) + "%extra = OpFunction %void None %fn\n%xe = OpLabel\nOpReturn\nOpFunctionEnd\n", "a second function"), "more than one function");
    refused("a loop", assemble(module_of(R"(
lamp one a b c 44
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %one)"), "a loop"), "");
    refused("a store in an if", assemble(module_of(R"(
lamp one a b c 44
%m = OpFOrdLessThan %bool %d %f0
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
OpStore %out2 %d
OpBranch %merge
%merge = OpLabel
OpStore %out %one)"), "a store in an if"), "a store in an if");
    refused("a pixel that is dropped", assemble(module_of(R"(
lamp one a b c 44
%m = OpFOrdLessThan %bool %d %f0
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
OpKill
%merge = OpLabel
OpStore %out %one)"), "a pixel that is dropped"), "operation 252");
    refused("a return in an if", assemble(module_of(R"(
lamp one a b c 44
%m = OpFOrdLessThan %bool %d %f0
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
OpReturn
%merge = OpLabel
OpStore %out %one)"), "a return in an if"), "a return in an if");
    refused("a derivative in an if", assemble(module_of(R"(
lamp one a b c 44
%m = OpFOrdLessThan %bool %d %f0
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
%dx = OpDPdx %f32 %d
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %dx %then %f0 %entry
OpStore %out2 %p
OpStore %out %one)"), "a derivative in an if"), "a read of the neighbours in an if");
    refused("a call", assemble(module_of(R"(
%s = OpFunctionCall %f32 %same %a
lamp one a b s 44
OpStore %out %one)", R"(
%f1f = OpTypeFunction %f32 %f32
%same = OpFunction %f32 None %f1f
%sa = OpFunctionParameter %f32
%se = OpLabel
OpReturnValue %sa
OpFunctionEnd
)"), "a call"), "");
}

// Every pixel program of the game, behind the pass that comes before this one.
int game(int argc, char** argv) {
    constexpr int kRuns = 12;
    const std::vector<Case> cases = cases_of(game_shader_bundles(argc, argv));
    if (cases.empty()) return 0;
    std::atomic<std::size_t> pixel{0}, changed{0}, guards{0}, lights{0}, lost{0};
    std::mutex lock;
    for (const Profile& p : kProfiles) {
        apply(p);
        std::atomic<std::size_t> next{0};
        const auto work = [&] {
            for (std::size_t i; (i = next.fetch_add(1)) < cases.size();) {
                const Case& c = cases[i];
                if (c.o.stage != gcn::Stage::Pixel) continue;
                const gcn::TranslateResult t = gcn::translate(c.prog, c.o);
                if (!t.ok()) continue;
                gcn::LiftResult l = lift_of(c, t);
                if (!l.ok()) continue;
                ++pixel;
                if (gcn::MaskedWrites m = gcn::drop_masked_writes(l.spirv); !m.spirv.empty()) l.spirv = std::move(m.spirv);
                const gcn::RangeGuards r = gcn::range_guards(l.spirv);
                if (r.spirv.empty()) continue;
                ++changed;
                guards += r.guards.size();
                lights += r.guards.size() > 1 && r.guards.back().inside < 0 && r.guards[0].inside == static_cast<int>(r.guards.size()) - 1;
                std::string bad;
                try {
                    const Ran ran = compare(l.spirv, r, kRuns, i + 1);
                    bad = ran.bad;
                    lost += static_cast<std::size_t>(ran.lost);
                } catch (const std::exception& e) {
                    bad = std::string("not run: ") + e.what();
                }
                const std::lock_guard<std::mutex> hold(lock);
                const std::string what = std::string("program ") + std::to_string(i) + " for " + p.name;
                if (!valid(r.spirv, what)) bad = "not valid behind the pass";
                if (!bad.empty()) fail(what + ": " + bad);
            }
        };
        std::vector<std::thread> threads;
        for (unsigned k = 0; k < std::min(8u, std::max(1u, std::thread::hardware_concurrency())); ++k) threads.emplace_back(work);
        for (std::thread& t : threads) t.join();
    }
    std::printf("%zu pixel programs, %zu with guards: %zu, %zu of the programs with one around the others; a 0 times no number in %zu of %zu plain runs\n", pixel.load(),
                changed.load(), guards.load(), lights.load(), lost.load(), changed.load() * kRuns);
    // The light pass alone has 84 programs with lights in range or out of it, 63 of them for more than one.
    if (changed < 2 * 84 || lights < 2 * 63) fail("the game's lights are not found");
    return static_cast<int>(cases.size());
}

}  // namespace

int main(int argc, char** argv) {
    rules();
    names();
    undefined();
    refusals();
    const int programs = game(argc, argv);
    if (g_failures) {
        std::fprintf(stderr, "%d failures\n", g_failures);
        return 1;
    }
    std::printf("range guards: ok%s\n", programs ? "" : " (without the game's own shaders: no BBHOST_APP0)");
    return 0;
}
