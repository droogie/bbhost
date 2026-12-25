// The characters' store taken out of a finished vertex module, or kept and marked (host/vertex_capture.h): on small
// hand-made stages, each run by the interpreter as it was and as it is handed to the driver, and - with BBHOST_APP0 - on
// every vertex program of the game, translated and lifted, for two devices.
#include "game_shaders.h"
#include "spirv_run.h"

#include "host/vertex_capture.h"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using Words = std::vector<std::uint32_t>;

int g_failures = 0;
void fail(const std::string& what) {
    ++g_failures;
    if (g_failures <= 40) std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

// A vertex stage that puts its first input out as the position, and what a rule changes of it.
struct Rule {
    const char* name;
    int stores;                               // comparisons to be found
    const char* test = "%c = OpINotEqual %bool %base %zero\nOpSelectionMerge %after None\nOpBranchConditional %c %store %after";
    const char* zero = "%zero = OpConstant %u64 0";
    const char* place = "%place = OpAccessChain %p_u64 %params %one";
    const char* offset = "OpMemberDecorate %block 1 Offset 8";
    const char* bound = "OpDecorate %params DescriptorSet 0\nOpDecorate %params Binding 0";
    const char* model = "Vertex";
    const char* second = "";                  // behind the first store
    const char* mode = "";
};
const Rule kRules[] = {
    {"as the lift writes it", 1},
    {"the 0 named first", 1, "%c = OpINotEqual %bool %zero %base\nOpSelectionMerge %after None\nOpBranchConditional %c %store %after"},
    {"asked whether it is 0", 1, "%c = OpIEqual %bool %base %zero\nOpSelectionMerge %after None\nOpBranchConditional %c %after %store"},
    {"whether it is 0, the 0 first", 1, "%c = OpIEqual %bool %zero %base\nOpSelectionMerge %after None\nOpBranchConditional %c %after %store"},
    {"a null constant", 1, kRules[0].test, "%zero = OpConstantNull %u64"},
    {"an in-bounds chain", 1, kRules[0].test, kRules[0].zero, "%place = OpInBoundsAccessChain %p_u64 %params %one"},
    {"two stores", 2, kRules[0].test, kRules[0].zero, kRules[0].place, kRules[0].offset, kRules[0].bound, kRules[0].model,
     "%c2 = OpINotEqual %bool %base %zero\nOpSelectionMerge %after2 None\nOpBranchConditional %c2 %store2 %after2\n%store2 = OpLabel\n"
     "%p2 = OpConvertUToPtr %p_far %at\nOpStore %p2 %word Aligned 4\nOpBranch %after2\n%after2 = OpLabel"},
    // Not the address, or not whether it is 0.
    {"another number", 0, kRules[0].test, "%zero = OpConstant %u64 1"},
    {"a number whose lower half is 0", 0, kRules[0].test, "%zero = OpConstant %u64 4294967296"},
    {"another member", 0, kRules[0].test, kRules[0].zero, "%place = OpAccessChain %p_u64 %params %none"},
    {"a member that lies elsewhere", 0, kRules[0].test, kRules[0].zero, kRules[0].place, "OpMemberDecorate %block 1 Offset 24"},
    {"another set", 0, kRules[0].test, kRules[0].zero, kRules[0].place, kRules[0].offset, "OpDecorate %params DescriptorSet 1\nOpDecorate %params Binding 0"},
    {"another binding", 0, kRules[0].test, kRules[0].zero, kRules[0].place, kRules[0].offset, "OpDecorate %params DescriptorSet 0\nOpDecorate %params Binding 3"},
    {"whether it is less than 1", 0, "%c = OpUGreaterThan %bool %base %zero\nOpSelectionMerge %after None\nOpBranchConditional %c %store %after"},
    {"something made of it", 0, "%sum = OpIAdd %u64 %base %index64\n%c = OpINotEqual %bool %sum %zero\nOpSelectionMerge %after None\nOpBranchConditional %c %store %after"},
    {"a pixel stage", 0, kRules[0].test, kRules[0].zero, kRules[0].place, kRules[0].offset, kRules[0].bound, "Fragment", "", "OpExecutionMode %main OriginUpperLeft"},
};
std::string module_of(const Rule& r) {
    std::string s = R"(
OpCapability Shader
OpCapability Int64
OpCapability PhysicalStorageBufferAddresses
OpExtension "SPV_KHR_physical_storage_buffer"
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint )";
    s += r.model;
    s += std::string(r.model) == "Vertex" ? " %main \"main\" %in %index %out %params\n" : " %main \"main\" %in %out %params\n";
    s += r.mode;
    s += R"(
OpDecorate %in Location 0
)";
    s += std::string(r.model) == "Vertex" ? "OpDecorate %out BuiltIn Position\nOpDecorate %index BuiltIn VertexIndex\n" : "OpDecorate %out Location 0\n";
    s += R"(OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpMemberDecorate %block 2 Offset 16
)";
    s += r.offset;
    s += "\n";
    s += r.bound;
    s += R"(
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%u64 = OpTypeInt 64 0
%f32 = OpTypeFloat 32
%v4 = OpTypeVector %f32 4
%block = OpTypeStruct %u64 %u64 %u32
%p_in = OpTypePointer Input %v4
%p_index = OpTypePointer Input %u32
%p_out = OpTypePointer Output %v4
%p_params = OpTypePointer Uniform %block
%p_u64 = OpTypePointer Uniform %u64
%p_u32 = OpTypePointer Uniform %u32
%p_far = OpTypePointer PhysicalStorageBuffer %u32
%none = OpConstant %u32 0
%one = OpConstant %u32 1
%two = OpConstant %u32 2
%sixteen = OpConstant %u64 16
)";
    s += r.zero;
    s += R"(
%in = OpVariable %p_in Input
%out = OpVariable %p_out Output
%params = OpVariable %p_params Uniform
)";
    if (std::string(r.model) == "Vertex") s += "%index = OpVariable %p_index Input\n";
    s += R"(%main = OpFunction %void None %fn
%entry = OpLabel
)";
    s += r.place;
    s += "\n%base = OpLoad %u64 %place\n";
    // (The member behind it is read as well: a stage reads other numbers of its block.)
    s += "%place2 = OpAccessChain %p_u32 %params %two\n%other = OpLoad %u32 %place2\n%other_zero = OpINotEqual %bool %other %none\n";
    s += std::string(r.model) == "Vertex" ? "%i = OpLoad %u32 %index\n" : "%i = OpCopyObject %u32 %other\n";
    s += R"(%index64 = OpUConvert %u64 %i
%pos = OpLoad %v4 %in
OpStore %out %pos
%x = OpCompositeExtract %f32 %pos 0
%word = OpBitcast %u32 %x
%step = OpIMul %u64 %index64 %sixteen
%at = OpIAdd %u64 %base %step
)";
    s += r.test;
    s += R"(
%store = OpLabel
%p = OpConvertUToPtr %p_far %at
OpStore %p %word Aligned 4
OpBranch %after
%after = OpLabel
)";
    s += r.second;
    s += R"(
%kept = OpSelect %u32 %other_zero %other %one
%f = OpConvertUToF %f32 %kept
%moved = OpCompositeInsert %v4 %f %pos 1
OpStore %out %moved
OpReturn
OpFunctionEnd
)";
    return s;
}

Words assemble(const std::string& text, const std::string& what) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& at, const char* m) {
        std::fprintf(stderr, "%s: line %zu: %s\n", what.c_str(), at.line, m);
    });
    Words w;
    if (!tools.Assemble(text, &w)) fail(what + ": does not assemble"), w.clear();
    return w;
}
bool valid(const Words& w, const std::string& what) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* m) { std::fprintf(stderr, "%s: %s\n", what.c_str(), m); });
    spvtools::ValidatorOptions options;
    options.SetScalarBlockLayout(true);
    options.SetAllowOffsetTextureOperand(true);
    return tools.Validate(w.data(), w.size(), options);
}

int tests_in(const Words& w) {
    int n = 0;
    return vertex_capture::each_test(w, [&](std::size_t, std::uint32_t) { ++n; }) ? n : -1;
}
// `w` for a draw whose address is 0: its load of the address the 0 of the comparison. Made here, not by what is tested.
Words with_no_address(const Words& w, std::uint32_t address, std::uint32_t zero) {
    Words r = w;
    for (std::size_t i = 5; i < r.size(); i += r[i] >> 16) {
        if ((r[i] & 0xffffu) != spv::OpLoad || r[i + 2] != address) continue;
        r[i] = (r[i] & 0xffff0000u) | spv::OpCopyObject;  // (a load of an address has no memory operands: four words, as a copy)
        r[i + 3] = zero;
    }
    return r;
}
// What a run did that can be seen, but for the loads' addresses: the version with no address loads one value less.
struct Seen {
    std::vector<spirv_run::Bits> all;
    int far_stores = 0;
};
Seen run(spirv_run::Machine& m, const std::vector<char>& live, std::uint64_t seed) {
    Seen r;
    const spirv_run::Log& log = m.run(seed, live);
    for (const spirv_run::Event& e : log.events) {
        if (e.kind == spirv_run::kAddress) continue;
        r.all.push_back(e.kind);
        for (std::uint32_t k = 0; k < e.size; ++k) r.all.push_back(log.values[e.first + k]);
        if (e.kind == spirv_run::kStore && !(log.values[e.first] >> 63)) ++r.far_stores;  // (a place of its own has the highest bit)
    }
    return r;
}
// The stage as it is handed over does, at any address, what it did at 0. "" where it does; `stores`: that it did store.
std::string behaves(const Words& before, const Words& off, int runs, std::uint64_t seed, bool* stores) {
    std::uint32_t address = 0, zero = 0;
    vertex_capture::each_test(before, [&](std::size_t at, std::uint32_t a) { address = a, zero = before[at]; });
    const Words none = with_no_address(before, address, zero);
    spirv_run::Machine a(before), b(none), c(off);
    const std::vector<char> live_a = a.live(), live_b = b.live(), live_c = c.live();
    for (int i = 0; i < runs; ++i) {
        const std::uint64_t s = seed * 1000 + static_cast<std::uint64_t>(i);
        a.small = b.small = c.small = i % 2;  // (a program that asks for one of a few numbers goes both ways)
        const Seen x = run(a, live_a, s), y = run(b, live_b, s), z = run(c, live_c, s);
        if (stores) *stores |= x.far_stores > 0;
        if (y.far_stores) return "it stores where its address is 0";
        if (z.far_stores) return "it still stores";
        // (A branch on the comparison is one in both: the same way.)
        if (y.all != z.all) return "it does something else than at an address of 0";
    }
    return "";
}

void rules() {
    for (const Rule& r : kRules) {
        const std::string what = r.name;
        const Words w = assemble(module_of(r), what);
        if (w.empty()) continue;
        if (!valid(w, what)) fail(what + ": the test's own module is not valid");
        const bool vertex = std::string(r.model) == "Vertex";
        const int n = tests_in(w);
        if (n != (vertex ? r.stores : -1)) fail(what + ": " + std::to_string(n) + " comparisons found, not " + std::to_string(r.stores));
        Words off = {1, 2, 3};
        const bool took = vertex_capture::off(w, off);
        if (took != (r.stores > 0)) fail(what + ": the store is taken out " + (took ? "though there is none" : "nowhere"));
        if (!took && off != Words{1, 2, 3}) fail(what + ": a module without the store is written all the same");
        Words marked = w;
        const bool kept = vertex_capture::keep(marked);
        if (kept != (r.stores > 0)) fail(what + ": marked " + (kept ? "without a store" : "not, with a store"));
        if (!kept && marked != w) fail(what + ": changed, not being marked");
        if (vertex_capture::kept(w)) fail(what + ": the module as it was made says it is marked");
        if (!took) continue;
        if (off.size() != w.size()) {
            fail(what + ": another size");
            continue;
        }
        int changed = 0;
        for (std::size_t i = 0; i < w.size(); ++i) changed += off[i] != w[i];
        if (changed != r.stores) fail(what + ": " + std::to_string(changed) + " words changed");
        if (!valid(off, what)) fail(what + ": not valid without its store");
        bool stores = false;
        if (const std::string d = behaves(w, off, 200, 1, &stores); !d.empty()) fail(what + ": " + d);
        if (!stores) fail(what + ": the test's own module never stored");
        if (Words again; vertex_capture::off(off, again)) fail(what + ": taken out a second time");
        // Marked: other words than the plain stage's, in the header alone, and the store stays.
        if (!vertex_capture::kept(marked)) fail(what + ": marked, and does not say so");
        changed = 0;
        for (std::size_t i = 0; i < w.size(); ++i) changed += marked[i] != w[i];
        if (changed != 1 || marked[2] == w[2] || (marked[2] >> 16) != (w[2] >> 16)) fail(what + ": the mark is not in the generator's version alone");
        if (!valid(marked, what)) fail(what + ": not valid with the mark");
        if (Words out = {7}; vertex_capture::off(marked, out) || out != Words{7}) fail(what + ": a marked module loses its store");
    }
    // Not a module, half of one, one with two stages.
    Words out;
    const Words w = assemble(module_of(kRules[0]), "whole");
    if (vertex_capture::off({}, out) || vertex_capture::off({0x07230203u, 0, 0, 1, 0}, out)) fail("an empty module is taken");
    Words other = w;
    other[0] = 0x03022307u;
    if (vertex_capture::off(other, out)) fail("a module of another byte order is taken");
    for (std::size_t cut = 6; cut < w.size(); ++cut) {
        const Words half(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(cut));
        std::size_t at = 5;
        while (at < half.size()) at += half[at] >> 16;
        if (at != half.size() && vertex_capture::off(half, out)) fail("a module cut at word " + std::to_string(cut) + " is taken");
    }
    Words nothing = w;
    nothing[5] &= 0xffffu;  // an instruction of no words: no walk goes on from there
    if (vertex_capture::off(nothing, out)) fail("an instruction of no words is walked over");
    std::string two = module_of(kRules[0]);
    two.insert(two.find("OpEntryPoint Vertex"), "OpEntryPoint Vertex %main \"other\" %in %index %out %params\n");
    if (const Words t = assemble(two, "two stages"); !t.empty() && vertex_capture::off(t, out)) fail("a module of two stages is taken");
}

// Every vertex program of the game, as the renderer makes it: translated, and lifted.
int game(int argc, char** argv) {
    std::vector<Case> cases = cases_of(game_shader_bundles(argc, argv));
    std::erase_if(cases, [](const Case& c) { return c.o.stage != gcn::Stage::Vertex; });
    if (cases.empty()) return 0;
    for (Case& c : cases) give_mesh(c);
    std::atomic<std::size_t> made[2] = {}, with[2] = {}, stored[2] = {}, unknown{0};
    std::mutex lock;
    for (const Profile& p : kProfiles) {
        apply(p);
        std::atomic<std::size_t> next{0};
        const auto look = [&](const Words& w, int form, const std::string& what) {
            ++made[form];
            const int n = tests_in(w);
            Words off, marked = w;
            const bool took = vertex_capture::off(w, off), kept = vertex_capture::keep(marked);
            std::string bad;
            // A stage that may write through an address has the store and nothing else: as many as its positions put out.
            int far = 0;
            for (std::size_t i = 5; i < w.size(); i += w[i] >> 16) far += (w[i] & 0xffffu) == spv::OpStore && (w[i] >> 16) == 5 && w[i + 3] == 2;
            if (n < 0) bad = "not read";
            else if (far != 4 * n) bad = std::to_string(far) + " stores of a word behind " + std::to_string(n) + " comparisons";
            else if (took != (n > 0) || kept != (n > 0)) bad = "taken out or marked by another rule";
            if (bad.empty() && took) {
                ++with[form];
                bool stores = false;
                try {
                    bad = behaves(w, off, 8, 1, &stores);
                } catch (const spirv_run::Unknown&) {
                    ++unknown;
                    stores = false;
                }
                stored[form] += stores;
            }
            const std::lock_guard<std::mutex> hold(lock);
            if (bad.empty() && took && (!valid(off, what) || !valid(marked, what))) bad = "not valid";
            if (!bad.empty()) fail(what + ": " + bad);
        };
        const auto work = [&] {
            for (std::size_t i; (i = next.fetch_add(1)) < cases.size();) {
                Case c = cases[i];
                c.o.capture_position = true;
                const gcn::TranslateResult t = gcn::translate(c.prog, c.o);
                if (!t.ok()) continue;
                const std::string what = "program " + std::to_string(i) + " for " + p.name;
                look(t.spirv, 0, what + ", translated");
                const gcn::LiftResult l = lift_of(c, t);
                if (l.ok()) look(l.spirv, 1, what + ", lifted");
                c.o.capture_position = false;  // (and one made without it has nothing to take out)
                const gcn::TranslateResult plain = gcn::translate(c.prog, c.o);
                if (plain.ok() && tests_in(plain.spirv) != 0) {
                    const std::lock_guard<std::mutex> hold(lock);
                    fail(what + ": a store in the stage made without one");
                }
            }
        };
        std::vector<std::thread> threads;
        for (unsigned k = 0; k < std::min(8u, std::max(1u, std::thread::hardware_concurrency())); ++k) threads.emplace_back(work);
        for (std::thread& t : threads) t.join();
    }
    std::printf("%zu vertex programs: %zu of %zu translations and %zu of %zu lifts store their positions (%zu and %zu seen to), %zu not run\n", cases.size(),
                with[0].load(), made[0].load(), with[1].load(), made[1].load(), stored[0].load(), stored[1].load(), unknown.load());
    // (The ones that are not made are the local shaders of the tessellation, which write to LDS.)
    for (const int form : {0, 1})
        if (made[form] < cases.size() || with[form] != made[form] || stored[form] != with[form] || unknown)
            fail(std::string(form ? "the lifts" : "the translations") + ": not each of them stores its positions, or was seen to");
    return static_cast<int>(cases.size());
}

}  // namespace

int main(int argc, char** argv) {
    rules();
    const int programs = game(argc, argv);
    if (g_failures) {
        std::fprintf(stderr, "%d failures\n", g_failures);
        return 1;
    }
    std::printf("vertex capture: ok%s\n", programs ? "" : " (without the game's own shaders: no BBHOST_APP0)");
    return 0;
}
