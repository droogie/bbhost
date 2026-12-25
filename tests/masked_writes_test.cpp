// drop_masked_writes (gcn/masked_writes.h) against what a module does: each one
// is run before and behind the pass on inputs made up from a seed (spirv_run.h),
// and all that can be seen of it has to have the same bits.
//
// First modules written for a rule each - what goes, and what looks as if it
// could and may not - then, with the dump (BBHOST_APP0), every vertex, pixel and
// compute program of the game for two devices.
#include "game_shaders.h"
#include "spirv_run.h"

#include "gcn/masked_writes.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <spirv-tools/libspirv.hpp>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

void fail(const std::string& what) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
}

// x and y are two inputs, a..d four more; %f0 %f1 %fh are 0, 1 and 0.5. A body
// ends in the function's end and stores to %out (a float).
const char* const kHead = R"(
OpCapability Shader
OpCapability DerivativeControl
OpCapability PhysicalStorageBufferAddresses
OpCapability Int64
OpExtension "SPV_KHR_physical_storage_buffer"
OpExtension "SPV_KHR_storage_buffer_storage_class"
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint Fragment %main "main" %in %out %out2 %data %counters
OpExecutionMode %main OriginUpperLeft
OpDecorate %in Location 0
OpDecorate %in Flat
OpDecorate %out Location 0
OpDecorate %out2 Location 1
OpDecorate %words ArrayStride 4
OpDecorate %buffer Block
OpMemberDecorate %buffer 0 Offset 0
OpDecorate %data DescriptorSet 0
OpDecorate %data Binding 0
OpDecorate %numbers ArrayStride 4
OpDecorate %table Block
OpMemberDecorate %table 0 Offset 0
OpDecorate %counters DescriptorSet 0
OpDecorate %counters Binding 1
OpDecorate %first NoContraction
OpDecorate %switch SpecId 7
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%u64 = OpTypeInt 64 0
%f32 = OpTypeFloat 32
%f32x2 = OpTypeVector %f32 2
%boolx2 = OpTypeVector %bool 2
%six = OpConstant %u32 6
%four = OpConstant %u32 4
%inputs = OpTypeArray %f32 %six
%pin = OpTypePointer Input %inputs
%pin1 = OpTypePointer Input %f32
%pout = OpTypePointer Output %f32
%words = OpTypeRuntimeArray %f32
%buffer = OpTypeStruct %words
%pbuffer = OpTypePointer StorageBuffer %buffer
%pword = OpTypePointer StorageBuffer %f32
%pfar = OpTypePointer PhysicalStorageBuffer %f32
%fsum = OpTypeFunction %f32 %f32 %f32
%in = OpVariable %pin Input
%out = OpVariable %pout Output
%out2 = OpVariable %pout Output
%data = OpVariable %pbuffer StorageBuffer
%numbers = OpTypeRuntimeArray %u32
%table = OpTypeStruct %numbers
%ptable = OpTypePointer StorageBuffer %table
%pnumber = OpTypePointer StorageBuffer %u32
%counters = OpVariable %ptable StorageBuffer
%true = OpConstantTrue %bool
%switch = OpSpecConstantFalse %bool
%f0 = OpConstant %f32 0
%f1 = OpConstant %f32 1
%fh = OpConstant %f32 0.5
%u0 = OpConstant %u32 0
%u1 = OpConstant %u32 1
%u2 = OpConstant %u32 2
%u3 = OpConstant %u32 3
%u5 = OpConstant %u32 5
%minus = OpConstant %u32 4294967294
)";
const char* const kMain = R"(
%main = OpFunction %void None %fn
%entry = OpLabel
%px = OpAccessChain %pin1 %in %u0
%py = OpAccessChain %pin1 %in %u1
%pa = OpAccessChain %pin1 %in %u2
%pb = OpAccessChain %pin1 %in %u3
%pc = OpAccessChain %pin1 %in %four
%pd = OpAccessChain %pin1 %in %u5
%x = OpLoad %f32 %px
%y = OpLoad %f32 %py
%a = OpLoad %f32 %pa
%b = OpLoad %f32 %pb
%c = OpLoad %f32 %pc
%d = OpLoad %f32 %pd
%first = OpFMul %f32 %a %b
%m = OpFOrdLessThan %bool %x %f0
%n = OpFOrdLessThan %bool %y %f0
%notm = OpLogicalNot %bool %m
)";
const char* const kEnd = R"(
OpReturn
OpFunctionEnd
)";

std::vector<std::uint32_t> assemble(const std::string& text, const std::string& what) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& at, const char* m) {
        std::fprintf(stderr, "%s: line %zu: %s\n", what.c_str(), at.line, m);
    });
    std::vector<std::uint32_t> words;
    if (!tools.Assemble(text, &words)) fail(what + ": does not assemble"), words.clear();
    return words;
}
bool valid(const std::vector<std::uint32_t>& words, const std::string& what) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t&, const char* m) { std::fprintf(stderr, "%s: %s\n", what.c_str(), m); });
    spvtools::ValidatorOptions options;
    options.SetScalarBlockLayout(true);
    options.SetAllowOffsetTextureOperand(true);
    return tools.Validate(words.data(), words.size(), options);
}

// "" where both do the same. A module some of whose loads may read elsewhere for
// a lane that throws the word away: every other run has small integers outside,
// where such an address has to be in front of what it was.
std::string compare(const std::vector<std::uint32_t>& before, const gcn::MaskedWrites& behind, int runs, std::uint64_t seed) {
    spirv_run::Machine a(before), b(behind.spirv);
    const std::vector<char> live = b.live();
    for (int i = 0; i < runs; ++i) {
        const std::uint64_t s = seed + static_cast<std::uint64_t>(i) * 7919;
        a.small = b.small = behind.zeros && i % 2;
        const std::string d = spirv_run::differs(a.run(s, live), b.run(s, live), !behind.zeros ? spirv_run::kTheSame : a.small ? spirv_run::kLower : spirv_run::kAnyAddress);
        if (!d.empty()) return "run " + std::to_string(i) + ": " + d;
    }
    return "";
}

struct Gone {
    int selects = 0, phis = 0, ways = 0, zeros = 0;
    int reads = -1;  // that name another value (-1: whatever their number)
};
struct Rule {
    const char* name;
    Gone gone;
    const char* body;
    const char* functions = "";
};
const Rule kRules[] = {
    // What an if does under its mask, and one last select that takes its result out.
    {"temporaries of an if", {2}, R"(
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%t2 = OpSelect %f32 %m %s1 %d
%s2 = OpFMul %f32 %t2 %t1
%r = OpSelect %f32 %m %s2 %a
OpStore %out %r)"},
    {"read outside the mask", {1}, R"(
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%t2 = OpSelect %f32 %m %s1 %d
%s2 = OpFMul %f32 %t2 %f1
%r = OpSelect %f32 %m %s2 %a
OpStore %out %r
OpStore %out2 %t1)"},
    {"kept by the negation", {1}, R"(
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %notm %a %s1
OpStore %out %r)"},
    {"a mask made of a masked value", {}, R"(
%t1 = OpSelect %f32 %m %first %c
%k = OpFOrdLessThan %bool %t1 %fh
%r = OpSelect %f32 %k %a %b
OpStore %out %r
%s1 = OpFAdd %f32 %t1 %y
%r2 = OpSelect %f32 %m %s1 %a
OpStore %out2 %r2)"},
    {"the other side", {1}, R"(
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %m %a %s1
OpStore %out %r)"},
    // %t1 is its old side for %r, which is why %t0 is read where the mask is off, too, by %s0; %r2 reads it where it is on.
    {"what the kept side is made of", {2}, R"(
%t0 = OpSelect %f32 %m %first %c
%s0 = OpFAdd %f32 %t0 %y
%t1 = OpSelect %f32 %m %a %s0
%r = OpSelect %f32 %notm %t1 %b
OpStore %out %r
%r2 = OpSelect %f32 %m %t0 %b
OpStore %out2 %r2)"},
    {"one of its readers does not know", {0, 0, 0, 0, 1}, R"(
%t0 = OpSelect %f32 %m %first %c
%s0 = OpFAdd %f32 %t0 %y
%r = OpSelect %f32 %m %s0 %b
OpStore %out %r
%s1 = OpFMul %f32 %t0 %d
%r2 = OpSelect %f32 %n %s1 %a
OpStore %out2 %r2)"},
    {"both of two masks", {2}, R"(
%mn = OpLogicalAnd %bool %m %n
%t1 = OpSelect %f32 %m %first %c
%t2 = OpSelect %f32 %n %t1 %d
%s1 = OpFAdd %f32 %t2 %y
%r = OpSelect %f32 %mn %s1 %a
OpStore %out %r)"},
    {"one of two masks", {}, R"(
%mn = OpLogicalOr %bool %m %n
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %mn %s1 %a
OpStore %out %r)"},
    {"neither of two masks", {1}, R"(
%mn = OpLogicalOr %bool %m %n
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %mn %a %s1
OpStore %out %r)"},
    {"not both of two masks", {}, R"(
%mn = OpLogicalAnd %bool %m %n
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %mn %a %s1
OpStore %out %r)"},
    {"a mask of both, one known on", {}, R"(
%mn = OpLogicalAnd %bool %m %n
%t1 = OpSelect %f32 %mn %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %m %s1 %a
OpStore %out %r)"},
    {"a mask of both, one known off", {1}, R"(
%mn = OpLogicalAnd %bool %n %m
%t1 = OpSelect %f32 %mn %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %notm %s1 %a
OpStore %out %r)"},
    {"a mask of either, one known on", {1}, R"(
%mn = OpLogicalOr %bool %n %m
%t1 = OpSelect %f32 %mn %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %m %s1 %a
OpStore %out %r)"},
    {"a mask of either, one known off", {}, R"(
%mn = OpLogicalOr %bool %m %n
%t1 = OpSelect %f32 %mn %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %notm %s1 %a
OpStore %out %r)"},
    // Not both of them, but the one: not the other.
    {"not both masks, but the one", {1}, R"(
%mn = OpLogicalAnd %bool %m %n
%t1 = OpSelect %f32 %n %first %c
%s1 = OpFAdd %f32 %t1 %y
%r0 = OpSelect %f32 %mn %a %s1
%r = OpSelect %f32 %m %r0 %b
OpStore %out %r)"},
    {"not both masks, but the other", {1}, R"(
%mn = OpLogicalAnd %bool %n %m
%t1 = OpSelect %f32 %n %first %c
%s1 = OpFAdd %f32 %t1 %y
%r0 = OpSelect %f32 %m %s1 %b
%r = OpSelect %f32 %mn %a %r0
OpStore %out %r)"},
    {"one of the masks, and not the first", {1}, R"(
%mn = OpLogicalOr %bool %m %n
%t1 = OpSelect %f32 %n %first %c
%s1 = OpFAdd %f32 %t1 %y
%r0 = OpSelect %f32 %mn %s1 %b
%r = OpSelect %f32 %m %a %r0
OpStore %out %r)"},
    {"one of the masks, and not the second", {1}, R"(
%mn = OpLogicalOr %bool %n %m
%t1 = OpSelect %f32 %n %first %c
%s1 = OpFAdd %f32 %t1 %y
%r0 = OpSelect %f32 %m %a %s1
%r = OpSelect %f32 %mn %r0 %b
OpStore %out %r)"},
    {"one of the masks, and the first", {1}, R"(
%mn = OpLogicalOr %bool %m %n
%t1 = OpSelect %f32 %n %first %c
%s1 = OpFAdd %f32 %t1 %y
%r0 = OpSelect %f32 %mn %s1 %b
%r = OpSelect %f32 %m %r0 %a
OpStore %out %r)"},
    // Told by the block and by the reader, neither of which knows it alone.
    {"not both masks in the block, the one by the reader", {1}, R"(
%mn = OpLogicalAnd %bool %m %n
OpSelectionMerge %merge None
OpBranchConditional %mn %then %else
%then = OpLabel
OpStore %out2 %a
OpBranch %merge
%else = OpLabel
%t1 = OpSelect %f32 %n %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %m %s1 %b
OpStore %out %r
OpBranch %merge
%merge = OpLabel)"},
    {"a mask that follows from the reader's", {1}, R"(
%mn = OpLogicalAnd %bool %m %n
%all = OpLogicalAnd %bool %mn %true
%t1 = OpSelect %f32 %mn %first %c
%s1 = OpFAdd %f32 %t1 %y
%r0 = OpSelect %f32 %n %s1 %a
%r = OpSelect %f32 %m %r0 %b
OpStore %out %r)"},
    {"the same comparison again", {1}, R"(
%again = OpFOrdLessThan %bool %x %f0
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %again %s1 %a
OpStore %out %r)"},
    {"the same comparison with another number", {}, R"(
%other = OpFOrdLessThan %bool %x %fh
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %other %s1 %a
OpStore %out %r)"},
    {"another comparison of the same two", {}, R"(
%other = OpFOrdLessThanEqual %bool %x %f0
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %other %s1 %a
OpStore %out %r)"},
    {"the comparison of others", {}, R"(
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %n %s1 %a
OpStore %out %r)"},
    {"the comparison the other way round", {}, R"(
%other = OpFOrdLessThan %bool %f0 %x
%t1 = OpSelect %f32 %m %first %c
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %other %s1 %a
OpStore %out %r)"},
    // Each component has a mask of its own, and the first of %r comes from the second of %t.
    {"a mask for each component", {}, R"(
%xy = OpCompositeConstruct %f32x2 %x %y
%ab = OpCompositeConstruct %f32x2 %a %b
%cd = OpCompositeConstruct %f32x2 %c %d
%mm = OpFOrdLessThan %boolx2 %xy %cd
%t = OpSelect %f32x2 %mm %xy %ab
%yx = OpVectorShuffle %f32x2 %t %t 1 0
%r = OpSelect %f32x2 %mm %yx %cd
%r0 = OpCompositeExtract %f32 %r 0
OpStore %out %r0)"},
    {"in the arms of an if", {2}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
%t1 = OpSelect %f32 %m %first %c
OpStore %out %t1
OpBranch %merge
%else = OpLabel
%t2 = OpSelect %f32 %m %first %d
OpStore %out2 %t2
OpBranch %merge
%merge = OpLabel)"},
    {"behind the if", {}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
OpStore %out2 %a
OpBranch %merge
%merge = OpLabel
%t1 = OpSelect %f32 %m %first %c
OpStore %out %t1)"},
    {"in an if of both masks", {2}, R"(
%mn = OpLogicalAnd %bool %n %m
OpSelectionMerge %merge None
OpBranchConditional %mn %then %merge
%then = OpLabel
%t1 = OpSelect %f32 %m %first %c
%t2 = OpSelect %f32 %n %t1 %d
OpStore %out %t2
OpBranch %merge
%merge = OpLabel)"},
    {"an if within an if", {2}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
OpSelectionMerge %inner None
OpBranchConditional %n %deep %inner
%deep = OpLabel
%t1 = OpSelect %f32 %n %first %c
OpStore %out2 %t1
OpBranch %inner
%inner = OpLabel
%t2 = OpSelect %f32 %n %first %d
%t3 = OpSelect %f32 %m %t2 %c
OpStore %out %t3
OpBranch %merge
%merge = OpLabel)"},
    // A pixel that is discarded goes on for its neighbours where a device makes it a helper.
    {"behind a discard", {}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
OpKill
%merge = OpLabel
%t1 = OpSelect %f32 %m %first %c
OpStore %out %t1)"},
    {"a phi's way nobody reads", {0, 0, 1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
%s1 = OpFAdd %f32 %first %y
OpBranch %merge
%else = OpLabel
%s2 = OpFAdd %f32 %first %c
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %s1 %then %s2 %else
%s3 = OpFMul %f32 %p %p
%r = OpSelect %f32 %m %s3 %a
OpStore %out %r)"},
    {"a phi's first way nobody reads", {0, 0, 1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
%s1 = OpFAdd %f32 %first %y
OpBranch %merge
%else = OpLabel
%s2 = OpFAdd %f32 %first %c
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %s1 %then %s2 %else
%s3 = OpFMul %f32 %p %p
%r = OpSelect %f32 %m %a %s3
OpStore %out %r)"},
    {"a phi whose ways are both read", {}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
%s1 = OpFAdd %f32 %first %y
OpBranch %merge
%else = OpLabel
%s2 = OpFAdd %f32 %first %c
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %s1 %then %s2 %else
%s3 = OpFMul %f32 %p %p
%r = OpSelect %f32 %n %s3 %a
OpStore %out %r)"},
    {"a phi whose way is known", {1, 1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
%s1 = OpFAdd %f32 %first %y
OpStore %out2 %s1
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %d %then %c %else
%s3 = OpFMul %f32 %p %y
%r = OpSelect %f32 %m %s3 %a
%s4 = OpFAdd %f32 %p %y
%r2 = OpSelect %f32 %m %r %s4
OpStore %out %r2)"},
    {"a phi one of whose readers does not know the way", {0, 0, 0, 0, 1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %d %then %c %else
%s3 = OpFMul %f32 %p %y
%r = OpSelect %f32 %m %s3 %a
OpStore %out %r
%s4 = OpFAdd %f32 %p %y
%r2 = OpSelect %f32 %n %s4 %b
OpStore %out2 %r2)"},
    {"a phi of one value", {0, 1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
OpStore %out2 %a
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %d %then %d %else
OpStore %out %p)"},
    // The way is known in an if behind it, too, and by a phi behind that one.
    {"a phi's way known in the next if", {0, 1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
OpStore %out2 %a
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %d %then %c %else
OpSelectionMerge %last None
OpBranchConditional %m %more %last
%more = OpLabel
%s1 = OpFAdd %f32 %p %y
OpBranch %last
%last = OpLabel
%q = OpPhi %f32 %s1 %more %p %merge
OpStore %out %q)"},
    // Of the ways into a loop's head the last taken is the one that counts.
    {"a loop's phi", {1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %then %i1 %body
%s = OpPhi %f32 %a %then %b %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
%t = OpFAdd %f32 %s %y
%r = OpSelect %f32 %m %t %c
OpStore %out %r
OpBranch %merge
%merge = OpLabel)"},
    // %s comes in as %a, but only the first round reads that.
    {"a side that is a loop's phi", {}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
%s = OpPhi %f32 %a %entry %s1 %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%s1 = OpFMul %f32 %s %b
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
%t = OpSelect %f32 %n %s %a
OpStore %out %t)"},
    {"on a phi's way", {2}, R"(
%t1 = OpSelect %f32 %m %first %c
%t2 = OpSelect %f32 %m %d %b
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %t1 %then %t2 %else
OpStore %out %p)"},
    // Each way's select brings the same, whatever the condition.
    {"one value by both of a phi's ways", {0, 1, 0, 0, 1}, R"(
%t1 = OpSelect %f32 %m %first %c
%t2 = OpSelect %f32 %m %d %first
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %t1 %then %t2 %else
OpStore %out %p)"},
    // %y >= 0 on the one way and %x < 0 on the other: either way %d.
    {"one value by the ways a reader leaves open", {0, 0, 0, 0, 1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %n %then %else
%then = OpLabel
%t1 = OpSelect %f32 %m %d %a
OpBranch %merge
%else = OpLabel
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %t1 %then %d %else
%s1 = OpFAdd %f32 %p %y
%r = OpSelect %f32 %m %s1 %b
OpStore %out %r
OpStore %out2 %p)"},
    {"one value by both sides of a select", {0, 0, 0, 0, 1}, R"(
%t1 = OpSelect %f32 %m %d %a
%t2 = OpSelect %f32 %n %t1 %d
%s1 = OpFAdd %f32 %t2 %y
%r = OpSelect %f32 %m %s1 %b
OpStore %out %r
OpStore %out2 %t2)"},
    // Under each its own side they come to %d, under the other's they do not.
    {"one value by both sides, each under its own", {1, 0, 0, 0, 1}, R"(
%t1 = OpSelect %f32 %n %d %a
%t2 = OpSelect %f32 %n %c %d
%t3 = OpSelect %f32 %n %t1 %t2
%s1 = OpFAdd %f32 %t3 %y
OpStore %out %s1)"},
    // %p is %d on the way that %m tells of, as is the other side.
    {"one value by a side that is a phi", {1, 0, 0, 0, 1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
OpStore %out2 %a
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %d %then %a %entry
%t1 = OpSelect %f32 %n %p %d
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %m %s1 %b
OpStore %out %r)"},
    // Both sides are %q where %m holds, but nothing behind the arm can read that.
    {"a value by both sides that cannot be read there", {0, 0, 2, 0, 2}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
%q = OpFMul %f32 %first %y
OpStore %out2 %q
OpBranch %merge
%merge = OpLabel
%p1 = OpPhi %f32 %q %then %a %entry
%p2 = OpPhi %f32 %q %then %c %entry
%t1 = OpSelect %f32 %n %p1 %p2
%s1 = OpFAdd %f32 %t1 %y
%r = OpSelect %f32 %m %s1 %b
OpStore %out %r)"},
    // All that comes to %p where %m holds is %q, but nothing behind the arm can read that.
    {"a value that cannot be read there", {0, 0, 1, 0, 1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
%q = OpFMul %f32 %first %y
OpStore %out2 %q
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %q %then %a %entry
%s1 = OpFAdd %f32 %p %y
%r = OpSelect %f32 %m %s1 %b
OpStore %out %r)"},
    // The else arm stands behind the block it leads to.
    {"a phi's value from further down", {1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %else
%then = OpLabel
%s1 = OpFAdd %f32 %first %y
OpBranch %merge
%merge = OpLabel
%p = OpPhi %f32 %s1 %then %t2 %else
%s3 = OpFMul %f32 %p %p
OpSelectionMerge %last None
OpBranchConditional %n %more %last
%more = OpLabel
OpStore %out2 %s3
OpBranch %last
%else = OpLabel
%s2 = OpFAdd %f32 %first %c
%t1 = OpSelect %f32 %n %s2 %a
%t2 = OpSelect %f32 %m %d %t1
OpBranch %merge
%last = OpLabel
OpStore %out %s3)"},
    // The loop goes round again only where %again holds.
    {"what a loop hands on where it goes on", {1}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
%s = OpPhi %f32 %a %entry %next %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%q = OpFMul %f32 %s %b
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
%h = OpFAdd %f32 %q %fh
%next = OpSelect %f32 %again %h %c
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %q)"},
    // %go is another round's when %next is read, and %p is needed under this one's alone.
    {"what a loop hands to a round of another mask", {}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
%p = OpPhi %f32 %a %entry %next %body
%s = OpPhi %f32 %f0 %entry %s1 %body
%fi = OpConvertUToF %f32 %i
%fx = OpFMul %f32 %fi %x
%go = OpFOrdLessThan %bool %fx %y
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%q = OpFMul %f32 %p %b
%w = OpSelect %f32 %go %q %f1
%s1 = OpFAdd %f32 %s %w
%h = OpFAdd %f32 %q %fh
%next = OpSelect %f32 %go %h %c
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %s1)"},
    // The first sweep finds %t and %p read under %m alone: that the next round reads them, too, comes to light with %s and %old, which are stored behind the loop.
    {"what a first sweep takes for all there is", {0, 0, 0, 0, 1}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %cont
%s = OpPhi %f32 %a %entry %t %cont
%old = OpPhi %f32 %b %entry %p %cont
OpLoopMerge %done %cont None
OpBranch %body
%body = OpLabel
%q = OpFMul %f32 %first %y
%t = OpSelect %f32 %m %q %d
OpSelectionMerge %join None
OpBranchConditional %m %then %join
%then = OpLabel
%z = OpFAdd %f32 %q %fh
OpBranch %join
%join = OpLabel
%p = OpPhi %f32 %z %then %c %body
%sum = OpFAdd %f32 %t %p
%r = OpSelect %f32 %m %sum %a
OpStore %out2 %r
OpBranch %cont
%cont = OpLabel
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
%both = OpFAdd %f32 %s %old
OpStore %out %both)"},
    // `go` is another round's when `next` is read.
    {"what a loop hands to its next round", {}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
%p = OpPhi %f32 %a %entry %next %body
%s = OpPhi %f32 %f0 %entry %s1 %body
%go = OpFOrdLessThan %bool %p %fh
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%q = OpFMul %f32 %p %b
%w = OpSelect %f32 %go %q %f1
%s1 = OpFAdd %f32 %s %w
%h = OpFAdd %f32 %p %fh
%next = OpSelect %f32 %go %h %c
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %s1)"},
    {"within a loop's round", {1}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
%s = OpPhi %f32 %a %entry %s1 %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%go = OpFOrdLessThan %bool %s %fh
%q = OpFMul %f32 %s %b
%t = OpSelect %f32 %go %q %c
%h = OpFAdd %f32 %t %fh
%s1 = OpSelect %f32 %go %h %d
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %s1)"},
    // %old is the register behind %t, a round before: for a lane that %m leaves out, whose %h nobody reads.
    {"what a loop carries for nobody", {1, 0, 0, 0, 1}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
%s = OpPhi %f32 %f0 %entry %s1 %body
%old = OpPhi %f32 %a %entry %t %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%q = OpFMul %f32 %s %b
%t = OpSelect %f32 %m %q %old
%h = OpFAdd %f32 %t %fh
%s1 = OpSelect %f32 %m %h %s
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %s1)"},
    {"what a loop carries for its end", {}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
%old = OpPhi %f32 %a %entry %t %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%q = OpFMul %f32 %first %b
%t = OpSelect %f32 %m %q %old
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %t)"},
    // %one is read by the next round's %two alone, and that by the one behind it, which is stored.
    {"what a loop carries for what it carries", {}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
%one = OpPhi %f32 %a %entry %t %body
%two = OpPhi %f32 %b %entry %one %body
%three = OpPhi %f32 %c %entry %two %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%q = OpFMul %f32 %first %x
%t = OpSelect %f32 %m %q %d
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %three)"},
    // %m is the same in every round, so what is carried is needed where it holds.
    {"what a loop carries under a mask from in front", {1}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
%s = OpPhi %f32 %a %entry %s1 %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%q = OpFMul %f32 %s %b
%s1 = OpSelect %f32 %m %q %c
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
%h = OpFAdd %f32 %s1 %fh
%r = OpSelect %f32 %m %h %d
OpStore %out %r)"},
    {"where a loop goes on from two places", {}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %cont
%s = OpPhi %f32 %a %entry %s1 %cont
OpLoopMerge %done %cont None
OpBranch %body
%body = OpLabel
OpSelectionMerge %skip None
OpBranchConditional %m %then %skip
%then = OpLabel
OpStore %out2 %s
OpBranch %cont
%skip = OpLabel
OpBranch %cont
%cont = OpLabel
%t = OpSelect %f32 %m %first %c
OpStore %out2 %t
%s1 = OpFAdd %f32 %s %t
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %s1)"},
    // %cont is reached from the body, where %m is on, and from %next, which stands behind it.
    {"where a loop goes on from further down", {}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %cont
%s = OpPhi %f32 %a %entry %s1 %cont
OpLoopMerge %done %cont None
OpBranch %body
%body = OpLabel
OpSelectionMerge %next None
OpBranchConditional %m %cont %next
%cont = OpLabel
%t = OpSelect %f32 %m %first %c
OpStore %out2 %t
%s1 = OpFAdd %f32 %s %t
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%next = OpLabel
OpStore %out2 %s
OpBranch %cont
%done = OpLabel
OpStore %out %s1)"},
    {"what holds in front of a loop", {1}, R"(
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %then %i1 %body
%s = OpPhi %f32 %a %then %s1 %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%q = OpFMul %f32 %s %b
%s1 = OpSelect %f32 %m %q %c
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %s1
OpBranch %merge
%merge = OpLabel)"},
    // A lane that throws the value away reads by the address all the same: from a
    // buffer's front as well as from where the old value led.
    {"an address", {0, 0, 0, 1}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%at = OpSelect %u32 %m %ux %uy
%pw = OpAccessChain %pword %data %u0 %at
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    {"an address of a sum and a product", {0, 0, 0, 1}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%at = OpSelect %u32 %m %ux %uy
%row = OpIMul %u32 %at %four
%twice = OpShiftLeftLogical %u32 %row %u1
%col = OpIAdd %u32 %twice %u3
%pw = OpAccessChain %pword %data %u0 %col
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    // A number is as good as a 0.
    {"an address that has been a number", {}, R"(
%ux = OpConvertFToU %u32 %a
%at = OpSelect %u32 %m %ux %u5
%pw = OpAccessChain %pword %data %u0 %at
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    {"an address by one of a phi's ways", {0, 0, 0, 1}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
OpStore %out2 %a
OpBranch %merge
%merge = OpLabel
%at = OpPhi %u32 %ux %then %uy %entry
%pw = OpAccessChain %pword %data %u0 %at
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    // Where %m does not hold %which has to say what it said: %u5 may be behind the end.
    {"a mask that picks an address", {}, R"(
%k = OpFOrdLessThan %bool %d %fh
%which = OpSelect %bool %m %n %k
%at = OpSelect %u32 %which %u0 %u5
%pw = OpAccessChain %pword %data %u0 %at
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    // 4 + 4 has no 4 in it, 0 + 4 has.
    {"an address of some of a number's bits", {}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%at = OpSelect %u32 %m %ux %uy
%sum = OpIAdd %u32 %at %four
%low = OpBitwiseAnd %u32 %sum %four
%pw = OpAccessChain %pword %data %u0 %low
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    // One in front of what it was could be behind the end: it stays.
    {"an address that shrinks", {}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%at = OpSelect %u32 %m %ux %uy
%col = OpISub %u32 %u5 %at
%pw = OpAccessChain %pword %data %u0 %col
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    {"an address less a number", {}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%at = OpSelect %u32 %m %ux %uy
%col = OpIAdd %u32 %at %minus
%pw = OpAccessChain %pword %data %u0 %col
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    {"an address of an address", {}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%at = OpSelect %u32 %m %ux %uy
%pn = OpAccessChain %pnumber %counters %u0 %at
%next = OpLoad %u32 %pn
%pw = OpAccessChain %pword %data %u0 %next
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    {"an address whose word is kept", {}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%at = OpSelect %u32 %m %ux %uy
%pw = OpAccessChain %pword %data %u0 %at
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %n %v %a
OpStore %out %r)"},
    {"an address and a value of the same", {}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%at = OpSelect %u32 %m %ux %uy
%pw = OpAccessChain %pword %data %u0 %at
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r
%f = OpConvertUToF %f32 %at
OpStore %out2 %f)"},
    // Not bounded as a buffer's is.
    {"an index into an input", {}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%lx = OpUMod %u32 %ux %six
%ly = OpUMod %u32 %uy %six
%at = OpSelect %u32 %m %lx %ly
%pi = OpAccessChain %pin1 %in %at
%v = OpLoad %f32 %pi
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    {"an address that is written to", {}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%at = OpSelect %u32 %m %ux %uy
%pn = OpAccessChain %pnumber %counters %u0 %at
OpStore %pn %u1)"},
    // %k says in every lane which side is read, so what it is made of is no longer for the address alone.
    {"an address that a mask is made of", {}, R"(
%ux = OpConvertFToU %u32 %a
%uy = OpConvertFToU %u32 %b
%at = OpSelect %u32 %m %ux %uy
%k = OpULessThan %bool %at %u5
%low = OpSelect %u32 %k %at %u3
%pw = OpAccessChain %pword %data %u0 %low
%v = OpLoad %f32 %pw
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    // What a loop's register held before the round that writes it: for the address alone, so a 0 comes in.
    {"an address a loop carries", {0, 0, 0, 1}, R"(
OpBranch %head
%head = OpLabel
%i = OpPhi %u32 %u0 %entry %i1 %body
%s = OpPhi %f32 %f0 %entry %s1 %body
%old = OpPhi %u32 %u5 %entry %at %body
OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%at = OpSelect %u32 %m %i %old
%pw = OpAccessChain %pword %data %u0 %at
%v = OpLoad %f32 %pw
%h = OpFAdd %f32 %s %v
%s1 = OpSelect %f32 %m %h %s
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %u5
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %s1)"},
    {"an address made of a number", {}, R"(
%ux = OpConvertFToU %u32 %a
%lo = OpSelect %u32 %m %ux %u0
%far = OpUConvert %u64 %lo
%pw = OpConvertUToPtr %pfar %far
%v = OpLoad %f32 %pw Aligned 4
%r = OpSelect %f32 %m %v %a
OpStore %out %r)"},
    {"what a neighbour reads", {}, R"(
%t1 = OpSelect %f32 %m %first %c
%dx = OpDPdxFine %f32 %t1
%r = OpSelect %f32 %m %dx %a
OpStore %out %r)"},
    {"a derivative of a value nobody needs", {1}, R"(
%t1 = OpSelect %f32 %m %first %c
%dx = OpDPdxFine %f32 %t1
%t2 = OpSelect %f32 %m %a %dx
%r = OpSelect %f32 %m %t2 %b
OpStore %out %r)"},
    {"an atomic's operand", {1}, R"(
%counter = OpAccessChain %pnumber %counters %u0 %u1
%ua = OpConvertFToU %u32 %a
%t1 = OpSelect %u32 %m %ua %u0
%t2 = OpSelect %u32 %m %ua %u1
OpSelectionMerge %merge None
OpBranchConditional %m %then %merge
%then = OpLabel
%old = OpAtomicIAdd %u32 %counter %u1 %u0 %t1
%fold = OpConvertUToF %f32 %old
OpStore %out2 %fold
OpBranch %merge
%merge = OpLabel
%old2 = OpAtomicIAdd %u32 %counter %u1 %u0 %t2
%fold2 = OpConvertUToF %f32 %old2
%r = OpSelect %f32 %m %fold2 %a
OpStore %out %r)"},
    // Nobody reads %u, which reads %t1, that %t0 has stood for.
    {"what nobody reads, of what is gone", {2}, R"(
%t0 = OpSelect %f32 %m %first %c
%t1 = OpSelect %f32 %m %t0 %d
%u = OpFAdd %f32 %t1 %y
%s1 = OpFAdd %f32 %t1 %t0
%r = OpSelect %f32 %m %s1 %b
OpStore %out %r)"},
    {"a side that cannot be", {1}, R"(
%s1 = OpFAdd %f32 %first %y
%t1 = OpSelect %f32 %notm %s1 %c
%s2 = OpFMul %f32 %t1 %d
%r = OpSelect %f32 %m %s2 %a
OpStore %out %r)"},
    {"a call's operands", {1}, R"(
%t1 = OpSelect %f32 %m %first %c
%s = OpFunctionCall %f32 %sum %t1 %a
%r = OpSelect %f32 %m %s %b
OpStore %out %r)", R"(
%sum = OpFunction %f32 None %fsum
%sa = OpFunctionParameter %f32
%sb = OpFunctionParameter %f32
%se = OpLabel
%sm = OpFOrdLessThan %bool %sa %f0
%st = OpSelect %f32 %sm %sb %f1
%ss = OpFAdd %f32 %st %sa
%sr = OpSelect %f32 %sm %ss %sb
OpReturnValue %sr
OpFunctionEnd
)"},
    // Known in one function says nothing in the next.
    {"a mask two functions share", {2}, R"(
%s = OpFunctionCall %f32 %pick %first %a
%r = OpSelect %f32 %m %s %b
%t2 = OpSelect %f32 %switch %a %b
%s2 = OpFAdd %f32 %t2 %y
%r2 = OpSelect %f32 %m %s2 %r
OpStore %out %r2)", R"(
%pick = OpFunction %f32 None %fsum
%sa = OpFunctionParameter %f32
%sb = OpFunctionParameter %f32
%se = OpLabel
%st = OpSelect %f32 %switch %sb %f1
%ss = OpFAdd %f32 %sa %f1
%sr = OpSelect %f32 %switch %ss %st
OpReturnValue %sr
OpFunctionEnd
)"},
};

std::string module_of(const Rule& r) { return std::string(kHead) + r.functions + kMain + r.body + kEnd; }

// Five hundred masks, more than the pass keeps apart: some go, all is exact.
std::string many_masks() {
    std::string body;
    std::string sum = "%f0";
    for (int i = 0; i < 500; ++i) {
        const std::string k = std::to_string(i);
        body += "%l" + k + " = OpFMul %f32 %x %x" + k + "\n%k" + k + " = OpFOrdLessThan %bool %l" + k + " %fh\n";
        body += "%t" + k + " = OpSelect %f32 %k" + k + " %first %c\n%s" + k + " = OpFAdd %f32 %t" + k + " %y\n%r" + k + " = OpSelect %f32 %k" + k + " %s" + k + " " + sum + "\n";
        sum = "%r" + k;
    }
    std::string head = kHead;
    for (int i = 0; i < 500; ++i) head += "%x" + std::to_string(i) + " = OpConstant %f32 " + std::to_string(i + 2) + "\n";
    return head + kMain + body + "OpStore %out " + sum + kEnd;
}

// Each of a loop's registers is the one behind it a round ago, and the first is what is stored: more of them than the pass makes sweeps to find out
// that %t, the last, is read by more than %s, which knows the mask.
std::string long_chain() {
    constexpr int kLong = 30;
    std::string head = kHead, body = "OpBranch %head\n%head = OpLabel\n%i = OpPhi %u32 %u0 %entry %i1 %body\n";
    head += "%rounds = OpConstant %u32 " + std::to_string(kLong + 3) + "\n";
    for (int i = 0; i < kLong; ++i) body += "%p" + std::to_string(i) + " = OpPhi %f32 %a %entry " + (i + 1 < kLong ? "%p" + std::to_string(i + 1) : std::string("%t")) + " %body\n";
    body += R"(OpLoopMerge %done %body None
OpBranch %body
%body = OpLabel
%fi = OpConvertUToF %f32 %i
%q = OpFAdd %f32 %fi %x
%t = OpSelect %f32 %m %q %d
%s = OpFAdd %f32 %t %y
%r = OpSelect %f32 %m %s %a
OpStore %out2 %r
%i1 = OpIAdd %u32 %i %u1
%again = OpULessThan %bool %i1 %rounds
OpBranchConditional %again %head %done
%done = OpLabel
OpStore %out %p0)";
    return head + kMain + body + kEnd;
}

void rules() {
    for (const Rule& r : kRules) {
        const std::string what = r.name;
        const std::vector<std::uint32_t> before = assemble(module_of(r), what);
        if (before.empty()) continue;
        if (!valid(before, what)) fail(what + ": the test's own module is not valid");
        const gcn::MaskedWrites m = gcn::drop_masked_writes(before);
        if (!m.why.empty()) fail(what + ": refused: " + m.why);
        const Gone& g = r.gone;
        if (m.selects != g.selects || m.phis != g.phis || m.ways != g.ways || m.zeros != g.zeros || (g.reads >= 0 && m.reads != g.reads)) {
            const auto told = [](int selects, int phis, int ways, int zeros, int reads) {
                return std::to_string(selects) + " selects, " + std::to_string(phis) + " phis, " + std::to_string(ways) + " ways and " + std::to_string(zeros) + " old values of addresses gone, " +
                       (reads < 0 ? std::string("whatever") : std::to_string(reads)) + " reads changed";
            };
            fail(what + ": " + told(m.selects, m.phis, m.ways, m.zeros, m.reads) + "; not " + told(g.selects, g.phis, g.ways, g.zeros, g.reads));
        }
        if (m.spirv.empty() != (m.selects + m.phis + m.ways + m.zeros + m.reads == 0)) fail(what + ": a module without a change, or none with one");
        if (m.spirv.empty()) continue;
        if (!valid(m.spirv, what)) fail(what + ": not valid behind the pass");
        if (const std::string d = compare(before, m, 400, 1); !d.empty()) fail(what + ": " + d);
        if (const gcn::MaskedWrites again = gcn::drop_masked_writes(m.spirv); again.selects) fail(what + ": a second pass finds " + std::to_string(again.selects) + " more");
    }
    // A select that goes takes its name and its decorations along.
    std::string named = module_of(kRules[0]);
    named.insert(named.find("OpDecorate %in Location 0"), "OpName %t1 \"masked\"\nOpDecorate %t1 RelaxedPrecision\n");
    const std::vector<std::uint32_t> with_name = assemble(named, "a name");
    if (const gcn::MaskedWrites m = gcn::drop_masked_writes(with_name); m.selects != 2 || !valid(m.spirv, "a name")) fail("a name for a select that is gone");

    const std::vector<std::uint32_t> many = assemble(many_masks(), "many masks");
    const gcn::MaskedWrites m = gcn::drop_masked_writes(many);
    if (m.selects < 300 || m.selects >= 500) fail("many masks: " + std::to_string(m.selects) + " selects gone");
    if (!valid(m.spirv, "many masks")) fail("many masks: not valid behind the pass");
    if (const std::string d = compare(many, m, 100, 1); !d.empty()) fail("many masks: " + d);

    const std::vector<std::uint32_t> chain = assemble(long_chain(), "a long chain");
    const gcn::MaskedWrites c = gcn::drop_masked_writes(chain);
    if (c.selects || c.reads != 1) fail("a long chain: " + std::to_string(c.selects) + " selects gone, " + std::to_string(c.reads) + " reads changed");
    if (!valid(c.spirv, "a long chain")) fail("a long chain: not valid behind the pass");
    if (const std::string d = compare(chain, c, 100, 1); !d.empty()) fail("a long chain: " + d);
}

// A module the pass cannot read is left alone, and says why.
void refusals() {
    const gcn::MaskedWrites none = gcn::drop_masked_writes({});
    if (!none.spirv.empty() || none.why.empty()) fail("an empty module is taken");
    std::vector<std::uint32_t> w = assemble(module_of(kRules[0]), "a cut module");
    std::vector<std::uint32_t> cut(w.begin(), w.end() - 3);
    if (const gcn::MaskedWrites m = gcn::drop_masked_writes(cut); !m.spirv.empty() || m.why.empty()) fail("a module that ends in the middle is taken");
    const std::vector<std::uint32_t> s = assemble(module_of({"", {}, R"(
%t1 = OpSelect %f32 %m %first %c
%r = OpSelect %f32 %m %t1 %a
OpStore %out %r
%ux = OpConvertFToU %u32 %x
OpSelectionMerge %merge None
OpSwitch %ux %merge 1 %one
%one = OpLabel
OpStore %out2 %a
OpBranch %merge
%merge = OpLabel)"}), "a switch");
    if (const gcn::MaskedWrites m = gcn::drop_masked_writes(s); s.empty() || !m.spirv.empty() || m.why.empty()) fail("a module with a switch is taken");
    for (std::size_t i = 5; i < w.size(); i += w[i] >> 16) {  // an operation of no name for the pass
        if ((w[i] & 0xffff) == spv::OpFAdd) w[i] = (w[i] & 0xffff0000u) | 0x7123;
    }
    if (const gcn::MaskedWrites m = gcn::drop_masked_writes(w); !m.spirv.empty() || m.why.empty()) fail("an unknown operation is taken");
}

// Every program of the game.
int game(int argc, char** argv) {
    const std::vector<Case> cases = cases_of(game_shader_bundles(argc, argv));
    if (cases.empty()) return 0;
    std::atomic<std::size_t> lifted{0}, changed{0}, selects{0}, phis{0}, ways{0}, zeros{0}, refused{0};
    std::mutex lock;
    for (const Profile& p : kProfiles) {
        apply(p);
        std::atomic<std::size_t> next{0};
        const auto work = [&] {
            for (std::size_t i; (i = next.fetch_add(1)) < cases.size();) {
                const Case& c = cases[i];
                const gcn::TranslateResult t = gcn::translate(c.prog, c.o);
                if (!t.ok()) continue;
                const gcn::LiftResult l = lift_of(c, t);
                if (!l.ok()) continue;
                ++lifted;
                const std::string what = std::string("program ") + std::to_string(i) + " for " + p.name;
                std::string bad;
                const gcn::MaskedWrites m = gcn::drop_masked_writes(l.spirv);
                refused += !m.why.empty();
                if (!m.why.empty()) bad = "refused: " + m.why;
                if (!m.spirv.empty()) {
                    ++changed;
                    selects += static_cast<std::size_t>(m.selects);
                    phis += static_cast<std::size_t>(m.phis);
                    ways += static_cast<std::size_t>(m.ways);
                    zeros += static_cast<std::size_t>(m.zeros);
                    try {
                        bad = compare(l.spirv, m, 6, i + 1);
                    } catch (const std::exception& e) {
                        bad = std::string("not run: ") + e.what();
                    }
                }
                const std::lock_guard<std::mutex> hold(lock);
                if (!m.spirv.empty() && !valid(m.spirv, what)) bad = "not valid behind the pass";
                if (!bad.empty()) fail(what + ": " + bad);
            }
        };
        std::vector<std::thread> threads;
        for (unsigned k = 0; k < std::min(8u, std::max(1u, std::thread::hardware_concurrency())); ++k) threads.emplace_back(work);
        for (std::thread& t : threads) t.join();
    }
    std::printf("%zu programs, %zu lifts, %zu changed: %zu selects, %zu phis, %zu ways and %zu old values of addresses gone\n", cases.size(), lifted.load(), changed.load(), selects.load(),
                phis.load(), ways.load(), zeros.load());
    if (changed < lifted / 10) fail("hardly a program changed");
    return static_cast<int>(cases.size());
}

}  // namespace

int main(int argc, char** argv) {
    rules();
    refusals();
    const int programs = game(argc, argv);
    if (g_failures) {
        std::fprintf(stderr, "%d failures\n", g_failures);
        return 1;
    }
    std::printf("masked writes: ok%s\n", programs ? "" : " (without the game's own shaders: no BBHOST_APP0)");
    return 0;
}
