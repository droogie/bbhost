// Reading a function's body in a lifted module: which words of an instruction
// name values, and what besides its value an operation is there for. For the
// passes that work on whole modules (gcn/masked_writes.h, gcn/range_guards.h).
// An operation that is not here refuses its module: the lifts use about a
// hundred of them, and a word taken for a value that is none would be rewritten.
#pragma once

#include "gcn/spirv.h"

#include <cstdint>

namespace spv {

// Opcodes the module builder (gcn/spirv.h) has no name for.
constexpr std::uint16_t OpLine_ = 8, OpNoLine_ = 317, OpCopyObject_ = 83, OpImage_ = 100, OpQuantizeToF16_ = 116, OpDPdxFine_ = 210,
                        OpFwidthCoarse_ = 215, OpTerminateInvocation_ = 4416;

// Whether an instruction of a function's body has a result: its type and its
// id are words 1 and 2 then.
inline bool makes_value(std::uint16_t op) {
    switch (op) {
    case OpNop: case OpLine_: case OpNoLine_: case OpFunctionEnd: case OpStore: case OpImageWrite: case OpEmitVertex: case OpEndPrimitive:
    case OpControlBarrier: case OpMemoryBarrier: case OpAtomicStore: case OpLoopMerge: case OpSelectionMerge: case OpLabel: case OpBranch:
    case OpBranchConditional: case OpSwitch: case OpKill: case OpReturn: case OpReturnValue: case OpUnreachable:
    case OpDemoteToHelperInvocation: case OpTerminateInvocation_:
        return false;
    default: return true;
    }
}

// Calls read(i) for every word i of the instruction at `w` that names a value
// (a phi's values, not its blocks; a branch's condition, not its targets).
// False where the operation is not known.
template <class F>
bool each_read(const std::uint32_t* w, F&& read) {
    const std::uint32_t n = w[0] >> 16;
    const std::uint16_t op = static_cast<std::uint16_t>(w[0] & 0xffff);
    const auto some = [&](std::uint32_t from, std::uint32_t count) {
        for (std::uint32_t i = from; i < from + count && i < n; ++i) read(i);
    };
    const auto image = [&](std::uint32_t lead) {  // `lead` values, then the image operands: their mask and theirs
        some(3, lead);
        if (n > 4 + lead) some(4 + lead, n - 4 - lead);
    };
    switch (op) {
    case OpNop: case OpLine_: case OpNoLine_: case OpFunction: case OpFunctionParameter: case OpFunctionEnd: case OpVariable: case OpUndef:
    case OpLabel: case OpBranch: case OpSelectionMerge: case OpLoopMerge: case OpKill: case OpReturn: case OpUnreachable:
    case OpDemoteToHelperInvocation: case OpTerminateInvocation_: case OpEmitVertex: case OpEndPrimitive:
        return true;
    case OpBranchConditional: case OpSwitch: case OpReturnValue: some(1, 1); return true;
    case OpStore: some(1, 2); return true;
    case OpImageWrite:
        some(1, 3);
        if (n > 5) some(5, n - 5);
        return true;
    case OpControlBarrier: case OpMemoryBarrier: case OpAtomicStore: some(1, n - 1); return true;
    case OpPhi:
        for (std::uint32_t i = 3; i + 1 < n; i += 2) read(i);
        return true;
    case OpFunctionCall: some(4, n - 4); return true;
    case OpExtInst: some(5, n - 5); return true;
    case OpLoad: case OpArrayLength: case OpCompositeExtract: some(3, 1); return true;
    case OpCompositeInsert: case OpVectorShuffle: some(3, 2); return true;
    case OpImageSampleImplicitLod: case OpImageSampleExplicitLod: case OpImageFetch: case OpImageRead: image(2); return true;
    case OpImageSampleDrefImplicitLod: case OpImageSampleDrefExplicitLod: case OpImageGather: case OpImageDrefGather: image(3); return true;
    case OpGroupNonUniformBallotBitCount: some(3, 1); some(5, n - 5); return true;
    case OpAccessChain: case OpCompositeConstruct: case OpCopyObject_: case OpSampledImage: case OpImage_: case OpImageQuerySizeLod:
    case OpImageQuerySize: case OpImageQueryLod: case OpImageQueryLevels: case OpConvertUToPtr: case OpBitcast: case OpSelect:
        some(3, n - 3);
        return true;
    default: break;
    }
    if ((op >= OpConvertFToU && op <= OpQuantizeToF16_) || (op >= OpSNegate && op <= OpSMulExtended) || (op >= OpAny && op <= OpIsInf) ||
        (op >= OpLogicalEqual && op <= OpFUnordGreaterThanEqual) || (op >= OpShiftRightLogical && op <= OpBitCount) ||
        (op >= OpDPdx && op <= OpFwidthCoarse_) || (op >= OpAtomicLoad && op <= OpAtomicXor) ||
        (op >= OpGroupNonUniformElect && op <= OpGroupNonUniformBallot) || op == OpGroupNonUniformShuffle ||
        op == OpGroupNonUniformShuffleXor || op == OpGroupNonUniformQuadBroadcast || op == OpGroupNonUniformQuadSwap) {
        some(3, n - 3);
        return true;
    }
    return false;
}

// An operation that is there for more than its value, or whose value is not
// one of its operands alone.
inline bool has_effect(std::uint16_t op) {
    return (!makes_value(op) && op != OpNop) || op == OpFunctionCall || (op >= OpAtomicLoad && op <= OpAtomicXor);
}

// An operation another lane's operands go into: a read that takes its level of
// detail from the neighbouring pixels, a derivative, a subgroup operation. Its
// operands matter wherever it runs, whoever needs this lane's value.
inline bool reads_other_lanes(std::uint16_t op) {
    return op == OpImageSampleImplicitLod || op == OpImageSampleDrefImplicitLod || op == OpImageQueryLod || (op >= OpDPdx && op <= OpFwidthCoarse_) ||
           (op >= OpGroupNonUniformElect && op <= OpGroupNonUniformQuadSwap);
}

}  // namespace spv
